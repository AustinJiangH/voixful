// Word timestamps for Cohere Transcribe 2 — a port of upstream's
// `CohereAsrV2Processor.align_word_timestamps` (transformers, cohere_asr_v2).
//
// An asset converted with `--alignment-heads` (convert/cohere-transcribe-2,
// alignment.py) carries `encode_ts_<F>` functions — `encode_<F>` plus the two
// alignment heads, same weights — and two sidecars, `cohere2_alignment.json`
// and `alignment_tokenizer.json`. Without them `Cohere2Aligner.load` returns
// nil and the engine stays text-only.
//
// Per pass (one window, one chunk of long-form audio):
//   1. words: the transcript split on whitespace, or — Chinese/Japanese, timed
//      token by token — the decoder's own token pieces (upstream re-tokenizes
//      the text; the greedy ids are that tokenization except in rare cases);
//   2. labels: each word NFKC + case-folded, encoded with the alignment BPE,
//      blank dropped (punctuation-only words get none and are not timed);
//   3. CTC Viterbi (torchaudio `forced_align`, same recursion and tie-breaks)
//      of all labels over the word timestamp head's log-probs, one frame per
//      80 ms — each frame split in two when there are too few frames;
//   4. each word's first/last label span -> spectrogram frames (x 8, 10 ms);
//   5. refinement: a DP moves every start/end within 48 frames to maximize the
//      boundary head's log-sigmoid scores minus 0.05 per frame moved, words in
//      order and >= 6 frames long; infeasible -> the CTC times are kept.

import CoreAI
import Foundation

struct Cohere2Aligner: Sendable {
    struct Config: Sendable {
        var functionPrefix = "encode_ts_"
        /// Split layout: `encode_<F>` also returns the heads' inputs (`h_ts`,
        /// `h_wb`) and `heads_<F>` lives in this companion asset directory;
        /// nil = `encode_ts_<F>` (encoder + heads in one function).
        var companion: String?
        var blankId: Int32
        var vocabSize: Int
        var subsampling = 8
        var windowFrames = 48
        var penalty = 0.05
        var minDurationFrames = 6
        var hopSeconds = 0.01
        var noSpaceLanguages: Set<String> = ["ja", "zh"]
    }

    let config: Config
    let tokenizer: Cohere2AlignmentTokenizer
    private static let trace = ProcessInfo.processInfo.environment["COHERE2_TRACE"] != nil

    init(config: Config, tokenizer: Cohere2AlignmentTokenizer) {
        self.config = config
        self.tokenizer = tokenizer
    }

    /// The aligner of an asset converted with the alignment heads, or nil for
    /// a text-only asset (no `cohere2_alignment.json`).
    static func load(modelURL: URL, hop: Int) throws -> Cohere2Aligner? {
        let url = modelURL.appendingPathComponent("cohere2_alignment.json")
        guard FileManager.default.fileExists(atPath: url.path) else { return nil }
        guard let data = try? Data(contentsOf: url),
              let m = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
              (m["format"] as? Int) == 1,
              let blank = m["blank_id"] as? Int,
              let vocab = m["vocab_size"] as? Int,
              let tokFile = m["tokenizer"] as? String
        else {
            throw ASRError.modelLoadFailed("malformed cohere2_alignment.json in \(modelURL.path)")
        }
        var cfg = Config(blankId: Int32(blank), vocabSize: vocab)
        if let p = m["function_prefix"] as? String { cfg.functionPrefix = p }
        if (m["mode"] as? String) == "split" {
            guard let c = m["companion"] as? String,
                  FileManager.default.fileExists(atPath: modelURL.appendingPathComponent(c).path) else {
                throw ASRError.modelLoadFailed("cohere2_alignment.json: split heads companion missing in \(modelURL.path)")
            }
            cfg.companion = c
        }
        if let s = m["subsampling_factor"] as? Int { cfg.subsampling = s }
        if let w = m["word_boundary_window_frames"] as? Int { cfg.windowFrames = w }
        if let p = m["word_boundary_penalty"] as? Double { cfg.penalty = p }
        if let d = m["word_boundary_min_duration_frames"] as? Int { cfg.minDurationFrames = d }
        if let l = m["no_space_languages"] as? [String] { cfg.noSpaceLanguages = Set(l) }
        cfg.hopSeconds = Double(hop) / 16_000
        let tok = try Cohere2AlignmentTokenizer(url: modelURL.appendingPathComponent(tokFile))
        guard tok.blankId == cfg.blankId else {
            throw ASRError.modelLoadFailed("alignment blank id mismatch (\(tok.blankId) vs \(cfg.blankId))")
        }
        return Cohere2Aligner(config: cfg, tokenizer: tok)
    }

    func functionName(melFrames: Int) -> String { "\(config.functionPrefix)\(melFrames)" }

    // MARK: - Words

    struct Word: Equatable {
        let text: String
        let labels: [Int32]
    }

    /// Whether `text` is timed token by token: a Chinese/Japanese prompt
    /// language, or (auto-detect) mostly Han/kana letters — upstream's
    /// `_is_chinese_or_japanese_script`.
    func isNoSpace(text: String, language: String?) -> Bool {
        if let language { return config.noSpaceLanguages.contains(language) }
        var letters = 0, cj = 0
        for s in text.unicodeScalars where Self.isLetter(s) {
            letters += 1
            if Self.isChineseOrJapanese(s) { cj += 1 }
        }
        return 2 * cj > letters
    }

    /// The words to time, with their CTC labels. `pieces` are the decoded
    /// token strings (used for Chinese/Japanese).
    func words(text: String, pieces: [String], language: String?) -> [Word] {
        let parts: [String]
        if isNoSpace(text: text, language: language) {
            // convert_tokens_to_string([piece]): "▁" -> " ", one leading space stripped
            parts = pieces.map { $0.hasPrefix(" ") ? String($0.dropFirst()) : $0 }
        } else {
            parts = text.split(whereSeparator: { $0.isWhitespace }).map(String.init)
        }
        return parts.map { Word(text: $0, labels: tokenizer.labels(Self.foldForLabels($0))) }
    }

    /// NFKC then full case folding (Python `str.casefold`).
    static func foldForLabels(_ s: String) -> String {
        s.precomposedStringWithCompatibilityMapping
            .folding(options: [.caseInsensitive], locale: nil)
            .precomposedStringWithCompatibilityMapping
    }

    static func isLetter(_ s: Unicode.Scalar) -> Bool {
        switch s.properties.generalCategory {
        case .uppercaseLetter, .lowercaseLetter, .titlecaseLetter, .modifierLetter, .otherLetter: return true
        default: return false
        }
    }

    static func isChineseOrJapanese(_ s: Unicode.Scalar) -> Bool {
        switch s.value {
        case 0x4E00...0x9FFF, 0x3400...0x4DBF, 0x20000...0x2A6DF, 0x2A700...0x2B73F,
             0x2B740...0x2B81F, 0x2B820...0x2CEAF, 0xF900...0xFAFF, 0x2F800...0x2FA1F,
             0x3040...0x30FF, 0x31F0...0x31FF, 0xFF66...0xFF9F:
            return true
        default:
            return false
        }
    }

    // MARK: - Alignment

    /// A word's time in seconds, relative to the start of the pass.
    struct TimedWord: Equatable {
        let text: String
        let start: Double
        let end: Double
    }

    /// Times `words` on one pass. `logProb(t, c)` is the head's log-probability
    /// of class `c` at encoder frame `t` (< `frames`); `boundary` holds the
    /// boundary head's (start, end) logits for the first `melFrames`
    /// spectrogram frames (row-major, 2 per frame), or nil for CTC-only times.
    func align(words: [Word], frames: Int, melFrames: Int,
               logProb: (Int, Int32) -> Float, boundary: [Float]?) -> [TimedWord] {
        let labels = words.flatMap(\.labels)
        guard !labels.isEmpty, frames > 0 else { return [] }
        var repeats = 0
        for i in 1..<max(labels.count, 1) where labels[i] == labels[i - 1] { repeats += 1 }
        guard let split = [1, 2].first(where: { frames * $0 >= labels.count + repeats }) else {
            return []   // upstream: too few frames even split in two -> unaligned
        }
        // Dense log-probs over the classes in play (+ blank last).
        var classes = Array(Set(labels)).sorted()
        classes.append(config.blankId)
        let index = Dictionary(uniqueKeysWithValues: classes.enumerated().map { ($1, $0) })
        let C = classes.count, T = frames * split
        var lp = [Float](repeating: 0, count: T * C)
        for t in 0..<frames {
            for (c, cls) in classes.enumerated() {
                let v = logProb(t, cls)
                for k in 0..<split { lp[(t * split + k) * C + c] = v }
            }
        }
        let targets = labels.map { index[$0]! }
        guard let spans = Self.forcedAlignSpans(logProbs: lp, T: T, C: C, targets: targets, blank: C - 1)
        else { return [] }
        let step = config.subsampling / split
        var it = spans.makeIterator()
        var wordSpans: [(text: String, start: Int, end: Int)] = []
        for w in words {
            var first: (Int, Int)?, last: (Int, Int)?
            for _ in w.labels {
                guard let s = it.next() else { return [] }
                if first == nil { first = s }
                last = s
            }
            if let f = first, let l = last { wordSpans.append((w.text, f.0 * step, l.1 * step)) }
        }
        let hop = config.hopSeconds
        let ctcTimed = wordSpans.map {
            TimedWord(text: $0.text, start: Double($0.start) * hop, end: Double(min($0.end, melFrames)) * hop)
        }
        guard let boundary, boundary.count >= melFrames * 2, melFrames > 0 else { return ctcTimed }
        // log-sigmoid scores per frame, plus a repeated last position where the last word can end
        var startScores = [Double](repeating: 0, count: melFrames + 1)
        var endScores = [Double](repeating: 0, count: melFrames + 1)
        for f in 0...melFrames {
            let src = min(f, melFrames - 1)
            startScores[f] = Self.logSigmoid(Double(boundary[src * 2]))
            endScores[f] = Self.logSigmoid(Double(boundary[src * 2 + 1]))
        }
        guard let placed = Self.placeWordBoundaries(
            startScores: startScores, endScores: endScores,
            anchors: wordSpans.map { (Double($0.start), Double($0.end)) },
            window: Double(config.windowFrames), penalty: config.penalty,
            minDuration: config.minDurationFrames)
        else { return ctcTimed }
        return zip(wordSpans, placed).map {
            TimedWord(text: $0.text, start: Double($1.0) * hop, end: Double($1.1) * hop)
        }
    }

    static func logSigmoid(_ x: Double) -> Double {
        x >= 0 ? -log1p(exp(-x)) : x - log1p(exp(x))
    }

    // MARK: - CTC forced alignment (torchaudio forced_align, CPU kernel)

    /// Viterbi CTC alignment of `targets` (class indices into each frame's
    /// `C` log-probs, row-major `[T, C]`) with `blank`; returns one
    /// `(start, end)` frame span (end exclusive) per target, or nil if
    /// `T < targets + adjacent repeats`. Float32 recursion with torchaudio's
    /// window bounds and tie-breaks (stay > advance > skip on ties).
    static func forcedAlignSpans(logProbs: [Float], T: Int, C: Int, targets: [Int], blank: Int) -> [(Int, Int)]? {
        let L = targets.count
        let S = 2 * L + 1
        var R = 0
        for i in stride(from: 1, to: L, by: 1) where targets[i] == targets[i - 1] { R += 1 }
        guard T >= L + R, L > 0 else { return L == 0 ? [] : nil }
        let negInf = -Float.infinity
        var prev = [Float](repeating: negInf, count: S)
        var cur = [Float](repeating: negInf, count: S)
        var back = [Int8](repeating: -1, count: T * S)
        func label(_ i: Int) -> Int { i % 2 == 0 ? blank : targets[i / 2] }

        var start = T - (L + R) > 0 ? 0 : 1
        var end = S == 1 ? 1 : 2
        for i in start..<end { prev[i] = logProbs[label(i)] }
        if T > 1 {
            for t in 1..<T {
                if T - t <= L + R {
                    if start % 2 == 1, start / 2 + 1 < L, targets[start / 2] != targets[start / 2 + 1] {
                        start += 1
                    }
                    start += 1
                }
                if t <= L + R {
                    if end % 2 == 0, end < 2 * L, targets[end / 2 - 1] != targets[end / 2] {
                        end += 1
                    }
                    end += 1
                }
                var startLoop = start
                for j in 0..<S { cur[j] = negInf }
                let row = t * C
                if start == 0 {
                    cur[0] = prev[0] + logProbs[row + blank]
                    back[t * S] = 0
                    startLoop += 1
                }
                if startLoop < end {
                    for i in startLoop..<end {
                        let x0 = prev[i]
                        let x1 = prev[i - 1]
                        var x2 = negInf
                        if i % 2 != 0, i != 1, targets[i / 2] != targets[i / 2 - 1] { x2 = prev[i - 2] }
                        let result: Float
                        if x2 > x1 && x2 > x0 {
                            result = x2; back[t * S + i] = 2
                        } else if x1 > x0 && x1 > x2 {
                            result = x1; back[t * S + i] = 1
                        } else {
                            result = x0; back[t * S + i] = 0
                        }
                        cur[i] = result + logProbs[row + label(i)]
                    }
                }
                swap(&prev, &cur)
            }
        }
        var state = S > 1 && prev[S - 1] <= prev[S - 2] ? S - 2 : S - 1
        var path = [Int](repeating: 0, count: T)   // extended-state index per frame
        for t in stride(from: T - 1, through: 0, by: -1) {
            path[t] = state
            let b = Int(back[t * S + state])
            state -= max(b, 0)
        }
        // merge_tokens: one span per run of a non-blank state
        var spans: [(Int, Int)] = []
        var t = 0
        while t < T {
            let s = path[t]
            var u = t + 1
            while u < T, path[u] == s { u += 1 }
            if s % 2 == 1 { spans.append((t, u)) }
            t = u
        }
        return spans.count == L ? spans : nil
    }

    // MARK: - Boundary placement (upstream `_place_word_boundaries`)

    /// Places every word's start and end (`start_1 < end_1 <= start_2 < ...`,
    /// each word >= `minDuration` frames, each boundary within `window` frames
    /// of its anchor) maximizing the summed boundary scores minus `penalty`
    /// per frame from the anchors. nil when no placement satisfies it.
    static func placeWordBoundaries(startScores: [Double], endScores: [Double], anchors: [(Double, Double)],
                                    window: Double, penalty: Double, minDuration: Int) -> [(Int, Int)]? {
        if anchors.isEmpty { return [] }
        let n = startScores.count
        let unreachable = -1e18
        var prevStart = 0
        var prevValues: [Double] = []
        var prevBest: [Double] = []
        var prevBestIndex: [Int] = []
        var backpointers: [(start: Int, index: [Int])?] = []
        for boundary in 0..<(2 * anchors.count) {
            let anchor = boundary % 2 == 0 ? anchors[boundary / 2].0 : anchors[boundary / 2].1
            let low = Int(max(0, (anchor - window).rounded(.down)))
            let high = Int(min(Double(n - 1), (anchor + window).rounded(.up)))
            if low > high { return nil }
            let src = boundary % 2 == 0 ? startScores : endScores
            var values = [Double](repeating: 0, count: high - low + 1)
            for k in 0..<values.count {
                let pos = low + k
                values[k] = src[pos] - penalty * abs(Double(pos) - anchor)
            }
            if boundary == 0 {
                backpointers.append(nil)
            } else {
                let gap = boundary % 2 == 1 ? minDuration : 0
                var idx = [Int](repeating: 0, count: values.count)
                for k in 0..<values.count {
                    let pos = low + k
                    let latest = min(pos - gap, prevStart + prevValues.count - 1) - prevStart
                    if latest >= 0 {
                        let best = prevBest[latest]
                        values[k] = best > unreachable / 2 ? values[k] + best : unreachable
                        idx[k] = prevBestIndex[latest]
                    } else {
                        values[k] = unreachable
                        idx[k] = 0
                    }
                }
                backpointers.append((prevStart, idx))
            }
            guard let mx = values.max(), mx >= unreachable / 2 else { return nil }
            prevStart = low
            prevValues = values
            prevBest = values
            prevBestIndex = [Int](repeating: 0, count: values.count)
            var runMax = -Double.infinity, runIdx = 0
            for k in 0..<values.count {
                runMax = max(runMax, values[k])
                prevBest[k] = runMax
                // latest index attaining the running max
                let cand = values[k] >= runMax ? k : 0
                runIdx = max(runIdx, cand)
                prevBestIndex[k] = runIdx
            }
        }
        var argmax = 0
        for k in 1..<max(prevValues.count, 1) where prevValues[k] > prevValues[argmax] { argmax = k }
        var position = prevStart + argmax
        var path = [position]
        var windowStart = prevStart
        for boundary in stride(from: 2 * anchors.count - 1, to: 0, by: -1) {
            guard let bp = backpointers[boundary] else { return nil }
            position = bp.start + bp.index[position - windowStart]
            windowStart = bp.start
            path.append(position)
        }
        path.reverse()
        return (0..<anchors.count).map { (path[2 * $0], path[2 * $0 + 1]) }
    }

    // MARK: - One pass, end to end

    /// The outputs of `encode_ts_<F>` an engine pass keeps for alignment.
    struct HeadOutputs {
        let ctcLogProbs: NDArray
        let boundary: NDArray?
    }

    /// Word segments (seconds from the start of the pass) of one decoded pass:
    /// `text` is the trimmed transcript, `pieces` the decoded string of each
    /// generated token, `encFrames`/`melFrames` the valid frames.
    func segments(text: String, pieces: [String], language: String?, heads: HeadOutputs,
                  encFrames: Int, melFrames: Int) -> [Transcript.Segment] {
        let t0 = CFAbsoluteTimeGetCurrent()
        let words = words(text: text, pieces: pieces, language: language)
        let classes = Set(words.flatMap(\.labels) + [config.blankId])
        guard classes.count > 1 else { return [] }
        let table = Self.logProbTable(heads.ctcLogProbs, frames: encFrames, classes: classes)
        let boundary = heads.boundary.map { Self.boundaryLogits($0, melFrames: melFrames) }
        let timed = align(words: words, frames: encFrames, melFrames: melFrames,
                          logProb: { t, c in table[c]![t] }, boundary: boundary)
        if Self.trace {
            let line = String(format: "[cohere2/align] %d words, %d labels, %d frames: %.2f ms\n",
                              words.count, classes.count, encFrames, (CFAbsoluteTimeGetCurrent() - t0) * 1000)
            FileHandle.standardError.write(Data(line.utf8))
        }
        return timed.map { Transcript.Segment(text: $0.text, startTime: $0.start, endTime: $0.end) }
    }

    // MARK: - Reading the encode_ts outputs

    /// `ctc_logprobs [1, T, V]` -> a closure over (frame, class) for the first
    /// `frames` frames, copied out of the NDArray (fp16 or fp32, strided).
    static func logProbTable(_ nd: NDArray, frames: Int, classes: Set<Int32>) -> [Int32: [Float]] {
        var table: [Int32: [Float]] = [:]
        let sorted = classes.sorted()
        func read<E: BitwiseCopyable>(_: E.Type, _ conv: (E) -> Float) {
            nd.view(as: E.self).withUnsafePointer { p, _, strides in
                let st = strides[1], sv = strides[2]
                for c in sorted {
                    var col = [Float](repeating: 0, count: frames)
                    for t in 0..<frames { col[t] = conv(p[t * st + Int(c) * sv]) }
                    table[c] = col
                }
            }
        }
        if nd.scalarType == .float16 {
            read(Float16.self) { Float($0) }
        } else {
            read(Float.self) { $0 }
        }
        return table
    }

    /// `boundary [1, F, 2]` -> row-major (start, end) logits of the first `melFrames`.
    static func boundaryLogits(_ nd: NDArray, melFrames: Int) -> [Float] {
        var out = [Float](repeating: 0, count: melFrames * 2)
        func read<E: BitwiseCopyable>(_: E.Type, _ conv: (E) -> Float) {
            nd.view(as: E.self).withUnsafePointer { p, _, strides in
                let sf = strides[1], sk = strides[2]
                for f in 0..<melFrames {
                    out[f * 2] = conv(p[f * sf])
                    out[f * 2 + 1] = conv(p[f * sf + sk])
                }
            }
        }
        if nd.scalarType == .float16 {
            read(Float16.self) { Float($0) }
        } else {
            read(Float.self) { $0 }
        }
        return out
    }
}
