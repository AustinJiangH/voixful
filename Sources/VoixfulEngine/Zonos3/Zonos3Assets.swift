// ZONOS3 asset sidecars: `zonos3.json` (geometry, ids, state shapes, sampling
// defaults, conditions, codec stream geometry, voices, languages) and the raw
// binary tables the host reads (bf16 embedding tables, pre-projected voice rows,
// codec stream constants). Written by convert/zonos3-mini (see its README).

import Foundation

public struct Zonos3Config: Decodable, Sendable {
    public struct TextSpec: Decodable, Sendable {
        public let bos: Int, eos: Int, offset: Int
        public let tokenizer: String
    }
    public struct State: Decodable, Sendable {
        public let conv: [Int]
        public let gdn: [Int]
        public let kv: [Int]
    }
    public struct Table: Decodable, Sendable {
        public let name: String
        public let rows: Int, cols: Int, offset: Int
    }
    public struct Embeddings: Decodable, Sendable {
        public let file: String
        public let dtype: String
        public let tables: [Table]
    }
    public struct Voice: Decodable, Sendable {
        public let name: String
        public let language: String
        public let style: String
        public let gender: String
        public let group: String
    }
    public struct Conditions: Decodable, Sendable {
        public let names: [String]
        public let bucketCounts: [Int]
        public let edges: [String: [Double]]
        enum CodingKeys: String, CodingKey { case names, bucketCounts = "bucket_counts", edges }
    }
    public struct Sampling: Decodable, Sendable {
        public let temperature: Double
        public let topk: Int
        public let topP: Double
        public let minP: Double
        public let repetitionPenalty: Double
        public let repetitionWindow: Int
        public let repetitionCodebooks: Int
        enum CodingKeys: String, CodingKey {
            case temperature, topk, topP = "top_p", minP = "min_p", repetitionPenalty = "repetition_penalty",
                 repetitionWindow = "repetition_window", repetitionCodebooks = "repetition_codebooks"
        }
    }
    public struct Codec: Decodable, Sendable {
        public struct Resampler: Decodable, Sendable { public let orig: Int, new: Int, width: Int; public let kernel: [Int] }
        public struct KV: Decodable, Sendable {
            public let shape: [Int]
            public let context: Int
            public let codesPerFrame: Int
            enum CodingKeys: String, CodingKey { case shape, context, codesPerFrame = "codes_per_frame" }
        }
        public let file: String
        public let nFFTs: [Int]
        public let headHop: Int
        public let maxLogMagnitude: Double
        public let mixerTaps: Int
        public let resampler: Resampler
        public let headFramesPerCode: Int
        public let semHist: [Int]
        public let headHist: [Int]
        public let kv: [KV]
        public let headroomDB: Double
        public let outputLimitDBFS: Double
        public let streamFirstChunk: Int
        public let streamChunk: Int
        enum CodingKeys: String, CodingKey {
            case file, nFFTs = "n_ffts", headHop = "head_hop", maxLogMagnitude = "max_log_magnitude",
                 mixerTaps = "mixer_taps", resampler, headFramesPerCode = "head_frames_per_code",
                 semHist = "sem_hist", headHist = "head_hist", kv, headroomDB = "headroom_db",
                 outputLimitDBFS = "output_limit_dbfs", streamFirstChunk = "stream_first_chunk",
                 streamChunk = "stream_chunk"
        }
    }
    public struct SilenceClassifier: Decodable, Sendable {
        public let file: String
        public let nCodebooks: Int
        public let codebookSize: Int
        public let threshold: Int
        enum CodingKeys: String, CodingKey {
            case file, nCodebooks = "n_codebooks", codebookSize = "codebook_size", threshold
        }
    }
    public struct Language: Decodable, Sendable {
        public let code: String, label: String, speech: String
    }

    public let format: Int
    public let sampleRate: Int
    public let hop: Int
    public let nCodebooks: Int
    public let audioVocab: Int
    public let codebookSize: Int
    public let eoaID: Int
    public let audioPadID: Int
    public let textPadID: Int
    public let text: TextSpec
    public let dim: Int
    public let maxSeq: Int
    public let maxFrames: Int
    public let prefillBlocks: [Int]
    public let decodeBuckets: [Int]
    public let maskNeg: Double
    public let ropeTheta: Double
    public let state: State
    public let lmDtype: String
    public let embeddings: Embeddings
    public let voicesFile: String
    public let voices: [Voice]
    public let conditions: Conditions
    public let silenceFrame: [Int]
    public let silencePrefillFrames: Int
    /// Upstream's codes-only silence classifier. Optional only so an asset converted before it was bundled decodes
    /// far enough for `load` to refuse it with a clear message (`Zonos3OutdatedAssetError`).
    public let silenceClassifier: SilenceClassifier?
    public let sampling: Sampling
    public let codec: Codec
    public let languages: [Language]

    enum CodingKeys: String, CodingKey {
        case format, sampleRate = "sample_rate", hop, nCodebooks = "n_codebooks", audioVocab = "audio_vocab",
             codebookSize = "codebook_size", eoaID = "eoa_id", audioPadID = "audio_pad_id", textPadID = "text_pad_id",
             text, dim, maxSeq = "max_seq", maxFrames = "max_frames", prefillBlocks = "prefill_blocks",
             decodeBuckets = "decode_buckets", maskNeg = "mask_neg", ropeTheta = "rope_theta", state,
             lmDtype = "lm_dtype", embeddings, voicesFile = "voices_file", voices, conditions,
             silenceFrame = "silence_frame", silencePrefillFrames = "silence_prefill_frames",
             silenceClassifier = "silence_classifier", sampling, codec,
             languages
    }

    public static func load(modelURL: URL) throws -> Zonos3Config {
        let url = modelURL.appendingPathComponent("zonos3.json")
        let cfg = try JSONDecoder().decode(Zonos3Config.self, from: Data(contentsOf: url))
        guard cfg.format == 1 else { throw ASRError.modelLoadFailed("zonos3.json format \(cfg.format) unsupported") }
        // Without the classifier there is no speechless-take retry, no held output, and the length cap counts from
        // row 0 (cutting short speech after a long lead-in): refuse rather than silently behave worse.
        guard cfg.silenceClassifier != nil else {
            throw Zonos3OutdatedAssetError(message: "\(modelURL.lastPathComponent): this asset predates the silence "
                + "classifier; re-convert with convert/zonos3-mini")
        }
        return cfg
    }
}

/// The asset is older than this engine supports (e.g. converted before the silence classifier was bundled).
public struct Zonos3OutdatedAssetError: Error, Sendable, CustomStringConvertible {
    public let message: String
    public var description: String { message }
}

/// Host lookup tables, memory-mapped from the asset.
struct Zonos3Tables: @unchecked Sendable {
    let dim: Int
    private let embeddings: Data       // raw bf16
    private let tables: [String: Zonos3Config.Table]
    let voiceRows: [[Float]]           // [voices][dim], pre-projected speaker rows
    let mixer: [[Float]]               // [2][taps]
    let resamplerKernel: [Float]       // [new, kl]
    let silence: Zonos3SilenceClassifier

    init(modelURL: URL, config: Zonos3Config) throws {
        dim = config.dim
        embeddings = try Data(contentsOf: modelURL.appendingPathComponent(config.embeddings.file), options: .alwaysMapped)
        tables = Dictionary(uniqueKeysWithValues: config.embeddings.tables.map { ($0.name, $0) })
        let voices = try Data(contentsOf: modelURL.appendingPathComponent(config.voicesFile))
        let vfloats = voices.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let d = config.dim
        guard vfloats.count == config.voices.count * d else {
            throw ASRError.modelLoadFailed("voices.bin holds \(vfloats.count) floats, expected \(config.voices.count) x \(d)")
        }
        voiceRows = (0..<config.voices.count).map { Array(vfloats[$0 * d..<($0 + 1) * d]) }
        let codec = try Data(contentsOf: modelURL.appendingPathComponent(config.codec.file))
        let cfloats = codec.withUnsafeBytes { Array($0.bindMemory(to: Float.self)) }
        let taps = config.codec.mixerTaps
        let kshape = config.codec.resampler.kernel
        guard cfloats.count == 2 * taps + kshape[0] * kshape[1] else {
            throw ASRError.modelLoadFailed("codec.bin size mismatch")
        }
        mixer = [Array(cfloats[0..<taps]), Array(cfloats[taps..<(2 * taps)])]
        resamplerKernel = Array(cfloats[(2 * taps)...])
        guard let sc = config.silenceClassifier else {
            throw Zonos3OutdatedAssetError(message: "this asset predates the silence classifier; re-convert with convert/zonos3-mini")
        }
        let raw = try Data(contentsOf: modelURL.appendingPathComponent(sc.file))
        let w = raw.withUnsafeBytes { Array($0.bindMemory(to: Int8.self)) }
        guard w.count == sc.nCodebooks * sc.codebookSize else {
            throw ASRError.modelLoadFailed("\(sc.file) holds \(w.count) weights, expected \(sc.nCodebooks) x \(sc.codebookSize)")
        }
        silence = Zonos3SilenceClassifier(weights: w, nCodebooks: sc.nCodebooks, codebookSize: sc.codebookSize,
                                          threshold: sc.threshold)
    }

    /// Accumulate row `row` of table `name` (bf16) into `dst` (fp32).
    func add(_ name: String, row: Int, into dst: UnsafeMutablePointer<Float>) {
        guard let t = tables[name] else { preconditionFailure("no embedding table \(name)") }
        precondition(row >= 0 && row < t.rows, "\(name) row \(row) out of range")
        embeddings.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: t.offset + row * t.cols * 2).assumingMemoryBound(to: UInt16.self)
            for j in 0..<t.cols { dst[j] += Float(bitPattern: UInt32(base[j]) << 16) }
        }
    }

    /// Copy row `row` of table `name` (bf16 -> fp32) into `dst`.
    func copy(_ name: String, row: Int, into dst: UnsafeMutablePointer<Float>) {
        dst.update(repeating: 0, count: dim)
        add(name, row: row, into: dst)
    }
}

/// Upstream's codes-only silence classifier of the codec's frames (`zonos3.tts.short_text.ShortCut._is_silent`,
/// lingua `silence_frames_v1`, int8): a frame is silent when the sum of weights[k][code_k] over its codebooks exceeds
/// the threshold; a frame holding a code outside the codebook (EOA, padding) is not silent.
public struct Zonos3SilenceClassifier: Sendable, Equatable {
    public let weights: [Int8]          // [nCodebooks, codebookSize]
    public let nCodebooks: Int
    public let codebookSize: Int
    public let threshold: Int

    public init(weights: [Int8], nCodebooks: Int, codebookSize: Int, threshold: Int) {
        precondition(weights.count == nCodebooks * codebookSize, "silence classifier shape")
        self.weights = weights
        self.nCodebooks = nCodebooks
        self.codebookSize = codebookSize
        self.threshold = threshold
    }

    /// `codes`: one undelayed frame (codebook k at index k).
    public func isSilent(_ codes: [Int32]) -> Bool {
        var sum = 0
        for k in 0..<min(nCodebooks, codes.count) {
            let c = Int(codes[k])
            guard c >= 0 && c < codebookSize else { return false }
            sum += Int(weights[k * codebookSize + c])
        }
        return sum > threshold
    }
}
