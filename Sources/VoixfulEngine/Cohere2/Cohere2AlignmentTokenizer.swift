// The vocabulary of Cohere Transcribe 2's word timestamp (CTC) head: upstream's
// `alignment_tokenizer/tokenizer.json`, shipped verbatim inside the asset as
// `alignment_tokenizer.json`. A byte-fallback BPE with no pre-tokenizer; its
// normalizer (ported below, scalar by scalar instead of regexes):
//
//   1. whitespace and U+001C-U+001F runs -> " "
//   2. the Arabic decimal separator U+066B between two digits -> "."
//   3. drop control/format (C*), punctuation (P*) and symbols (S*) — except a
//      "." with a digit (Nd/No) on BOTH sides
//   4. strip, 5. Precompiled (SentencePiece nmt_nfkc: NFKC here — the caller
//      already NFKC-folds, so this is idempotent on what it sees),
//   6. prepend "▁", 7. " " -> "▁"
//
// Callers encode one word at a time, NFKC-normalized and case-folded, exactly
// as `CohereAsrV2Processor._map_to_ctc_labels` does; the blank ("▁" alone) is
// dropped from the result.

import Foundation

struct Cohere2AlignmentTokenizer: Sendable {
    private let vocab: [String: Int32]
    private let merges: [UInt64: (rank: Int32, id: Int32)]
    private let byteIds: [Int32]          // <0xNN> -> id (byte fallback)
    let unkId: Int32
    let blankId: Int32

    init(url: URL, blankToken: String = "▁") throws {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              (model["type"] as? String) == "BPE",
              let vocab = model["vocab"] as? [String: Int],
              let merges = model["merges"] as? [Any]
        else {
            throw ASRError.modelLoadFailed("malformed alignment tokenizer \(url.lastPathComponent)")
        }
        var v: [String: Int32] = [:]
        v.reserveCapacity(vocab.count)
        for (k, id) in vocab { v[k] = Int32(id) }
        self.vocab = v
        var m: [UInt64: (rank: Int32, id: Int32)] = [:]
        m.reserveCapacity(merges.count)
        for (rank, entry) in merges.enumerated() {
            let pair: [String]
            if let p = entry as? [String], p.count == 2 {
                pair = p
            } else if let s = entry as? String {
                pair = s.split(separator: " ", maxSplits: 1).map(String.init)
            } else { continue }
            guard pair.count == 2, let a = v[pair[0]], let b = v[pair[1]],
                  let merged = v[pair[0] + pair[1]] else { continue }
            let key = UInt64(UInt32(bitPattern: a)) << 32 | UInt64(UInt32(bitPattern: b))
            if m[key] == nil { m[key] = (Int32(rank), merged) }
        }
        self.merges = m
        self.byteIds = (0..<256).map { v[String(format: "<0x%02X>", $0)] ?? -1 }
        self.unkId = v["<unk>"] ?? 0
        guard let blank = v[blankToken] else {
            throw ASRError.modelLoadFailed("alignment tokenizer has no blank token '\(blankToken)'")
        }
        self.blankId = blank
    }

    /// CTC labels of one word (already NFKC + case-folded by the caller), the
    /// blank dropped. Empty for punctuation-only words.
    func labels(_ word: String) -> [Int32] {
        encode(Self.normalize(word)).filter { $0 != blankId }
    }

    // MARK: - Normalizer

    static func normalize(_ text: String) -> String {
        let scalars = Array(text.unicodeScalars)
        // 1. whitespace (+ U+001C-1F) runs -> one space
        var s1: [Unicode.Scalar] = []
        s1.reserveCapacity(scalars.count)
        var inSpace = false
        for c in scalars {
            if c.properties.isWhitespace || (0x1C...0x1F).contains(c.value) {
                if !inSpace { s1.append(" ") }
                inSpace = true
            } else {
                s1.append(c)
                inSpace = false
            }
        }
        // 2. U+066B between digits -> "."
        var s2 = s1
        for i in s2.indices where s2[i].value == 0x066B {
            if i > 0, i + 1 < s1.count, isDigit(s1[i - 1]), isDigit(s1[i + 1]) { s2[i] = "." }
        }
        // 3. drop C*/P*/S* except a "." between digits (lookarounds see the
        //    un-removed string, as a single regex pass does)
        var s3 = String.UnicodeScalarView()
        for (i, c) in s2.enumerated() {
            if c == "." {
                let before = i > 0 && isDigit(s2[i - 1])
                let after = i + 1 < s2.count && isDigit(s2[i + 1])
                if before && after { s3.append(c) }
                continue
            }
            if isDropped(c) { continue }
            s3.append(c)
        }
        // 4. strip, 5. NFKC, 6-7. metaspace
        let stripped = String(s3).trimmingCharacters(in: .whitespaces)
        let nfkc = stripped.precomposedStringWithCompatibilityMapping
        guard !nfkc.isEmpty else { return "" }   // Prepend skips an empty string
        return "▁" + nfkc.replacingOccurrences(of: " ", with: "▁")
    }

    private static func isDigit(_ c: Unicode.Scalar) -> Bool {
        switch c.properties.generalCategory {
        case .decimalNumber, .otherNumber: return true
        default: return false
        }
    }

    private static func isDropped(_ c: Unicode.Scalar) -> Bool {
        switch c.properties.generalCategory {
        case .control, .format, .surrogate, .privateUse, .unassigned,
             .connectorPunctuation, .dashPunctuation, .openPunctuation, .closePunctuation,
             .initialPunctuation, .finalPunctuation, .otherPunctuation,
             .mathSymbol, .currencySymbol, .modifierSymbol, .otherSymbol:
            return true
        default:
            return false
        }
    }

    // MARK: - BPE (HF tokenizers' word-level merge loop, byte fallback)

    func encode(_ normalized: String) -> [Int32] {
        var symbols: [Int32] = []
        for ch in normalized.unicodeScalars {   // HF splits into chars = scalars
            if let id = vocab[String(ch)] {
                symbols.append(id)
            } else {
                for b in String(ch).utf8 {
                    let id = byteIds[Int(b)]
                    symbols.append(id >= 0 ? id : unkId)
                }
            }
        }
        // Repeatedly merge the lowest-rank adjacent pair (leftmost on ties).
        while symbols.count > 1 {
            var best: (rank: Int32, at: Int, id: Int32)?
            for i in 0..<(symbols.count - 1) {
                let key = UInt64(UInt32(bitPattern: symbols[i])) << 32
                    | UInt64(UInt32(bitPattern: symbols[i + 1]))
                if let m = merges[key], best == nil || m.rank < best!.rank {
                    best = (m.rank, i, m.id)
                }
            }
            guard let b = best else { break }
            // apply every non-overlapping occurrence of this pair, left to right
            var out: [Int32] = []
            out.reserveCapacity(symbols.count)
            var i = 0
            let first = symbols[b.at], second = symbols[b.at + 1]
            while i < symbols.count {
                if i + 1 < symbols.count, symbols[i] == first, symbols[i + 1] == second {
                    out.append(b.id)
                    i += 2
                } else {
                    out.append(symbols[i])
                    i += 1
                }
            }
            symbols = out
        }
        return symbols
    }
}
