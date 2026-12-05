// ZONOS3 text tokenizer — a port of the SuperBPE-8192 HF `tokenizers` pipeline the
// model was trained with (`tokenizer.json` bundled in the asset; sha256 pinned
// upstream): added-token split -> `Split` pre-tokenizer (one regex, "Isolated")
// -> GPT-2 byte-level mapping (no prefix space, no regex) -> rank-ordered BPE
// merges. SuperBPE has no whitespace pre-split, so a "word" can span spaces.
//
// Text ids follow upstream's convention (`zonos3.tts.superbpe.text_ids`):
// BOS 2, payload ids + 4, EOS 3.

import Foundation

public struct Zonos3Tokenizer: Sendable {
    private let vocab: [String: Int]
    private let ranks: [Pair: Int]
    private let added: [(String, Int)]           // content -> id (longest first)
    private let splitter: NSRegularExpression
    private let byteToUnicode: [Character]      // 256 entries

    public static let bos = 2, eos = 3, offset = 4

    struct Pair: Hashable { let a: String; let b: String }

    public enum TokenizerError: Error, CustomStringConvertible {
        case malformed(String)
        public var description: String {
            switch self { case .malformed(let s): return "tokenizer.json: \(s)" }
        }
    }

    public init(url: URL) throws {
        let data = try Data(contentsOf: url)
        guard let root = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              let model = root["model"] as? [String: Any],
              (model["type"] as? String) == "BPE",
              let vocab = model["vocab"] as? [String: Int],
              let merges = model["merges"] as? [Any]
        else { throw TokenizerError.malformed("expected a BPE model with vocab + merges") }
        self.vocab = vocab
        var ranks: [Pair: Int] = [:]
        ranks.reserveCapacity(merges.count)
        for (i, m) in merges.enumerated() {
            if let pair = m as? [String], pair.count == 2 {
                ranks[Pair(a: pair[0], b: pair[1])] = i
            } else if let s = m as? String, let sp = s.firstIndex(of: " ") {
                ranks[Pair(a: String(s[..<sp]), b: String(s[s.index(after: sp)...]))] = i
            }
        }
        self.ranks = ranks
        let addedTokens = (root["added_tokens"] as? [[String: Any]] ?? []).compactMap { t -> (String, Int)? in
            guard let c = t["content"] as? String, let id = t["id"] as? Int else { return nil }
            return (c, id)
        }
        self.added = addedTokens.sorted { $0.0.count > $1.0.count }
        // The Split pre-tokenizer's pattern (read from the file; the default is the
        // shipped one).
        var pattern = #"\p{N}{1,3}| ?[^\s\p{L}\p{N}]{2,}[\r\n/]*| +(?!\S)"#
        if let pre = root["pre_tokenizer"] as? [String: Any],
           let seq = pre["pretokenizers"] as? [[String: Any]],
           let split = seq.first(where: { ($0["type"] as? String) == "Split" }),
           let pat = split["pattern"] as? [String: Any], let rx = pat["Regex"] as? String {
            pattern = rx
        }
        self.splitter = try NSRegularExpression(pattern: pattern)
        self.byteToUnicode = Self.gpt2ByteMap()
    }

    /// GPT-2's reversible byte -> printable-unicode map.
    static func gpt2ByteMap() -> [Character] {
        var bs: [Int] = Array(33...126) + Array(161...172) + Array(174...255)
        var cs = bs
        var n = 0
        for b in 0..<256 where !bs.contains(b) {
            bs.append(b)
            cs.append(256 + n)
            n += 1
        }
        var map = [Character](repeating: " ", count: 256)
        for (b, c) in zip(bs, cs) { map[b] = Character(Unicode.Scalar(UInt32(c))!) }
        return map
    }

    /// Raw SuperBPE ids (no offset, no BOS/EOS) — what `Tokenizer.encode(text,
    /// add_special_tokens=False).ids` returns upstream.
    public func encodeRaw(_ text: String) -> [Int] {
        var out: [Int] = []
        for (segment, special) in splitAdded(text) {
            if let id = special { out.append(id); continue }
            for piece in preTokenize(segment) {
                out.append(contentsOf: bpe(piece))
            }
        }
        return out
    }

    /// Upstream text ids: [BOS] + (raw + 4) + [EOS].
    public func textIDs(_ text: String) -> [Int] {
        [Self.bos] + encodeRaw(text).map { $0 + Self.offset } + [Self.eos]
    }

    // MARK: - pipeline stages

    private func splitAdded(_ text: String) -> [(String, Int?)] {
        guard !added.isEmpty, added.contains(where: { text.contains($0.0) }) else { return [(text, nil)] }
        var parts: [(String, Int?)] = []
        var rest = Substring(text)
        outer: while !rest.isEmpty {
            var best: (Range<Substring.Index>, Int)? = nil
            for (content, id) in added {
                if let r = rest.range(of: content), best == nil || r.lowerBound < best!.0.lowerBound {
                    best = (r, id)
                }
            }
            guard let (r, id) = best else { parts.append((String(rest), nil)); break outer }
            if r.lowerBound > rest.startIndex { parts.append((String(rest[..<r.lowerBound]), nil)) }
            parts.append(("", id))
            rest = rest[r.upperBound...]
        }
        return parts
    }

    /// `Split(pattern, behavior: Isolated)` then ByteLevel(add_prefix_space: false,
    /// use_regex: false): every regex match and every gap between matches is its
    /// own piece, each mapped to byte-level characters.
    private func preTokenize(_ text: String) -> [[String]] {
        let ns = text as NSString
        var pieces: [String] = []
        var last = 0
        for m in splitter.matches(in: text, range: NSRange(location: 0, length: ns.length)) {
            if m.range.location > last {
                pieces.append(ns.substring(with: NSRange(location: last, length: m.range.location - last)))
            }
            if m.range.length > 0 { pieces.append(ns.substring(with: m.range)) }
            last = m.range.location + m.range.length
        }
        if last < ns.length { pieces.append(ns.substring(from: last)) }
        return pieces.map { piece in piece.utf8.map { String(byteToUnicode[Int($0)]) } }
    }

    /// Rank-ordered BPE merges over one pre-token's byte-level symbols.
    private func bpe(_ symbols: [String]) -> [Int] {
        var word = symbols
        while word.count > 1 {
            var bestRank = Int.max, bestIdx = -1
            for i in 0..<(word.count - 1) {
                if let r = ranks[Pair(a: word[i], b: word[i + 1])], r < bestRank {
                    bestRank = r
                    bestIdx = i
                }
            }
            if bestIdx < 0 { break }
            // Merge every non-overlapping occurrence of the best pair, left to right
            // (HF's `merge_all` semantics for one rank).
            let a = word[bestIdx], b = word[bestIdx + 1]
            var merged: [String] = []
            merged.reserveCapacity(word.count)
            var i = 0
            while i < word.count {
                if i < word.count - 1, word[i] == a, word[i + 1] == b {
                    merged.append(a + b)
                    i += 2
                } else {
                    merged.append(word[i])
                    i += 1
                }
            }
            word = merged
        }
        return word.compactMap { vocab[$0] }
    }
}
