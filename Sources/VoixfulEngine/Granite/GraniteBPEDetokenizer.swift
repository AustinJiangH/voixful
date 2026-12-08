// Granite byte-level BPE detokenizer.
//
// The convert pipeline precomputes each token id's RAW BYTES (GPT-2
// byte<->unicode table applied at convert time) and ships them as
// `tokens.json` inside the .aimodel dir: {"format":1, "tokens_b64":[...]}.
// Detokenization is then pure concatenation — no merges, no vocab logic —
// and UTF-8 multi-byte sequences that span token boundaries assemble
// correctly because the join happens at the byte level.

import Foundation

struct GraniteBPEDetokenizer {
    private let tokenBytes: [Data]

    init(tokensURL: URL) throws {
        let data = try Data(contentsOf: tokensURL)
        guard let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any],
              (obj["format"] as? Int) == 1,
              let table = obj["tokens_b64"] as? [String]
        else {
            throw ASRError.modelLoadFailed("malformed tokens.json at \(tokensURL.path)")
        }
        self.tokenBytes = table.map { Data(base64Encoded: $0) ?? Data() }
    }

    var count: Int { tokenBytes.count }

    /// Strict: the whole byte string must be valid UTF-8, else "".
    func decode(_ ids: [Int32]) -> String {
        String(data: bytes(ids), encoding: .utf8) ?? ""
    }

    /// Lossy: keeps every valid UTF-8 scalar and drops only the ill-formed
    /// bytes. For decoders with raw-byte fallback tokens whose output can stop
    /// mid-character (a position cap or a repetition-guard cut) or emit a stray
    /// byte token, where the strict `decode` would blank the whole chunk.
    func decodeLossy(_ ids: [Int32]) -> String {
        let data = bytes(ids)
        var scalars = String.UnicodeScalarView()
        var it = data.makeIterator()
        var utf8 = UTF8()
        loop: while true {
            switch utf8.decode(&it) {
            case .scalarValue(let s): scalars.append(s)
            case .emptyInput: break loop
            case .error: continue   // drop the ill-formed byte(s), keep going
            }
        }
        return String(scalars)
    }

    private func bytes(_ ids: [Int32]) -> Data {
        var bytes = Data()
        for id in ids where id >= 0 && Int(id) < tokenBytes.count {
            bytes.append(tokenBytes[Int(id)])
        }
        return bytes
    }
}
