// Text-to-speech backends — deliberately SEPARATE from `ModelBackend`.
//
// STT consumers switch over `ModelBackend` exhaustively; adding a TTS case there
// would break every one of them (a new STT case already broke a downstream app in
// 0.3.0). For the same reason `SynthesisBackend` is a RawRepresentable struct with
// static constants, not an enum: adding a backend is not a source break.
// TTS assets are detected by their own distinctive function names, and
// `ModelBackend.detect` refuses them with `NotATranscriptionModelError`.
//
//   - ZONOS3-Mini (Zyphra): has a `step_zonos3` function (the LM decode step);
//     its other functions are `prefill_zonos3_<T>` and `decode_zac_<n>`.

import CoreAI
import Foundation

public struct SynthesisBackend: RawRepresentable, Hashable, Sendable, Codable, CustomStringConvertible {
    public let rawValue: String
    public init(rawValue: String) { self.rawValue = rawValue }
    public var description: String { rawValue }

    /// Zyphra ZONOS3-Mini (VoixfulZonos3).
    public static let zonos3 = SynthesisBackend(rawValue: "zonos3")

    /// Every backend this version knows.
    public static let known: [SynthesisBackend] = [.zonos3]

    /// The TTS backend an asset's function names identify, or nil (not a TTS asset).
    public static func classify(_ names: Set<String>) -> SynthesisBackend? {
        if names.contains("step_zonos3") { return .zonos3 }
        return nil
    }

    /// Classify the asset at `modelURL` (reads the on-disk summary only).
    public static func detect(modelURL: URL) throws -> SynthesisBackend? {
        classify(try ModelBackend.assetFunctions(modelURL: modelURL).names)
    }
}
