// VoixfulKit — the text-to-speech registry, parallel to `BackendRegistry`.
//
// Keyed by `SynthesisBackend` (never `ModelBackend`, whose STT consumers switch
// exhaustively). The switch is exhaustive over `SynthesisBackend`, so a new TTS
// backend fails to compile until its row lands here.

import Foundation
import VoixfulEngine
import VoixfulSynthesis
import VoixfulZonos3

public struct SynthesisEntry: Sendable {
    public let make: @Sendable (URL) async throws -> any Synthesizing
}

public enum SynthesisRegistry {
    public static func entry(for backend: SynthesisBackend) -> SynthesisEntry {
        switch backend {
        case .zonos3:
            return SynthesisEntry(make: { url in try await Zonos3Synthesizer(modelURL: url) })
        }
    }
}

/// Load a TTS asset, detecting its backend from the asset's functions.
public func loadSynthesizer(model: URL, backend: SynthesisBackend? = nil) async throws -> any Synthesizing {
    guard let resolved = try backend ?? SynthesisBackend.detect(modelURL: model) else {
        throw SynthesisError.engine("\(model.lastPathComponent) is not a text-to-speech model")
    }
    return try await SynthesisRegistry.entry(for: resolved).make(model)
}
