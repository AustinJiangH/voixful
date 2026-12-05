// VoixfulKit — the text-to-speech registry, parallel to `BackendRegistry`.
//
// Keyed by `SynthesisBackend` (never `ModelBackend`, whose STT consumers switch
// exhaustively). `SynthesisBackend` is an open struct, so the table is a
// dictionary; `testEveryKnownSynthesisBackendHasARegistryRow` keeps it complete.

import Foundation
import VoixfulEngine
import VoixfulSynthesis
import VoixfulZonos3

public struct SynthesisEntry: Sendable {
    /// Load the asset (specializes the model).
    public let make: @Sendable (URL) async throws -> any Synthesizing
    /// The asset's stock voices, read from its metadata without loading the model.
    public let voices: @Sendable (URL) throws -> [SynthesisVoice]
}

public enum SynthesisRegistry {
    static let table: [SynthesisBackend: SynthesisEntry] = [
        .zonos3: SynthesisEntry(make: { url in try await Zonos3Synthesizer(modelURL: url) },
                                voices: { url in try Zonos3Synthesizer.voices(modelURL: url) }),
    ]

    /// The registry row of `backend`, or nil when this package version has none.
    public static func entry(for backend: SynthesisBackend) -> SynthesisEntry? { table[backend] }

    /// The registry row for the asset at `model` (backend detected from its functions unless given).
    public static func entry(model: URL, backend: SynthesisBackend? = nil) throws -> (SynthesisBackend, SynthesisEntry) {
        guard let resolved = try backend ?? SynthesisBackend.detect(modelURL: model) else {
            throw SynthesisError(.unsupportedModel, "\(model.lastPathComponent) is not a text-to-speech model")
        }
        guard let entry = table[resolved] else {
            throw SynthesisError(.unsupportedModel, "no synthesizer for backend '\(resolved)' in this Voixful version")
        }
        return (resolved, entry)
    }
}

/// Load a TTS asset, detecting its backend from the asset's functions.
public func loadSynthesizer(model: URL, backend: SynthesisBackend? = nil) async throws -> any Synthesizing {
    try await SynthesisRegistry.entry(model: model, backend: backend).1.make(model)
}
