// The text-to-speech model catalog — a Codable view over `Resources/tts-models.json`.
//
// Kept apart from `ModelRegistry` (models.json) on purpose: existing consumers
// list `ModelRegistry.models` as transcription models, so a TTS row there would
// show up in their pickers. TTS rows carry no WER-style accuracy score.

import Foundation

public struct SynthesisModelRegistry: Codable, Sendable, Equatable {
    public let schemaVersion: Int
    public let models: [SynthesisModelEntry]

    public func model(id: String) -> SynthesisModelEntry? { models.first { $0.id == id } }
    public var downloadableModels: [SynthesisModelEntry] { models.filter { !$0.excludeFromDownloads } }

    public static var bundled: SynthesisModelRegistry {
        do { return try load() } catch { fatalError("SynthesisModelRegistry.bundled: \(error)") }
    }

    public static func load() throws -> SynthesisModelRegistry {
        guard let url = Bundle.module.url(forResource: "tts-models", withExtension: "json")
                ?? Bundle.module.url(forResource: "tts-models", withExtension: "json", subdirectory: "Resources")
        else { throw ModelRegistry.RegistryError.resourceMissing }
        return try JSONDecoder().decode(SynthesisModelRegistry.self, from: Data(contentsOf: url))
    }
}

public struct SynthesisModelEntry: Codable, Sendable, Equatable, Identifiable {
    public let id: String
    public let displayName: String
    /// Equals a `SynthesisBackend` rawValue.
    public let backend: String
    public let architecture: String?
    public let upstreamRepo: String?
    /// Languages the model was trained on (BCP-47).
    public let languages: [String]
    public let params: String
    public let convertedSizeMB: Int
    public let sampleRate: Int
    public let voices: Int
    /// Native streaming output (audio chunks while generating).
    public let streaming: Bool
    public let shortDescription: String
    public let license: String
    public let excludeFromDownloads: Bool
    public let notes: String?
    public let download: ModelEntry.Download

    /// The backend, when this package version knows it (nil for a row from a newer catalog).
    public var synthesisBackend: SynthesisBackend? { SynthesisBackend.known.first { $0.rawValue == backend } }
}
