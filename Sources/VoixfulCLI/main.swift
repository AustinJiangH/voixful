// voixful — brand CLI built on the SpeechAnalyzer-shaped Voixful API.
//
// Dogfoods the new surface: `transcribe` drives `VoixfulAnalyzer` +
// `NemotronStreamingTranscriber` exactly the way a third-party app would.
//
//   voixful transcribe input.wav --model path/to.aimodel --output out.txt
//   voixful languages

import ArgumentParser
import AVFoundation
import Foundation
import VoixfulSpeech
import VoixfulTUI
import VoixfulKit
import VoixfulNemotronStreaming
import VoixfulEngine

@main
struct Voixful: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        commandName: "voixful",
        abstract: "Voixful on-device speech — a SpeechAnalyzer-shaped API over local models.",
        version: voixfulVersion,
        subcommands: [Transcribe.self, Mic.self, Languages.self]
    )
}

// MARK: - transcribe

// `ModelBackend` (VoixfulEngine) is the single source of truth for the backend
// set + the detection heuristic; expose it as a CLI option value here.
extension ModelBackend: ExpressibleByArgument {}

struct Transcribe: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Transcribe an audio file to text."
    )

    @Argument(help: "Input audio file (WAV/CAF/AIFF/… — any rate/format).")
    var input: String

    @Option(help: "Path to the .aimodel directory.")
    var model: String

    @Option(help: "Force the model architecture (nemotron/parakeet/cohere/granite/canary/whisper/qwen3/turboctc/granite5/cohere2). Default: auto-detect from the model.")
    var backend: ModelBackend?

    @Option(help: "SentencePiece vocab for parakeet/cohere/granite/canary. Default: sibling 'pieces.txt' of the model.")
    var pieces: String?

    @Option(help: "Write the transcript here (default: stdout).")
    var output: String?

    @Option(name: .shortAndLong, help: ArgumentHelp(
        "BCP-47 locale, e.g. en-US, de-DE, ja-JP; or `auto` to detect the language.",
        discussion: "Multilingual backends prompted with a language (nemotron 3.5, cohere2) "
            + "transcribe in that language; `auto` (also `und`/`mul`) lets them detect it (cohere2: "
            + "per ~30 s pass — a language switch inside one pass can lose a sentence). A locale "
            + "cohere2 does not support falls back to auto. Other backends ignore it."))
    var language: String = "en-US"

    @Option(help: ArgumentHelp(
        "Nemotron chunk size in ms (80, 160, 320, 560, 1120).",
        discussion: "v2 assets: the streaming tier the file is transcribed with; default = the most "
            + "accurate 1120 ms tier in large multi-chunk windows. Tiers the checkpoint was not trained "
            + "for round up (English: 320 -> 560)."))
    var chunk: Int?

    @Option(help: "Output format: text, json, srt or vtt (srt/vtt imply --timestamps).")
    var format: String = "text"

    @Flag(help: ArgumentHelp(
        "Word timestamps (cohere2 with an alignment-head asset; other backends report the utterance span).",
        discussion: "text: one `[mm:ss.mmm --> mm:ss.mmm] word` line per word; json: adds `segments`."))
    var timestamps: Bool = false

    @Flag(help: "Canary-Qwen only: reformat the transcript as markdown bullets (second LLM pass).")
    var bullets: Bool = false

    func run() async throws {
        // Build the brand surface — every backend is a `Transcribing` module
        // driven through the same `VoixfulAnalyzer` (see README.md).
        let modelURL = URL(fileURLWithPath: model)
        let locale = Locale(identifier: language)

        // Read the model's functions once: drives both backend auto-detection
        // (unless --backend forces it) and the Nemotron batch-vs-streaming mode.
        let fns = try ModelBackend.assetFunctions(modelURL: modelURL)
        let resolved = backend ?? ModelBackend.classify(fns)

        // One data-driven registry row per backend (VoixfulKit) replaces the old
        // hand-written switch. Behavior is preserved: Nemotron's batch-vs-stream
        // choice keys on `preprocess_audio`, Canary honors `--bullets`, the rest
        // build their shared full-context transcriber.
        let transcriber: any Transcribing
        do {
            transcriber = try BackendRegistry.entry(for: resolved).makeBatch(
                BatchContext(
                    modelURL: modelURL, piecesURL: piecesURL(modelURL), locale: locale,
                    fns: fns, chunkSizeMS: chunk ?? 320, bullets: bullets,
                    wordTimestamps: wantsTimestamps, explicitChunkSizeMS: chunk))
        } catch {
            throw ValidationError("could not create \(resolved.rawValue) transcriber: \(error)")
        }
        let analyzer = VoixfulAnalyzer(modules: [transcriber])

        // Load the whole file into one PCM buffer; the transcriber resamples.
        let buffer = try loadBuffer(path: input)

        // Collect results off the transcriber's stream while we feed audio.
        let collector = Task { () throws -> TranscriptionResult? in
            var last: TranscriptionResult?
            for try await result in transcriber.results where result.isFinal {
                last = result
            }
            return last
        }

        let (inputSequence, inputBuilder) = AsyncStream<AnalyzerInput>.makeStream()
        try await analyzer.start(inputSequence: inputSequence)
        // VOIXFUL_SETTLE_MS: sleep between prepare() and feeding audio to
        // emulate session-style use (mic capture, app idle), where prewarmed
        // function loads (FullContextEngine.prewarm) complete before the first
        // utterance. Benchmarking aid; unset = one-shot behavior.
        if let ms = ProcessInfo.processInfo.environment["VOIXFUL_SETTLE_MS"].flatMap(UInt64.init) {
            try await Task.sleep(nanoseconds: ms * 1_000_000)
        }
        inputBuilder.yield(AnalyzerInput(buffer: buffer, bufferStartTime: .zero))
        inputBuilder.finish()
        try await analyzer.finalizeAndFinishThroughEndOfInput()

        guard let result = try await collector.value else {
            throw ValidationError("no transcription produced")
        }

        let rendered = render(result, format: format, language: language)
        if let output {
            try rendered.write(toFile: output, atomically: true, encoding: .utf8)
        } else {
            print(rendered)
        }
    }

    /// `--pieces` if given, else `pieces.txt` bundled inside the `.aimodel` dir
    /// (self-contained model). Parakeet/cohere only; Nemotron resolves its own.
    private func piecesURL(_ modelURL: URL) -> URL {
        if let pieces { return URL(fileURLWithPath: pieces) }
        return modelURL.appendingPathComponent("pieces.txt")
    }

    /// Load an audio file into a single PCM buffer at its native format.
    private func loadBuffer(path: String) throws -> AVAudioPCMBuffer {
        let file = try AVAudioFile(forReading: URL(fileURLWithPath: path))
        let format = file.processingFormat
        guard let buffer = AVAudioPCMBuffer(
            pcmFormat: format,
            frameCapacity: AVAudioFrameCount(file.length)
        ) else {
            throw ValidationError("could not allocate buffer for \(path)")
        }
        try file.read(into: buffer)
        return buffer
    }

    private var wantsTimestamps: Bool { timestamps || ["srt", "vtt"].contains(format.lowercased()) }

    /// Render a result as plain text, JSON, SRT or WebVTT.
    private func render(_ result: TranscriptionResult, format: String, language: String) -> String {
        let text = String(result.text.characters)
        switch format.lowercased() {
        case "srt":
            return TimestampRendering.srt(result.text)
        case "vtt":
            return TimestampRendering.vtt(result.text)
        case "json":
            let payload = TranscriptJSON(
                text: text,
                language: result.detectedLanguage ?? language,
                start: result.range.start.seconds,
                duration: result.range.duration.seconds,
                segments: timestamps ? TimestampRendering.runs(result.text).map(\.run) : nil
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(payload), let s = String(data: data, encoding: .utf8) {
                return s
            }
            return text
        default:
            return timestamps ? TimestampRendering.lines(result.text) : text
        }
    }
}

private struct TranscriptJSON: Encodable {
    let text: String
    let language: String
    let start: Double
    let duration: Double
    let segments: [TimedRun]?
}

// MARK: - mic

struct Mic: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Transcribe live from the default microphone (Ctrl+C to stop)."
    )

    @Option(help: "Path to the .aimodel directory.")
    var model: String

    @Option(name: .shortAndLong, help: ArgumentHelp(
        "BCP-47 locale, e.g. en-US, de-DE, ja-JP; or `auto` to detect the language.",
        discussion: "Multilingual backends prompted with a language (nemotron 3.5, cohere2) "
            + "transcribe in that language; `auto` (also `und`/`mul`) lets them detect it (cohere2: "
            + "per ~30 s pass — a language switch inside one pass can lose a sentence). A locale "
            + "cohere2 does not support falls back to auto. Other backends ignore it."))
    var language: String = "en-US"

    @Option(help: "Streaming chunk size in ms (80, 160, 320, 560, 1120).")
    var chunk: Int = 320

    @Flag(help: "Print per-chunk feed diagnostics (sample count, peak, partial text) to stderr.")
    var debug: Bool = false

    func run() async throws {
        // Auto-detect the backend like `transcribe` does. Nemotron streams
        // natively (per-chunk partials); the full-context backends get live
        // partials via LiveFullContextTranscriber, which re-transcribes the
        // accumulated utterance on a throttle — viable because those engines
        // are fast and window-laddered. Either way the shared mic session
        // driver captures audio, drives the analyzer, and renders the UI.
        let modelURL = URL(fileURLWithPath: model)
        let locale = Locale(identifier: language)
        let piecesURL = modelURL.appendingPathComponent("pieces.txt")
        let transcriber: any Transcribing
        do {
            let backend = try ModelBackend.detect(modelURL: modelURL)
            transcriber = try BackendRegistry.entry(for: backend).makeLive(
                LiveContext(
                    modelURL: modelURL, piecesURL: piecesURL, locale: locale,
                    chunkSizeMS: chunk, debug: debug))
        } catch {
            throw ValidationError("could not create transcriber: \(error)")
        }

        try await runMicSession(transcriber: transcriber, debug: debug)
    }
}

// MARK: - languages

struct Languages: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "List locales the bundled model supports."
    )

    func run() async throws {
        let tags = NemotronStreamingTranscriber.supportedLocales
            .map { $0.identifier(.bcp47) }
            .sorted()
            .joined(separator: "\n")
        print(tags)
    }
}
