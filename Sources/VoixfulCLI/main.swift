// voixful — brand CLI built on the SpeechAnalyzer-shaped Voixful API.
//
// Dogfoods the new surface: `transcribe` drives `VoixfulAnalyzer` +
// `NemotronStreamingTranscriber` exactly the way a third-party app would.
//
//   voixful transcribe input.wav --model path/to.aimodel --output out.txt
//   voixful speak "Hello there." --model path/to/zonos3-mini.aimodel --output hello.wav
//   voixful voices --model path/to/zonos3-mini.aimodel
//   voixful languages

import ArgumentParser
import AVFoundation
import Foundation
import VoixfulSpeech
import VoixfulSynthesis
import VoixfulZonos3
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
        subcommands: [Transcribe.self, Mic.self, Speak.self, Voices.self, Languages.self]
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

    @Option(help: "Force the model architecture (nemotron/parakeet/cohere/granite/canary/whisper/qwen3/turboctc/granite5). Default: auto-detect from the model.")
    var backend: ModelBackend?

    @Option(help: "SentencePiece vocab for parakeet/cohere/granite/canary. Default: sibling 'pieces.txt' of the model.")
    var pieces: String?

    @Option(help: "Write the transcript here (default: stdout).")
    var output: String?

    @Option(name: .shortAndLong, help: "BCP-47 locale, e.g. en-US.")
    var language: String = "en-US"

    @Option(help: "Nemotron streaming chunk size in ms (80, 160, 320, 560, 1120).")
    var chunk: Int = 320

    @Option(help: "Output format: text or json.")
    var format: String = "text"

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
        if backend == nil { try ModelBackend.requireTranscription(fns, modelURL: modelURL) }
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
                    fns: fns, chunkSizeMS: chunk, bullets: bullets))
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

    /// Render a result as plain text or JSON.
    private func render(_ result: TranscriptionResult, format: String, language: String) -> String {
        let text = String(result.text.characters)
        switch format.lowercased() {
        case "json":
            let payload = TranscriptJSON(
                text: text,
                language: result.detectedLanguage ?? language,
                start: result.range.start.seconds,
                duration: result.range.duration.seconds
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if let data = try? encoder.encode(payload), let s = String(data: data, encoding: .utf8) {
                return s
            }
            return text
        default:
            return text
        }
    }
}

private struct TranscriptJSON: Encodable {
    let text: String
    let language: String
    let start: Double
    let duration: Double
}

// MARK: - mic

struct Mic: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Transcribe live from the default microphone (Ctrl+C to stop)."
    )

    @Option(help: "Path to the .aimodel directory.")
    var model: String

    @Option(name: .shortAndLong, help: "BCP-47 locale, e.g. en-US.")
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

// MARK: - speak (text-to-speech)

struct Speak: AsyncParsableCommand {
    static let configuration = CommandConfiguration(
        abstract: "Synthesize speech from text (plays it, or writes a WAV with --output).",
        discussion: """
        The text is spoken one sentence per generation, with a 0.2 s pause between sentences; a very short \
        sentence ("Yes.") is merged into a neighbouring one. Text is read as written (no number or abbreviation \
        normalization).

        Limitation: a very short text on its own (one or two words, e.g. "Yes." or "No.") is often garbled or \
        replaced by other words — the model was trained on whole sentences, and upstream's fix for short texts \
        needs alignment heads this port does not have. Such takes are cut after about 2 s; put a short reply \
        inside a sentence when you can.

        A sentence the model renders silent is retried with other seeds (twice); if every take is silent, or the \
        text has no letters or digits (e.g. "…"), the audio for the text before it is kept (written / played), \
        the error names the text, and the exit status is non-zero. No WAV is written when there is no audio. \
        A truncated take (the frame budget ran out) is reported the same way.
        """
    )

    @Argument(help: "The text to speak.")
    var text: String

    @Option(help: "Path to the TTS .aimodel directory.")
    var model: String

    @Option(help: "Stock voice name (see `voixful voices`). Default: the first voice for --language, else the model's default voice.")
    var voice: String?

    @Option(name: .shortAndLong, help: "BCP-47 language of the text (must be one the model speaks; picks the default voice; the model reads the text as written).")
    var language: String?

    @Option(help: "Speaking rate relative to typical speech (1.0 = typical, 0.8 = slower, 1.25 = faster); default: the model's choice.")
    var rate: Double?

    @Option(help: "ZONOS3 speaking-rate bucket 0 (slowest) … 29 (fastest); overrides --rate.")
    var rateBucket: Int?

    @Option(help: "Sampler seed (same seed + text + voice + asset = same audio).")
    var seed: UInt64?

    @Option(help: "Sampling temperature (default 0.75; 0 = greedy).")
    var temperature: Double?

    @Option(help: "Write a 16-bit 44.1 kHz WAV here instead of playing.")
    var output: String?

    @Flag(help: "Print timing (time to first audio, real-time factor, peak memory) to stderr.")
    var stats: Bool = false

    @Flag(help: "Run every graph once before synthesizing (first-run compile off the request; timing aid).")
    var prewarm: Bool = false

    @Option(name: .customLong("repeat"), help: "Synthesize the text N times in one process (timing aid); only the last take is played / written. A failing take stops the run (its audio, if any, is written) with a non-zero exit.")
    var repeats: Int = 1

    func run() async throws {
        guard repeats >= 1 else { throw ValidationError("--repeat must be >= 1") }
        let url = URL(fileURLWithPath: model)
        let (backend, entry) = try SynthesisRegistry.entry(model: url)
        let tts = try await entry.make(url)
        var chosen: SynthesisVoice? = nil
        if let voice {
            guard let v = tts.voice(named: voice) else {
                throw ValidationError("unknown voice '\(voice)'; available: \(tts.voices.map(\.name).joined(separator: ", "))")
            }
            chosen = v
        }
        let options = SynthesisOptions(voice: chosen, locale: language.map { Locale(identifier: $0) }, seed: seed,
                                       temperature: temperature, rate: rate)
        try options.validate()
        let selection = try tts.selectVoice(for: options)
        switch selection.reason {
        case .localeMatch:
            note("voice: \(selection.voice.name) (the first \(selection.voice.language) voice)")
        case .defaultForUnmatchedLocale:
            note("voice: \(selection.voice.name) (the default voice: no stock voice speaks \(language ?? "-") natively)")
        case .modelDefault:
            note("voice: \(selection.voice.name) (the default voice)")
        default:
            break
        }
        var zonos = Zonos3Options()
        if let rateBucket {
            guard backend == .zonos3 else { throw ValidationError("--rate-bucket only applies to ZONOS3 models") }
            zonos.rateBucket = rateBucket
        }
        let synthesize: () -> AsyncThrowingStream<AudioChunk, Error> = {
            if let z = tts as? Zonos3Synthesizer { return z.synthesize(text, options: options, zonos: zonos) }
            return tts.synthesize(text, options: options)
        }
        if prewarm {
            let tp = CFAbsoluteTimeGetCurrent()
            try await tts.prewarm()
            if stats { note(String(format: "prewarm=%.2fs", CFAbsoluteTimeGetCurrent() - tp)) }
        }
        let player = output == nil ? try StreamingPlayer(sampleRate: tts.sampleRate) : nil
        var samples: [Float] = []
        var failure: Error? = nil
        for take in 1...repeats {
            let last = take == repeats
            samples = []
            var count = 0
            let t0 = CFAbsoluteTimeGetCurrent()
            var first: Double? = nil
            do {
                for try await chunk in synthesize() {
                    if first == nil { first = CFAbsoluteTimeGetCurrent() - t0 }
                    count += chunk.samples.count
                    samples += chunk.samples
                    if last { player?.schedule(chunk.samples) }
                }
            } catch let e as SynthesisError where e.code == .incomplete || e.code == .noSpeech {
                failure = e          // the audio so far is kept; reported after it is written / played
            }
            let total = CFAbsoluteTimeGetCurrent() - t0
            let seconds = Double(count) / tts.sampleRate
            if stats {
                // phys_footprint (what Activity Monitor calls Memory): RSS also counts the clean, file-backed
                // pages of the mmapped weights and compiled-graph cache, which overstates real use many-fold.
                let (now, peak) = memoryFootprint()
                note(String(format: "take=%d voice=%@ audio=%.2fs total=%.2fs first_audio=%.3fs rtf=%.3f footprint=%.0fMB peak_footprint=%.0fMB",
                            take, selection.voice.name as NSString, seconds, total, first ?? -1,
                            seconds > 0 ? total / seconds : 0, now, peak))
            }
            if failure != nil { break }   // a failing take ends the run; `samples` holds that take's audio
        }
        if let output {
            // Never an empty file: a run that produced no audio (an error before any) writes nothing.
            if !samples.isEmpty {
                try WAVEncoder.data(samples: samples, sampleRate: Int(tts.sampleRate)).write(to: URL(fileURLWithPath: output))
            } else if failure == nil {
                failure = SynthesisError(.noSpeech, "no audio was produced")
            }
        } else {
            await player?.drain()
        }
        if let failure {
            note("error: \(failure.localizedDescription)" + (output != nil && samples.isEmpty ? " (no WAV written)" : ""))
            throw ExitCode.failure
        }
    }

    private func note(_ s: String) { FileHandle.standardError.write(Data((s + "\n").utf8)) }
}

/// Plays float chunks on the default output as they arrive.
final class StreamingPlayer: @unchecked Sendable {
    private let engine = AVAudioEngine()
    private let node = AVAudioPlayerNode()
    private let format: AVAudioFormat
    private var scheduled = 0
    private var done = 0
    private let lock = NSLock()

    init(sampleRate: Double) throws {
        guard let f = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1) else {
            throw ValidationError("audio format")
        }
        format = f
        engine.attach(node)
        engine.connect(node, to: engine.mainMixerNode, format: f)
        try engine.start()
        node.play()
    }

    func schedule(_ samples: [Float]) {
        guard !samples.isEmpty,
              let buf = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count)) else { return }
        buf.frameLength = AVAudioFrameCount(samples.count)
        samples.withUnsafeBufferPointer { buf.floatChannelData![0].update(from: $0.baseAddress!, count: samples.count) }
        lock.withLock { scheduled += 1 }
        node.scheduleBuffer(buf) { [weak self] in self?.lock.withLock { self?.done += 1 } }
    }

    func drain() async {
        while lock.withLock({ done < scheduled }) { try? await Task.sleep(nanoseconds: 50_000_000) }
        try? await Task.sleep(nanoseconds: 150_000_000)
        engine.stop()
    }
}

// MARK: - voices

struct Voices: AsyncParsableCommand {
    static let configuration = CommandConfiguration(abstract: "List a TTS model's stock voices.")

    @Option(help: "Path to the TTS .aimodel directory.")
    var model: String

    func run() async throws {
        let url = URL(fileURLWithPath: model)
        // The backend's registry row reads the voice index without specializing the graphs.
        let (_, entry) = try SynthesisRegistry.entry(model: url)
        for v in try entry.voices(url) {
            let style = v.style.isEmpty ? "" : " (\(v.style))"
            print("\(v.name.padding(toLength: 10, withPad: " ", startingAt: 0)) \(v.language.padding(toLength: 3, withPad: " ", startingAt: 0)) \(v.gender)\(style)")
        }
    }
}

/// (current, peak) physical footprint of this process in MB.
func memoryFootprint() -> (Double, Double) {
    var info = task_vm_info_data_t()
    var count = mach_msg_type_number_t(MemoryLayout<task_vm_info_data_t>.size / MemoryLayout<natural_t>.size)
    let kr = withUnsafeMutablePointer(to: &info) {
        $0.withMemoryRebound(to: integer_t.self, capacity: Int(count)) {
            task_info(mach_task_self_, task_flavor_t(TASK_VM_INFO), $0, &count)
        }
    }
    guard kr == KERN_SUCCESS else { return (-1, -1) }
    return (Double(info.phys_footprint) / 1_048_576, Double(info.ledger_phys_footprint_peak) / 1_048_576)
}
