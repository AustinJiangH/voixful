// v2 Nemotron assets: NeMo's cache-aware chunk contract.
//
// Why: the legacy engine fed the encoder non-overlapping 128 / 72 / 32-frame mel
// chunks. NeMo's streaming encoder expects every chunk to start with the last
// 9 mel frames of the previous one (the pre-encode cache) and drops the 2
// subsampled frames those produce, so each legacy chunk lost 16 mel frames
// (160 ms) of new audio — on top of the whole-encoder palette4 weights, which
// moved the English encoder output by 78–95 % (relative L2) from the first
// chunk on. See convert/nemotron-streaming/README.md "v2 assets".
//
// The v2 converter exports `encode_<W>` functions with W = 9 + 8·(r+1)·k mel
// frames (tier [left, r], k sub-chunks; one call == k streaming steps) and
// documents them in nemotron.json. Live streaming uses the k = 1 window of the
// requested tier; batch transcription uses the large-k windows of the
// 1120 ms tier, so a 25 s clip is one or two encoder dispatches.

import CoreAI
import Foundation

/// Encoder functions of one v2 asset sharing ONE set of streaming caches.
actor NemotronV2Encoder {
    private let model: AIModel
    private var functions: [String: InferenceFunction] = [:]
    private var cacheLastChannel: NDArray
    private var cacheLastTime: NDArray
    private var cacheLastChannelLen: NDArray
    private let langId: NDArray?

    init(model: AIModel, config: NemotronAssetConfig, langId: NDArray?, preload: [String]) throws {
        self.model = model
        self.langId = langId
        cacheLastChannel = NDArray(shape: config.cacheLastChannelShape, scalarType: .float32)
        cacheLastTime = NDArray(shape: config.cacheLastTimeShape, scalarType: .float32)
        cacheLastChannelLen = NDArray(shape: [1], scalarType: .int32)
        for name in preload {
            guard let fn = try model.loadFunction(named: name) else { throw ASRError.missingFunction(name) }
            functions[name] = fn
        }
    }

    func ensureLoaded(_ name: String) throws {
        if functions[name] != nil { return }
        guard let fn = try model.loadFunction(named: name) else { throw ASRError.missingFunction(name) }
        functions[name] = fn
    }

    func forward(_ name: String, mel: NDArray, melLength: NDArray) async throws -> NDArray {
        try ensureLoaded(name)
        let fn = functions[name]!
        var states = InferenceFunction.MutableViews()
        states.insert(&cacheLastChannel, for: "cache_last_channel")
        states.insert(&cacheLastTime, for: "cache_last_time")
        states.insert(&cacheLastChannelLen, for: "cache_last_channel_len")
        var inputs: [String: NDArray] = ["mel_chunk": mel, "mel_length": melLength]
        if let langId { inputs["lang_id"] = langId }
        var outputs = try await fn.run(inputs: inputs, states: states)
        guard let enc = outputs.remove("enc_out")?.ndArray else { throw ASRError.missingOutput("enc_out") }
        return enc
    }

    func reset() {
        cacheLastChannel.zeroFloat32()
        cacheLastTime.zeroFloat32()
        cacheLastChannelLen.zeroInt32()
    }
}

/// Pure chunk bookkeeping (no Core AI): pending mel frames + the 9-frame
/// pre-encode tail. Frames are frame-major `[T × nMels]`.
struct NemotronChunker {
    let nMels: Int
    let preEncode: Int
    private(set) var pending: [Float] = []
    private var tail: [Float]
    /// True until the utterance's first chunk has been taken.
    private(set) var atStart = true

    init(nMels: Int = 128, preEncode: Int = 9) {
        self.nMels = nMels
        self.preEncode = preEncode
        tail = [Float](repeating: 0, count: nMels * preEncode)
    }

    var pendingFrames: Int { pending.count / nMels }

    mutating func reset() {
        pending.removeAll(keepingCapacity: true)
        tail = [Float](repeating: 0, count: nMels * preEncode)
        atStart = true
    }

    /// The utterance's first chunk (NeMo default streaming buffer): `melFrames`
    /// new frames, no pre-encode frames, nothing dropped.
    mutating func nextFirst(melFrames: Int, final: Bool) -> Chunk? {
        let have = pendingFrames
        guard atStart, have >= melFrames || (final && have > 0) else { return nil }
        let v = min(melFrames, have)
        var mel = [Float](repeating: 0, count: nMels * melFrames)
        pending.withUnsafeBufferPointer { pp in
            for t in 0..<v {
                for m in 0..<nMels { mel[m * melFrames + t] = pp[t * nMels + m] }
            }
        }
        var joined = [Float](repeating: 0, count: nMels * preEncode)   // zero-padded like NeMo
        joined.append(contentsOf: pending[0..<(v * nMels)])
        tail = Array(joined[(joined.count - preEncode * nMels)...])
        pending.removeFirst(v * nMels)
        atStart = false
        return Chunk(mel: mel, length: v, validOut: Self.validOut(melFrames: v, drop: 0), newFrames: v)
    }

    mutating func append(_ frames: [Float]) { pending.append(contentsOf: frames) }

    /// NeMo's causal subsampling length (floor(L/2)+1 per stride-2 stage) minus
    /// the 2 frames NeMo drops for the pre-encode cache.
    static func validOut(melFrames: Int, factor: Int = 8, drop: Int = 2) -> Int {
        var t = melFrames
        var f = factor
        while f > 1 { t = t / 2 + 1; f /= 2 }
        return max(0, t - drop)
    }

    struct Chunk {
        /// `[nMels × melFrames]` channel-major, ready for `[1, 128, W]`.
        var mel: [Float]
        /// Valid mel frames incl. the pre-encode frames (the `mel_length` input).
        var length: Int
        /// Encoder output frames to decode.
        var validOut: Int
        var newFrames: Int
    }

    /// Next chunk for a window of `melFrames` (`shift` new frames). A full
    /// chunk needs `shift` pending frames; with `final`, a shorter remainder is
    /// zero-padded and `length` / `validOut` mark the real part.
    mutating func next(melFrames: Int, shift: Int, final: Bool) -> Chunk? {
        let have = pendingFrames
        guard have >= shift || (final && have > 0) else { return nil }
        let v = min(shift, have)
        var mel = [Float](repeating: 0, count: nMels * melFrames)
        mel.withUnsafeMutableBufferPointer { dst in
            tail.withUnsafeBufferPointer { tp in
                for t in 0..<preEncode {
                    for m in 0..<nMels { dst[m * melFrames + t] = tp[t * nMels + m] }
                }
            }
            pending.withUnsafeBufferPointer { pp in
                for t in 0..<v {
                    for m in 0..<nMels { dst[m * melFrames + preEncode + t] = pp[t * nMels + m] }
                }
            }
        }
        // New pre-encode tail = the last `preEncode` frames of [tail | taken].
        var joined = tail
        joined.append(contentsOf: pending[0..<(v * nMels)])
        tail = Array(joined[(joined.count - preEncode * nMels)...])
        pending.removeFirst(v * nMels)
        atStart = false
        let length = preEncode + v
        return Chunk(mel: mel, length: length, validOut: Self.validOut(melFrames: length), newFrames: v)
    }
}

/// Everything the engine needs for a v2 asset.
final class NemotronV2Runtime {
    let mel: NemotronMel
    let encoder: NemotronV2Encoder
    var chunker: NemotronChunker
    let streamWindow: NemotronAssetConfig.EncodeWindow
    let firstWindows: [NemotronAssetConfig.EncodeWindow]
    let windows: [NemotronAssetConfig.EncodeWindow]
    var streamingStarted = false

    init(model: AIModel, modelURL: URL, config: NemotronAssetConfig, chunkSize: ChunkSize,
         langId: NDArray?) throws {
        guard let mel = NemotronMel(assetURL: modelURL) else {
            throw ASRError.modelLoadFailed("v2 Nemotron asset without a valid mel.json/mel.bin: \(modelURL.path)")
        }
        self.mel = mel
        self.windows = config.encodeWindows
        self.firstWindows = config.firstWindows
        let stream = Self.window(for: chunkSize, in: config.encodeWindows)
        self.streamWindow = stream
        self.chunker = NemotronChunker(nMels: mel.nMels, preEncode: config.preEncodeFrames)
        self.encoder = try NemotronV2Encoder(model: model, config: config, langId: langId,
                                             preload: [stream.name])
    }

    /// The k = 1 window for a requested chunk size: the exact trained tier, else
    /// the next larger one, else the largest.
    static func window(for chunkSize: ChunkSize,
                       in all: [NemotronAssetConfig.EncodeWindow]) -> NemotronAssetConfig.EncodeWindow {
        let singles = all.filter { $0.subChunks == 1 }.sorted { $0.rightContext < $1.rightContext }
        let want = chunkSize.attContextRight
        return singles.first { $0.rightContext >= want } ?? singles.last!
    }

    /// Windows a batch pass walks with: the large-k windows of the largest tier,
    /// or (an explicit smaller chunk size) that tier's k = 1 window.
    func batchWindows(chunkSize: ChunkSize?) -> [NemotronAssetConfig.EncodeWindow] {
        let rMax = windows.map(\.rightContext).max() ?? 13
        if let chunkSize {
            let w = Self.window(for: chunkSize, in: windows)
            if w.rightContext != rMax { return [w] }
        }
        return windows.filter { $0.rightContext == rMax }.sorted { $0.subChunks < $1.subChunks }
    }

    /// First-chunk function for a tier, if the asset has them (older v2 builds
    /// without them start with 9 zero pre-encode frames instead).
    func firstWindow(rightContext: Int) -> NemotronAssetConfig.EncodeWindow? {
        firstWindows.first { $0.rightContext == rightContext }
    }

    /// Host-side state; the encoder caches are reset separately (actor).
    func resetHost() {
        mel.reset()
        chunker.reset()
    }

    /// Channel-major chunk -> `[1, nMels, W]` NDArray.
    static func ndarray(_ chunk: NemotronChunker.Chunk, nMels: Int) -> (NDArray, NDArray) {
        let w = chunk.mel.count / nMels
        var a = NDArray(shape: [1, nMels, w], scalarType: .float32)
        var v = a.mutableView(as: Float.self)
        v.withUnsafeMutablePointer { p, _, _ in
            chunk.mel.withUnsafeBufferPointer { p.update(from: $0.baseAddress!, count: chunk.mel.count) }
        }
        var len = NDArray(shape: [1], scalarType: .int32)
        len.setInt32(at: 0, to: Int32(chunk.length))
        return (a, len)
    }
}
