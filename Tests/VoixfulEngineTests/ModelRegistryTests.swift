// The bundled model registry (Resources/models.json) — decodes, and every entry
// obeys the schema invariants. Deterministic, no network, runs in CI always.

import XCTest
@testable import VoixfulEngine

final class ModelRegistryTests: XCTestCase {
    /// The bundled JSON decodes and is non-empty.
    func testBundledDecodes() throws {
        let registry = try ModelRegistry.load()
        XCTAssertFalse(registry.models.isEmpty, "registry should ship models")
        XCTAssertEqual(registry.schemaVersion, 1)
        // Seventeen entries: the 6 single-checkpoint backends (nemotron, granite,
        // turboctc, cohere, canary, granite5) + Nemotron 3.5 ASR (multilingual,
        // nemotron backend) + Parakeet v2/v3 + six Whisper variants (base,
        // base.en, small, large-v3-turbo, medium, large-v3) + Qwen3-ASR 0.6B/1.7B
        // + Cohere Transcribe 2 Nano/2.0 (cohere2 backend).
        XCTAssertEqual(registry.models.count, 19)
        // Every entry but the gated Cohere Transcribe 03-2026 is downloadable.
        XCTAssertEqual(registry.models.filter { $0.excludeFromDownloads }.map(\.id), ["cohere-transcribe-03-2026"])
    }

    /// `downloadDir` is set and expands its leading `~`.
    func testDownloadDirExpands() throws {
        let registry = try ModelRegistry.load()
        XCTAssertTrue(registry.downloadDir.hasPrefix("~"), "default dir is home-relative")
        let expanded = registry.downloadDirURL.path
        XCTAssertFalse(expanded.hasPrefix("~"), "downloadDirURL should expand ~")
        XCTAssertTrue(expanded.hasSuffix(".cache/voixful/models"))
    }

    /// Every `backend` is a valid `ModelBackend` rawValue.
    func testBackendsAreValid() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            XCTAssertNotNil(
                model.modelBackend,
                "\(model.id): backend '\(model.backend)' is not a ModelBackend rawValue"
            )
        }
    }

    /// accuracy and speed are within 0…10.
    func testScoresInRange() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            XCTAssertTrue((0...10).contains(model.accuracy), "\(model.id): accuracy out of range")
            XCTAssertTrue((0...10).contains(model.speed), "\(model.id): speed out of range")
        }
    }

    /// `singlePassWindowSeconds` is null iff `streaming` — and, when present,
    /// matches the backend's `ModelBackend.singlePassWindowSeconds`.
    func testWindowNullIffStreaming() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            if model.streaming {
                XCTAssertNil(model.singlePassWindowSeconds, "\(model.id): streaming ⇒ null window")
            } else {
                XCTAssertNotNil(model.singlePassWindowSeconds, "\(model.id): non-streaming ⇒ window")
            }
            // The window must agree with the core ModelBackend metadata.
            if let backend = model.modelBackend {
                XCTAssertEqual(
                    model.singlePassWindowSeconds,
                    backend.singlePassWindowSeconds,
                    "\(model.id): window disagrees with ModelBackend.\(backend.rawValue)"
                )
            }
        }
    }

    /// Ids are unique.
    func testIdsUnique() throws {
        let registry = try ModelRegistry.load()
        let ids = registry.models.map(\.id)
        XCTAssertEqual(Set(ids).count, ids.count, "duplicate model id(s): \(ids)")
    }

    /// Download repos are non-empty except for explicitly-excluded models.
    func testDownloadReposNonEmpty() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            if model.excludeFromDownloads {
                // Excluded (gated/local-only) models may omit a repo.
                continue
            }
            XCTAssertFalse(
                model.download.repo.isEmpty,
                "\(model.id): downloadable model must have a repo"
            )
            XCTAssertEqual(model.download.source, "huggingface", "\(model.id): unexpected source")
            XCTAssertFalse(model.download.assetName.isEmpty, "\(model.id): missing assetName")
        }
    }

    /// wer, when present, is non-negative; convertedSizeMB and params are set.
    func testMetadataSanity() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            if let wer = model.wer {
                XCTAssertGreaterThan(wer, 0, "\(model.id): WER should be positive")
            }
            XCTAssertGreaterThan(model.convertedSizeMB, 0, "\(model.id): size should be positive")
            XCTAssertFalse(model.params.isEmpty, "\(model.id): params should be set")
            XCTAssertFalse(model.languages.isEmpty, "\(model.id): needs at least one language")
        }
    }

    /// Exactly one model is flagged as the default download.
    func testExactlyOneDefaultDownload() throws {
        let registry = try ModelRegistry.load()
        let defaults = registry.models.filter(\.isDefaultDownload)
        XCTAssertEqual(defaults.count, 1, "expected exactly one default download")
        // Nemotron: native streaming, lowest latency — the sensible default.
        XCTAssertEqual(registry.defaultDownload?.id, "nemotron-speech-streaming-en-0.6b")
    }

    /// The embedded `scoring` buckets are present and non-empty — the data
    /// carries its own derivation rules (mirrored in Resources/README.md).
    func testScoringPresent() throws {
        let registry = try ModelRegistry.load()
        let scoring = try XCTUnwrap(registry.scoring, "registry should embed scoring buckets")
        XCTAssertFalse(scoring.accuracyByWER.isEmpty, "accuracyByWER buckets missing")
        XCTAssertFalse(scoring.speedByPass.isEmpty, "speedByPass buckets missing")
    }

    /// Every `accuracy` is exactly the score the embedded WER buckets derive from
    /// that model's `wer` — accuracy is DERIVED, never hand-picked.
    func testAccuracyMatchesDocumentedBuckets() throws {
        let registry = try ModelRegistry.load()
        let buckets = try XCTUnwrap(registry.scoring?.accuracyByWER)
        // Ascending by maxWER: the tightest bucket the WER fits wins.
        let sorted = buckets.sorted { $0.maxWER < $1.maxWER }
        for model in registry.models {
            // No leaderboard WER -> the "(worse / unknown)" bucket, i.e. the
            // catch-all (largest maxWER) score — never a hand-picked estimate.
            guard let wer = model.wer else {
                XCTAssertEqual(
                    model.accuracy, sorted.last?.score,
                    "\(model.id): no WER, so accuracy must be the unknown bucket's score")
                continue
            }
            let expected = sorted.first { wer <= $0.maxWER }?.score
            XCTAssertEqual(
                model.accuracy, expected,
                "\(model.id): accuracy \(model.accuracy) != bucket for WER \(wer) (expected \(expected.map(String.init) ?? "nil"))"
            )
        }
    }

    /// Native-streaming models take the streaming speed bucket's score; that
    /// bucket exists and is the top score (10).
    func testStreamingSpeedMatchesBucket() throws {
        let registry = try ModelRegistry.load()
        let streamingBucket = try XCTUnwrap(
            registry.scoring?.speedByPass.first { $0.tier == "native-streaming" },
            "expected a native-streaming speed bucket"
        )
        for model in registry.models where model.streaming {
            XCTAssertEqual(
                model.speed, streamingBucket.score,
                "\(model.id): streaming model should take the native-streaming speed score"
            )
        }
    }

    /// Every window agrees with the core `ModelBackend` metadata for its backend —
    /// and every backend actually parses (so this is a real check, not a skip).
    func testWindowMatchesBackendForEveryEntry() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            let backend = try XCTUnwrap(
                model.modelBackend,
                "\(model.id): backend '\(model.backend)' is not a ModelBackend rawValue"
            )
            XCTAssertEqual(
                model.singlePassWindowSeconds, backend.singlePassWindowSeconds,
                "\(model.id): window disagrees with ModelBackend.\(backend.rawValue)"
            )
        }
    }

    /// Every shipped install asset is a v2 build named `<id>-v2.aimodel`; the only
    /// `<id>-palette4.aimodel` left is the gated Cohere Transcribe 03-2026, which is
    /// not redistributed. The v2 builds: Cohere
    /// Transcribe 2 (int8 fused-op encoder, fp16 decoder companion, timestamp
    /// heads — convert/cohere-transcribe-2/README.md), Parakeet v2/v3 (fp16
    /// int8-b32 fused-op encoder + CPU decode sidecar — convert/parakeet-tdt),
    /// Whisper Large v3 Turbo (cross K/V once, 8 decoder steps per
    /// dispatch, prompt prefill — convert/whisper) and Whisper Base / Base
    /// English (the same with the whole decode as one in-graph while loop,
    /// convert/whisper `--graph v3`), Whisper Small / Medium / Large v3 (`--graph v4`:
    /// the loop with custom Metal attention kernels), Granite TurboCTC / NAR (fp16, int8-b32, no decode loop) and Granite Speech
    /// 5.0 2B (prefill + the whole greedy decode as one in-graph while loop), Qwen3-ASR 0.6B / 1.7B
    /// (convert/qwen3-asr `--graph v4`: right-sized prefills, one two-level decode loop, int8 LLM),
    /// Nemotron Streaming / Nemotron 3.5 (convert/nemotron-streaming `convert_v2`: NeMo's
    /// cache-aware chunk contract, fp16 encoder with int8-b32 feed-forward/conv weights),
    /// Canary-Qwen 2.5B (convert/canary-qwen `convert_v2`: FastConformer int8 encoder, right-sized
    /// prefills, one two-level decode loop shared by the ASR and `--bullets` passes).
    static let v2Models: Set<String> = [
        "parakeet-tdt-0.6b-v2", "parakeet-tdt-0.6b-v3", "whisper-large-v3-turbo",
        "whisper-base", "whisper-base.en", "granite-speech-5.0-470m-turboctc",
        "granite-speech-4.1-2b-nar", "granite-speech-5.0-2b",
        "whisper-small", "whisper-medium", "whisper-large-v3",
        "qwen3-asr-0.6b", "qwen3-asr-1.7b",
        "nemotron-speech-streaming-en-0.6b", "nemotron-3.5-asr-streaming-0.6b",
        "canary-qwen-2.5b",
    ]

    func testAssetNameFollowsConvention() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            let bits = model.backend == "cohere2" || Self.v2Models.contains(model.id) ? "v2" : "palette4"
            XCTAssertEqual(
                model.download.assetName, "\(model.id)-\(bits).aimodel",
                "\(model.id): assetName should be '<id>-\(bits).aimodel'"
            )
        }
    }

    /// Every model carries its upstream release day as a valid `YYYY-MM-DD`
    /// that is not in the future.
    func testReleaseDatesValid() throws {
        let registry = try ModelRegistry.load()
        for model in registry.models {
            let raw = try XCTUnwrap(model.releaseDate, "\(model.id): missing releaseDate")
            XCTAssertEqual(raw.count, 10, "\(model.id): releaseDate must be YYYY-MM-DD")
            let date = try XCTUnwrap(model.releaseDateValue, "\(model.id): unparseable releaseDate '\(raw)'")
            XCTAssertLessThan(date, Date(), "\(model.id): releaseDate is in the future")
        }
    }

    /// A default download is always resolvable.
    func testDefaultDownloadResolves() throws {
        let registry = try ModelRegistry.load()
        XCTAssertNotNil(registry.defaultDownload, "a default download must be resolvable")
    }

    /// `ModelRegistry.bundled` (the trapping accessor) resolves.
    func testBundledAccessor() {
        XCTAssertFalse(ModelRegistry.bundled.models.isEmpty)
    }
}
