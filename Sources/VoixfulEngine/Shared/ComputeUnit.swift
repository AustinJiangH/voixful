// Compute-unit placement for AIModel specialization.
//
// Default (env unset): every engine specializes for the GPU. Nothing lands on
// the Neural Engine unless you ask for it. Why: on macOS 27.3 (26C62) the ANE
// path aborts the process inside MPSGraph (`ANERegion.mm:445: ANE inference
// operation failed ... Code=-19`) on the Cohere Transcribe 2 assets. Before
// 27.3 the runtime ran our ".neuralEngine" placements on the same Metal path as
// ".gpu" (see convert/cohere-transcribe-2/README.md), so GPU is the placement
// every shipped asset was measured and validated on. It is also what the v2
// assets are built for (fp16 int8-b32 graphs, in-graph decode loops).
//
// Overrides:
// - `VOIXFUL_COMPUTE=gpu|cpu|ane` pins whole-model specialization to one unit.
// - `VOIXFUL_COMPUTE=auto` (or `default`) restores Core AI's auto-partitioned
//   placement (`SpecializationOptions.default`), which may put regions on the
//   ANE. This was the unset behaviour through 0.7.1; kept as an escape hatch for
//   benchmarking.
// - `VOIXFUL_COMPUTE_DECODE=...` places the decode-side second instance where
//   an engine has one (same values).
// Unrecognized values fall back to the default (GPU).
//
// Deliberate non-GPU defaults that remain: the Qwen3-ASR v1 (non-v2) audio
// encoder runs on the CPU (its fp16 accelerator embeds flip argmax), and the
// transducer / RNN-T decode loops run in Swift on the CPU (not Core AI).

import CoreAI
import Foundation

/// Where a specialization runs. Shared by every engine so the env parsing and
/// the default live in one place.
enum ComputeKind: Equatable, Sendable {
    case cpu, gpu, ane
    /// Core AI's auto-partitioned placement (`SpecializationOptions.default`);
    /// may use the ANE. Only reachable through an explicit env override.
    case auto

    /// The placement used when no env override is set. Never the ANE.
    static let `default`: ComputeKind = .gpu

    /// Parse an env value. nil when unset or unrecognized.
    init?(envValue: String?) {
        switch envValue?.trimmingCharacters(in: .whitespaces).lowercased() {
        case "cpu": self = .cpu
        case "gpu": self = .gpu
        case "ane", "neuralengine", "neural-engine": self = .ane
        case "auto", "default": self = .auto
        default: return nil
        }
    }

    var options: SpecializationOptions {
        switch self {
        case .cpu: return SpecializationOptions(preferredComputeUnitKind: .cpu)
        case .gpu: return SpecializationOptions(preferredComputeUnitKind: .gpu)
        case .ane: return SpecializationOptions(preferredComputeUnitKind: .neuralEngine)
        case .auto: return .default
        }
    }

    /// Whole-model placement: `VOIXFUL_COMPUTE`, else GPU.
    static func primary(
        env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ComputeKind {
        ComputeKind(envValue: env["VOIXFUL_COMPUTE"]) ?? .default
    }

    /// Explicit decode-side placement (`VOIXFUL_COMPUTE_DECODE`); nil when unset.
    static func decodeOverride(
        env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ComputeKind? {
        ComputeKind(envValue: env["VOIXFUL_COMPUTE_DECODE"])
    }

    /// Decode placement for engines with a separate decode instance:
    /// `VOIXFUL_COMPUTE_DECODE`, else `VOIXFUL_COMPUTE`, else GPU.
    static func decode(
        env: [String: String] = ProcessInfo.processInfo.environment
    ) -> ComputeKind {
        decodeOverride(env: env) ?? primary(env: env)
    }
}

/// Specialization options honoring the `VOIXFUL_COMPUTE` env override
/// (GPU when unset).
func specializationOptions() -> SpecializationOptions {
    ComputeKind.primary().options
}

/// Optional separate placement for the decode-side functions (transducer
/// predict/join; Cohere decoder) via `VOIXFUL_COMPUTE_DECODE=cpu|gpu|ane|auto`.
/// nil (unset) = share the primary model instance. The per-call math of the
/// tiny transducer heads is microseconds while an accelerator round-trip is
/// hundreds of µs, so CPU can win there (FluidAudio measured exactly this);
/// a second AIModel instance is the sanctioned per-function placement
/// workaround — Core AI has no per-function options API.
func decodeSpecializationOptions() -> SpecializationOptions? {
    ComputeKind.decodeOverride()?.options
}
