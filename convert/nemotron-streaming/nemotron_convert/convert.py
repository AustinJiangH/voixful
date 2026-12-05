"""Default: FP16. No coreai_opt invocation. The conditional quantization path runs only when --quantize is set."""

from __future__ import annotations

import argparse
from pathlib import Path

import coreai_torch
import torch

from .export import encoder_example_inputs, export_encoder, export_joiner, export_prediction
from .extract import extract_modules_from_nemo
from .models import (
    NemotronEncoderForCoreAI,
    NemotronJoinerForCoreAI,
    NemotronPredictionForCoreAI,
)

# English-only default. The 40-locale `nvidia/nemotron-3.5-asr-streaming-0.6b`
# (NeMo's `EncDecRNNTBPEModelWithPrompt`, nemo-toolkit >= 3.0.0 / NeMo 26.06)
# converts through the same pipeline: its language-prompt fusion is baked into
# the encode functions (extra `lang_id` input) and a `nemotron.json` sidecar is
# bundled so the runtime can tell the two assets apart.
DEFAULT_MODEL_ID = "nvidia/nemotron-speech-streaming-en-0.6b"
MULTILINGUAL_MODEL_ID = "nvidia/nemotron-3.5-asr-streaming-0.6b"
DEFAULT_OUTPUT = "./nemotron-streaming.aimodel"

# The three named functions packed into a single multi-function .aimodel.
ENCODE_FN = "encode"
PREDICT_STEP_FN = "predict_step"
JOIN_FN = "join"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="nemotron-convert",
        description=(
            "Convert nvidia/nemotron-speech-streaming-en-0.6b to a single Core AI "
            ".aimodel with three functions (encode, predict_step, join). "
            "FP16 default."
        ),
    )
    parser.add_argument("--model-id", default=DEFAULT_MODEL_ID)
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument(
        "--windows",
        default="32,72,128,256",
        help=(
            "Comma-separated encoder chunk lengths in mel frames (10 ms hop), "
            "each exported as its own fixed-shape program against the SHARED "
            "streaming caches. 128 is required (the canonical 'encode' — "
            "runtime back-compat contract); others become 'encode_<frames>'. "
            "Small windows are traced under their matching TRAINED att-context "
            "tier (32 -> [70,1] the 160 ms tier; 72 -> [70,6] the 560 ms "
            "tier); tracing a small chunk under the default [70,13] config "
            "produces garbage (valid_out_len bookkeeping assumes 112-mel "
            "chunks — measured WER collapse). 256 == batch-throughput chunk."
        ),
    )
    parser.add_argument(
        "--quantize",
        choices=["none", "int8", "int8-mmap", "palette4", "palette6"],
        default="none",
        help=(
            "Encoder weight compression. 'int8'/'int8-mmap' = "
            "INT8 linear weight-only (disk/bandwidth). 'palette4'/'palette6' = "
            "4/6-bit k-means palettization — the format Apple documents as the "
            "Neural Engine's runtime-memory + latency win (kept compressed, "
            "decompressed just-in-time). Prediction LSTM + joiner stay FP16."
        ),
    )
    parser.add_argument(
        "--palette-scope",
        choices=["all", "ff"],
        default="all",
        help=(
            "palette4/palette6 only: 'all' palettizes every encoder weight "
            "(English default); 'ff' palettizes only the conformer feed-forward "
            "Linears — needed for nvidia/nemotron-3.5-asr-streaming-0.6b, whose "
            "non-English output degrades under whole-encoder palette4."
        ),
    )
    args = parser.parse_args(argv)

    output_path = Path(args.output)

    # Build the INT8 weight-only quantizer BEFORE importing NeMo (coreai_opt's
    # pydantic models resolve cleanly only in a NeMo-free import state). Use the
    # official `QuantizerConfig.presets.w8()` recipe — data-free, weight-only,
    # op key 'weight'. See apple/coreai-optimization + WWDC26 session 325.
    quantize_encoder = None
    if args.quantize in ("int8", "int8-mmap"):
        from coreai_opt.quantization import ExecutionMode, Quantizer, QuantizerConfig

        mmap_dir = None
        if args.quantize == "int8-mmap":
            # mmap_dir requires eager mode, which also quantizes conv ops — they
            # need an explicit per-channel axis (axis=0 = output channels) that
            # the graph-mode preset resolves automatically but eager does not.
            from coreai_opt.quantization import (
                ModuleQuantizerConfig,
                QuantizationSpec,
            )
            from coreai_opt.quantization.spec.granularity import PerChannelGranularity

            wspec = QuantizationSpec(
                dtype=torch.int8, granularity=PerChannelGranularity(axis=0)
            )
            mqc = ModuleQuantizerConfig(
                op_input_spec=None,
                op_output_spec=None,
                op_state_spec={"weight": wspec},
                op_type_config=None,
                op_name_config=None,
                module_input_spec=None,
                module_output_spec=None,
                module_state_spec=None,
                qat_schedule=None,
            )
            qcfg = QuantizerConfig(global_config=mqc, execution_mode=ExecutionMode.EAGER)
            mmap_dir = output_path.parent / f"{output_path.name}.weights"
            mmap_dir.mkdir(parents=True, exist_ok=True)
        else:
            qcfg = QuantizerConfig.presets.w8()

        def quantize_encoder(enc):
            # Match export_encoder's fixed-shape example inputs (T=128).
            q = Quantizer(enc, qcfg)
            q.prepare(example_inputs=encoder_example_inputs(enc, 128))
            return q.finalize(mmap_dir=str(mmap_dir)) if mmap_dir else q.finalize()

    elif args.quantize in ("palette4", "palette6"):
        # K-means weight palettization (4/6-bit LUT). Apple's docs flag this as
        # the Neural Engine's runtime-memory format (weights stay low-bit,
        # converted on the fly layer-to-layer).
        from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

        _preset = {
            "palette4": KMeansPalettizerConfig.presets.w4,
            "palette6": KMeansPalettizerConfig.presets.w6,
        }[args.quantize]
        pcfg = _preset()
        # Nemotron 3.5 ASR: keep the tiny language-prompt MLP (~4.4M params)
        # unpalettized. Its first Linear's one-hot input columns ARE the
        # language conditioning; sharing 16 centroids per channel group with
        # the acoustic columns wrecks it (measured: es-ES auto -> Cyrillic
        # output, ja-JP -> empty). No-op for the English checkpoint.
        pcfg.module_name_configs = {r"prompt_kernel.*": None}
        if args.palette_scope == "ff":
            # Palettize ONLY the conformer feed-forward Linears (~2/3 of the
            # encoder's params); attention, conv modules, subsampling and the
            # prompt MLP stay FP16. Nemotron 3.5 ASR's multilingual output
            # collapses under whole-encoder palette4 (es/ja garbage or empty,
            # FP16 fine) and palette6 trips an MPSGraph conv lowering assert.
            pcfg.module_name_configs = {
                r".*feed_forward[12].*": pcfg.global_config,
            }
            pcfg.global_config = None

        def quantize_encoder(enc):
            p = KMeansPalettizer(enc, pcfg)
            p.prepare(example_inputs=encoder_example_inputs(enc, 128))
            return p.finalize()

    # Step (a): pull the raw nn.Modules out of the NeMo ASRModel.
    modules = extract_modules_from_nemo(args.model_id)

    # Step (b): build the three Core-AI-shaped wrappers.
    # VERIFY: d_model (open question). The wrapper defaults to 1024
    # (matching soniqo/speech-swift's cache shape). Once we inspect
    # modules["config"], pass the resolved value through here rather than relying on
    # the default.
    # Attention-cache length == trained left context: 70 frames for the English
    # checkpoint, 56 for Nemotron 3.5 ASR (att_context_size [56, *]).
    prompt = modules["prompt"]
    left_ctx = int(modules["encoder"].att_context_size[0])
    encoder_wrapper = NemotronEncoderForCoreAI(
        modules["encoder"],
        cache_channel_size=left_ctx,
        prompt_kernel=prompt["kernel"] if prompt else None,
        num_prompts=prompt["num_prompts"] if prompt else 128,
    )
    print(f"Encoder left context {left_ctx}; language prompt: {bool(prompt)}")
    prediction_wrapper = NemotronPredictionForCoreAI(modules["prediction"])
    joiner_wrapper = NemotronJoinerForCoreAI(modules["joiner"])

    encoder_wrapper.eval()
    prediction_wrapper.eval()
    joiner_wrapper.eval()

    # Step (b2): apply the INT8 weight-only quantizer to the encoder.
    if quantize_encoder is not None:
        encoder_wrapper = quantize_encoder(encoder_wrapper)
        print(f"Applied --quantize {args.quantize} (palette scope: {args.palette_scope}) to the encoder.")

    # Step (c): torch.export the shared modules; the encoder once per window.
    windows = sorted({int(w) for w in args.windows.split(",")})
    assert 128 in windows, "--windows must include 128 (the canonical 'encode' contract)"
    exported_prediction = export_prediction(prediction_wrapper)
    exported_joiner = export_joiner(joiner_wrapper)

    # Step (d): pack into one multi-function .aimodel.
    converter = coreai_torch.TorchConverter()

    # Per-window attention context: small windows use the checkpoint's TRAINED
    # tier whose chunk (+9-frame pre-encode cache) fits the window; >=128-mel
    # windows keep the checkpoint default [70, 13] (the 1120 ms tier). The
    # streaming caches are left-context-shaped (70) so all tiers share state.
    att_by_window = {32: [left_ctx, 1], 72: [left_ctx, 6]}
    # >=128-mel windows: the 1120 ms tier [left, 13]. Pinned explicitly — the
    # English checkpoint defaults to [70, 13], but Nemotron 3.5 ASR's default
    # is [56, 3] (the 320 ms tier), which would mis-trace the big windows.
    default_att = [left_ctx, 13]
    for w in windows:
        name = ENCODE_FN if w == 128 else f"{ENCODE_FN}_{w}"
        att = att_by_window.get(w, default_att)
        encoder_wrapper.inner.set_default_att_context_size(att)
        encoder_wrapper.inner.setup_streaming_params()
        if w > 128:
            # Larger-than-default chunks: keep the trained [70,13] attention
            # masks and 70-frame cache, but fix the chunk bookkeeping so the
            # graph returns ALL of the window's valid frames. Without this the
            # cfg's valid_out_len stays 14 (tuned to 112-mel chunks) and a
            # 256-mel chunk silently loses 16 of its 30 output frames —
            # measured as words dropped at every chunk boundary.
            enc_frames = w // 8
            cfg = encoder_wrapper.inner.streaming_cfg
            cfg.chunk_size = [w - 7, w]
            cfg.shift_size = [w - 7, w]
            cfg.valid_out_len = enc_frames
        print(f"Exporting encoder chunk window {w} frames (att_context={att}) -> function '{name}' ...")
        converter.add_exported_program(
            export_encoder(encoder_wrapper, chunk_frames=w),
            entrypoint_name=name,
            # English-only checkpoint: (mel_chunk, mel_length). Nemotron 3.5
            # ASR adds `lang_id` ([128] one-hot; prompt fusion baked in).
            input_names=["mel_chunk", "mel_length"] + (["lang_id"] if prompt else []),
            # Three streaming caches per the verified shapes; no `pre_cache` in
            # this checkpoint (see models.py header). All windows SHARE these
            # states — cache shapes derive from the left context, which is
            # window-invariant.
            state_names=[
                "cache_last_channel",
                "cache_last_time",
                "cache_last_channel_len",
            ],
            output_names=["enc_out"],
        )
    converter.add_exported_program(
        exported_prediction,
        entrypoint_name=PREDICT_STEP_FN,
        input_names=["prev_token"],
        state_names=["lstm_h", "lstm_c"],
        output_names=["pred_emb"],
    )
    converter.add_exported_program(
        exported_joiner,
        entrypoint_name=JOIN_FN,
        input_names=["enc_step", "pred_emb"],
        output_names=["logits"],
    )

    # Baked audio->mel preprocessor (batch path). NeMo's own preprocessor
    # doesn't survive torch.export; preproc_matmul re-expresses it with fixed
    # shapes + matmuls, parity-tested against the NeMo featurizer (7e-5).
    # Its presence flips the CLI/engine into the pipelined batch mode
    # (encode(N+1) overlapped with decode(N)).
    from .preproc_matmul import NemotronPreprocessorForCoreAI, audio_samples

    featurizer = modules["preprocessor"].featurizer
    featurizer.dither = 0.0
    # 128-frame canonical + a 256-frame variant pairing with encode_256 so the
    # batch path can halve its encoder invocations.
    for frames, name in [(128, "preprocess_audio"), (256, "preprocess_audio_256")]:
        n = audio_samples(frames)
        preproc_wrapper = NemotronPreprocessorForCoreAI(featurizer, out_frames=frames).eval()
        print(f"Exporting {name} (matmul mel, {n} samples -> [1,128,{frames}]) ...")
        exported_preproc = torch.export.export(
            preproc_wrapper,
            args=(
                torch.zeros(1, n, dtype=torch.float32),
                torch.tensor([n], dtype=torch.int32),
            ),
        ).run_decompositions(coreai_torch.get_decomp_table())
        converter.add_exported_program(
            exported_preproc,
            entrypoint_name=name,
            input_names=["audio", "audio_length"],
            output_names=["mel"],
        )

    # VERIFY: add_exported_program kwargs — confirm the exact keyword name for the
    # entrypoint (could be `name=` or positional) against the coreai_torch API once
    # installed. The WWDC 2026 "Dive into Core AI" session demonstrated multi-function
    # .aimodel packing.

    # Step (e): convert, framework-level optimize (no weight quantization), save.
    # `coreai_opt` is NOT invoked here. FP16 default.
    ai_program = converter.to_coreai()
    if hasattr(ai_program, "optimize"):  # coreai-core < 1.0.0b3; b3+ optimizes on build
        ai_program.optimize()
    if output_path.exists():
        # save_asset refuses to overwrite (FileExistsError on main.mlirb);
        # treat the output like any build artifact and replace it.
        import shutil
        shutil.rmtree(output_path)
        print(f"Replaced existing {output_path}")
    ai_program.save_asset(output_path)

    # Bundle the SentencePiece vocab inside the .aimodel so the runtime is
    # self-contained (StreamingASR reads <model>/pieces.txt first).
    pieces = list(modules["tokenizer"].vocab)
    # Fail-fast: the English-only Nemotron checkpoint has a 1024-token vocab. If a
    # model/tooling swap changes this, abort at convert time rather than shipping an
    # asset the Swift runtime later rejects (vocab mismatch vs the joiner's 1025-wide
    # logits = 1024 tokens + blank).
    # Nemotron 3.5 ASR: 13087 pieces (+ blank 13087).
    EXPECTED_VOCAB = 13087 if prompt else 1024
    assert len(pieces) == EXPECTED_VOCAB, (
        f"pieces.txt vocab mismatch: got {len(pieces)} pieces, expected "
        f"{EXPECTED_VOCAB} for {args.model_id}. "
        "A model or tokenizer swap changed the vocab — fix the architecture "
        "constants before shipping this asset."
    )
    (output_path / "pieces.txt").write_text("\n".join(pieces) + "\n", encoding="utf-8")
    print(f"Wrote {output_path}/pieces.txt ({len(pieces)} pieces) — self-contained.")

    if prompt:
        # Runtime contract for the multilingual asset (Sources/VoixfulEngine/
        # Nemotron/NemotronAssetConfig.swift). Absent == English defaults.
        import json

        enc = encoder_wrapper
        manifest = {
            "model_id": args.model_id,
            "language_prompt": True,
            "blank_id": len(pieces),
            "num_prompts": prompt["num_prompts"],
            "prompt_dictionary": prompt["dictionary"],
            "cache_last_channel_shape": list(enc.cache_last_channel.shape),
            "cache_last_time_shape": list(enc.cache_last_time.shape),
        }
        (output_path / "nemotron.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))
        print(f"Wrote {output_path}/nemotron.json ({len(prompt['dictionary'])} prompt keys).")

    print(
        f"Wrote {output_path} — a single Core AI multi-function .aimodel containing "
        f"the three named inference functions '{ENCODE_FN}', '{PREDICT_STEP_FN}', and "
        f"'{JOIN_FN}' at FP16 precision (no coreai_opt quantization applied)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
