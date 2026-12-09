"""Cohere Transcribe 2 (Nano / 2.0) -> single Core AI .aimodel.

Functions emitted:
  encode_<F>    : mel [1,128,F] + length -> cross-attention K/V for every decoder
                  layer (one function per mel window F, shared weights)
  step_cohere2  : one AR decoder step (self-attn K/V cache states)

Bundled in the asset dir: cohere2.json (geometry, prompt / language / mode ids,
window table), tokens.json (id -> base64 bytes for host detokenize) and
mel_filters.f32 (the processor's [128, 257] slaney filterbank, little-endian
float32) so the host mel is bit-for-bit the processor's.

Usage:
  python -m cohere2_convert.convert --model nano \\
      --output ~/repos/voixful-models/2026-12/cohere-transcribe-2.0-nano-palette8.aimodel \\
      [--windows 800,1600,3500] [--quantize none|palette4|palette6|palette8 (default palette8)] \\
      [--decoder-quantize same|none|palette4|palette6|palette8] [--check-wav a.wav ...]
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import time
from pathlib import Path

import numpy as np
import torch

from .models import (
    KV_CACHE_DTYPE_STR,
    MAX_SEQ,
    Cohere2CrossKVForCoreAI,
    Cohere2EncoderForCoreAI,
    Cohere2StepForCoreAI,
    calibrate_norm_scales,
    enc_frames,
)
from .pipeline import EOS, TorchPipeline
from .reference import LANGUAGES, MODES, load_model, load_wav, mel_filters, model_id, prompt_ids

DEFAULT_WINDOWS = [500, 800, 1200, 1800, 2600, 3500]   # mel frames: 5-35 s (35 s = upstream max_audio_clip_s)
DEFAULT_MODE = "clean"
PRESETS = {"palette4": "w4", "palette6": "w6", "palette8": "w8"}
_BYTE = re.compile(r"^<0x([0-9A-Fa-f]{2})>$")


def calibration_clips() -> list[str]:
    """fixtures/sample.wav + one upstream test clip per language (norm-scale
    calibration and palettization have no data dependence beyond this)."""
    from huggingface_hub import snapshot_download

    here = Path(__file__).resolve().parents[3]
    snap = Path(snapshot_download(model_id("nano"), allow_patterns=["tests/audio/*.wav"]))
    clips = sorted((snap / "tests" / "audio").glob("*.wav"))
    seen, picked = set(), []
    for c in clips:
        lang = c.name.split("_")[0]
        if lang not in seen:
            seen.add(lang)
            picked.append(str(c))
    return [str(here / "fixtures" / "sample.wav")] + picked


def lang_of(path: str) -> str | None:
    code = Path(path).name.split("_")[0]
    return {"cmn": "zh"}.get(code, code) if Path(path).parent.name == "audio" else "en"


def dump_token_table(processor, out_dir: Path) -> int:
    tok = processor.tokenizer
    vocab = len(tok)
    special = set(tok.all_special_ids)
    table = []
    for i in range(vocab):
        piece = tok.convert_ids_to_tokens(i)
        if i in special or piece is None:
            table.append("")
            continue
        m = _BYTE.match(piece)
        raw = bytes([int(m.group(1), 16)]) if m else piece.replace("▁", " ").encode("utf-8")
        table.append(base64.b64encode(raw).decode("ascii"))
    (out_dir / "tokens.json").write_text(json.dumps({"format": 1, "tokens_b64": table}))
    return vocab


def _palettize(module: torch.nn.Module, example_inputs: tuple, kind: str, workers: int,
               skip: list[str] = ()) -> None:
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    cfg = getattr(KMeansPalettizerConfig.presets, PRESETS[kind])()
    for name in skip:
        cfg.set_module_name(name, None)
    pp = KMeansPalettizer(module, cfg)
    pp.prepare(example_inputs=example_inputs, num_workers=workers)
    pp.finalize()   # in place (parametrized modules)


class _Conv1dHandle(torch.nn.Module):
    """Palettization handle for the encoder's Conv1d modules alone (shared
    objects, palettized in place). Never exported."""

    def __init__(self, convs: list[torch.nn.Conv1d]):
        super().__init__()
        self.convs = torch.nn.ModuleList(convs)

    def forward(self) -> torch.Tensor:
        return sum(c(torch.zeros(1, c.in_channels, 16)).sum() for c in self.convs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cohere2-convert")
    ap.add_argument("--model", default="nano", help="nano | 2.0 (or a HF repo id)")
    ap.add_argument("--output", required=False)
    ap.add_argument("--windows", default=",".join(map(str, DEFAULT_WINDOWS)))
    ap.add_argument("--quantize", choices=["none", "int8", "int8-b32", *PRESETS], default="int8-b32",
                    help="encoder (+ projector) weights: int8 per-channel / per-32-block (fast graph only), "
                         "or palettization")
    ap.add_argument("--encoder-graph", choices=["fast", "legacy"], default="fast",
                    help="fast: composite rms_norm / SDPA + fused weights, fp16 (fast_encoder.py); "
                         "legacy: the 0.5.0 primitive-op graph (models.Cohere2EncoderForCoreAI)")
    ap.add_argument("--timestamp-layout", choices=["split", "fused"], default="split",
                    help="with --alignment-heads (fast graph): split = encode_<F> also returns the heads' "
                         "inputs and heads_<F> live in timestamps.aimodel/ (no extra encoder functions); "
                         "fused = encode_ts_<F> functions (a second encoder graph per window)")
    ap.add_argument("--decoder-companion", action="store_true",
                    help="also write the fast decoder companion (decoder.aimodel/, see decoder.py) "
                         "into the asset")
    ap.add_argument("--decoder-quantize", choices=["same", "none", *PRESETS], default="same",
                    help="decoder palettization (incl. its cross-attention K/V projections)")
    ap.add_argument("--conv-quantize", choices=["auto", "same", "none", *PRESETS], default="auto",
                    help="encoder Conv1d modules (conv-module pointwise/depthwise); 'auto' = palette8 "
                         "when --quantize is palette6 (6-bit palettized Conv1d fails to specialize "
                         "on GPU/ANE: 'mps.permute' type inference), else same as --quantize")
    ap.add_argument("--check-wav", nargs="*", default=None,
                    help="post-palettize torch self-check clips (default: calibration clips)")
    ap.add_argument("--skip-check", action="store_true",
                    help="skip the torch self-check (slow with palettized modules: ~1.5 s/token on Nano; "
                         "check on device with parity.py instead)")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-export", action="store_true", help="palettize + self-check only")
    ap.add_argument("--alignment-heads", choices=["off", "none", *PRESETS], default="off",
                    help="word timestamps: also export encode_ts_<F> (encoder + alignment heads, see "
                         "alignment.py) with the heads at this precision; off = text only")
    args = ap.parse_args(argv)
    windows = sorted({int(w) for w in args.windows.split(",")})
    dec_q = args.quantize if args.decoder_quantize == "same" else args.decoder_quantize
    if dec_q.startswith("int8"):   # the legacy step_cohere2 decoder is palettized
        dec_q = "palette8"
    if not args.no_export:
        if not args.output:
            ap.error("--output is required unless --no-export")
        output_path = Path(args.output).expanduser()
        if output_path.exists():
            raise SystemExit(f"{output_path} exists — write to a new path (never overwrite in place)")

    model, processor = load_model(args.model)
    cfg = model.config
    filters = mel_filters(processor)
    t_max = enc_frames(windows[-1], cfg.encoder_config.subsampling_factor)
    pipe = TorchPipeline(model, windows, filters)
    clips = calibration_clips()

    # 1. fp16-safe RMSNorm pre-scales, from the fp32 activations.
    t0 = time.time()
    def _calib():
        for c in clips:
            pipe.transcribe_ids(load_wav(c), prompt_ids(processor, lang_of(c), DEFAULT_MODE), max_new=24)
    scales = calibrate_norm_scales(model, _calib)
    print(f"norm pre-scales: {sum(s > 1 for s in scales.values())}/{len(scales)} norms scaled, "
          f"max {max(scales.values()):g} ({time.time() - t0:.0f}s)")

    # The fast encoder owns fused COPIES of the weights: build it from the
    # calibrated fp32 model before anything is palettized in place.
    fast = args.encoder_graph == "fast"
    core = None
    if fast:
        from .fast_encoder import Cohere2FastEncodeFn, add_encode, build_core

        core = build_core(model, "float16")

    # 2. Palettize: decoder first (step graph + cross K/V projections), then the
    #    encoder + projector with the cross modules excluded.
    big = pipe.encoders[windows[-1]]
    if dec_q != "none":
        t0 = time.time()
        h = cfg.decoder_config
        ck = torch.zeros(h.num_hidden_layers, h.num_attention_heads, t_max, h.head_dim, dtype=torch.float16)
        _palettize(pipe.step, (torch.zeros(1, dtype=torch.int32), torch.tensor([5], dtype=torch.int32),
                               torch.tensor([t_max], dtype=torch.int32), ck, ck.clone()), dec_q, args.workers)
        _palettize(Cohere2CrossKVForCoreAI(model), (torch.zeros(1, 4, h.hidden_size),), dec_q, args.workers)
        print(f"palettized decoder ({dec_q}) in {time.time() - t0:.0f}s")
    conv_q = args.conv_quantize
    if conv_q == "auto":
        conv_q = "palette8" if args.quantize == "palette6" else "same"
    if conv_q == "same":
        conv_q = args.quantize
    if args.quantize.startswith("int8"):
        conv_q = "none"   # the k9 depthwise convs do not fit int8 blocks; they stay fp16
    if args.quantize.startswith("int8"):
        if not fast:
            ap.error("--quantize int8 needs --encoder-graph fast")
        from .fast_encoder import quantize_int8

        t0 = time.time()
        quantize_int8(Cohere2FastEncodeFn(core, windows[-1], t_max).eval(),
                      32 if args.quantize == "int8-b32" else None)
        print(f"int8 fast encoder in {time.time() - t0:.0f}s")
    elif args.quantize != "none" and fast:
        t0 = time.time()
        handle = Cohere2FastEncodeFn(core, windows[-1], t_max).eval()
        # subsampler Conv2d stays fp16 (small); the depthwise Conv1d follows --conv-quantize
        skip = [n for n, m in handle.named_modules() if isinstance(m, torch.nn.Conv2d)]
        convs = [n for n, m in handle.named_modules() if isinstance(m, torch.nn.Conv1d)]
        if conv_q != args.quantize:
            skip += convs
            if conv_q != "none":
                _palettize(_Conv1dHandle([handle.get_submodule(n) for n in convs]), (), conv_q, args.workers)
        _palettize(handle, (torch.zeros(1, handle.n_mels, handle.frames),
                            torch.tensor([handle.frames], dtype=torch.int32)), args.quantize, args.workers, skip=skip)
        print(f"palettized fast encoder ({args.quantize}; Conv1d {conv_q}) in {time.time() - t0:.0f}s")
    elif args.quantize != "none":
        t0 = time.time()
        skip = [f"cross.{i}.{p}" for i in range(cfg.decoder_config.num_hidden_layers)
                for p in ("q_proj", "k_proj", "v_proj", "o_proj")]
        convs = {n: m for n, m in big.named_modules() if isinstance(m, torch.nn.Conv1d)}
        if conv_q != args.quantize:
            skip += list(convs)
            if conv_q != "none":
                _palettize(_Conv1dHandle(list(convs.values())), (), conv_q, args.workers)
        _palettize(big, (torch.zeros(1, big.n_mels, big.frames), torch.tensor([big.frames], dtype=torch.int32)),
                   args.quantize, args.workers, skip=skip)
        print(f"palettized encoder ({args.quantize}; Conv1d {conv_q}) in {time.time() - t0:.0f}s")

    if args.alignment_heads != "off":
        from .alignment import palettize_heads

        palettize_heads(model, args.alignment_heads, args.workers)

    # 3. Self-check the compressed torch pipeline (the exact exported graphs).
    # (The fast encoder is not in this check: its quantized weights are Core AI
    # ops after finalize. Check it on device: parity.py --asset.)
    checks = args.check_wav if args.check_wav is not None else clips
    if (args.quantize != "none" or dec_q != "none") and not args.skip_check:
        for c in checks:
            t0 = time.time()
            ids = pipe.transcribe_ids(load_wav(c), prompt_ids(processor, lang_of(c), DEFAULT_MODE))
            text = processor.tokenizer.decode(ids, skip_special_tokens=True).strip()
            print(f"self-check [{lang_of(c)}] {Path(c).name} ({time.time() - t0:.1f}s, {len(ids)} tok): {text!r}")
            assert len(text) >= 4 and len(ids) < MAX_SEQ - 8, "compressed ASR collapsed — aborting"
    if args.no_export:
        return 0

    import coreai_torch

    from .export import export_encoder, export_step

    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    split = fast and args.alignment_heads != "off" and args.timestamp_layout == "split"
    ac = cfg.alignment_head_config
    for w in windows:
        t0 = time.time()
        if split:
            # encode_<F> also returns the two block outputs the heads read
            add_encode(converter, Cohere2FastEncodeFn(
                core, w, t_max, taps=(ac.word_timestamp_layer, ac.word_boundary_layer), tap_dtype=torch.float16
            ).eval(), f"encode_{w}", ["cross_k", "cross_v", "h_ts", "h_wb"])
        elif fast:
            add_encode(converter, Cohere2FastEncodeFn(core, w, t_max).eval(), f"encode_{w}", ["cross_k", "cross_v"])
        else:
            converter.add_exported_program(
                export_encoder(pipe.encoders[w]), entrypoint_name=f"encode_{w}",
                input_names=["mel", "length"], output_names=["cross_k", "cross_v"])
        manifest_windows.append({"mel_frames": w, "enc_frames": enc_frames(w)})
        print(f"exported encode_{w} (enc frames {enc_frames(w)}) {time.time() - t0:.0f}s")
    if split:
        pass   # heads_<F> go to the timestamps.aimodel companion (below)
    elif args.alignment_heads != "off" and fast:
        from .alignment import ALIGN_PREFIX, Cohere2FastEncodeTSFn

        for w in windows:
            t0 = time.time()
            ts = Cohere2FastEncodeTSFn(
                Cohere2FastEncodeFn(core, w, t_max, taps=(ac.word_timestamp_layer, ac.word_boundary_layer)).eval(),
                model).eval()
            add_encode(converter, ts.fn, f"{ALIGN_PREFIX}{w}",
                       ["cross_k", "cross_v", "ctc_logprobs", "boundary"], extra=ts)
            print(f"exported {ALIGN_PREFIX}{w} {time.time() - t0:.0f}s")
    elif args.alignment_heads != "off":
        from .alignment import add_timestamp_functions

        t0 = time.time()
        print(f"exported {add_timestamp_functions(converter, pipe.encoders, model)} {time.time() - t0:.0f}s")
    t0 = time.time()
    converter.add_exported_program(
        export_step(pipe.step), entrypoint_name="step_cohere2",
        input_names=["tok", "pos", "enc_len", "cross_k", "cross_v"],
        state_names=["k_cache", "v_cache"], output_names=["token"])
    print(f"exported step_cohere2 {time.time() - t0:.0f}s")

    t0 = time.time()
    ai_program = converter.to_coreai()
    if hasattr(ai_program, "optimize"):  # coreai-core < 1.0.0b3; b3+ optimizes on build
        ai_program.optimize()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai_program.save_asset(output_path)
    print(f"to_coreai + save {time.time() - t0:.0f}s")

    tok = processor.tokenizer
    d = cfg.decoder_config
    vocab = dump_token_table(processor, output_path)
    np.ascontiguousarray(filters, dtype="<f4").tofile(output_path / "mel_filters.f32")
    prefix = prompt_ids(processor, "en", DEFAULT_MODE)[:4]
    (output_path / "cohere2.json").write_text(json.dumps({
        "format": 1,
        "model_id": model_id(args.model),
        "eos_id": EOS,
        "max_seq": MAX_SEQ,
        "num_layers": d.num_hidden_layers,
        "heads": d.num_attention_heads,
        "kv_heads": d.num_key_value_heads,
        "head_dim": d.head_dim,
        "vocab": vocab,
        "kv_dtype": KV_CACHE_DTYPE_STR,
        "n_mels": cfg.encoder_config.num_mel_bins,
        "n_fft": processor.feature_extractor.n_fft,
        "win_length": processor.feature_extractor.win_length,
        "hop": processor.feature_extractor.hop_length,
        "preemphasis": processor.feature_extractor.preemphasis,
        "t_max": t_max,
        "encoder_quantize": args.quantize,
        "decoder_quantize": dec_q,
        "conv_quantize": conv_q if args.quantize != "none" else "none",
        "encoder_graph": args.encoder_graph,
        # decoder prompt = prompt_prefix + [mode id] + [language id or unklang]
        "prompt_prefix": prefix,
        "default_mode": DEFAULT_MODE,
        "mode_ids": {m: tok.convert_tokens_to_ids(f"<|{m}|>") for m in MODES},
        "language_ids": {lang: tok.convert_tokens_to_ids(f"<|{lang}|>") for lang in LANGUAGES},
        "unklang_id": tok.convert_tokens_to_ids("<|unklang|>"),
        "windows": manifest_windows,
    }, indent=1))
    if args.alignment_heads != "off":
        from .alignment import write_alignment_sidecars

        write_alignment_sidecars(output_path, model, processor, args.alignment_heads, split=split)
    if split:
        from .alignment import HEADS_COMPANION, build_heads_companion

        t0 = time.time()
        names = build_heads_companion(model, windows, output_path / HEADS_COMPANION)
        print(f"wrote {HEADS_COMPANION} ({len(names)} heads_<F>) {time.time() - t0:.0f}s")
    print(f"Wrote {output_path} (enc={args.quantize}, dec={dec_q}) + cohere2.json + tokens.json + mel_filters.f32")
    if args.decoder_companion:
        from .decoder import main as decoder_main

        decoder_main(["--model", args.model, "--output", str(output_path / "decoder.aimodel"),
                      "--windows", ",".join(map(str, windows))])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
