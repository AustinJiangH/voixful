"""Cohere Transcribe 2 fast decoder -> companion `decoder.aimodel`.

The engine's fast decode path: `decode_k<K>` functions (K greedy decoder steps
per dispatch, K/V caches as plain inputs and the K new rows as outputs) built
from Core AI composite ops (`rms_norm`, `scaled_dot_product_attention`) with
fp16 weights and activations — see `Cohere2FastDecodeForCoreAI` and the README's
"Decoder speed" section for the measurements behind each choice.

It is a separate asset that lives INSIDE the main `.aimodel` directory as
`decoder.aimodel/`, so an existing asset gains the fast decoder without
re-exporting (and re-palettizing) its encoder: the encoder functions, their
cross-attention K/V and therefore every transcript's encoder side stay
bit-identical. `Cohere2Engine` uses `decoder.aimodel` when present and falls
back to the asset's own `step_cohere2` otherwise.

Usage:
  python -m cohere2_convert.decoder --model nano \\
      --output ~/repos/voixful-models/2026-12/<asset>.aimodel/decoder.aimodel [--unroll 8]
"""

from __future__ import annotations

import argparse
import copy
import json
import time
from pathlib import Path

import torch

from .convert import DEFAULT_MODE, calibration_clips, lang_of
from .export import add_fast_decode, add_prefill
from .models import (PRESCALE_ATTR, Cohere2FastDecodeForCoreAI, Cohere2FusedDecodeForCoreAI,
                     Cohere2PrefillDecodeForCoreAI,
                     calibrate_norm_scales, enc_frames)
from .pipeline import TorchPipeline
from .reference import load_model, load_wav, mel_filters, prompt_ids

DEFAULT_WINDOWS = [500, 800, 1200, 1800, 2600, 3500]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cohere2-decoder")
    ap.add_argument("--model", default="nano", help="nano | 2.0 (or a HF repo id)")
    ap.add_argument("--output", required=True, help=".../<asset>.aimodel/decoder.aimodel")
    ap.add_argument("--unroll", default="8", help="comma list of K for decode_k<K>")
    ap.add_argument("--dtype", choices=["float16", "float32"], default="float16",
                    help="decoder weights + activations (the K/V caches are fp16 either way)")
    ap.add_argument("--graph", choices=["fused", "composite"], default="fused",
                    help="fused: + fused q/k/v, gate/up and q/k-norm weights (Cohere2FusedDecodeForCoreAI); "
                         "composite: the 0.5.1 graph (Cohere2FastDecodeForCoreAI)")
    ap.add_argument("--prefill", default="6",
                    help="prompt length P for prefill_p<P>k<K> (the prompt in one parallel pass + K steps, "
                         "K = the largest --unroll; fused graph only); 0 = none")
    ap.add_argument("--windows", default=",".join(map(str, DEFAULT_WINDOWS)),
                    help="the MAIN asset's windows (fixes the cross K/V length)")
    args = ap.parse_args(argv)
    out = Path(args.output).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists — write to a new path (never overwrite in place)")
    windows = sorted({int(w) for w in args.windows.split(",")})
    unrolls = sorted({int(k) for k in args.unroll.split(",") if int(k) > 0})

    model, processor = load_model(args.model)
    t_max = enc_frames(windows[-1], model.config.encoder_config.subsampling_factor)
    pipe = TorchPipeline(model, windows, mel_filters(processor))
    clips = calibration_clips()

    # Same fp16-safe RMSNorm pre-scales as convert.py (deterministic: same
    # clips, same fp32 activations).
    t0 = time.time()
    calibrate_norm_scales(model, lambda: [
        pipe.transcribe_ids(load_wav(c), prompt_ids(processor, lang_of(c), DEFAULT_MODE), max_new=24)
        for c in clips])
    print(f"norm pre-scales calibrated ({time.time() - t0:.0f}s)")

    # fp16 weights + activations (the pre-scales keep RMSNorm inside fp16 range;
    # the composite rms_norm accumulates in fp32), or fp32 for both.
    if args.dtype == "float16":
        dec_model = copy.deepcopy(model).half()
        for (_, src), (_, dst) in zip(model.named_modules(), dec_model.named_modules()):
            if hasattr(src, PRESCALE_ATTR):
                setattr(dst, PRESCALE_ATTR, getattr(src, PRESCALE_ATTR))
    else:
        dec_model = model

    import coreai_torch

    converter = coreai_torch.TorchConverter()
    for k in unrolls:
        t0 = time.time()
        cls = Cohere2FusedDecodeForCoreAI if args.graph == "fused" else Cohere2FastDecodeForCoreAI
        wrapper = cls(dec_model, t_max, k).eval()
        add_fast_decode(converter, wrapper.half() if args.dtype == "float16" else wrapper, f"decode_k{k}")
        print(f"staged decode_k{k} {time.time() - t0:.0f}s")
    prefill = int(args.prefill) if args.graph == "fused" else 0
    if prefill:
        t0 = time.time()
        k = unrolls[-1]
        wrapper = Cohere2PrefillDecodeForCoreAI(dec_model, t_max, k, prefill).eval()
        add_prefill(converter, wrapper.half() if args.dtype == "float16" else wrapper, f"prefill_p{prefill}k{k}")
        print(f"staged prefill_p{prefill}k{k} {time.time() - t0:.0f}s")
    t0 = time.time()
    program = converter.to_coreai()
    if hasattr(program, "optimize"):
        program.optimize()
    out.parent.mkdir(parents=True, exist_ok=True)
    program.save_asset(out)
    (out / "decoder.json").write_text(json.dumps({
        "format": 1,
        "unroll": unrolls,
        "dtype": args.dtype,
        "t_max": t_max,
        "ops": "composite (rms_norm, scaled_dot_product_attention)",
        "graph": args.graph,
        "prefill": [prefill, unrolls[-1]] if prefill else None,
    }, indent=1))
    print(f"to_coreai + save {time.time() - t0:.0f}s; wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
