"""Canary-Qwen 2.5B -> `<id>-v2.aimodel` (fast_v2.py graphs; see the README "v2").

  python -m canary_convert.convert_v2 --output ~/repos/voixful-models/2026-12/canary-qwen-2.5b-v2.aimodel
"""

from __future__ import annotations

import argparse
import gc
import json
from pathlib import Path

import torch

from . import fast_v2 as F2
from .convert import _dump_token_table
from .reference import FORMAT_PROMPT, MODEL_ID, load_model
from .verify import prompt_ids, split_at_placeholder

WINDOWS = [1000, 2000, 3000, 4000]
FMT_BUCKETS = [160, 320]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output", required=True)
    ap.add_argument("--windows", default=",".join(map(str, WINDOWS)))
    ap.add_argument("--fmt-buckets", default=",".join(map(str, FMT_BUCKETS)))
    ap.add_argument("--qv", choices=["cond", "both", "asr"], default="cond")
    ap.add_argument("--enc-weights", choices=["int8", "fp16"], default="int8")
    ap.add_argument("--block-rows", type=int, default=16)
    a = ap.parse_args(argv)
    out = Path(a.output).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists -- write to a new path")
    windows = sorted(int(w) for w in a.windows.split(","))
    fbs = sorted(int(b) for b in a.fmt_buckets.split(",")) if a.qv != "asr" else []
    torch.set_grad_enabled(False)

    import coreai_torch
    from parakeet_convert.models import use_fast_graph

    model = load_model().float().eval()
    tag = model.tokenizer.token_to_id(model.audio_locator_tag)
    asr_pre, asr_post = split_at_placeholder(prompt_ids(model, f"Transcribe the following: {model.audio_locator_tag}"), tag)
    fmt_pre, fmt_post = split_at_placeholder(prompt_ids(model, FORMAT_PROMPT + model.audio_locator_tag), tag)
    tok = model.tokenizer
    from .extract import extract_modules
    mods = extract_modules(model)
    del model
    gc.collect()
    vocab = mods["llm_asr"].config.vocab_size

    enc = mods["encoder"]
    print(f"fast graph: {use_fast_graph(enc, windows[-1])} layers")
    enc = enc.half().eval()
    proj = mods["proj"].half().eval()
    big = F2.CanaryEncodeForCoreAI(enc, proj, windows[-1]).eval()
    if a.enc_weights == "int8":
        big = F2.fast.quantize_int8_b32(big, F2.encode_example(big))
    enc, proj = big.encoder, big.proj

    lm = F2.build_lm(mods["llm_asr"], mods["llm_plain"]).eval().half()
    del mods
    gc.collect()
    lm = F2.quantize_lm(lm)
    print("int8-b32 quantized", flush=True)

    F2.fast._patch_branch_conversion()
    conv = coreai_torch.TorchConverter()
    S = {w: w // 8 for w in windows}
    bmax = max([len(asr_pre) + S[windows[-1]] + len(asr_post)] + fbs)
    man_windows = []
    for w in windows:
        e = F2.CanaryEncodeForCoreAI(enc, proj, w).eval()
        F2.fast.add_fn(conv, e, F2.encode_example(e), f"encode_{w}", ["mel", "mel_length"], ["audio_embeds"])
        p = F2.fast3.FastQ3PrefillForCoreAI(lm, S[w], asr_pre, asr_post, bmax).eval()
        F2.fast.add_fn(conv, p, F2.fast3.prefill_example(p), f"prefill_cq_{w}", F2.fast3.PREFILL_INPUTS,
                       F2.fast3.PREFILL_OUTPUTS)
        man_windows.append({"mel_frames": w, "audio_len": S[w], "asr_bucket": p.B})
        print(f"window {w}: audio rows {S[w]}, prompt {p.B} (kv padded to {bmax})", flush=True)
    lm_plain = F2.plain_view(lm) if fbs else None
    for b in fbs:
        p = F2.CanaryFmtPrefillForCoreAI(lm_plain, b, bmax).eval()
        F2.fast.add_fn(conv, p, F2.fmt_prefill_example(p), f"prefill_cqfmt_{b}", F2.FMT_INPUTS, F2.fast3.PREFILL_OUTPUTS)
        print(f"fmt bucket {b}", flush=True)
    loop = F2.CanaryLoop(lm, bmax, F2.MAX_NEW, F2.EOS_IDS, blk=a.block_rows, qv=a.qv).eval()
    F2.fast.add_fn(conv, loop, F2.loop_example(loop), "decode_cq", F2.LOOP_INPUTS, F2.LOOP_OUTPUTS)
    conv.register_custom_kernels(list(F2.fast3.KERNELS.values()))
    prog = conv.to_coreai()
    out.parent.mkdir(parents=True, exist_ok=True)
    prog.save_asset(out)
    (out / "canary.json").write_text(json.dumps({
        "format": 1,
        "graph": "v2",
        "model_id": MODEL_ID,
        "eos_id": F2.EOS_IDS[0],
        "max_seq": bmax + F2.MAX_NEW,
        "max_new_tokens": F2.MAX_NEW,
        "embed_n": 0,
        "kv_dtype": "float16",
        "weights": "int8-b32" + ("" if a.enc_weights == "int8" else "+enc-fp16"),
        "qv": a.qv,
        "block_rows": a.block_rows,
        "asr_pre_ids": asr_pre,
        "asr_post_ids": asr_post,
        "fmt_pre_ids": fmt_pre,
        "fmt_post_ids": fmt_post,
        "fmt_buckets": fbs,
        "windows": man_windows,
    }, indent=1))
    _dump_token_table(tok, out, vocab)
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
