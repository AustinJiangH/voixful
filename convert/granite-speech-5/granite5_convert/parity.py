"""Parity: the static export wrappers (fp32 torch) vs the HF reference.

Checks (per wav):
  1. audio embeds — Granite5EncoderForCoreAI on a padded window vs HF
     get_audio_features on the unpadded clip (max abs diff over real rows);
  2. transcript — the full torch pipeline (embed / prefill / step, the exact
     host glue the Swift engine runs) vs HF generate, token for token.

Usage:
  python -m granite5_convert.parity --wav ../../fixtures/sample.wav [more.wav] \
      [--windows 600,1800]
"""

from __future__ import annotations

import argparse
import time

import torch

from .models import Granite5EncoderForCoreAI
from .pipeline import TorchPipeline, prompt_ids
from .reference import chat_prompt, load_model, load_wav, transcribe


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="granite5-parity")
    ap.add_argument("--wav", required=True, nargs="+")
    ap.add_argument("--windows", default="600,1800")
    args = ap.parse_args(argv)
    windows = sorted(int(w) for w in args.windows.split(","))

    model, processor = load_model()
    pre_ids, post_ids = prompt_ids(processor)
    print(f"pre_ids={pre_ids} post_ids={post_ids}")
    encs = {w: Granite5EncoderForCoreAI(model, w).eval() for w in windows}
    pipe = TorchPipeline(model, encs, pre_ids, post_ids)
    ok = True
    for path in args.wav:
        wav = load_wav(path)
        print(f"== {path} ({len(wav)/16000:.2f}s)")
        inputs = processor(chat_prompt(processor, "x"), wav.unsqueeze(0), return_tensors="pt")
        with torch.no_grad():
            ref_emb = model.get_audio_features(inputs["input_features"]).pooler_output
        mine, w = pipe.audio_embeds(wav)
        print(f"  window {w}: rows mine={mine.shape[1]} ref={ref_emb.shape[1]}")
        n = min(mine.shape[1], ref_emb.shape[1])
        d = (mine[:, :n] - ref_emb[:, :n]).abs()
        print(f"  audio embeds max|d|={d.max():.3e} mean|d|={d.mean():.3e} ref max={ref_emb.abs().max():.2f}")
        ok &= mine.shape[1] == ref_emb.shape[1]

        t0 = time.time()
        ref_text, ref_ids = transcribe(model, processor, wav)
        t1 = time.time()
        ids = pipe.transcribe_ids(wav)
        t2 = time.time()
        text = processor.tokenizer.decode(ids, skip_special_tokens=True)
        print(f"  HF     ({t1-t0:.1f}s): {ref_text!r}")
        print(f"  export ({t2-t1:.1f}s): {text!r}")
        same = ids == ref_ids
        print(f"  token-exact: {same}")
        ok &= same
    print("PARITY OK" if ok else "PARITY MISMATCH")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
