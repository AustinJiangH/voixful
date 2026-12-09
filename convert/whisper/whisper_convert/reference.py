"""Upstream reference for parity: transformers fp32 Whisper, greedy, with the
Voixful engine's prompt and stop rule (see WhisperEngine.swift): prompt
[sot, <|lang|>, <|transcribe|>, <|notimestamps|>] (multilingual) or
[sot, <|notimestamps|>] (.en); each step takes the best text token (id < eot)
unless the <|endoftext|> logit is at least as large; at most `max_cache`
positions. Also `generate()` (HF's own greedy with its suppress lists) for
comparison.

  python -m whisper_convert.reference --model-id openai/whisper-base --out ref.json clips/*.wav [--language en]
"""

from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch


def load_audio(path: str) -> np.ndarray:
    out = subprocess.run(["ffmpeg", "-nostdin", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "-"],
                         capture_output=True, check=True).stdout
    return np.frombuffer(out, np.float32).copy()


@torch.no_grad()
def engine_greedy(model, feats: torch.Tensor, prompt: list[int], eot: int, max_cache: int = 224) -> list[int]:
    enc = model.model.encoder(feats).last_hidden_state
    ids = list(prompt)
    past = None
    out: list[int] = []
    cur = torch.tensor([ids])
    while len(ids) <= max_cache:
        r = model(encoder_outputs=(enc,), decoder_input_ids=cur, past_key_values=past, use_cache=True)
        past = r.past_key_values
        lg = r.logits[0, -1]
        best = int(torch.argmax(lg[:eot]))
        if lg[eot] >= lg[best]:
            break
        out.append(best)
        ids.append(best)
        cur = torch.tensor([[best]])
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-id", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--language", default="en", help="language code, or 'file' = from the clip name (FLEURS)")
    ap.add_argument("clips", nargs="+")
    a = ap.parse_args(argv)
    from transformers import WhisperForConditionalGeneration, WhisperProcessor

    proc = WhisperProcessor.from_pretrained(a.model_id)
    model = WhisperForConditionalGeneration.from_pretrained(a.model_id, torch_dtype=torch.float32).eval()
    tok = proc.tokenizer
    sot, eot = tok.convert_tokens_to_ids("<|startoftranscript|>"), tok.convert_tokens_to_ids("<|endoftext|>")
    nots = tok.convert_tokens_to_ids("<|notimestamps|>")
    multi = model.config.vocab_size >= 51865
    res = {}
    for c in a.clips:
        lang = a.language
        if lang == "file":
            lang = {"cmn": "zh"}.get(Path(c).name.split("_")[0], Path(c).name.split("_")[0])
        prompt = ([sot, tok.convert_tokens_to_ids(f"<|{lang}|>"), tok.convert_tokens_to_ids("<|transcribe|>"), nots]
                  if multi else [sot, nots])
        feats = proc(load_audio(c), sampling_rate=16000, return_tensors="pt").input_features
        ids = engine_greedy(model, feats, prompt, eot)
        res[Path(c).name] = {"ids": ids, "text": tok.decode(ids, skip_special_tokens=True), "lang": lang}
        print(Path(c).name, res[Path(c).name]["text"][:100], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
