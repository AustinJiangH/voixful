"""Upstream reference transcripts for the parity set: NeMo SALM, fp32, CPU, greedy.

  python -m canary_convert.parity_ref --clips <dir> --list <file> --out ref.json \
      [--bullets <clip>,<clip>]

ASR: `SALM.generate` with the published prompt ("Transcribe the following: <audio>"),
greedy (GenerationConfig defaults: do_sample False), max 256 new tokens.
Bullets: the format pass exactly as the engine runs it -- the LoRA adapter disabled
(pristine Qwen3-1.7B), prompt = fmt_pre + transcript ids + fmt_post + the pre-closed
think block, greedy, max 384 new tokens.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from .reference import FORMAT_PROMPT, load_model
from .verify import EOS, prompt_ids, split_at_placeholder

NO_THINK = [151667, 271, 151668, 271]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--clips", required=True)
    ap.add_argument("--list", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--bullets", default="")
    a = ap.parse_args(argv)
    torch.set_grad_enabled(False)
    model = load_model().float()
    names = [x.strip() for x in Path(a.list).read_text().splitlines() if x.strip()]
    res = {}
    for n in names:
        ids = model.generate(prompts=[[{"role": "user",
                                        "content": f"Transcribe the following: {model.audio_locator_tag}",
                                        "audio": [str(Path(a.clips) / n)]}]], max_new_tokens=256)[0].tolist()
        ids = [t for t in ids if t != EOS]
        res[n] = {"ids": ids, "text": model.tokenizer.ids_to_text(torch.tensor(ids))}
        print(n, res[n]["text"], flush=True)
    tag = model.tokenizer.token_to_id(model.audio_locator_tag)
    fpre, fpost = split_at_placeholder(prompt_ids(model, FORMAT_PROMPT + model.audio_locator_tag), tag)
    for n in filter(None, a.bullets.split(",")):
        slot = fpre + res[n]["ids"] + fpost + NO_THINK
        from nemo.collections.speechlm2.parts.pretrained import move_embedding
        with model.llm.disable_adapter(), move_embedding(model):
            emb = model.embed_tokens(torch.tensor([slot]))
            from transformers import GenerationConfig
            gc = GenerationConfig(bos_token_id=model.text_bos_id, eos_token_id=model.text_eos_id,
                                  pad_token_id=model.text_pad_id, max_new_tokens=384)
            out = model.llm.generate(inputs_embeds=emb, attention_mask=torch.ones(1, len(slot), dtype=torch.bool),
                                     generation_config=gc)[0].tolist()
        out = [t for t in out if t != EOS]
        res[n]["bullets_ids"] = out
        res[n]["bullets"] = model.tokenizer.ids_to_text(torch.tensor(out))
        print("BULLETS", n, res[n]["bullets"], flush=True)
    Path(a.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
