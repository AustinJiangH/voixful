"""Golden data for the Swift unit tests (fixtures/zonos3_goldens.json): SuperBPE ids from the HF `tokenizers`
library, and prompt layouts from the upstream prompt plan (`zonos3.reference.synth.plan_prompt`).

  python -m zonos3_convert.goldens --out ../../fixtures/zonos3_goldens.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

TEXTS = [
    "The quick brown fox jumps over the lazy dog, and then it runs back home.",
    "Guten Morgen! Heute scheint die Sonne, und wir gehen zusammen in den Park.",
    "It costs $42,000 — or 3.14159 per unit (approx.)!!",
    "Bonjour, je m'appelle Gaspard. Ça va très bien, merci.",
    "今天天气很好，我们一起去公园吧。",
    "こんにちは、元気ですか？",
    "नमस्ते, आप कैसे हैं?",
    "안녕하세요, 만나서 반갑습니다.",
    "  multiple   spaces\tand\nnewlines  ",
    "<|endoftext|> special",
]
PROMPTS = [("Hello there.", "Wyatt", None), ("Guten Morgen!", "Liesel", 12)]


def main(argv=None) -> int:
    from tokenizers import Tokenizer

    from . import upstream as U
    from .reference import plan, request

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    tok = Tokenizer.from_file(str(U.LM_DIR / "tokenizer" / "superbpe8192.json"))
    lm = U.load_lm()
    prompts = []
    for text, voice, rate in PROMPTS:
        p = plan(lm, request(text, U.voice(voice), "en_us", 1, rate))
        prompts.append({"text": text, "voice": voice, "rate_bucket": rate,
                        "rows": p.cond.input_ids.tolist(), "speaker_row": p.cond.speaker_row,
                        "condition_start": p.cond.condition_token_start,
                        "condition_values": list(p.cond.condition_values)})
    doc = {"tokenizer": [{"text": t, "ids": tok.encode(t, add_special_tokens=False).ids} for t in TEXTS],
           "prompts": prompts}
    Path(args.out).write_text(json.dumps(doc, ensure_ascii=False, indent=0))
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
