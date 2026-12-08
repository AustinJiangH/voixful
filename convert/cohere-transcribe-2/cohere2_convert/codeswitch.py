"""Language auto-detection and code-switching evaluation: auto vs explicit
language, on upstream transformers and on-device (the `voixful` CLI).

Clip sets (written to --out with a refs.json):
  * inter  — two upstream FLEURS test clips of different languages concatenated
             (0.4 s gap) into one ~20 s utterance; reference = both human refs.
  * intra  — intra-sentence code-switching synthesized with macOS `say` using
             the same "Eddy" voice in each language (one bilingual-sounding
             speaker), segments joined with a 0.12 s gap.
  * short  — monolingual `say` phrases of ~1-3 s in nine languages (auto is
             documented to degrade under ~4 s).
  * prefix — growing prefixes (1, 2, 3, 4, 6, 8, 12 s) of the inter clips: what
             the live transcriber's refreshes see while the utterance grows.

Conditions: `auto` (`<|unklang|>`; CLI `--language auto`), `explicit` (the
clip's first / only language) and, for mixed clips, `second` (the other one).
Metric: mixed error rate — WER over words, with Han / kana characters counted
as one token each (CER-like for zh / ja), after NFKC, lowercasing and
punctuation removal.

Usage:
  python -m cohere2_convert.codeswitch --model nano --out /tmp/cs \\
      [--asset <x>.aimodel --voixful ../../.build/release/voixful] [--no-hf] [--sets inter,intra,short,prefix]
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import tempfile
import unicodedata
from pathlib import Path

import numpy as np

from .parity import LOCALES, clips_and_refs, run_cli
from .reference import load_model, load_wav

SR = 16000
VOICE = {"en": "Eddy (English (US))", "de": "Eddy (German (Germany))", "fr": "Eddy (French (France))",
         "es": "Eddy (Spanish (Spain))", "it": "Eddy (Italian (Italy))", "pt": "Eddy (Portuguese (Brazil))",
         "zh": "Eddy (Chinese (China mainland))", "ja": "Eddy (Japanese (Japan))",
         "ko": "Eddy (Korean (South Korea))"}

INTRA = [  # (id, [(lang, text), ...])
    ("en-de", [("en", "I told my colleague"), ("de", "dass wir morgen früh anfangen"), ("en", "and he agreed.")]),
    ("es-en", [("es", "Mañana tengo una reunión con"), ("en", "the marketing team"), ("es", "a las diez.")]),
    ("zh-en", [("zh", "我们今天下午开会讨论"), ("en", "the quarterly budget"), ("zh", "然后再决定。")]),
    ("fr-en", [("fr", "Je pense que"), ("en", "the new design looks great"), ("fr", "mais il faut le tester.")]),
    ("ja-en", [("ja", "明日の会議は"), ("en", "at three o'clock"), ("ja", "に変更になりました。")]),
    ("de-en", [("de", "Kannst du mir bitte"), ("en", "the latest sales report"), ("de", "bis heute Abend schicken?")]),
    ("pt-en", [("pt", "Eu vou terminar o"), ("en", "pull request"), ("pt", "hoje à noite.")]),
    ("ko-en", [("ko", "오늘 저녁에"), ("en", "the project demo"), ("ko", "를 준비해야 해요.")]),
    ("it-en", [("it", "Ho mandato il file a"), ("en", "the whole engineering team"), ("it", "stamattina.")]),
    ("en-es", [("en", "We should book the restaurant,"), ("es", "porque los sábados siempre está lleno.")]),
]

SHORT = [  # (lang, ~1 s text, ~3 s text)
    ("en", "See you tomorrow.", "Please send me the report before the meeting."),
    ("de", "Bis morgen früh.", "Bitte schick mir den Bericht vor dem Treffen."),
    ("fr", "À demain matin.", "Envoie-moi le rapport avant la réunion, s'il te plaît."),
    ("es", "Hasta mañana.", "Por favor, envíame el informe antes de la reunión."),
    ("it", "A domani mattina.", "Per favore, mandami il rapporto prima della riunione."),
    ("pt", "Até amanhã cedo.", "Por favor, me envie o relatório antes da reunião."),
    ("zh", "明天见。", "请在开会之前把报告发给我。"),
    ("ja", "また明日。", "会議の前にレポートを送ってください。"),
    ("ko", "내일 봐요.", "회의 전에 보고서를 보내 주세요."),
]

INTER = [("en", "de"), ("fr", "es"), ("en", "zh"), ("ja", "en"), ("ar", "en"), ("it", "pl"), ("ko", "fr")]
PREFIX_S = [1, 2, 3, 4, 6, 8, 12]


def _say(lang: str, text: str) -> np.ndarray:
    with tempfile.TemporaryDirectory() as d:
        out = Path(d) / "s.wav"
        subprocess.run(["say", "-v", VOICE[lang], "--file-format=WAVE", "--data-format=LEI16@16000",
                        "-o", str(out), text], check=True)
        return load_wav(str(out))


def _trim(x: np.ndarray, thr: float = 1e-3) -> np.ndarray:
    idx = np.nonzero(np.abs(x) > thr)[0]
    return x[idx[0]: idx[-1] + 1] if len(idx) else x


def _write(path: Path, x: np.ndarray) -> None:
    import soundfile as sf

    sf.write(str(path), x.astype(np.float32), SR, subtype="PCM_16")


def build(out: Path, model: str, sets: set[str]) -> list[dict]:
    out.mkdir(parents=True, exist_ok=True)
    items: list[dict] = []
    fleurs = {}
    for c in clips_and_refs(model):
        if c["id"].startswith("fixture") or c["lang"] in fleurs:
            continue
        if abs(len(load_wav(c["path"])) / SR - 10.0) < 0.5:   # the ~10 s clip of each language
            fleurs[c["lang"]] = c
    if "inter" in sets or "prefix" in sets:
        for a, b in INTER:
            x = np.concatenate([load_wav(fleurs[a]["path"]), np.zeros(int(0.4 * SR), np.float32),
                                load_wav(fleurs[b]["path"])])
            p = out / f"inter-{a}-{b}.wav"
            _write(p, x)
            ref = fleurs[a]["human"] + " " + fleurs[b]["human"]
            if "inter" in sets:
                items.append({"set": "inter", "id": p.stem, "path": str(p), "langs": [a, b], "ref": ref,
                              "dur": len(x) / SR})
            if "prefix" in sets:
                for s in PREFIX_S:
                    q = out / f"prefix-{a}-{b}-{s:02d}s.wav"
                    _write(q, x[: s * SR])
                    items.append({"set": "prefix", "id": q.stem, "path": str(q), "langs": [a, b], "ref": None,
                                  "dur": float(s)})
    if "intra" in sets:
        for cid, segs in INTRA:
            parts = []
            for lang, text in segs:
                parts += [_trim(_say(lang, text)), np.zeros(int(0.12 * SR), np.float32)]
            x = np.concatenate([np.zeros(int(0.2 * SR), np.float32)] + parts)
            p = out / f"intra-{cid}.wav"
            _write(p, x)
            langs = list(dict.fromkeys(lang for lang, _ in segs))
            items.append({"set": "intra", "id": p.stem, "path": str(p), "langs": langs,
                          "ref": " ".join(t for _, t in segs), "dur": len(x) / SR})
    if "short" in sets:
        for lang, t1, t3 in SHORT:
            for tag, text in (("1s", t1), ("3s", t3)):
                x = np.concatenate([np.zeros(int(0.15 * SR), np.float32), _trim(_say(lang, text)),
                                    np.zeros(int(0.15 * SR), np.float32)])
                p = out / f"short-{lang}-{tag}.wav"
                _write(p, x)
                items.append({"set": "short", "id": p.stem, "path": str(p), "langs": [lang], "ref": text,
                              "dur": len(x) / SR})
    (out / "refs.json").write_text(json.dumps(items, ensure_ascii=False, indent=1))
    return items


_CJK = re.compile(r"([぀-ヿ㐀-䶿一-鿿豈-﫿])")


def mer_tokens(text: str) -> list[str]:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in t)
    t = _CJK.sub(r" \1 ", t)
    return t.split()


def mer(ref: str, hyp: str) -> float:
    import jiwer

    r, h = mer_tokens(ref), mer_tokens(hyp)
    if not r:
        return 0.0 if not h else 1.0
    return jiwer.wer(" ".join(r), " ".join(h)) if h else 1.0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cohere2-codeswitch")
    ap.add_argument("--model", default="nano")
    ap.add_argument("--out", required=True)
    ap.add_argument("--asset")
    ap.add_argument("--voixful", default=str(Path(__file__).resolve().parents[3] / ".build/release/voixful"))
    ap.add_argument("--no-hf", action="store_true")
    ap.add_argument("--sets", default="inter,intra,short,prefix")
    ap.add_argument("--mode", default="clean")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)
    out = Path(args.out)
    sets = set(args.sets.split(","))
    refs_path = out / "refs.json"
    items = json.loads(refs_path.read_text()) if refs_path.exists() else build(out, args.model, sets)
    items = [i for i in items if i["set"] in sets]

    model = processor = None
    if not args.no_hf:
        from .reference import hf_transcribe
        model, processor = load_model(args.model)

    rows = []
    for it in items:
        conds = {"auto": None, "explicit": it["langs"][0]}
        if len(it["langs"]) > 1 and it["set"] != "prefix":
            conds["second"] = it["langs"][1]
        row = dict(it)
        for name, lang in conds.items():
            if model is not None:
                text, _ = hf_transcribe(model, processor, load_wav(it["path"]), lang, args.mode)
                row[f"hf_{name}"] = text
                if it["ref"]:
                    row[f"hf_{name}_mer"] = mer(it["ref"], text)
            if args.asset:
                text, _, _ = run_cli(args.voixful, args.asset, it["path"], lang or "auto", None)
                row[f"c2_{name}"] = text
                if it["ref"]:
                    row[f"c2_{name}_mer"] = mer(it["ref"], text)
        rows.append(row)
        show = {k: (f"{v:.3f}" if isinstance(v, float) else v) for k, v in row.items() if k.endswith("_mer")}
        print(f"[{it['set']}] {it['id']} ({it['dur']:.1f}s) {show}", flush=True)
        for k in row:
            if (k.startswith("hf_") or k.startswith("c2_")) and not k.endswith("_mer"):
                print(f"    {k:<12} {row[k]}")
        if it["ref"]:
            print(f"    {'ref':<12} {it['ref']}")
    print("\nmean mixed error rate per set / condition")
    for s in ["inter", "intra", "short"]:
        rs = [r for r in rows if r["set"] == s]
        if not rs:
            continue
        keys = sorted({k for r in rs for k in r if k.endswith("_mer")})
        print(f"  {s:<6} n={len(rs)} " + "  ".join(
            f"{k[:-4]}={np.mean([r[k] for r in rs if k in r]):.3f}" for k in keys))
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
