"""Parity: upstream transformers vs the export wrappers (torch) and/or the
converted asset on-device (through the `voixful` CLI).

Clips: the upstream repo's `tests/audio/*.wav` (two FLEURS clips per language,
with human references in `tests/samples.json`) + the repo's English fixture.
Each clip is decoded with its language passed explicitly (the CLI gets the
matching BCP-47 locale), greedy, in the chosen transcript mode.

Reports per clip and per language: token agreement with the upstream reference
(exact / first divergence), WER (CER for zh/ja/ko) of the candidate vs the
upstream transcript, and of both vs the human reference.

Usage:
  python -m cohere2_convert.parity --model nano --torch            # wrappers vs HF
  python -m cohere2_convert.parity --model nano \\
      --asset ~/repos/voixful-models/2026-12/<asset>.aimodel \\
      --voixful ../../.build/release/voixful [--compute ane:ane] [--mode clean]

The upstream reference runs with dither 0 (NeMo's front end, which the Swift
engine ports); `--dither` reproduces transformers' default 1e-5 instead.
Reference outputs are cached in `--cache` (json) between runs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import time
import unicodedata
from pathlib import Path

from .reference import LANGUAGES, load_model, load_wav, model_id, prompt_ids

CER_LANGS = {"zh", "ja", "ko"}
LOCALES = {"ar": "ar-SA", "de": "de-DE", "el": "el-GR", "en": "en-US", "es": "es-ES",
           "fr": "fr-FR", "it": "it-IT", "ja": "ja-JP", "ko": "ko-KR", "nl": "nl-NL",
           "pl": "pl-PL", "pt": "pt-BR", "vi": "vi-VN", "zh": "zh-CN"}
FIXTURE_REF = "The quick brown fox jumps over the lazy dog. This is a test of the speech recognition system."


def clips_and_refs(name: str) -> list[dict]:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(model_id(name), allow_patterns=["tests/*", "tests/audio/*"]))
    meta = json.loads((snap / "tests" / "samples.json").read_text())
    out = []
    for s in meta["samples"]:
        out.append({"id": s["sample_id"], "lang": s["language"], "path": str(snap / "tests" / s["audio"]),
                    "human": s["reference"], "upstream": s.get("outputs", {})})
    fixture = Path(__file__).resolve().parents[3] / "fixtures" / "sample.wav"
    out.append({"id": "fixture_sample", "lang": "en", "path": str(fixture), "human": FIXTURE_REF, "upstream": {}})
    return out


def normalize(text: str, lang: str) -> str:
    t = unicodedata.normalize("NFKC", text).lower()
    t = "".join(ch if not unicodedata.category(ch).startswith(("P", "S")) else " " for ch in t)
    t = re.sub(r"\s+", " ", t).strip()
    if lang in CER_LANGS:
        t = t.replace(" ", "")
    return t


def error_rate(ref: str, hyp: str, lang: str) -> float:
    import jiwer

    r, h = normalize(ref, lang), normalize(hyp, lang)
    if not r:
        return 0.0 if not h else 1.0
    return jiwer.cer(r, h) if lang in CER_LANGS else jiwer.wer(r, h)


def first_diff(a: list[int], b: list[int]) -> int | None:
    for i, (x, y) in enumerate(zip(a, b)):
        if x != y:
            return i
    return None if len(a) == len(b) else min(len(a), len(b))


def run_cli(voixful: str, asset: str, clip: str, lang: str, compute: str | None,
            extra: list[str] = ()) -> tuple[str, list[int], str]:
    env = dict(os.environ, COHERE2_TRACE="1")
    if compute:
        enc, _, dec = compute.partition(":")
        env["VOIXFUL_COMPUTE"] = enc
        env["VOIXFUL_COMPUTE_DECODE"] = dec or enc
    p = subprocess.run([voixful, "transcribe", clip, "--model", asset, "--language", LOCALES.get(lang, lang),
                        *extra],
                       capture_output=True, text=True, env=env)
    if p.returncode != 0:
        raise RuntimeError(f"voixful failed on {clip}: {p.stderr[-2000:]}")
    ids: list[int] = []
    timing = ""
    for line in p.stderr.splitlines():
        if line.startswith("[cohere2/ids]"):
            ids += [int(x) for x in line.split("]", 1)[1].split()]
        elif line.startswith("[cohere2/timing]"):
            timing = line
    return p.stdout.strip(), ids, timing


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cohere2-parity")
    ap.add_argument("--model", default="nano")
    ap.add_argument("--mode", default="clean", choices=["clean", "verbatim"])
    ap.add_argument("--torch", action="store_true", help="also run the fp32 export wrappers in torch")
    ap.add_argument("--asset", help="converted .aimodel to run through the CLI")
    ap.add_argument("--voixful", default=str(Path(__file__).resolve().parents[3] / ".build/release/voixful"))
    ap.add_argument("--compute", default=None, help="enc:dec compute units for the CLI (default: engine's)")
    ap.add_argument("--force-backend", action="store_true",
                    help="pass --backend cohere2 to the CLI (assets without step_cohere2)")
    ap.add_argument("--dither", action="store_true", help="reference with transformers' default dither 1e-5")
    ap.add_argument("--auto", action="store_true",
                    help="decode with language auto-detection (<|unklang|>; CLI --language auto) "
                         "instead of the clip's language")
    ap.add_argument("--only", default=None, help="comma-separated language codes")
    ap.add_argument("--cache", default=None, help="reference cache json (default: next to --json or none)")
    ap.add_argument("--json", default=None, help="write per-clip results here")
    args = ap.parse_args(argv)

    clips = clips_and_refs(args.model)
    if args.only:
        keep = set(args.only.split(","))
        clips = [c for c in clips if c["lang"] in keep]
    cache_path = Path(args.cache) if args.cache else None
    cache = json.loads(cache_path.read_text()) if cache_path and cache_path.exists() else {}
    ckey = f"{model_id(args.model)}|{args.mode}|dither={args.dither}" + ("|auto" if args.auto else "")
    refs = cache.setdefault(ckey, {})

    model = processor = pipe = None
    need_model = args.torch or any(c["id"] not in refs for c in clips)
    if need_model:
        model, processor = load_model(args.model, dither=1e-5 if args.dither else 0.0)
    if args.torch:
        from .pipeline import TorchPipeline
        from .reference import mel_filters
        pipe = TorchPipeline(model, [800, 1600, 3500], mel_filters(processor))

    from .reference import hf_transcribe

    rows = []
    for c in clips:
        wav = load_wav(c["path"])
        if c["id"] not in refs:
            text, ids = hf_transcribe(model, processor, wav, None if args.auto else c["lang"], args.mode)
            refs[c["id"]] = {"text": text, "ids": ids}
        ref = refs[c["id"]]
        row = {"id": c["id"], "lang": c["lang"], "dur": round(len(wav) / 16000, 2), "ref": ref["text"],
               "wer_ref_human": error_rate(c["human"], ref["text"], c["lang"])}
        up = c["upstream"].get(args.mode, {}).get("transcript")
        if up is not None:
            row["ref_matches_samples_json"] = up == ref["text"]
        if pipe is not None:
            ids = pipe.transcribe_ids(wav, prompt_ids(processor, None if args.auto else c["lang"], args.mode))
            row["torch_exact"] = ids == ref["ids"]
        if args.asset:
            t0 = time.time()
            text, ids, timing = run_cli(args.voixful, args.asset, c["path"], "auto" if args.auto else c["lang"],
                                        args.compute, ["--backend", "cohere2"] if args.force_backend else [])
            row.update({"hyp": text, "tok_exact": ids == ref["ids"], "first_diff": first_diff(ids, ref["ids"]),
                        "n_tok": len(ids), "n_ref_tok": len(ref["ids"]),
                        "wer_vs_ref": error_rate(ref["text"], text, c["lang"]),
                        "wer_hyp_human": error_rate(c["human"], text, c["lang"]),
                        "wall_s": round(time.time() - t0, 2), "timing": timing})
        rows.append(row)
        flag = ""
        if "tok_exact" in row:
            flag = "exact" if row["tok_exact"] else f"DIFF@{row['first_diff']} wer_vs_ref={row['wer_vs_ref']:.3f}"
        if "torch_exact" in row:
            flag += f" torch={'exact' if row['torch_exact'] else 'DIFF'}"
        print(f"[{c['lang']}] {c['id']:<32} {row['dur']:5.1f}s {flag}", flush=True)
        if args.asset and not row["tok_exact"]:
            print(f"    ref: {ref['text']}\n    hyp: {row['hyp']}")
    if cache_path:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False, indent=1))

    # per-language summary
    print(f"\n{'lang':<5} {'clips':>5} {'tok-exact':>9} {'WERvsRef':>9} {'refWER(h)':>10} {'hypWER(h)':>10}")
    langs = [lang for lang in LANGUAGES if any(r["lang"] == lang for r in rows)]
    tot = {"n": 0, "ex": 0}
    for lang in langs:
        rs = [r for r in rows if r["lang"] == lang]
        mean = lambda k: sum(r[k] for r in rs) / len(rs) if all(k in r for r in rs) else float("nan")
        ex = sum(bool(r.get("tok_exact", r.get("torch_exact", False))) for r in rs)
        tot["n"] += len(rs)
        tot["ex"] += ex
        print(f"{lang:<5} {len(rs):>5} {ex:>5}/{len(rs):<3} {mean('wer_vs_ref'):>9.3f} "
              f"{mean('wer_ref_human'):>10.3f} {mean('wer_hyp_human'):>10.3f}")
    print(f"total token-exact: {tot['ex']}/{tot['n']}")
    if args.json:
        Path(args.json).write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
