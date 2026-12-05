"""Milestone 5/6: STT round trip of an asset through the Swift CLI (`voixful speak` -> `voixful transcribe`).

  python -m zonos3_convert.roundtrip --asset X.aimodel --stt qwen3-asr-0.6b-palette4.aimodel --out DIR [--ref-dir DIR]

Writes DIR/<lang><i>.wav, prints each transcript, the normalized match (case / punctuation / spacing ignored) and
WER; with --ref-dir (an earlier run of another asset with the same seeds) also a log-mel distance per take
(DTW-aligned mean |log-mel| difference in dB; 0 = identical; takes diverge after the first differing token,
so this is a coarse closeness measure, not a parity check).
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import unicodedata
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[3]
SENTENCES = {
    "en": ("Wyatt", [
        "The quick brown fox jumps over the lazy dog.",
        "Please call Stella and ask her to bring these things with her from the store.",
        "The weather was cold this morning, so we stayed inside and read books.",
        "My grandmother planted tomatoes, beans and sunflowers in her garden.",
        "We will meet at the train station at half past seven tomorrow evening.",
    ]),
    "de": ("Liesel", [
        "Guten Morgen, heute scheint die Sonne.",
        "Wir fahren am Wochenende mit dem Zug nach Berlin.",
        "Das Essen in diesem Restaurant ist wirklich ausgezeichnet.",
        "Meine Schwester arbeitet als Ärztin in einem großen Krankenhaus.",
        "Kannst du mir bitte sagen, wie spät es ist?",
    ]),
    "es": ("Ximena", [
        "Buenos días, ¿cómo estás hoy?",
        "Mañana vamos a visitar a mis abuelos en el campo.",
        "El libro que me prestaste es muy interesante.",
        "Necesito comprar pan, leche y huevos en el mercado.",
        "La música suena muy bien en esta sala grande.",
    ]),
}


def norm(s: str) -> list[str]:
    s = unicodedata.normalize("NFKC", s).lower()
    s = "".join(c if (c.isalnum() or c.isspace() or c == "'") else " " for c in s)
    return s.split()


def wer(ref: list[str], hyp: list[str]) -> float:
    d = np.zeros((len(ref) + 1, len(hyp) + 1), int)
    d[:, 0] = range(len(ref) + 1)
    d[0, :] = range(len(hyp) + 1)
    for i in range(1, len(ref) + 1):
        for j in range(1, len(hyp) + 1):
            d[i, j] = min(d[i - 1, j] + 1, d[i, j - 1] + 1, d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]))
    return d[-1, -1] / max(1, len(ref))


def logmel(path: Path) -> np.ndarray:
    import soundfile as sf
    import torch
    import torchaudio

    x, sr = sf.read(path, dtype="float32")
    m = torchaudio.transforms.MelSpectrogram(sr, n_fft=2048, hop_length=512, n_mels=80)(torch.from_numpy(x))
    return (10 * torch.log10(m.clamp(min=1e-8))).T.numpy()


def mel_distance(a: Path, b: Path) -> float:
    A, B = logmel(a), logmel(b)
    cost = np.abs(A[:, None, :] - B[None, :, :]).mean(-1)
    D = np.full((len(A) + 1, len(B) + 1), np.inf)
    D[0, 0] = 0
    L = np.zeros_like(D)
    for i in range(1, len(A) + 1):
        for j in range(1, len(B) + 1):
            k = np.argmin([D[i - 1, j - 1], D[i - 1, j], D[i, j - 1]])
            prev = [(i - 1, j - 1), (i - 1, j), (i, j - 1)][k]
            D[i, j] = cost[i - 1, j - 1] + D[prev]
            L[i, j] = L[prev] + 1
    return float(D[-1, -1] / L[-1, -1])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset", required=True)
    ap.add_argument("--stt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-dir", default=None)
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--langs", default="en,de,es")
    ap.add_argument("--bin", default=str(REPO / ".build/release/voixful"))
    args = ap.parse_args(argv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    results, exact, total, wers, dists = [], 0, 0, [], []
    for lang in args.langs.split(","):
        voice, sents = SENTENCES[lang]
        for i, text in enumerate(sents):
            wav = out / f"{lang}{i}.wav"
            r = subprocess.run([args.bin, "speak", text, "--model", args.asset, "--voice", voice, "--seed",
                                str(args.seed + i), "--output", str(wav), "--stats"], capture_output=True, text=True)
            stats = r.stderr.strip().splitlines()[-1] if r.stderr.strip() else ""
            t = subprocess.run([args.bin, "transcribe", str(wav), "--model", args.stt], capture_output=True,
                               text=True).stdout.strip().splitlines()
            hyp = t[-1] if t else ""
            w = wer(norm(text), norm(hyp))
            ok = norm(text) == norm(hyp)
            exact += ok
            total += 1
            wers.append(w)
            row = {"lang": lang, "voice": voice, "seed": args.seed + i, "text": text, "transcript": hyp, "exact": ok,
                   "wer": round(w, 3), "stats": stats}
            if args.ref_dir and (Path(args.ref_dir) / wav.name).exists():
                row["mel_db"] = round(mel_distance(wav, Path(args.ref_dir) / wav.name), 2)
                dists.append(row["mel_db"])
            results.append(row)
            print(json.dumps(row, ensure_ascii=False), flush=True)
    summary = {"exact": f"{exact}/{total}", "mean_wer": round(float(np.mean(wers)), 4),
               "mean_mel_db": round(float(np.mean(dists)), 2) if dists else None}
    print(json.dumps(summary))
    (out / "results.json").write_text(json.dumps({"results": results, "summary": summary}, ensure_ascii=False, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
