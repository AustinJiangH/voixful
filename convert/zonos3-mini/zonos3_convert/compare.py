"""Milestone 3: compare the Swift engine's dumps (ZONOS3_DUMP_DIR) with the reference.

  python -m zonos3_convert.compare rows  --ref <ref dir> --dump <dump dir>   # prompt + generated rows
  python -m zonos3_convert.compare audio --ref <ref dir> --dump <dump dir>   # decoder SNR (ZONOS3_FORCE_ROWS run)
  python -m zonos3_convert.compare export-rows --ref <ref dir> --out rows.i32  # reference rows for ZONOS3_FORCE_ROWS
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HOP = 2940


def cmd_rows(args):
    ref, dump = Path(args.ref), Path(args.dump)
    prompt = np.load(ref / "prompt.npy")
    rows = np.load(ref / "rows.npy")
    sp = np.fromfile(dump / "prompt0.i32", np.int32).reshape(-1, 11)
    sr = np.fromfile(dump / "rows.i32", np.int32).reshape(-1, 11)
    print(f"prompt: swift {sp.shape} ref {prompt.shape} identical={sp.shape == prompt.shape and np.array_equal(sp, prompt)}")
    same = 0
    while same < min(len(sr), len(rows)) and np.array_equal(sr[same, :10], rows[same, :10]):
        same += 1
    print(f"rows: swift {len(sr)} ref {len(rows)}; identical prefix {same} rows"
          + ("" if same == min(len(sr), len(rows)) else f"; first diff row {same}: swift {sr[same, :10].tolist()} "
             f"ref {rows[same, :10].tolist()}"))
    return 0 if same == len(rows) == len(sr) else 1


def cmd_audio(args):
    ref, dump = Path(args.ref), Path(args.dump)
    meta = json.loads((ref / "meta.json").read_text())
    pcm_ref = np.load(ref / "pcm_raw.npy")[meta["prefill_rows"] * HOP:]   # whole mode keeps the prefill; prefix drops it
    pcm = np.fromfile(dump / "pcm_raw.f32", np.float32)
    n = min(len(pcm), len(pcm_ref))
    err = pcm[:n] - pcm_ref[:n]
    snr = 10 * np.log10(np.sum(pcm_ref[:n] ** 2) / max(np.sum(err ** 2), 1e-30))
    seg = []
    for i in range(0, n, HOP * 15):
        e = err[i:i + HOP * 15]
        r = pcm_ref[i:i + HOP * 15]
        seg.append(10 * np.log10(np.sum(r ** 2) / max(np.sum(e ** 2), 1e-30)))
    print(f"decoder: swift {len(pcm)} samples, ref {len(pcm_ref)}; SNR {snr:.1f} dB, max |d| {np.abs(err).max():.2e}; "
          f"per-second SNR min {min(seg):.1f} dB")
    return 0 if snr >= 40 else 1


def cmd_export(args):
    rows = np.load(Path(args.ref) / "rows.npy").astype(np.int32)
    rows.tofile(args.out)
    print(f"wrote {args.out} ({rows.shape})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("rows", "audio"):
        p = sub.add_parser(name)
        p.add_argument("--ref", required=True)
        p.add_argument("--dump", required=True)
    p = sub.add_parser("export-rows")
    p.add_argument("--ref", required=True)
    p.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    return {"rows": cmd_rows, "audio": cmd_audio, "export-rows": cmd_export}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
