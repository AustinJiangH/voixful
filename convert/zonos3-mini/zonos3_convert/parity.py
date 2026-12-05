"""Milestones 2/3: the export wrappers (torch, or the converted Core AI asset) against the upstream reference.

  python -m zonos3_convert.parity lm --ref <ref dir>          # greedy rows vs the reference's (reference.py --greedy)
  python -m zonos3_convert.parity codec --ref <ref dir>       # chunked stream decode vs the reference whole decode
  ... --asset X.aimodel [--compute gpu|cpu|ane]                # run the Core AI functions instead of torch
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import upstream as U
from .pipeline import AUDIO_PAD, EOA, TEXT_PAD, LMHost, Tables, ZacHost, torch_runner


def generate(host: LMHost, tables: Tables, prompt: np.ndarray, meta: dict, speaker: np.ndarray, *,
             seed: int, greedy: bool, max_frames: int, on_logits=None, force_rows: np.ndarray | None = None):
    """zonos3.reference.synth.generate_rows with the host graphs; ``force_rows``: teacher forcing."""
    from zonos3.reference.synth import Sampling, sample_row

    cfg = U.load_lm.cfg
    sampling = Sampling()
    if greedy:
        sampling.temperature = 0.0
    gen = torch.Generator().manual_seed(int(seed))
    emb = tables.embed(prompt, speaker, meta["speaker_row"], meta["condition_values"], meta["condition_token_start"])
    host.reset()
    logits = host.prefill(emb)
    history = torch.as_tensor(prompt[:, :10].astype(np.int32))
    rows, eos_frame, countdown = [], -1, -1
    while True:
        if on_logits is not None:
            on_logits(len(rows), logits)
        tok = sample_row(cfg, torch.as_tensor(logits), sampling, history, len(rows), 0, EOA, gen)
        if force_rows is not None:
            if len(rows) >= len(force_rows):
                break
            tok = torch.as_tensor(force_rows[len(rows)])
        total = len(rows)
        rows.append(tok.numpy().astype(np.int32))
        history = torch.cat((history, tok[None, :10]), 0)
        finished = len(rows) >= max_frames
        if eos_frame < 0:
            cols = [i for i, t in enumerate(tok[:10].tolist()) if t == EOA]
            if cols:
                eos_frame = max(0, total - max(cols))
                countdown = 11
        if countdown > 0:
            countdown -= 1
            finished = finished or countdown == 0
        if finished and force_rows is None:
            break
        logits = host.step(tables.embed(rows[-1][None])[0])
    return np.stack(rows), (eos_frame if eos_frame >= 0 else None)


def _lm_wrappers(lm, blocks, experts="none", rest="none"):
    from .models import LMCore, Zonos3RowsForCoreAI

    core = LMCore(lm).eval()
    if experts != "none" or rest != "none":
        from .quantize import palettize_core

        core = palettize_core(core, experts, rest, 8)
    mods = {"step_zonos3": Zonos3RowsForCoreAI(core, 1).eval()}
    for T in blocks:
        mods[f"prefill_zonos3_{T}"] = Zonos3RowsForCoreAI(core, T).eval()
    return mods


def cmd_lm(args):
    ref = Path(args.ref)
    meta = json.loads((ref / "meta.json").read_text())
    prompt, ref_rows = np.load(ref / "prompt.npy"), np.load(ref / "rows.npy")
    lm = U.load_lm()
    U.load_lm.cfg = lm.config
    tables = Tables(lm)
    speaker = tables.project_speaker(np.load(U.voice(meta["voice"]).embedding))
    if args.asset:
        from .coreai_run import AssetRunner

        run = AssetRunner(args.asset, args.compute)
    else:
        run = torch_runner(_lm_wrappers(lm, args.blocks, args.experts, args.rest))
    host = LMHost(run, blocks=args.blocks)
    # teacher forcing on the reference rows: argmax agreement of every codebook, and logit error
    from zonos3.reference.lm import LMCache

    ref_logits = []
    with torch.inference_mode():
        cache = LMCache()
        full = np.concatenate([prompt, ref_rows[:args.frames]], 0)
        p = dict(speaker_rows={meta["speaker_row"]: torch.as_tensor(np.load(U.voice(meta["voice"]).embedding))},
                 condition_rows={meta["condition_token_start"] + i: v for i, v in enumerate(meta["condition_values"])})
        out = lm(torch.as_tensor(full[:len(prompt)]), cache, **p).logits[-1]
        ref_logits.append(out.numpy())
        for r in ref_rows[:args.frames - 1]:
            ref_logits.append(lm(torch.as_tensor(r[None]), cache, **p).logits[-1].numpy())
    got = []
    t0 = time.time()
    generate(host, tables, prompt, meta, speaker, seed=meta["seed"], greedy=True, max_frames=args.frames,
             on_logits=lambda i, lg: got.append(lg.copy()), force_rows=ref_rows[:args.frames])
    tf_s = time.time() - t0
    n = min(len(got), len(ref_logits))
    agree = np.mean([np.array_equal(got[i].argmax(-1), ref_logits[i].argmax(-1)) for i in range(n)])
    maxerr = max(float(np.abs(got[i] - ref_logits[i]).max()) for i in range(n))
    print(f"teacher-forced {n} rows: per-row argmax agreement {agree * 100:.2f}%  max |dlogit| {maxerr:.2e}  "
          f"({tf_s:.1f}s, calls {host.calls[:8]}...)")
    if meta.get("greedy"):
        t0 = time.time()
        rows, eos = generate(host, tables, prompt, meta, speaker, seed=meta["seed"], greedy=True,
                             max_frames=len(ref_rows) + 5)
        same = 0
        while same < min(len(rows), len(ref_rows)) and np.array_equal(rows[same], ref_rows[same]):
            same += 1
        print(f"free-running greedy: {len(rows)} rows (ref {len(ref_rows)}), identical prefix {same} rows, "
              f"eos {eos} (ref {meta['eos_frame']}) [{time.time() - t0:.1f}s]")
        return 0 if same == len(ref_rows) == len(rows) else 1
    return 0 if agree == 1.0 else 1


def cmd_codec(args):
    from .models import ZacChunkForCoreAI
    from zonos3.tts.delay import undelay_window

    ref = Path(args.ref)
    meta = json.loads((ref / "meta.json").read_text())
    rows = np.load(ref / "rows.npy")
    pcm_ref = np.load(ref / "pcm_raw.npy")
    codec = U.load_codec()
    prefill = np.load(ref / "prompt.npy")[len(np.load(ref / "prompt.npy")) - meta["prefill_rows"]:]
    buf = [list(r[:10]) for r in prefill] + [list(r[:10]) for r in rows]
    target = len(buf) - 9
    if meta["eos_frame"] is not None:
        target = min(target, meta["eos_frame"] + len(prefill))
    codes = undelay_window(buf, 0, target, 10, AUDIO_PAD).numpy()
    windows = ZacChunkForCoreAI(codec, 1).windows
    if args.asset:
        from .coreai_run import AssetRunner

        run = AssetRunner(args.asset, args.compute)
    else:
        run = torch_runner({f"decode_zac_{n}": ZacChunkForCoreAI(codec, n).eval() for n in args.buckets})
    host = ZacHost(run, codec, buckets=args.buckets, windows=windows)
    t0 = time.time()
    # the upstream prefix schedule: prefill frames, then 1, 2, 4, 8, 15, 15, ...
    from zonos3.tts.stream import StreamSettings, prefix_chunks

    parts, start = [], 0
    for n in prefix_chunks(len(prefill), StreamSettings(), target):
        n = min(n, target - start)
        parts.append(host.decode(codes[start:start + n]))
        start += n
        if start >= target:
            break
    parts.append(host.flush())
    pcm = np.concatenate(parts)
    dt = time.time() - t0
    n = min(len(pcm), len(pcm_ref))
    err = pcm[:n] - pcm_ref[:n]
    snr = 10 * np.log10(np.sum(pcm_ref[:n] ** 2) / max(np.sum(err ** 2), 1e-30))
    print(f"codec stream ({len(codes)} frames, buckets {args.buckets}): {len(pcm)} samples (ref {len(pcm_ref)}), "
          f"SNR {snr:.1f} dB, max |d| {np.abs(err).max():.2e} [{dt:.1f}s]")
    if args.out:
        import soundfile as sf

        sf.write(args.out, pcm, U.SAMPLE_RATE, subtype="FLOAT")
    return 0 if snr >= 40 else 1


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zonos3-parity")
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("lm")
    a.add_argument("--ref", required=True)
    a.add_argument("--frames", type=int, default=64, help="teacher-forced rows to compare")
    a.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=[32, 8])
    a.add_argument("--experts", default="none")
    a.add_argument("--rest", default="none")
    b = sub.add_parser("codec")
    b.add_argument("--ref", required=True)
    b.add_argument("--buckets", type=lambda s: [int(x) for x in s.split(",")], default=[15, 8, 4, 2, 1])
    b.add_argument("--out", default=None)
    for p in (a, b):
        p.add_argument("--asset", default=None)
        p.add_argument("--compute", default="gpu")
    args = ap.parse_args(argv)
    torch.set_num_threads(max(1, torch.get_num_threads()))
    return {"lm": cmd_lm, "codec": cmd_codec}[args.cmd](args)


if __name__ == "__main__":
    raise SystemExit(main())
