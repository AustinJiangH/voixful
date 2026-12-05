"""Milestone 1: the upstream plain-PyTorch reference, end to end, on the CPU.

Prompt plan (``zonos3.reference.synth.plan_prompt``: speaker row from a stock voice's embedding, three
"unknown" condition rows unless a speaking-rate bucket is given, text, 3 silence-prefill rows), sampling
(``generate_rows``: the upstream sampler, seeded), then the whole-utterance decode of the release server
(``StreamDecoder`` whole mode + ISTFTCodec, fp32) and the output stage (3 dB headroom gain + soft limiter).

Text normalization is off (the v1 Swift engine uses text as written), so the reference matches what the engine
can reproduce.

  python -m zonos3_convert.reference --text "Hello there." --voice Wyatt --seed 1 --out ref/en
"""

from __future__ import annotations

import argparse
import base64
import io
import json
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

from . import upstream as U

DEFAULT_MAX_FRAMES = 1024


def request(text: str, voice: U.Voice, language: str, seed: int, rate_bucket: int | None,
            max_tokens: int = DEFAULT_MAX_FRAMES) -> dict:
    buf = io.BytesIO()
    np.save(buf, np.load(voice.embedding).astype(np.float32))
    req = {
        "text": text,
        "language": language,
        "text_normalization": False,
        "speaker_mode": "embedding",
        "speaker_embedding_base64": base64.b64encode(buf.getvalue()).decode(),
        "seed": int(seed),
        "max_tokens": int(max_tokens),
        "short_text": "off",
    }
    if rate_bucket is not None:
        req["condition_buckets"] = {"speaking_rate": int(rate_bucket)}
    return req


def plan(lm, req: dict):
    from zonos3.reference.synth import ReferenceAssets, plan_prompt

    return plan_prompt(lm, req, assets=ReferenceAssets())


def generate(lm, p, *, greedy: bool = False):
    from zonos3.reference.synth import Sampling, generate_rows

    sampling = Sampling.from_request(p.request)
    if greedy:
        sampling.temperature = 0.0  # clamp_sampling keeps 1e-6: argmax after the repetition penalty
    return generate_rows(lm, p.cond, sampling=sampling, seed=p.seed, max_tokens=p.max_tokens,
                         stop_id=lm.config.eoa_id)


def decode_whole(codec, rows: list, prefill_rows, eos_frame) -> np.ndarray:
    """The release server's end-of-stream decode (whole mode; silence prefill re-decoded and kept)."""
    from zonos3.tts.stream import StreamDecoder

    def run(codes: np.ndarray) -> np.ndarray:
        packed = torch.as_tensor(codes, dtype=torch.int64).T[None]
        with torch.inference_mode():
            return codec(packed)[0, 0].float().numpy()

    dec = StreamDecoder(run, n_codebooks=10, audio_pad_id=4097, hop=U.HOP, prefill_rows=prefill_rows, mode="whole")
    for row in rows:
        dec.push(row, eos_frame)
    return dec.finish()


def output_stage(pcm: np.ndarray, headroom_db: float) -> np.ndarray:
    from zonos3.tts.audio import output_pcm

    return output_pcm(pcm, float(10.0 ** (-headroom_db / 20.0))).astype(np.float32)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zonos3-reference")
    ap.add_argument("--text", required=True)
    ap.add_argument("--voice", default="Wyatt")
    ap.add_argument("--language", default=None, help="upstream code (en_us, de, ...); default from the voice")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--rate-bucket", type=int, default=None, help="speaking_rate bucket 0..29 (30 = unknown)")
    ap.add_argument("--greedy", action="store_true")
    ap.add_argument("--max-frames", type=int, default=DEFAULT_MAX_FRAMES)
    ap.add_argument("--no-decode", action="store_true")
    ap.add_argument("--out", required=True, help="output directory")
    args = ap.parse_args(argv)
    torch.manual_seed(0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    voice = U.voice(args.voice)
    language = args.language or {"en": "en_us", "fr": "fr_fr", "pt": "pt_br", "zh": "cmn"}.get(voice.language,
                                                                                            voice.language)
    t0 = time.time()
    lm = U.load_lm()
    print(f"lm loaded {time.time() - t0:.1f}s")
    req = request(args.text, voice, language, args.seed, args.rate_bucket, args.max_frames)
    p = plan(lm, req)
    t0 = time.time()
    attempt = generate(lm, p, greedy=args.greedy)
    gen_s = time.time() - t0
    rows = torch.stack(attempt.rows).numpy().astype(np.int32)
    prompt = p.cond.input_ids.numpy().astype(np.int32)
    np.save(out / "prompt.npy", prompt)
    np.save(out / "rows.npy", rows)
    meta = {
        "text": args.text, "voice": voice.name, "language": language, "seed": p.seed, "greedy": args.greedy,
        "rate_bucket": args.rate_bucket, "prompt_rows": len(prompt), "generated_rows": len(rows),
        "eos_frame": attempt.eos_frame, "speaker_row": p.cond.speaker_row,
        "condition_token_start": p.cond.condition_token_start, "condition_values": p.cond.condition_values,
        "prefill_rows": 0 if p.prefill_rows is None else len(p.prefill_rows), "generate_seconds": round(gen_s, 1),
    }
    print(json.dumps(meta))
    if not args.no_decode:
        codec = U.load_codec()
        pcm = decode_whole(codec, attempt.rows, p.prefill_rows, attempt.eos_frame)
        np.save(out / "pcm_raw.npy", pcm)
        pcm = output_stage(pcm, codec.headroom_db)
        sf.write(out / "audio.wav", pcm, U.SAMPLE_RATE, subtype="PCM_16")
        meta["seconds"] = round(len(pcm) / U.SAMPLE_RATE, 2)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out} ({meta.get('seconds', '-')} s audio, {len(rows)} rows in {gen_s:.1f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
