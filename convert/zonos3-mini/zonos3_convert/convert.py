"""ZONOS3-Mini -> one self-contained Core AI .aimodel (LM graphs + ZAC-1 decoder chunks + host sidecars).

Functions:
  step_zonos3            one row -> logits [10, 4098] + functional state (the backend-detection key)
  prefill_zonos3_<T>     T rows (T in --blocks; GDN recurrence unrolled, never padded) -> last-row logits + state
  decode_zac_<n>         n undelayed code frames -> iSTFT head branch outputs + codec stream state

Sidecars written into the asset directory:
  zonos3.json      geometry, special ids, state shapes, sampling defaults, conditions, silence frame, codec stream
                   geometry, languages, voices index
  tokenizer.json   the SuperBPE-8192 HF tokenizer (sha256 pinned upstream)
  embeddings.bin   host lookup tables as raw bf16 (exact copies of the checkpoint): 10 audio tables [4098, 1024],
                   text table [8197, 1024], condition tables [11|11|31, 1024]
  voices.bin       the 27 stock voices' speaker rows, pre-projected through speaker_projection (fp32 [27, 1024])
  codec.bin        host stream constants (fp32): FIR mixer [2, 127], resampler kernel [735, 770]
  silence.bin      upstream's codes-only silence classifier (int8 [10, 4096] + threshold in zonos3.json)

  python -m zonos3_convert.convert --output ~/repos/voixful-models/2026-12/tts/zonos3-mini-fp32.aimodel
"""

from __future__ import annotations

import argparse
import base64
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch

from . import upstream as U
from .models import (ATT_D, ATT_KV, DIM, GDN_CH, GDN_D, GDN_H, GDN_K, MASK_NEG, MAX_SEQ, N_CB, VOCAB, LMCore,
                     ZacChunkForCoreAI, Zonos3RowsForCoreAI)

DEFAULT_BLOCKS = [32, 8]
DEFAULT_BUCKETS = [15, 8, 4, 2, 1]
MAX_FRAMES = 1024
SILENCE_PREFILL = 3
TOKENIZER_SHA = "90322f910600027dee7fe63d400d1d9dc1035c167d560aadf0871e3661d08bf3"


def _decomp(ep):
    import coreai_torch

    return ep.run_decompositions(coreai_torch.get_decomp_table())


def lm_example(T: int, dtype=torch.float32):
    return (torch.zeros(T, DIM, dtype=dtype), torch.ones(T, ATT_D // 2, dtype=dtype),
            torch.zeros(T, ATT_D // 2, dtype=dtype), torch.full((1, MAX_SEQ), MASK_NEG, dtype=dtype),
            torch.zeros(9, GDN_CH, GDN_K - 1, dtype=dtype), torch.zeros(9, GDN_H, GDN_D, GDN_D),
            torch.zeros(2, MAX_SEQ, ATT_KV, ATT_D, dtype=dtype), torch.zeros(2, MAX_SEQ, ATT_KV, ATT_D, dtype=dtype))


LM_IN = ["emb", "rope_cos", "rope_sin", "cache_mask", "conv_state", "gdn_state", "k_cache", "v_cache"]
LM_OUT = ["logits", "conv_state_out", "gdn_state_out", "k_new", "v_new"]
ZAC_IN = ["codes", "frames", "sem_hist", "head_hist", "kv0", "kv1", "kv2", "kv3", "kv4"]
ZAC_OUT = ["y0", "y1", "sem_hist_out", "head_hist_out", "kv0_out", "kv1_out", "kv2_out", "kv3_out", "kv4_out"]


def zac_example(w: ZacChunkForCoreAI):
    sem, head, kvs = w.zero_state()
    return (torch.zeros(w.n, N_CB, dtype=torch.int32), torch.zeros(1, dtype=torch.int32), sem, head, *kvs)


def _palettize(module, example, preset: str, workers: int, include=None):
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    cfg = {"palette4": KMeansPalettizerConfig.presets.w4, "palette6": KMeansPalettizerConfig.presets.w6,
           "palette8": KMeansPalettizerConfig.presets.w8}[preset]()
    pp = KMeansPalettizer(module, cfg)
    pp.prepare(example_inputs=example, num_workers=workers)
    return pp.finalize()


def write_sidecars(out: Path, lm, codec, zac: ZacChunkForCoreAI, args, quant: dict):
    c = lm.config
    # embeddings.bin: raw bf16 of the checkpoint tables (lm loaded in fp32 from bf16 -> exact round trip)
    tables, layout, off = [], [], 0
    named = [(f"audio{i}", lm.multi_embedder.embedders[i].weight) for i in range(N_CB)]
    named += [("text", lm.multi_embedder.embedders[N_CB].weight)]
    named += [(f"cond{i}", e.weight) for i, e in enumerate(lm.condition_embeddings)]
    for name, w in named:
        b = w.detach().to(torch.bfloat16)
        assert torch.equal(b.float(), w.detach().float()), f"{name} is not exactly bf16"
        raw = b.view(torch.int16).numpy().tobytes()
        tables.append(raw)
        layout.append({"name": name, "rows": int(w.shape[0]), "cols": int(w.shape[1]), "offset": off})
        off += len(raw)
    (out / "embeddings.bin").write_bytes(b"".join(tables))
    # voices.bin: speaker_projection(embedding) in fp32
    voices, rows = [], []
    with torch.inference_mode():
        for v in U.voices():
            vec = torch.as_tensor(np.load(v.embedding).astype(np.float32)).reshape(-1)
            rows.append(lm.speaker_projection(vec).float().numpy())
            voices.append({"name": v.name, "language": v.language, "style": v.style, "gender": v.gender,
                           "group": v.group})
    np.stack(rows).astype(np.float32).tofile(out / "voices.bin")
    # codec.bin: FIR mixer + resampler kernel
    head = codec.head
    rs = codec.to_external
    mixer = head.mixer.weight[0].detach().float().numpy()                        # [2, 127]
    kernel = rs.kernel[:, 0].detach().float().numpy()                            # [735, 770]
    np.concatenate([mixer.reshape(-1), kernel.reshape(-1)]).astype(np.float32).tofile(out / "codec.bin")
    tok_src = U.LM_DIR / "tokenizer" / "superbpe8192.json"
    assert hashlib.sha256(tok_src.read_bytes()).hexdigest() == TOKENIZER_SHA
    shutil.copyfile(tok_src, out / "tokenizer.json")
    from zonos3 import languages
    from zonos3.generation import SAMPLING
    from zonos3.tokenizer.matched_codec import entry

    codec_entry = entry(c.audio_codec)
    # silence.bin: upstream's codes-only silence classifier of this codec's frames (registries/short_text.json
    # "silence": int8 weights [n_codebooks, codebook_size]; a frame is silent when the sum of weights[k][code_k]
    # exceeds the threshold). The engine uses it to find where speech starts (length cap, speechless-take retry).
    reg = json.loads((U.SRC / "model" / "src" / "zonos3" / "registries" / "short_text.json").read_text())
    sil = reg["silence"]
    assert sil["codec"] == c.audio_codec, f"silence classifier is for {sil['codec']}, not {c.audio_codec}"
    sil_w = np.frombuffer(base64.b64decode(sil["weights"]), dtype=np.int8)
    assert sil_w.size == int(sil["n_codebooks"]) * int(sil["codebook_size"])
    sil_w.tofile(out / "silence.bin")
    manifest = {
        "format": 1,
        "model": "Zyphra/ZONOS3-Mini lm/zonos3_mini + ZAC-1 keep2_plain",
        "sample_rate": U.SAMPLE_RATE,
        "hop": U.HOP,
        "frame_rate": 15,
        "n_codebooks": N_CB,
        "audio_vocab": VOCAB,
        "codebook_size": c.codebook_size,
        "eoa_id": c.eoa_id,
        "audio_pad_id": c.audio_pad_id,
        "text_pad_id": c.text_vocab,
        "text": {"bos": 2, "eos": 3, "offset": 4, "vocab_size": 8192, "tokenizer": "tokenizer.json",
                 "sha256": TOKENIZER_SHA},
        "dim": DIM,
        "max_seq": MAX_SEQ,
        "max_frames": MAX_FRAMES,
        "prefill_blocks": sorted(args.blocks, reverse=True),
        "decode_buckets": sorted(args.buckets, reverse=True),
        "mask_neg": MASK_NEG,
        "rope_theta": c.rope_theta,
        "state": {"gdn_layers": 9, "attention_layers": 2, "conv": [9, GDN_CH, GDN_K - 1],
                  "gdn": [9, GDN_H, GDN_D, GDN_D], "kv": [2, MAX_SEQ, ATT_KV, ATT_D]},
        "lm_dtype": args.lm_dtype,
        "quantization": quant,
        "embeddings": {"file": "embeddings.bin", "dtype": "bfloat16", "tables": layout},
        "voices_file": "voices.bin",
        "voices": voices,
        "conditions": {"names": list(c.condition_names), "bucket_counts": list(c.condition_bucket_counts),
                       "edges": {k: list(v) for k, v in c.condition_edges.items()},
                       "units": dict(c.condition_units)},
        "silence_frame": [int(x) for x in codec_entry["silence_frame"]],
        "silence_prefill_frames": SILENCE_PREFILL,
        "silence_classifier": {"file": "silence.bin", "dtype": "int8", "n_codebooks": int(sil["n_codebooks"]),
                               "codebook_size": int(sil["codebook_size"]), "threshold": int(sil["threshold"]),
                               "source": "registries/short_text.json silence (silence_frames_v1)"},
        "sampling": dict(SAMPLING),
        "codec": {
            "file": "codec.bin",
            "n_ffts": [int(n) for n in head.n_ffts], "head_hop": int(head.hop),
            "max_log_magnitude": float(head.max_log_magnitude),
            "mixer_taps": int(mixer.shape[1]),
            "resampler": {"orig": int(rs.orig_freq // rs.gcd), "new": int(rs.new_freq // rs.gcd),
                          "width": int(rs.width), "kernel": list(kernel.shape)},
            "head_frames_per_code": 16,
            "sem_hist": [len(zac.sem_blocks), 768, 6], "head_hist": [len(zac.head.blocks), 768, 6],
            "kv": [{"shape": [2 * nl, H, W, hd], "context": ctx, "codes_per_frame": cpf}
                   for (W, ctx, cpf, H, hd, nl) in zac.windows],
            "headroom_db": float(codec.headroom_db),
            "output_limit_dbfs": -1.0,
            "stream_first_chunk": 1, "stream_chunk": 15,
        },
        "languages": [{"code": l.code, "label": l.label, "speech": l.speech} for l in languages.SERVER],
    }
    (out / "zonos3.json").write_text(json.dumps(manifest, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="zonos3-convert")
    ap.add_argument("--output", required=True)
    ap.add_argument("--blocks", type=lambda s: [int(x) for x in s.split(",")], default=DEFAULT_BLOCKS)
    ap.add_argument("--buckets", type=lambda s: [int(x) for x in s.split(",")], default=DEFAULT_BUCKETS)
    ap.add_argument("--lm-dtype", choices=["fp32", "fp16"], default="fp32")
    ap.add_argument("--experts", choices=["none", "palette4", "palette6", "palette8"], default="none",
                    help="palettize the MoE expert weights")
    ap.add_argument("--rest", choices=["none", "palette4", "palette6", "palette8", "palette4-all", "palette6-all",
                                       "palette8-all"], default="none",
                    help="palettize the mixers (GDN in_proj, attention wq/wkv/wo/gater); with a -all suffix (e.g. palette8-all) "
                         "also the logits head, latent projections and layer-0 dense FFN. The router is never "
                         "palettized (it picks the experts)")
    ap.add_argument("--codec", choices=["none", "palette8", "palette6"], default="none")
    ap.add_argument("--only", choices=["all", "lm", "codec", "step"], default="all")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args(argv)
    out = Path(args.output).expanduser()
    if out.exists():
        raise SystemExit(f"{out} exists -- write to a new path (never overwrite an .aimodel in place)")

    import coreai_torch

    t0 = time.time()
    lm = U.load_lm()
    codec = U.load_codec()
    core = LMCore(lm).eval()
    quant = {"experts": args.experts, "rest": args.rest, "codec": args.codec}
    if args.lm_dtype == "fp16":
        # fp16 graph (weights + activations); the GDN recurrence stays fp32 (models.LMCore.gdn), and so do the
        # tiny per-head GDN params and the MoE router (norm weight, router matrix, balancing biases: upstream keeps
        # the biases fp32 and selects the top-2 in fp32, models.LMCore.ffn)
        core = core.half()
        for m in core.L:
            for name in ("neg_a", "dt_bias", "router_norm", "bias"):
                if hasattr(m, name):
                    getattr(m, name).data = getattr(m, name).data.float()
            if hasattr(m, "router"):
                m.router.float()
    if args.experts != "none" or args.rest != "none":
        from .quantize import palettize_core

        core = palettize_core(core, args.experts, args.rest, args.workers,
                              dtype=torch.float16 if args.lm_dtype == "fp16" else torch.float32)
    print(f"loaded {time.time() - t0:.0f}s")

    converter = coreai_torch.TorchConverter()
    dtype = torch.float16 if args.lm_dtype == "fp16" else torch.float32
    if args.only in ("all", "lm", "step"):
        Ts = [1] + ([] if args.only == "step" else sorted(args.blocks))
        for T in Ts:
            t1 = time.time()
            w = Zonos3RowsForCoreAI(core, T).eval()
            ep = _decomp(torch.export.export(w, args=lm_example(T, dtype)))
            name = "step_zonos3" if T == 1 else f"prefill_zonos3_{T}"
            converter.add_exported_program(ep, entrypoint_name=name, input_names=LM_IN, output_names=LM_OUT)
            print(f"exported {name} {time.time() - t1:.0f}s")
    zac1 = ZacChunkForCoreAI(codec, 1).eval()
    if args.only in ("all", "codec"):
        if args.codec != "none":
            from .quantize import palettize_codec

            palettize_codec(codec, args.codec, args.workers)
        for n in sorted(args.buckets):
            t1 = time.time()
            w = ZacChunkForCoreAI(codec, n).eval()
            ep = _decomp(torch.export.export(w, args=zac_example(w)))
            converter.add_exported_program(ep, entrypoint_name=f"decode_zac_{n}", input_names=ZAC_IN,
                                           output_names=ZAC_OUT)
            print(f"exported decode_zac_{n} {time.time() - t1:.0f}s")
    t1 = time.time()
    prog = converter.to_coreai()
    if hasattr(prog, "optimize"):
        prog.optimize()
    out.parent.mkdir(parents=True, exist_ok=True)
    prog.save_asset(out)
    print(f"to_coreai + save {time.time() - t1:.0f}s")
    write_sidecars(out, lm, codec, zac1, args, quant)
    size = sum(f.stat().st_size for f in out.rglob("*") if f.is_file())
    print(f"wrote {out} ({size / 1e6:.0f} MB) in {time.time() - t0:.0f}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
