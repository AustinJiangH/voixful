"""v2 Nemotron asset: fast fp16 cache-aware encoder with the NeMo chunk contract.

    python -m nemotron_convert.convert_v2 --model-id nvidia/nemotron-speech-streaming-en-0.6b \
        --weights int8-b32 --output nemotron-speech-streaming-en-0.6b-v2.aimodel

Functions (see fast.py for the chunk contract):
  encode_first_<W>  W = 8*(r+1)-7: an utterance's first chunk per tier (NeMo's default
               streaming buffer: no pre-encode cache, nothing dropped).
  encode_<W>   W = 9 + 8*(r+1)*k mel frames -> (r+1)*k encoder frames, traced under
               the att-context tier [left, r]. One per streaming tier (k = 1) plus
               the batch windows (largest tier, k in --batch-k).
  predict_step / join   fp32 GPU fallback decode (the engine uses the CPU sidecar).
Sidecars inside the asset: pieces.txt, nemotron.json (incl. the "windows" table the
engine keys the v2 chunking on), transducer.json/.bin (CPU RNN-T decode).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
from pathlib import Path

import coreai_torch
import torch

from .fast import PRE_ENCODE_FRAMES, NemotronEncoderV2, int8_b32, use_fast_graph


def write_mel_sidecar(featurizer, out: Path) -> None:
    """NeMo's exact log-mel front end for the Swift engine: `mel.json` (settings) +
    `mel.bin` (fp32: the STFT window [win_length], then the filterbank [n_mels, n_fft/2+1])."""
    import numpy as np

    win = featurizer.window.detach().float().cpu().numpy()
    fb = featurizer.fb.detach().float().cpu().numpy().reshape(featurizer.nfilt, -1)
    assert featurizer.log and featurizer.log_zero_guard_type == "add"
    meta = {"format": 1, "sample_rate": 16000, "n_fft": int(featurizer.n_fft),
            "hop_length": int(featurizer.hop_length), "win_length": int(featurizer.win_length),
            "n_mels": int(featurizer.nfilt), "preemph": float(featurizer.preemph or 0.0),
            "log_zero_guard": float(featurizer.log_zero_guard_value), "mag_power": float(featurizer.mag_power),
            "center_pad": "constant", "normalize": str(featurizer.normalize)}
    assert meta["normalize"] in ("NA", "None"), meta["normalize"]
    (out / "mel.bin").write_bytes(np.ascontiguousarray(win, np.float32).tobytes()
                                  + np.ascontiguousarray(fb, np.float32).tobytes())
    (out / "mel.json").write_text(json.dumps(meta, indent=1))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="nemotron-convert-v2")
    ap.add_argument("--model-id", default="nvidia/nemotron-speech-streaming-en-0.6b")
    ap.add_argument("--output", required=True)
    ap.add_argument("--weights", choices=["fp16", "int8-b32"], default="int8-b32")
    ap.add_argument("--tiers", default="all", help="right-context tiers r to export for streaming (k=1); 'all' = the checkpoint's trained tiers")
    ap.add_argument("--batch-k", default="4,12,24", help="sub-chunks per batch window at the largest tier")
    ap.add_argument("--mel-only", action="store_true", help="only (re)write mel.json/.bin into --output")
    ap.add_argument("--skip-quant", default="", help="comma-separated module-name substrings kept fp16")
    args = ap.parse_args(argv)

    from .extract import extract_modules_from_nemo  # NeMo import after coreai_opt is fine here

    mods = extract_modules_from_nemo(args.model_id)
    if args.mel_only:
        write_mel_sidecar(mods["preprocessor"].featurizer, Path(args.output))
        return 0
    enc = mods["encoder"].eval()
    prompt = mods["prompt"]
    left = int(enc.att_context_size[0])
    trained = sorted({int(a[1]) for a in enc.att_context_size_all})
    tiers = trained if args.tiers == "all" else sorted(int(t) for t in args.tiers.split(","))
    assert set(tiers) <= set(trained), (tiers, trained)
    r_max = max(trained)
    windows = [(r, 1) for r in tiers] + [(r_max, int(k)) for k in args.batch_k.split(",") if int(k) > 1]
    windows = sorted(set(windows), key=lambda w: (w[1], w[0]))
    w_frames = {w: PRE_ENCODE_FRAMES + 8 * (w[0] + 1) * w[1] for w in windows}
    print("windows (r, k) -> mel frames:", w_frames)

    print("fast layers:", use_fast_graph(enc, max(w_frames.values())))
    wrapper = NemotronEncoderV2(enc, prompt["kernel"] if prompt else None,
                                prompt["num_prompts"] if prompt else 128, left).eval()

    def example(W):
        ex = (torch.zeros(1, 128, W), torch.tensor([W], dtype=torch.int32))
        if prompt:
            lang = torch.zeros(prompt["num_prompts"]); lang[0] = 1
            ex = ex + (lang,)
        return ex

    def set_window(r, k):
        enc.set_default_att_context_size([left, r])
        enc.setup_streaming_params()
        enc.streaming_cfg.valid_out_len = (r + 1) * k

    if args.weights == "int8-b32":
        set_window(r_max, 1)
        skip = ("prompt_kernel",) + tuple(s for s in args.skip_quant.split(",") if s)
        wrapper = int8_b32(wrapper, example(w_frames[(r_max, 1)]), skip=skip)
    inner = wrapper.inner if hasattr(wrapper, "inner") else enc

    conv = coreai_torch.TorchConverter()
    table = []
    for (r, k) in windows:
        W = w_frames[(r, k)]
        inner.set_default_att_context_size([left, r])
        inner.setup_streaming_params()
        inner.streaming_cfg.valid_out_len = (r + 1) * k
        name = f"encode_{W}"
        print(f"export {name}: tier [{left},{r}] x{k} -> {(r + 1) * k} frames")
        ep = torch.export.export(wrapper, args=example(W)).run_decompositions(coreai_torch.get_decomp_table())
        conv.add_exported_program(
            ep, entrypoint_name=name,
            input_names=["mel_chunk", "mel_length"] + (["lang_id"] if prompt else []),
            state_names=["cache_last_channel", "cache_last_time", "cache_last_channel_len"],
            output_names=["enc_out"])
        table.append({"name": name, "right_context": r, "sub_chunks": k, "mel_frames": W,
                      "out_frames": (r + 1) * k})

    # First chunk of an utterance, NeMo's default streaming buffer
    # (CacheAwareStreamingAudioBuffer, pad_and_drop_preencoded=False): 8(r+1)-7
    # mel frames, no pre-encode cache, nothing dropped -> r+1 frames. Feeding 9
    # zero frames + drop instead (the export form of every later chunk) loses an
    # utterance-initial word ("The quick brown fox" -> "Quick brown fox").
    first_table = []
    for r in tiers:
        W = 8 * (r + 1) - 7
        inner.set_default_att_context_size([left, r])
        inner.setup_streaming_params()
        inner.streaming_cfg.drop_extra_pre_encoded = 0
        inner.streaming_cfg.valid_out_len = r + 1
        name = f"encode_first_{W}"
        print(f"export {name}: tier [{left},{r}] first chunk -> {r + 1} frames")
        ep = torch.export.export(wrapper, args=example(W)).run_decompositions(coreai_torch.get_decomp_table())
        conv.add_exported_program(
            ep, entrypoint_name=name,
            input_names=["mel_chunk", "mel_length"] + (["lang_id"] if prompt else []),
            state_names=["cache_last_channel", "cache_last_time", "cache_last_channel_len"],
            output_names=["enc_out"])
        first_table.append({"name": name, "right_context": r, "mel_frames": W, "out_frames": r + 1})

    from .export import export_joiner, export_prediction
    from .models import NemotronJoinerForCoreAI, NemotronPredictionForCoreAI
    conv.add_exported_program(export_prediction(NemotronPredictionForCoreAI(mods["prediction"]).eval()),
                              entrypoint_name="predict_step", input_names=["prev_token"],
                              state_names=["lstm_h", "lstm_c"], output_names=["pred_emb"])
    conv.add_exported_program(export_joiner(NemotronJoinerForCoreAI(mods["joiner"]).eval()),
                              entrypoint_name="join", input_names=["enc_step", "pred_emb"],
                              output_names=["logits"])

    out = Path(args.output)
    prog = conv.to_coreai()
    if out.exists():
        shutil.rmtree(out)
    prog.save_asset(out)

    pieces = list(mods["tokenizer"].vocab)
    (out / "pieces.txt").write_text("\n".join(pieces) + "\n", encoding="utf-8")
    manifest = {
        "model_id": args.model_id,
        "graph": "v2",
        "language_prompt": bool(prompt),
        "blank_id": len(pieces),
        "cache_last_channel_shape": list(wrapper.cache_last_channel.shape),
        "cache_last_time_shape": list(wrapper.cache_last_time.shape),
        "pre_encode_frames": PRE_ENCODE_FRAMES,
        "drop_extra_pre_encoded": 2,
        "subsampling_factor": 8,
        "windows": table,
        "first_windows": first_table,
        "weights": args.weights,
    }
    if prompt:
        manifest["num_prompts"] = prompt["num_prompts"]
        manifest["prompt_dictionary"] = prompt["dictionary"]
    (out / "nemotron.json").write_text(json.dumps(manifest, indent=1, sort_keys=True))

    write_mel_sidecar(mods["preprocessor"].featurizer, out)
    from .dump_transducer import main as dump
    dump(["--model-id", args.model_id, "--asset", str(out), "--inside"])
    print(f"Wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
