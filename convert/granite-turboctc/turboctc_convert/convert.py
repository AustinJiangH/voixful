"""Granite Speech 5.0 TurboCTC -> single Core AI .aimodel.

Functions:
  ctc_<F> : (audio [1, F*320] f32, length [1] i32) -> ids [1, F/4] i32
            (F stacked 50 Hz frames; ids are per-frame argmax, blank 0 past
            the real length)

Weight sharing: the encoder + CTC head are palettized ONCE (on the
largest-window wrapper) and grafted into every other window's wrapper, so the
multi-window asset carries one copy of the weights — same pattern as the
Granite NAR / Nemotron / Parakeet converters. After palettization, a
transcript self-check runs in pure torch BEFORE the export, aborting on
quality collapse.

Also bundles inside the asset dir (written before first load, so the
specialize cache keys on the final contents):
  turboctc.json — blank id + window table
  tokens.json   — id -> base64 raw-byte table for host-side BPE detokenize

Usage:
  python -m turboctc_convert.convert --output granite-speech-5.0-470m-turboctc.aimodel \
      [--windows 256,512,1024,1536] [--quantize none|palette4|palette6] \
      [--check-wav path.wav]
"""

from __future__ import annotations

import argparse
import re
import base64
import json
from pathlib import Path

import torch

import coreai_torch

from .export import export_ctc
from .models import BLANK_ID, SAMPLES_PER_FRAME, SUBSAMPLE, TurboCTCForCoreAI
from .reference import MODEL_ID, load_model, reference_transcribe

DEFAULT_OUTPUT = "./granite-speech-5.0-470m-turboctc.aimodel"
# Stacked 50 Hz frames: ~5 s, ~10 s, ~20 s, ~30 s (multiples of 4).
DEFAULT_WINDOWS = [256, 512, 1024, 1536]


def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2 byte<->unicode table (mirrors tokenizers' ByteLevel)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _dump_token_table(processor, out_dir: Path, vocab_size: int) -> None:
    tok = processor.tokenizer
    uni_to_byte = {u: b for b, u in _bytes_to_unicode().items()}
    special_ids = set(tok.all_special_ids) | {BLANK_ID}
    special_ids |= {i for i, t in getattr(tok, "added_tokens_decoder", {}).items() if t.special}
    # Byte-level BPE (GPT-2 table) or SentencePiece ("▁" word marker, <0xHH> byte fallback)
    sentencepiece = any("\u2581" in (tok.convert_ids_to_tokens(i) or "") for i in range(vocab_size))
    table: list[str] = []
    for i in range(vocab_size):
        if i in special_ids:
            table.append("")  # blank/specials never appear post-collapse
            continue
        s = tok.convert_ids_to_tokens(i)
        if s is None:
            table.append("")
            continue
        if sentencepiece:
            # SentencePiece with byte fallback (the checkpoint's current ParakeetTokenizer):
            # "<0xHH>" is one raw byte, "▁" is a space (the Swift side trims the leading one).
            m = re.fullmatch(r"<0x([0-9A-Fa-f]{2})>", s)
            raw = bytes([int(m.group(1), 16)]) if m else s.replace("\u2581", " ").encode("utf-8")
        else:
            try:
                raw = bytes(uni_to_byte[c] for c in s)
            except KeyError:  # added non-byte-level token: use its literal text
                raw = s.encode("utf-8")
        table.append(base64.b64encode(raw).decode("ascii"))
    (out_dir / "tokens.json").write_text(json.dumps({"format": 1, "tokens_b64": table}))


def _palettize(module: torch.nn.Module, example_inputs: tuple, kind: str) -> torch.nn.Module:
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    preset = {
        "palette4": KMeansPalettizerConfig.presets.w4,
        "palette6": KMeansPalettizerConfig.presets.w6,
    }[kind]
    pp = KMeansPalettizer(module, preset())
    pp.prepare(example_inputs=example_inputs)
    return pp.finalize()


def transcribe_with(wrapper: TurboCTCForCoreAI, audio, processor) -> str:
    """Run one window wrapper (torch) plus the host glue; returns text."""
    import numpy as np

    samples = wrapper.frames * SAMPLES_PER_FRAME
    assert len(audio) <= samples, f"clip longer than the {wrapper.frames}-frame window"
    padded = np.zeros(samples, dtype=np.float32)
    padded[: len(audio)] = audio
    with torch.no_grad():
        ids = wrapper(torch.from_numpy(padded).unsqueeze(0), torch.tensor([len(audio)], dtype=torch.int32))
    u = torch.unique_consecutive(ids[0])
    return processor.batch_decode([u[u != BLANK_ID].tolist()], skip_special_tokens=True)[0]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="turboctc-convert")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--windows", default=",".join(str(w) for w in DEFAULT_WINDOWS))
    parser.add_argument("--quantize", choices=["none", "palette4", "palette6", "int8-b32"], default="none")
    parser.add_argument("--check-wav", default=None, help="post-palettize transcript self-check")
    parser.add_argument("--graph", choices=["v1", "v2"], default="v1",
                        help="v2: fast.py (fp16 activations, fused q/k/v + composite SDPA with the "
                             "rel-pos bias as the mask, BatchNorm folded); use with --quantize int8-b32")
    args = parser.parse_args(argv)
    output_path = Path(args.output)
    windows = sorted({int(w) for w in args.windows.split(",")})
    for w in windows:
        assert w % SUBSAMPLE == 0, f"window {w} not a multiple of the {SUBSAMPLE}x subsampling"

    processor, model = load_model()
    largest = windows[-1]
    if args.graph == "v2":
        return _convert_v2(args, processor, model, windows, output_path)

    big = TurboCTCForCoreAI(model, largest).eval()
    if args.quantize != "none":
        samples = largest * SAMPLES_PER_FRAME
        big = _palettize(
            big,
            (torch.zeros(1, samples), torch.tensor([samples], dtype=torch.int32)),
            args.quantize,
        )
        print(f"palettized encoder + CTC head ({args.quantize})")
        if args.check_wav:
            import soundfile as sf

            audio, sr = sf.read(args.check_wav, dtype="float32")
            assert sr == 16000
            if audio.ndim > 1:
                audio = audio.mean(axis=1)
            text = transcribe_with(big, audio, processor)
            ref = reference_transcribe(processor, model, audio)
            print(f"post-palettize self-check transcript: {text!r}")
            print(f"fp32 reference transcript:            {ref!r}")
            assert len(text.split()) >= 3, "palettized pipeline collapsed — aborting export"

    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        if w == largest:
            wrapper = big
        else:
            wrapper = TurboCTCForCoreAI(model, w).eval()
            wrapper.encoder = big.encoder      # shared (possibly palettized) weights
            wrapper.ctc_head = big.ctc_head
        converter.add_exported_program(
            export_ctc(wrapper),
            entrypoint_name=f"ctc_{w}",
            input_names=["audio", "length"],
            output_names=["ids"],
        )
        print(f"exported ctc_{w}")
        manifest_windows.append({"frames": w, "out_len": w // SUBSAMPLE})

    ai_program = converter.to_coreai()
    if hasattr(ai_program, "optimize"):  # coreai-core < 1.0.0b3; b3+ optimizes on build
        ai_program.optimize()
    if output_path.exists():
        import shutil

        shutil.rmtree(output_path)
        print(f"Replaced existing {output_path}")
    ai_program.save_asset(output_path)

    (output_path / "turboctc.json").write_text(
        json.dumps(
            {
                "format": 1,
                "model_id": MODEL_ID,
                "blank_id": BLANK_ID,
                "samples_per_frame": SAMPLES_PER_FRAME,
                "windows": manifest_windows,
            },
            indent=1,
        )
    )
    _dump_token_table(processor, output_path, model.config.vocab_size)
    print(f"Wrote {output_path} (quantize={args.quantize}) + turboctc.json + tokens.json")
    return 0


def _quantize_int8_b32(module: torch.nn.Module, example: tuple, block: int = 32) -> torch.nn.Module:
    """int8 weights, one scale per `block` input channels, on every Linear (the
    Cohere 2 / Parakeet v2 recipe); convs and the rel-pos tables stay float."""
    from coreai_opt.quantization import ExecutionMode, ModuleQuantizerConfig, Quantizer, QuantizerConfig
    from coreai_opt.quantization.spec import PerBlockGranularity, QuantizationScheme, QuantizationSpec

    spec = QuantizationSpec(dtype=torch.int8, qscheme=QuantizationScheme.SYMMETRIC,
                            granularity=PerBlockGranularity(axis=None, block_size=block))
    cfg = QuantizerConfig(global_config=ModuleQuantizerConfig(op_input_spec=None, op_output_spec=None,
                                                              op_state_spec={"weight": spec}),
                          execution_mode=ExecutionMode.EAGER)
    for n, m in module.named_modules():
        if n and not list(m.children()) and not isinstance(m, torch.nn.Linear):
            cfg.set_module_name(n, None)
    q = Quantizer(module, cfg)
    q.prepare(example)
    out = q.finalize()
    return out if out is not None else module


def _convert_v2(args, processor, model, windows, output_path: Path) -> int:
    from .fast import FastTurboCTCEncoder, FastTurboCTCForCoreAI

    assert args.quantize in ("none", "int8-b32"), "--graph v2 takes --quantize none|int8-b32"
    if output_path.exists():
        raise SystemExit(f"{output_path} exists — write to a new path (a stale coreai-cache entry decodes garbage)")
    import copy

    enc = FastTurboCTCEncoder(copy.deepcopy(model)).eval().half()   # shares modules: keep `model` fp32
    if args.quantize == "int8-b32":
        f = windows[-1]
        enc = _quantize_int8_b32(enc, (torch.zeros(1, f, 320), torch.tensor([f], dtype=torch.int32)))
        print("int8-b32 encoder Linears")
    if args.check_wav:
        import soundfile as sf

        audio, sr = sf.read(args.check_wav, dtype="float32")
        frames = next(w for w in windows if w * SAMPLES_PER_FRAME >= len(audio))
        text = transcribe_with(FastTurboCTCForCoreAI(enc, frames).eval(), audio, processor)
        print(f"v2 self-check transcript: {text!r}")
        print(f"fp32 reference transcript: {reference_transcribe(processor, model, audio)!r}")
    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        converter.add_exported_program(
            export_ctc(FastTurboCTCForCoreAI(enc, w).eval()),
            entrypoint_name=f"ctc_{w}", input_names=["audio", "length"], output_names=["ids"])
        print(f"exported ctc_{w}")
        manifest_windows.append({"frames": w, "out_len": w // SUBSAMPLE})
    ai_program = converter.to_coreai()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai_program.save_asset(output_path)
    (output_path / "turboctc.json").write_text(json.dumps({
        "format": 1, "model_id": MODEL_ID, "blank_id": BLANK_ID, "samples_per_frame": SAMPLES_PER_FRAME,
        "windows": manifest_windows, "graph": "v2", "quantize": args.quantize}, indent=1))
    _dump_token_table(processor, output_path, model.config.vocab_size)
    print(f"Wrote {output_path} (v2, quantize={args.quantize}) + turboctc.json + tokens.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
