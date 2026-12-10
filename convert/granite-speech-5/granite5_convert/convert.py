"""Granite Speech 5.0 2B (SALM) -> single Core AI .aimodel.

Functions emitted:
  encode_<F>       : audio [1,F*320] + length -> audio_embeds [1, ceil(F/15)*3, 2048]
  embed_<N>        : token ids [1,N] -> raw embeds (prompt splice)
  prefill_g5_<L>   : embeds + last_idx -> first token + K/V caches (plain outputs)
  step_granite5    : one AR step (K/V cache states, one-hot write) — detection key

Bundled in the asset dir: granite5.json (geometry, prompt ids, window table) +
tokens.json (id -> base64 bytes for host byte-level BPE detokenize).

Usage:
  python -m granite5_convert.convert --output granite-speech-5.0-2b-palette4.aimodel \
      [--windows 400,1000,1800] [--quantize none|palette4|palette6] \
      [--llm-quantize palette4|palette6|none] [--check-wav a.wav b.wav]
"""

from __future__ import annotations

import argparse
import base64
import json
import time
from pathlib import Path

import torch

from .models import (
    BLOCK,
    KV_CACHE_DTYPE_STR,
    MAX_NEW_TOKENS,
    MAX_SEQ,
    SAMPLES_PER_FRAME,
    Granite5EncoderForCoreAI,
    GraniteEmbedForCoreAI,
    GranitePrefillForCoreAI,
    GraniteStepForCoreAI,
    audio_tokens,
)
from .pipeline import TorchPipeline, prefill_bucket, prompt_ids
from .reference import EOS, MODEL_ID, TRANSCRIBE_PROMPT, load_model, load_wav

DEFAULT_WINDOWS = [400, 1000, 1800]   # encoder frames: 8 s / 20 s / 36 s
EMBED_N = 128
# Extra instruction prompts bundled (as post-audio ids) for follow-up use
# (translation / raw ASR); the engine drives TRANSCRIBE_PROMPT.
EXTRA_PROMPTS = {
    "transcribe_raw": "can you transcribe the speech into a written format?",
    "translate_en": "translate the speech to English with proper punctuation and capitalization.",
}


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(c) for c in cs]))


def _dump_token_table(hf_tok, out_dir: Path, vocab_size: int) -> None:
    uni_to_byte = {u: b for b, u in _bytes_to_unicode().items()}
    special_ids = set(hf_tok.all_special_ids)
    table: list[str] = []
    for i in range(vocab_size):
        s = hf_tok.convert_ids_to_tokens(i) if i not in special_ids else None
        if s is None:
            table.append("")
            continue
        try:
            raw = bytes(uni_to_byte[c] for c in s)
        except KeyError:
            raw = s.encode("utf-8")
        table.append(base64.b64encode(raw).decode("ascii"))
    (out_dir / "tokens.json").write_text(json.dumps({"format": 1, "tokens_b64": table}))


def _preset(kind: str):
    from coreai_opt.palettization import KMeansPalettizerConfig

    return {
        "palette4": KMeansPalettizerConfig.presets.w4,
        "palette6": KMeansPalettizerConfig.presets.w6,
    }[kind]()


def _palettize(module: torch.nn.Module, example_inputs: tuple, kind: str, workers: int) -> torch.nn.Module:
    from coreai_opt.palettization import KMeansPalettizer

    pp = KMeansPalettizer(module, _preset(kind))
    pp.prepare(example_inputs=example_inputs, num_workers=workers)
    return pp.finalize()


class _LMBundle(torch.nn.Module):
    """GraniteModel + lm_head as one traceable module (palettized together)."""

    def __init__(self, lm, head):
        super().__init__()
        self.lm = lm
        self.lm_head = head

    def forward(self, ids):
        return self.lm_head(self.lm(input_ids=ids).last_hidden_state)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="granite5-convert")
    ap.add_argument("--output", required=True)
    ap.add_argument("--windows", default=",".join(str(w) for w in DEFAULT_WINDOWS))
    ap.add_argument("--quantize", choices=["none", "palette4", "palette6"], default="palette4",
                    help="encoder + projector compression")
    ap.add_argument("--llm-quantize", choices=["same", "none", "palette4", "palette6"], default="same",
                    help="LLM compression (default: same as --quantize)")
    ap.add_argument("--check-wav", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--no-export", action="store_true", help="palettize + self-check only")
    ap.add_argument("--graph", choices=["v1", "v2"], default="v1",
                    help="v2: fp16 int8-b32 encode_<F> + decode_g5_<F> (prefill + the whole greedy decode "
                         "as one in-graph while loop); see fast.py")
    ap.add_argument("--weights", choices=["int8-b32", "fp16"], default="int8-b32", help="v2 weight format")
    ap.add_argument("--only", choices=["all", "encode", "decode"], default="all", help="v2: export a subset")
    ap.add_argument("--decode-windows", default="largest",
                    help="v2: windows that get their own decode_g5_<F> loop ('largest' or 'all'). "
                         "One loop function per asset is the load-safety rule (MPSGraph WhileOpHandler "
                         "crash, see README); the engine pads a smaller window's audio rows to it")
    args = ap.parse_args(argv)
    output_path = Path(args.output).expanduser()
    windows = sorted({int(w) for w in args.windows.split(",")})
    for w in windows:
        assert w % BLOCK == 0, f"window {w} must be a multiple of {BLOCK} encoder frames"
    llm_q = args.quantize if args.llm_quantize == "same" else args.llm_quantize

    if args.graph == "v2":
        return convert_v2(args, output_path, windows)
    model, processor = load_model()
    tok = processor.tokenizer
    cfg = model.config.text_config
    hidden = cfg.hidden_size
    vocab_size = model.lm_head.weight.shape[0]
    pre_ids, post_ids = prompt_ids(processor)
    overhead = len(pre_ids) + len(post_ids)
    print(f"pre_ids={pre_ids} post_ids={post_ids} hidden={hidden} vocab={vocab_size}")

    encs = {w: Granite5EncoderForCoreAI(model, w).eval() for w in windows}
    big = encs[windows[-1]]
    t0 = time.time()
    if args.quantize != "none":
        n = big.frames * SAMPLES_PER_FRAME
        big = _palettize(big, (torch.zeros(1, n), torch.tensor([n // 2], dtype=torch.int32)),
                         args.quantize, args.workers)
        for w in windows:
            encs[w].encoder = big.encoder
            encs[w].projector = big.projector
        encs[windows[-1]] = big
        print(f"palettized encoder+projector ({args.quantize}) in {time.time()-t0:.0f}s")
    if llm_q != "none":
        t0 = time.time()
        inner = model.model
        bundle = _LMBundle(inner.language_model, model.lm_head).eval()
        bundle = _palettize(bundle, (torch.zeros(1, 8, dtype=torch.int64),), llm_q, args.workers)
        inner.language_model = bundle.lm
        model.lm_head = bundle.lm_head
        print(f"palettized LLM ({llm_q}) in {time.time()-t0:.0f}s")

    if args.check_wav:
        pipe = TorchPipeline(model, encs, pre_ids, post_ids)
        for path in args.check_wav:
            t0 = time.time()
            ids = pipe.transcribe_ids(load_wav(path))
            text = tok.decode(ids, skip_special_tokens=True)
            print(f"self-check {path} ({time.time()-t0:.1f}s, {len(ids)} tok): {text!r}")
            print(f"  ids: {ids}")
            assert len(text.split()) >= 3 or len(text) >= 8, "compressed ASR collapsed — aborting"
        del pipe
    if args.no_export:
        return 0

    import coreai_torch

    from .export import export_embed, export_encoder, export_prefill, export_step

    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        t0 = time.time()
        converter.add_exported_program(
            export_encoder(encs[w]),
            entrypoint_name=f"encode_{w}",
            input_names=["audio", "length"],
            output_names=["audio_embeds"])
        rows = audio_tokens(w)
        bucket = prefill_bucket(rows, overhead)
        manifest_windows.append({"frames": w, "samples": w * SAMPLES_PER_FRAME,
                                 "audio_rows": rows, "prefill_bucket": bucket})
        print(f"exported encode_{w} (audio rows {rows}, bucket {bucket}) {time.time()-t0:.0f}s")

    converter.add_exported_program(
        export_embed(GraniteEmbedForCoreAI(model).eval(), EMBED_N),
        entrypoint_name=f"embed_{EMBED_N}",
        input_names=["ids"], output_names=["embeds"])
    print(f"exported embed_{EMBED_N}")

    for b in sorted({m["prefill_bucket"] for m in manifest_windows}):
        t0 = time.time()
        converter.add_exported_program(
            export_prefill(GranitePrefillForCoreAI(model, b).eval(), hidden),
            entrypoint_name=f"prefill_g5_{b}",
            input_names=["embeds", "last_idx"],
            output_names=["token", "k_out", "v_out"])
        print(f"exported prefill_g5_{b} {time.time()-t0:.0f}s")
    converter.add_exported_program(
        export_step(GraniteStepForCoreAI(model).eval()),
        entrypoint_name="step_granite5",
        input_names=["tok", "pos"],
        state_names=["k_cache", "v_cache"],
        output_names=["token"])
    print("exported step_granite5")

    t0 = time.time()
    ai_program = converter.to_coreai()
    if hasattr(ai_program, "optimize"):  # coreai-core < 1.0.0b3; b3+ optimizes on build
        ai_program.optimize()
    if output_path.exists():
        raise SystemExit(f"{output_path} exists — write to a new path (never overwrite in place)")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai_program.save_asset(output_path)
    print(f"to_coreai + save {time.time()-t0:.0f}s")

    extra = {}
    for name, instr in EXTRA_PROMPTS.items():
        _, ids = prompt_ids(processor, instr)
        extra[name] = ids
    (output_path / "granite5.json").write_text(json.dumps({
        "format": 1,
        "model_id": MODEL_ID,
        "eos_id": EOS,
        "max_seq": MAX_SEQ,
        "max_new_tokens": MAX_NEW_TOKENS,
        "embed_n": EMBED_N,
        "hidden": hidden,
        "num_layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": hidden // cfg.num_attention_heads,
        "kv_dtype": KV_CACHE_DTYPE_STR,
        "samples_per_frame": SAMPLES_PER_FRAME,
        "encoder_quantize": args.quantize,
        "llm_quantize": llm_q,
        "transcribe_prompt": TRANSCRIBE_PROMPT,
        "asr_pre_ids": pre_ids,
        "asr_post_ids": post_ids,
        "extra_post_ids": extra,
        "windows": manifest_windows,
    }, indent=1))
    _dump_token_table(tok, output_path, vocab_size)
    print(f"Wrote {output_path} (enc={args.quantize}, llm={llm_q}) + granite5.json + tokens.json")
    return 0


def convert_v2(args, output_path: Path, windows: list[int]) -> int:
    import coreai_torch

    from . import fast

    if output_path.exists():
        raise SystemExit(f"{output_path} exists — write to a new path (never overwrite in place)")
    model, processor = load_model()
    tok = processor.tokenizer
    cfg = model.config.text_config
    hidden = cfg.hidden_size
    vocab_size = model.lm_head.weight.shape[0]
    pre_ids, post_ids = prompt_ids(processor)
    enc = fast.FastG5Encoder(model).eval().half()
    lm = fast.FastG5LM(model).eval().half()
    t0 = time.time()
    if args.weights == "int8-b32":
        big = windows[-1]
        enc = fast.quantize_int8_b32(enc, (torch.zeros(1, big, 160), torch.tensor([[big]], dtype=torch.int32)))
        probe = fast.quantize_int8_b32(fast.G5StepProbe(lm).eval(), (torch.zeros(1, hidden, dtype=torch.float16),))
        lm = probe.lm
        print(f"int8-b32 quantized in {time.time() - t0:.0f}s")
    fast._patch_branch_conversion()
    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        rows = audio_tokens(w)
        if args.only in ("all", "encode"):
            e = fast.FastG5EncodeForCoreAI(enc, w).eval()
            n = w * SAMPLES_PER_FRAME
            fast.add_fn(converter, e, (torch.zeros(1, n), torch.tensor([n // 2], dtype=torch.int32)),
                        f"encode_{w}", ["audio", "length"], ["audio_embeds"])
        d = fast.FastG5DecodeForCoreAI(lm, rows, pre_ids, post_ids, MAX_NEW_TOKENS, EOS).eval()
        if args.only in ("all", "decode") and (args.decode_windows == "all" or w == windows[-1]):
            fast.add_fn(converter, d, fast.decode_example(d), f"decode_g5_{w}", fast.DECODE_INPUTS, fast.DECODE_OUTPUTS)
        manifest_windows.append({"frames": w, "samples": w * SAMPLES_PER_FRAME, "audio_rows": rows,
                                 "prefill_bucket": d.B, "cache_rows": d.M})
        print(f"added window {w}: rows {rows}, prompt {d.B}, cache {d.M}")
    t0 = time.time()
    prog = converter.to_coreai()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prog.save_asset(output_path)
    print(f"to_coreai + save {time.time() - t0:.0f}s -> {output_path}")
    (output_path / "granite5.json").write_text(json.dumps({
        "format": 1,
        "graph": "v2",
        "model_id": MODEL_ID,
        "eos_id": EOS,
        "max_seq": max(m["cache_rows"] for m in manifest_windows),
        "max_new_tokens": MAX_NEW_TOKENS,
        "embed_n": EMBED_N,
        "hidden": hidden,
        "num_layers": cfg.num_hidden_layers,
        "kv_heads": cfg.num_key_value_heads,
        "head_dim": hidden // cfg.num_attention_heads,
        "kv_dtype": "float16",
        "samples_per_frame": SAMPLES_PER_FRAME,
        "encoder_quantize": args.weights,
        "llm_quantize": args.weights,
        "transcribe_prompt": TRANSCRIBE_PROMPT,
        "asr_pre_ids": pre_ids,
        "asr_post_ids": post_ids,
        "windows": manifest_windows,
    }, indent=1))
    _dump_token_table(tok, output_path, vocab_size)
    print(f"Wrote {output_path} (v2, {args.weights}) + granite5.json + tokens.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
