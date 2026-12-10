"""Qwen3-ASR (SALM: audio encoder + Qwen3 decoder) -> single Core AI .aimodel.

Functions emitted:
  encode_<W>        : mel [1,128,W] + length -> audio_embeds [1, (W//100)*13, hidden]
  embed_256         : token ids [1,256] -> embeds (prompt/audio/post splice)
  prefill_asr_<L>   : embeds+last_idx -> first token; writes K/V cache states
  step_qwen3        : one AR step (Qwen3 decoder — transcription)

Bundled in the asset dir: qwen3_asr.json (geometry + prompt ids + window table)
+ tokens.json (id -> base64 bytes for host detokenize).

Usage:
  python -m qwen3_asr_convert.convert --model Qwen/Qwen3-ASR-1.7B \
      --output qwen3-asr-1.7b-palette4.aimodel \
      [--windows 3000] [--quantize none|palette4|palette6] \
      [--decoder-quantize auto|none|palette4|palette6] [--check-wav path.wav]

One converter serves both sizes: every geometry number (text hidden 1024/2048,
audio d_model 896/1024, audio layers 18/24, audio output_dim 1024/2048, FFN
widths) is read from the checkpoint config; the 28-layer / 16-head / 8-KV /
head_dim-128 Qwen3 decoder shape is shared by both.
"""

from __future__ import annotations

import argparse
import base64
import gc
import json
from pathlib import Path

import torch

import coreai_torch

from .export import export_embed, export_encoder, export_prefill, export_step
from .extract import extract_modules
from .models import (
    KV_CACHE_DTYPE_STR,
    MAX_SEQ,
    Qwen3ASRAudioEncoderForCoreAI,
    QwenEmbedForCoreAI,
    QwenPrefillForCoreAI,
    QwenStepForCoreAI,
    audio_out_len,
)
from .reference import EOS, MODEL_ID, load_model

DEFAULT_OUTPUT = None  # derived from --model + --quantize when omitted
# Qwen3-ASR's WhisperFeatureExtractor pads to 30 s (3000 mel frames); the audio
# tower's max_source_positions is 1500. A single 30 s window covers every clip
# up to the model's trained horizon (host segments longer audio).
DEFAULT_WINDOWS = [3000]
EMBED_N = 256


def _asr_bucket(mel_frames: int, overhead: int) -> int:
    p = audio_out_len(mel_frames) + overhead
    return min(MAX_SEQ, ((p + 31) // 32) * 32 + 32)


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
        if i in special_ids:
            table.append("")
            continue
        s = hf_tok.convert_ids_to_tokens(i)
        if s is None:
            table.append("")
            continue
        try:
            raw = bytes(uni_to_byte[c] for c in s)
        except KeyError:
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


def _palettize_decoder(text_lm: torch.nn.Module, example_inputs: tuple, kind: str) -> torch.nn.Module:
    """Palettize ONLY the 28 transformer layers; keep the TIED `embed_tokens`/
    `lm_head` (one shared table) and the final `norm` at full precision.

    The 0.6B decoder ties its embedding and output head. Palettizing that shared
    table quantizes the logits, and on the ANE (fp16 compute) the coarser logits
    flip argmax on ambiguous tokens — measured on-device as "a test of the speech"
    -> "the death of the" while CPU (fp32) stayed exact. Skipping the head/embed
    (a small fraction of the weights) keeps ANE accurate at negligible size cost;
    the 28 layers still palettize."""
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    preset = {
        "palette4": KMeansPalettizerConfig.presets.w4,
        "palette6": KMeansPalettizerConfig.presets.w6,
    }[kind]
    cfg = preset()
    cfg.set_module_name("lm_head", None)          # output head (tied with embed)
    cfg.set_module_name("model.embed_tokens", None)  # shared embedding table
    cfg.set_module_name("model.norm", None)          # final RMSNorm (tiny)
    pp = KMeansPalettizer(text_lm, cfg)
    pp.prepare(example_inputs=example_inputs)
    return pp.finalize()


def _mel(processor, wav_path: str, W: int) -> torch.Tensor:
    import soundfile as sf

    audio, sr = sf.read(wav_path, dtype="float32")
    assert sr == 16000, f"expected 16 kHz, got {sr}"
    feats = processor.feature_extractor(audio, sampling_rate=16000, return_tensors="pt")
    mel = feats["input_features"].float()          # [1,128,T] (T<=3000, 30 s padded)
    T = mel.shape[-1]
    if T < W:
        mel = torch.nn.functional.pad(mel, (0, W - T))
    return mel[:, :, :W]


def _generate(prefill, step, embeds, prompt_len, bucket, hidden, max_new=256) -> list[int]:
    padded = torch.zeros(1, bucket, hidden)
    padded[:, :prompt_len] = embeds
    with torch.no_grad():
        tok, k_out, v_out = prefill(padded, torch.tensor([prompt_len - 1], dtype=torch.int32))
        L = k_out.shape[2]
        step.k_cache.zero_(); step.v_cache.zero_()
        step.k_cache[:, 0, :, :L, :] = k_out
        step.v_cache[:, 0, :, :L, :] = v_out
        out: list[int] = []
        pos = prompt_len
        while len(out) < max_new:
            t = int(tok.item())
            if t == EOS:
                break
            out.append(t)
            tok = step(torch.tensor([t], dtype=torch.int32), torch.tensor([pos], dtype=torch.int32))
            pos += 1
    return out


def _clean(text: str) -> str:
    # The model emits "language <Lang><asr_text><transcript>"; the host strips the
    # same way. Keep only what follows the last <asr_text> marker.
    marker = "<asr_text>"
    return text.split(marker)[-1].strip() if marker in text else text.strip()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="qwen3-asr-convert")
    parser.add_argument("--model", default=MODEL_ID,
                        help="HF repo id: Qwen/Qwen3-ASR-0.6B (default) or Qwen/Qwen3-ASR-1.7B")
    parser.add_argument("--output", default=DEFAULT_OUTPUT)
    parser.add_argument("--windows", default=",".join(str(w) for w in DEFAULT_WINDOWS))
    parser.add_argument("--quantize", choices=["none", "palette4", "palette6"], default="palette4")
    parser.add_argument(
        "--decoder-quantize", choices=["auto", "none", "palette4", "palette6"], default="auto",
        help="decoder palette (only when --quantize != none); 'auto' floors palette4 "
             "at palette6 (both the 0.6B and 1.7B decoders collapse at 4-bit) and "
             "otherwise follows --quantize")
    parser.add_argument("--check-wav", default=None)
    parser.add_argument("--graph", choices=["v1", "v2", "v3", "v4"], default="v1",
                        help="v2: exact fp16 int8-b32 encode_<W> + decode_q3_<W> (prefill + the whole greedy "
                             "decode as one in-graph while loop); see fast.py")
    parser.add_argument("--weights", choices=["int8-b32", "fp16"], default="int8-b32", help="v2 weight format")
    parser.add_argument("--llm-int4", action="store_true",
                        help="v2: int4-b32 on the decoder layers' Linears (lm_head stays int8-b32)")
    parser.add_argument("--llm4", default="",
                        help="v3: decoder Linear groups stored int4-b32 (comma list of qkv,o,gate_up,down; "
                             "'all' = every group); the rest int8-b32")
    parser.add_argument("--llm4-layers", default="", help="v3: layer range a:b the --llm4 groups apply to")
    parser.add_argument("--head4", action="store_true", help="v3: lm_head int4-b32 (default int8-b32)")
    parser.add_argument("--block-rows", type=int, default=16,
                        help="v3: decode steps per inner loop (the inner loop carries only this many K/V rows)")
    parser.add_argument("--round4", choices=["rtn", "mse", "gptq"], default="mse",
                        help="v3: int4 rounding: round-to-nearest of max/7.5 scales, a per-block scale "
                             "search minimising the squared weight error, or GPTQ error feedback on "
                             "calibration activations (--calib)")
    parser.add_argument("--llm-block", type=int, default=128,
                        help="v4: input channels per int8 scale in the decoder Linears (v3: 32)")
    parser.add_argument("--loop-opts", default="fattn",
                        help="v4: decode-loop options (fast4.FastQ3Loop4ForCoreAI), comma list")
    parser.add_argument("--head2", type=int, default=0,
                        help="v4: certified two-stage lm_head argmax with this many exact candidates (0 = int8 head)")
    parser.add_argument("--hess-cache", default=None,
                        help="v3 --round4 gptq: .pt file to reuse / store the calibration Hessians "
                             "(they depend only on --model and --calib)")
    parser.add_argument("--calib", default=None,
                        help="v3 --round4 gptq: text file with one calibration wav path per line")
    args = parser.parse_args(argv)
    if args.output is None:
        args.output = f"./{args.model.split('/')[-1].lower()}-{args.quantize}.aimodel"
    output_path = Path(args.output).expanduser()
    windows = sorted({int(w) for w in args.windows.split(",")})
    for w in windows:
        assert w % 100 == 0, f"window {w} must be a multiple of 100 mel frames"

    if args.graph == "v2":
        return convert_v2(args, output_path, windows)
    if args.graph in ("v3", "v4"):
        return convert_v3(args, output_path, windows)
    model, processor = load_model(args.model)
    mods = extract_modules(model, processor)
    del model  # mods hold everything export needs; drop the top-level ref so the
               # fp32 originals can be freed once palettized (1.7B: ~8 GB fp32)
    tok = mods["tokenizer"]
    text_lm = mods["text_lm"]
    hidden = text_lm.config.hidden_size
    vocab_size = text_lm.lm_head.weight.shape[0]
    pre_ids, post_ids = mods["pre_ids"], mods["post_ids"]
    overhead = len(pre_ids) + len(post_ids)
    print(f"pre_ids={pre_ids} post_ids={post_ids} hidden={hidden} vocab={vocab_size}")

    # Palettize shared weights ONCE (encoder + the single Qwen3 decoder).
    enc_full = Qwen3ASRAudioEncoderForCoreAI(mods["audio_tower"], windows[-1]).eval()
    if args.quantize != "none":
        enc_full = _palettize(
            enc_full,
            (torch.zeros(1, enc_full.n_mels, windows[-1]), torch.tensor([windows[-1]], dtype=torch.int32)),
            args.quantize)
        print(f"palettized audio encoder ({args.quantize})")
        # 4-bit palettization collapses the Qwen3 decoder's transcription on BOTH
        # sizes (0.6B: language tag then nothing; 1.7B: "." until the cap — so it
        # is not a small-model artifact). 6-bit survives on both —
        # same asymmetry Canary hit (audio/ASR path is more fragile at 4-bit than
        # the encoder). Encoder stays at the requested level; decoder floors at 6.
        # NOTE (measured): keeping the tied embed/lm_head/norm at full precision
        # (via _palettize_decoder) did NOT change the on-device ANE result — the
        # transcription error there is fp16 COMPUTE in the encoder / decoder
        # layers, not logit-head quantization (CPU with the same palette weights
        # is exact). So we keep the lean whole-decoder palette6 asset; ANE accuracy
        # is a compute-placement concern (see convert/qwen3-asr/README.md).
        if args.decoder_quantize == "auto":
            dec_kind = "palette6" if args.quantize == "palette4" else args.quantize
        else:
            dec_kind = args.decoder_quantize
        if dec_kind != "none":
            text_lm = _palettize(text_lm, (torch.zeros(1, 8, dtype=torch.int64),), dec_kind)
        print(f"palettized text decoder ({dec_kind})")
        mods["text_lm"] = text_lm   # release the fp32 decoder if the palettizer copied
        gc.collect()

        if args.check_wav:
            mel = _mel(processor, args.check_wav, windows[-1])
            enc_chk = Qwen3ASRAudioEncoderForCoreAI(mods["audio_tower"], windows[-1]).eval()
            enc_chk.t = enc_full.t
            with torch.no_grad():
                audio_embeds = enc_chk(mel, torch.tensor([windows[-1]], dtype=torch.int32))
            embed = QwenEmbedForCoreAI(text_lm).eval()
            with torch.no_grad():
                pe = embed(torch.tensor([pre_ids], dtype=torch.int32))
                po = embed(torch.tensor([post_ids], dtype=torch.int32))
            pemb = torch.cat([pe, audio_embeds, po], dim=1)
            P = pemb.shape[1]
            bucket = _asr_bucket(windows[-1], overhead)
            pf = QwenPrefillForCoreAI(text_lm, bucket).eval()
            st = QwenStepForCoreAI(text_lm).eval()
            # Eager torch on palettized weights is slow and memory-hungry (1.7B
            # thrashed a 64 GB box at the default 256-token budget); the fixture
            # is ~25 tokens, so a collapse shows well within 96.
            ids = _generate(pf, st, pemb, P, bucket, hidden, max_new=96)
            text = _clean(tok.decode(ids))
            print(f"post-palettize ASR self-check: {text!r}")
            assert len(text.split()) >= 3, "palettized ASR collapsed — aborting"

    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        wrapper = Qwen3ASRAudioEncoderForCoreAI(mods["audio_tower"], w).eval()
        wrapper.t = enc_full.t                       # shared (palettized) weights
        converter.add_exported_program(
            export_encoder(wrapper, w),
            entrypoint_name=f"encode_{w}",
            input_names=["mel", "mel_length"],
            output_names=["audio_embeds"])
        bucket = _asr_bucket(w, overhead)
        manifest_windows.append({"mel_frames": w, "audio_len": audio_out_len(w), "asr_bucket": bucket})
        print(f"exported encode_{w} (audio_len {audio_out_len(w)}, asr bucket {bucket})")

    converter.add_exported_program(
        export_embed(QwenEmbedForCoreAI(text_lm).eval(), EMBED_N),
        entrypoint_name=f"embed_{EMBED_N}",
        input_names=["ids"], output_names=["embeds"])
    print(f"exported embed_{EMBED_N}")

    for b in sorted({m["asr_bucket"] for m in manifest_windows}):
        converter.add_exported_program(
            export_prefill(QwenPrefillForCoreAI(text_lm, b).eval(), hidden),
            entrypoint_name=f"prefill_asr_{b}",
            input_names=["embeds", "last_idx"],
            output_names=["token", "k_out", "v_out"])
        print(f"exported prefill_asr_{b}")
    converter.add_exported_program(
        export_step(QwenStepForCoreAI(text_lm).eval()),
        entrypoint_name="step_qwen3",
        input_names=["tok", "pos"],
        state_names=["k_cache", "v_cache"],
        output_names=["token"])
    print("exported step_qwen3")

    ai_program = converter.to_coreai()
    if hasattr(ai_program, "optimize"):  # coreai-core < 1.0.0b3; b3+ optimizes on build
        ai_program.optimize()
    if output_path.exists():
        import shutil

        shutil.rmtree(output_path)
        print(f"Replaced existing {output_path}")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ai_program.save_asset(output_path)

    (output_path / "qwen3_asr.json").write_text(json.dumps({
        "format": 1,
        "model_id": args.model,
        "eos_id": EOS,
        # Qwen3-ASR decodes "language <Lang><asr_text><transcript>"; the host skips
        # generated tokens up to and including this id, then detokenizes the rest.
        "asr_text_id": tok.convert_tokens_to_ids("<asr_text>"),
        "max_seq": MAX_SEQ,
        "embed_n": EMBED_N,
        "hidden": hidden,
        "num_layers": text_lm.config.num_hidden_layers,
        "kv_heads": text_lm.config.num_key_value_heads,
        "head_dim": getattr(text_lm.config, "head_dim",
                            hidden // text_lm.config.num_attention_heads),
        "n_mels": enc_full.n_mels,
        "kv_dtype": KV_CACHE_DTYPE_STR,
        "asr_pre_ids": pre_ids,
        "asr_post_ids": post_ids,
        "windows": manifest_windows,
    }, indent=1))
    _dump_token_table(tok, output_path, vocab_size)
    print(f"Wrote {output_path} (quantize={args.quantize}) + qwen3_asr.json + tokens.json")
    return 0


V2_WINDOWS = [1200, 2000, 3000]
MAX_NEW_TOKENS = 400        # Qwen3ASREngine.maxDecodeTokens
EOS_IDS = [151643, 151645]  # <|endoftext|>, <|im_end|> (generation_config eos_token_id)


def convert_v2(args, output_path: Path, windows: list[int]) -> int:
    from . import fast

    if output_path.exists():
        raise SystemExit(f"{output_path} exists — write to a new path (never overwrite in place)")
    if windows == DEFAULT_WINDOWS:
        windows = V2_WINDOWS
    max_new = MAX_NEW_TOKENS
    model, processor = load_model(args.model)
    mods = extract_modules(model, processor)
    tok = mods["tokenizer"]
    thinker = model.thinker
    hidden = thinker.model.config.hidden_size
    vocab_size = mods["text_lm"].lm_head.weight.shape[0]
    pre_ids, post_ids = mods["pre_ids"], mods["post_ids"]
    enc = fast.FastQ3Encoder(thinker.audio_tower).eval().half()
    lm = fast.FastQ3LM(thinker).eval().half()
    del model, mods
    gc.collect()
    if args.weights == "int8-b32":
        big = fast.FastQ3EncodeForCoreAI(enc, windows[-1]).eval()
        big = fast.quantize_int8_b32(big, fast.encode_example(big))
        enc = big.enc
        import copy

        pristine = copy.deepcopy(lm) if args.llm_int4 else None
        probe = fast.quantize_int8_b32(fast.Q3StepProbe(lm).eval(), (torch.zeros(1, hidden, dtype=torch.float16),))
        lm = probe.lm
        if args.llm_int4:
            p4 = fast.quantize_int8_b32(fast.Q3StepProbe(pristine).eval(), (torch.zeros(1, hidden, dtype=torch.float16),),
                                        dtype=torch.int4)
            for a, b in zip(lm.layers, p4.lm.layers):
                for name in ("qkv", "o", "gate_up", "down"):
                    setattr(a, name, getattr(b, name))
        print("int8-b32 quantized")
    fast._patch_branch_conversion()
    converter = coreai_torch.TorchConverter()
    manifest_windows = []
    for w in windows:
        e = fast.FastQ3EncodeForCoreAI(enc, w).eval()
        fast.add_fn(converter, e, fast.encode_example(e), f"encode_{w}", fast.ENCODE_INPUTS, fast.ENCODE_OUTPUTS)
        d = fast.FastQ3DecodeForCoreAI(lm, e.S, pre_ids, post_ids, max_new, EOS_IDS).eval()
        fast.add_fn(converter, d, fast.decode_example(d), f"decode_q3_{w}", fast.DECODE_INPUTS, fast.DECODE_OUTPUTS)
        manifest_windows.append({"mel_frames": w, "audio_len": e.S, "asr_bucket": d.B, "cache_rows": d.M})
        print(f"added window {w}: audio rows {e.S}, prompt {d.B}, cache {d.M}")
    prog = converter.to_coreai()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prog.save_asset(output_path)
    (output_path / "qwen3_asr.json").write_text(json.dumps({
        "format": 1,
        "graph": "v2",
        "model_id": args.model,
        "eos_id": EOS,
        "eos_ids": EOS_IDS,
        "asr_text_id": tok.convert_tokens_to_ids("<asr_text>"),
        "max_seq": max(m["cache_rows"] for m in manifest_windows),
        "max_new_tokens": MAX_NEW_TOKENS,
        "embed_n": EMBED_N,
        "hidden": hidden,
        "num_layers": thinker.model.config.num_hidden_layers,
        "kv_heads": thinker.model.config.num_key_value_heads,
        "head_dim": lm.D,
        "n_mels": enc.n_mels,
        "kv_dtype": "float16",
        "weights": args.weights + ("+llm-int4" if args.llm_int4 else ""),
        "asr_pre_ids": pre_ids,
        "asr_post_ids": post_ids,
        "windows": manifest_windows,
    }, indent=1))
    _dump_token_table(tok, output_path, vocab_size)
    print(f"Wrote {output_path} (v2, {args.weights}) + qwen3_asr.json + tokens.json")
    return 0


def requant_int4_mse(lin: torch.nn.Module, w: torch.Tensor, block: int = 32) -> None:
    """Overwrite a coreai-opt int4-b32 Linear's quantized data and scales: per block of `block`
    input channels, the scale (max|w| * alpha / 7.5, alpha in [0.6, 1]) that minimises the squared
    weight error (round-to-nearest, clamp [-8, 7]); the stock rule is alpha = 1."""
    p = lin.parametrizations.weight[0]
    R, C = w.shape
    blk = w.float().view(R, C // block, block)
    mx = blk.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_q, best_s, berr = None, None, None
    for alpha in torch.linspace(0.6, 1.0, 21):
        sc = mx * alpha / 7.5
        q = torch.round(blk / sc).clamp(-8, 7)
        e = (q * sc - blk).pow(2).sum(-1, keepdim=True)
        if best_q is None:
            best_q, best_s, berr = q, sc, e
        else:
            m = e < berr
            best_q, best_s, berr = torch.where(m, q, best_q), torch.where(m, sc, best_s), torch.where(m, e, berr)
    with torch.no_grad():
        p.quantized_data.copy_(best_q.view(R, C).to(p.quantized_data.dtype))
        p.scale.copy_(best_s.view(p.scale.shape).to(p.scale.dtype))


def convert_v3(args, output_path: Path, windows: list[int]) -> int:
    """v3 (fast3.py): encode_<W> + prefill_q3_<W> per window, ONE decode_q3 loop with custom Metal
    attention; LLM weights int8-b32, optionally int4-b32 on chosen groups / layers / lm_head."""
    import copy

    from . import fast, fast3

    if output_path.exists():
        raise SystemExit(f"{output_path} exists — write to a new path (never overwrite in place)")
    if windows == DEFAULT_WINDOWS:
        windows = V2_WINDOWS
    model, processor = load_model(args.model)
    mods = extract_modules(model, processor)
    tok = mods["tokenizer"]
    thinker = model.thinker
    hidden = thinker.model.config.hidden_size
    vocab_size = mods["text_lm"].lm_head.weight.shape[0]
    pre_ids, post_ids = mods["pre_ids"], mods["post_ids"]
    enc = fast.FastQ3Encoder(thinker.audio_tower).eval().half()
    lm = fast.FastQ3LM(thinker).eval().half()
    del model, mods
    gc.collect()
    groups = ["qkv", "o", "gate_up", "down"] if args.llm4 == "all" else [g for g in args.llm4.split(",") if g]
    lo, hi = (0, lm.L) if not args.llm4_layers else tuple(int(x) for x in args.llm4_layers.split(":"))
    want4 = bool(groups) or args.head4
    big = fast.FastQ3EncodeForCoreAI(enc, windows[-1]).eval()
    big = fast.quantize_int8_b32(big, fast.encode_example(big))
    enc = big.enc
    pristine = copy.deepcopy(lm) if want4 else None
    ex = (torch.zeros(1, hidden, dtype=torch.float16),)
    v4 = args.graph == "v4"
    if v4:
        from . import fast4
        assert not want4, "v4: int8 only"
        if args.head2:
            fast4.use_nibble_head(lm, args.head2)
        lm = fast4.quantize_lm(lm, ex, block=args.llm_block)
    else:
        lm = fast.quantize_int8_b32(fast.Q3StepProbe(lm).eval(), ex).lm
    if want4:
        fp = copy.deepcopy(pristine)
        p4 = fast.quantize_int8_b32(fast.Q3StepProbe(pristine).eval(), ex, dtype=torch.int4).lm
        Hs = None
        if args.round4 == "gptq":
            from .gptq import collect_hessians
            wavs = [x.strip() for x in Path(args.calib).read_text().splitlines() if x.strip()]
            hc = Path(args.hess_cache) if args.hess_cache else None
            if hc is not None and hc.exists():
                Hs = torch.load(hc)
                print(f"GPTQ Hessians from {hc}")
            else:
                Hs = collect_hessians(args.model, wavs)
                if hc is not None:
                    torch.save({k: v.float() for k, v in Hs.items()}, hc)

        def requant(lin, w, hname):
            if args.round4 == "mse":
                requant_int4_mse(lin, w)
            elif args.round4 == "gptq":
                from .gptq import gptq_int4
                q, sc = gptq_int4(w, Hs[hname])
                p = lin.parametrizations.weight[0]
                with torch.no_grad():
                    p.quantized_data.copy_(q.to(p.quantized_data.dtype))
                    p.scale.copy_(sc.view(p.scale.shape).to(p.scale.dtype))

        for li in range(lo, hi):
            for name in groups:
                lin = getattr(p4.layers[li], name)
                requant(lin, getattr(fp.layers[li], name).weight.detach(), f"{li}.{name}")
                setattr(lm.layers[li], name, lin)
            print(f"layer {li} int4 {groups}", flush=True)
        if args.head4:
            requant(p4.lm_head, fp.lm_head.weight.detach(), "lm_head")
            lm.lm_head = p4.lm_head
        del fp
    print(f"quantized: int4 {groups} layers {lo}:{hi} head4={args.head4} round={args.round4}")
    fast._patch_branch_conversion()
    if v4:
        fast4._patch_subbyte_2_4()
    else:
        fast._patch_subbyte_in_loops()
    converter = coreai_torch.TorchConverter()
    S_W = {w: fast.FastQ3EncodeForCoreAI(enc, w).S for w in windows}
    bmax = len(pre_ids) + S_W[windows[-1]] + len(post_ids)
    manifest_windows = []
    for w in windows:
        e = fast.FastQ3EncodeForCoreAI(enc, w).eval()
        fast.add_fn(converter, e, fast.encode_example(e), f"encode_{w}", fast.ENCODE_INPUTS, fast.ENCODE_OUTPUTS)
        p = fast3.FastQ3PrefillForCoreAI(lm, e.S, pre_ids, post_ids, bmax).eval()
        fast.add_fn(converter, p, fast3.prefill_example(p), f"prefill_q3_{w}", fast3.PREFILL_INPUTS,
                    fast3.PREFILL_OUTPUTS)
        manifest_windows.append({"mel_frames": w, "audio_len": e.S, "asr_bucket": p.B, "cache_rows": bmax + MAX_NEW_TOKENS})
        print(f"added window {w}: audio rows {e.S}, prompt {p.B} (padded to {bmax})")
    if v4:
        opts = set(filter(None, args.loop_opts.split(",")))
        loop = fast4.FastQ3Loop4ForCoreAI(lm, bmax, MAX_NEW_TOKENS, EOS_IDS, blk=args.block_rows, opts=opts).eval()
    else:
        loop = fast3.FastQ3Loop2ForCoreAI(lm, bmax, MAX_NEW_TOKENS, EOS_IDS, blk=args.block_rows).eval()
    fast.add_fn(converter, loop, fast3.loop_example(loop), "decode_q3", fast3.LOOP_INPUTS, fast3.LOOP_OUTPUTS)
    converter.register_custom_kernels(list(fast3.KERNELS.values()))
    prog = converter.to_coreai()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    prog.save_asset(output_path)
    weights = "int8-b32" + (f"+int4-b32[{','.join(groups)}@{lo}:{hi}]" if groups else "") + \
        ("+head-int4" if args.head4 else "") + (f"+{args.round4}" if want4 else "")
    if v4:
        weights = f"encoder int8-b32, decoder int8-b{args.llm_block}" + \
            (f", head int8 as int4 hi/lo nibbles (two-stage argmax, K={args.head2})" if args.head2 else "")
    (output_path / "qwen3_asr.json").write_text(json.dumps({
        "format": 1,
        "graph": args.graph,
        "loop_opts": args.loop_opts if v4 else "",
        "model_id": args.model,
        "eos_id": EOS,
        "eos_ids": EOS_IDS,
        "asr_text_id": tok.convert_tokens_to_ids("<asr_text>"),
        "max_seq": bmax + MAX_NEW_TOKENS,
        "max_new_tokens": MAX_NEW_TOKENS,
        "block_rows": args.block_rows,
        "embed_n": EMBED_N,
        "hidden": hidden,
        "num_layers": lm.L,
        "kv_heads": lm.KV,
        "head_dim": lm.D,
        "n_mels": enc.n_mels,
        "kv_dtype": "float16",
        "weights": weights,
        "asr_pre_ids": pre_ids,
        "asr_post_ids": post_ids,
        "windows": manifest_windows,
    }, indent=1))
    _dump_token_table(tok, output_path, vocab_size)
    print(f"Wrote {output_path} ({args.graph}, {weights}) + qwen3_asr.json + tokens.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
