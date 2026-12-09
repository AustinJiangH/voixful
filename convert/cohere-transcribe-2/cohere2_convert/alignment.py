"""Word timestamps for Cohere Transcribe 2: the upstream reference and the
export of the alignment heads.

Upstream (transformers `cohere_asr_v2`, verified against its source):

  * word timestamp head: a 1x1 Conv1d (= Linear) from the output of encoder
    block `word_timestamp_layer` (8 on both sizes, before the final norm) to
    `alignment_head_config.vocab_size` classes (14965) per encoder frame
    (80 ms). It is a CTC head over the alignment tokenizer's vocabulary (a
    byte-fallback BPE in `alignment_tokenizer/`), the word-start marker "▁"
    (the last class) being the blank.
  * word boundary head: projects the output of block `word_boundary_layer`
    (Nano 18, 2.0 24) to 256 channels, repeats every encoder frame over its 8
    spectrogram frames (+ a learned per-subframe embedding), adds a k5 Conv1d
    of the log-mel features, then 4 residual blocks (masked GroupNorm(1) ->
    dilated k5 conv -> SiLU -> 1x1 conv) and a 1x1 classifier to 2 logits
    (word start, word end) per 10 ms spectrogram frame.
  * `processor.align_word_timestamps`: the transcript is split into words
    (Metaspace on the tokenizer's normalized text; Chinese/Japanese: the
    tokenizer's pieces), each word NFKC + casefolded and encoded with the
    alignment tokenizer (blank dropped); torchaudio `forced_align` (CTC
    Viterbi) of those labels over the head's log-softmax frames (each frame
    split in two if there are too few); `merge_tokens` spans x 8 give each
    word's first/last spectrogram frame; finally a DP (`_place_word_boundaries`)
    moves every start/end within 48 frames to maximize the boundary head's
    log-sigmoid scores minus 0.05 per frame moved, keeping words in order and
    >= 6 frames long.

`python -m cohere2_convert.alignment reference --model nano --out DIR` dumps
the upstream word times (fp32, dither 0, language explicit, `clean` mode, the
engine's defaults) for the parity clips as JSON fixtures.
"""

from __future__ import annotations

import argparse
import json
import os
import unicodedata
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .reference import load_model, load_wav, model_id

SAMPLE_RATE = 16000
REPO = Path(__file__).resolve().parents[3]
GAP = 6400   # 0.4 s of digital zeros between clips of a long-form fixture


# ================================================================= clips

@lru_cache(maxsize=None)
def upstream_clip_dir(name: str = "nano") -> Path:
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(model_id(name), allow_patterns=["tests/audio/*.wav"])) / "tests" / "audio"


def clip_language(file: str) -> str:
    code = file.split("_")[0]
    return {"cmn": "zh"}.get(code, code)


def short_clips() -> list[dict]:
    """fixtures/sample.wav + the 28 upstream FLEURS test clips (2 per language)."""
    clips = [{"name": "sample", "files": ["fixtures/sample.wav"], "language": "en"}]
    for f in sorted(os.listdir(upstream_clip_dir())):
        if f.endswith(".wav"):
            clips.append({"name": f[:-4], "files": [f"hf:{f}"], "language": clip_language(f)})
    return clips


def long_clips() -> list[dict]:
    """Concatenations past the 35 s window (LongForm chunks them)."""
    return [
        {"name": "long_en", "language": "en",
         "files": ["hf:en_us-1852__row_000300.wav", "hf:en_us-1671__row_000110.wav",
                   "fixtures/sample.wav", "hf:en_us-1852__row_000300.wav"]},
        {"name": "long_zh", "language": "zh",
         "files": ["hf:cmn_hans_cn-1759__row_000709.wav", "hf:cmn_hans_cn-1972__row_000562.wav"]},
    ]


def resolve(file: str) -> Path:
    return upstream_clip_dir() / file[3:] if file.startswith("hf:") else REPO / file


def clip_audio(clip: dict) -> np.ndarray:
    """The clip's files joined with GAP zeros between them (the Swift tests
    rebuild the same buffer from the same recipe)."""
    parts = []
    for i, f in enumerate(clip["files"]):
        if i:
            parts.append(np.zeros(GAP, dtype=np.float32))
        parts.append(load_wav(str(resolve(f))))
    return np.concatenate(parts)


# ============================================================ export

ALIGN_PREFIX = "encode_ts_"


class Cohere2EncoderTSForCoreAI(nn.Module):
    """`encode_<F>` plus the two alignment heads, as `encode_ts_<F>`:

      (mel [1,128,F] f32, length [1] i32)
        -> cross_k, cross_v   exactly as encode_<F> (same wrapper, same weights)
        -> ctc_logprobs [1, T, V] f16   log-softmax of the word timestamp head per encoder frame
        -> boundary [1, F, 2] f32      word-start / word-end logits per spectrogram frame
                                       (zero past `length`, as upstream)

    The heads read the outputs of two encoder blocks. They are tapped without
    copying the encoder forward: models.rms_norm is called on every block's
    input (`norm_feed_forward1` of block L+1 sees block L's output, `out_norm`
    the last one's), so a tap on those two norms captures exactly
    `encoder_hidden_states[L + 1]` (checked by `check_hidden_state_indexing`
    upstream, and by `verify_taps` here against HF's hidden states).
    """

    def __init__(self, base, model: nn.Module):
        super().__init__()
        self.base = base                                   # Cohere2EncoderForCoreAI (shared modules)
        self.head = model.alignment_head
        cfg = model.config.alignment_head_config
        self.ts_layer = cfg.word_timestamp_layer
        self.wb_layer = cfg.word_boundary_layer
        layers = model.model.encoder.layers
        def tap_norm(layer):
            return layers[layer + 1].norm_feed_forward1 if layer + 1 < len(layers) else model.model.encoder.out_norm
        self._tap_ids = {id(tap_norm(self.ts_layer)): "ts", id(tap_norm(self.wb_layer)): "wb"}
        self.frames = base.frames
        self.n_mels = base.n_mels
        self.T = base.T
        self.register_buffer("arF", torch.arange(base.frames, dtype=torch.int32))

    def _run_base(self, mel, length):
        from . import models

        taps: dict[str, torch.Tensor] = {}
        orig = models.rms_norm

        def tapped(norm, x):
            key = self._tap_ids.get(id(norm))
            if key is not None and key not in taps:
                taps[key] = x
            return orig(norm, x)

        models.rms_norm = tapped
        try:
            ck, cv = self.base(mel, length)
        finally:
            models.rms_norm = orig
        assert set(taps) == {"ts", "wb"}, f"encoder taps missing: {sorted(taps)}"
        return ck, cv, taps["ts"], taps["wb"]

    @staticmethod
    def _masked_group_norm(norm, x, m, count):
        """GroupNorm(1) over (channels, valid frames), fp16-safe: per-frame
        channel means first (256 terms), then the time sum of means already
        divided by the frame count, so no partial sum exceeds the result."""
        mean = (x.mean(1, keepdim=True) * m / count).sum(2, keepdim=True)      # [1,1,1]
        d = x - mean
        var = ((d * d).mean(1, keepdim=True) * m / count).sum(2, keepdim=True)
        y = d * torch.rsqrt(var + norm.eps)
        y = y * norm.weight.view(1, -1, 1) + norm.bias.view(1, -1, 1)
        return y * m

    def forward(self, mel: torch.Tensor, length: torch.Tensor):
        ck, cv, h_ts, h_wb = self._run_base(mel, length)
        return (ck, cv) + run_heads(self, mel, length, h_ts, h_wb)


def run_heads(w, mel: torch.Tensor, length: torch.Tensor, h_ts: torch.Tensor, h_wb: torch.Tensor):
    """The two alignment heads on the tapped block outputs (`w`: a TS wrapper
    with `head`, `ts_layer`, `frames`, `arF`) -> (ctc_logprobs f16, boundary f32)."""
    head = w.head
    # word timestamp (CTC) head: 1x1 conv == linear over the block output
    conv = head.word_timestamp_head[str(w.ts_layer)]
    logits = F.linear(h_ts, conv.weight.squeeze(-1), conv.bias)                # [1,T,V]
    logprobs = torch.log_softmax(logits.float(), dim=-1)
    # word boundary head on the spectrogram frames
    proj = head.projector
    F_ = w.frames
    e = proj.encoder_projection(h_wb)[:, :, None] + proj.subframe_embeddings      # [1,T,8,C]
    e = e.reshape(1, -1, e.shape[-1])
    if e.shape[1] >= F_:
        e = e[:, :F_]
    else:
        e = torch.cat([e, torch.zeros(1, F_ - e.shape[1], e.shape[2], dtype=e.dtype)], dim=1)
    x = e.transpose(1, 2) + proj.mel_projection(mel)                            # [1,C,F]
    m = (w.arF < length.reshape(1)).to(x.dtype).view(1, 1, F_)
    count = length.reshape(1, 1, 1).to(x.dtype)
    for blk in head.word_boundary_head.blocks:
        h = Cohere2EncoderTSForCoreAI._masked_group_norm(blk.norm, x, m, count)
        h = blk.pointwise_conv(blk.activation(blk.conv(h)))
        x = x + h
    b = head.word_boundary_head.classifier(x) * m                               # [1,2,F]
    return logprobs.to(torch.float16), b.transpose(1, 2).float()


class Cohere2FastEncodeTSFn(nn.Module):
    """`encode_ts_<F>` on the fast encoder graph (fast_encoder.py): the window's
    `Cohere2FastEncodeFn` built with `taps=(word_timestamp_layer,
    word_boundary_layer)` returns those block outputs explicitly — no norm
    monkey-patching — and the heads run on them in fp32 (as upstream)."""

    def __init__(self, fn, model: nn.Module):
        super().__init__()
        cfg = model.config.alignment_head_config
        self.ts_layer = cfg.word_timestamp_layer
        self.wb_layer = cfg.word_boundary_layer
        assert fn.taps == (self.ts_layer, self.wb_layer), fn.taps
        self.fn = fn
        self.head = model.alignment_head
        self.frames = fn.frames
        self.n_mels = fn.n_mels
        self.register_buffer("arF", torch.arange(fn.frames, dtype=torch.int32))

    def forward(self, mel: torch.Tensor, length: torch.Tensor):
        ck, cv, h_ts, h_wb = self.fn(mel, length)
        return (ck, cv) + run_heads(self, mel, length, h_ts, h_wb)


HEADS_PREFIX = "heads_"
HEADS_COMPANION = "timestamps.aimodel"


class Cohere2HeadsFn(nn.Module):
    """The alignment heads alone for one window, `heads_<F>`, in the
    `timestamps.aimodel` companion: the asset's `encode_<F>` returns the two
    tapped block outputs (h_ts, h_wb [1, T, hidden] f16) next to cross_k /
    cross_v, so word timestamps cost one small extra dispatch and the asset
    carries no second copy of the encoder graph per window.

      (h_ts, h_wb [1,T,hidden] f16, mel [1,128,F] f32, length [1] i32)
        -> ctc_logprobs [1,T,V] f16, boundary [1,F,2] f32"""

    def __init__(self, model: nn.Module, frames: int):
        super().__init__()
        from .models import enc_frames

        cfg = model.config.alignment_head_config
        self.ts_layer = cfg.word_timestamp_layer
        self.wb_layer = cfg.word_boundary_layer
        self.head = model.alignment_head
        self.frames = frames
        self.T = enc_frames(frames)
        self.hidden = model.config.encoder_config.hidden_size
        self.n_mels = model.config.encoder_config.num_mel_bins
        self.register_buffer("arF", torch.arange(frames, dtype=torch.int32))

    def forward(self, h_ts, h_wb, mel, length):
        return run_heads(self, mel, length, h_ts.float(), h_wb.float())


def build_heads_companion(model: nn.Module, windows: list[int], out: Path) -> list[str]:
    """Write `timestamps.aimodel` (heads_<F> for every window) at `out`."""
    import coreai_torch

    conv = coreai_torch.TorchConverter()
    names = []
    for w in windows:
        fn = Cohere2HeadsFn(model, w).eval()
        h = torch.zeros(1, fn.T, fn.hidden, dtype=torch.float16)
        args = (h, h.clone(), torch.zeros(1, fn.n_mels, w), torch.tensor([w], dtype=torch.int32))
        ep = torch.export.export(fn, args=args).run_decompositions(coreai_torch.get_decomp_table())
        conv.add_exported_program(ep, entrypoint_name=f"{HEADS_PREFIX}{w}",
                                  input_names=["h_ts", "h_wb", "mel", "length"],
                                  output_names=["ctc_logprobs", "boundary"])
        names.append(f"{HEADS_PREFIX}{w}")
    prog = conv.to_coreai()
    if hasattr(prog, "optimize"):
        prog.optimize()
    prog.save_asset(out)
    return names


class AlignmentHeadsHandle(nn.Module):
    """The alignment heads alone, as a palettization handle (never exported)."""

    def __init__(self, model: nn.Module):
        super().__init__()
        self.head = model.alignment_head
        self.hidden = model.config.encoder_config.hidden_size
        self.n_mels = model.config.encoder_config.num_mel_bins

    def forward(self, h: torch.Tensor, mel: torch.Tensor) -> torch.Tensor:
        hd = self.head
        out = hd.word_timestamp_head[str(next(iter(hd.word_timestamp_head.keys())))](h).sum()
        x = hd.projector.encoder_projection(h).sum() + hd.projector.mel_projection(mel).sum()
        y = hd.projector.mel_projection(mel)
        for blk in hd.word_boundary_head.blocks:
            y = blk.pointwise_conv(blk.conv(y))
        return out + x + hd.word_boundary_head.classifier(y).sum()


def palettize_heads(model: nn.Module, kind: str, workers: int = 8) -> None:
    """Palettize the alignment heads in place ('none' keeps them float; Core AI
    then stores them in fp16)."""
    if kind == "none":
        return
    from .convert import _palettize

    handle = AlignmentHeadsHandle(model).eval()
    _palettize(handle, (torch.zeros(1, 16, handle.hidden), torch.zeros(1, handle.n_mels, 64)), kind, workers)


def export_encoder_ts(wrapper: Cohere2EncoderTSForCoreAI):
    import coreai_torch

    mel = torch.zeros(1, wrapper.n_mels, wrapper.frames, dtype=torch.float32)
    length = torch.tensor([wrapper.frames], dtype=torch.int32)
    ep = torch.export.export(wrapper, args=(mel, length))
    return ep.run_decompositions(coreai_torch.get_decomp_table())


def add_timestamp_functions(converter, encoders: dict, model: nn.Module) -> list[str]:
    """Add `encode_ts_<F>` for every window to the converter."""
    names = []
    for w, base in sorted(encoders.items()):
        wrapper = Cohere2EncoderTSForCoreAI(base, model).eval()
        name = f"{ALIGN_PREFIX}{w}"
        converter.add_exported_program(
            export_encoder_ts(wrapper), entrypoint_name=name,
            input_names=["mel", "length"],
            output_names=["cross_k", "cross_v", "ctc_logprobs", "boundary"])
        names.append(name)
    return names


def write_alignment_sidecars(output_path: Path, model: nn.Module, processor, heads_quantize: str,
                             split: bool = False) -> None:
    """`alignment_tokenizer.json` (upstream's, verbatim) + `cohere2_alignment.json`
    (what the Swift aligner needs); their presence is what turns timestamps on."""
    src = Path(processor.alignment_tokenizer.name_or_path)
    tok_json = None
    for cand in (src / "tokenizer.json", src / "alignment_tokenizer" / "tokenizer.json"):
        if cand.exists():
            tok_json = cand
            break
    if tok_json is None:
        from huggingface_hub import hf_hub_download

        tok_json = Path(hf_hub_download(model.config.name_or_path or processor.alignment_tokenizer.name_or_path,
                                        "alignment_tokenizer/tokenizer.json"))
    (output_path / "alignment_tokenizer.json").write_bytes(tok_json.read_bytes())
    cfg = model.config.alignment_head_config
    blank = processor.alignment_tokenizer.convert_tokens_to_ids(processor.word_start_token)
    (output_path / "cohere2_alignment.json").write_text(json.dumps({
        "format": 1,
        "function_prefix": HEADS_PREFIX if split else ALIGN_PREFIX,
        # split: encode_<F> returns h_ts / h_wb and heads_<F> lives in the companion
        **({"mode": "split", "companion": HEADS_COMPANION} if split else {}),
        "tokenizer": "alignment_tokenizer.json",
        "vocab_size": cfg.vocab_size,
        "blank_id": blank,
        "subsampling_factor": processor.subsampling_factor,
        "word_boundary_window_frames": processor.word_boundary_window_frames,
        "word_boundary_penalty": processor.word_boundary_penalty,
        "word_boundary_min_duration_frames": processor.word_boundary_min_duration_frames,
        "word_timestamp_layer": cfg.word_timestamp_layer,
        "word_boundary_layer": cfg.word_boundary_layer,
        "heads_quantize": heads_quantize,
        "no_space_languages": ["ja", "zh"],
    }, indent=1))


# ============================================================ reference

def check_hidden_state_indexing(model, processor, wav: np.ndarray) -> None:
    """`encoder_hidden_states[L + 1]` (what the heads read) must be the output of
    encoder block L, i.e. index 0 is the subsampler output. Verified with hooks."""
    feats = processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    outs = {}
    layers = model.model.encoder.layers
    hooks = [layers[i].register_forward_hook(lambda m, a, o, i=i: outs.__setitem__(i, o[0] if isinstance(o, tuple) else o))
             for i in range(len(layers))]
    try:
        with torch.no_grad():
            enc = model.model.encoder(feats["input_features"], attention_mask=feats["attention_mask"],
                                      output_hidden_states=True)
    finally:
        for h in hooks:
            h.remove()
    hs = enc.hidden_states
    assert len(hs) == len(layers) + 1, len(hs)
    for i in range(len(layers)):
        assert torch.equal(hs[i + 1], outs[i]), f"hidden_states[{i + 1}] != block {i} output"


def upstream_word_times(model, processor, wav: np.ndarray, language: str, mode: str = "clean",
                        ctc_only: bool = False) -> dict:
    """Upstream generate + align_word_timestamps (one text per chunk row, the
    long-form path that shifts each chunk's times by its start)."""
    inp = processor.apply_transcription_request(wav, language=language, transcript_mode=mode)
    flag = "return_word_timestamp_logits" if ctc_only else "return_alignment_logits"
    with torch.no_grad():
        out = model.generate(**inp, max_length=512, **{flag: True})
    rows = processor.tokenizer.batch_decode(out.sequences, skip_special_tokens=True)
    ts = processor.align_word_timestamps(
        rows, out.alignment_logits, inp["attention_mask"], language=language,
        audio_chunk_index=inp["audio_chunk_index"])
    assert len(ts) == 1
    res = ts[0]
    return {
        "text": res["text"],
        "rows": [r.strip() for r in rows],
        "chunk_frames": [int(x) for x in inp["attention_mask"].sum(-1).tolist()],
        "words": [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in res["chunks"]],
        "unaligned": res["unaligned_words"],
        "alignment_error": res["alignment_error"],
    }


def word_labels(processor, text: str, language: str) -> list[dict]:
    """Every word of `text` with its alignment-tokenizer labels (the Swift
    tokenizer port is tested against these)."""
    words, _, _ = processor._alignment_targets(text, language)
    return [{"text": w, "nfkc_casefold": unicodedata.normalize("NFKC", w).casefold(), "labels": l}
            for w, l in words]


def cmd_reference(args) -> int:
    model, processor = load_model(args.model, dither=0.0)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    check_hidden_state_indexing(model, processor, clip_audio(short_clips()[0]))
    print("hidden_states[L+1] == output of encoder block L: verified")
    cfg = model.config.alignment_head_config
    clips = short_clips() + long_clips()
    if args.only:
        clips = [c for c in clips if c["name"] in args.only.split(",")]
    fixtures = []
    for clip in clips:
        wav = clip_audio(clip)
        full = upstream_word_times(model, processor, wav, clip["language"])
        ctc = upstream_word_times(model, processor, wav, clip["language"], ctc_only=True)
        assert ctc["text"] == full["text"]
        entry = {
            "name": clip["name"], "files": clip["files"], "gap_samples": GAP,
            "language": clip["language"], "mode": "clean", "samples": int(len(wav)),
            **full,
            "ctc_words": ctc["words"],
            "labels": word_labels(processor, full["text"], clip["language"]),
        }
        fixtures.append(entry)
        print(f"{clip['name']} [{clip['language']}] {len(wav) / SAMPLE_RATE:.1f}s "
              f"{len(full['words'])} words, {len(full['rows'])} chunk(s), err={full['alignment_error']}: "
              f"{full['text'][:70]!r}")
    doc = {
        "format": 1,
        "model_id": model_id(args.model),
        "reference": "transformers generate(return_alignment_logits=True) + align_word_timestamps, "
                     "fp32, dither 0, language explicit, clean mode",
        "alignment_head_config": {k: getattr(cfg, k) for k in
                                  ("word_timestamp_layer", "word_boundary_layer", "vocab_size")},
        "clips": fixtures,
    }
    path = out / f"cohere2-{args.model}-word-times.json"
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1))
    print(f"wrote {path}")
    return 0


def time_errors(ref_words: list[dict], words: list[dict]) -> list[float]:
    """|start| and |end| errors (seconds) of `words` vs `ref_words`, matched in
    order by text (difflib on the word texts, so a differing word is skipped)."""
    import difflib

    a = [w["text"] for w in ref_words]
    b = [w["text"] for w in words]
    errs = []
    for blk in difflib.SequenceMatcher(a=a, b=b, autojunk=False).get_matching_blocks():
        for k in range(blk.size):
            r, w = ref_words[blk.a + k], words[blk.b + k]
            errs += [abs(r["start"] - w["start"]), abs(r["end"] - w["end"])]
    return errs


def summarize(errs: list[float]) -> str:
    if not errs:
        return "n=0"
    e = np.array(errs) * 1000
    return (f"n={len(e)} median={np.median(e):.0f}ms p95={np.percentile(e, 95):.0f}ms "
            f"max={e.max():.0f}ms exact={np.mean(e < 0.5) * 100:.0f}%")


def cmd_check(args) -> int:
    """Torch run of `encode_ts_<F>` (host mel, padded window) through upstream's
    own `align_word_timestamps` on the reference text, vs the reference times."""
    from transformers.models.cohere_asr_v2.modeling_cohere_asr_v2 import CohereAsrV2AlignmentLogits

    from .models import Cohere2EncoderForCoreAI, enc_frames
    from .pipeline import pick_window
    from .reference import host_mel, mel_filters

    model, processor = load_model(args.model, dither=0.0)
    palettize_heads(model, args.heads_quantize)
    windows = [800, 1600, 3500]
    t_max = enc_frames(windows[-1])
    encs = {w: Cohere2EncoderTSForCoreAI(Cohere2EncoderForCoreAI(model, w, t_max).eval(), model).eval()
            for w in windows}
    filters = mel_filters(processor)
    doc = json.loads(Path(args.fixtures).read_text())
    by_lang: dict[str, list[float]] = {}
    for clip in doc["clips"]:
        if len(clip["rows"]) != 1:
            continue
        wav = clip_audio(clip)
        mel, valid = host_mel(wav, filters)
        w = pick_window(windows, valid)
        buf = torch.zeros(1, mel.shape[0], w)
        buf[0, :, :valid] = torch.from_numpy(mel[:, :valid])
        with torch.no_grad():
            _, _, lp, b = encs[w](buf, torch.tensor([valid], dtype=torch.int32))
        n = enc_frames(valid)
        logits = CohereAsrV2AlignmentLogits(word_timestamp_logits=lp[:, :n].float(),
                                            word_boundary_logits=b[:, :valid])
        res = processor.align_word_timestamps(clip["text"], logits, torch.ones(1, valid, dtype=torch.long),
                                              language=clip["language"])
        words = [{"text": c["text"], "start": c["timestamp"][0], "end": c["timestamp"][1]} for c in res["chunks"]]
        errs = time_errors(clip["words"], words)
        by_lang.setdefault(clip["language"], []).extend(errs)
        if args.verbose:
            print(f"{clip['name']}: {summarize(errs)}")
    allerr = [e for v in by_lang.values() for e in v]
    for lang in sorted(by_lang):
        print(f"  {lang}: {summarize(by_lang[lang])}")
    print(f"heads={args.heads_quantize} ALL: {summarize(allerr)}")
    return 0


TOKENIZER_PROBES = [
    "Straße", "STRASSE", "ΣΊΣΥΦΟΣ", "Ὀδυσσεύς", "3.14", "U.S.", "e-mail", "١٫٥", "٣٫١٤", "Ⅻ", "ﬁnance",
    "naïve", "Ünïcödé", "C++", "50%", "$5", "“quoted”", "it's", "l'université", "—", "...", "1.", ".5",
    "x²", "café", "İstanbul", "ǅemal", "한국어", "ﾊﾝｶｸ", "ｆｕｌｌ", "日本語", "中文。", "Ελληνικά;", "مرحبا،",
    "Tiếng", "Việt", "żółć", "Łódź", "Ħ", "🙂", "a\u200db", "tab\tsep", "",
]


def cmd_vectors(args) -> int:
    """Synthetic test vectors for the Swift aligner: torchaudio forced_align +
    merge_tokens, upstream `_place_word_boundaries`, and alignment-tokenizer
    labels of tricky words (same processor code path as the reference)."""
    from torchaudio.functional import forced_align, merge_tokens
    from transformers import AutoProcessor
    from transformers.models.cohere_asr_v2.processing_cohere_asr_v2 import _place_word_boundaries

    rng = np.random.default_rng(1234)
    ctc = []
    for case in range(40):
        C = int(rng.integers(2, 9))
        L = int(rng.integers(1, 12))
        targets = rng.integers(0, C - 1, size=L).tolist()          # blank = C - 1
        if case % 5 == 0 and L > 1:
            targets[1] = targets[0]                                # adjacent repeat
        R = sum(a == b for a, b in zip(targets, targets[1:]))
        T = L + R + int(rng.integers(0, 15))
        if case % 7 == 0:
            lp = np.zeros((T, C), np.float32)                      # all ties
        elif case % 7 == 1:
            lp = np.round(rng.normal(size=(T, C)), 0).astype(np.float32)   # many ties
        else:
            lp = rng.normal(size=(T, C)).astype(np.float32) * 3
        lp = torch.from_numpy(lp).log_softmax(-1) if case % 7 != 0 else torch.from_numpy(lp)
        labels, scores = forced_align(lp[None], torch.tensor([targets], dtype=torch.int32), blank=C - 1)
        spans = merge_tokens(labels[0], scores[0], blank=C - 1)
        ctc.append({"T": T, "C": C, "targets": targets, "log_probs": lp.flatten().tolist(),
                    "spans": [[sp.start, sp.end] for sp in spans]})
    dp = []
    for case in range(40):
        n = int(rng.integers(20, 200))
        words = int(rng.integers(1, 8))
        starts = np.sort(rng.integers(0, n, size=2 * words)).astype(float)
        anchors = [(float(starts[2 * i]), float(starts[2 * i + 1])) for i in range(words)]
        ss = np.log(1 / (1 + np.exp(-rng.normal(size=n) * 4)))
        es = np.log(1 / (1 + np.exp(-rng.normal(size=n) * 4)))
        window = float(rng.choice([4, 12, 48]))
        min_duration = int(rng.choice([1, 3, 6]))
        res = _place_word_boundaries(ss, es, anchors, window=window, penalty=0.05, min_duration=min_duration)
        dp.append({"start_scores": ss.tolist(), "end_scores": es.tolist(), "anchors": anchors,
                   "window": window, "penalty": 0.05, "min_duration": min_duration,
                   "result": None if res is None else [list(map(int, r)) for r in res]})
    processor = AutoProcessor.from_pretrained(model_id(args.model))
    tok = []
    for w in TOKENIZER_PROBES:
        labels = processor._map_to_ctc_labels(w, no_space=False)
        tok.append({"text": w, "nfkc_casefold": unicodedata.normalize("NFKC", w).casefold(),
                    "words": [{"text": t, "labels": l} for t, l in labels]})
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    path = out / "aligner-vectors.json"
    path.write_text(json.dumps({"format": 1, "ctc": ctc, "dp": dp, "tokenizer": tok}, ensure_ascii=False))
    print(f"wrote {path}: {len(ctc)} ctc, {len(dp)} dp, {len(tok)} tokenizer cases")
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="cohere2-alignment")
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("reference", help="dump upstream word times as JSON fixtures")
    r.add_argument("--model", default="nano")
    r.add_argument("--out", default=str(REPO / "fixtures" / "cohere2-timestamps"))
    r.add_argument("--only", default=None, help="comma-separated clip names")
    r.set_defaults(fn=cmd_reference)
    c = sub.add_parser("check", help="torch encode_ts wrapper + upstream aligner vs the reference")
    c.add_argument("--model", default="nano")
    c.add_argument("--fixtures", required=True)
    c.add_argument("--heads-quantize", default="none", choices=["none", "palette8", "palette6", "palette4"])
    c.add_argument("--verbose", action="store_true")
    c.set_defaults(fn=cmd_check)
    v = sub.add_parser("vectors", help="synthetic aligner test vectors")
    v.add_argument("--model", default="nano")
    v.add_argument("--out", default=str(REPO / "fixtures" / "cohere2-timestamps"))
    v.set_defaults(fn=cmd_vectors)
    args = ap.parse_args(argv)
    return args.fn(args)


if __name__ == "__main__":
    raise SystemExit(main())
