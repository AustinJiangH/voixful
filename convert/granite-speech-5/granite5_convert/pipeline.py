"""Pure-torch run of the exported graph split (the Core AI port's contract).

Shared by convert.py (post-palettize self-check) and parity.py (vs HF): host
glue here mirrors the Swift engine exactly — reflect tail, window pick, audio
row count, prompt splice, prefill bucket, greedy step loop.
"""

from __future__ import annotations

import torch

from .models import (
    MAX_NEW_TOKENS,
    MAX_SEQ,
    N_FFT,
    SAMPLES_PER_FRAME,
    GraniteEmbedForCoreAI,
    GranitePrefillForCoreAI,
    GraniteStepForCoreAI,
    audio_tokens,
    enc_frames_for_samples,
)
from .reference import EOS, TRANSCRIBE_PROMPT, chat_prompt

AUDIO_TOKEN = "<|audio|>"


def prompt_ids(processor, instruction: str = TRANSCRIBE_PROMPT) -> tuple[list[int], list[int]]:
    """Chat-template prompt split around the single <|audio|> placeholder."""
    tok = processor.tokenizer
    text = chat_prompt(processor, instruction)
    pre, post = text.split(AUDIO_TOKEN)
    pre_ids = tok(pre, add_special_tokens=False)["input_ids"]
    post_ids = tok(post, add_special_tokens=False)["input_ids"]
    # sanity: matches tokenizing the whole template (audio id in between)
    full = tok(text, add_special_tokens=False)["input_ids"]
    audio_id = tok.convert_tokens_to_ids(AUDIO_TOKEN)
    assert full == pre_ids + [audio_id] + post_ids, (full, pre_ids, post_ids)
    return pre_ids, post_ids


def prefill_bucket(audio_rows: int, overhead: int) -> int:
    p = audio_rows + overhead
    return min(MAX_SEQ, ((p + 31) // 32) * 32 + 32)


def pick_window(windows: list[int], samples: int) -> int:
    n = enc_frames_for_samples(samples)
    for w in sorted(windows):
        if n <= w and samples <= w * SAMPLES_PER_FRAME - N_FFT // 2:
            return w
    return max(windows)


def padded_audio(wav: torch.Tensor, frames: int) -> tuple[torch.Tensor, int]:
    """Window-pad with the stft reflect tail after the real samples."""
    S = min(wav.shape[-1], frames * SAMPLES_PER_FRAME - N_FFT // 2)
    buf = torch.zeros(1, frames * SAMPLES_PER_FRAME)
    buf[0, :S] = wav[:S]
    half = N_FFT // 2
    k = torch.arange(min(half, S - 1))
    buf[0, S + k] = wav[S - 2 - k]
    return buf, S


def generate(prefill, step, embeds, prompt_len, bucket, hidden, max_new=MAX_NEW_TOKENS) -> list[int]:
    padded = torch.zeros(1, bucket, hidden)
    padded[:, :prompt_len] = embeds
    with torch.no_grad():
        tok, k_out, v_out = prefill(padded, torch.tensor([prompt_len - 1], dtype=torch.int32))
        L = k_out.shape[2]
        step.k_cache.zero_()
        step.v_cache.zero_()
        step.k_cache[:, 0, :, :L, :] = k_out
        step.v_cache[:, 0, :, :L, :] = v_out
        out: list[int] = []
        pos = prompt_len
        while len(out) < max_new and pos < MAX_SEQ:
            t = int(tok.item())
            if t == EOS:
                break
            out.append(t)
            tok = step(torch.tensor([t], dtype=torch.int32), torch.tensor([pos], dtype=torch.int32))
            pos += 1
    return out


class TorchPipeline:
    """encoder wrappers per window + one embed/step; prefill built per bucket."""

    def __init__(self, model, encoders: dict[int, torch.nn.Module], pre_ids, post_ids):
        self.model = model
        self.encoders = encoders
        self.pre_ids, self.post_ids = pre_ids, post_ids
        self.embed = GraniteEmbedForCoreAI(model).eval()
        self.step = GraniteStepForCoreAI(model).eval()
        self.hidden = model.config.text_config.hidden_size
        self._prefills: dict[int, torch.nn.Module] = {}

    def audio_embeds(self, wav: torch.Tensor) -> tuple[torch.Tensor, int]:
        w = pick_window(list(self.encoders), wav.shape[-1])
        buf, S = padded_audio(wav, w)
        with torch.no_grad():
            emb = self.encoders[w](buf, torch.tensor([S], dtype=torch.int32))
        rows = audio_tokens(enc_frames_for_samples(S))
        return emb[:, :rows], w

    def transcribe_ids(self, wav: torch.Tensor, max_new: int = MAX_NEW_TOKENS) -> list[int]:
        audio, w = self.audio_embeds(wav)
        with torch.no_grad():
            pe = self.embed(torch.tensor([self.pre_ids], dtype=torch.int32))
            po = self.embed(torch.tensor([self.post_ids], dtype=torch.int32))
        emb = torch.cat([pe, audio, po], dim=1)
        P = emb.shape[1]
        # bucket is per WINDOW (sized for its full audio-row count), as exported
        bucket = prefill_bucket(audio_tokens(w), len(self.pre_ids) + len(self.post_ids))
        if bucket not in self._prefills:
            self._prefills[bucket] = GranitePrefillForCoreAI(self.model, bucket).eval()
        return generate(self._prefills[bucket], self.step, emb, P, bucket, self.hidden, max_new)
