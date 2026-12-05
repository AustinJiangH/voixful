"""The host side of the engine, in Python: what the Swift engine does around the graphs.

``LMHost`` owns the state buffers (GDN conv histories / recurrent states, attention K/V caches), sums the embedding
rows from the bundled tables (speaker row and condition rows replaced), feeds a prompt through ``prefill_<T>`` blocks
greedily (largest first, never padded) and single steps. ``ZacHost`` owns the codec stream state and runs the
overlap-add iSTFT + FIR mixer + resampler (``zonos3.codec.stream_host``, the NumPy port of the ggml / web servers).

The callables are either the torch wrappers (milestone 2) or Core AI functions (milestone 3), behind one interface:
``run(name, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]``.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
import torch

from .models import ATT_D, ATT_KV, DIM, GDN_CH, GDN_D, GDN_H, GDN_K, MASK_NEG, MAX_SEQ, N_CB, rope_tables

TEXT_PAD = 8196
AUDIO_PAD = 4097
EOA = 4096

Runner = Callable[[str, dict], dict]


class Tables:
    """Host lookup tables (fp32 views of the checkpoint's bf16 tables) and the speaker projection."""

    def __init__(self, lm):
        self.audio = [e.weight.detach().float().numpy() for e in lm.multi_embedder.embedders[:N_CB]]  # 10 x [4098, D]
        self.text = lm.multi_embedder.embedders[N_CB].weight.detach().float().numpy()                 # [8197, D]
        self.cond = [e.weight.detach().float().numpy() for e in lm.condition_embeddings]              # [11|11|31, D]
        self.spk_w = lm.speaker_projection.weight.detach().float()
        self.spk_b = lm.speaker_projection.bias.detach().float()

    def project_speaker(self, vec: np.ndarray) -> np.ndarray:
        return torch.nn.functional.linear(torch.as_tensor(vec, dtype=torch.float32), self.spk_w, self.spk_b).numpy()

    def embed(self, rows: np.ndarray, speaker: np.ndarray | None = None, speaker_row: int = -1,
              conditions: list[int] | None = None, condition_start: int = -1, row0: int = 0) -> np.ndarray:
        """rows [N, 11] at absolute positions row0.. -> [N, D] fp32 (speaker / condition rows replaced)."""
        x = np.zeros((len(rows), DIM), np.float32)
        for cb in range(N_CB):
            x += self.audio[cb][rows[:, cb]]
        x += self.text[rows[:, N_CB]]
        for i in range(len(rows)):
            r = row0 + i
            if speaker is not None and r == speaker_row:
                x[i] = speaker
            if conditions is not None and condition_start <= r < condition_start + len(conditions):
                j = r - condition_start
                x[i] = self.cond[j][conditions[j]]
        return x


class LMHost:
    def __init__(self, run: Runner, blocks=(32, 8), dtype=np.float32, n_gdn=9, n_att=2):
        self.run, self.blocks, self.dtype = run, sorted(blocks, reverse=True), dtype
        self.n_gdn, self.n_att = n_gdn, n_att
        self.reset()

    def reset(self):
        self.conv = np.zeros((self.n_gdn, GDN_CH, GDN_K - 1), self.dtype)
        self.gdn = np.zeros((self.n_gdn, GDN_H, GDN_D, GDN_D), np.float32)
        self.k = np.zeros((self.n_att, MAX_SEQ, ATT_KV, ATT_D), self.dtype)
        self.v = np.zeros((self.n_att, MAX_SEQ, ATT_KV, ATT_D), self.dtype)
        self.pos = 0
        self.calls: list[int] = []

    def _call(self, emb: np.ndarray) -> np.ndarray:
        T = len(emb)
        if self.pos + T > MAX_SEQ:
            raise ValueError(f"context full ({self.pos} + {T} > {MAX_SEQ})")
        cos, sin = rope_tables(torch.arange(self.pos, self.pos + T))
        mask = np.where(np.arange(MAX_SEQ) < self.pos, 0.0, MASK_NEG).astype(self.dtype).reshape(1, MAX_SEQ)
        name = "step_zonos3" if T == 1 else f"prefill_zonos3_{T}"
        out = self.run(name, {
            "emb": emb.astype(self.dtype), "rope_cos": cos.numpy().astype(self.dtype),
            "rope_sin": sin.numpy().astype(self.dtype), "cache_mask": mask,
            "conv_state": self.conv, "gdn_state": self.gdn, "k_cache": self.k, "v_cache": self.v,
        })
        self.conv = out["conv_state_out"].astype(self.dtype)
        self.gdn = out["gdn_state_out"].astype(np.float32)
        self.k[:, self.pos:self.pos + T] = out["k_new"]
        self.v[:, self.pos:self.pos + T] = out["v_new"]
        self.pos += T
        self.calls.append(T)
        return out["logits"].astype(np.float32)

    def prefill(self, emb: np.ndarray) -> np.ndarray:
        """Greedy block decomposition (largest block first, then single steps); logits of the last row."""
        i, logits = 0, None
        while i < len(emb):
            left = len(emb) - i
            T = next((b for b in self.blocks if b <= left), 1)
            logits = self._call(emb[i:i + T])
            i += T
        return logits

    def step(self, emb_row: np.ndarray) -> np.ndarray:
        return self._call(emb_row.reshape(1, DIM))


class ZacHost:
    """Codec stream: decode_zac_<n> chunks (largest bucket first) + host iSTFT / mixer / resampler."""

    def __init__(self, run: Runner, codec, buckets=(15, 8, 4, 2, 1), windows=None):
        from zonos3.codec.stream_host import IstftHeadStream, ResamplerStream

        self.run, self.buckets = run, sorted(buckets, reverse=True)
        head = codec.head
        wins = [getattr(head, f"window_{i}").detach().numpy() for i in range(len(head.n_ffts))]
        self.istft = IstftHeadStream(head.n_ffts, head.hop, wins, head.mixer.weight[0].detach().numpy(),
                                     head.max_log_magnitude)
        rs = codec.to_external
        self.rs = ResamplerStream(rs.kernel[:, 0].detach().numpy(), rs.orig_freq // rs.gcd, rs.new_freq // rs.gcd,
                                  rs.width)
        self.windows = windows  # [(W, ctx, cpf, H, hd, nl)]
        self.sem = np.zeros((4, 768, 6), np.float32)
        self.head = np.zeros((8, 768, 6), np.float32)
        self.kv = [np.zeros((2 * nl, H, W, hd), np.float32) for (W, ctx, cpf, H, hd, nl) in windows]
        self.frames = 0

    def _chunk(self, codes: np.ndarray) -> np.ndarray:
        n = len(codes)
        out = self.run(f"decode_zac_{n}", {
            "codes": codes.astype(np.int32), "frames": np.array([self.frames], np.int32),
            "sem_hist": self.sem, "head_hist": self.head,
            **{f"kv{i}": kv for i, kv in enumerate(self.kv)},
        })
        self.sem, self.head = out["sem_hist_out"], out["head_hist_out"]
        self.kv = [out[f"kv{i}_out"] for i in range(len(self.kv))]
        self.frames += n
        return self.rs.push(self.istft.push(out["y0"], out["y1"]))

    def decode(self, codes: np.ndarray) -> np.ndarray:
        parts, i = [], 0
        while i < len(codes):
            n = next(b for b in self.buckets if b <= len(codes) - i)
            parts.append(self._chunk(codes[i:i + n]))
            i += n
        return np.concatenate(parts) if parts else np.zeros(0, np.float32)

    def flush(self) -> np.ndarray:
        return np.concatenate([self.rs.push(self.istft.flush()), self.rs.flush()])


def torch_runner(modules: dict) -> Runner:
    """Runner over the torch wrappers (names -> module; output names in the export order)."""
    lm_out = ["logits", "conv_state_out", "gdn_state_out", "k_new", "v_new"]

    def run(name, inputs):
        m = modules[name]
        with torch.inference_mode():
            if name.startswith("decode_zac_"):
                args = [inputs["codes"], inputs["frames"], inputs["sem_hist"], inputs["head_hist"]] + [
                    inputs[f"kv{i}"] for i in range(5)]
                outs = m(*[torch.as_tensor(a) for a in args])
                names = ["y0", "y1", "sem_hist_out", "head_hist_out"] + [f"kv{i}_out" for i in range(5)]
            else:
                keys = ["emb", "rope_cos", "rope_sin", "cache_mask", "conv_state", "gdn_state", "k_cache", "v_cache"]
                outs = m(*[torch.as_tensor(inputs[k]) for k in keys])
                names = lm_out
        return {k: v.detach().float().numpy() if v.is_floating_point() else v.numpy() for k, v in zip(names, outs)}

    return run
