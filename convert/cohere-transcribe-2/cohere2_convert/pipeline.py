"""Pure-torch run of the exported graph split (the Core AI port's contract).

Shared by convert.py (post-palettize self-check) and parity.py (vs HF): the host
glue here mirrors the Swift engine exactly — host mel, window pick, encode,
6-token prompt stepped through `step_cohere2`, greedy loop to <|endoftext|>.
"""

from __future__ import annotations

import numpy as np
import torch

from .models import MAX_SEQ, Cohere2EncoderForCoreAI, Cohere2StepForCoreAI, enc_frames
from .reference import host_mel

EOS = 3


def pick_window(windows: list[int], valid_frames: int) -> int:
    for w in sorted(windows):
        if valid_frames <= w:
            return w
    return max(windows)


class TorchPipeline:
    def __init__(self, model, windows: list[int], filters: np.ndarray):
        self.windows = sorted(windows)
        self.t_max = enc_frames(self.windows[-1])
        self.encoders = {w: Cohere2EncoderForCoreAI(model, w, self.t_max).eval() for w in self.windows}
        self.step = Cohere2StepForCoreAI(model, self.t_max).eval()
        self.filters = filters

    def encode(self, wav: np.ndarray):
        mel, valid = host_mel(wav, self.filters)
        w = pick_window(self.windows, valid)
        use = min(valid, w)
        buf = torch.zeros(1, mel.shape[0], w)
        buf[0, :, :use] = torch.from_numpy(mel[:, :use])
        with torch.no_grad():
            ck, cv = self.encoders[w](buf, torch.tensor([use], dtype=torch.int32))
        return ck, cv, enc_frames(use)

    def transcribe_ids(self, wav: np.ndarray, prompt: list[int], max_new: int = MAX_SEQ) -> list[int]:
        ck, cv, n_enc = self.encode(wav)
        st = self.step
        el = torch.tensor([n_enc], dtype=torch.int32)
        with torch.no_grad():
            st.k_cache.zero_()
            st.v_cache.zero_()
            tok = None
            for pos, t in enumerate(prompt):
                tok = st(torch.tensor([t], dtype=torch.int32), torch.tensor([pos], dtype=torch.int32), el, ck, cv)
            out: list[int] = []
            pos = len(prompt)
            while len(out) < max_new and pos < MAX_SEQ:
                t = int(tok.item())
                if t == EOS:
                    break
                out.append(t)
                if pos == MAX_SEQ:
                    break
                tok = st(torch.tensor([t], dtype=torch.int32), torch.tensor([pos], dtype=torch.int32), el, ck, cv)
                pos += 1
        return out
