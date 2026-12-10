"""GPTQ-style int4-b32 rounding for the Qwen3-ASR decoder (the `--round4 gptq` path of v3).

Calibration: the fp32 upstream model transcribes a set of clips (none of them in the parity
set), then one teacher-forced forward over [prompt ; audio ; transcript] per clip accumulates
H = sum x x^T for the input of every decoder Linear group (q/k/v share one input, gate/up share
one, o and down their own) and of lm_head. Each group's weights are then quantized column by
column with the GPTQ error feedback (Frantar et al. 2022): symmetric int4 [-8, 7], one scale per
32 input channels, the scale of a 32-column block picked (when the sweep reaches it) from the
already-updated weights by the same squared-error search as `--round4 mse`. Hessians come from
the fp32 model for every layer at once (no sequential re-collection after quantizing earlier
layers)."""

from __future__ import annotations

import torch


def _block_scale(w: torch.Tensor) -> torch.Tensor:
    """w [R, 32] -> scale [R] minimising the squared rounding error (alpha * max|w| / 7.5)."""
    mx = w.abs().amax(-1, keepdim=True).clamp_min(1e-12)
    best_s, berr = None, None
    for alpha in torch.linspace(0.6, 1.0, 21):
        s = mx * alpha / 7.5
        e = (torch.round(w / s).clamp(-8, 7) * s - w).pow(2).sum(-1, keepdim=True)
        if best_s is None:
            best_s, berr = s, e
        else:
            m = e < berr
            best_s, berr = torch.where(m, s, best_s), torch.where(m, e, berr)
    return best_s.squeeze(-1)


def gptq_int4(W: torch.Tensor, H: torch.Tensor, group: int = 32, blocksize: int = 128,
              damp: float = 0.01) -> tuple[torch.Tensor, torch.Tensor]:
    """W [R, C], H [C, C] -> (q int8 [R, C] in [-8, 7], scale f32 [R, C // group])."""
    W = W.detach().float().clone()
    H = H.detach().double().clone()
    R, C = W.shape
    dead = torch.diag(H) == 0
    H[dead, dead] = 1
    W[:, dead] = 0
    H += torch.eye(C, dtype=H.dtype) * damp * torch.diag(H).mean()
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    Hinv = torch.linalg.cholesky(Hinv, upper=True).float()
    Q = torch.zeros(R, C, dtype=torch.int8)
    S = torch.zeros(R, C // group)
    for i1 in range(0, C, blocksize):
        i2 = min(i1 + blocksize, C)
        W1 = W[:, i1:i2].clone()
        Err1 = torch.zeros_like(W1)
        Hinv1 = Hinv[i1:i2, i1:i2]
        s = None
        for i in range(i2 - i1):
            col = i1 + i
            if col % group == 0:
                s = _block_scale(W1[:, i:i + group])
                S[:, col // group] = s
            w = W1[:, i]
            d = Hinv1[i, i]
            q = torch.round(w / s).clamp(-8, 7)
            Q[:, col] = q.to(torch.int8)
            err = (w - q * s) / d
            W1[:, i:] -= err.unsqueeze(1) * Hinv1[i, i:].unsqueeze(0)
            Err1[:, i] = err
        W[:, i2:] -= Err1 @ Hinv[i1:i2, i2:]
    return Q, S


def collect_hessians(model_id: str, wavs: list[str], max_new_tokens: int = 256) -> dict[str, torch.Tensor]:
    """Upstream fp32 Qwen3ASRModel on CPU: transcribe each clip, then a teacher-forced forward of
    the whole sequence; returns {"<layer>.qkv" | ".o" | ".gate_up" | ".down" | "lm_head": H}."""
    from qwen_asr import Qwen3ASRModel

    m = Qwen3ASRModel.from_pretrained(model_id, dtype=torch.float32, device_map="cpu",
                                      max_new_tokens=max_new_tokens)
    th = m.model.thinker
    tm = th.model
    Hs: dict[str, torch.Tensor] = {}
    counts: dict[str, int] = {}
    rows: dict[str, list[torch.Tensor]] = {}

    def flush(name):
        x = torch.cat(rows.pop(name), 0).double()
        Hs[name] = Hs.get(name, 0) + x.T @ x
        counts[name] = counts.get(name, 0) + x.shape[0]

    def hook(name):
        def f(mod, inp, out):
            rows.setdefault(name, []).append(inp[0].detach().reshape(-1, inp[0].shape[-1]).float())
            if sum(r.shape[0] for r in rows[name]) >= 512:
                flush(name)
        return f

    handles = []
    for li, layer in enumerate(tm.layers):
        handles.append(layer.self_attn.q_proj.register_forward_hook(hook(f"{li}.qkv")))
        handles.append(layer.self_attn.o_proj.register_forward_hook(hook(f"{li}.o")))
        handles.append(layer.mlp.gate_proj.register_forward_hook(hook(f"{li}.gate_up")))
        handles.append(layer.mlp.down_proj.register_forward_hook(hook(f"{li}.down")))
    handles.append(th.lm_head.register_forward_hook(hook("lm_head")))
    # the hooks only fire inside generate; one transcription per clip covers prefill (prompt + audio)
    # and every decoded token (lm_head sees one row per step)
    with torch.no_grad():
        for w in wavs:
            r = m.transcribe(w)[0]
            print(f"calib {w.split('/')[-1]}: {r.text[:60]}", flush=True)
    for h in handles:
        h.remove()
    for name in list(rows):
        flush(name)
    return {k: (v / counts[k]).float() for k, v in Hs.items()}
