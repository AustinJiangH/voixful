"""torch.export entrypoints for the Cohere Transcribe 2 wrappers."""

from __future__ import annotations

import torch
from torch.export import ExportedProgram

import coreai_torch

from .models import KV_CACHE_DTYPE, Cohere2EncoderForCoreAI, Cohere2StepForCoreAI


def _decomp(ep: ExportedProgram) -> ExportedProgram:
    return ep.run_decompositions(coreai_torch.get_decomp_table())


def export_encoder(wrapper: Cohere2EncoderForCoreAI) -> ExportedProgram:
    mel = torch.zeros(1, wrapper.n_mels, wrapper.frames, dtype=torch.float32)
    length = torch.tensor([wrapper.frames], dtype=torch.int32)
    return _decomp(torch.export.export(wrapper, args=(mel, length)))


def export_step(wrapper: Cohere2StepForCoreAI) -> ExportedProgram:
    tok = torch.zeros(1, dtype=torch.int32)
    pos = torch.tensor([5], dtype=torch.int32)
    enc_len = torch.tensor([wrapper.t_max], dtype=torch.int32)
    shape = (wrapper.n_layers, wrapper.n_heads, wrapper.t_max, wrapper.hd)
    ck = torch.zeros(shape, dtype=KV_CACHE_DTYPE)
    cv = torch.zeros(shape, dtype=KV_CACHE_DTYPE)
    return _decomp(torch.export.export(wrapper, args=(tok, pos, enc_len, ck, cv)))
