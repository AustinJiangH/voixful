"""torch.export entrypoints for the Cohere Transcribe 2 wrappers."""

from __future__ import annotations

import torch
from torch.export import ExportedProgram

import coreai_torch

from .models import (
    KV_CACHE_DTYPE,
    MAX_SEQ,
    Cohere2DecodeForCoreAI,
    Cohere2FastDecodeForCoreAI,
    Cohere2EncoderForCoreAI,
    Cohere2StepForCoreAI,
)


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


def decode_example_args(wrapper: Cohere2DecodeForCoreAI) -> tuple:
    k = wrapper.k
    cross = (wrapper.n_layers, wrapper.n_heads, wrapper.t_max, wrapper.hd)
    cache = (wrapper.n_layers, wrapper.n_kv, MAX_SEQ, wrapper.hd)
    return (torch.zeros(k, dtype=torch.int32), torch.tensor([1], dtype=torch.int32),
            torch.tensor([6], dtype=torch.int32), torch.tensor([wrapper.t_max], dtype=torch.int32),
            torch.zeros(cross, dtype=KV_CACHE_DTYPE), torch.zeros(cross, dtype=KV_CACHE_DTYPE),
            torch.zeros(cache, dtype=KV_CACHE_DTYPE), torch.zeros(cache, dtype=KV_CACHE_DTYPE))


DECODE_INPUTS = ["toks", "nforced", "pos", "enc_len", "cross_k", "cross_v", "k_cache", "v_cache"]
DECODE_OUTPUTS = ["tokens", "new_k", "new_v"]


def add_fast_decode(converter, wrapper: Cohere2FastDecodeForCoreAI, entrypoint_name: str) -> None:
    """Stage a composite-op decoder: RMSNorm / SDPA stay fused ops."""
    from coreai_torch.composite_ops import SDPA, RMSNormImpl
    from coreai_torch.externalize import ExternalizeSpec

    args = decode_example_args(wrapper)
    converter.add_pytorch_module(
        wrapper,
        export_fn=lambda m: _decomp(torch.export.export(m, args=args)),
        externalize_modules=[
            ExternalizeSpec(target_class=RMSNormImpl, composite_op_name="rms_norm",
                            composite_attrs=["axes", "eps"]),
            ExternalizeSpec(target_class=SDPA, composite_op_name="scaled_dot_product_attention",
                            composite_attrs=["scale", "is_causal", "window_size"]),
        ],
        input_names=DECODE_INPUTS, output_names=DECODE_OUTPUTS, entrypoint_name=entrypoint_name)


PREFILL_INPUTS = ["toks", "enc_len", "cross_k", "cross_v"]


def add_prefill(converter, wrapper, entrypoint_name: str) -> None:
    """Stage `prefill_p<P>k<K>` (Cohere2PrefillDecodeForCoreAI), composite ops kept."""
    from coreai_torch.composite_ops import SDPA, RMSNormImpl
    from coreai_torch.externalize import ExternalizeSpec

    cross = (wrapper.n_layers, wrapper.n_heads, wrapper.t_max, wrapper.hd)
    args = (torch.zeros(wrapper.p, dtype=torch.int32), torch.tensor([wrapper.t_max], dtype=torch.int32),
            torch.zeros(cross, dtype=KV_CACHE_DTYPE), torch.zeros(cross, dtype=KV_CACHE_DTYPE))
    converter.add_pytorch_module(
        wrapper,
        export_fn=lambda m: _decomp(torch.export.export(m, args=args)),
        externalize_modules=[
            ExternalizeSpec(target_class=RMSNormImpl, composite_op_name="rms_norm",
                            composite_attrs=["axes", "eps"]),
            ExternalizeSpec(target_class=SDPA, composite_op_name="scaled_dot_product_attention",
                            composite_attrs=["scale", "is_causal", "window_size"]),
        ],
        input_names=PREFILL_INPUTS, output_names=DECODE_OUTPUTS, entrypoint_name=entrypoint_name)
