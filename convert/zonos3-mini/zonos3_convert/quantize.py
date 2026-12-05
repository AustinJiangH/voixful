"""Weight palettization (coreai_opt k-means LUTs) of the LM and the codec decoder.

Palettized weights stay low-bit in memory on device and are expanded per layer, so they cut bandwidth (the
dense-MoE step reads every expert) as well as disk. Upstream's own on-device recipe is 4-bit experts + 8-bit
"mixers" (GDN in_proj, attention wq/wkv/wo/gater), everything else 16-bit; the latent projections, dense FFN and
logits head stay unquantized here unless ``rest`` says ``*-all``, and the router is never palettized (it stays fp32
even in the fp16 graph: it picks the experts).

  experts:  core.L.<l>.gate_up [64*3072, 256] (rows grouped by 16), core.L.<l>.down [256, 64*1536]
            (columns grouped by 16: grouping its 256 output rows would share one LUT across all 64 experts)
  mixers:   in_proj / wq / wkv / wo / gater
  all:      + head, latent_down / latent_up, layer-0 w_in / w_out (never the router: it picks the experts)
"""

from __future__ import annotations

import os
import re
import time

import torch

MIXERS = r"core\.L\.\d+\.(in_proj|wq|wkv|wo|gater)"
ALL_REST = r"core\.(head|L\.\d+\.(in_proj|wq|wkv|wo|gater|latent_down|latent_up|w_in|w_out))"


def _spec(bits: int, axis: int = 0, group: int = 16):
    from coreai_opt.palettization.spec import PalettizationSpec
    from coreai_opt.palettization.spec.granularity import PerGroupedChannelGranularity, PerTensorGranularity

    if bits == 8:
        return PalettizationSpec(n_bits=8, granularity=PerTensorGranularity())
    return PalettizationSpec(n_bits=bits, granularity=PerGroupedChannelGranularity(axis=axis, group_size=group))


def _module_cfg(spec):
    from coreai_opt.palettization import ModuleKMeansPalettizerConfig

    return ModuleKMeansPalettizerConfig(op_input_spec=None, op_output_spec=None,
                                        op_state_spec={"weight": spec, "in_proj_weight": spec})


def _bits(kind: str) -> int | None:
    if kind in ("none", None):
        return None
    m = re.match(r"palette(\d)", kind)
    return int(m.group(1))


def palettize_core(core, experts: str, rest: str, workers: int, dtype=torch.float32):
    """Palettize LMCore in place (through the T=1 wrapper); returns the palettized core."""
    os.environ.setdefault("TORCH_EXTENSIONS_DIR", os.path.join(os.path.dirname(__file__), "..", ".venv",
                                                               "torch_extensions"))
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    from .convert import lm_example
    from .models import Zonos3RowsForCoreAI

    names = {}
    eb = _bits(experts)
    if eb:
        names[r"core\.L\.\d+\.gate_up"] = _module_cfg(_spec(eb, axis=0))
        names[r"core\.L\.\d+\.down"] = _module_cfg(_spec(eb, axis=1))
    rb = _bits(rest.removesuffix("-all"))
    if rb:
        names[ALL_REST if rest.endswith("-all") else MIXERS] = _module_cfg(_spec(rb, axis=0))
    if not names:
        return core
    cfg = KMeansPalettizerConfig(global_config=None, module_name_configs=names)
    wrapper = Zonos3RowsForCoreAI(core, 1).eval()
    t0 = time.time()
    pp = KMeansPalettizer(wrapper, cfg)
    pp.prepare(example_inputs=lm_example(1, dtype), num_workers=workers)
    out = pp.finalize()
    print(f"palettized LM (experts={experts}, rest={rest}) in {time.time() - t0:.0f}s")
    return out.core


def palettize_codec(codec, kind: str, workers: int):
    """Palettize the codec decoder's transformer / head linears in place (the RVQ tables, conv kernels, norms and
    the iSTFT branch projections stay fp32)."""
    from coreai_opt.palettization import KMeansPalettizer, KMeansPalettizerConfig

    from .convert import zac_example
    from .models import ZacChunkForCoreAI

    bits = _bits(kind)
    w = ZacChunkForCoreAI(codec, 4).eval()
    pattern = r"stages\.\d+\.(input_proj|layers\.\d+\.(qkv|attention_out|ffn\.0|ffn\.3)|output_proj)|head\.blocks\.\d+\.pwconv[12]"
    cfg = KMeansPalettizerConfig(global_config=None, module_name_configs={pattern: _module_cfg(_spec(bits))})
    t0 = time.time()
    pp = KMeansPalettizer(w, cfg)
    pp.prepare(example_inputs=zac_example(w), num_workers=workers)
    out = pp.finalize()
    print(f"palettized codec ({kind}) in {time.time() - t0:.0f}s")
    return out
