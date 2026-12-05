"""Paths and loaders for the upstream ZONOS3-Mini reference (github.com/Zyphra/ZONOS3-Mini, MIT).

The upstream Python package is not pip-installed (its dependency set is a full server stack); its
``model/src`` is put on ``sys.path`` from a checkout named by ``ZONOS3_SRC`` (the repo root). Weights come
from a lean local download of the HF repos (``ZONOS3_HF``, see README):

  <ZONOS3_HF>/ZONOS3-Mini/lm/zonos3_mini/{params.json,model.pth,tokenizer/}
  <ZONOS3_HF>/ZONOS3-Mini/registries/, gguf/voices/
  <ZONOS3_HF>/ZAC-1/zac-1-decoder-keep2_plain.safetensors   (ISTFTCodec state dict + configs in metadata)
"""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import torch

SRC = Path(os.environ.get("ZONOS3_SRC", "~/src/ZONOS3-Mini")).expanduser()
HF = Path(os.environ.get("ZONOS3_HF", "~/repos/voixful-models/2026-12/tts/hf")).expanduser()
LM_DIR = HF / "ZONOS3-Mini" / "lm" / "zonos3_mini"
VOICES_DIR = HF / "ZONOS3-Mini" / "gguf" / "voices"
CODEC_PATH = HF / "ZAC-1" / "zac-1-decoder-keep2_plain.safetensors"

if not (SRC / "model" / "src" / "zonos3").is_dir():
    raise SystemExit(f"ZONOS3_SRC={SRC} is not a ZONOS3-Mini checkout (git clone https://github.com/Zyphra/ZONOS3-Mini)")
sys.path.insert(0, str(SRC / "model" / "src"))

SAMPLE_RATE = 44100
HOP = 2940


def load_lm(dtype: torch.dtype = torch.float32):
    from zonos3.reference.lm import Zonos3LM

    return Zonos3LM.load(str(LM_DIR), dtype=dtype).eval()


def codec_metadata() -> dict:
    from safetensors import safe_open

    with safe_open(str(CODEC_PATH), "pt") as f:
        return dict(f.metadata())


def load_codec():
    """ZAC-1 keep2_plain decoder: ISTFTCodec(model_config, head_config) + the safetensors state (strict)."""
    from safetensors.torch import load_file

    from zonos3.codec.istft_head_a_20261002.model import ISTFTCodec

    meta = codec_metadata()
    cfg, head = json.loads(meta["model_config"]), json.loads(meta["head_config"])
    model = ISTFTCodec(cfg, head)
    state = {k.removeprefix("codec."): v for k, v in load_file(str(CODEC_PATH)).items()}
    own = model.state_dict()
    missing = sorted(set(own) - set(state))
    unexpected = sorted(set(state) - set(own))
    if missing or unexpected:
        raise RuntimeError(f"codec state mismatch: missing {missing[:5]} unexpected {unexpected[:5]}")
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    model.headroom_db = float(meta.get("headroom_db", 3.0))
    return model


@dataclass(frozen=True)
class Voice:
    name: str          # Cillian
    language: str      # en (from the file stem, e.g. Cillian_en-Irish_M_1)
    style: str         # Irish ("" when none)
    gender: str        # male / female
    group: str         # the upstream folder ("English", "Mandarin Chinese")
    embedding: Path    # float32 [192] speaker embedding (.embedding.npy)


def voices() -> list[Voice]:
    out = []
    for path in sorted(VOICES_DIR.glob("*/*.embedding.npy")):
        stem = path.name.removesuffix(".embedding.npy")  # Cillian_en-Irish_M_1
        name, tag, gender, _ = stem.split("_")
        lang, _, style = tag.partition("-")
        out.append(Voice(name, lang, style, {"M": "male", "F": "female"}[gender], path.parent.name, path))
    return out


def voice(name: str) -> Voice:
    for v in voices():
        if v.name.lower() == name.lower():
            return v
    raise SystemExit(f"unknown voice {name!r}; have {[v.name for v in voices()]}")
