"""Upstream reference: the `transformers` cohere_asr_v2 model + processor, and a
numpy port of its feature extractor that the Swift engine mirrors line for line.

Model ids: `--model nano` -> CohereLabs/cohere-transcribe-2.0-nano,
`--model 2.0` -> CohereLabs/cohere-transcribe-2.0. Both are Apache-2.0, not gated.
"""

from __future__ import annotations

import numpy as np
import torch

MODELS = {
    "nano": "CohereLabs/cohere-transcribe-2.0-nano",
    "2.0": "CohereLabs/cohere-transcribe-2.0",
}
LANGUAGES = ["ar", "de", "el", "en", "es", "fr", "it", "ja", "ko", "nl", "pl", "pt", "vi", "zh"]
MODES = ["verbatim", "clean"]

SAMPLE_RATE = 16000
HOP = 160
N_FFT = 512
WIN = 400
PREEMPH = 0.97
LOG_GUARD = 2.0 ** -24
NORM_EPS = 1e-5


def model_id(name: str) -> str:
    return MODELS.get(name, name)


def load_model(name: str = "nano", dither: float = 0.0):
    """fp32 eval model + processor. `dither=0` matches NeMo (and the Swift
    engine); transformers' default 1e-5 adds deterministic seeded noise."""
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    mid = model_id(name)
    processor = AutoProcessor.from_pretrained(mid)
    processor.feature_extractor.dither = dither
    model = AutoModelForSpeechSeq2Seq.from_pretrained(mid, dtype=torch.float32).eval()
    return model, processor


def load_wav(path: str) -> np.ndarray:
    import soundfile as sf

    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    if sr != SAMPLE_RATE:
        raise SystemExit(f"{path}: expected 16 kHz, got {sr}")
    return audio.astype(np.float32)


def prompt_ids(processor, language: str | None, mode: str) -> list[int]:
    """`▁ <|startofcontext|><|startoftranscript|><|pnc|><|mode|><|lang|unklang|>`."""
    tok = processor.tokenizer
    names = ["▁", "<|startofcontext|>", "<|startoftranscript|>", "<|pnc|>",
             f"<|{mode}|>", f"<|{language}|>" if language else "<|unklang|>"]
    ids = [tok.convert_tokens_to_ids(n) for n in names]
    assert tok.unk_token_id not in ids, (names, ids)
    return ids


def hf_transcribe(model, processor, wav: np.ndarray, language: str | None, mode: str,
                  max_length: int = 512) -> tuple[str, list[int]]:
    """Upstream generate (greedy). Returns (text, generated ids without prompt/eos)."""
    inp = processor.apply_transcription_request(wav, language=language, transcript_mode=mode)
    assert len(inp["audio_chunk_index"]) == 1, "reference expects a single chunk"
    with torch.no_grad():
        out = model.generate(**inp, max_length=max_length)
    ids = out[0].tolist()[len(inp["decoder_input_ids"][0]):]
    eos = processor.tokenizer.eos_token_id
    if ids and ids[-1] == eos:
        ids = ids[:-1]
    text = processor.decode(out, skip_special_tokens=True,
                            audio_chunk_index=inp["audio_chunk_index"])[0]
    return text, ids


def hf_features(processor, wav: np.ndarray) -> tuple[np.ndarray, int]:
    """(features [T, 128] incl. masked tail, valid frames) from the processor."""
    fe = processor.feature_extractor(wav, sampling_rate=SAMPLE_RATE, return_tensors="pt")
    feats = fe["input_features"][0].numpy()
    return feats, int(fe["attention_mask"][0].sum())


# --------------------------------------------------------------- host mel port

def mel_filters(processor) -> np.ndarray:
    """[n_mels, 257] slaney filterbank exactly as the processor builds it."""
    return processor.feature_extractor.mel_filters.numpy().astype(np.float32)  # stored [n_mels, 257]


def host_mel(wav: np.ndarray, filters: np.ndarray) -> tuple[np.ndarray, int]:
    """Numpy port of CohereAsrFeatureExtractor (dither 0) — the exact steps the
    Swift engine runs: preemphasis, zero-padded centered STFT (symmetric Hann
    400 inside n_fft 512), power, slaney mel, log(x + 2^-24), per-feature
    normalization over the valid len//160 frames (unbiased std, +1e-5), zero tail.
    Returns ([n_mels, valid] normalized, valid)."""
    n = len(wav)
    valid = n // HOP
    x = wav.astype(np.float64)
    pe = np.empty_like(x)
    pe[0] = x[0]
    pe[1:] = x[1:] - PREEMPH * x[:-1]
    frames = 1 + n // HOP
    padded = np.zeros(n + N_FFT, dtype=np.float64)
    padded[N_FFT // 2: N_FFT // 2 + n] = pe
    win = np.zeros(N_FFT)
    k = np.arange(WIN)
    win[(N_FFT - WIN) // 2:(N_FFT - WIN) // 2 + WIN] = 0.5 - 0.5 * np.cos(2 * np.pi * k / (WIN - 1))
    idx = np.arange(frames)[:, None] * HOP + np.arange(N_FFT)[None, :]
    spec = np.fft.rfft(padded[idx] * win, axis=1)
    power = spec.real ** 2 + spec.imag ** 2                        # [frames, 257]
    mel = np.log(power @ filters.T.astype(np.float64) + LOG_GUARD)  # [frames, n_mels]
    mel = mel[:valid]
    mean = mel.mean(axis=0, keepdims=True)
    var = ((mel - mean) ** 2).sum(axis=0, keepdims=True) / max(valid - 1, 1)
    out = (mel - mean) / (np.sqrt(var) + NORM_EPS)
    return out.T.astype(np.float32), valid
