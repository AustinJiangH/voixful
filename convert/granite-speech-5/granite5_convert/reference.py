"""Reference (ground-truth) transcription via HF transformers.

Run this FIRST: it downloads the checkpoint and prints the transcript the Core
AI port must reproduce (greedy, fp32 CPU, the model card's punctuated-ASR
prompt).

Usage:
  python -m granite5_convert.reference --wav ../../fixtures/sample.wav [--prompt "..."]
"""

from __future__ import annotations

import argparse
import time

import soundfile as sf
import torch

from .models import MAX_NEW_TOKENS

MODEL_ID = "ibm-granite/granite-speech-5.0-2b"
# Model card "ASR (with punctuation)" prompt. Language is auto-detected; the card
# also documents a language-ID variant and translate prompts (see README).
TRANSCRIBE_PROMPT = "transcribe the speech with proper punctuation and capitalization."
EOS = 100257


def load_model(dtype=torch.float32):
    from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

    processor = AutoProcessor.from_pretrained(MODEL_ID)
    model = AutoModelForSpeechSeq2Seq.from_pretrained(MODEL_ID, dtype=dtype).eval()
    return model, processor


def chat_prompt(processor, instruction: str) -> str:
    chat = [{"role": "user", "content": f"<|audio|>{instruction}"}]
    return processor.tokenizer.apply_chat_template(chat, tokenize=False, add_generation_prompt=True)


def load_wav(path: str) -> torch.Tensor:
    audio, sr = sf.read(path, dtype="float32")
    assert sr == 16000, f"expected 16 kHz, got {sr}"
    if audio.ndim > 1:
        audio = audio.mean(axis=1)
    return torch.from_numpy(audio)


def transcribe(model, processor, wav: torch.Tensor, instruction: str = TRANSCRIBE_PROMPT,
               max_new_tokens: int = MAX_NEW_TOKENS) -> tuple[str, list[int]]:
    prompt = chat_prompt(processor, instruction)
    inputs = processor(prompt, wav.unsqueeze(0), return_tensors="pt")
    with torch.no_grad():
        out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False, num_beams=1)
    new = out[0, inputs["input_ids"].shape[-1]:]
    ids = [int(t) for t in new if int(t) != EOS]
    text = processor.tokenizer.decode(ids, skip_special_tokens=True)
    return text, ids


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="granite5-reference")
    parser.add_argument("--wav", required=True, nargs="+")
    parser.add_argument("--prompt", default=TRANSCRIBE_PROMPT)
    args = parser.parse_args(argv)

    model, processor = load_model()
    print(f"prompt: {chat_prompt(processor, args.prompt)!r}")
    for path in args.wav:
        wav = load_wav(path)
        t0 = time.time()
        text, ids = transcribe(model, processor, wav, args.prompt)
        dt = time.time() - t0
        print(f"[granite5/reference] {path}: {len(wav)/16000:.1f}s audio, {dt:.1f}s wall (fp32 cpu)")
        print(f"  ids ({len(ids)}): {ids}")
        print(f"  transcript: {text!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
