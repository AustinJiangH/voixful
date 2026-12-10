---
license: other
license_name: nvidia-open-model-license
license_link: https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/
base_model: nvidia/nemotron-speech-streaming-en-0.6b
language:
  - en
pipeline_tag: automatic-speech-recognition
tags:
  - core-ai
  - aimodel
  - apple-silicon
  - streaming-asr
  - rnnt
  - quantization
  - int8
---

# Nemotron Speech Streaming 0.6B — Core AI (`.aimodel`), int8 weights

A streaming ASR model for **Apple Silicon**, converted from
[`nvidia/nemotron-speech-streaming-en-0.6b`](https://huggingface.co/nvidia/nemotron-speech-streaming-en-0.6b)
to Apple's **Core AI** `.aimodel` format. It runs on the GPU with fp16 activations
and int8 feed-forward/conv weights. Used by the
[Voixful](https://github.com/AustinJiangH/voixful) Swift package.

## Attribution & License

Derived from NVIDIA's `nemotron-speech-streaming-en-0.6b`. Use of these weights —
including this converted/quantized derivative — is governed by the
[**NVIDIA Open Model License Agreement**](https://www.nvidia.com/en-us/agreements/enterprise-software/nvidia-open-model-license/),
which permits commercial use, redistribution, and derivatives. Retain this
attribution and a copy of the license when redistributing.

The conversion was performed with Apple's `coreai-torch` / `coreai-opt`; those
tools place no license claim on the output.

## The asset

`nemotron-speech-streaming-en-0.6b-v2.aimodel` (858 MB), built with
`convert/nemotron-streaming` `convert_v2`: NeMo's cache-aware chunk contract, an fp16
encoder graph with int8 feed-forward/conv weights (one scale per 32 input channels) and
fp16 attention weights. NeMo's log-mel front end and the CPU RNN-T decoder ship as
sidecars inside the asset (`nemotron.json`, `mel.json/.bin`, `transducer.json/.bin`), so
both live streaming and batch file transcription work.

Measured on M5 Pro (GPU, warm median of 10):

| | v2 asset | mlx-audio 0.6.10 | previous palette4 asset |
|---|---|---|---|
| batch pass, 10.0 / 25.7 s clip | 47 / 69 ms | 222–224 / 552–555 ms | — |
| live chunk (160 / 1120 ms tier) | 7 / 12 ms | | 19 / 31–34 ms |
| word errors, 23 FLEURS `en_us` clips | 62/572 | 62 | 349 |
| peak footprint | 0.70 GB | | 0.69 GB |

Upstream NeMo fp32 makes the same 62 word errors on those clips. The palette4 asset it
replaces dropped whole phrases on real speech.

The asset is a self-contained directory; download the Hugging Face repo's contents into a
folder named `nemotron-speech-streaming-en-0.6b-v2.aimodel`.

## Usage (Voixful, Swift)

```sh
voixful mic --model path/to/nemotron-speech-streaming-en-0.6b-v2.aimodel
voixful transcribe clip.wav --model path/to/nemotron-speech-streaming-en-0.6b-v2.aimodel
```

## How it was made

```sh
# in convert/nemotron-streaming (NeMo 3.0 + coreai-torch 0.4.4 + coreai-opt 0.5.0):
python -m nemotron_convert.convert_v2 --model-id nvidia/nemotron-speech-streaming-en-0.6b \
    --weights int8-b32 --skip-quant self_attn --output nemotron-speech-streaming-en-0.6b-v2.aimodel
```

See `convert/nemotron-streaming/README.md` ("v2 assets") for the full recipe and measurements.

## Limitations

- English only. For other languages use the multilingual sibling,
  `AustinJiangH/voixful-nemotron-3.5-asr-streaming-0.6b`.
- Built with pre-release Apple Core AI tooling (`coreai-torch 0.4.4`,
  `coreai-opt 0.5.0`); re-verify on newer releases. Assets exported with
  0.4.0-era tooling fail to load from macOS 27 beta 3 on ("Failed to convert to
  versioned IR") and must be re-exported.
