# convert/canary-qwen — Canary-Qwen 2.5B → Core AI `.aimodel`

Converts **NVIDIA Canary-Qwen 2.5B** (`nvidia/canary-qwen-2.5b`) into a Core AI
`.aimodel`. This is Voixful's **SALM** (Speech-Augmented Language Model) backend —
a Conformer encoder feeding a **Qwen3-1.7B** LLM decoder — the largest and most
accurate-at-punctuation model we ship. Prefer it for file transcripts (its decode
is state-transfer-bound, so live-mic passes are sluggish).

## Why this model

- **Best punctuation + capitalization** of the set — the Qwen3 backbone produces
  fully formatted transcripts, and an optional second LLM pass reformats them as
  markdown bullets (`voixful transcribe --bullets`).
- **SALM architecture** — exercises a real LLM decoder with a LoRA adapter
  (merged for ASR mode, dropped for the pristine-Qwen formatting pass) and full
  KV-cache prefill/step threading.

## `.aimodel` entrypoints

```
encode_<T>(mel [1,128,T] + length)  -> audio_embeds [1, T/8, 2048]
embed_256(token ids [1,256])        -> embeds                 # prompt/transcript splice
prefill_asr_<L>(embeds + last_idx)  -> first token            # writes K/V cache states
step_asr(one AR step)                                          # LoRA-merged Qwen3 (transcription)
prefill_llm_<L> / step_llm                                     # pristine Qwen3-1.7B-instruct (formatting)
```

The asset bundles `canary.json` (prompt template ids, eos, window and bucket
tables) and `tokens.json` (id → base64 bytes for host detokenize) inside the
`.aimodel` dir. `VoixfulCanaryQwen`'s `CanaryTranscriber` reads both.

## Setup

Standalone, like the other convert dirs. SALM lives in
`nemo.collections.speechlm2`, so this needs **NeMo ≥ 2.5** — **do not share a
venv** with the other converters.

```sh
uv venv -p 3.12 .venv
source .venv/bin/activate
uv pip install -e .                      # pulls NeMo + the pre-release coreai wheels
uv pip install --pre coreai-opt          # required for the --quantize path
uv pip install "pydantic>=2.6,<2.10"
```

## Convert

> This section is the original (0.x) palette build. The shipped asset is `canary-qwen-2.5b-v2.aimodel`; see [v2 asset](#v2-asset-convert_v2-canary-qwen-25b-v2aimodel-2026-12-10).

```sh
python -m canary_convert.convert --output canary-qwen-palette4.aimodel \
    [--windows 1000,2000,4000] [--quantize none|palette4|palette6] \
    [--check-wav path.wav]
```

Weight sharing: the encoder is palettized once; each Qwen3 variant (ASR-LoRA and
pristine) is palettized once as the bare HF model, and every prefill/step/embed
wrapper is built around the **same** palettized instance. A post-palettize
transcript self-check runs in torch **before** the slow export.

## v2 asset (`convert_v2`, `canary-qwen-2.5b-v2.aimodel`, 2026-12-10)

```sh
# venv: the NeMo 3.0 environment of convert/nemotron-streaming plus `peft sacrebleu jiwer`
python -m canary_convert.convert_v2 --windows 1040,1600,2080,2640,3200,4000 \
    --output ~/repos/voixful-models/2026-12/canary-qwen-2.5b-v2.aimodel      # ~3 min, 28 GB peak RSS
python -m canary_convert.parity_ref --clips <dir> --list <file> --out ref.json   # NeMo fp32 references
```

`canary_convert/fast_v2.py` reuses the two fastest recipes in the repo (imported by path):
`parakeet_convert.models.use_fast_graph` for the FastConformer encoder and
`qwen3_asr_convert.fast` / `fast3` (the Qwen3-ASR v3 graph) for the Qwen3-1.7B LLM.

- `encode_<W>(mel [1,128,W] f32, mel_length [1] i32) -> audio_embeds [1, W/8, 2048] f16`: fp16
  activations, int8 weights with one scale per 32 input channels, fused q/k/v, the rel-pos term as
  the SDPA additive mask with `linear_pos(pos_emb)` precomputed once, BatchNorm folded, pointwise
  convs as Linears, then the SALM 1024 -> 2048 projection.
- `prefill_cq_<W>(audio_embeds, rows [1] i32) -> first, plen, kv [2, L, KV, 514, D] f16`: the ASR
  prompt (`asr_pre ; audio[:rows] ; asr_post`) spliced in-graph and prefilled at the window's size,
  LoRA-merged weights.
- `prefill_cqfmt_<B>(ids [B] i32, n [1] i32) -> first, plen, kv`: the `--bullets` prompt
  (`fmt_pre ; transcript ids ; fmt_post ; <think></think>`), B = 160 / 320, pristine Qwen3 q/v.
- `decode_cq(first, plen, kv, mode [1] i32, maxn [1] i32) -> seq [384] i32, n [1] i32`: the asset's
  ONLY loop function (MPSGraph `WhileOpHandler` rule), shared by both passes. The fast3 two-level
  loop (inner loop carries a 16-row K/V block, outer loop folds it into the generated cache), the
  custom Metal GQA attention kernel, in-graph RoPE, int8 weights everywhere (embedding rows and the
  tied lm_head included).

**`--bullets` with one loop function.** The ASR LoRA touches only `q_proj` / `v_proj` (r 128,
alpha 256). Every other weight is shared between the two passes, so the loop keeps both q/k/v
matrices per layer (+235 M int8 parameters) and picks one per step with a `torch.cond` on `mode`
(1 = ASR, LoRA-merged; 0 = formatting, pristine): only the chosen GEMV runs. Measured (GPU 85-96 %
busy from other apps, same minutes, warm median ms 10.0 / 25.7 s): cond 345 / 518, ASR-only loop
338 / 497, computing both GEMVs and blending 373 / 594 -- the cond costs nothing measurable, the
blend ~8-15 %. The formatting prompt prefill is a separate non-loop function per bucket.
Bullets output, FLEURS row 300: identical to upstream (`SALM.generate` with the adapter disabled,
same prompt); row 110: both produce the same facts, upstream as one sentence, ours as two bullets.

Measured (M5 Pro, GPU, warm median of 10 after 2; FLEURS `en_us` rows 110 / 300 = 10.0 / 25.7 s;
other apps held "Device Utilization %" at 90-98 % during every batch; A B A B, two rounds):

| | v2 | published palette4 |
|---|---|---|
| 10.0 s / 25.7 s pass | **297-302 / 481-516 ms** | 3565-3670 / 6356-6365 ms |
| split, 25.7 s (encode / prefill / decode) | 34-49 / 49-68 / 366-407 ms (43 tokens, ~8.5-9.5 ms/token) | encode 253-331 ms, ASR 5769-6124 ms (53 tokens, ~110 ms/token) |
| `--bullets` pass, 10.0 s / 25.7 s | 654 / 1059 ms (formatting 345 / 427 ms) | |
| parity, 23 English clips | **22/23** | 1/23 |
| size | 3329 MB | 3669 MB |
| peak footprint | 2.4 GB | 9.0-10.3 GB |
| cold load + first 5.5 s pass, cached / fresh specialization | 1.6 s / 34 s | 16.7 s / 88 s (47 GB peak RSS) |

Parity = text-identical to upstream NeMo `SALM.generate` (fp32, CPU, greedy, 256 tokens) on 22
FLEURS `en_us` test clips (ids 1671, 1852, 1980, 1684, 1816, 1759, 1929, 1959, 1688, 1740, 1887,
1973, 1907, 1782, 1958, 1729, 1898, 1702, 1865, 1708, 1856, 1858) + `fixtures/sample.wav`. The one
miss (id 1782) writes "60 years" where upstream writes "sixty years"; every variant tried has it:
v2 with four windows 22/23, ASR-only loop 22/23, blended q/v 22/23, fp16 encoder weights 21/23.
Transcripts: `~/repos/voixful-models/parity-results/canary-qwen-2.5b.txt`.

Windows 1040 / 1600 / 2080 / 2640 / 3200 / 4000 instead of 1000 / 2000 / 3000 / 4000: a 10.02 s clip
no longer falls into the 20 s window (minimum stage times: prefill 42 -> 29 ms on 10 s, 55 -> 47 ms
on 25.7 s; encode ~unchanged, it is launch-bound at ~22-34 ms); cost: fresh specialization 16 ->
31 s, cached cold load 1.3 -> 1.6 s, peak footprint 1.9 -> 2.4 GB.

Load stress (MPSGraph `WhileOpHandler` rule): 10 fresh + 50 cached loads in the `cqbench` tool and
10 fresh + 52 cached through the `voixful` CLI, 0 crashes.

No MLX port of Canary-Qwen 2.5B exists (2026-12-10: Hugging Face search for canary-qwen finds
NeMo, ONNX, GGUF, Core ML and TensorRT builds only; mlx-audio's `canary` is Canary-1B-v2).

## License

- Conversion code → Apache-2.0 (repo root `LICENSE` / `NOTICE`).
- `.aimodel` weights → derived from `nvidia/canary-qwen-2.5b` (**CC-BY-4.0**
  upstream); retain the upstream license + attribution when redistributing.
