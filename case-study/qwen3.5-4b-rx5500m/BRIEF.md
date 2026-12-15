# Brief: make the student fast on this laptop

For a separate Claude Code session started in `C:\Users\buzzv\nightschool\engine`. Read this file first.

## Goal
Cut the time per student action on **recorded student traffic** without lowering the student's score on its harness.
Each action is one small JSON reply after a prompt that mostly repeats the previous one.

## Contract
- The only output the rest of the project reads is `engine/profile.json` (model, server binary, ctx, args, env, sampling).
  Develop in your own profile file and replace `profile.json` only after both acceptance checks pass.
- `uv run python engine/bench.py [profile] --record` replays real requests. Main number: `seconds_per_action`.
- One GPU user at a time. `Server` takes `data/gpu.lock`; raw `llama-bench` runs do not, so check that no night is running.
- Do not change `C:\Users\buzzv\igpu-lab` or `igpu-hybrid`. Copy what you need. `engine/bin` is already a copy of `bin-dev`.
- Measure on AC power, apps closed, median of at least 3 alternating rounds.

## Acceptance
1. `seconds_per_action` is lower by more than the noise.
2. The promoted harness still passes: at least 8/9 unseen attempts, 3/3 on the original task.

## Machine and starting point
Ryzen 5 5600H, 8 GB single-channel DDR4-3200, RX 5500M 4 GB (`Vulkan1`, RDNA1), Vega 7 iGPU (`Vulkan0`), about 25 GB disk free.

| Fact | Value |
|---|---|
| Model | Qwen3.5-4B Q4_K_M, 2.83 GB |
| Free VRAM before loading | about 3.4 GB |
| `-ub 512` | does not fit: the compute buffer needs 456 MB |
| `-ub 192`, ctx 12288, 3529-token prompt | 416 t/s prefill, 34.8 t/s decode |
| `-ub 128` / `-ub 256` | 404 / 368 t/s prefill (single runs) |
| Follow-up turn | 3525 of 3541 tokens came from the cache |

From the GGUF header:
- 32 blocks: 24 gated linear attention (`ssm_*`, `attn_qkv`) and 8 full attention (3, 7, 11, ... 31).
- Block 32 is an MTP draft layer. It is already in the file and currently ignored.
- Head size is **256**, the size behind llama.cpp #34519 (attention up to 31x slower from 1024 keys on the Vega).
- `token_embd` is q6_K and doubles as the output layer, so roughly 0.5 GB is read for every generated token.

## Work, in order of expected gain
1. **Cache reuse.** Linear-attention state cannot be cut back to an arbitrary point, it needs checkpoints. Check the hit rate when a new
   step starts (same system prompt, different user message), and tune the checkpoint settings or save a slot per harness.
2. **Speculative decoding.** `--spec-type draft-mtp` (layer already in the file) and the `ngram-*` types, since the student often
   rewrites code it has just read. Check the VRAM cost and that JSON-schema sampling still works. Sweep `--spec-draft-n-max`.
3. **Different bits per layer.**
   - Reference: Q8_0 (4.6 GB, partly on the CPU). Make requants from BF16 (8.7 GB) and delete it afterwards.
   - Importance matrix from `data/tasks/*/runs/**/trace.jsonl`, rendered with the chat template, not from generic text.
   - Vary one tensor group at a time (`token_embd`, `attn_qkv`, `ssm_out`, full attention q/k/v/output, `ffn_down`, `ffn_up`/`ffn_gate`,
     each over early, middle and late blocks) and record KL divergence per MB saved and ms per token saved.
   - Build the mix with `--tensor-type-file`. Compare with `--target-size` at equal size.
   - The KL base file stores every logit (248k vocabulary). Keep it to a few thousand tokens or it fills the disk.
4. **Kernels for the RX 5500M.** The Vega tiles are for a different GPU generation, so sweep again on `Vulkan1` with the `igpu-hybrid`
   step 4-6 tools. Flash attention was slower than no flash attention there (959 vs 1264 t/s, Qwen2.5-1.5B). With head size 256,
   test `GGML_VK_FA_SCALAR_HS256=8` first.
5. **Architecture.** Replacing a trained attention block without retraining breaks the model, so do not try that. Worth measuring:
   `--prune-layers` on the least sensitive blocks and q8_0 KV cache for the 8 full-attention blocks. Drop either if the score falls.

Record every experiment in `engine/NOTES.md`, including the ones that failed.
