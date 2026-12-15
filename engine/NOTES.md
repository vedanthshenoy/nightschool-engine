# Engine experiments, 2026-12-15

Laptop: RX 5500M 4 GB (`Vulkan1`), 8 GB RAM, apps closed. Quality is the KL divergence from an 8-bit reference on held-out text
(student runs on tasks never used for calibration, plus other Claude sessions): 18.6k tokens, 9 chunks of 2048. Lower is better.
The noise floor, the reference against itself on other settings, is 0.0057. Speed is `llama-bench` (pp1024 / tg96, 3 repeats), or
`bench.py` on recorded student requests, which includes JSON-schema sampling and prompt reuse.

## 1. Calibration on your data

`engine/calib.py`: 152k tokens: 70% student runs on training tasks, 15% your prompts with Claude's answers, 15% code from your Claude sessions.

| Same recipe (Q3_K_M), same size 2.32 GB | mean KL | 99% KL | same top token |
|---|---|---|---|
| Unsloth's generic importance matrix | 0.194 | 4.22 | 88.7% |
| Importance matrix from your data | **0.189** | **3.63** | 88.9% |

Your data helps a little: 3% on the mean, 14% on the worst 1% of tokens. That is near the noise, so the gain comes from section 2.

## 2. Bits per layer group (4 -> 3 bits for one group at a time, from Q4_K_S at 2.632 GB, KL 0.078)

| Group | MB saved | KL increase per 100 MB saved |
|---|---|---|
| ssm_out (linear attention output) | 34 | **0.171**, most sensitive |
| full attention q/k/v/output | 42 | 0.093 |
| attn_gate | 34 | 0.086 |
| ffn up+gate, blocks 0-10 | 69 | 0.058 |
| attn_qkv (linear attention input) | 74 | 0.031 |
| ffn_down | 115 | 0.031 |
| ffn up+gate, blocks 11-21 | 69 | 0.020 |
| ffn up+gate, blocks 22-32 | 69 | 0.012 |
| token_embd (also the output layer) | 249 | **0.011**, least sensitive |

## 3. Candidates

| Model | GB | mean KL | 99% KL | prefill t/s | decode t/s |
|---|---|---|---|---|---|
| Q4_K_M, used until now | 2.835 | 0.067 | 1.00 | 460 | 38.7 |
| **own-a**: Q4_K_S, token_embd q4_K, ssm_out q6_K | **2.533** | 0.077 | 0.90 | 469 | **41.4** |
| Q4_K_S + token_embd q4_K | 2.468 | 0.088 | 1.32 | 482 | 42.0 |
| mix-2.50 (3-bit late ffn, 5-bit attention) | 2.501 | 0.079 | 0.90 | 435 | 38.6 |
| mix-2.43 | 2.438 | 0.088 | 1.33 | 437 | 38.2 |
| mix-2.25 | 2.285 | 0.120 | 1.65 | 422 | 35.7 |
| automatic `--target-size` 2.36 GB | 2.359 | 0.114 | 2.34 | 491 | 33.7 |
| automatic `--target-size` 2.16 GB | 2.160 | 0.158 | 2.91 | | |
| Unsloth Q3_K_M (ready-made) | 2.375 | 0.164 | 3.43 | 435 | 35.3 |
| Unsloth UD-IQ3_XXS (ready-made) | 2.104 | 0.214 | 3.24 | | |
| Q4_0 | 2.618 | 0.140 | 2.86 | 561 | 41.5 |

**Smaller is not faster here.** Writing reaches about 105 GB/s of the card's 224 GB/s, so unpacking, not memory, sets the pace. 3-bit and
i-quant formats unpack more slowly on RDNA1, so they save memory but lose speed. Below about 2.4 GB, quality falls quickly.

## 4. Server settings (Q4_K_M unless stated, one recorded run replayed)

| Setting | RAM in use | memory reserved | VRAM | result |
|---|---|---|---|---|
| until now (cache 512 MB, file mapped) | 2195 MB | 4980 MB | 3298 MB | |
| `--cache-ram 0` | | 4717 MB | | same prompt reuse (78.6%) and speed: the cache did nothing |
| `-lm dio` (read the file once, no mapping), own-a | **777 MB** | 4193 MB | 3012 MB | same speed |
| `--ctx-checkpoints 3` instead of 8 | | | | reuse 76.7% instead of 80.2%, keep 8 |
| `--no-mmap` | | | | flag no longer exists in this build |
| 8-bit KV cache | | | | needs flash attention, which halves prefill here (220 vs 453 t/s) |
| `-ub 384` / `512` | | | +170 MB | prefill +6% / +7%, kept at 192 to leave VRAM for drafting |

## 5. Drafting (own-a, cache 0, 18 recorded requests)

| Draft | decode t/s | accepted | s per action | VRAM |
|---|---|---|---|---|
| none | 36.6 | | 13.1 | 3011 MB |
| draft layer (MTP), 2 tokens | 46.8 | 89% | 10.8 | 3340 MB |
| draft layer, 4 tokens | 48.8 | 77% | 10.4 | 3352 MB |
| text already in the conversation (`ngram-mod`) | 47.4 | 62% | 10.5 | 3021 MB |
| text already in the conversation (`ngram-simple`) | 50.9 | 64% | 9.9 | 3021 MB |
| **`ngram-simple,draft-mtp`**, file read directly | **64.9** | 71% | **8.5** | 3351 MB |

The student copies a lot from what it has just read (code, file content, its own earlier JSON), so text drafting works well.

## Result

`engine/profile-fast.json`: own-a + both drafts + low-memory settings. Against the old profile: decode 35 -> 65 t/s, 35% less time per
action, RAM in use 2.2 GB -> 1.0 GB, 300 MB less model. Adopted only if the harness passes its exam on it (see the report).
