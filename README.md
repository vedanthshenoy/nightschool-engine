# nightschool-engine

Find the best local model for your laptop, then quantize it layer by layer for your own work, and measure whether that was worth it.

Three questions, each answered by measurement on your machine and your data rather than by rules of thumb:

1. **Which model fits?** `pick` reads every quantization of current open models straight from Hugging Face (file sizes, and the
   layer layout from the first few megabytes of one file), and works out memory and speed for your RAM and GPU.
2. **Does calibrating on your own data help?** `check` builds the same quantization three times, with no importance matrix, a
   generic one and one from your own Claude Code sessions, and compares them chunk by chunk on held-out text from your work. The
   answer comes with a 95% interval, so a difference that is only noise is called noise.
3. **Where should the bits go?** `sense` gives each layer group fewer and more bits, one at a time, and measures the damage or the
   gain per MB. `plan` then finds the best mix for a target size and can build it next to llama.cpp's own automatic mix.

Then `bench` and `tune` measure speed and pick the fastest llama-server settings on the requests the model will really get, and
write `profile.json` for [nightschool-harness](https://github.com/vedanthshenoy/nightschool-harness), where Claude Code teaches the
small model your tasks.

## Quick start
```
uv sync
uv run nsengine setup                    # llama.cpp for this machine (or set NSENGINE_LLAMA_BIN to your own build)
uv run nsengine scan                     # RAM, its speed and channels, CPU, GPUs
uv run nsengine pick                     # which model and quantization, and how fast
uv run nsengine get unsloth/Qwen3.5-4B-GGUF --quant Q4_K_S --source
```
With `--source` you also get the 16-bit original and the ready-made importance matrix, for your own quantization:
```
S=work/hf/unsloth--Qwen3.5-4B-GGUF/Qwen3.5-4B-BF16.gguf
uv run nsengine calib $S                          # your Claude Code sessions (add --nightschool <data> or --folder <code>)
uv run nsengine check $S --recipe Q4_K_M          # does your data help?
uv run nsengine sense $S                          # which layers matter
uv run nsengine plan  $S --size 2.5 --build --compare
uv run nsengine bench work/models/Qwen3.5-4B/mix-2.50.gguf
uv run nsengine tune  work/models/Qwen3.5-4B/mix-2.50.gguf --nightschool ../nightschool-harness/data \
                      --profile ../nightschool-harness/engine/profile.json
uv run nsengine report $S                         # work/models/<model>/REPORT.md
```
`--device cpu` keeps a step off the GPU; `--threads N` limits CPU use.

## What each step measures
**Quality** is the KL divergence between the quantized model's next-token predictions and those of an 8-bit copy of the original,
on held-out text from your own work. Calibration and held-out text never share a Claude session, a task case or a file.
llama-perplexity reports running means; `nsengine` recovers each chunk's own value and compares two models chunk by chunk, which
removes the large difference between easy and hard text. A verdict needs the whole 95% interval on one side and at least 2%.

**Memory** for `pick`: the weights, the attention cache for your context length (only layers with full attention keep one: hybrid
models like Qwen3.5 need a quarter of what their size suggests), scratch memory, and driver overhead. Embedding tables stay in RAM,
as llama.cpp keeps them. A model too large for the GPU is split; for a mixture of experts the experts go to the CPU first.

**Speed** for `pick`: writing one token reads every active weight once, so tokens/s is about bandwidth / bytes read. Spec-sheet
bandwidth is halved, which is what this laptop reaches; after `bench` the measured number replaces it. 3-bit and i-quant formats
are counted 20% slower on Vulkan, as measured here. The **quality** column is only a size-and-bits guide: across model families,
only a test on your own task decides, which is what nightschool-harness does.

## Results
### This laptop
Ryzen 5 5600H, 8 GB single-channel DDR4-3200 (25.6 GB/s), RX 5500M 4 GB. `pick` recommends Qwen3.5-4B at Q4_K_S, about 41
tokens/s, entirely on the GPU. That is where the hand-tuning in the case study ended up as well.

### Qwen3.5-4B on the RX 5500M (case study, by hand)
[case-study/qwen3.5-4b-rx5500m](case-study/qwen3.5-4b-rx5500m/NOTES.md), the experiments these tools were built from:
a 2.53 GB mix (Q4_K_S, embeddings at 4 bits, the linear-attention output at 6 bits) with drafting from the conversation and from the
model's own draft layer: **65 instead of 35 tokens/s, 1 GB of RAM instead of 2.2 GB**, and the harness still passed its exam.
Your data helped by 3% on the mean KL, which the paired test now calls what it was: within the noise (interval -2% to +8%).

### Qwen3.5-0.8B on the CPU (validation of the tools, end to end)
Calibration: 151k tokens (105k from recorded student runs, 46k from Claude Code sessions); held out: 23 chunks of 512 tokens.

| Q4_K_M, 0.529 GB | mean KL | 99% KL | same top token |
|---|---|---|---|
| no importance matrix | 0.0672 | 0.490 | 88.8% |
| generic (Unsloth's) | 0.0432 | 0.317 | 90.8% |
| your data | 0.0437 | 0.327 | 90.9% |

| Q3_K_M, 0.466 GB | mean KL | 99% KL | same top token |
|---|---|---|---|
| no importance matrix | 0.2354 | 1.738 | 79.8% |
| generic (Unsloth's) | 0.1852 | 1.217 | 81.2% |
| your data | 0.1889 | 1.263 | 80.4% |

An importance matrix matters a lot: 35% lower KL at 4 bits, 20% at 3 bits, on 22 and 23 of 23 chunks. Whose data it comes from does
not: yours against generic is 1.2% worse (interval: 7% worse to 5% better) and 2.0% worse (5% worse to 1% better).
**Verdict: always quantize with an importance matrix, but a generic one is as good as one from your own work, for this model and
this work.** The 4B case study says the same. Where the bits go matters far more, as the next section shows.

**Which layers matter** (each group alone moved from Q4_K_S to another type; KL change, MB change in brackets):

| group | MB | q3_K | q4_K | q5_K | q6_K | KL lost per 100 MB saved at 3 bits |
|---|---|---|---|---|---|---|
| ssm_out (linear attention output) | 21 | +0.0552 (-5) | | -0.0057 (+5) | -0.0072 (+10) | 1.08 |
| attn_q/k/v/output (full attention) | 25 | +0.0343 (-5) | +0.0003 (+1) | -0.0056 (+6) | -0.0068 (+12) | 0.66 |
| ffn_up+gate early | 33 | +0.0193 (-8) | | -0.0047 (+7) | -0.0061 (+15) | 0.25 |
| ffn_down | 51 | +0.0323 (-13) | +0.0007 (-1) | -0.0058 (+10) | -0.0077 (+21) | 0.25 |
| attn_gate | 21 | +0.0108 (-5) | | -0.0037 (+5) | -0.0029 (+10) | 0.21 |
| ffn_up+gate late | 33 | +0.0159 (-8) | | -0.0038 (+7) | -0.0044 (+15) | 0.20 |
| attn_qkv early (linear attention input) | 24 | +0.0105 (-6) | +0.0002 (-1) | -0.0016 (+4) | -0.0021 (+9) | 0.18 |
| ffn_up+gate middle | 33 | +0.0138 (-8) | | -0.0028 (+7) | -0.0032 (+15) | 0.18 |
| attn_qkv middle | 21 | +0.0059 (-5) | | -0.0017 (+5) | -0.0016 (+10) | 0.12 |
| attn_qkv late | 21 | +0.0037 (-5) | | -0.0004 (+5) | -0.0005 (+10) | 0.07 |
| token_embd (also the output layer) | 209 | +0.0475 (-99) | +0.0099 (-66) | +0.0015 (-34) | | 0.05 |

The same order as on the 4B, found by hand in the case study: the linear-attention output is the most sensitive group by far,
the embeddings the least, and early layers matter more than late ones. Embeddings at 5 bits instead of 6 save 34 MB for almost nothing.

**Mixes for a target size** (`plan --build --compare`), each against llama-quantize's own `--target-size` mix of the same size.
All models in this table use the same importance matrix (from your data):

| model | GB | mean KL | predicted | 99% KL | same top token |
|---|---|---|---|---|---|
| planned mix | 0.452 | **0.0497** | 0.0481 | 0.309 | 89.5% |
| llama-quantize `--target-size` | 0.450 | 0.0646 | | 0.472 | 88.2% |
| stock Q4_K_S | 0.505 | 0.0496 | | | |
| planned mix | 0.501 | **0.0259** | 0.0226 | 0.173 | 91.6% |
| llama-quantize `--target-size` | 0.500 | 0.0286 | | 0.184 | 92.3% |
| stock Q4_K_M | 0.529 | 0.0437 | | 0.327 | 90.9% |

- At 0.45 GB the plan is 23% closer to the reference than llama-quantize's own mix (interval 15% to 31%, on 23 of 23 chunks), and
  as good as Q4_K_S while 11% smaller.
- At 0.50 GB it is 9% closer than llama-quantize's mix (interval -2% to +20%: not proven), and **41% closer than stock Q4_K_M while
  5% smaller** (interval 31% to 50%).
- The prediction from adding up single-group changes was within 3% and 15% of the measured KL.
- A first version of the planner could only choose 3 or 6 bits per group; llama-quantize's mix beat it clearly. The in-between
  types are where most of the gain is, so `sense` tries all four.

Speed on the CPU (6 threads, `bench`): the 0.50 GB mix writes 31.0 tokens/s, the 0.45 GB mix 33.8, Q4_K_S 28.7.
`tune` replayed recorded student requests and wrote a profile that nightschool-harness started and used.

## Layout
`nsengine/` the tool: `gguf.py` header reader and tensor groups, `hw.py` scan, `catalog.py` models and fit, `calib.py` your data,
`quant.py` reference, importance matrices, data check, sensitivity and planner, `stats.py` KL parsing and paired test,
`bench.py` speed and settings, `report.py`, `cli.py`. `case-study/` the hand-made experiments. `tests/` (`uv run pytest`).
Everything made or downloaded goes to `work/` (or `$NSENGINE_HOME`), which git ignores: it holds your own sessions.

Needs Python 3.11+ and llama.cpp. No other dependencies.
