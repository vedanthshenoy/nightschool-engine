# Case study: Qwen3.5-4B on an RX 5500M laptop

The hand-made experiments `nsengine` was built from, done on 2026-12-15 for nightschool's student model.

- [BRIEF.md](BRIEF.md): what was asked: cut the time per student action without lowering the harness's score.
- [NOTES.md](NOTES.md): every measurement, including the ones that failed: calibration on your data, bits per layer group,
  candidate mixes, server memory settings, drafting.
- `quant.jsonl`, `results.jsonl`: the raw measurements.
- `profile-q4km.json`: the stock Q4_K_M profile used before. `profile-own-a-drafts.json`: the result, adopted after the harness passed
  its exam on it (3/3 original, 8/9 unseen).

The scripts that produced these (`engine/quant.py`, `calib.py`, `bench.py`, `mem.py`) are in this repo's git history before the
`nsengine` package replaced them. `nsengine` does the same steps for any GGUF model, with group patterns read from the file
instead of written by hand, and with paired tests instead of single numbers.
