# Data dictionary and reproduction guide

This report directory contains the complete per-task aggregates, tool-latency summaries, runtime metadata, verification script (`check_data.py`), and plotting script (`make_figures.py`) for all 294 paired runs evaluated with **GPT-6 Luna (`low` reasoning)**.

## Rebuilding locally

From this directory (Python 3.12+):

```sh
python check_data.py
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python make_figures.py
```

`check_data.py` uses only the Python standard library. It verifies token-sum identities, zero-infrastructure-error invariants, tool-call reconciliation, and recomputes `data/comparisons.csv` (including 10,000-draw family-cluster bootstrap 95% confidence intervals with `Random(8817)`) before asserting byte-for-byte equality with the checked-in CSV.

## Files in `data/`

- `pi_lean_tasks.csv`: One row per `(task, arm)` across the 12 boundary Mathlib Lean 4 theorems run in the Pi workspace (`native_pi` vs `pi_lsp`, 24 sessions total). Includes verification outcome, wall-clock seconds, turns, tool calls, tool errors, `bash` calls/errors, LSP calls/errors, `Did you mean` activations, and token/cost breakdowns.
- `rl_episodes.csv`: One row per `(domain, split, language, suite, task, arm)` across all 90 tasks × 3 arms = 270 episodes in the isolated Bubblewrap RL gym (`raw`, `cold_harness`, `warm_lsp`). Includes mechanism counters (`check_calls`, `type_at_calls`, `did_you_mean`, `hints`, `lsp_diag_hits`).
- `tool_latencies.csv`: Per-study, per-arm, per-tool call counts, error counts, median latency (ms), and 90th-percentile latency (ms).
- `comparisons.csv`: Derived paired statistics and 95% family-cluster bootstrap intervals (`gain_pp`, `wall_saved_pct`, `output_saved_pct`, `total_saved_pct`).
- `runtime.json`: Model configuration, budgets, seeds, toolchain versions (`lean`, `python`, `node`, `tsc`, `rustc`, `bwrap`), and LSP server configurations.
