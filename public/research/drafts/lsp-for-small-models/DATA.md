# Data dictionary and reproducibility manifest

This directory contains the per-session aggregates, per-tool call summaries, derived audit and per-task matrices, runtime metadata (including upstream commit pins, prompts, and tool menus), verification script (`check_data.py`), figure script (`make_figures.py`), and bundle builder (`make_bundle.py`) for all **912 runs** evaluated with **GPT-6 Luna**:

- **Phase 1 (`low` reasoning, `provider = openai`, `R = 1`):** `294` runs (`24` Pi workspace Lean sessions + `144` RL Lean episodes + `126` RL Python/TypeScript/Rust episodes).
- **Phase 2 (`xhigh` reasoning, `provider = openai-codex` OAuth, `R = 3`):** `618` Lean 4 runs (`108` Pi workspace sessions across `native_pi`, `pi_lsp`, `pi_lsp_v2`; `66` RL `dev` episodes across `raw`, `lsp`; `444` RL `challenge` episodes across `raw`, `cold_lookup`, `lsp`, `lsp_v2`).

## Reproducing the tables, figures, and ZIP bundle locally

From this directory (Python 3.12+):

```sh
python check_data.py
python -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python make_figures.py
python make_bundle.py
```

`make_bundle.py` packages all report sources, `data/` files, rendered SVG/PDF figures (`fig1_lean_outcomes`, `fig2_cost_and_stopping`, `fig3_code_comparison`), scripts, and a `SHA256SUMS` manifest into a deterministic `lsp-for-small-models.zip` archive (with credential-pattern scanning).

`check_data.py` uses only the Python standard library. It verifies:

- Token-sum identities (`input + cache_read + cache_write + output == total`), `0 <= reasoning_tokens <= output_tokens` (and `reasoning_tokens > 0` on all `618/618` `xhigh` runs), and the exact per-token USD pricing formula (`$0.10/1M` uncached input, `$0.01/1M` cache read, `$0.125/1M` cache write, `$0.50/1M` output; max residual `< 1e-6`) across all 912 runs;
- Task-set completeness for both phases (`24` + `270` `low` rows; `108` + `510` `xhigh` rows across `3` balanced replicates);
- Zero-gap call and error reconciliation (`call_gap == 0`) across all `9` `xhigh` `(study, arm)` cells against `xhigh_tool_latencies.csv`, plus reconciliation of all `14` `low` cells against `tool_latencies.csv` (explicitly preserving the recorded 1-call export gap in `low` `rl_lean_challenge` `raw`: `502` vs `501`);
- Byte-for-byte reproduction of all **8 derived CSVs** (`comparisons.csv`, `statistical_tests.csv`, `reconciliation.csv`, `lean_task_matrix.csv`, `code_task_matrix.csv`, `xhigh_statistical_tests.csv`, `xhigh_reconciliation.csv`, `xhigh_lean_task_matrix.csv`), using 10,000-draw family-cluster bootstrap 95% confidence intervals (`random.Random(8817)`, keeping all `R = 3` replicates of a theorem inside one cluster) and exact two-sided McNemar tests. Passing `--write` regenerates all 8 derived files from the raw tables.

## Files in `data/`

### Primary exported records — Phase 2 (`xhigh`, `R = 3`, `618` runs)

- `xhigh_pi_lean_tasks.csv` (108 rows): `12` Lean 4 challenge theorems × `3` arms (`native_pi`, `pi_lsp`, `pi_lsp_v2`) × `3` replicates (`seeds = 123040, 123041, 123042`). Includes `rep`, `seed`, `order_index`, `finish`, `auto_checks`, `did_you_mean`, `turn1_input_tokens`, all four billing tiers, `reasoning_tokens`, and `usd`.
- `xhigh_rl_episodes.csv` (510 rows): `11` Lean `dev` theorems × `2` arms (`raw`, `lsp`) × `3` reps (`66` rows) plus `37` Lean `challenge` theorems × `4` arms (`raw`, `cold_lookup`, `lsp`, `lsp_v2`) × `3` reps (`444` rows; `seeds = 610, 611, 612`). Includes per-tool call counts (`goals_calls`, `lookup_calls`, `check_calls`, `prove_calls`), `did_you_mean`, `hints`, `turn1_input_tokens`, all four billing tiers, `reasoning_tokens`, and `usd`.
- `xhigh_tool_latencies.csv` (33 rows): Per-study, per-arm, per-tool call counts, error counts, median/p90 timings (ms), and average response character length (`avg_chars`). Reconciles with `call_gap == 0` across every `(study, arm)`.

### Primary exported records — Phase 1 (`low`, `R = 1`, `294` runs)

- `pi_lean_tasks.csv` (24 rows): `12` Lean 4 challenge theorems × `2` arms (`native_pi`, `pi_lsp`).
- `rl_episodes.csv` (270 rows): `90` tasks (`48` Lean + `42` Python/TypeScript/Rust) × `3` arms (`raw`, `cold_harness`, `warm_lsp`).
- `tool_latencies.csv` (54 rows): Per-study, per-arm, per-tool call counts, error counts, and median/p90 timings (ms).
- `runtime.json`: Full configuration and provenance for both phases — model settings, budgets, seeds, arm definitions, balanced ordering, upstream commit pins (*Topology by Example* `de360b14`, Mathlib4 `d747d523`, Lean Workbook `2e066e31`, frozen curriculum release digests), toolchain versions (`Lean 4.37.0-rc1`, `Pi 1.12.0`, `Python 3.12.3`, `Node v24.19.0`, `tsc 5.9.3`, `rustc 1.100.0`, `bubblewrap 0.9.0`), and verbatim Phase 2 prompts and tool menus.

### Derived tables (verified byte-for-byte by `check_data.py`)

- `xhigh_statistical_tests.csv` (10 rows): Exact two-sided McNemar $p$-values, actual and cache-normalized API cost change (%) with 95% family-cluster bootstrap CIs, output/total token savings CIs, and wall-time sign tests across all `xhigh` `R = 3` contrasts (including `raw → cold_lookup`, `cold_lookup → lsp_v2`, `lsp → lsp_v2`, and `pi_lsp → pi_lsp_v2`).
- `xhigh_reconciliation.csv` (9 rows): Per-study, per-arm audit table for all 618 `xhigh` runs (`call_gap == 0`, `zero_reasoning == 0`, balanced turn-1 uncached counts, stopping modes, billing tiers, actual and cache-normalized USD).
- `xhigh_lean_task_matrix.csv` (48 rows): Per-theorem `R = 3` pass counts (`0–3`), summed output/total tokens, and USD across all 48 Lean theorems (`4` RL challenge arms + `3` Pi workspace arms).
- `comparisons.csv` (17 rows), `statistical_tests.csv` (18 rows), `reconciliation.csv` (14 rows), `lean_task_matrix.csv` (48 rows), `code_task_matrix.csv` (42 rows): Phase 1 (`low`) derived tables, preserved intact and verified byte-for-byte.

## Reproducibility checklist

| Artifact category | Current status | Notes |
|:---|:---|:---|
| Aggregate CSVs, verification, figures, and ZIP bundle | **Included** | `check_data.py` verifies all 912 rows, exact pricing, zero-gap `xhigh` reconciliation, and all 8 derived CSVs byte-for-byte |
| Upstream pins, toolchains, prompts, tool menus, seeds, arm order | **Included** (`data/runtime.json`) | *Topology by Example* (`de360b14`), Mathlib4 (`d747d523`), curriculum digests, `Pi 1.12.0`, `Lean 4.37.0-rc1`, exact Phase 2 prompts and tool menus |
| Harness, LSP wrapper, and grader source code | **In harness repo** | Checked into `carvelean/rl_env` on branch `gemini/lsp-xhigh-eval` (not copied into the lightweight ZIP bundle) |
| Full per-turn raw JSON transcripts | **Local archive** | Saved per episode in the worktree output directory for transcript auditing (`messages` + `calls`), omitted from the lightweight ZIP bundle to keep archive size compact |
