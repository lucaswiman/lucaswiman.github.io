# Data dictionary and reproducibility manifest

This directory contains the per-session aggregates, per-tool call summaries, derived audit and per-task matrices, runtime metadata, verification script (`check_data.py`), figure script (`make_figures.py`), and bundle builder (`make_bundle.py`) for all 294 runs evaluated with **GPT-6 Luna (`low` reasoning)**.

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

- `status == "ok"`, token-sum identities (`input + cache_read + cache_write + output == total`), `0 <= reasoning_tokens <= output_tokens`, and the exact per-token USD pricing formula (`$0.10/1M` uncached input, `$0.01/1M` cache read, `$0.125/1M` cache write, `$0.50/1M` output; max residual `< 1e-6`) across all 24 Pi sessions and 270 RL episodes;
- task-set completeness (12 Pi tasks × 2 arms, 90 RL tasks × 3 arms, that all 12 Pi tasks belong to the 37 RL Lean challenge tasks, that `warm_lsp` solved the exact union of `raw` and `cold_harness` across all 48 RL Lean theorems, and that all 6 discordant Lean baseline failures ended via voluntary early stop `turns == calls + 1`);
- reconciliation of `tool_latencies.csv` call and error totals against `pi_lean_tasks.csv` and `rl_episodes.csv` (including `bash`, `lean_*`, and `check` sub-totals), explicitly asserting one recorded export discrepancy: in `rl_lean_challenge` `raw`, `rl_episodes.csv` sums to `502` tool calls while `tool_latencies.csv` sums to `501` (`89` `lookup` + `392` `prove` + `20` `signatures`);
- byte-for-byte reproduction of all five derived CSVs (`comparisons.csv`, `statistical_tests.csv`, `reconciliation.csv`, `lean_task_matrix.csv`, `code_task_matrix.csv`), including 10,000-draw family-cluster bootstrap 95% confidence intervals (`random.Random(8817)`) for pass rate, actual and cache-normalized API cost, output tokens, and total tokens, plus exact two-sided McNemar tests. Passing `--write` regenerates those five files from the raw tables.

Note on cluster counts: `code_dev` has only `k = 2` task families (`dev_empty` and `dev_order`), so its bootstrap interval in `comparisons.csv` and `statistical_tests.csv` takes only three discrete values and should not be treated as a calibrated 95% confidence interval.

## Files in `data/`

### Primary exported records

- `pi_lean_tasks.csv` (24 rows): One row per `(task, arm)` across the 12 Lean 4 challenge theorems run in the Pi workspace (`native_pi` vs `pi_lsp`). Columns: `task_id`, `task`, `arm`, `verified`, `status`, `seconds`, `turns`, `calls`, `errors`, `bash_calls`, `bash_errors`, `lsp_calls`, `lsp_errors`, `did_you_mean`, `input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`, `total_tokens`, `usd`.
- `rl_episodes.csv` (270 rows): One row per `(domain, split, language, suite, task, arm)` across 90 tasks × 3 arms in the Bubblewrap RL rollout harness (`raw`, `cold_harness`, `warm_lsp`). Columns: `domain`, `split`, `language`, `suite`, `family`, `task`, `arm`, `verified`, `status`, `seconds`, `turns`, `calls`, `errors`, `check_calls`, `type_at_calls`, `did_you_mean`, `hints`, `lsp_diag_hits`, `input_tokens`, `cache_read_tokens`, `cache_write_tokens`, `output_tokens`, `reasoning_tokens`, `total_tokens`, `usd`.
- `tool_latencies.csv` (54 rows): Per-study, per-arm, per-tool call counts, error counts, median timing (ms), and 90th-percentile timing (ms).
- `runtime.json`: Model configuration, budgets, seeds, toolchain versions (`lean`, `python`, `node`, `tsc`, `rustc`, `bubblewrap`), and checker backend descriptions.

### Derived tables (verified byte-for-byte by `check_data.py`)

- `comparisons.csv` (17 rows): Paired pass-rate, wall-time, output-token, total-token, and cost comparisons with 95% family-cluster bootstrap intervals.
- `statistical_tests.csv` (18 rows): Exact two-sided McNemar $p$-values, actual and cache-normalized API cost change (%) with 95% family-cluster bootstrap CIs, token-savings CIs, and wall-time sign tests across the 17 warm-LSP contrasts plus the `code_challenge` `raw → cold_harness` (`rewrite`-only) contrast.
- `reconciliation.csv` (14 rows): Per-study, per-arm audit table reconciling episode counts, passes, voluntary vs. hard-cap failure stops, zero-reasoning episode counts, turn-1 uncached episode counts (`input_tokens >= 500`), turns, episode vs. latency call totals (`call_gap`), error counts, all four token billing tiers, actual API cost (`usd`), and cache-normalized API cost (`warm_prefix_usd`).
- `lean_task_matrix.csv` (48 rows): One row per distinct Lean 4 theorem (`11` `dev` + `37` `challenge`), joining outcomes, total tokens, API cost, calls, and mechanism counts across all three RL arms (`raw`, `cold_harness`, `warm_lsp`) and both Pi arms (`native_pi`, `pi_lsp`) on the 12 overlapping challenge theorems (`in_pi = 1`).
- `code_task_matrix.csv` (42 rows): One row per code task (`6` `dev` + `36` `challenge` across Python, TypeScript, and Rust), joining outcomes, calls, output tokens, total tokens, API cost, `type_at_calls`, and `lsp_diag_hits` across all three RL arms.

## Reproducibility checklist: what is still missing

This draft archive lets a reader audit every number, table, statistical test, and figure derived from `data/`, **not** re-run the 294 model sessions from scratch. Independent end-to-end reproduction requires adding or pinning:

| Artifact category | Current status | Needed for end-to-end reproduction |
|:---|:---|:---|
| Aggregate data, checks, and figure code | **Included** (`data/`, `check_data.py`, `make_figures.py`, `make_bundle.py`) | Complete for table/figure verification |
| Harness, LSP wrapper, and grader code | **Missing** | Commit SHAs or source archives for the Pi LSP extension (`lean_check`, `lean_try`, `lean_search`), normalized Mathlib index and `Did you mean` matcher, RL rollout harness (`raw`, `cold_harness`, `warm_lsp`, `rewrite`, `type_at`, Bubblewrap sandbox), offline graders, and raw-log-to-CSV exporter |
| Task definitions and upstream pins | **Missing** | Pinned *Topology by Example* and Mathlib commit SHAs (fixing the `195,812` declaration count), the 11 `dev` Lean tasks (`routes`, `topology`, `transfers`), the selection rule for the 12 Pi challenge theorems, and the 42 Python/TypeScript/Rust tasks with public and hidden tests |
| Prompts, tool schemas, and sampling settings | **Missing** | Exact system/user prompts (including Pi workflow guidance), tool JSON schemas sent to the model, definitions of `no_guardian` and seeds (`123040`, `610`), model snapshot/date, and temperature/sampling parameters |
| Software versions and execution host | **Partial** (`runtime.json`) | Missing `Pi` version, `ty` version, host specs, concurrency level, and arm execution order (which caused the turn-1 prompt-cache asymmetry documented in `reconciliation.csv`) |
| Raw session transcripts / per-call logs | **Missing** | Needed to resolve the 1-call gap (`502` vs `501`) in `rl_lean_challenge` `raw` and inspect individual failure causes, stopping behavior, or `Did you mean` recoveries |
