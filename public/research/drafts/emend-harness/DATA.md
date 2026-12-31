# Data and replay guide

The seven CSV files contain aggregate measurements. All counts refer to completed sets of tasks, including unsuccessful sessions. Rows with different group labels can overlap. For example, a Python migration appears in the groups for Python, programs, file edits and migrations. Compare policies **within** a study. Counts from repeated studies on the same curriculum are not independent replications on new problems.

## Building the report

Use the research-reports builder with Python 3.12 and Pandoc 3.6.4. The command from its checkout is `python scripts/build_report.py reports/emend-harness`. From a copy of just the report sources, the following steps validate the data and regenerate the SVG and PDF figures.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
python check_data.py
python make_figures.py
```

Neither step uses a model. The report contains no model session text, reference proofs, candidate programs or private notes. The worked rewrite in the introduction is a separate illustration based on a public exercise.

## Which comparison answers which question?

| Study | Setup |
|---|---|
| `release-control` | Earlier tool comparison on 855 known tasks. Basic and assisted both at low on `0905cb3`. |
| `challenge-control` | Main comparison on 73 harder tasks. Basic and assisted both at low on `780b469`. |
| `control-off` | Earlier tool comparison with reasoning off on `06766bf`. |
| `release-effort` | Assisted at low and off on `0905cb3`. |
| `completion-low` | Earlier and revised assisted harnesses, `f410a29` and `780b469`, on 855 tasks. |
| `challenge-low` | Corresponding revision comparison on the challenge. The old build gains the same task definitions for this comparison. |
| `reminder-low` | Voluntary stop versus offering one further turn within the same budget on 56 proofs. |
| `rewrite-pilot`, `proof-pilot`, `feedback-train`, `predicate-train` | Earlier trials of the editing and proof instructions. |

See the [study registry](https://github.com/lucaswiman/emend/blob/a68584acc5431e8908f4842895047f399c7f19e8/benchmarks/agent/MCP_PROTOCOL.md#frozen-comparisons) for the remaining pilot and revision comparisons. In particular, `direct-low` and `direct-off` are historical names for changes to an interactive harness. The single-answer control is recorded separately in `first_answer.csv`.

## Tables

* **comparisons.csv** has one overall row per study plus selected breakdowns. `before` and `after` count verified sessions. The four paired cells are `both`, `before_only`, `after_only` and `neither`. The pass-rate difference `delta_pp` is after minus before in percentage points. Positive `saved_pct` is a saving, 100 × (1 − total after / total before). The report's change-in-tokens columns show the opposite sign. `median_saved` is the median paired difference in tokens, and `fewer` counts tasks where after used fewer tokens. Calls include unsuccessful tool requests.
* A family is the exercise suite and its family identifier. All language versions in one family stay together. `family_gains` and `family_losses` count families where more or fewer tasks passed. `omit_one_min` and `omit_one_max` give the range of pass-rate differences after dropping one family at a time. An empty cell indicates no remaining family. This is a sensitivity check. The separate `lo` and `hi` fields give 2.5th and 97.5th percentiles from 10,000 paired family bootstrap draws with seed 8817. Each draw samples as many families as the original group, with replacement. The task-weighted denominator is recalculated for every draw.
* The groups `routes-transfers`, `migration` and `rest` form one exploratory partition of the original 855. The first two are selected by suite and by the presence of a legacy API, respectively. Another partition is `project`, `mathlib`, `file` and `stdio`. The first two are Lean tasks with and without compiled project imports. The last two are programs. `original-theorems` selects the standalone and checkpoint suites within a study.
* **studies.csv** gives the ordering seed, number of retained tasks, number of superseded pairs, distinct tasks affected, successes using just the first attempts, total metered tokens including replacements and the SHA-256 of each compressed paired recording. An interrupted call can have incomplete usage. The checksum identifies the recorded bytes. It cannot enforce the same model generation.
* **lean_calls.csv** contains cumulative verified proofs at calls 0 through 40. For example, `release-control` includes all 321 Lean tasks in the original gym. The two columns are prefixes of the same full-budget episodes at every call count.
* **first_answer.csv** joins a single answer and an interactive session on task ID. `challenge` uses both arms of `challenge-control`. The other two samples use the revised arm of `completion-low`. On programs, `fallbacks` counts initial submissions that did not pass the two public checks. `public_only` counts first answers that passed the public checks but failed the private grader. `staged_tokens` charges for every direct attempt plus the entire fresh interactive session for each fallback. The savings interval is relative to always using that interactive arm. Empty cells mean this policy was not evaluated for Lean.
* **papers.csv** reports the three CarveLean notes as 11 fixed claims and three whole documents per row. `statement` removes explicit proof blocks. `paper` retains them. `proved` allows hypotheses corresponding to earlier claims. `closed` also requires rechecking each prerequisite from the same condition. `own_proved` covers only the eight claims with individual proof sketches. Whole-document `compiled` is mechanical and `faithful` required review of every result. No one outside the experiment independently adjudicated faithfulness. These sessions are separate from the gym.
* **local.csv** gives Qwen3-1.7B task counts, verified answers and token totals by group. Wins, losses, pass-rate intervals and token savings compare assisted against either basic or one answer. The three development samples use the same 17 tasks. Selection used development only. The three locked studies are `qwen-test` (194 primary tasks), `qwen-challenge` (73 harder tasks) and `qwen-public` (four training tasks per language and suite, 56 total). Each has three policies. The 12 standard I/O tasks in the training sample served as an identical-tools control. The [study tables and archive checksums](https://github.com/lucaswiman/emend/blob/61d17fcf3554a1d6782285173c7cfe99e9f76b20/benchmarks/agent/LOCAL.md#evaluation-results) include the per-set counts.
* **local_limits.csv** uses one row per model setting, arm and stop rule. Full-budget counts distinguish normal exits, tool or proof limits, incomplete responses, late returns, exhausted budgets and context exhaustion. The other rows describe silent cutoffs at four replies and three identical consecutive action cycles. They keep the original prompt and earlier model choices. Shortened program submissions are regraded. A Lean task terminates on its first accepted proof. A zero in `lost` means no previously passing task failed under that cutoff.

The first-edit diagnostic is separate from both stopping rules. We selected assisted editing sessions whose first action copied a whole suggested pattern line including its leading count. For each, we removed only the count, multiplication sign and separating spaces, then applied the same replacement to the original starter and graded immediately. We did this on the original and corrected builds. Both gave 6 changes from 14 affected primary tasks and 21 from 36 challenge tasks, with zero passes. These edited actions never enter the scores.

## Recomputing the public subset

From an [emend checkout at the analysis revision](https://github.com/lucaswiman/emend/tree/a68584acc5431e8908f4842895047f399c7f19e8), use the [pinned environment](https://github.com/lucaswiman/emend/blob/a68584acc5431e8908f4842895047f399c7f19e8/benchmarks/agent/REPRODUCE.md). Set `REPORT` to the absolute path of the extracted report directory. Choose a new output directory.

```sh
export PYTHONPATH="$PWD:$PWD/src"
python "$REPORT/summarize.py" benchmarks/agent/results ./analysis-tables
```

The command reconstructs the public rows of `comparisons.csv` and `studies.csv`, all of `lean_calls.csv`, and the challenge rows of `first_answer.csv`. It uses the recorded actions and grades. To rerun the tools and graders, use the [per-build replay commands](https://github.com/lucaswiman/emend/blob/a68584acc5431e8908f4842895047f399c7f19e8/benchmarks/agent/MCP_PROTOCOL.md#rebuild-and-replay-both-sides).

The two newest paired archives are local. With equivalent exports of `completion-low.jsonl.gz` and `reminder-low.jsonl.gz`, pass `--extra` with their directory to include the remaining rows of those four tables. Qwen and paper tables are aggregate releases. See the [local-model instructions](https://github.com/lucaswiman/emend/blob/61d17fcf3554a1d6782285173c7cfe99e9f76b20/benchmarks/agent/LOCAL.md) for reproducing the Qwen procedure. The attached files suffice to rebuild the figures. Repeating the experiments with fresh samples may produce different results.
