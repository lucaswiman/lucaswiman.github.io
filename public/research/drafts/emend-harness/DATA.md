# Data and replay guide

There are nine CSV files and one JSON file. They contain counts, tool definitions and aggregate measurements. Counts include unsuccessful sessions. Rows with different group names can overlap. E.g. one Python migration contributes to Python, programs, file edits and migrations. Compare conditions **within** a study. The studies reuse problems.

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

## What's being compared?

`one_answer` means one JSON answer and no tools. Pi never receives the results of running the submission. Both other conditions expose emend via MCP. For the two main comparisons, the mapping to the harness and the headings in the files is as follows.

| Data label | Harness argument | Column | What the agent has |
|---|---|---|---|
| `editor_checker` | `raw` | `before` | File editing with test feedback or proof submission with Lean feedback and lookup |
| `rewrite_goals` | `emend` | `after` | The same tools plus structural rewrites or goal inspection and changes to search and feedback, where applicable |

[tools.json](data/tools.json) gives the actual MCP argument schemas, descriptions, names, suite counts and menus. Pi prefixes the tool names. The RL environment adds an explicit `finish` action. The whole-note and standard I/O profiles differ from the file-edit profile. The two standard I/O menus are identical. The Qwen controller can further restrict the next action in either menu. In the earlier revision and effort experiments, `before` and `after` refer to the versions being compared. They don't imply these two menus.

| Study | Setup |
|---|---|
| `release-control` | Both tool sets on 855 original tasks at low reasoning, using `0905cb3` |
| `challenge-control` | Both tool sets on 73 harder tasks at low reasoning, using `780b469` |
| `control-off` | The earlier tool comparison with reasoning off on `06766bf` |
| `final-low` | Two versions of the larger tool set at low reasoning on `3211595` and `3b1552f` |
| `release-effort` | The larger tool set at low and off on `0905cb3` |
| `completion-low` | Two revisions of the larger tool set, `f410a29` and `780b469`, on 855 tasks |
| `challenge-low` | Corresponding revision comparison on the harder problems, with the challenge definitions backported |
| `reminder-low` | Voluntary stop vs. offering one more turn within the same budget on 56 proofs |
| `rewrite-pilot`, `proof-pilot`, `feedback-train`, `predicate-train` | Earlier trials of the editing and proof instructions |

The first two studies cover `gpt-6-luna`, `gpt-6.1-terra`, `gpt-6.1-sol` and `gpt-6.2-sol`. We also ran the one-answer and mathematical note experiments on all four. Only Luna was used for the exploratory tuning studies. The [study registry](https://github.com/lucaswiman/emend/blob/5f14dd9aee8ea0ed7ff4055255c9352184bacf00/benchmarks/agent/MCP_PROTOCOL.md#frozen-comparisons) explains the other comparisons. The historical names `direct-low` and `direct-off` describe changes to an interactive harness. The one-answer control has its own table.

## Counting

For Pi we sum uncached input, tokens read from and written to the prompt cache, and output as reported by the provider for each model turn. Reasoning is part of output. A call is a requested tool action, even if the client rejected the request. A model turn can request several calls. A failed transport can leave missing usage. The token totals don't price the tokens, measure wall time, or estimate what a different tokenizer would count. For Qwen, llama.cpp counted prompt and generated tokens with caching off.

The four GPT models use the same task order, budgets, reasoning setting, arm order, launcher snapshot and worker revisions within each main comparison. We check the recorded model and request hashes. Each side has a fresh session and independent verifier. Only the tasks and the inputs to the experiment are deterministic when generating new samples. A fixed schedule seed doesn't fix model responses.

## Paired studies

**comparisons.csv** has one overall row per study plus breakdowns. `before` and `after` count verified sessions. The four paired cells are `both`, `before_only`, `after_only` and `neither`. The difference `delta_pp` is after minus before in percentage points. Positive `saved_pct` means a saving, 100 × (1 − total after / total before). The change-in-tokens figures in the article use the opposite sign. `median_saved` is the median paired difference in tokens. `fewer` counts tasks where the second condition used fewer tokens.

A family is the combination of suite and family ID. Translations of an exercise in the same family stay together. `family_gains` and `family_losses` count families with a change in the number of successes. `omit_one_min` and `omit_one_max` give the range of pass-rate differences after dropping one family at a time. An empty cell indicates no remaining family. The `lo` and `hi` fields are the 2.5th and 97.5th percentiles over 10,000 paired family bootstrap draws (seed 8817). Each draw samples as many families as there are in the group, with replacement. We recalculate the task-weighted denominator for every draw.

There's also a simple sign test in the text. On the 12 APIs we count the direction of the change in the number of languages solved, omitting ties. The two-sided probability of 8 or more votes out of 9 for either side under independent fair signs is $2(1+9)/2^9$. For the 37 distinct Terra proof tasks, use the discordant pairs, before and after replacing the one interrupted pair. Every difference favored the second condition. The two-sided probability with $n$ differences is $2/2^n$. These are exploratory, unadjusted calculations on selected comparisons.

The groups `routes-transfers`, `migration` and `rest` partition the 855. The first two are selected by suite and by the presence of a legacy API. Another partition is `project`, `mathlib`, `file` and `stdio`. The first two cover Lean tasks with and without the compiled project. The last two cover programs. `original-theorems` selects the standalone and checkpoint suites in each study.

**studies.csv** gives the order seed, number of retained pairs, number of superseded pairs, distinct tasks affected, successes using the first attempts alone, total reported tokens including superseded attempts and the SHA-256 of each compressed recording. A transient infrastructure error can cause both sides to be replaced, at most twice. Ordinary wrong answers, timeouts and capped sessions remain in the scores.

**lean_calls.csv** contains cumulative verified proofs at calls 0 through 40. `release-control` includes all 321 Lean tasks in the original environment and `challenge-control` the 37 harder theorems. All the points on a curve are prefixes of the same full-budget sessions.

**tool_use.csv** gives the full number of requests and the number of sessions that requested each tool at least once. Each row covers a profile, model, study and interactive condition. Zero counts mean the tool was offered and never requested. Whole notes and individual proofs are separate, split by the presence of proof sketches. This file and the preceding three use the original recordings, before any substitutions from `reruns.csv`.

## Other controls

**first_answer.csv** joins one answer with an interactive session on task ID. Each model has 73 harder tasks, all 17 development and 194 test tasks and a 56-task sample of training problems. We compare with both conditions of the corresponding tool study. For Luna we also show the later version from `completion-low` on the test and training samples. The repeated rows use the same single answer. `multiple_replies` counts invocations with more than one assistant message. The strict scores charge all the tokens for those invocations and submit no answer. `direct_only` and `interactive_only` give the two kinds of disagreement. We changed the driver to handle these messages partway through the runs. We compared the saved answers from before and after the change. The first 51 Terra and 18 GPT-6.2 Sol answers were byte-for-byte identical.

For programs `fallbacks` counts initial answers that failed to pass both public checks. `public_only` counts those that passed the two public checks and failed private grading. `staged` uses the single answer after a public pass and a fresh interactive session on the original problem otherwise. `staged_tokens` charges for both sessions when a fallback is needed. The savings interval compares with always using that interactive condition. Blank cells mean this rule wasn't evaluated for proofs.

**papers.csv** covers three mathematical notes, with 11 fixed claims and three whole documents per row. `statement` removes explicit proof environments from the source and `paper` retains them. `proved` allows earlier results as hypotheses. `closed` requires checking proofs of those prerequisites from the same condition. `complete_sets` counts notes for which all the fixed claims were proved and assembled. `with_own_sketch` and `own_proved` refer to the eight claims that have individual sketches in the original text, even in rows with sketches withheld.

For whole files `compiled` means Lean exited successfully. `initial_checked` requires at least one theorem and the original axiom check. `checked` uses the compiler's declaration index and fully qualified axiom names. This corrected two false rejections due to `open Classical` and covered a theorem missing from the syntax parser's inventory. `faithful` additionally requires every claim and its intended definitions, hypotheses and conclusions. Codex reviewed the compiling submissions. There was no independent adjudication of this last step. The paper inputs, proofs, solutions and raw sessions remain local.

**reruns.csv** covers additional samples after interruptions or multiple assistant messages. The original runs used Pi's existing sandbox configuration. The diagnostics used the launcher's per-run `--no-guardian` switch and the same isolated worker, task and budget. We repeated both sides of each affected Lean comparison in the original order. For `final-low`, `before` and `after` refer to the two harness revisions. Both have `goals`. For `control-off` and `challenge-control`, the two conditions are `editor_checker` and `rewrite_goals`.

For each affected group `recorded` counts original successes. `substituted` replaces only the affected rows. `combined_tokens` charges the retained sessions and the additional samples. To count automatic retries as well, add the difference between the all-attempt total in `studies.csv` and the retained total for that whole study in `comparisons.csv`. To reproduce a starred entry in the first figure, replace the recorded total by the substituted total for that group and condition. For paired changes the interval columns are recomputed on the substituted pairs. The whole-note table makes the analogous substitution. The older Luna diagnostics are reported only here and in the methods. The other CSV files use the original outcomes.

**local.csv** gives Qwen3-1.7B outcomes and token totals by group. Wins, losses and intervals compare `rewrite_goals` to the condition named in the header. Three development pilots used the same 17 tasks. The frozen evaluations were `qwen-test` (194 tasks), `qwen-challenge` (73) and `qwen-public` (56, four training tasks per language and suite). Twelve standard I/O tasks in the training sample had identical interactive menus. See the [sampling rules and aggregate results](https://github.com/lucaswiman/emend/blob/5f14dd9aee8ea0ed7ff4055255c9352184bacf00/benchmarks/agent/LOCAL.md#evaluation-results).

**local_limits.csv** splits full-budget endings by reason. The other rows give the effects of stopping after four replies or after three identical consecutive action cycles. We keep the original prompt and the choices up to the cutoff. Shortened programs get a fresh grade. A proof terminates at the first verified submission.

The count-removal check is separate from the stopping rules. We took the first edit where the model copied a whole suggested pattern including the leading count. We removed only the count, multiplication sign and separating spaces, applied the model's replacement to the starter and graded immediately. Both the original and corrected builds gave 6 changed files out of 14 affected test problems and 21 out of 36 harder ones. None passed. These edits never enter the scores.

## Recomputing the public subset

From the [analysis revision of emend](https://github.com/lucaswiman/emend/tree/5f14dd9aee8ea0ed7ff4055255c9352184bacf00) with the [pinned environment](https://github.com/lucaswiman/emend/blob/5f14dd9aee8ea0ed7ff4055255c9352184bacf00/benchmarks/agent/REPRODUCE.md), set `REPORT` to the absolute path to the extracted report directory. Choose an output directory that doesn't exist.

```sh
export PYTHONPATH="$PWD:$PWD/src"
python "$REPORT/summarize.py" benchmarks/agent/results ./analysis-tables
```

This reconstructs the 21 public Luna studies and their comparisons, the Luna curves, tool requests for both main Luna studies and the one-answer rows matched to them. It reads the recorded actions and grades without calling a model. To rerun tools and graders, use the [per-build replay commands](https://github.com/lucaswiman/emend/blob/5f14dd9aee8ea0ed7ff4055255c9352184bacf00/benchmarks/agent/MCP_PROTOCOL.md#rebuild-and-replay-both-sides).

For a local copy of the full recordings, `--extra` takes the directory containing the two additional Luna archives (`completion-low` and `reminder-low`). Repeat `--model` for each directory named with an exact model ID and containing `mcp/{release,challenge}-control.jsonl.gz` and `one-answer/direct-{train,dev,test,challenge}.jsonl.gz`. Repeat `--notes` with each audited notes directory to count its tool requests. The new model archives, Qwen and the note assessments are released here as aggregates. The attached tables suffice to check the arithmetic and rebuild the figures, but they can't be used to replay a private session.
