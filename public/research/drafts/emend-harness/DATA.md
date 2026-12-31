# Reproducing the Pi comparisons

The source archive includes aggregate results for thirteen schedules, the tool definitions seen by the models, a separate measurement of tool overhead and the code to check the results and build the figures. It omits session identifiers, transcripts, arguments to tools, model answers and working files.

The main and prompt experiments use [emend 5070da7](https://github.com/lucaswiman/emend/commit/5070da74f9e2257286732c0d799492c585b2e67d). See the [protocol](https://github.com/lucaswiman/emend/blob/5070da74f9e2257286732c0d799492c585b2e67d/benchmarks/agent/PI_STUDY.md), [runner](https://github.com/lucaswiman/emend/blob/5070da74f9e2257286732c0d799492c585b2e67d/benchmarks/agent/pi_study.py) and [task sources and licenses](https://github.com/lucaswiman/emend/blob/5070da74f9e2257286732c0d799492c585b2e67d/benchmarks/agent/data/SOURCES.md). The separate [source layout experiment](https://github.com/lucaswiman/emend/blob/e1d573bc2656c5ae47c969c5b629a1dde50bf368/benchmarks/agent/PI_STUDY.md#lean-source-layout) uses the same Lean problems and two later revisions. The [three-way migration comparison](https://github.com/lucaswiman/emend/blob/2c1d1ed0c8aa219bf2a20cfca03a262711e265b8/benchmarks/agent/PI_STUDY.md#offering-only-the-migration-tool) uses [2c1d1ed](https://github.com/lucaswiman/emend/tree/2c1d1ed0c8aa219bf2a20cfca03a262711e265b8).

## Rebuild from the public data

From the unpacked report directory, use Python 3.12. The numerical checks need only the standard library.

```sh
python3.12 check_data.py
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python make_figures.py
```

`check_data.py` recomputes the paired comparisons and interactions from the family aggregates and checks them against the two published tables. It also reconciles the counts by language, tool and schedule. `--write` replaces the two derived CSVs when analyzing a new run of this design. `make_figures.py` generates SVGs and PDFs in `figures/`.

## What counts as an observation?

The main experiment assigned the same 136 problems to four models at low reasoning. The 36 migrations and 63 function exercises used two sessions per problem. The 37 proof tasks used three. This gives 309 sessions per model, or 1,236 in the main comparison. The prompt experiment assigned the 73 migration and proof problems to GPT-6 Luna twice, adding 366 sessions. Two more schedules varied the source directory on the same 37 proofs, adding 222. A final schedule varied the number of refactoring tools on the 36 migrations, adding 108. This gives 1,932 planned sessions across all thirteen schedules. Only the final file determined the grade. A budget stop could still pass. The reported counts include every retained failure.

| Key | Meaning |
|---|---|
| `main` | Primary comparison. Seed 121917, the same tasks, condition orders and instructions across models. |
| `repeat` | A new GPT-6 Luna sample with the primary instructions. Seed 121918. |
| `guide` | GPT-6 Luna with the same short guide in every condition for the task. Seed 121919. |
| `direct` | GPT-6 Luna with the primary instructions. Mathlib files directly below `/mathlib` at [55c0c20](https://github.com/lucaswiman/emend/tree/55c0c20bbbdac2e8ea6a06f2b45d77b2b725dc51). Seed 121920. |
| `prefix` | A fresh GPT-6 Luna sample with the same seed, tasks, instructions and tool order. Files below `/mathlib/Mathlib` at [e1d573b](https://github.com/lucaswiman/emend/tree/e1d573bc2656c5ae47c969c5b629a1dde50bf368). |
| `focused` | GPT-6 Luna on the 36 migrations with the programming guide from `guide`. Seed 121921. |
| `pi` | Pi 1.12.0 with `read`, `bash`, `edit` and `write`. |
| `rewrite` | Pi plus only `rewrite`, available as a separate condition in `focused`. |
| `refactor` | Pi plus `search`, `references`, `rewrite`, `set_component`, `rename` and `check`. |
| `lean` | All ten preceding tools plus `lookup`, `signatures`, `goals` and `prove`. |
| `challenge` | 12 distinct API changes with a Python, Rust and TypeScript client for each, and 37 proofs from 37 different Topology by Example modules. |
| `functions` | 36 Exercism ports, 12 local adaptations of Multi-SWE-RL issues and 15 other repairs. The 63 tasks cover 21 families. |
| `migrations` | The 36 API migrations from `challenge` in a separate three-way comparison. |
| `proofs` | The 37 Lean tasks from `challenge` in the same relative order for a given seed. |

Each condition ran in a new Pi conversation, process and offline working directory. The task order is seeded. Positions of conditions are balanced within each language. On an interrupted request the runner stores the whole block and repeats **all** its conditions in order, up to two times. An incorrect grade never triggers another sample. If all three attempts are interrupted, that problem is absent from the comparison. For the prompt and source layout experiments the analysis takes the intersection of the problems completed in both schedules. The checks cover the discarded attempts too.

The thirteen schedules produced 2,063 distinct Pi sessions including retries. There were 51 provider interruptions in 49 blocks, excluding all 137 sessions in those blocks. This left 1,926 sessions in complete blocks. Two problems exhausted their attempts, one Lean theorem in `repeat` and one Python task in `focused`. The corresponding three complete sessions in `guide` were omitted for the matched comparison. That left 1,923 sessions, consisting of 1,236 for the main comparison, 360 for the prompt comparison, 222 for source layout and 105 for the three-way migration comparison. Each retained submission was regraded offline.

A session can make 40 tool calls and run for 900 seconds. The runner checks the cumulative 12,000-output-token limit after each model response, so a last response can take the total past the limit. `input + cache_read + cache_write + output` gives total tokens over all turns. Output includes reasoning. Reusing a prefix counts the corresponding input every time. These counts measure the amount of context processed and text generated. Neither is a bill.

## Public files

* `data/tools.json` contains all four menus, full descriptions and argument schemas captured at Pi's provider interface. The study also checks tool names, the selected model and the reasoning level in each session. `data/runtime.json` records the shared settings, launcher fingerprints, toolchains and library revisions.
* `data/menu_input.csv` gives the smallest and largest input counts in two first-turn probes per model and menu, including any cached input. For each model the order of the three menus was reversed on the second pass. All 24 sessions got the same instruction and request, returned a single response and made no tool calls. These measurements are separate from the scored sessions. They cover only the three main menus and estimate the input difference at the first turn only. The amounts should not be subtracted from later turns.
* `data/studies.csv` has one row per schedule. `retained` counts sessions in complete blocks. `paired` counts those included after matching the schedules as described above. `attempts` counts all sessions, including discarded ones. `errors` counts interruptions. `repeated` counts problems with at least one discarded block, `exhausted` counts problems that reached the retry limit without a complete comparison, and `discarded_blocks` counts sets of conditions lost to an interruption. The release and order digests identify the task set and assignment. `manifest_hash` covers run settings including hashes of instructions and starting files. `records_hash` covers the ordered list of record digests across all attempts. The last two identify private archives.
* `data/conditions.csv` gives counts by model, schedule, problem group, menu and language. The `all` rows are subtotals. `emend` counts sessions requesting any added tool. `module_path` counts sessions mentioning `/mathlib/Mathlib` in a `bash`, `read` or `search` request. `path_error` counts the subset with a `read` or `search` error on such a request, or a diagnostic line containing the path and “No such file” or “not found”. A shell pipeline can print this diagnostic and still return exit code zero. `batch_edit` counts sessions requesting more than one replacement in a single Pi `edit`. `bash_passes` counts verified solutions with a shell request and no request for `write`, `edit`, `rewrite`, `rename`, `set_component` or `prove`. `rewrite_applied` and `proof_saved` count sessions with a confirmed write by the respective tool. Their `*_passes` columns count sessions whose final file also passed. `ok`, `output_limit`, `call_limit` and `timeout` describe how the session ended. `passed` records the independent grade.
* `data/tool_use.csv` counts requests and distinct sessions requesting each tool. A session can count in several rows. Here `passed` counts sessions that requested the tool and ultimately passed, possibly through another route. `errors` means a tool error reported by Pi, `unfinished` means a missing reply at termination. A negative compiler diagnosis can be a successful tool call.
* `data/families.csv` contains the sufficient statistics for each pairing, aggregated by suite and family. The ordinal `family` is stable within each task group across schedules and models. `before_only` and `after_only` give passes unique to each menu. `both` counts problems solved in both. `fewer` counts problems where the second session used strictly fewer total tokens. The two `common` columns sum tokens on the problems both solved. For a check on input overhead, `same_actions` counts pairs with two normal stops, the same turn count, identical ordered tool names, arguments, replies and error flags, and identical submissions. This comparison ignores elapsed time and the assistant’s prose. `same_turns` sums the number of turns on one side of those pairs. `same_before_input` and `same_after_input` sum input including cache reads and writes over those turns. These pairs are selected after observing both sessions.
* `data/comparisons.csv` reports these totals and the derived statistics for all 40 comparisons. The `focused` rows compare Pi, Pi with `rewrite` alone and Pi with all six refactoring tools in a separate series. The `layout` rows pair the same menu in the two source layouts, e.g. `direct/pi` and `prefix/pi`. `gain` is `after_only − before_only`. `gain_pp` is 100 times that difference divided by the number of tasks. Positive `saved_pct` means fewer total tokens, computed as 100 × (before − after) / before using sums. `output_saved_pct` uses output alone. `common_saved_pct` restricts the totals to joint successes, a subset selected by outcome.
* `data/interactions.csv` gives the change in the effect of offering tools. It compares `guide` with `repeat` for four contrasts and `prefix` with `direct` for three. `change` is the difference between `alternative_gain` and `reference_gain`. For example, a gain of three with the guide and a loss of two without it gives a change of five. All four outcomes refer to the same problem. The main Luna sessions play no part in these calculations.

Columns prefixed with `first_` are a supplemental sensitivity check. They omit every problem with an interrupted block. This applies within each model for the main experiment and within the three-way block for `focused`. In the prompt and source layout experiments a retry in either schedule removes the problem from both. An excluded family can have a row with `n` equal to zero to preserve its ordinal. Those rows are omitted from resampling. These columns leave the original estimates unchanged.

For every interval, sample as many families as there are in the group with replacement. Keep the responses in a family together, including translations and all four observations for each interaction. Recompute the statistic, weighting each task equally within the draw. Use Python's `Random(8817).choices` on sorted family ordinals for 10,000 draws. Sort the statistics rounded to two decimals. The columns ending in `_lo` and `_hi` use zero-based ranks floor(0.025 × (m − 1)) and floor(0.975 × (m − 1)) among the m defined draws. Ratios with zero denominator are undefined. The intervals describe sensitivity to the sampled families with these responses fixed. They omit variation from querying the model again.

## Run new sessions or check a private archive

Use the pinned checkouts and the [runtime instructions](https://github.com/lucaswiman/emend/blob/5070da74f9e2257286732c0d799492c585b2e67d/benchmarks/agent/REPRODUCE.md#pinned-local-build) for Linux, Bubblewrap, the Python environment and the language toolchains. The original native extension SHA-256 was `4ea1097d9821a0f36ee28c66fd8f347ffba51b5d27cabf7d5f1becb59df73c3e`. The Lean tasks use Lean 4.37.0-rc1 and [Mathlib d747d52](https://github.com/leanprover-community/mathlib4/tree/d747d5237e0ed5c590edf2e8a9bf17702373c0a4). The pinned Topology by Example checkout supplies the Lake environment. Only Mathlib dependencies are required. Use the external Pi binary and `pi-sandbox` launcher listed in the runtime record.

Start at the root of emend 5070da7 in the prepared virtual environment. Set `report` to the absolute path of the unpacked report, `runs`, `layouts` and `migrations` to separate private directories, and `TBE` to the Lean project directory. New generations require access to the selected models. The Pi extension in `capture_tools.py` checks synthetic requests and exits at the provider hook before inference. The known-answer control in `rewrite_control.py` applies one rule per client and checks both file equality and the grade.

```bash
set -euo pipefail
umask 077
export PYTHONPATH="$PWD:$PWD/src"
export LEAN_PATH="$(cd "$TBE" && lake env printenv LEAN_PATH)"
export PATH="$(cd "$TBE" && lake env lean --print-prefix)/bin:$PATH"
python "$report/rewrite_control.py"
python "$report/capture_tools.py" --output "${runs}-tools.json"
python - "${runs}-tools.json" "$report/data/tools.json" <<'PY'
import json, sys
from pathlib import Path
captured, published = [json.loads(Path(p).read_bytes()) for p in sys.argv[1:]]
del published["menus"]["rewrite"]
assert captured == published
PY
```

To repeat the separate input measurement, run `python "$report/measure_menus.py" run "${runs}-probes" --output "${runs}-menu_input.csv"`. This makes 24 short requests. Change `run` to `summarize` to use an existing private probe directory offline.

For a new sample use the [protocol](https://github.com/lucaswiman/emend/blob/5070da74f9e2257286732c0d799492c585b2e67d/benchmarks/agent/PI_STUDY.md) with the same layout as the original run. Under `$runs`, give each model ID a directory with `challenge` and `functions` as subdirectories. Start the two prompt schedules together under `gpt-6-luna/repeat` and `gpt-6-luna/guide`. Reusing a directory resumes that schedule. A fresh sample needs a new root. In the primary checkout the following commands run one model's two groups. Repeat for each of the four model IDs in `data/studies.csv`.

```bash
model=gpt-6-luna
for group in challenge functions; do
  python -m benchmarks.agent.pi_study run "$runs/$model/$group" \
    --model "$model" --group "$group" --thinking low --seed 121917 --jobs 3
done
```

For the two additional Luna schedules, launch these together.

```bash
python -m benchmarks.agent.pi_study run "$runs/gpt-6-luna/repeat" \
  --model gpt-6-luna --group challenge --seed 121918 --jobs 3 &
pid=$!
python -m benchmarks.agent.pi_study run "$runs/gpt-6-luna/guide" \
  --model gpt-6-luna --group challenge --seed 121919 --jobs 3 --guided &
guide_pid=$!
wait "$pid" || echo 'Inspect repeat before continuing'
wait "$guide_pid" || echo 'Inspect guide before continuing'
```

Under `$layouts`, use `direct/results` and `prefix/results`. In each corresponding checkout, repeat the environment setup above and run the following command once. Set `layout` to `direct` or `prefix` as appropriate and launch both schedules together.

```bash
python -m benchmarks.agent.pi_study run "$layouts/$layout/results" \
  --model gpt-6-luna --thinking low --group proofs --seed 121920 --jobs 3
```

For the three-way migration comparison switch to 2c1d1ed, repeat the environment setup, and run the following commands. Each of the six possible tool orders occurs twice per language.

```bash
python "$report/capture_tools.py" --migrations --output "${migrations}-tools.json"
cmp "${migrations}-tools.json" "$report/data/tools.json"
python -m benchmarks.agent.pi_study run "$migrations" \
  --model gpt-6-luna --thinking low --group migrations --guided --seed 121921 --jobs 3
```

The pinned runner stops scheduling new work when one problem exhausts its attempts. If this happens, wait for the process to exit and inspect the archive with `python "$report/finish_schedule.py" status "$dir"`. Use `resume` in place of `status` to run only problems with no attempt directory. It checks the original manifest and validates the existing blocks before starting any untouched ones.

Verify each schedule in its own checkout. The following command uses the pinned grader on every complete comparison and checks the attempts for exhausted problems separately. It rejects any unstarted task.

```bash
python "$report/finish_schedule.py" verify "$dir"
```

Set `dir` to each directory containing a `manifest.json`. After verifying all thirteen, return to 2c1d1ed and repeat the environment setup for aggregation.

```bash
python "$report/summarize.py" "$runs" --layouts "$layouts" \
  --migrations "$migrations" --output "${runs}-aggregates"
```

The exporter checks that all recorded sessions are distinct and that the toolchains, models, prompts, limits, task order and tool menus match the design. Each checkout checks its own implementation fingerprint during verification. To analyze another sample, copy the resulting tables, runtime file, matching tools file and probe table into `data/` in a separate copy of this report and run `check_data.py --write`, then `make_figures.py`. The schedule, grading and aggregate calculations are reproducible. Hosted model responses, caching and elapsed time can vary.
