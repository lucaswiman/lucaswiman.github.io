"""Verify all raw aggregates and reproduce paired comparisons and audit tables (Python 3.12+, stdlib only)."""
from __future__ import annotations

import argparse
from collections import defaultdict
import csv
from io import StringIO
import json
import math
from pathlib import Path
import random
import statistics

DATA = Path(__file__).resolve().parent / "data"
DRAWS = 10_000
SEED = 8817


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def pct_saved(before: float, after: float) -> float | None:
    return round(100.0 * (before - after) / before, 2) if before else None


def exact_sign_p(pos: int, neg: int) -> float:
    """Two-sided exact binomial sign / McNemar p-value for discordant counts."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, p), 4)


def bootstrap_ci(clusters: list[tuple[int, int, float, float, int, int, int, int]]) -> dict[str, float | None]:
    """Cluster-bootstrap 95% CIs over family clusters (preserving paired tasks within families)."""
    rng = random.Random(SEED)
    gains, wall_saved, out_saved, tot_saved = [], [], [], []
    k = len(clusters)
    for _ in range(DRAWS):
        n = d = bo = ao = bt = at = 0
        bw = aw = 0.0
        for cn, cd, cbw, caw, cbo, cao, cbt, cat in rng.choices(clusters, k=k):
            n += cn
            d += cd
            bw += cbw
            aw += caw
            bo += cbo
            ao += cao
            bt += cbt
            at += cat
        gains.append(round(100.0 * d / n, 2))
        if bw > 0:
            wall_saved.append(pct_saved(bw, aw))
        if bo > 0:
            out_saved.append(pct_saved(bo, ao))
        if bt > 0:
            tot_saved.append(pct_saved(bt, at))

    def bounds(prefix: str, vals: list[float | None]) -> dict[str, float | None]:
        xs = sorted(v for v in vals if v is not None)
        if not xs:
            return {f"{prefix}_lo": None, f"{prefix}_hi": None}
        return {
            f"{prefix}_lo": xs[int(0.025 * (len(xs) - 1))],
            f"{prefix}_hi": xs[int(0.975 * (len(xs) - 1))],
        }

    return {
        **bounds("gain_pp", gains),
        **bounds("wall_saved_pct", wall_saved),
        **bounds("output_saved_pct", out_saved),
        **bounds("total_saved_pct", tot_saved),
    }


def compare_pairs(study: str, group: str, before_arm: str, after_arm: str, pairs: list[tuple[str, dict, dict]]) -> tuple[dict, dict]:
    assert pairs, (study, group, before_arm, after_arm)
    by_family: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for fam, b, a in pairs:
        by_family[fam].append((b, a))

    clusters = []
    for fam in sorted(by_family):
        items = by_family[fam]
        clusters.append((
            len(items),
            sum(int(a["verified"]) - int(b["verified"]) for b, a in items),
            sum(float(b["seconds"]) for b, _ in items),
            sum(float(a["seconds"]) for _, a in items),
            sum(int(b["output_tokens"]) for b, _ in items),
            sum(int(a["output_tokens"]) for _, a in items),
            sum(int(b["total_tokens"]) for b, _ in items),
            sum(int(a["total_tokens"]) for _, a in items),
        ))

    n = len(pairs)
    b_pass = sum(int(b["verified"]) for _, b, _ in pairs)
    a_pass = sum(int(a["verified"]) for _, _, a in pairs)
    both = sum(int(b["verified"]) and int(a["verified"]) for _, b, a in pairs)
    b_only = b_pass - both
    a_only = a_pass - both
    b_wall = round(sum(float(b["seconds"]) for _, b, _ in pairs), 1)
    a_wall = round(sum(float(a["seconds"]) for _, _, a in pairs), 1)
    b_med = round(statistics.median(float(b["seconds"]) for _, b, _ in pairs), 1)
    a_med = round(statistics.median(float(a["seconds"]) for _, _, a in pairs), 1)
    b_out = sum(int(b["output_tokens"]) for _, b, _ in pairs)
    a_out = sum(int(a["output_tokens"]) for _, _, a in pairs)
    b_tot = sum(int(b["total_tokens"]) for _, b, _ in pairs)
    a_tot = sum(int(a["total_tokens"]) for _, _, a in pairs)
    b_usd = round(sum(float(b["usd"]) for _, b, _ in pairs), 4)
    a_usd = round(sum(float(a["usd"]) for _, _, a in pairs), 4)
    ci = bootstrap_ci(clusters)

    wall_faster = sum(float(a["seconds"]) < float(b["seconds"]) for _, b, a in pairs)
    wall_slower = sum(float(a["seconds"]) > float(b["seconds"]) for _, b, a in pairs)

    comp_row = {
        "study": study,
        "group": group,
        "before": before_arm,
        "after": after_arm,
        "n": n,
        "families": len(clusters),
        "before_passed": b_pass,
        "after_passed": a_pass,
        "both": both,
        "before_only": b_only,
        "after_only": a_only,
        "gain": a_pass - b_pass,
        "gain_pp": round(100.0 * (a_pass - b_pass) / n, 2),
        "before_wall_s": b_wall,
        "after_wall_s": a_wall,
        "before_median_s": b_med,
        "after_median_s": a_med,
        "wall_saved_pct": pct_saved(b_wall, a_wall),
        "before_output": b_out,
        "after_output": a_out,
        "output_saved_pct": pct_saved(b_out, a_out),
        "before_total": b_tot,
        "after_total": a_tot,
        "total_saved_pct": pct_saved(b_tot, a_tot),
        "before_usd": b_usd,
        "after_usd": a_usd,
        **ci,
    }
    stat_row = {
        "study": study,
        "group": group,
        "before": before_arm,
        "after": after_arm,
        "n": n,
        "families": len(clusters),
        "before_passed": b_pass,
        "after_passed": a_pass,
        "after_only": a_only,
        "before_only": b_only,
        "gain_pp": comp_row["gain_pp"],
        "gain_pp_lo": ci["gain_pp_lo"],
        "gain_pp_hi": ci["gain_pp_hi"],
        "mcnemar_exact_p": exact_sign_p(a_only, b_only),
        "wall_saved_pct": comp_row["wall_saved_pct"],
        "wall_saved_pct_lo": ci["wall_saved_pct_lo"],
        "wall_saved_pct_hi": ci["wall_saved_pct_hi"],
        "wall_faster_count": wall_faster,
        "wall_slower_count": wall_slower,
        "wall_sign_exact_p": exact_sign_p(wall_faster, wall_slower),
        "output_saved_pct": comp_row["output_saved_pct"],
        "output_saved_pct_lo": ci["output_saved_pct_lo"],
        "output_saved_pct_hi": ci["output_saved_pct_hi"],
        "total_saved_pct": comp_row["total_saved_pct"],
        "total_saved_pct_lo": ci["total_saved_pct_lo"],
        "total_saved_pct_hi": ci["total_saved_pct_hi"],
    }
    return comp_row, stat_row


def to_csv_text(rows: list[dict]) -> str:
    buf = StringIO()
    writer = csv.DictWriter(buf, fieldnames=list(rows[0].keys()), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return buf.getvalue()


def validate_and_derive() -> dict[str, list[dict]]:
    runtime = json.loads((DATA / "runtime.json").read_text())
    pi = read_csv("pi_lean_tasks")
    rl = read_csv("rl_episodes")
    lat = read_csv("tool_latencies")

    assert runtime["model"] == "gpt-6-luna" and runtime["thinking"] == "low"
    assert runtime["counts"]["pi_lean_12_sessions"] == len(pi) == 24
    assert runtime["counts"]["rl_gym_episodes"] == len(rl) == 270

    # Check Pi row invariants
    pi_by_task: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in pi:
        assert row["status"] == "ok", row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 <= int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert int(row["errors"]) <= int(row["calls"])
        assert int(row["bash_errors"]) <= int(row["bash_calls"])
        assert int(row["lsp_errors"]) <= int(row["lsp_calls"])
        assert int(row["bash_calls"]) + int(row["lsp_calls"]) <= int(row["calls"])
        assert int(row["bash_errors"]) + int(row["lsp_errors"]) <= int(row["errors"])
        pi_by_task[row["task"]][row["arm"]] = row
    assert len(pi_by_task) == 12
    assert all(set(v) == {"native_pi", "pi_lsp"} for v in pi_by_task.values())

    # Check RL row invariants
    rl_by_key: dict[tuple[str, str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for row in rl:
        assert row["status"] == "ok", row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 <= int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert int(row["errors"]) <= int(row["calls"])
        if row["language"] == "rust":
            assert int(row["type_at_calls"]) == 0, row
        key = (row["domain"], row["split"], row["language"], row["suite"], row["task"])
        rl_by_key[key][row["arm"]] = row
    assert len(rl_by_key) == 90
    assert all(set(v) == {"raw", "cold_harness", "warm_lsp"} for v in rl_by_key.values())
    rl_lean_challenge_tasks = {k[4] for k in rl_by_key if k[0] == "lean" and k[1] == "challenge"}
    assert set(pi_by_task) <= rl_lean_challenge_tasks

    # Reconcile tool_latencies call and error totals against episode tables
    lat_calls: dict[tuple[str, str], int] = defaultdict(int)
    lat_errors: dict[tuple[str, str], int] = defaultdict(int)
    lat_by_tool: dict[tuple[str, str, str], tuple[int, int]] = {}
    for row in lat:
        calls, errors = int(row["calls"]), int(row["errors"])
        assert errors <= calls
        assert float(row["median_ms"]) <= float(row["p90_ms"])
        lat_calls[(row["study"], row["arm"])] += calls
        lat_errors[(row["study"], row["arm"])] += errors
        lat_by_tool[(row["study"], row["arm"], row["tool"])] = (calls, errors)

    reconciliation: list[dict] = []

    def add_recon(study: str, arm: str, sub: list[dict]) -> None:
        turns = sum(int(r["turns"]) for r in sub)
        ep_calls = sum(int(r["calls"]) for r in sub)
        ep_errors = sum(int(r["errors"]) for r in sub)
        l_calls = lat_calls[(study, arm)]
        l_errors = lat_errors[(study, arm)]
        all_in = sum(
            int(r["input_tokens"]) + int(r["cache_read_tokens"]) + int(r["cache_write_tokens"])
            for r in sub
        )
        out_tok = sum(int(r["output_tokens"]) for r in sub)
        tot_tok = sum(int(r["total_tokens"]) for r in sub)
        reconciliation.append({
            "study": study,
            "arm": arm,
            "episodes": len(sub),
            "ok_episodes": sum(r["status"] == "ok" for r in sub),
            "passed": sum(int(r["verified"]) for r in sub),
            "wall_s_sum": round(sum(float(r["seconds"]) for r in sub), 1),
            "wall_s_median": round(statistics.median(float(r["seconds"]) for r in sub), 1),
            "turns": turns,
            "episode_calls": ep_calls,
            "latency_calls": l_calls,
            "call_gap": ep_calls - l_calls,
            "episode_errors": ep_errors,
            "latency_errors": l_errors,
            "input_tokens_all": all_in,
            "input_per_turn": round(all_in / turns, 1),
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "usd": round(sum(float(r["usd"]) for r in sub), 4),
        })

    for arm in ("native_pi", "pi_lsp"):
        sub = [r for r in pi if r["arm"] == arm]
        assert lat_calls[("pi_lean_12", arm)] == sum(int(r["calls"]) for r in sub)
        assert lat_errors[("pi_lean_12", arm)] == sum(int(r["errors"]) for r in sub)
        assert lat_by_tool[("pi_lean_12", arm, "bash")] == (
            sum(int(r["bash_calls"]) for r in sub),
            sum(int(r["bash_errors"]) for r in sub),
        )
        lsp_lat_calls = sum(
            c for (s, a, t), (c, _) in lat_by_tool.items()
            if s == "pi_lean_12" and a == arm and t.startswith("lean_")
        )
        lsp_lat_errors = sum(
            e for (s, a, t), (_, e) in lat_by_tool.items()
            if s == "pi_lean_12" and a == arm and t.startswith("lean_")
        )
        assert lsp_lat_calls == sum(int(r["lsp_calls"]) for r in sub)
        assert lsp_lat_errors == sum(int(r["lsp_errors"]) for r in sub)
        add_recon("pi_lean_12", arm, sub)

    rl_studies = [
        ("rl_lean_dev", "lean", "dev"),
        ("rl_lean_challenge", "lean", "challenge"),
        ("rl_code_dev", "code", "dev"),
        ("rl_code_challenge", "code", "challenge"),
    ]
    for study, domain, split in rl_studies:
        for arm in ("raw", "cold_harness", "warm_lsp"):
            sub = [r for r in rl if r["domain"] == domain and r["split"] == split and r["arm"] == arm]
            ep_calls = sum(int(r["calls"]) for r in sub)
            ep_errors = sum(int(r["errors"]) for r in sub)
            assert lat_errors[(study, arm)] == ep_errors, (study, arm)
            if (study, arm) == ("rl_lean_challenge", "raw"):
                # Known 1-call export gap in raw logs: 501 tool calls in tool_latencies.csv vs 502 in rl_episodes.csv.
                assert lat_calls[(study, arm)] == 501 and ep_calls == 502
            else:
                assert lat_calls[(study, arm)] == ep_calls, (study, arm, lat_calls[(study, arm)], ep_calls)
            if domain == "lean" and arm == "warm_lsp":
                assert lat_by_tool[(study, arm, "check")][0] == sum(int(r["check_calls"]) for r in sub)
            add_recon(study, arm, sub)

    # Derive paired comparisons and exact statistical tests
    comparisons: list[dict] = []
    stat_tests: list[dict] = []
    c_row, s_row = compare_pairs(
        "pi_lean_12", "lean_challenge_12", "native_pi", "pi_lsp",
        [(task, arms["native_pi"], arms["pi_lsp"]) for task, arms in sorted(pi_by_task.items())],
    )
    comparisons.append(c_row)
    stat_tests.append(s_row)

    rl_groups = [
        ("lean_dev", lambda k: k[0] == "lean" and k[1] == "dev"),
        ("lean_challenge", lambda k: k[0] == "lean" and k[1] == "challenge"),
        ("lean_all", lambda k: k[0] == "lean"),
        ("code_dev", lambda k: k[0] == "code" and k[1] == "dev"),
        ("code_challenge", lambda k: k[0] == "code" and k[1] == "challenge"),
        ("code_challenge_python", lambda k: k[0] == "code" and k[1] == "challenge" and k[2] == "python"),
        ("code_challenge_typescript", lambda k: k[0] == "code" and k[1] == "challenge" and k[2] == "typescript"),
        ("code_challenge_rust", lambda k: k[0] == "code" and k[1] == "challenge" and k[2] == "rust"),
    ]
    for gname, pred in rl_groups:
        selected = [(k, arms) for k, arms in sorted(rl_by_key.items()) if pred(k)]
        for before_arm in ("raw", "cold_harness"):
            pairs = [
                (f"{arms[before_arm]['suite']}:{arms[before_arm]['family']}", arms[before_arm], arms["warm_lsp"])
                for _, arms in selected
            ]
            c_row, s_row = compare_pairs("rl_gym", gname, before_arm, "warm_lsp", pairs)
            comparisons.append(c_row)
            stat_tests.append(s_row)

    # Derive per-theorem Lean matrix (48 rows)
    lean_matrix: list[dict] = []
    for k, arms in sorted(rl_by_key.items(), key=lambda kv: (kv[0][1] != "dev", kv[0][3], kv[0][4])):
        if k[0] != "lean":
            continue
        _, split, _, suite, task = k
        r_raw, r_cold, r_warm = arms["raw"], arms["cold_harness"], arms["warm_lsp"]
        p = pi_by_task.get(task)
        lean_matrix.append({
            "split": split,
            "suite": suite,
            "family": r_raw["family"],
            "task": task,
            "in_pi": 1 if p else 0,
            "rl_raw_pass": int(r_raw["verified"]),
            "rl_cold_pass": int(r_cold["verified"]),
            "rl_warm_pass": int(r_warm["verified"]),
            "rl_raw_s": round(float(r_raw["seconds"]), 1),
            "rl_cold_s": round(float(r_cold["seconds"]), 1),
            "rl_warm_s": round(float(r_warm["seconds"]), 1),
            "rl_raw_calls": int(r_raw["calls"]),
            "rl_cold_calls": int(r_cold["calls"]),
            "rl_warm_calls": int(r_warm["calls"]),
            "rl_warm_check": int(r_warm["check_calls"]),
            "rl_warm_dym": int(r_warm["did_you_mean"]),
            "rl_raw_hints": int(r_raw["hints"]),
            "rl_cold_hints": int(r_cold["hints"]),
            "rl_warm_hints": int(r_warm["hints"]),
            "pi_native_pass": int(p["native_pi"]["verified"]) if p else "",
            "pi_lsp_pass": int(p["pi_lsp"]["verified"]) if p else "",
            "pi_native_s": round(float(p["native_pi"]["seconds"]), 1) if p else "",
            "pi_lsp_s": round(float(p["pi_lsp"]["seconds"]), 1) if p else "",
            "pi_native_calls": int(p["native_pi"]["calls"]) if p else "",
            "pi_lsp_calls": int(p["pi_lsp"]["calls"]) if p else "",
            "pi_lsp_dym": int(p["pi_lsp"]["did_you_mean"]) if p else "",
        })
    assert len(lean_matrix) == 48
    # Verify RL warm_lsp solved exactly the union of raw and cold_harness across all 48 theorems
    assert all(r["rl_warm_pass"] == max(r["rl_raw_pass"], r["rl_cold_pass"]) for r in lean_matrix)

    # Derive per-task code matrix (42 rows)
    code_matrix: list[dict] = []
    for k, arms in sorted(rl_by_key.items(), key=lambda kv: (kv[0][1] != "dev", kv[0][4], kv[0][2])):
        if k[0] != "code":
            continue
        _, split, lang, _, task = k
        r_raw, r_cold, r_warm = arms["raw"], arms["cold_harness"], arms["warm_lsp"]
        code_matrix.append({
            "split": split,
            "language": lang,
            "family": r_raw["family"],
            "task": task,
            "raw_pass": int(r_raw["verified"]),
            "cold_pass": int(r_cold["verified"]),
            "warm_pass": int(r_warm["verified"]),
            "raw_s": round(float(r_raw["seconds"]), 1),
            "cold_s": round(float(r_cold["seconds"]), 1),
            "warm_s": round(float(r_warm["seconds"]), 1),
            "raw_calls": int(r_raw["calls"]),
            "cold_calls": int(r_cold["calls"]),
            "warm_calls": int(r_warm["calls"]),
            "raw_out": int(r_raw["output_tokens"]),
            "cold_out": int(r_cold["output_tokens"]),
            "warm_out": int(r_warm["output_tokens"]),
            "raw_total": int(r_raw["total_tokens"]),
            "cold_total": int(r_cold["total_tokens"]),
            "warm_total": int(r_warm["total_tokens"]),
            "warm_type_at": int(r_warm["type_at_calls"]),
            "warm_lsp_diag": int(r_warm["lsp_diag_hits"]),
        })
    assert len(code_matrix) == 42

    return {
        "comparisons.csv": comparisons,
        "statistical_tests.csv": stat_tests,
        "reconciliation.csv": reconciliation,
        "lean_task_matrix.csv": lean_matrix,
        "code_task_matrix.csv": code_matrix,
    }


def main() -> None:
    if not __debug__:
        raise RuntimeError("Run check_data.py with assertions enabled")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="write derived CSV tables")
    args = parser.parse_args()
    tables = validate_and_derive()
    for fname, rows in tables.items():
        text = to_csv_text(rows)
        target = DATA / fname
        if args.write:
            target.write_text(text)
        else:
            assert target.exists(), f"{fname} is missing; run python check_data.py --write"
            assert target.read_text() == text, f"{fname} is stale; run python check_data.py --write"
    print(
        f"OK: verified 24 Pi sessions, 270 RL episodes, {len(tables['comparisons.csv'])} paired comparisons, "
        f"{len(tables['reconciliation.csv'])} reconciliation rows, 48 Lean tasks, and 42 code tasks."
    )


if __name__ == "__main__":
    main()
