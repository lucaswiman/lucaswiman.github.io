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

# Exact per-token USD rates recovered from all 294 rows (max residual < 1e-6):
# $0.10/1M uncached input, $0.01/1M cache read, $0.125/1M cache write, $0.50/1M output.
RATE_IN = 0.10e-6
RATE_CACHE_READ = 0.01e-6
RATE_CACHE_WRITE = 0.125e-6
RATE_OUT = 0.50e-6


def read_csv(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def pct_saved(before: float, after: float) -> float | None:
    return round(100.0 * (before - after) / before, 2) if before else None


def pct_change(before: float, after: float) -> float | None:
    return round(100.0 * (after - before) / before, 2) if before else None


def model_usd(row: dict[str, str]) -> float:
    return (
        int(row["input_tokens"]) * RATE_IN
        + int(row["cache_read_tokens"]) * RATE_CACHE_READ
        + int(row["cache_write_tokens"]) * RATE_CACHE_WRITE
        + int(row["output_tokens"]) * RATE_OUT
    )


def warm_prefix_usd(row: dict[str, str]) -> float:
    """Rebill uncached input_tokens at the cache_read rate ($0.01/1M) to remove turn-1 cache-warming bias."""
    return (
        (int(row["input_tokens"]) + int(row["cache_read_tokens"])) * RATE_CACHE_READ
        + int(row["cache_write_tokens"]) * RATE_CACHE_WRITE
        + int(row["output_tokens"]) * RATE_OUT
    )


def exact_sign_p(pos: int, neg: int) -> float:
    """Two-sided exact binomial sign / McNemar p-value for discordant counts."""
    n = pos + neg
    if n == 0:
        return 1.0
    k = min(pos, neg)
    p = 2.0 * sum(math.comb(n, i) for i in range(k + 1)) / (2 ** n)
    return round(min(1.0, p), 4)


def bootstrap_ci(clusters: list[tuple[int, int, float, float, int, int, int, int]]) -> dict[str, float | None]:
    """Cluster-bootstrap 95% CIs over family clusters (preserving comparisons.csv RNG stream exactly)."""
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


def bootstrap_cost_ci(cost_clusters: list[tuple[float, float, float, float]]) -> dict[str, float | None]:
    """Cluster-bootstrap 95% CIs for actual and cache-normalized API cost change (%)."""
    rng = random.Random(SEED)
    usd_chg, norm_chg = [], []
    k = len(cost_clusters)
    for _ in range(DRAWS):
        bu = au = bnu = anu = 0.0
        for cbu, cau, cbnu, canu in rng.choices(cost_clusters, k=k):
            bu += cbu
            au += cau
            bnu += cbnu
            anu += canu
        if bu > 0:
            usd_chg.append(pct_change(bu, au))
        if bnu > 0:
            norm_chg.append(pct_change(bnu, anu))

    def bounds(prefix: str, vals: list[float | None]) -> dict[str, float | None]:
        xs = sorted(v for v in vals if v is not None)
        if not xs:
            return {f"{prefix}_lo": None, f"{prefix}_hi": None}
        return {
            f"{prefix}_lo": xs[int(0.025 * (len(xs) - 1))],
            f"{prefix}_hi": xs[int(0.975 * (len(xs) - 1))],
        }

    return {
        **bounds("usd_change_pct", usd_chg),
        **bounds("norm_usd_change_pct", norm_chg),
    }


def compare_pairs(study: str, group: str, before_arm: str, after_arm: str, pairs: list[tuple[str, dict, dict]]) -> tuple[dict, dict]:
    assert pairs, (study, group, before_arm, after_arm)
    by_family: dict[str, list[tuple[dict, dict]]] = defaultdict(list)
    for fam, b, a in pairs:
        by_family[fam].append((b, a))

    clusters = []
    cost_clusters = []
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
        cost_clusters.append((
            sum(float(b["usd"]) for b, _ in items),
            sum(float(a["usd"]) for _, a in items),
            sum(warm_prefix_usd(b) for b, _ in items),
            sum(warm_prefix_usd(a) for _, a in items),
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
    b_usd_raw = sum(float(b["usd"]) for _, b, _ in pairs)
    a_usd_raw = sum(float(a["usd"]) for _, _, a in pairs)
    b_nusd_raw = sum(warm_prefix_usd(b) for _, b, _ in pairs)
    a_nusd_raw = sum(warm_prefix_usd(a) for _, _, a in pairs)
    b_usd = round(b_usd_raw, 4)
    a_usd = round(a_usd_raw, 4)
    ci = bootstrap_ci(clusters)
    cost_ci = bootstrap_cost_ci(cost_clusters)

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
        "before_usd": b_usd,
        "after_usd": a_usd,
        "usd_change_pct": pct_change(b_usd_raw, a_usd_raw),
        "usd_change_pct_lo": cost_ci["usd_change_pct_lo"],
        "usd_change_pct_hi": cost_ci["usd_change_pct_hi"],
        "before_norm_usd": round(b_nusd_raw, 4),
        "after_norm_usd": round(a_nusd_raw, 4),
        "norm_usd_change_pct": pct_change(b_nusd_raw, a_nusd_raw),
        "norm_usd_change_pct_lo": cost_ci["norm_usd_change_pct_lo"],
        "norm_usd_change_pct_hi": cost_ci["norm_usd_change_pct_hi"],
        "output_saved_pct": comp_row["output_saved_pct"],
        "output_saved_pct_lo": ci["output_saved_pct_lo"],
        "output_saved_pct_hi": ci["output_saved_pct_hi"],
        "total_saved_pct": comp_row["total_saved_pct"],
        "total_saved_pct_lo": ci["total_saved_pct_lo"],
        "total_saved_pct_hi": ci["total_saved_pct_hi"],
        "wall_saved_pct": comp_row["wall_saved_pct"],
        "wall_saved_pct_lo": ci["wall_saved_pct_lo"],
        "wall_saved_pct_hi": ci["wall_saved_pct_hi"],
        "wall_faster_count": wall_faster,
        "wall_slower_count": wall_slower,
        "wall_sign_exact_p": exact_sign_p(wall_faster, wall_slower),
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

    # Check Pi row invariants & exact pricing identity
    pi_by_task: dict[str, dict[str, dict]] = defaultdict(dict)
    for row in pi:
        assert row["status"] == "ok", row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 <= int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert abs(model_usd(row) - float(row["usd"])) < 1e-6, row
        assert int(row["errors"]) <= int(row["calls"])
        assert int(row["bash_errors"]) <= int(row["bash_calls"])
        assert int(row["lsp_errors"]) <= int(row["lsp_calls"])
        assert int(row["bash_calls"]) + int(row["lsp_calls"]) <= int(row["calls"])
        assert int(row["bash_errors"]) + int(row["lsp_errors"]) <= int(row["errors"])
        pi_by_task[row["task"]][row["arm"]] = row
    assert len(pi_by_task) == 12
    assert all(set(v) == {"native_pi", "pi_lsp"} for v in pi_by_task.values())

    # Check RL row invariants & exact pricing identity
    rl_by_key: dict[tuple[str, str, str, str, str], dict[str, dict]] = defaultdict(dict)
    for row in rl:
        assert row["status"] == "ok", row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 <= int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert abs(model_usd(row) - float(row["usd"])) < 1e-6, row
        assert int(row["errors"]) <= int(row["calls"])
        if row["language"] == "rust":
            assert int(row["type_at_calls"]) == 0, row
        key = (row["domain"], row["split"], row["language"], row["suite"], row["task"])
        rl_by_key[key][row["arm"]] = row
    assert len(rl_by_key) == 90
    assert all(set(v) == {"raw", "cold_harness", "warm_lsp"} for v in rl_by_key.values())
    rl_lean_challenge_tasks = {k[4] for k in rl_by_key if k[0] == "lean" and k[1] == "challenge"}
    assert set(pi_by_task) <= rl_lean_challenge_tasks

    # Verify every discordant Lean baseline failure (where the LSP arm passed) ended via voluntary early stop (turns == calls + 1)
    for arms in pi_by_task.values():
        if int(arms["pi_lsp"]["verified"]) == 1 and int(arms["native_pi"]["verified"]) == 0:
            assert int(arms["native_pi"]["turns"]) == int(arms["native_pi"]["calls"]) + 1
    for k, arms in rl_by_key.items():
        if k[0] == "lean" and int(arms["warm_lsp"]["verified"]) == 1:
            for base in ("raw", "cold_harness"):
                if int(arms[base]["verified"]) == 0:
                    assert int(arms[base]["turns"]) == int(arms[base]["calls"]) + 1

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
        in_uncached = sum(int(r["input_tokens"]) for r in sub)
        cr_tok = sum(int(r["cache_read_tokens"]) for r in sub)
        cw_tok = sum(int(r["cache_write_tokens"]) for r in sub)
        all_in = in_uncached + cr_tok + cw_tok
        out_tok = sum(int(r["output_tokens"]) for r in sub)
        tot_tok = sum(int(r["total_tokens"]) for r in sub)
        hard_fail = sum(int(r["verified"]) == 0 and int(r["turns"]) == int(r["calls"]) for r in sub)
        vol_fail = sum(int(r["verified"]) == 0 and int(r["turns"]) == int(r["calls"]) + 1 for r in sub)
        reconciliation.append({
            "study": study,
            "arm": arm,
            "episodes": len(sub),
            "ok_episodes": sum(r["status"] == "ok" for r in sub),
            "passed": sum(int(r["verified"]) for r in sub),
            "hard_stop_failures": hard_fail,
            "voluntary_stop_failures": vol_fail,
            "zero_reasoning_episodes": sum(int(r["reasoning_tokens"]) == 0 for r in sub),
            "uncached_turn1_episodes": sum(int(r["input_tokens"]) >= 500 for r in sub),
            "wall_s_sum": round(sum(float(r["seconds"]) for r in sub), 1),
            "wall_s_median": round(statistics.median(float(r["seconds"]) for r in sub), 1),
            "turns": turns,
            "episode_calls": ep_calls,
            "latency_calls": l_calls,
            "call_gap": ep_calls - l_calls,
            "episode_errors": ep_errors,
            "latency_errors": l_errors,
            "uncached_input": in_uncached,
            "cache_read": cr_tok,
            "cache_write": cw_tok,
            "input_tokens_all": all_in,
            "input_per_turn": round(all_in / turns, 1),
            "output_tokens": out_tok,
            "total_tokens": tot_tok,
            "usd": round(sum(float(r["usd"]) for r in sub), 4),
            "warm_prefix_usd": round(sum(warm_prefix_usd(r) for r in sub), 4),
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

    # Also add pure structural-rewrite contrast (raw -> cold_harness) on code_challenge to statistical_tests.csv
    code_chal_sel = [(k, arms) for k, arms in sorted(rl_by_key.items()) if k[0] == "code" and k[1] == "challenge"]
    _, rewrite_stat = compare_pairs(
        "rl_gym", "code_challenge", "raw", "cold_harness",
        [(f"{arms['raw']['suite']}:{arms['raw']['family']}", arms["raw"], arms["cold_harness"]) for _, arms in code_chal_sel],
    )
    stat_tests.append(rewrite_stat)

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
            "rl_raw_total": int(r_raw["total_tokens"]),
            "rl_cold_total": int(r_cold["total_tokens"]),
            "rl_warm_total": int(r_warm["total_tokens"]),
            "rl_raw_usd": round(float(r_raw["usd"]), 4),
            "rl_cold_usd": round(float(r_cold["usd"]), 4),
            "rl_warm_usd": round(float(r_warm["usd"]), 4),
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
            "pi_native_total": int(p["native_pi"]["total_tokens"]) if p else "",
            "pi_lsp_total": int(p["pi_lsp"]["total_tokens"]) if p else "",
            "pi_native_usd": round(float(p["native_pi"]["usd"]), 4) if p else "",
            "pi_lsp_usd": round(float(p["pi_lsp"]["usd"]), 4) if p else "",
            "pi_native_calls": int(p["native_pi"]["calls"]) if p else "",
            "pi_lsp_calls": int(p["pi_lsp"]["calls"]) if p else "",
            "pi_lsp_dym": int(p["pi_lsp"]["did_you_mean"]) if p else "",
        })
    assert len(lean_matrix) == 48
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
            "raw_calls": int(r_raw["calls"]),
            "cold_calls": int(r_cold["calls"]),
            "warm_calls": int(r_warm["calls"]),
            "raw_out": int(r_raw["output_tokens"]),
            "cold_out": int(r_cold["output_tokens"]),
            "warm_out": int(r_warm["output_tokens"]),
            "raw_total": int(r_raw["total_tokens"]),
            "cold_total": int(r_cold["total_tokens"]),
            "warm_total": int(r_warm["total_tokens"]),
            "raw_usd": round(float(r_raw["usd"]), 4),
            "cold_usd": round(float(r_cold["usd"]), 4),
            "warm_usd": round(float(r_warm["usd"]), 4),
            "warm_type_at": int(r_warm["type_at_calls"]),
            "warm_lsp_diag": int(r_warm["lsp_diag_hits"]),
        })
    assert len(code_matrix) == 42

    # --- Verify & derive xhigh R=3 study (618 runs: 108 Pi + 510 RL) ---
    xh_pi = read_csv("xhigh_pi_lean_tasks")
    xh_rl = read_csv("xhigh_rl_episodes")
    xh_lat = read_csv("xhigh_tool_latencies")

    xh_meta = runtime["xhigh_study"]
    assert xh_meta["model"] == "gpt-6-luna" and xh_meta["thinking"] == "xhigh"
    assert xh_meta["counts"]["pi_lean_12_sessions"] == len(xh_pi) == 108
    assert xh_meta["counts"]["rl_lean_dev_episodes"] + xh_meta["counts"]["rl_lean_challenge_episodes"] == len(xh_rl) == 510

    xh_pi_by_key: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for row in xh_pi:
        assert row["status"] == "ok", row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 < int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert abs(model_usd(row) - float(row["usd"])) < 1e-6, row
        assert int(row["errors"]) <= int(row["calls"])
        assert int(row["bash_calls"]) + int(row["lsp_calls"]) <= int(row["calls"])
        xh_pi_by_key[(int(row["rep"]), row["task"])][row["arm"]] = row
    assert len(xh_pi_by_key) == 36
    assert all(set(v) == {"native_pi", "pi_lsp", "pi_lsp_v2"} for v in xh_pi_by_key.values())

    xh_rl_dev_by_key: dict[tuple[int, str, str], dict[str, dict]] = defaultdict(dict)
    xh_rl_ch_by_key: dict[tuple[int, str], dict[str, dict]] = defaultdict(dict)
    for row in xh_rl:
        assert row["status"] in ("ok", "call_limit"), row
        if row["status"] == "call_limit":
            # Halting on the 40th call (or parallel tool batch) can interrupt the in-flight call(s) before completion.
            assert 35 <= int(row["calls"]) <= 40 and int(row["verified"]) == 0, row
        tot = sum(int(row[k]) for k in ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens"))
        assert tot == int(row["total_tokens"]), row
        assert 0 < int(row["reasoning_tokens"]) <= int(row["output_tokens"]), row
        assert abs(model_usd(row) - float(row["usd"])) < 1e-6, row
        assert int(row["errors"]) <= int(row["calls"])
        assert (
            int(row["goals_calls"]) + int(row["lookup_calls"]) + int(row["check_calls"]) + int(row["prove_calls"])
            == int(row["calls"])
        ), row
        if row["split"] == "dev":
            xh_rl_dev_by_key[(int(row["rep"]), row["suite"], row["task"])][row["arm"]] = row
        else:
            xh_rl_ch_by_key[(int(row["rep"]), row["task"])][row["arm"]] = row
    assert len(xh_rl_dev_by_key) == 33
    assert all(set(v) == {"raw", "lsp"} for v in xh_rl_dev_by_key.values())
    assert len(xh_rl_ch_by_key) == 111
    assert all(set(v) == {"raw", "cold_lookup", "lsp", "lsp_v2"} for v in xh_rl_ch_by_key.values())

    # Exact zero-gap reconciliation for all xhigh latency rows
    xh_lat_calls: dict[tuple[str, str], int] = defaultdict(int)
    xh_lat_errors: dict[tuple[str, str], int] = defaultdict(int)
    for row in xh_lat:
        c, e = int(row["calls"]), int(row["errors"])
        assert e <= c and float(row["median_ms"]) <= float(row["p90_ms"]), row
        xh_lat_calls[(row["study"], row["arm"])] += c
        xh_lat_errors[(row["study"], row["arm"])] += e

    xh_recon: list[dict] = []

    def add_xh_recon(study: str, arm: str, sub: list[dict]) -> None:
        turns = sum(int(r["turns"]) for r in sub)
        ep_calls = sum(int(r["calls"]) for r in sub)
        ep_errors = sum(int(r["errors"]) for r in sub)
        l_calls = xh_lat_calls[(study, arm)]
        l_errors = xh_lat_errors[(study, arm)]
        assert l_calls == ep_calls, (study, arm, l_calls, ep_calls)
        assert l_errors == ep_errors, (study, arm, l_errors, ep_errors)
        in_unc = sum(int(r["input_tokens"]) for r in sub)
        cr_tok = sum(int(r["cache_read_tokens"]) for r in sub)
        cw_tok = sum(int(r["cache_write_tokens"]) for r in sub)
        all_in = in_unc + cr_tok + cw_tok
        out_tok = sum(int(r["output_tokens"]) for r in sub)
        reas_tok = sum(int(r["reasoning_tokens"]) for r in sub)
        tot_tok = sum(int(r["total_tokens"]) for r in sub)
        cap_fail = sum(
            int(r["verified"]) == 0 and (r["status"] == "call_limit" or int(r["turns"]) == int(r["calls"]))
            for r in sub
        )
        vol_fail = sum(
            int(r["verified"]) == 0 and r["status"] == "ok" and int(r["turns"]) == int(r["calls"]) + 1
            for r in sub
        )
        xh_recon.append({
            "study": study,
            "arm": arm,
            "episodes": len(sub),
            "ok_episodes": sum(r["status"] == "ok" for r in sub),
            "call_limit_episodes": sum(r["status"] == "call_limit" for r in sub),
            "passed": sum(int(r["verified"]) for r in sub),
            "pass_rate_pct": round(100.0 * sum(int(r["verified"]) for r in sub) / len(sub), 2),
            "hard_stop_failures": cap_fail,
            "voluntary_stop_failures": vol_fail,
            "zero_reasoning_episodes": sum(int(r["reasoning_tokens"]) == 0 for r in sub),
            "uncached_turn1_episodes": sum(int(r["turn1_input_tokens"]) >= 500 for r in sub),
            "wall_s_sum": round(sum(float(r["seconds"]) for r in sub), 1),
            "wall_s_median": round(statistics.median(float(r["seconds"]) for r in sub), 1),
            "turns": turns,
            "episode_calls": ep_calls,
            "latency_calls": l_calls,
            "call_gap": ep_calls - l_calls,
            "episode_errors": ep_errors,
            "latency_errors": l_errors,
            "uncached_input": in_unc,
            "cache_read": cr_tok,
            "cache_write": cw_tok,
            "input_tokens_all": all_in,
            "input_per_turn": round(all_in / turns, 1),
            "output_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "total_tokens": tot_tok,
            "usd": round(sum(float(r["usd"]) for r in sub), 4),
            "warm_prefix_usd": round(sum(warm_prefix_usd(r) for r in sub), 4),
        })

    for arm in ("native_pi", "pi_lsp", "pi_lsp_v2"):
        add_xh_recon("pi_lean_12", arm, [r for r in xh_pi if r["arm"] == arm])
    for arm in ("raw", "lsp"):
        add_xh_recon("rl_lean_dev", arm, [r for r in xh_rl if r["split"] == "dev" and r["arm"] == arm])
    for arm in ("raw", "cold_lookup", "lsp", "lsp_v2"):
        add_xh_recon("rl_lean_challenge", arm, [r for r in xh_rl if r["split"] == "challenge" and r["arm"] == arm])

    xh_stats: list[dict] = []
    # Cluster by task family across R=3 replicates so repeated seeds of the same theorem stay in one cluster.
    for b_arm, a_arm in (("native_pi", "pi_lsp"), ("native_pi", "pi_lsp_v2"), ("pi_lsp", "pi_lsp_v2")):
        pairs = [
            (arms[b_arm]["family"], arms[b_arm], arms[a_arm])
            for _, arms in sorted(xh_pi_by_key.items())
        ]
        _, s_row = compare_pairs("pi_lean_12_xhigh", "lean_challenge_12_r3", b_arm, a_arm, pairs)
        xh_stats.append(s_row)

    dev_pairs = [
        (f"{arms['raw']['suite']}:{arms['raw']['family']}", arms["raw"], arms["lsp"])
        for _, arms in sorted(xh_rl_dev_by_key.items())
    ]
    _, dev_s = compare_pairs("rl_gym_xhigh", "lean_dev_r3", "raw", "lsp", dev_pairs)
    xh_stats.append(dev_s)

    for b_arm, a_arm in (
        ("raw", "cold_lookup"),
        ("raw", "lsp"),
        ("raw", "lsp_v2"),
        ("cold_lookup", "lsp"),
        ("cold_lookup", "lsp_v2"),
        ("lsp", "lsp_v2"),
    ):
        pairs = [
            (arms[b_arm]["family"], arms[b_arm], arms[a_arm])
            for _, arms in sorted(xh_rl_ch_by_key.items())
        ]
        _, s_row = compare_pairs("rl_gym_xhigh", "lean_challenge_r3", b_arm, a_arm, pairs)
        xh_stats.append(s_row)

    # Per-theorem xhigh R=3 matrix (48 Lean theorems)
    xh_rl_by_task: dict[tuple[str, str, str], dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in xh_rl:
        xh_rl_by_task[(r["split"], r["suite"], r["task"])][r["arm"]].append(r)
    xh_pi_by_task: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for r in xh_pi:
        xh_pi_by_task[r["task"]][r["arm"]].append(r)

    xh_lean_matrix: list[dict] = []
    for (split, suite, task), arm_map in sorted(xh_rl_by_task.items(), key=lambda kv: (kv[0][0] != "dev", kv[0][1], kv[0][2])):
        p_map = xh_pi_by_task.get(task)
        fam = arm_map["raw"][0]["family"]

        def agg_pass(rows: list[dict] | None) -> int | str:
            return sum(int(r["verified"]) for r in rows) if rows else ""

        def agg_sum(rows: list[dict] | None, col: str) -> int | str:
            return sum(int(r[col]) for r in rows) if rows else ""

        def agg_usd(rows: list[dict] | None) -> float | str:
            return round(sum(float(r["usd"]) for r in rows), 4) if rows else ""

        xh_lean_matrix.append({
            "split": split,
            "suite": suite,
            "family": fam,
            "task": task,
            "in_pi": 1 if p_map else 0,
            "rl_raw_pass_3": agg_pass(arm_map.get("raw")),
            "rl_cold_lkp_pass_3": agg_pass(arm_map.get("cold_lookup")),
            "rl_lsp_pass_3": agg_pass(arm_map.get("lsp")),
            "rl_lsp_v2_pass_3": agg_pass(arm_map.get("lsp_v2")),
            "rl_raw_out": agg_sum(arm_map.get("raw"), "output_tokens"),
            "rl_cold_lkp_out": agg_sum(arm_map.get("cold_lookup"), "output_tokens"),
            "rl_lsp_out": agg_sum(arm_map.get("lsp"), "output_tokens"),
            "rl_lsp_v2_out": agg_sum(arm_map.get("lsp_v2"), "output_tokens"),
            "rl_raw_tot": agg_sum(arm_map.get("raw"), "total_tokens"),
            "rl_cold_lkp_tot": agg_sum(arm_map.get("cold_lookup"), "total_tokens"),
            "rl_lsp_tot": agg_sum(arm_map.get("lsp"), "total_tokens"),
            "rl_lsp_v2_tot": agg_sum(arm_map.get("lsp_v2"), "total_tokens"),
            "rl_raw_usd": agg_usd(arm_map.get("raw")),
            "rl_cold_lkp_usd": agg_usd(arm_map.get("cold_lookup")),
            "rl_lsp_usd": agg_usd(arm_map.get("lsp")),
            "rl_lsp_v2_usd": agg_usd(arm_map.get("lsp_v2")),
            "pi_native_pass_3": agg_pass(p_map.get("native_pi")) if p_map else "",
            "pi_lsp_pass_3": agg_pass(p_map.get("pi_lsp")) if p_map else "",
            "pi_lsp_v2_pass_3": agg_pass(p_map.get("pi_lsp_v2")) if p_map else "",
            "pi_native_tot": agg_sum(p_map.get("native_pi"), "total_tokens") if p_map else "",
            "pi_lsp_tot": agg_sum(p_map.get("pi_lsp"), "total_tokens") if p_map else "",
            "pi_lsp_v2_tot": agg_sum(p_map.get("pi_lsp_v2"), "total_tokens") if p_map else "",
            "pi_native_usd": agg_usd(p_map.get("native_pi")) if p_map else "",
            "pi_lsp_usd": agg_usd(p_map.get("pi_lsp")) if p_map else "",
            "pi_lsp_v2_usd": agg_usd(p_map.get("pi_lsp_v2")) if p_map else "",
        })
    assert len(xh_lean_matrix) == 48

    return {
        "comparisons.csv": comparisons,
        "statistical_tests.csv": stat_tests,
        "reconciliation.csv": reconciliation,
        "lean_task_matrix.csv": lean_matrix,
        "code_task_matrix.csv": code_matrix,
        "xhigh_statistical_tests.csv": xh_stats,
        "xhigh_reconciliation.csv": xh_recon,
        "xhigh_lean_task_matrix.csv": xh_lean_matrix,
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
        f"OK: verified 294 low runs (24 Pi + 270 RL) and 618 xhigh R=3 runs (108 Pi + 510 RL; zero call gaps), "
        f"{len(tables['comparisons.csv'])} low comparisons, {len(tables['statistical_tests.csv'])} low tests, "
        f"{len(tables['xhigh_statistical_tests.csv'])} xhigh tests, and all 8 derived CSVs byte-for-byte."
    )


if __name__ == "__main__":
    main()
