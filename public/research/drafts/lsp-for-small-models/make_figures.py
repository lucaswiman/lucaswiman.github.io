"""Render the three publication figures from data/*.csv (SVG + PDF)."""
from __future__ import annotations

import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
FIGS = HERE / "figures"
FIGS.mkdir(exist_ok=True)

INK, MUTED, RULE = "#182f40", "#485e6c", "#d5e0e6"
TEAL, BLUE, AMBER, CREAM = "#006f65", "#2d56a1", "#b45309", "#eef3f5"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "text.color": INK,
    "svg.hashsalt": "lsp-small-model-2026",
    "pdf.fonttype": 42,
})


def load(name: str) -> list[dict[str, str]]:
    with (DATA / f"{name}.csv").open(newline="") as f:
        return list(csv.DictReader(f))


def panel(height: float, width: float = 1140.0):
    fig = plt.figure(figsize=(11.2, 11.2 * height / width))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x: float, y: float, value: str, size: float = 11.0, *, side: str = "left", bold: bool = False, color: str = INK):
    ax.text(x, y, value, fontsize=size, color=color, ha=side, va="center", fontweight="bold" if bold else "normal")


def save(fig, name: str, title: str) -> None:
    fig.savefig(FIGS / f"{name}.svg", metadata={"Title": title, "Date": None})
    fig.savefig(FIGS / f"{name}.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None})
    plt.close(fig)


def signed(val: float, digits: int = 1) -> str:
    if val == 0:
        return "0"
    return f"{val:+.{digits}f}".replace("-", "−")


def fmt_ms(val: float) -> str:
    if val.is_integer():
        return f"{int(val):,} ms"
    return f"{val:,.1f} ms"


def fig1_lean_outcomes() -> None:
    """Paired pass-rate and wall-time changes across the Lean 4 evaluations."""
    comps = {(r["study"], r["group"], r["before"]): r for r in load("comparisons")}
    rows = [
        ("Pi workspace: 12 challenge theorems", "subset of 37; vs native Pi (bash/edit)", comps["pi_lean_12", "lean_challenge_12", "native_pi"]),
        ("RL gym: 11 dev theorems", "3 dev suites; vs raw compiler", comps["rl_gym", "lean_dev", "raw"]),
        ("RL gym: 11 dev theorems", "3 dev suites; vs cold-subprocess harness", comps["rl_gym", "lean_dev", "cold_harness"]),
        ("RL gym: 37 challenge theorems", "Topology by Example; vs raw compiler", comps["rl_gym", "lean_challenge", "raw"]),
        ("RL gym: 37 challenge theorems", "Topology by Example; vs cold-subprocess harness", comps["rl_gym", "lean_challenge", "cold_harness"]),
        ("RL gym: all 48 Lean theorems", "vs raw compiler", comps["rl_gym", "lean_all", "raw"]),
        ("RL gym: all 48 Lean theorems", "vs cold-subprocess harness", comps["rl_gym", "lean_all", "cold_harness"]),
    ]

    fig, ax = panel(485, width=1225)
    text(ax, 14, 24, "Lean 4 comparison (GPT-6 Luna)", 11.5, bold=True)
    text(ax, 430, 24, "Solved", 11.0, side="center", bold=True)
    text(ax, 540, 24, "Wins / losses", 11.0, side="center", bold=True)
    text(ax, 735, 18, "Pass rate change (pp)", 11.0, side="center", bold=True, color=TEAL)
    text(ax, 1050, 18, "Wall time saved (%)", 11.0, side="center", bold=True, color=BLUE)

    g_lo, g_hi = -10.0, 45.0
    w_lo, w_hi = -150.0, 60.0

    def gx(v: float) -> float:
        return 620 + 185 * (v - g_lo) / (g_hi - g_lo)

    def wx(v: float) -> float:
        return 910 + 205 * (v - w_lo) / (w_hi - w_lo)

    for v in (0, 20, 40):
        text(ax, gx(v), 46, signed(v, 0), 9.5, side="center", color=MUTED)
        ax.plot([gx(v)] * 2, [58, 464], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)
    for v in (-100, 0, 50):
        text(ax, wx(v), 46, signed(v, 0), 9.5, side="center", color=MUTED)
        ax.plot([wx(v)] * 2, [58, 464], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)

    for i, (label, sub, r) in enumerate(rows):
        y = 84 + i * 56
        if i in (0, 5, 6):
            ax.add_patch(Rectangle((0, y - 24), 1225, 48, fc=CREAM, ec="none", zorder=-1))
        text(ax, 14, y - 7, label, 10.6, bold=(i in (0, 5, 6)))
        text(ax, 14, y + 11, sub, 9.5, color=MUTED)
        text(ax, 430, y, f"{r['before_passed']} → {r['after_passed']} / {r['n']}", 10.4, side="center", bold=True)
        text(ax, 540, y, f"+{r['after_only']} / −{r['before_only']}", 10.4, side="center",
             color=TEAL if int(r["after_only"]) > 0 else MUTED, bold=True)

        gp = float(r["gain_pp"])
        glo, ghi = float(r["gain_pp_lo"]), float(r["gain_pp_hi"])
        ax.plot([gx(glo), gx(ghi)], [y, y], lw=2.3, color=TEAL, solid_capstyle="round")
        ax.scatter([gx(gp)], [y], s=42, color=TEAL, zorder=3)
        text(ax, 870, y, signed(gp, 1), 10.2, side="right", color=TEAL, bold=True)

        wp = float(r["wall_saved_pct"])
        wlo, whi = max(w_lo, float(r["wall_saved_pct_lo"])), min(w_hi, float(r["wall_saved_pct_hi"]))
        ax.plot([wx(wlo), wx(whi)], [y, y], lw=2.3, color=BLUE, solid_capstyle="round")
        ax.scatter([wx(wp)], [y], s=42, color=BLUE, zorder=3)
        text(ax, 1211, y, signed(wp, 1) + "%", 10.2, side="right", color=BLUE, bold=True)

    save(fig, "fig1_lean_outcomes", "Lean 4 solve-rate and wall-time changes with warm LSP and 95% family intervals")


def fig2_latency_mechanisms() -> None:
    """Median and p90 per-call Lean tool latencies and observed mechanism counts."""
    lat = {(r["study"], r["arm"], r["tool"]): r for r in load("tool_latencies")}
    spec = [
        ("RL challenge: prove (raw, cold)", ("rl_lean_challenge", "raw", "prove"), MUTED),
        ("RL challenge: prove (cold harness)", ("rl_lean_challenge", "cold_harness", "prove"), MUTED),
        ("RL challenge: goals (cold harness)", ("rl_lean_challenge", "cold_harness", "goals"), MUTED),
        ("RL challenge: lookup (cold harness)", ("rl_lean_challenge", "cold_harness", "lookup"), MUTED),
        ("RL challenge: lookup (raw)", ("rl_lean_challenge", "raw", "lookup"), MUTED),
        ("RL challenge: prove (warm LSP)", ("rl_lean_challenge", "warm_lsp", "prove"), TEAL),
        ("RL challenge: check (warm LSP)", ("rl_lean_challenge", "warm_lsp", "check"), TEAL),
        ("RL challenge: lookup (warm LSP)", ("rl_lean_challenge", "warm_lsp", "lookup"), TEAL),
        ("RL challenge: goals (warm LSP)", ("rl_lean_challenge", "warm_lsp", "goals"), TEAL),
        ("Pi workspace: bash (native Pi)", ("pi_lean_12", "native_pi", "bash"), BLUE),
        ("Pi workspace: lean_check (warm LSP)", ("pi_lean_12", "pi_lsp", "lean_check"), TEAL),
        ("Pi workspace: lean_search (warm LSP)", ("pi_lean_12", "pi_lsp", "lean_search"), AMBER),
        ("Pi workspace: lean_try (warm LSP)", ("pi_lean_12", "pi_lsp", "lean_try"), AMBER),
    ]

    fig, ax = panel(472, width=1240)
    text(ax, 14, 22, "Median Lean tool latency (ms)", 11.4, bold=True)
    text(ax, 704, 22, "p90", 10.4, side="right", bold=True, color=MUTED)
    text(ax, 760, 22, "Calls", 10.4, side="right", bold=True, color=MUTED)
    text(ax, 790, 22, "Observed tool and mechanism counts", 11.4, bold=True)

    x0, x1 = 342.0, 540.0
    max_ms = 2200.0
    for tick in (0, 500, 1000, 1500, 2000):
        tx = x0 + (x1 - x0) * tick / max_ms
        ax.plot([tx, tx], [44, 442], color=RULE, lw=0.85, zorder=0)
        text(ax, tx, 456, str(tick), 9.2, side="center", color=MUTED)

    for i, (label, key, color) in enumerate(spec):
        row = lat[key]
        ms = float(row["median_ms"])
        p90 = float(row["p90_ms"])
        calls = int(row["calls"])
        y = 62 + i * 30
        highlight = color in (TEAL, AMBER)
        text(ax, 14, y, label, 9.7, bold=highlight)
        w = max(2.0, (x1 - x0) * ms / max_ms)
        ax.add_patch(Rectangle((x0, y - 9), w, 18, fc=color, ec="none", alpha=0.88))
        text(ax, x0 + w + 6, y, fmt_ms(ms), 9.2, bold=highlight, color=color)
        text(ax, 704, y, fmt_ms(p90), 9.2, side="right", color=MUTED)
        text(ax, 760, y, str(calls), 9.4, side="right", color=MUTED)

    pi_rows = load("pi_lean_tasks")
    rl_rows = load("rl_episodes")
    pi_lsp = [r for r in pi_rows if r["arm"] == "pi_lsp"]
    pi_nat = [r for r in pi_rows if r["arm"] == "native_pi"]
    rl_chal_raw = [r for r in rl_rows if r["domain"] == "lean" and r["split"] == "challenge" and r["arm"] == "raw"]
    rl_chal_cold = [r for r in rl_rows if r["domain"] == "lean" and r["split"] == "challenge" and r["arm"] == "cold_harness"]
    rl_chal_lsp = [r for r in rl_rows if r["domain"] == "lean" and r["split"] == "challenge" and r["arm"] == "warm_lsp"]
    rl_code_chal = [r for r in rl_rows if r["domain"] == "code" and r["split"] == "challenge" and r["arm"] == "warm_lsp"]
    rl_code_dev = [r for r in rl_rows if r["domain"] == "code" and r["split"] == "dev" and r["arm"] == "warm_lsp"]
    py_ts_chal = [r for r in rl_code_chal if r["language"] in ("python", "typescript")]
    py_ts_dev = [r for r in rl_code_dev if r["language"] in ("python", "typescript")]

    pi_edit_nat = lat["pi_lean_12", "native_pi", "edit"]
    pi_edit_lsp = lat["pi_lean_12", "pi_lsp", "edit"]

    cards = [
        ("Pi Lean (12 challenge theorems)", [
            f"Bash calls: {sum(int(r['bash_calls']) for r in pi_nat)} → {sum(int(r['bash_calls']) for r in pi_lsp)} (errors: {sum(int(r['bash_errors']) for r in pi_nat)} → {sum(int(r['bash_errors']) for r in pi_lsp)})",
            f"Edit calls: {pi_edit_nat['calls']} → {pi_edit_lsp['calls']} (errors: {pi_edit_nat['errors']} → {pi_edit_lsp['errors']})",
            f"LSP tool errors: {sum(int(r['lsp_errors']) for r in pi_lsp)} / {sum(int(r['lsp_calls']) for r in pi_lsp)} calls",
            f"Did-you-mean hits: {sum(int(r['did_you_mean']) for r in pi_lsp)} across {sum(int(r['did_you_mean']) > 0 for r in pi_lsp)}/12 tasks",
        ], TEAL),
        ("RL Lean challenge (37 theorems)", [
            f"Did-you-mean hits: {sum(int(r['did_you_mean']) for r in rl_chal_lsp)} across {sum(int(r['did_you_mean']) > 0 for r in rl_chal_lsp)}/37 tasks",
            f"Hints: {sum(int(r['hints']) for r in rl_chal_lsp)} on {sum(int(r['hints']) > 0 for r in rl_chal_lsp)}/37 (raw {sum(int(r['hints']) for r in rl_chal_raw)}, cold {sum(int(r['hints']) for r in rl_chal_cold)})",
            f"Partial-proof check: {sum(int(r['check_calls']) for r in rl_chal_lsp)} calls on {sum(int(r['check_calls']) > 0 for r in rl_chal_lsp)}/37",
            f"Tool errors: {sum(int(r['errors']) for r in rl_chal_lsp)} / {sum(int(r['calls']) for r in rl_chal_lsp)} (raw {sum(int(r['errors']) for r in rl_chal_raw)}/{sum(int(r['calls']) for r in rl_chal_raw)}, cold {sum(int(r['errors']) for r in rl_chal_cold)}/{sum(int(r['calls']) for r in rl_chal_cold)})",
        ], BLUE),
        ("RL Code challenge (36 Py/TS/Rust)", [
            f"type_at calls (Py/TS): {sum(int(r['type_at_calls']) for r in py_ts_chal)} / {sum(int(r['calls']) for r in py_ts_chal)} (dev: {sum(int(r['type_at_calls']) for r in py_ts_dev)} / {sum(int(r['calls']) for r in py_ts_dev)})",
            f"Static diagnostics fired: {sum(int(r['lsp_diag_hits']) for r in rl_code_chal)} across 36 tasks",
            f"Tool errors: {sum(int(r['errors']) for r in rl_code_chal)} / {sum(int(r['calls']) for r in rl_code_chal)} calls",
            "All 4 matched misses had 0 static diagnostics",
        ], AMBER),
    ]

    cy = 48
    for title, bullets, accent in cards:
        ax.add_patch(Rectangle((790, cy), 436, 120, fc=CREAM, ec="none"))
        ax.add_patch(Rectangle((790, cy), 4, 120, fc=accent, ec="none"))
        text(ax, 804, cy + 18, title, 10.2, bold=True, color=accent)
        for j, b in enumerate(bullets):
            text(ax, 804, cy + 43 + j * 21, b, 9.3, color=INK)
        cy += 136

    save(fig, "fig2_latency_mechanisms", "Median and p90 Lean tool latencies and observed tool mechanism counts")


def fig3_code_comparison() -> None:
    """Single-file Python, TypeScript, and Rust challenge results isolating static checks from rewrite."""
    eps = [r for r in load("rl_episodes") if r["domain"] == "code" and r["split"] == "challenge"]
    langs = [("python", "Python (ty server)"), ("typescript", "TypeScript (tsserver)"), ("rust", "Rust (rustc metadata)")]
    arms = [("raw", "Raw editor", MUTED), ("cold_harness", "Rewrite only", BLUE), ("warm_lsp", "Rewrite + checker", TEAL)]

    fig, ax = panel(310, width=1100)
    text(ax, 14, 22, "Language & static checker", 11.5, bold=True)
    text(ax, 405, 22, "Passed (out of 12 migrations)", 11.2, side="center", bold=True)
    text(ax, 825, 22, "Output tokens (thousands)", 11.2, side="center", bold=True)

    lx = 580
    for _, label, color in arms:
        ax.add_patch(Rectangle((lx, 282), 14, 12, fc=color, ec="none"))
        text(ax, lx + 20, 288, label, 9.8, color=INK)
        lx += 160

    px0, px1 = 245.0, 560.0
    ox0, ox1 = 640.0, 1020.0
    for tick in (0, 6, 12):
        x = px0 + (px1 - px0) * tick / 12.0
        ax.plot([x, x], [46, 255], color=RULE, lw=0.85, zorder=0)
        text(ax, x, 267, str(tick), 9.5, side="center", color=MUTED)
    for tick in (0, 6, 12, 18):
        x = ox0 + (ox1 - ox0) * tick / 18.0
        ax.plot([x, x], [46, 255], color=RULE, lw=0.85, zorder=0)
        text(ax, x, 267, f"{tick}k", 9.5, side="center", color=MUTED)

    for li, (lang, heading) in enumerate(langs):
        base_y = 68 + li * 68
        text(ax, 14, base_y + 18, heading, 10.6, bold=True)
        for ai, (arm, _, color) in enumerate(arms):
            y = base_y + ai * 18
            sub = [r for r in eps if r["language"] == lang and r["arm"] == arm]
            passed = sum(int(r["verified"]) for r in sub)
            out_k = sum(int(r["output_tokens"]) for r in sub) / 1000.0
            pw = (px1 - px0) * passed / 12.0
            ow = (ox1 - ox0) * out_k / 18.0
            ax.add_patch(Rectangle((px0, y - 6.5), pw, 13, fc=color, ec="none", alpha=0.88))
            text(ax, px0 + pw + 7, y, f"{passed}/12", 9.4, color=color, bold=(arm == "warm_lsp"))
            ax.add_patch(Rectangle((ox0, y - 6.5), ow, 13, fc=color, ec="none", alpha=0.88))
            text(ax, ox0 + ow + 7, y, f"{out_k:.1f}k", 9.4, color=color, bold=(arm == "warm_lsp"))

    save(fig, "fig3_code_comparison", "Python, TypeScript, and Rust challenge migrations by arm")


if __name__ == "__main__":
    fig1_lean_outcomes()
    fig2_latency_mechanisms()
    fig3_code_comparison()
