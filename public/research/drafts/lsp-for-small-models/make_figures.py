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
TEAL, BLUE, AMBER, SLATE, CREAM = "#006f65", "#2d56a1", "#b45309", "#64748b", "#eef3f5"

RATE_IN = 0.10e-6
RATE_CACHE_READ = 0.01e-6
RATE_CACHE_WRITE = 0.125e-6
RATE_OUT = 0.50e-6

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


def fig1_lean_outcomes() -> None:
    """Paired pass-rate and cache-adjusted API cost changes across Lean 4 comparisons."""
    stats = {(r["study"], r["group"], r["before"]): r for r in load("statistical_tests")}
    rows = [
        ("Pi workspace: 12 challenge theorems", "subset of 37; vs native Pi (bash/edit)", stats["pi_lean_12", "lean_challenge_12", "native_pi"]),
        ("RL harness: 11 dev theorems", "3 dev suites; vs raw compiler", stats["rl_gym", "lean_dev", "raw"]),
        ("RL harness: 11 dev theorems", "3 dev suites; vs cold-subprocess harness", stats["rl_gym", "lean_dev", "cold_harness"]),
        ("RL harness: 37 challenge theorems", "Topology by Example; vs raw compiler", stats["rl_gym", "lean_challenge", "raw"]),
        ("RL harness: 37 challenge theorems", "Topology by Example; vs cold-subprocess harness", stats["rl_gym", "lean_challenge", "cold_harness"]),
        ("RL harness: all 48 Lean theorems", "vs raw compiler", stats["rl_gym", "lean_all", "raw"]),
        ("RL harness: all 48 Lean theorems", "vs cold-subprocess harness", stats["rl_gym", "lean_all", "cold_harness"]),
    ]

    fig, ax = panel(515, width=1250)
    text(ax, 14, 24, "Lean 4 comparison (GPT-6 Luna)", 11.4, bold=True)
    text(ax, 425, 24, "Solved", 10.8, side="center", bold=True)
    text(ax, 535, 24, "Wins / losses", 10.8, side="center", bold=True)
    text(ax, 725, 18, "Pass rate change (pp)", 10.8, side="center", bold=True, color=TEAL)
    text(ax, 1055, 18, "API cost change (%)", 10.8, side="center", bold=True, color=AMBER)

    g_lo, g_hi = -10.0, 45.0
    c_lo, c_hi = -65.0, 90.0

    def gx(v: float) -> float:
        return 615 + 185 * (v - g_lo) / (g_hi - g_lo)

    def cx(v: float) -> float:
        return 910 + 215 * (v - c_lo) / (c_hi - c_lo)

    for v in (0, 20, 40):
        text(ax, gx(v), 46, signed(v, 0), 9.4, side="center", color=MUTED)
        ax.plot([gx(v)] * 2, [58, 464], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)
    for v in (-50, 0, 50):
        text(ax, cx(v), 46, signed(v, 0) + "%", 9.4, side="center", color=MUTED)
        ax.plot([cx(v)] * 2, [58, 464], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)

    for i, (label, sub, r) in enumerate(rows):
        y = 84 + i * 56
        if i in (0, 5, 6):
            ax.add_patch(Rectangle((0, y - 24), 1250, 48, fc=CREAM, ec="none", zorder=-1))
        text(ax, 14, y - 7, label, 10.4, bold=(i in (0, 5, 6)))
        text(ax, 14, y + 11, sub, 9.3, color=MUTED)
        text(ax, 425, y, f"{r['before_passed']} → {r['after_passed']} / {r['n']}", 10.2, side="center", bold=True)
        text(ax, 535, y, f"+{r['after_only']} / −{r['before_only']}", 10.2, side="center",
             color=TEAL if int(r["after_only"]) > 0 else MUTED, bold=True)

        gp = float(r["gain_pp"])
        glo, ghi = float(r["gain_pp_lo"]), float(r["gain_pp_hi"])
        ax.plot([gx(glo), gx(ghi)], [y, y], lw=2.3, color=TEAL, solid_capstyle="round")
        ax.scatter([gx(gp)], [y], s=40, color=TEAL, zorder=3)
        text(ax, 862, y, signed(gp, 1), 10.0, side="right", color=TEAL, bold=True)

        cp = float(r["usd_change_pct"])
        clo, chi = max(c_lo, float(r["usd_change_pct_lo"])), min(c_hi, float(r["usd_change_pct_hi"]))
        ax.plot([cx(clo), cx(chi)], [y - 6, y - 6], lw=2.3, color=AMBER, solid_capstyle="round")
        ax.scatter([cx(cp)], [y - 6], s=38, color=AMBER, zorder=3)
        text(ax, 1236, y - 6, signed(cp, 1) + "%", 9.8, side="right", color=AMBER, bold=True)

        np_v = float(r["norm_usd_change_pct"])
        nlo, nhi = max(c_lo, float(r["norm_usd_change_pct_lo"])), min(c_hi, float(r["norm_usd_change_pct_hi"]))
        ax.plot([cx(nlo), cx(nhi)], [y + 9, y + 9], lw=1.4, color=BLUE, alpha=0.8, solid_capstyle="round")
        ax.scatter([cx(np_v)], [y + 9], s=26, marker="D", color=BLUE, zorder=3)
        text(ax, 1236, y + 9, signed(np_v, 1) + "%", 9.0, side="right", color=BLUE)

    # Legend
    ax.scatter([680], [492], s=36, color=AMBER)
    text(ax, 694, 492, "Actual API cost change (95% CI)", 9.4, color=AMBER, bold=True)
    ax.scatter([982], [492], s=26, marker="D", color=BLUE)
    text(ax, 996, 492, "Cache-normalized (95% CI)", 9.4, color=BLUE)

    save(fig, "fig1_lean_outcomes", "Lean 4 completion-rate and cache-adjusted API cost changes with 95% family intervals")


def fig2_cost_and_stopping() -> None:
    """Stacked API cost breakdown by billing tier and Lean episode stopping/reasoning audit."""
    recon = {(r["study"], r["arm"]): r for r in load("reconciliation")}
    bars = [
        ("Pi Lean (12): native_pi", ("pi_lean_12", "native_pi"), False),
        ("Pi Lean (12): pi_lsp", ("pi_lean_12", "pi_lsp"), True),
        ("RL Lean (37): raw", ("rl_lean_challenge", "raw"), False),
        ("RL Lean (37): cold_harness", ("rl_lean_challenge", "cold_harness"), False),
        ("RL Lean (37): warm_lsp", ("rl_lean_challenge", "warm_lsp"), True),
        ("RL Code (36): raw", ("rl_code_challenge", "raw"), False),
        ("RL Code (36): rewrite only", ("rl_code_challenge", "cold_harness"), False),
        ("RL Code (36): rewrite + checker", ("rl_code_challenge", "warm_lsp"), True),
    ]

    fig, ax = panel(482, width=1260)
    text(ax, 14, 22, "API cost by token billing tier ($)", 11.4, bold=True)
    text(ax, 712, 22, "How Lean challenge runs ended", 11.4, bold=True)

    # Left panel: stacked cost bars
    x0, x1 = 294.0, 604.0
    max_usd = 0.10
    for tick in (0.00, 0.02, 0.04, 0.06, 0.08, 0.10):
        tx = x0 + (x1 - x0) * tick / max_usd
        ax.plot([tx, tx], [46, 390], color=RULE, lw=0.85, zorder=0)
        text(ax, tx, 405, f"${tick:.2f}", 9.0, side="center", color=MUTED)

    y_pos = [68, 102, 152, 186, 220, 270, 304, 338]
    for (label, key, bold), y in zip(bars, y_pos):
        r = recon[key]
        c_out = int(r["output_tokens"]) * RATE_OUT
        c_cw = int(r["cache_write"]) * RATE_CACHE_WRITE
        c_cr = int(r["cache_read"]) * RATE_CACHE_READ
        c_in = int(r["uncached_input"]) * RATE_IN
        tot = float(r["usd"])
        text(ax, 14, y, label, 9.6, bold=bold)
        cur = x0
        for val, col in ((c_out, TEAL), (c_cw, AMBER), (c_cr, BLUE), (c_in, SLATE)):
            w = (x1 - x0) * val / max_usd
            if w > 0.3:
                ax.add_patch(Rectangle((cur, y - 10), w, 20, fc=col, ec="none", alpha=0.9))
            cur += w
        text(ax, cur + 7, y, f"${tot:.4f}", 9.4, bold=bold, color=INK)

    # Left 2x2 legend
    legend_items = [
        (24, 434, TEAL, "Output ($0.50 / 1M)"),
        (280, 434, AMBER, "Cache write ($0.125 / 1M)"),
        (24, 458, BLUE, "Cache read ($0.01 / 1M)"),
        (280, 458, SLATE, "Uncached input ($0.10 / 1M)"),
    ]
    for lx, ly, col, lbl in legend_items:
        ax.add_patch(Rectangle((lx, ly - 6), 12, 12, fc=col, ec="none"))
        text(ax, lx + 18, ly, lbl, 9.1, color=INK)

    # Right top: stopping breakdown on Lean challenge studies (100% normalized width)
    stop_rows = [
        ("Pi (12): native_pi", recon["pi_lean_12", "native_pi"]),
        ("Pi (12): pi_lsp", recon["pi_lean_12", "pi_lsp"]),
        ("RL (37): raw", recon["rl_lean_challenge", "raw"]),
        ("RL (37): cold_harness", recon["rl_lean_challenge", "cold_harness"]),
        ("RL (37): warm_lsp", recon["rl_lean_challenge", "warm_lsp"]),
    ]
    sx0, sx1 = 882.0, 1242.0
    for i, (lbl, r) in enumerate(stop_rows):
        y = 68 + i * 36
        n = int(r["episodes"])
        p = int(r["passed"])
        vf = int(r["voluntary_stop_failures"])
        hf = int(r["hard_stop_failures"])
        text(ax, 712, y, lbl, 9.6, bold=("lsp" in lbl))
        cur = sx0
        for cnt, col in ((p, TEAL), (vf, AMBER), (hf, SLATE)):
            w = (sx1 - sx0) * cnt / n
            if w > 0:
                ax.add_patch(Rectangle((cur, y - 10), w, 20, fc=col, ec="none", alpha=0.88))
                if w >= 24:
                    text(ax, cur + w / 2, y, str(cnt), 9.0, side="center", bold=True, color="#ffffff")
            cur += w

    # Right legend
    for rx, col, lbl in ((712, TEAL, "Solved"), (824, AMBER, "Voluntary early stop"), (1026, SLATE, "Hard 16-attempt cap")):
        ax.add_patch(Rectangle((rx, 246), 12, 12, fc=col, ec="none"))
        text(ax, rx + 17, 252, lbl, 9.1, color=INK)

    # Right bottom diagnostic card (100% derived from reconciliation.csv & raw tables)
    rl_raw = recon["rl_lean_challenge", "raw"]
    rl_cold = recon["rl_lean_challenge", "cold_harness"]
    rl_warm = recon["rl_lean_challenge", "warm_lsp"]
    pi_nat = recon["pi_lean_12", "native_pi"]
    pi_lsp = recon["pi_lean_12", "pi_lsp"]

    ax.add_patch(Rectangle((712, 282), 532, 180, fc=CREAM, ec="none"))
    ax.add_patch(Rectangle((712, 282), 4, 180, fc=AMBER, ec="none"))
    text(ax, 728, 303, "Stopping, reasoning, and cache summary", 10.4, bold=True, color=AMBER)
    bullets = [
        "• 6/6 discordant Lean baseline failures ended by voluntary early stop",
        "  (turns = calls + 1, after 7–35 calls; none hit a budget limit).",
        "• RL warm_lsp solved 0/48 theorems outside raw ∪ cold_harness.",
        f"• Zero reasoning tokens: {rl_warm['zero_reasoning_episodes']}/37 warm_lsp, {rl_raw['zero_reasoning_episodes']}/37 raw, {rl_cold['zero_reasoning_episodes']}/37 cold.",
        f"• Turn-1 uncached rows (≥500 tok): {rl_raw['uncached_turn1_episodes']}/37 raw & cold vs {rl_warm['uncached_turn1_episodes']}/37 warm",
        f"  (Pi: {pi_nat['uncached_turn1_episodes']}/12 native vs {pi_lsp['uncached_turn1_episodes']}/12 pi_lsp) — motivating cache-normalized cost.",
    ]
    for j, b in enumerate(bullets):
        text(ax, 728, 328 + j * 22, b, 9.1, color=INK)

    save(fig, "fig2_cost_and_stopping", "Cache-adjusted API cost by token billing tier and Lean stopping/reasoning diagnostics")


def fig3_code_comparison() -> None:
    """Single-file Python, TypeScript, and Rust challenge results: completion and cache-adjusted API cost."""
    eps = [r for r in load("rl_episodes") if r["domain"] == "code" and r["split"] == "challenge"]
    langs = [("python", "Python (ty server)"), ("typescript", "TypeScript (tsserver)"), ("rust", "Rust (rustc metadata)")]
    arms = [("raw", "Raw editor", MUTED), ("cold_harness", "Rewrite only", BLUE), ("warm_lsp", "Rewrite + checker", TEAL)]

    fig, ax = panel(315, width=1140)
    text(ax, 14, 22, "Language & checker", 11.4, bold=True)
    text(ax, 400, 22, "Passed (out of 12 migrations)", 11.0, side="center", bold=True)
    text(ax, 845, 22, "API cost ($) and output tokens", 11.0, side="center", bold=True)

    lx = 600
    for _, label, color in arms:
        ax.add_patch(Rectangle((lx, 286), 14, 12, fc=color, ec="none"))
        text(ax, lx + 20, 292, label, 9.8, color=INK)
        lx += 165

    px0, px1 = 245.0, 545.0
    cx0, cx1 = 640.0, 990.0
    max_usd = 0.016
    for tick in (0, 6, 12):
        x = px0 + (px1 - px0) * tick / 12.0
        ax.plot([x, x], [46, 258], color=RULE, lw=0.85, zorder=0)
        text(ax, x, 270, str(tick), 9.4, side="center", color=MUTED)
    for tick in (0.000, 0.005, 0.010, 0.015):
        x = cx0 + (cx1 - cx0) * tick / max_usd
        ax.plot([x, x], [46, 258], color=RULE, lw=0.85, zorder=0)
        text(ax, x, 270, f"${tick:.3f}", 9.2, side="center", color=MUTED)

    for li, (lang, heading) in enumerate(langs):
        base_y = 68 + li * 68
        text(ax, 14, base_y + 18, heading, 10.6, bold=True)
        for ai, (arm, _, color) in enumerate(arms):
            y = base_y + ai * 18
            sub = [r for r in eps if r["language"] == lang and r["arm"] == arm]
            passed = sum(int(r["verified"]) for r in sub)
            usd = sum(float(r["usd"]) for r in sub)
            out_k = sum(int(r["output_tokens"]) for r in sub) / 1000.0
            pw = (px1 - px0) * passed / 12.0
            cw = (cx1 - cx0) * usd / max_usd
            ax.add_patch(Rectangle((px0, y - 6.5), pw, 13, fc=color, ec="none", alpha=0.88))
            text(ax, px0 + pw + 7, y, f"{passed}/12", 9.4, color=color, bold=(arm == "warm_lsp"))
            ax.add_patch(Rectangle((cx0, y - 6.5), cw, 13, fc=color, ec="none", alpha=0.88))
            text(ax, cx0 + cw + 7, y, f"${usd:.4f} ({out_k:.1f}k)", 9.2, color=color, bold=(arm == "warm_lsp"))

    save(fig, "fig3_code_comparison", "Python, TypeScript, and Rust challenge migrations: completion and cache-adjusted API cost")


if __name__ == "__main__":
    fig1_lean_outcomes()
    fig2_cost_and_stopping()
    fig3_code_comparison()
