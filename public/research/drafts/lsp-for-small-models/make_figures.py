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
ROSE = "#9f1239"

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


def panel(height: float, width: float = 1260.0):
    fig = plt.figure(figsize=(11.4, 11.4 * height / width))
    ax = fig.add_axes([0, 0, 1, 1], xlim=(0, width), ylim=(height, 0))
    ax.axis("off")
    return fig, ax


def text(ax, x: float, y: float, value: str, size: float = 10.5, *, side: str = "left", bold: bool = False, color: str = INK):
    ax.text(x, y, value, fontsize=size, color=color, ha=side, va="center", fontweight="bold" if bold else "normal")


def save(fig, name: str, title: str) -> None:
    fig.savefig(FIGS / f"{name}.svg", metadata={"Title": title, "Date": None})
    fig.savefig(FIGS / f"{name}.pdf", metadata={"Title": title, "CreationDate": None, "ModDate": None})
    plt.close(fig)


def signed(val: float, digits: int = 1) -> str:
    if abs(val) < 1e-9:
        return "0"
    return f"{val:+.{digits}f}".replace("-", "−")


def fig1_lean_outcomes() -> None:
    """Paired Lean 4 pass-rate and API cost changes across low and xhigh (R=3) reasoning levels."""
    low = {(r["study"], r["group"], r["before"], r["after"]): r for r in load("statistical_tests")}
    xh = {(r["study"], r["group"], r["before"], r["after"]): r for r in load("xhigh_statistical_tests")}

    sections = [
        ("Low reasoning (R = 1, single seed — baseline)", [
            ("Pi workspace (12): native → pi_lsp", "both search /mathlib", low["pi_lean_12", "lean_challenge_12", "native_pi", "warm_lsp" if ("pi_lean_12", "lean_challenge_12", "native_pi", "warm_lsp") in low else "pi_lsp"], False),
            ("RL challenge (37): cold_harness → warm_lsp", "both have lookup + goals", low["rl_gym", "lean_challenge", "cold_harness", "warm_lsp"], False),
        ]),
        ("xhigh reasoning (R = 3, balanced arm order — main + ablations)", [
            ("Pi workspace (36): native → pi_lsp", "replaces bash/rg with lean_search/check", xh["pi_lean_12_xhigh", "lean_challenge_12_r3", "native_pi", "pi_lsp"], True),
            ("Pi workspace (36): pi_lsp → pi_lsp_v2", "auto-check on edit + IDF search", xh["pi_lean_12_xhigh", "lean_challenge_12_r3", "pi_lsp", "pi_lsp_v2"], False),
            ("RL challenge (111): raw → cold_lookup", "adds v2 Mathlib search only (no LSP)", xh["rl_gym_xhigh", "lean_challenge_r3", "raw", "cold_lookup"], True),
            ("RL challenge (111): raw → lsp_v2", "adds search + warm LSP (goals/check/DYM)", xh["rl_gym_xhigh", "lean_challenge_r3", "raw", "lsp_v2"], False),
            ("RL challenge (111): cold_lookup → lsp_v2", "pure warm LSP on identical v2 search", xh["rl_gym_xhigh", "lean_challenge_r3", "cold_lookup", "lsp_v2"], True),
            ("RL challenge (111): lsp v1 → lsp_v2", "IDF + namespace retrieval fix only", xh["rl_gym_xhigh", "lean_challenge_r3", "lsp", "lsp_v2"], False),
        ]),
    ]

    fig, ax = panel(620, width=1280)
    text(ax, 14, 24, "Lean 4 paired contrast (GPT-6 Luna)", 11.4, bold=True)
    text(ax, 442, 24, "Solved", 10.6, side="center", bold=True)
    text(ax, 550, 24, "Wins / losses", 10.6, side="center", bold=True)
    text(ax, 772, 18, "Pass rate Δ (pp, 95% CI)", 10.6, side="center", bold=True, color=TEAL)
    text(ax, 1088, 18, "API cost Δ (%, 95% CI)", 10.6, side="center", bold=True, color=AMBER)

    g_lo, g_hi = -10.0, 50.0
    c_lo, c_hi = -55.0, 90.0

    def gx(v: float) -> float:
        return 650 + 185 * (v - g_lo) / (g_hi - g_lo)

    def cx(v: float) -> float:
        return 938 + 218 * (v - c_lo) / (c_hi - c_lo)

    for v in (0, 20, 40):
        text(ax, gx(v), 44, signed(v, 0), 9.2, side="center", color=MUTED)
        ax.plot([gx(v)] * 2, [56, 566], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)
    for v in (-40, 0, 40, 80):
        text(ax, cx(v), 44, signed(v, 0) + "%", 9.2, side="center", color=MUTED)
        ax.plot([cx(v)] * 2, [56, 566], color="#899ca9" if v == 0 else RULE, lw=0.9, zorder=0)

    y = 74.0
    for sec_title, items in sections:
        text(ax, 14, y, sec_title, 9.8, bold=True, color=BLUE)
        ax.plot([14, 1266], [y + 13, y + 13], color=RULE, lw=0.9)
        y += 38.0
        for label, sub, r, highlight in items:
            if highlight:
                ax.add_patch(Rectangle((0, y - 24), 1280, 48, fc=CREAM, ec="none", zorder=-1))
            text(ax, 14, y - 7, label, 10.0, bold=highlight)
            text(ax, 14, y + 10, sub, 8.9, color=MUTED)
            text(ax, 442, y, f"{r['before_passed']} → {r['after_passed']} / {r['n']}", 9.8, side="center", bold=highlight)
            a_only, b_only = int(r["after_only"]), int(r["before_only"])
            wl_col = TEAL if a_only > b_only else (ROSE if b_only > a_only else MUTED)
            text(ax, 550, y, f"+{a_only} / −{b_only}", 9.8, side="center", color=wl_col, bold=True)

            gp = float(r["gain_pp"])
            glo = max(g_lo, float(r["gain_pp_lo"]))
            ghi = min(g_hi, float(r["gain_pp_hi"]))
            ax.plot([gx(glo), gx(ghi)], [y, y], lw=2.3, color=TEAL, solid_capstyle="round")
            ax.scatter([gx(gp)], [y], s=38, color=TEAL, zorder=3)
            text(ax, 896, y, signed(gp, 1), 9.6, side="right", color=TEAL, bold=True)

            cp = float(r["usd_change_pct"])
            clo = max(c_lo, float(r["usd_change_pct_lo"]))
            chi = min(c_hi, float(r["usd_change_pct_hi"]))
            ax.plot([cx(clo), cx(chi)], [y - 6, y - 6], lw=2.2, color=AMBER, solid_capstyle="round")
            ax.scatter([cx(cp)], [y - 6], s=36, color=AMBER, zorder=3)
            text(ax, 1266, y - 6, signed(cp, 1) + "%", 9.5, side="right", color=AMBER, bold=True)

            np_v = float(r["norm_usd_change_pct"])
            nlo = max(c_lo, float(r["norm_usd_change_pct_lo"]))
            nhi = min(c_hi, float(r["norm_usd_change_pct_hi"]))
            ax.plot([cx(nlo), cx(nhi)], [y + 9, y + 9], lw=1.4, color=BLUE, alpha=0.82, solid_capstyle="round")
            ax.scatter([cx(np_v)], [y + 9], s=24, marker="D", color=BLUE, zorder=3)
            text(ax, 1266, y + 9, signed(np_v, 1) + "%", 8.8, side="right", color=BLUE)
            y += 55.0
        y += 14.0

    # Legend
    ax.scatter([650], [594], s=34, color=TEAL)
    text(ax, 664, 594, "Pass rate Δ (pp)", 9.2, color=TEAL, bold=True)
    ax.scatter([825], [594], s=34, color=AMBER)
    text(ax, 839, 594, "Actual API cost Δ (%)", 9.2, color=AMBER, bold=True)
    ax.scatter([1030], [594], s=24, marker="D", color=BLUE)
    text(ax, 1044, 594, "Cache-normalized cost Δ (%)", 9.2, color=BLUE)

    save(fig, "fig1_lean_outcomes", "Lean 4 completion-rate and cache-adjusted API cost changes at low and xhigh reasoning")


def fig2_cost_and_stopping() -> None:
    """Four-arm RL challenge ablation and three-arm Pi workspace breakdown at xhigh (R=3)."""
    xh = {(r["study"], r["arm"]): r for r in load("xhigh_reconciliation")}
    low = {(r["study"], r["arm"]): r for r in load("reconciliation")}

    fig, ax = panel(518, width=1360)
    text(ax, 14, 22, "RL Lean challenge (xhigh, R = 3, n = 111 / arm)", 11.2, bold=True)
    text(ax, 748, 22, "Pi workspace (xhigh, R = 3, n = 36 / arm)", 11.2, bold=True)

    # Left top: Pass rate bars for the 4 RL challenge arms
    rl_arms = [
        ("raw (prove only)", "raw", SLATE, False),
        ("cold_lookup (v2 search)", "cold_lookup", BLUE, True),
        ("lsp v1 (warm LSP)", "lsp", AMBER, False),
        ("lsp_v2 (warm + v2)", "lsp_v2", TEAL, True),
    ]
    px0, px1 = 236.0, 546.0
    text(ax, px0, 50, "Verified completion (out of 111 episodes)", 9.4, color=MUTED, bold=True)
    for tick in (0, 25, 50, 75, 100):
        tx = px0 + (px1 - px0) * tick / 100.0
        ax.plot([tx, tx], [64, 204], color=RULE, lw=0.85, zorder=0)
        text(ax, tx, 217, f"{tick}%", 8.8, side="center", color=MUTED)

    for i, (label, arm, col, bold) in enumerate(rl_arms):
        y = 82 + i * 33
        r = xh["rl_lean_challenge", arm]
        pct = float(r["pass_rate_pct"])
        w = (px1 - px0) * pct / 100.0
        text(ax, 14, y, label, 9.6, bold=bold)
        ax.add_patch(Rectangle((px0, y - 9.5), w, 19, fc=col, ec="none", alpha=0.88))
        text(ax, px0 + w + 8, y, f"{r['passed']}/111 ({pct:.1f}%)", 9.2, bold=bold, color=col)

    # Left bottom: Stacked API cost by billing tier for the 4 RL challenge arms
    cx0, cx1 = 236.0, 546.0
    max_rl_usd = 0.90
    text(ax, cx0, 250, "Total API cost by billing tier ($, 111 episodes)", 9.4, color=MUTED, bold=True)
    for tick in (0.0, 0.2, 0.4, 0.6, 0.8):
        tx = cx0 + (cx1 - cx0) * tick / max_rl_usd
        ax.plot([tx, tx], [264, 404], color=RULE, lw=0.85, zorder=0)
        text(ax, tx, 417, f"${tick:.2f}", 8.8, side="center", color=MUTED)

    for i, (label, arm, _col, bold) in enumerate(rl_arms):
        y = 282 + i * 33
        r = xh["rl_lean_challenge", arm]
        c_out = int(r["output_tokens"]) * RATE_OUT
        c_in = int(r["uncached_input"]) * RATE_IN
        c_cr = int(r["cache_read"]) * RATE_CACHE_READ
        tot = float(r["usd"])
        text(ax, 14, y, label, 9.6, bold=bold)
        cur = cx0
        for val, col in ((c_out, TEAL), (c_in, SLATE), (c_cr, BLUE)):
            w = (cx1 - cx0) * val / max_rl_usd
            if w > 0.3:
                ax.add_patch(Rectangle((cur, y - 9.5), w, 19, fc=col, ec="none", alpha=0.9))
            cur += w
        tot_m = int(r["total_tokens"]) / 1e6
        text(ax, cur + 8, y, f"${tot:.4f} ({tot_m:.1f}M)", 9.1, bold=bold, color=INK)

    # Tier legend along bottom left
    for lx, col, lbl in (
        (14, TEAL, "Output ($0.50/1M)"),
        (190, SLATE, "Uncached input ($0.10/1M)"),
        (420, BLUE, "Cache read ($0.01/1M)"),
    ):
        ax.add_patch(Rectangle((lx, 448), 12, 12, fc=col, ec="none"))
        text(ax, lx + 17, 454, lbl, 9.0, color=INK)
    text(ax, 14, 484, "Note: openai-codex OAuth runs have cache_write = 0; output tokens drive 58–74% of xhigh cost.", 8.8, color=MUTED)

    # Right top: Pi workspace xhigh API cost + total tokens (3 arms, all 36/36 solved)
    pi_arms = [
        ("native_pi (36/36)", "native_pi", False, "247 bash (46 err)"),
        ("pi_lsp (36/36)", "pi_lsp", True, "4 bash; 164 search, 98 chk"),
        ("pi_lsp_v2 (36/36)", "pi_lsp_v2", False, "43 bash; 216 search, 7 chk"),
    ]
    rx0, rx1 = 964.0, 1208.0
    max_pi_usd = 0.16
    text(ax, rx0, 50, "Total API cost ($, 36 sessions) & tokens", 9.4, color=MUTED, bold=True)
    for tick in (0.00, 0.05, 0.10, 0.15):
        tx = rx0 + (rx1 - rx0) * tick / max_pi_usd
        ax.plot([tx, tx], [64, 194], color=RULE, lw=0.85, zorder=0)
        text(ax, tx, 207, f"${tick:.2f}", 8.8, side="center", color=MUTED)

    for i, (label, arm, bold, note) in enumerate(pi_arms):
        y = 86 + i * 42
        r = xh["pi_lean_12", arm]
        c_out = int(r["output_tokens"]) * RATE_OUT
        c_in = int(r["uncached_input"]) * RATE_IN
        c_cr = int(r["cache_read"]) * RATE_CACHE_READ
        tot = float(r["usd"])
        tot_m = int(r["total_tokens"]) / 1e6
        text(ax, 748, y - 6, label, 9.6, bold=bold)
        text(ax, 748, y + 10, note, 8.6, color=MUTED)
        cur = rx0
        for val, col in ((c_out, TEAL), (c_in, SLATE), (c_cr, BLUE)):
            w = (rx1 - rx0) * val / max_pi_usd
            if w > 0.3:
                ax.add_patch(Rectangle((cur, y - 9.5), w, 19, fc=col, ec="none", alpha=0.9))
            cur += w
        text(ax, cur + 8, y, f"${tot:.4f} ({tot_m:.2f}M)", 9.0, bold=bold, color=INK)

    # Right bottom diagnostic card comparing low vs xhigh mechanisms
    ax.add_patch(Rectangle((748, 246), 598, 248, fc=CREAM, ec="none"))
    ax.add_patch(Rectangle((748, 246), 4, 248, fc=TEAL, ec="none"))
    text(ax, 766, 268, "Low vs. xhigh mechanisms & intervention takeaways", 10.2, bold=True, color=TEAL)
    low_warm = low["rl_lean_challenge", "warm_lsp"]
    bullets = [
        f"• Reasoning effort: zero-reasoning runs dropped from {low_warm['zero_reasoning_episodes']}/37 (89%)",
        "  in low RL warm_lsp to 0/618 (0%) across all xhigh runs.",
        "• Stopping behavior: voluntary early stops dropped from 6/6 discordant",
        "  low misses to 0/474 across all xhigh search/LSP runs (only 7/111 raw).",
        "• Search vs. warm LSP: cold_lookup (106/111, $0.6610) matched warm",
        "  lsp_v2 (105/111, $0.6505; −1.6% cost, p = 1.00 on completion).",
        "• Retrieval fix (lsp v1 → v2): IDF + namespace ranking cut total",
        "  tokens 11.2% (95% CI [+0.3%, +23.3%]) and API cost 5.7%.",
        "• Pi auto-check (pi_lsp → v2): cut lean_check 98→7, but 43 bash checks",
        r"  returned, leaving API cost flat (+4.2%, \$0.1077 → \$0.1122).",
    ]
    for j, b in enumerate(bullets):
        text(ax, 766, 294 + j * 19.5, b, 8.85, color=INK)

    save(fig, "fig2_cost_and_stopping", "xhigh R=3 RL challenge ablation ladder and Pi workspace cost/token breakdown")


def fig3_code_comparison() -> None:
    """Single-file Python, TypeScript, and Rust challenge results (low reasoning): completion and API cost."""
    eps = [r for r in load("rl_episodes") if r["domain"] == "code" and r["split"] == "challenge"]
    langs = [("python", "Python (ty server)"), ("typescript", "TypeScript (tsserver)"), ("rust", "Rust (rustc metadata)")]
    arms = [("raw", "Raw editor", MUTED), ("cold_harness", "Rewrite only", BLUE), ("warm_lsp", "Rewrite + checker", TEAL)]

    fig, ax = panel(315, width=1140)
    text(ax, 14, 22, "Code migrations (low)", 11.2, bold=True)
    text(ax, 400, 22, "Passed (out of 12 migrations)", 10.8, side="center", bold=True)
    text(ax, 845, 22, "API cost ($) and output tokens", 10.8, side="center", bold=True)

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
