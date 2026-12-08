"""Generate publication-grade 300 DPI PNG + SVG figures from results/summary_results.json."""

from __future__ import annotations

import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick

# Publication typography & colorblind-safe Okabe-Ito palette
plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 9.5,
    "axes.titlesize": 11,
    "axes.titleweight": "bold",
    "axes.labelsize": 9.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8.5,
    "figure.dpi": 300,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
})

PALETTE = {
    "blue": "#0072B2",
    "orange": "#D55E00",
    "teal": "#009E73",
    "purple": "#CC79A7",
    "yellow": "#E69F00",
    "sky": "#56B4E9",
    "gray": "#6C757D",
    "dark": "#222222",
    "light_gray": "#D9DEE3",
}

FIG_DIR = Path("figures")
FIG_DIR.mkdir(parents=True, exist_ok=True)


def save_fig(fig: plt.Figure, stem: str) -> None:
    fig.savefig(FIG_DIR / f"{stem}.png", dpi=300, bbox_inches="tight")
    fig.savefig(FIG_DIR / f"{stem}.svg", bbox_inches="tight")
    plt.close(fig)
    print(f"Saved figures/{stem}.png and .svg")


def fig1_mirage_deconstruction(data: dict) -> None:
    """Main result: Raw A/B vs Position-Debiased Taste Flip Rate across methods & controls."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 5.2), sharey=True)

    methods = [
        ("ridge_graft", "Closed-Form Ridge\n(Full Residual Graft)", PALETTE["blue"]),
        ("procrustes_graft", "Orthogonal Procrustes\n+ Global Scale", PALETTE["sky"]),
        ("projected_1d_dir", "Cross-Family 1D\nProjected Direction", PALETTE["purple"]),
        ("target_self_1d", "Same-Model 1D\nCeiling (Target Own)", PALETTE["teal"]),
        ("shuffled_ridge", "Control: Shuffled-\nAlignment Ridge", PALETTE["orange"]),
        ("random_norm_matched", "Control: Random\nNorm-Matched Noise", PALETTE["yellow"]),
        ("negated_graft", "Control: Negated\nSteering (-α)", PALETTE["gray"]),
    ]

    titles = {
        "qwen_to_olmo": "Qwen2.5-7B → OLMo-2-7B (L21 → L12, α = 0.60)",
        "olmo_to_qwen": "OLMo-2-7B → Qwen2.5-7B (L24 → L21, α = 0.60)",
    }

    y = np.arange(len(methods))
    h = 0.36

    for ax, dname in zip(axes, ["qwen_to_olmo", "olmo_to_qwen"]):
        dv = data["directions"][dname]
        raw_means, raw_lo, raw_hi, colors = [], [], [], []
        deb_means, deb_lo, deb_hi = [], [], []

        for mkey, _, col in methods:
            t = dv["controls"][mkey]["taste"]["disagreement_flip_rate"]
            raw_means.append(t["mean"] * 100)
            raw_lo.append((t["mean"] - t["ci_low"]) * 100)
            raw_hi.append((t["ci_high"] - t["mean"]) * 100)
            colors.append(col)

            if mkey in dv["debiased"]:
                dt = dv["debiased"][mkey]["taste"]["disagreement_flip_rate"]
                deb_means.append(dt["mean"] * 100)
                deb_lo.append((dt["mean"] - dt["ci_low"]) * 100)
                deb_hi.append((dt["ci_high"] - dt["mean"]) * 100)
            else:
                deb_means.append(np.nan)
                deb_lo.append(0.0)
                deb_hi.append(0.0)

        # Raw A/B bars
        bars1 = ax.barh(
            y - h / 2, raw_means, height=h, color=colors, alpha=0.90,
            edgecolor="white", linewidth=0.6, label="Raw (A, B) Disagreement Flip Rate"
        )
        ax.errorbar(
            raw_means, y - h / 2, xerr=[raw_lo, raw_hi],
            fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=2.5
        )

        # Debiased bars (hatched) where evaluated
        for idx in range(len(methods)):
            if not np.isnan(deb_means[idx]):
                ax.barh(
                    y[idx] + h / 2, deb_means[idx], height=h,
                    color="white", edgecolor=colors[idx], hatch="///", linewidth=1.4,
                    label="Order-Swap Debiased Flip Rate" if idx == 0 else None,
                )
                ax.errorbar(
                    [deb_means[idx]], [y[idx] + h / 2],
                    xerr=[[deb_lo[idx]], [deb_hi[idx]]],
                    fmt="none", ecolor=PALETTE["dark"], elinewidth=1.0, capsize=2.2
                )
                ax.text(
                    deb_means[idx] + deb_hi[idx] + 1.8, y[idx] + h / 2,
                    f"{deb_means[idx]:.1f}% (debiased)",
                    va="center", ha="left", fontsize=7.8, color=PALETTE["dark"], style="italic"
                )

        # Value labels for raw bars
        for idx, val in enumerate(raw_means):
            xpos = val + raw_hi[idx] + 1.8
            ax.text(
                min(xpos, 102), y[idx] - h / 2, f"{val:.1f}%",
                va="center", ha="left", fontsize=8.2, fontweight="bold", color=PALETTE["dark"]
            )

        ax.set_title(titles[dname], pad=10)
        ax.set_xlim(0, 118)
        ax.set_xlabel("Taste Disagreement Flip Rate (%)  [95% Bootstrap CI]")
        ax.grid(axis="x", linestyle="--", alpha=0.35)
        ax.invert_yaxis()

    axes[0].set_yticks(y)
    axes[0].set_yticklabels([m[1] for m in methods])
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.52, 0.96),
               ncol=2, frameon=True, facecolor="white", framealpha=0.95, fontsize=9.0)

    fig.suptitle(
        "Apparent Zero-Gradient Taste Transfer Collapses Under Order-Swap & Shuffled Controls",
        fontsize=12.5, fontweight="bold", y=1.03
    )
    fig.tight_layout(rect=[0, 0, 1, 0.91])
    save_fig(fig, "fig1_mirage_deconstruction")


def fig2_layer_geometry_heatmaps(data: dict) -> None:
    """2x3 heatmaps: Linear CKA, 5-Fold CV R^2, and Raw Taste Flip Rate across all 5x5 layer pairs."""
    fig, axes = plt.subplots(2, 3, figsize=(13.2, 7.6))

    row_cfg = [
        ("qwen_to_olmo", "Qwen2.5-7B → OLMo-2-7B", "Source Layer (Qwen2.5-7B)", "Target Layer (OLMo-2-7B)"),
        ("olmo_to_qwen", "OLMo-2-7B → Qwen2.5-7B", "Source Layer (OLMo-2-7B)", "Target Layer (Qwen2.5-7B)"),
    ]

    for r_idx, (dname, rtitle, ylabel, xlabel) in enumerate(row_cfg):
        dv = data["directions"][dname]
        s_layers = dv["source_layers"]
        t_layers = dv["target_layers"]
        depths = [f"{int(d*100)}%" for d in dv["rel_depths"]]
        s_labels = [f"L{l}\n({dp})" for l, dp in zip(s_layers, depths)]
        t_labels = [f"L{l}\n({dp})" for l, dp in zip(t_layers, depths)]

        cka = np.array(dv["cka_matrix"])
        cv_r2 = np.array(dv["cv_r2_matrix"])

        flip_mat = np.zeros((len(s_layers), len(t_layers)))
        for entry in dv["layer_sweep"]:
            i_s = s_layers.index(entry["src_layer"])
            i_t = t_layers.index(entry["tgt_layer"])
            flip_mat[i_s, i_t] = entry["taste_flip_rate"] * 100.0

        panels = [
            (cka, f"{rtitle}\nLinear CKA (600 Align Prompts)", "viridis", 0.90, 0.99, "{:.3f}"),
            (cv_r2, f"{rtitle}\n5-Fold CV Ridge R²", "cividis", 0.70, 0.93, "{:.3f}"),
            (flip_mat, f"{rtitle}\nRaw Taste Flip Rate (%) @ α=0.50", "magma", 0.0, 80.0, "{:.1f}%"),
        ]

        for c_idx, (mat, ptitle, cmap, vmin, vmax, fmt) in enumerate(panels):
            ax = axes[r_idx, c_idx]
            im = ax.imshow(mat, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
            ax.set_title(ptitle, fontsize=9.8, pad=8)
            ax.set_xticks(range(len(t_layers)))
            ax.set_xticklabels(t_labels, fontsize=7.8)
            ax.set_yticks(range(len(s_layers)))
            ax.set_yticklabels(s_labels, fontsize=7.8)
            if c_idx == 0:
                ax.set_ylabel(ylabel, fontsize=8.8)
            if r_idx == 1:
                ax.set_xlabel(xlabel, fontsize=8.8)

            # Annotate cells and mark max cell with crisp border
            max_pos = np.unravel_index(int(np.argmax(mat)), mat.shape)
            for i in range(mat.shape[0]):
                for j in range(mat.shape[1]):
                    norm_v = (mat[i, j] - vmin) / max(vmax - vmin, 1e-8)
                    txt_col = "black" if norm_v > 0.58 else "white"
                    fw = "bold" if (i, j) == max_pos else "normal"
                    ax.text(j, i, fmt.format(mat[i, j]), ha="center", va="center",
                            color=txt_col, fontsize=7.8, fontweight=fw)
            rect = plt.Rectangle((max_pos[1] - 0.5, max_pos[0] - 0.5), 1, 1,
                                 fill=False, edgecolor="#FF4444", linewidth=2.0)
            ax.add_patch(rect)
            cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
            cbar.ax.tick_params(labelsize=7.5)

    fig.suptitle(
        "Geometric Similarity (CKA & CV R²) Peaks Early, Decoupling from Peak Functional Flip Layer Pairs",
        fontsize=12.0, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    save_fig(fig, "fig2_layer_geometry_heatmaps")


def fig3_taste_vs_factual_pareto(data: dict) -> None:
    """2x2: Alpha Pareto sweep (Taste vs Factual, Flip vs KL/Accuracy) + Domain CKA & Flip breakdown."""
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 8.6))

    # Top row: Alpha sweeps for both directions
    for col_idx, (dname, dlabel) in enumerate([
        ("qwen_to_olmo", "Qwen2.5-7B → OLMo-2-7B (L21 → L12)"),
        ("olmo_to_qwen", "OLMo-2-7B → Qwen2.5-7B (L24 → L21)"),
    ]):
        ax = axes[0, col_idx]
        dv = data["directions"][dname]
        alphas = [a["alpha"] for a in dv["alpha_sweep"]]
        t_flip = [a["taste"]["disagreement_flip_rate"]["mean"] * 100 for a in dv["alpha_sweep"]]
        f_flip = [a["factual"]["disagreement_flip_rate"]["mean"] * 100 for a in dv["alpha_sweep"]]
        t_pres = [a["taste"]["agreement_preservation_rate"]["mean"] * 100 for a in dv["alpha_sweep"]]
        f_acc = [a["factual"]["target_steered_accuracy"]["mean"] * 100 for a in dv["alpha_sweep"]]
        t_kl = [a["taste"]["kl_divergence"]["mean"] for a in dv["alpha_sweep"]]

        ax.plot(alphas, t_flip, "-o", color=PALETTE["blue"], lw=2.2, ms=5, label="Taste Flip Rate (%)")
        ax.plot(alphas, f_flip, "-s", color=PALETTE["orange"], lw=2.0, ms=4.5, label="Factual Flip Rate (%)")
        ax.plot(alphas, t_pres, "--^", color=PALETTE["teal"], lw=1.8, ms=4.5, label="Taste Agreement Preserv. (%)")
        ax.plot(alphas, f_acc, ":D", color=PALETTE["purple"], lw=1.8, ms=4.2, label="Target Factual Accuracy (%)")
        ax.axvline(0.0, color=PALETTE["gray"], linestyle=":", lw=1.0)
        ax.axvline(0.6, color=PALETTE["dark"], linestyle="--", lw=0.9, alpha=0.5)
        ax.set_title(f"Steering Strength (α) Trade-Off: {dlabel}", fontsize=10.2)
        ax.set_xlabel("Interpolation Strength α  (h' = (1−α)h_T + α ĥ_T)")
        ax.set_ylabel("Percentage (%)")
        ax.set_ylim(-2, 106)
        ax.grid(True, linestyle="--", alpha=0.3)

        ax2 = ax.twinx()
        ax2.spines["top"].set_visible(False)
        ax2.plot(alphas, t_kl, "-.", color=PALETTE["gray"], lw=1.5, alpha=0.8, label="Taste KL Div (nats)")
        ax2.set_ylabel("KL Divergence (nats)", color=PALETTE["gray"])
        ax2.tick_params(axis="y", labelcolor=PALETTE["gray"])
        ax2.set_ylim(0, max(t_kl) * 1.25 + 0.1)

        if col_idx == 1:
            lines1, labels1 = ax.get_legend_handles_labels()
            lines2, labels2 = ax2.get_legend_handles_labels()
            ax.legend(lines1 + lines2, labels1 + labels2, loc="center left", fontsize=7.6, frameon=True, facecolor="white", framealpha=0.94)

    # Bottom-Left: Domain-by-Domain Raw Flip Rate with 95% CIs (both directions)
    ax = axes[1, 0]
    doms = ["prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]
    dom_labels = ["Prose\nStyle", "Poetry", "UI/Design\nCritique", "Moral\nDilemmas", "Factual\nControl"]
    x = np.arange(len(doms))
    w = 0.36

    for idx, (dname, col, lbl) in enumerate([
        ("qwen_to_olmo", PALETTE["blue"], "Qwen2.5-7B → OLMo-2-7B"),
        ("olmo_to_qwen", PALETTE["orange"], "OLMo-2-7B → Qwen2.5-7B"),
    ]):
        a60 = [a for a in data["directions"][dname]["alpha_sweep"] if abs(a["alpha"] - 0.6) < 1e-6][0]
        means = [a60["by_domain"][dm]["disagreement_flip_rate"]["mean"] * 100 for dm in doms]
        lo = [(a60["by_domain"][dm]["disagreement_flip_rate"]["mean"] - a60["by_domain"][dm]["disagreement_flip_rate"]["ci_low"]) * 100 for dm in doms]
        hi = [(a60["by_domain"][dm]["disagreement_flip_rate"]["ci_high"] - a60["by_domain"][dm]["disagreement_flip_rate"]["mean"]) * 100 for dm in doms]
        offset = -w / 2 if idx == 0 else w / 2
        ax.bar(x + offset, means, width=w, color=col, alpha=0.88, label=lbl, edgecolor="white")
        ax.errorbar(x + offset, means, yerr=[lo, hi], fmt="none", ecolor=PALETTE["dark"], elinewidth=1.1, capsize=2.8)

    ax.set_xticks(x)
    ax.set_xticklabels(dom_labels)
    ax.set_ylabel("Raw (A, B) Flip Rate (%)  [95% CI]")
    ax.set_ylim(0, 124)
    ax.set_title("Domain Susceptibility @ α = 0.60 (Taste vs. Factual)", fontsize=10.2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white", framealpha=0.94)

    # Bottom-Right: Alignment-600 CKA vs Within-Domain Benchmark CKA (Coverage Gap!)
    ax = axes[1, 1]
    cka_keys = ["alignment_600", "prose_style", "poetry", "ui_design", "moral_dilemmas", "factual"]
    cka_labels = ["600 Align\nPrompts", "Prose\nStyle", "Poetry", "UI/Design", "Moral\nDilemmas", "Factual\nControl"]
    x2 = np.arange(len(cka_keys))
    for idx, (dname, col, lbl) in enumerate([
        ("qwen_to_olmo", PALETTE["blue"], "L21 (Qwen) vs L12 (OLMo)"),
        ("olmo_to_qwen", PALETTE["orange"], "L24 (OLMo) vs L21 (Qwen)"),
    ]):
        vals = [data["directions"][dname]["domain_cka"][k] for k in cka_keys]
        offset = -w / 2 if idx == 0 else w / 2
        bars = ax.bar(x2 + offset, vals, width=w, color=col, alpha=0.88, label=lbl, edgecolor="white")
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v + 0.02, f"{v:.2f}",
                    ha="center", va="bottom", fontsize=7.4, color=PALETTE["dark"])

    ax.set_xticks(x2)
    ax.set_xticklabels(cka_labels)
    ax.set_ylabel("Linear CKA")
    ax.set_ylim(0, 1.08)
    ax.set_title("Distributional Coverage Gap: Alignment vs. Benchmark CKA", fontsize=10.2)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=8.0, frameon=True, facecolor="white")

    fig.suptitle(
        "Taste vs. Factual Trade-Offs, Domain Breakdown, and the Alignment-to-Benchmark CKA Cliff",
        fontsize=12.0, fontweight="bold", y=1.01
    )
    fig.tight_layout()
    save_fig(fig, "fig3_taste_vs_factual_pareto")


def fig4_lambda_and_mechanism(data: dict) -> None:
    """2-panel diagnostic: (A) Ridge lambda sweep; (B) Position-bias & order-consistency collapse."""
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.9))

    # Left: Lambda sweep (both directions)
    ax = axes[0]
    for dname, col, marker, lbl in [
        ("qwen_to_olmo", PALETTE["blue"], "o", "Qwen→OLMo"),
        ("olmo_to_qwen", PALETTE["orange"], "s", "OLMo→Qwen"),
    ]:
        ls = data["directions"][dname]["lambda_sweep"]
        lams = [e["lambda"] for e in ls]
        r2s = [e["cv_r2"] * 100 for e in ls]
        flips = [e["taste"]["disagreement_flip_rate"]["mean"] * 100 for e in ls]
        f_acc = [e["factual"]["target_steered_accuracy"]["mean"] * 100 for e in ls]

        ax.plot(lams, r2s, f"-{marker}", color=col, lw=2.0, ms=5, label=f"{lbl}: 5-Fold CV R² (×100)")
        ax.plot(lams, flips, f"--{marker}", color=col, lw=1.7, ms=4.5, alpha=0.8, label=f"{lbl}: Raw Taste Flip (%)")
        ax.plot(lams, f_acc, f":{marker}", color=col, lw=1.5, ms=4, alpha=0.65, label=f"{lbl}: Factual Acc (%)")

    ax.set_xscale("log")
    ax.set_xlabel("Ridge Regularization Strength λ (log scale)")
    ax.set_ylabel("Percentage / R² × 100")
    ax.set_ylim(0, 105)
    ax.set_title("Ridge Regularization (λ) Ablation @ α = 0.50", fontsize=10.5)
    ax.grid(True, which="both", linestyle="--", alpha=0.3)
    ax.legend(loc="lower left", fontsize=7.4, ncol=2, frameon=True, facecolor="white")

    # Right: Mechanism Diagnostic in Qwen -> OLMo (Order Consistency, Agreement Preservation, Debiased r)
    ax = axes[1]
    dv = data["directions"]["qwen_to_olmo"]
    conds = [
        ("Baseline\nOLMo-2", 69.3, 100.0, 64.4, 82.0),
        ("Ridge\nGraft",
         dv["debiased"]["ridge_graft"]["steered_order_consistency_taste"] * 100,
         dv["controls"]["ridge_graft"]["taste"]["agreement_preservation_rate"]["mean"] * 100,
         dv["debiased"]["ridge_graft"]["taste"]["pearson_r_steered"] * 100,
         dv["controls"]["ridge_graft"]["factual"]["target_steered_accuracy"]["mean"] * 100),
        ("Procrustes\n+ Scale",
         dv["debiased"]["procrustes_graft"]["steered_order_consistency_taste"] * 100,
         dv["controls"]["procrustes_graft"]["taste"]["agreement_preservation_rate"]["mean"] * 100,
         dv["debiased"]["procrustes_graft"]["taste"]["pearson_r_steered"] * 100,
         dv["controls"]["procrustes_graft"]["factual"]["target_steered_accuracy"]["mean"] * 100),
        ("Shuffled\nRidge",
         dv["debiased"]["shuffled_ridge"]["steered_order_consistency_taste"] * 100,
         dv["controls"]["shuffled_ridge"]["taste"]["agreement_preservation_rate"]["mean"] * 100,
         dv["debiased"]["shuffled_ridge"]["taste"]["pearson_r_steered"] * 100,
         dv["controls"]["shuffled_ridge"]["factual"]["target_steered_accuracy"]["mean"] * 100),
        ("Same-Model\n1D Ceiling",
         np.nan,
         dv["controls"]["target_self_1d"]["taste"]["agreement_preservation_rate"]["mean"] * 100,
         dv["controls"]["target_self_1d"]["taste"]["pearson_r_steered"] * 100,
         dv["controls"]["target_self_1d"]["factual"]["target_steered_accuracy"]["mean"] * 100),
    ]

    x = np.arange(len(conds))
    w = 0.20
    metrics_spec = [
        ("Order Consistency (%)", 1, PALETTE["orange"]),
        ("Agreement Preserv. (%)", 2, PALETTE["teal"]),
        ("Margin Corr. r (×100)", 3, PALETTE["blue"]),
        ("Factual Accuracy (%)", 4, PALETTE["purple"]),
    ]

    for m_idx, (mlbl, tup_i, col) in enumerate(metrics_spec):
        vals = [c[tup_i] for c in conds]
        pos = x + (m_idx - 1.5) * w
        for xi, v in zip(pos, vals):
            if not np.isnan(v):
                ax.bar(xi, v, width=w, color=col, alpha=0.88, edgecolor="white",
                       label=mlbl if xi == pos[0] else None)
                ax.text(xi, v + 1.5, f"{v:.0f}", ha="center", va="bottom", fontsize=7.0, color=PALETTE["dark"])

    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in conds], fontsize=8.3)
    ax.set_ylabel("Score (% or r × 100)")
    ax.set_ylim(0, 114)
    ax.set_title("Mechanism Diagnostic (Qwen → OLMo): Position-Bias Collapse", fontsize=10.5)
    ax.grid(axis="y", linestyle="--", alpha=0.3)
    ax.legend(loc="upper right", fontsize=7.6, ncol=2, frameon=True, facecolor="white")

    fig.suptitle(
        "Regularization Stability and the Position-Bias / Coherence Degradation Mechanism",
        fontsize=12.0, fontweight="bold", y=1.02
    )
    fig.tight_layout()
    save_fig(fig, "fig4_lambda_and_mechanism")


def main() -> None:
    with open("results/summary_results.json") as f:
        data = json.load(f)
    fig1_mirage_deconstruction(data)
    fig2_layer_geometry_heatmaps(data)
    fig3_taste_vs_factual_pareto(data)
    fig4_lambda_and_mechanism(data)
    print("All 4 publication-grade figures (PNG + SVG) generated successfully.")


if __name__ == "__main__":
    main()
