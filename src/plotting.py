from __future__ import annotations

from pathlib import Path
from typing import Iterable, Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import ExperimentConfig
from .utils import ensure_dirs


STRATEGY_LABEL = {
    "random": "Random",
    "acquaintance": "Acquaintance",
    "gallos": "Gallos EAI",
    "targeted": "Targeted",
}


def _nearest(values: Sequence[float], target: float) -> float:
    arr = np.asarray(list(values), dtype=float)
    return float(arr[np.argmin(np.abs(arr - target))])


def _mean_over_reps(df: pd.DataFrame, value_cols: list[str]) -> pd.DataFrame:
    keys = [c for c in ["experiment", "network_name", "gamma", "clustering_level", "strategy", "f", "T"] if c in df.columns]
    return df.groupby(keys, dropna=False)[value_cols].mean().reset_index()


def _save(fig, path: Path) -> None:
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_figure1(cfg: ExperimentConfig) -> None:
    """Structure + analytical validation: H, Tc, S_GC(f), residual Tc(f)."""
    net = pd.read_csv(cfg.summary_dir / "heterogeneity_networks.csv")
    sta = pd.read_csv(cfg.summary_dir / "heterogeneity_static.csv")
    summ = pd.read_csv(cfg.summary_dir / "heterogeneity_summary.csv")

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.3), constrained_layout=True)
    ax = axes[0, 0]
    g = net.groupby("gamma", as_index=False)["heterogeneity_H"].mean()
    ax.plot(g["gamma"], g["heterogeneity_H"], marker="o")
    ax.set_xlabel(r"Power-law exponent $\gamma$")
    ax.set_ylabel(r"$H=\langle k^2\rangle/\langle k\rangle^2$")
    ax.set_title("(a) Degree heterogeneity")

    ax = axes[0, 1]
    analytic = net.groupby("gamma", as_index=False)["tc_analytic"].mean()
    base = summ[(summ["f"] == 0) & (summ["strategy"] == "random")]
    p = base.groupby(["gamma", "T"], as_index=False)["p_major"].mean()
    sim_rows = []
    for gamma, grp in p.groupby("gamma"):
        hit = grp.sort_values("T")
        hit = hit[hit["p_major"] >= 0.5]
        sim_rows.append((gamma, hit["T"].iloc[0] if not hit.empty else np.nan))
    sim = pd.DataFrame(sim_rows, columns=["gamma", "T50_sim"])
    ax.plot(analytic["gamma"], analytic["tc_analytic"], marker="o", label="Analytical $T_c$")
    ax.plot(sim["gamma"], sim["T50_sim"], marker="s", label=r"Simulated $P_{major}\geq0.5$")
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel("Threshold transmissibility")
    ax.set_title("(b) Baseline threshold check")
    ax.legend(fontsize=7)

    gamma0 = _nearest(sorted(sta["gamma"].dropna().unique()), 2.3)
    ax = axes[1, 0]
    d = sta[sta["gamma"] == gamma0]
    d = d.groupby(["strategy", "f"], as_index=False)["residual_giant_component_fraction"].mean()
    for strategy, grp in d.groupby("strategy"):
        ax.plot(grp["f"], grp["residual_giant_component_fraction"], marker=".", label=STRATEGY_LABEL[strategy])
    ax.set_xlabel("Vaccination fraction $f$")
    ax.set_ylabel(r"$S_{GC}/N$")
    ax.set_title(fr"(c) Node removal, $\gamma={gamma0:g}$")
    ax.legend(fontsize=6, ncol=2)

    ax = axes[1, 1]
    d = sta[sta["gamma"] == gamma0].copy()
    d["tc_plot"] = d["residual_tc_analytic"].replace([np.inf, -np.inf], np.nan)
    d = d.groupby(["strategy", "f"], as_index=False)["tc_plot"].mean()
    for strategy, grp in d.groupby("strategy"):
        ax.plot(grp["f"], grp["tc_plot"], marker=".", label=STRATEGY_LABEL[strategy])
    ax.axhline(1.0, linewidth=0.8, linestyle="--")
    ax.set_xlabel("Vaccination fraction $f$")
    ax.set_ylabel(r"Residual $T_c(f)$")
    ax.set_title("(d) Post-vaccination analytical threshold")

    _save(fig, cfg.figures_dir / "fig1_structure_thresholds")


def make_figure2(cfg: ExperimentConfig) -> None:
    """Main heterogeneity findings: outbreaks, fc, and breakdown heatmap."""
    summ = pd.read_csv(cfg.summary_dir / "heterogeneity_summary.csv")
    fc = pd.read_csv(cfg.summary_dir / "heterogeneity_fc.csv")
    agg = _mean_over_reps(summ, ["mean_final_fraction", "p_major", "relative_advantage"])

    T0 = _nearest(sorted(agg["T"].unique()), 0.40)
    gamma_low = _nearest(sorted(agg["gamma"].dropna().unique()), 2.3)
    gamma_high = _nearest(sorted(agg["gamma"].dropna().unique()), 4.0)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.3), constrained_layout=True)
    for ax, gamma0, title in [
        (axes[0, 0], gamma_low, "(a) Heterogeneous regime"),
        (axes[0, 1], gamma_high, "(b) More homogeneous regime"),
    ]:
        d = agg[(agg["gamma"] == gamma0) & (agg["T"] == T0)]
        for strategy, grp in d.groupby("strategy"):
            ax.plot(grp["f"], grp["mean_final_fraction"], marker=".", label=STRATEGY_LABEL[strategy])
        ax.set_xlabel("Vaccination fraction $f$")
        ax.set_ylabel("Final infected fraction")
        ax.set_title(fr"{title}: $\gamma={gamma0:g}, T={T0:g}$", fontsize=9)
        ax.legend(fontsize=6, ncol=2)

    ax = axes[1, 0]
    fcd = fc[np.isclose(fc["T"], T0)].groupby(["gamma", "strategy"], as_index=False)["f_c"].mean()
    for strategy, grp in fcd.groupby("strategy"):
        ax.plot(grp["gamma"], grp["f_c"], marker="o", label=STRATEGY_LABEL[strategy])
    ax.set_xlabel(r"$\gamma$")
    ax.set_ylabel(r"Estimated $f_c$ ($P_{major}\leq0.05$)")
    ax.set_ylim(0, 1.0)
    ax.set_title(fr"(c) Critical coverage at $T={T0:g}$")

    ax = axes[1, 1]
    f0 = _nearest(sorted(agg["f"].unique()), 0.20)
    d = agg[(agg["strategy"] == "gallos") & (agg["f"] == f0)]
    piv = d.pivot(index="gamma", columns="T", values="relative_advantage").sort_index()
    im = ax.imshow(
        piv.values,
        aspect="auto",
        origin="lower",
        extent=[piv.columns.min(), piv.columns.max(), piv.index.min(), piv.index.max()],
    )
    ax.set_xlabel("Transmissibility $T$")
    ax.set_ylabel(r"$\gamma$")
    ax.set_title(fr"(d) Gallos advantage $A_s$, $f={f0:g}$")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label=r"$A_s$")

    _save(fig, cfg.figures_dir / "fig2_heterogeneity_results")


def make_figure3(cfg: ExperimentConfig) -> None:
    """Clustering experiment using degree-preserving rewiring."""
    net = pd.read_csv(cfg.summary_dir / "clustering_networks.csv")
    summ = pd.read_csv(cfg.summary_dir / "clustering_summary.csv")
    agg = _mean_over_reps(summ, ["mean_final_fraction", "p_major", "relative_advantage"])
    T0 = _nearest(sorted(agg["T"].unique()), 0.40)
    f0 = _nearest(sorted(agg["f"].unique()), 0.20)

    order = [x for x in ["high", "medium", "low"] if x in net["clustering_level"].unique()]
    cmean = net.groupby("clustering_level")["clustering"].mean().reindex(order)

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.3), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(cmean.index, cmean.values)
    ax.set_ylabel("Average clustering $C$")
    ax.set_title("(a) Degree-preserving clustering levels")

    for ax, level, title in [
        (axes[0, 1], "high", "(b) High clustering"),
        (axes[1, 0], "low", "(c) Low clustering"),
    ]:
        d = agg[(agg["clustering_level"] == level) & (agg["T"] == T0)]
        for strategy, grp in d.groupby("strategy"):
            ax.plot(grp["f"], grp["mean_final_fraction"], marker=".", label=STRATEGY_LABEL[strategy])
        ax.set_xlabel("Vaccination fraction $f$")
        ax.set_ylabel("Final infected fraction")
        ax.set_title(fr"{title}, $T={T0:g}$")
        ax.legend(fontsize=6, ncol=2)

    ax = axes[1, 1]
    d = agg[(agg["strategy"] == "gallos") & (agg["f"] == f0)]
    for T, grp in d.groupby("T"):
        xs, ys = [], []
        for level in order:
            row = grp[grp["clustering_level"] == level]
            if row.empty:
                continue
            xs.append(cmean[level])
            ys.append(row["relative_advantage"].mean())
        ax.plot(xs, ys, marker="o", label=fr"$T={T:g}$")
    ax.set_xlabel("Average clustering $C$")
    ax.set_ylabel(r"Gallos relative advantage $A_s$")
    ax.set_title(fr"(d) Clustering effect, $f={f0:g}$")
    ax.legend(fontsize=6, ncol=2)

    _save(fig, cfg.figures_dir / "fig3_clustering_results")


def make_figure4(cfg: ExperimentConfig) -> None:
    """Real-network validation: SocioPatterns + SNAP ego-Facebook."""
    net = pd.read_csv(cfg.summary_dir / "real_networks.csv")
    summ = pd.read_csv(cfg.summary_dir / "real_summary.csv")
    agg = _mean_over_reps(summ, ["mean_final_fraction", "p_major", "relative_advantage"])
    T0 = _nearest(sorted(agg["T"].unique()), 0.40)

    netavg = net.groupby("network_name", as_index=False).agg(n=("n", "mean"), clustering=("clustering", "mean"))
    names = list(netavg["network_name"])

    fig, axes = plt.subplots(2, 2, figsize=(7.0, 4.3), constrained_layout=True)
    ax = axes[0, 0]
    ax.bar(names, netavg["n"])
    ax.set_yscale("log")
    ax.tick_params(axis="x", rotation=20, labelsize=7)
    ax.set_ylabel("Nodes $N$ (log scale)")
    ax.set_title("(a) Real-network sizes")

    ax = axes[0, 1]
    ax.bar(names, netavg["clustering"])
    ax.tick_params(axis="x", rotation=20, labelsize=7)
    ax.set_ylabel("Average clustering $C$")
    ax.set_title("(b) Real-network clustering")

    plot_names = ["sociopatterns_highschool", "snap_ego_facebook"]
    titles = ["(c) SocioPatterns High School", "(d) SNAP ego-Facebook"]
    for ax, name, title in zip([axes[1, 0], axes[1, 1]], plot_names, titles):
        d = agg[(agg["network_name"] == name) & (agg["T"] == T0)]
        if d.empty:
            ax.text(0.5, 0.5, f"{name}\nnot available", ha="center", va="center")
            ax.set_axis_off()
            continue
        for strategy, grp in d.groupby("strategy"):
            ax.plot(grp["f"], grp["mean_final_fraction"], marker=".", label=STRATEGY_LABEL[strategy])
        ax.set_xlabel("Vaccination fraction $f$")
        ax.set_ylabel("Final infected fraction")
        ax.set_title(fr"{title}, $T={T0:g}$")
        ax.legend(fontsize=6, ncol=2)

    _save(fig, cfg.figures_dir / "fig4_real_validation")


def write_table1(cfg: ExperimentConfig) -> None:
    ensure_dirs(cfg.tables_dir)
    path = cfg.tables_dir / "table1_setup.tex"
    text = rf"""\begin{{table}}[t]
\caption{{Experimental design used in all reported simulations.}}
\label{{tab:setup}}
\centering
\footnotesize
\setlength{{\tabcolsep}}{{3pt}}
\begin{{tabular}}{{ll}}
\hline
Parameter & Values \\
\hline
Synthetic $N$ & {cfg.n_synthetic} \\
Target $\langle k\rangle$ & {cfg.target_mean_degree:g} \\
$\gamma$ & {', '.join(map(str, cfg.gammas))} \\
Transmissibility $T$ & $0:0.05:1$ \\
Vaccination $f$ & $0:0.05:0.95$ \\
Initial infectives & {cfg.initial_infected} \\
Network realizations & {cfg.network_reps} per condition \\
SIR repeats & {cfg.sir_runs_per_condition} per condition \\
Strategies & Random, Acq., Gallos EAI, Targeted \\
Major outbreak & $R(\infty)/N\geq {cfg.major_outbreak_fraction:.2f}$ \\
Breakdown & $A_s<{cfg.breakdown_advantage_threshold:.2f}$ \\
Real networks & SocioPatterns HS; SNAP ego-Facebook \\
\hline
\end{{tabular}}
\end{{table}}
"""
    path.write_text(text, encoding="utf-8")


def write_table2(cfg: ExperimentConfig) -> None:
    ensure_dirs(cfg.tables_dir)
    parts = []
    for prefix in ["heterogeneity", "real"]:
        p = cfg.summary_dir / f"{prefix}_fc.csv"
        if p.exists():
            d = pd.read_csv(p)
            d["source"] = prefix
            parts.append(d)
    if not parts:
        return
    fc = pd.concat(parts, ignore_index=True)
    T0 = _nearest(sorted(fc["T"].dropna().unique()), 0.40)
    fc = fc[np.isclose(fc["T"], T0)]

    rows = []
    # Representative synthetic regimes
    h = fc[fc["source"] == "heterogeneity"]
    if not h.empty:
        for gt in [2.3, 4.0]:
            gamma = _nearest(sorted(h["gamma"].dropna().unique()), gt)
            grp = h[h["gamma"] == gamma].groupby("strategy")["f_c"].mean()
            rows.append((fr"Synthetic $\gamma={gamma:g}$", grp))
    # Real networks
    r = fc[fc["source"] == "real"]
    if not r.empty:
        for name in ["sociopatterns_highschool", "snap_ego_facebook"]:
            grp0 = r[r["network_name"] == name]
            if not grp0.empty:
                grp = grp0.groupby("strategy")["f_c"].mean()
                label = "SocioPatterns HS" if "sociopatterns" in name else "SNAP ego-Facebook"
                rows.append((label, grp))

    def fmt(x):
        if pd.isna(x):
            return "$>$0.95"
        return f"{x:.2f}"

    lines = [
        r"\begin{table}[t]",
        rf"\caption{{Estimated critical vaccination fraction $f_c$ at $T={T0:g}$, defined by $P_{{major}}\leq0.05$.}}",
        r"\label{tab:fc}",
        r"\centering",
        r"\footnotesize",
        r"\setlength{\tabcolsep}{2.5pt}",
        r"\begin{tabular}{lcccc}",
        r"\hline",
        r"Network & Random & Acq. & Gallos & Targeted \\",
        r"\hline",
    ]
    for label, grp in rows:
        vals = [fmt(grp.get(s, np.nan)) for s in ["random", "acquaintance", "gallos", "targeted"]]
        lines.append(label + " & " + " & ".join(vals) + r" \\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    (cfg.tables_dir / "table2_fc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def make_all_outputs(cfg: ExperimentConfig) -> None:
    ensure_dirs(cfg.figures_dir, cfg.tables_dir)
    make_figure1(cfg)
    make_figure2(cfg)
    make_figure3(cfg)
    make_figure4(cfg)
    write_table1(cfg)
    write_table2(cfg)
