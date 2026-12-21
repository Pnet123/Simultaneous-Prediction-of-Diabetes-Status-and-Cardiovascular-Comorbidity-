"""Figures of the manuscript (PNG, 400 dpi), drawn from results/ and results/tables/.

Figure 2   mean Micro-F1 of the four ablation configurations per classifier
Figure 6   ROC curves, Figure 7 precision-recall curves (CC models, out-of-fold, bootstrap CIs in the legends)
Figure 8   per-label reliability plots before and after sigmoid calibration
Figure 9   minimum detectable difference under 3 x 2 and 5 x 5 cross-validation
Figure 10  convergence of SSA and matched random search
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from sklearn.metrics import precision_recall_curve, roc_curve  # noqa: E402

from . import config as C  # noqa: E402
from .discrimination import out_of_fold_probabilities  # noqa: E402
from .experiments import key_from_row  # noqa: E402

ALGO_LABEL = {"SVM": "SVM", "KNN": "k-NN", "RF": "RF"}
COLOURS = {"SVM": "#0072B2", "KNN": "#D55E00", "RF": "#009E73"}
STYLES = {"SVM": "-", "KNN": "--", "RF": ":"}
PANELS = [("diabetes", "Diabetes status"), ("cvd", "Cardiovascular disease flag"), ("micro", "Both labels (micro-average)")]


def _style():
    plt.rcParams.update({"font.size": 8, "axes.titlesize": 9, "axes.labelsize": 9, "legend.fontsize": 7,
                         "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False,
                         "axes.spines.right": False, "savefig.dpi": 400, "savefig.bbox": "tight",
                         "legend.frameon": False, "axes.titlelocation": "left"})


def _letter(ax, s):
    ax.text(-0.16, 1.04, s, transform=ax.transAxes, fontweight="bold", fontsize=10)


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)
    print("wrote", os.path.join(out, name + ".png"))


def figure_ablation(ab, out):
    comps = ["Conventional", "SSA only", "SMOTE only", "SSA + SMOTE"]
    fig, ax = plt.subplots(figsize=(3.5, 2.6))
    w = 0.2
    hatches = ["", "//", "..", "xx"]
    for i, comp in enumerate(comps):
        vals = [ab[(ab.algo == a) & (ab.component == comp)].micro_f1.mean() for a in C.CLASSIFIERS]
        ax.bar(np.arange(3) + (i - 1.5) * w, vals, w, label=comp, color=str(0.25 + 0.18 * i), hatch=hatches[i],
               edgecolor="black", linewidth=0.4)
    ax.set_xticks(range(3), [ALGO_LABEL[a] for a in C.CLASSIFIERS])
    ax.set_ylabel("Mean Micro-F1 (6 outer folds)")
    ax.legend(ncol=2, loc="upper left")
    ax.set_ylim(0, max(0.5, ax.get_ylim()[1]))
    _save(fig, out, "figure02_ablation_micro_f1")


def _cc_probabilities(mn, cache, n):
    store = {}
    for a, s in C.FIGURE_CONFIGS:
        g = mn[(mn.algo == a) & (mn.strategy == s)]
        if g.empty:
            continue
        rows = [{**r, "_key": key_from_row(r)} for r in g.to_dict("records")]
        y, pc, pr = out_of_fold_probabilities(rows, cache, n)
        store[a] = (y, pc.mean(axis=0), pr.mean(axis=0))
    return store


def figure_roc_pr(mn, disc, cache, n, out):
    store = _cc_probabilities(mn, cache, n)
    disc = disc.set_index("config") if disc is not None and len(disc) else None
    for kind in ("roc", "pr"):
        fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.5), sharey=True)
        for k, (ax, (lab, title)) in enumerate(zip(axes, PANELS)):
            for a, (y, p, _) in store.items():
                yy, pp = (y.ravel(), p.ravel()) if lab == "micro" else (y[:, C.LABEL_NAMES.index(lab)], p[:, C.LABEL_NAMES.index(lab)])
                if kind == "roc":
                    xs, ys, _ = roc_curve(yy, pp)
                    m = "auroc"
                else:
                    prec, rec, _ = precision_recall_curve(yy, pp)
                    xs, ys, m = rec, prec, "ap"
                cfg = f"SSA-{ALGO_LABEL[a]}-CC"
                label = f"{ALGO_LABEL[a]}-CC"
                if disc is not None and cfg in disc.index:
                    t = disc.loc[cfg]
                    label += f"  {t[f'{m}_{lab}']:.3f} [{t[f'{m}_{lab}_lo']:.3f}, {t[f'{m}_{lab}_hi']:.3f}]"
                ax.plot(xs, ys, color=COLOURS[a], ls=STYLES[a], lw=1.3, label=label)
            if kind == "roc":
                ax.plot([0, 1], [0, 1], color="#9A9A9A", lw=0.8, ls=(0, (2, 2)))
                ax.set_xlabel("False positive rate")
            else:
                prev = next(iter(store.values()))[0]
                prev = prev.mean() if lab == "micro" else prev[:, C.LABEL_NAMES.index(lab)].mean()
                ax.axhline(prev, color="#6B6B6B", lw=0.9, ls=(0, (2, 2)), label=f"Prevalence  {prev:.4f}")
                ax.set_xlabel("Recall")
            ax.set_xlim(-0.02, 1.02)
            ax.set_ylim(-0.02, 1.04)
            ax.set_title(title)
            ax.legend(loc="upper left", bbox_to_anchor=(-0.02, -0.24),
                      title=("AUROC" if kind == "roc" else "Average precision") + " [95% CI]", title_fontsize=7)
            _letter(ax, "abc"[k])
        axes[0].set_ylabel("True positive rate" if kind == "roc" else "Precision")
        fig.tight_layout(w_pad=0.8)
        _save(fig, out, "figure06_roc_curves" if kind == "roc" else "figure07_precision_recall_curves")


def figure_calibration(bins, cal, out):
    floor = 1e-3
    cfgs = [f"SSA-{ALGO_LABEL[a]}-{s}" for a, s in C.FIGURE_CONFIGS if f"SSA-{ALGO_LABEL[a]}-{s}" in set(bins.config)]
    fig, axes = plt.subplots(2, len(cfgs), figsize=(7.2, 5.0), sharex=True, sharey=True, squeeze=False)
    names = {"diabetes": "Diabetes status", "cvd": "Cardiovascular disease flag"}
    for i, lab in enumerate(C.LABEL_NAMES):
        for j, cfg in enumerate(cfgs):
            ax = axes[i, j]
            a = next(a for a, s in C.FIGURE_CONFIGS if cfg == f"SSA-{ALGO_LABEL[a]}-{s}")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.plot([floor, 1], [floor, 1], color="#9A9A9A", lw=0.8, ls=(0, (2, 2)))
            for when, mk, fc, ec in [("before", "s", "white", "#555555"), ("after", "o", COLOURS[a], COLOURS[a])]:
                b = bins[(bins.config == cfg) & (bins.label == lab) & (bins.calibration == when)]
                x = np.maximum(b.mean_predicted.to_numpy(), floor)
                o = np.maximum(b.observed_rate.to_numpy(), floor)
                lo, hi = np.maximum(b.wilson_low.to_numpy(), floor), np.maximum(b.wilson_high.to_numpy(), floor)
                ax.errorbar(x, o, yerr=[np.clip(o - lo, 0, None), np.clip(hi - o, 0, None)], fmt="none", ecolor=ec,
                            elinewidth=0.7, alpha=0.7)
                zero = (b.observed_rate.to_numpy() <= 0) | (b.mean_predicted.to_numpy() < floor)
                ax.plot(x[~zero], o[~zero], ls="none", marker=mk, ms=4.2, mfc=fc, mec=ec, mew=0.9)
                ax.plot(x[zero], o[zero], ls="none", marker="v", ms=4.5, mfc=fc, mec=ec, mew=0.9)
            c = cal[(cal.config == cfg) & (cal.label == lab)].iloc[0]
            ax.text(0.04, 0.97, f"Brier {c.brier_before:.3f} \u2192 {c.brier_after:.3f}\n"
                                f"slope {c.slope_after:.2f}, CITL {c.citl_after:+.2f}",
                    transform=ax.transAxes, ha="left", va="top", fontsize=7)
            ax.set_xlim(7e-4, 1.3)
            ax.set_ylim(7e-4, 1.3)
            ticks = [1e-3, 1e-2, 1e-1, 1]
            ax.set_xticks(ticks, ["0.001", "0.01", "0.1", "1"])
            ax.set_yticks(ticks, ["0.001", "0.01", "0.1", "1"])
            ax.minorticks_off()
            if i == 0:
                ax.set_title(cfg)
            if j == 0:
                ax.set_ylabel(f"{names[lab]}\nobserved event rate")
            if i == 1:
                ax.set_xlabel("Mean predicted probability")
            _letter(ax, "abcdef"[i * len(cfgs) + j])
    handles = [Line2D([], [], ls="none", marker="s", mfc="white", mec="#555555", label="Before calibration"),
               Line2D([], [], ls="none", marker="o", mfc="#555555", mec="#555555", label="After calibration"),
               Line2D([], [], ls="none", marker="v", mfc="white", mec="#555555", label="Value 0, drawn at 0.001"),
               Line2D([], [], color="#9A9A9A", lw=0.8, ls=(0, (2, 2)), label="Perfect calibration")]
    fig.legend(handles=handles, loc="lower center", ncol=4, bbox_to_anchor=(0.5, -0.01))
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    _save(fig, out, "figure08_calibration_plots")


def figure_design_sensitivity(mde, out):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.6), sharey=True)
    labels = [f"{r.contrast} ({r.classifier})" for r in mde.itertuples()]
    yy = np.arange(len(labels))[::-1]
    for ax, m, title in zip(axes, ["micro_f1", "macro_ap"], ["Micro-F1", "Macro-AP (threshold-free)"]):
        for d, mk, fc in [("3x2", "o", "white"), ("5x5", "s", "black")]:
            col = f"{m}_mde_{d}"
            if col in mde:
                ax.plot(mde[col], yy, ls="none", marker=mk, mfc=fc, mec="black", ms=4.5,
                        label=f"{d[0]} \u00d7 {d[2]} CV ({C.CV_DESIGNS[d][0] * C.CV_DESIGNS[d][1]} folds)")
        ax.axvline(C.CLINICAL_DIFFERENCE, color="#6B6B6B", ls=":", lw=0.9, label=f"Difference of {C.CLINICAL_DIFFERENCE}")
        ax.set_title(title)
        ax.set_xlabel("Difference detectable with 80% power")
    axes[0].set_yticks(yy, labels)
    h, lab = axes[0].get_legend_handles_labels()
    fig.legend(h, lab, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.01))
    _letter(axes[0], "a")
    _letter(axes[1], "b")
    fig.tight_layout(rect=(0, 0.06, 1, 1))
    _save(fig, out, "figure09_design_sensitivity")


def figure_convergence(conv, out):
    order = [f"{ALGO_LABEL[a]}-{s}" for a, s in C.RANDOM_SEARCH_CONFIGS]
    cfgs = [c for c in order if c in set(conv.config)]
    fig, axes = plt.subplots(1, len(cfgs), figsize=(7.2, 2.6), sharex=True, squeeze=False)
    for k, (ax, cfg) in enumerate(zip(axes[0], cfgs)):
        for tuning, col, ls in [("SSA", "#0072B2", "-"), ("Random", "#D55E00", "--")]:
            g = conv[(conv.config == cfg) & (conv.tuning == tuning)].sort_values("evaluation")
            ax.plot(g.evaluation, g.mean_best, color=col, ls=ls, lw=1.3, label="SSA" if tuning == "SSA" else "Random search")
            ax.fill_between(g.evaluation, g.mean_best - g.sd_best, g.mean_best + g.sd_best, color=col, alpha=0.15, lw=0)
        ax.set_title(cfg)
        ax.set_xlabel("Candidate evaluation")
        _letter(ax, "abcd"[k])
    axes[0, 0].set_ylabel("Best validation Macro-AP")
    axes[0, 0].legend(loc="lower right")
    fig.tight_layout()
    _save(fig, out, "figure10_convergence")


def build_figures(data_path, results, tables, out):
    from .data import load_diabd
    _style()
    _, Y = load_diabd(data_path)
    cache = os.path.join(results, "_cache")
    read = lambda p: pd.read_csv(p) if os.path.exists(p) else None  # noqa: E731
    ab = read(os.path.join(results, "ablation", "per_fold.csv"))
    if ab is not None:
        figure_ablation(ab, out)
    mn = read(os.path.join(results, "main", "per_fold.csv"))
    disc = read(os.path.join(tables, "supp_auroc_ap_bootstrap_all_configs.csv"))
    if mn is not None:
        figure_roc_pr(mn, disc, cache, len(Y), out)
    bins, cal = read(os.path.join(tables, "figure8_calibration_bins.csv")), read(os.path.join(tables, "calibration_before_after.csv"))
    if bins is not None and cal is not None:
        figure_calibration(bins, cal, out)
    mde = read(os.path.join(tables, "table31_design_sensitivity_mde.csv"))
    if mde is not None:
        figure_design_sensitivity(mde, out)
    conv = read(os.path.join(tables, "figure10_convergence_data.csv"))
    if conv is not None and len(conv):
        figure_convergence(conv, out)
