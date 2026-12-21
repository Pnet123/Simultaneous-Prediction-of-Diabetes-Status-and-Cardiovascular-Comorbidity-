"""Tables added in the revision: 5 x 5 ablation, design sensitivity (power), matched random search,
out-of-fold discrimination with bootstrap intervals and per-label calibration.

Each builder reads results/<experiment>/per_fold.csv (and the cached test-fold probabilities) and writes
CSV + Markdown tables; the data behind Figures 6-10 are written alongside as CSV.
"""
import os

import numpy as np
import pandas as pd

from . import config as C
from .discrimination import (bootstrap_discrimination, calibration_summary, out_of_fold_probabilities,
                             reliability_bins)
from .experiments import key_from_row
from .power import minimum_detectable_difference, power
from .stats import corrected_paired_test, holm

ALGO_LABEL = {"SVM": "SVM", "KNN": "k-NN", "RF": "RF"}
CONTRASTS = [("SSA only", "Conventional", "SSA vs conventional"),
             ("SSA + SMOTE", "SMOTE only", "SSA-SMOTE vs SMOTE"),
             ("SMOTE only", "Conventional", "SMOTE vs conventional"),
             ("SSA + SMOTE", "SSA only", "SSA-SMOTE vs SSA")]
DESIGN_N = {d: k * r for d, (k, r) in C.CV_DESIGNS.items()}


def _save(df, out, name):
    from .tables import _save as save
    save(df, out, name)


def _load(results, exp):
    p = os.path.join(results, exp, "per_fold.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


# ====================================================================== ablation under a given design
def paired_differences(ab, metric):
    """{(contrast, algo): array of fold-wise differences (first-named minus second-named)}."""
    out = {}
    for new, old, lab in CONTRASTS:
        for a in C.CLASSIFIERS:
            gn = ab[(ab.algo == a) & (ab.component == new)].sort_values("fold")[metric].to_numpy()
            go = ab[(ab.algo == a) & (ab.component == old)].sort_values("fold")[metric].to_numpy()
            if len(gn) and len(gn) == len(go):
                out[(lab, a)] = gn - go
    return out


def ablation_tests(ab, design, metrics=("micro_f1", "macro_ap", "f1_diabetes", "f1_cvd")):
    """Nadeau-Bengio corrected paired tests of the 12 ablation contrasts, Holm-adjusted within each metric."""
    ratio = C.test_train_ratio(design)
    rows = []
    for m in metrics:
        block = []
        for (lab, a), d in paired_differences(ab, m).items():
            mean, lo, hi, t, p = corrected_paired_test(np.zeros_like(d), d, ratio=ratio)
            block.append({"metric": m, "contrast": lab, "classifier": ALGO_LABEL[a], "mean_difference": mean,
                          "ci_low": lo, "ci_high": hi, "folds_better": f"{int((d > 0).sum())}/{len(d)}",
                          "t": t, "p": p})
        if block:
            adj = holm([b["p"] for b in block])
            for b, q in zip(block, adj):
                b["p_holm"] = q
            rows += block
    return pd.DataFrame(rows)


def design_sensitivity(ab32, ab55, metrics=("micro_f1", "macro_ap")):
    """Minimum detectable difference (80% power) per contrast under 3 x 2 and 5 x 5 CV (Table 31)."""
    rows = []
    designs = {"3x2": ab32, "5x5": ab55}
    diffs = {d: {m: paired_differences(df, m) for m in metrics} for d, df in designs.items() if df is not None}
    m_contrasts = 12
    for new, old, lab in CONTRASTS:
        for a in C.CLASSIFIERS:
            r = {"contrast": lab, "classifier": ALGO_LABEL[a]}
            for m in metrics:
                for d in diffs:
                    v = diffs[d][m].get((lab, a))
                    if v is None:
                        continue
                    n, ratio, sd = len(v), C.test_train_ratio(d), float(np.std(v, ddof=1))
                    r[f"{m}_sd_{d}"] = sd
                    r[f"{m}_mde_{d}"] = minimum_detectable_difference(sd, n, ratio)
                    r[f"{m}_mde_{d}_holm_strictest"] = minimum_detectable_difference(sd, n, ratio, alpha=C.ALPHA / m_contrasts)
                    r[f"{m}_power_{C.CLINICAL_DIFFERENCE}_{d}"] = power(C.CLINICAL_DIFFERENCE, sd, n, ratio)
            rows.append(r)
    T = pd.DataFrame(rows)
    summ = []
    for c in T.columns[2:]:
        summ.append({"quantity": c, "median": T[c].median(), "min": T[c].min(), "max": T[c].max()})
    return T, pd.DataFrame(summ)


# ====================================================================== matched random search
def _seed_average(rs):
    keys = ["algo", "strategy", "tuning", "fold"]
    cols = ["micro_f1", "macro_f1", "macro_ap", "f1_diabetes", "f1_cvd", "n_selected", "ssa_fitness", "runtime_s"]
    return rs.groupby(keys, as_index=False)[cols].mean()


def random_search_tables(rs):
    """Tables 32-34 and the seed-variability summary from the random_search experiment."""
    avg = _seed_average(rs)
    configs = [(a, s) for a, s in C.RANDOM_SEARCH_CONFIGS if ((avg.algo == a) & (avg.strategy == s)).any()]
    name = lambda a, s: f"{ALGO_LABEL[a]}-{s}"  # noqa: E731

    def series(a, s, tuning, m):
        return avg[(avg.algo == a) & (avg.strategy == s) & (avg.tuning == tuning)].sort_values("fold")[m].to_numpy()

    # ---- Table 32: SSA minus random search
    t32 = []
    for m, lab in [("micro_f1", "Micro-F1 (test)"), ("macro_ap", "Macro-AP (test)"),
                   ("ssa_fitness", "Best fitness (validation)")]:
        block = []
        for a, s in configs:
            ssa, rnd = series(a, s, "SSA", m), series(a, s, "Random", m)
            d, lo, hi, t, p = corrected_paired_test(rnd, ssa)
            block.append({"config": name(a, s), "metric": lab, "ssa_minus_random": d, "ci_low": lo, "ci_high": hi,
                          "folds_ssa_better": f"{int((ssa > rnd).sum())}/{len(ssa)}", "p": p})
        for b, q in zip(block, holm([b["p"] for b in block])):
            b["p_holm"] = q
        t32 += block

    # ---- Table 33: untuned, random search and SSA
    t33 = []
    for a, s in configs:
        for tuning in ["Untuned", "Random", "SSA"]:
            g = avg[(avg.algo == a) & (avg.strategy == s) & (avg.tuning == tuning)]
            r = {"config": name(a, s), "tuning": tuning}
            for m in ["micro_f1", "macro_f1", "macro_ap"]:
                r[m] = f"{g[m].mean():.4f} ± {g[m].std(ddof=1):.4f}"
            r.update({"f1_diabetes": g.f1_diabetes.mean(), "f1_cvd": g.f1_cvd.mean(), "n_selected": g.n_selected.mean()})
            if tuning != "Untuned":
                r["best_validation_fitness"] = f"{g.ssa_fitness.mean():.4f} ± {g.ssa_fitness.std(ddof=1):.4f}"
                r["validation_minus_test_gap"] = (g.ssa_fitness - g.macro_ap).mean()
                r["runtime_s_per_search"] = g.runtime_s.mean()
            t33.append(r)

    # ---- Table 34: tuned minus untuned
    t34 = []
    for tuning in ["SSA", "Random"]:
        for m in ["macro_ap", "micro_f1"]:
            block = []
            for a, s in configs:
                tu, un = series(a, s, tuning, m), series(a, s, "Untuned", m)
                d, lo, hi, t, p = corrected_paired_test(un, tu)
                block.append({"config": name(a, s), "comparison": f"{tuning} - untuned", "metric": m,
                              "difference": d, "ci_low": lo, "ci_high": hi,
                              "folds_tuned_better": f"{int((tu > un).sum())}/{len(tu)}", "p": p})
            for b, q in zip(block, holm([b["p"] for b in block])):
                b["p_holm"] = q
            t34 += block

    # ---- variability between search seeds
    var = []
    tuned = rs[rs.tuning.isin(["SSA", "Random"])]
    for (a, s, tuning), g in tuned.groupby(["algo", "strategy", "tuning"]):
        per_fold = g.groupby("fold")
        var.append({"config": name(a, s), "tuning": tuning,
                    "mean_sd_micro_f1_across_seeds": per_fold.micro_f1.std(ddof=1).mean(),
                    "folds_with_all_subsets_distinct": int((per_fold.selected_features.nunique() == per_fold.size()).sum()),
                    "folds": int(per_fold.ngroups)})
    return pd.DataFrame(t32), pd.DataFrame(t33), pd.DataFrame(t34), pd.DataFrame(var)


def convergence_curves(rs, cache_dir):
    """Mean and SD of best-so-far validation fitness against evaluation number, per configuration and method."""
    rows = []
    tuned = rs[rs.tuning.isin(["SSA", "Random"])]
    for (a, s, tuning), g in tuned.groupby(["algo", "strategy", "tuning"]):
        curves = []
        for r in g.to_dict("records"):
            h = np.load(os.path.join(cache_dir, key_from_row(r) + ".npz"))["ssa_history"]
            if len(h):
                curves.append(h[:, 2])
        if not curves:
            continue
        L = min(map(len, curves))
        M = np.array([c[:L] for c in curves])
        for e in range(L):
            rows.append({"config": f"{ALGO_LABEL[a]}-{s}", "tuning": tuning, "evaluation": e + 1,
                         "mean_best": M[:, e].mean(), "sd_best": M[:, e].std(ddof=1), "n_searches": len(M)})
    return pd.DataFrame(rows)


# ====================================================================== discrimination and calibration
def discrimination_and_calibration(mn, cache_dir, n, n_boot=C.N_BOOT):
    """AUROC/AP with bootstrap CIs for every main configuration; calibration before/after; reliability bins."""
    disc, cal, bins = [], [], []
    for (a, s), g in mn.groupby(["algo", "strategy"], sort=False):
        rows = [{**r, "_key": key_from_row(r)} for r in g.to_dict("records")]
        try:
            y, pc, pr = out_of_fold_probabilities(rows, cache_dir, n)
        except (FileNotFoundError, ValueError) as e:
            print(f"discrimination skipped for {a}-{s}: {e}")
            continue
        cfg = f"SSA-{ALGO_LABEL[a]}-{s}"
        disc.append({"config": cfg, "algo": a, "strategy": s, "micro_f1_foldmean": g.micro_f1.mean(),
                     **bootstrap_discrimination(y, pc, n_boot=n_boot)})
        for j, lab in enumerate(C.LABEL_NAMES):
            rec = {"config": cfg, "label": lab}
            for when, P in [("before", pr), ("after", pc)]:
                p = P[:, :, j].mean(axis=0)
                for k, v in calibration_summary(y[:, j], p).items():
                    rec[f"{k}_{when}"] = v
                for b, (mp, ob, lo, hi, nb) in enumerate(reliability_bins(y[:, j], p)):
                    bins.append({"config": cfg, "label": lab, "calibration": when, "bin": b + 1, "mean_predicted": mp,
                                 "observed_rate": ob, "wilson_low": lo, "wilson_high": hi, "n": int(nb)})
            cal.append(rec)
    return pd.DataFrame(disc), pd.DataFrame(cal), pd.DataFrame(bins)


# ====================================================================== outcome-label characteristics (Table 24)
def data_characteristics(data_path):
    """Characteristics of the data file relevant to how the outcome labels were defined (Section 4.6.1)."""
    import pandas as pd_
    from .discrimination import auroc
    from .data import load_diabd
    X, Y = load_diabd(data_path)
    dm, cvd = Y[:, 0], Y[:, 1]
    htn = X["hypertensive"].to_numpy().astype(int)
    high_bp = ((X["systolic_bp"] >= 140) | (X["diastolic_bp"] >= 90)).to_numpy()
    glu = X["glucose"].to_numpy()
    rows = [
        ("Records", len(Y)),
        ("Diabetes status (positive), n (%)", f"{dm.sum()} ({100 * dm.mean():.2f}%)"),
        ("CVD flag (positive), n (%)", f"{cvd.sum()} ({100 * cvd.mean():.2f}%)"),
        ("Both labels positive", int((dm & cvd).sum())),
        ("Hypertension flag in diabetic / non-diabetic records (%)",
         f"{100 * htn[dm == 1].mean():.2f} / {100 * htn[dm == 0].mean():.2f}"),
        ("Records with BP >= 140/90 mmHg not flagged hypertensive", int((high_bp & (htn == 0)).sum())),
        ("Records flagged hypertensive with BP < 140/90 mmHg", int((~high_bp & (htn == 1)).sum())),
        ("Stroke / hypertension flag (positive)", f"{int(X['stroke'].sum())} / {int(htn.sum())}"),
        ("Glucose: median (maximum)", f"{np.median(glu):.2f} ({glu.max():.2f})"),
        ("Diabetic records with glucose < 7.0", int(((glu < 7.0) & (dm == 1)).sum())),
        ("AUROC of glucose alone for diabetes status", f"{auroc(dm, glu):.4f}"),
    ]
    return pd_.DataFrame(rows, columns=["characteristic", "value"]).astype({"value": str})


# ====================================================================== entry point
def build_extra_tables(data_path, results, out, n_boot=C.N_BOOT):
    from .data import load_diabd
    os.makedirs(out, exist_ok=True)
    _, Y = load_diabd(data_path)
    cache = os.path.join(results, "_cache")

    _save(data_characteristics(data_path), out, "table24_outcome_label_characteristics")

    ab32, ab55 = _load(results, "ablation"), _load(results, "ablation_5x5")
    if ab32 is not None:
        _save(ablation_tests(ab32, "3x2"), out, "ablation_tests_3x2_all_metrics")
    if ab55 is not None:
        _save(ablation_tests(ab55, "5x5"), out, "table30_ablation_5x5")
    if ab32 is not None and ab55 is not None:
        T, S = design_sensitivity(ab32, ab55)
        _save(T, out, "table31_design_sensitivity_mde")
        _save(S, out, "table31_design_sensitivity_summary")

    rs = _load(results, "random_search")
    if rs is not None:
        t32, t33, t34, var = random_search_tables(rs)
        _save(t32, out, "table32_ssa_vs_random_search")
        _save(t33, out, "table33_untuned_random_ssa")
        _save(t34, out, "table34_tuned_vs_untuned")
        _save(var, out, "supp_search_seed_variability")
        _save(convergence_curves(rs, cache), out, "figure10_convergence_data")

    mn = _load(results, "main")
    if mn is not None:
        disc, cal, bins = discrimination_and_calibration(mn, cache, len(Y), n_boot=n_boot)
        if len(disc):
            _save(disc, out, "supp_auroc_ap_bootstrap_all_configs")
            _save(cal, out, "calibration_before_after")
            _save(bins, out, "figure8_calibration_bins")
    print(f"revision tables written to {out}")
