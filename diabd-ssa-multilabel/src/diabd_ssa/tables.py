"""Build the manuscript and supplementary tables from results/<experiment>/per_fold.csv."""
import json
import os
import platform
import sys
from collections import Counter
from importlib import metadata

import numpy as np
import pandas as pd

from . import config as C
from .bootstrap import bootstrap_f1, out_of_fold_predictions
from .data import load_diabd, outer_folds
from .experiments import key_from_row
from .stats import corrected_ci, corrected_paired_test, holm, label_dependence, relative_change

ORDER_ALGO = ["SVM", "KNN", "RF"]
COMPONENTS = ["Conventional", "SSA only", "SMOTE only", "SSA + SMOTE"]
LOSS = {"hamming_loss"}
AGG = ["subset_accuracy", "hamming_loss", "micro_f1", "macro_f1", "macro_ap"]
EXTRA = ["micro_precision", "micro_recall", "macro_balanced_accuracy", "macro_mcc"]


def _md(df, path, floatfmt=4):
    def fmt(x):
        if isinstance(x, (float, np.floating)):
            return "" if np.isnan(x) else f"{x:.{floatfmt}f}"
        return str(x).replace("|", "\\|")
    lines = ["| " + " | ".join(map(str, df.columns)) + " |", "|" + "---|" * len(df.columns)]
    lines += ["| " + " | ".join(fmt(v) for v in r) + " |" for r in df.itertuples(index=False)]
    open(path, "w").write("\n".join(lines) + "\n")


def _save(df, out, name):
    df.to_csv(os.path.join(out, name + ".csv"), index=False)
    _md(df, os.path.join(out, name + ".md"))


def _ci_str(v):
    m, _, lo, hi = corrected_ci(v)
    return f"{m:.4f} [{lo:.4f}, {hi:.4f}]"


def _load(results, exp):
    p = os.path.join(results, exp, "per_fold.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def _sorted(df, cols=("algo", "strategy")):
    df = df.copy()
    df["_a"] = df["algo"].map({a: i for i, a in enumerate(ORDER_ALGO)})
    if "strategy" in cols:
        df["_s"] = df["strategy"].map({s: i for i, s in enumerate(C.STRATEGIES)})
    return df.sort_values([c for c in ("_a", "_s", "fold") if c in df.columns]).drop(columns=[c for c in ("_a", "_s") if c in df.columns])


def build_tables(data_path, results, out):
    os.makedirs(out, exist_ok=True)
    X, Y = load_diabd(data_path)
    base = pd.read_csv(os.path.join(results, "baseline_per_fold.csv"))
    base_row = {m: base[m].mean() for m in AGG + EXTRA if m in base}

    # ---------------------------------------------------------------- label dependence (Table 5)
    ld = label_dependence(Y)
    _save(pd.DataFrame([{"measure": k, "value": v} for k, v in ld.items()]), out, "table05_label_dependence")

    # ---------------------------------------------------------------- ablation
    ab = _load(results, "ablation")
    if ab is not None:
        rows = [{"model": "All-negative baseline", **{m: base_row[m] for m in AGG}}]
        for a in ORDER_ALGO:
            for comp in COMPONENTS:
                g = ab[(ab.algo == a) & (ab.component == comp)]
                rows.append({"model": g.config.iloc[0], **{m: g[m].mean() for m in AGG}})
        _save(pd.DataFrame(rows), out, "table06_ablation_aggregate")

        contrasts = [("SSA only", "Conventional", "07-08 SSA vs conventional"),
                     ("SSA + SMOTE", "SMOTE only", "09-10 SSA on SMOTE classifiers"),
                     ("SMOTE only", "Conventional", "11 SMOTE without SSA"),
                     ("SSA + SMOTE", "SSA only", "12 SMOTE on SSA classifiers")]
        rel = []
        for new, old, lab in contrasts:
            for a in ORDER_ALGO:
                gn = ab[(ab.algo == a) & (ab.component == new)]
                go = ab[(ab.algo == a) & (ab.component == old)]
                r = {"table": lab, "classifier": a, "contrast": f"{gn.config.iloc[0]} vs {go.config.iloc[0]}"}
                for m in AGG + EXTRA:
                    r[f"{m} (%)"] = relative_change(go[m].mean(), gn[m].mean(), lower_is_better=m in LOSS)
                rel.append(r)
        _save(pd.DataFrame(rel), out, "table07-12_relative_changes")

        tests = []
        for new, old, lab in contrasts:
            for a in ORDER_ALGO:
                gn = ab[(ab.algo == a) & (ab.component == new)].sort_values("fold")
                go = ab[(ab.algo == a) & (ab.component == old)].sort_values("fold")
                d, lo, hi, t, p = corrected_paired_test(go.micro_f1.values, gn.micro_f1.values)
                tests.append({"classifier": a, "comparison": f"{gn.config.iloc[0]} vs {go.config.iloc[0]}",
                              "mean_difference_micro_f1": d, "ci_low": lo, "ci_high": hi, "t": t, "p": p})
        T = pd.DataFrame(tests)
        T["p_holm"] = holm(T.p.values)
        T["significant_holm"] = T.p_holm < C.ALPHA
        _save(T, out, "table29_ablation_corrected_tests")

        avg = [{"configuration": comp,
                "subset_accuracy (%)": 100 * ab[ab.component == comp].groupby("algo").subset_accuracy.mean().mean(),
                **{m: ab[ab.component == comp].groupby("algo")[m].mean().mean() for m in AGG[1:]}}
               for comp in COMPONENTS]
        _save(pd.DataFrame(avg), out, "table36_ablation_component_averages")

    # ---------------------------------------------------------------- main comparison of strategies
    mn = _load(results, "main")
    if mn is not None:
        mn = _sorted(mn)
        keys = mn[["algo", "strategy", "config"]].drop_duplicates().values
        t13, t14, t16, t19, t20, t22 = [], [], [], [], [], []
        t13.append({"classifier": "All-negative", "strategy": "Baseline",
                    **{m: base_row[m] for m in ["subset_accuracy", "hamming_loss", "micro_f1", "macro_f1", "micro_precision", "micro_recall"]}})
        t14.append({"classifier": "All-negative", "strategy": "Baseline",
                    **{m: base_row[m] for m in ["macro_balanced_accuracy", "macro_ap", "macro_mcc"]}})
        for a, s, cfg in keys:
            g = mn[(mn.algo == a) & (mn.strategy == s)].sort_values("fold")
            lab = {"classifier": f"SSA-{a if a != 'KNN' else 'k-NN'}", "strategy": s}
            t13.append({**lab, **{m: g[m].mean() for m in ["subset_accuracy", "hamming_loss", "micro_f1", "macro_f1", "micro_precision", "micro_recall"]}})
            t14.append({**lab, **{m: g[m].mean() for m in ["macro_balanced_accuracy", "macro_ap", "macro_mcc"]}})
            t16.append({**lab, "micro_f1_fixed_0.5": g.fixed_micro_f1.mean(), "micro_f1_optimised": g.micro_f1.mean(),
                        "absolute_change": g.micro_f1.mean() - g.fixed_micro_f1.mean()})
            m_, s_, lo, hi = corrected_ci(g.micro_f1.values)
            t19.append({**lab, "micro_f1": m_, "sd": s_, "ci_95": f"[{lo:.4f}, {hi:.4f}]"})
            t20.append({**lab, "f1_diabetes": g.f1_diabetes.mean(), "ci_diabetes": _ci_str(g.f1_diabetes.values).split(" ", 1)[1],
                        "f1_cvd": g.f1_cvd.mean(), "ci_cvd": _ci_str(g.f1_cvd.values).split(" ", 1)[1]})
            t22.append({**lab, "threshold_diabetes": g.threshold_diabetes.mean(), "threshold_cvd": g.threshold_cvd.mean(),
                        "threshold_diabetes_range": f"{g.threshold_diabetes.min():.3f}-{g.threshold_diabetes.max():.3f}",
                        "threshold_cvd_range": f"{g.threshold_cvd.min():.3f}-{g.threshold_cvd.max():.3f}"})
        _save(pd.DataFrame(t13), out, "table13_strategies_threshold_metrics")
        t17 = [{"classifier": "All-negative", "strategy": "Baseline", **{m: base_row[m] for m in AGG}}]
        t18 = [{"classifier": "All-negative", "strategy": "Baseline", **{m: base_row[m] for m in EXTRA}}]
        for a, s, cfg in keys:
            g = mn[(mn.algo == a) & (mn.strategy == s)]
            lab = {"classifier": f"SSA-{a if a != 'KNN' else 'k-NN'}", "strategy": s}
            t17.append({**lab, **{m: g[m].mean() for m in AGG}})
            t18.append({**lab, **{m: g[m].mean() for m in EXTRA}})
        _save(pd.DataFrame(t17), out, "table17_aggregate_performance")
        _save(pd.DataFrame(t18), out, "table18_additional_metrics")
        _save(pd.DataFrame(t14), out, "table14_balanced_accuracy_ap_mcc")
        _save(pd.DataFrame(t16), out, "table16_fixed_vs_optimised_thresholds")
        _save(pd.DataFrame(t19), out, "table19_micro_f1_corrected_ci")
        _save(pd.DataFrame(t20), out, "table20_disease_specific_f1")

        # patient-level bootstrap and unclipped Nadeau-Bengio bounds (no normal approximation, no clipping)
        cache = os.path.join(results, "_cache")
        boot = []
        for a, s, cfg in keys:
            g = mn[(mn.algo == a) & (mn.strategy == s)].sort_values("fold")
            rows = [{**r, "_key": key_from_row(r)} for r in g.to_dict("records")]
            try:
                ys, yh = out_of_fold_predictions(rows, cache, n=len(Y))
            except (FileNotFoundError, ValueError) as e:
                print(f"bootstrap skipped for {cfg}: {e}")
                continue
            lab = {"classifier": f"SSA-{a if a != 'KNN' else 'k-NN'}", "strategy": s}
            rec = dict(lab)
            for j, name in enumerate(C.LABEL_NAMES):
                m_, _, lo_u, hi_u = corrected_ci(g[f"f1_{name}"].values, clip=None)
                b = bootstrap_f1(ys, yh, j)
                rec.update({f"{name}_fold_mean_f1": m_, f"{name}_nb_unclipped": f"[{lo_u:.4f}, {hi_u:.4f}]",
                            f"{name}_pooled_f1": b["pooled_f1"],
                            f"{name}_bootstrap_95ci": f"[{b['ci_low']:.4f}, {b['ci_high']:.4f}]"})
            boot.append(rec)
        if boot:
            _save(pd.DataFrame(boot), out, "table20b_f1_bootstrap_intervals")
        _save(pd.DataFrame(t22), out, "table22_mean_thresholds")
        br = []
        for lab, j in [("Diabetes", "diabetes"), ("Cardiovascular disease", "cvd"), ("Macro-average", "macro")]:
            b, a_ = mn[f"brier_{j}_before_calibration"].mean(), mn[f"brier_{j}_after_calibration"].mean()
            br.append({"disease": lab, "before_calibration": b, "after_calibration": a_,
                       "relative_reduction (%)": relative_change(b, a_, lower_is_better=True)})
        _save(pd.DataFrame(br), out, "table23_brier_scores")

    # ---------------------------------------------------------------- search budget 12 vs 30 (Table 21)
    bd = _load(results, "budget")
    if bd is not None:
        rows = []
        for a in ORDER_ALGO:
            for s in C.STRATEGIES:
                g12 = bd[(bd.algo == a) & (bd.strategy == s) & (bd.budget == 12)].sort_values("fold")
                g30 = bd[(bd.algo == a) & (bd.strategy == s) & (bd.budget == 30)].sort_values("fold")
                if len(g12) and len(g30):
                    d, lo, hi, t, p = corrected_paired_test(g12.micro_f1.values, g30.micro_f1.values)
                    rows.append({"classifier": f"SSA-{a if a != 'KNN' else 'k-NN'}", "strategy": s,
                                 "micro_f1_12": g12.micro_f1.mean(), "micro_f1_30": g30.micro_f1.mean(),
                                 "mean_difference": d, "ci_95": f"[{lo:.4f}, {hi:.4f}]", "p": p})
        B = pd.DataFrame(rows)
        if len(B):
            B["p_holm"] = holm(B.p.values)
            _save(B, out, "table21_budget_12_vs_30")

    # ---------------------------------------------------------------- sensitivity analysis
    se = _load(results, "sensitivity")
    if se is not None:
        rows, diffs = [], []
        for cfg in se.config.unique():
            s0 = se[(se.config == cfg) & (se.feature_set == "S0_full")].sort_values("fold")
            for fs in C.SENSITIVITY_SETS:
                g = se[(se.config == cfg) & (se.feature_set == fs)].sort_values("fold")
                rows.append({"configuration": cfg, "predictor_set": fs, "k": int(g.n_predictors.iloc[0]),
                             "micro_f1": _ci_str(g.micro_f1), "f1_diabetes": _ci_str(g.f1_diabetes),
                             "f1_cvd": _ci_str(g.f1_cvd), "ap_diabetes": g.ap_diabetes.mean()})
                if fs != "S0_full":
                    for m in ["micro_f1", "f1_diabetes", "f1_cvd", "ap_diabetes"]:
                        d, lo, hi, t, p = corrected_paired_test(s0[m].values, g[m].values)
                        diffs.append({"configuration": cfg, "contrast": f"{fs} - S0_full", "metric": m,
                                      "mean_difference": d, "ci_low": lo, "ci_high": hi, "p": p})
        _save(pd.DataFrame(rows), out, "table25-26_sensitivity_performance")
        D = pd.DataFrame(diffs)
        D["p_holm"] = np.nan
        for m, g in D.groupby("metric"):
            D.loc[g.index, "p_holm"] = holm(g.p.values)
        _save(D, out, "table27_sensitivity_paired_differences")

    # ---------------------------------------------------------------- reproducibility supplement
    frames = [d for d in (ab, mn, bd, se) if d is not None]
    if frames:
        allr = pd.concat(frames, ignore_index=True).drop_duplicates(["config", "budget", "feature_set", "fold"])
        part_cols = [c for c in allr.columns if c.startswith("n_") and c not in ("n_pop", "n_iter", "n_predictors", "n_selected", "n_evaluations")]
        P = allr.drop_duplicates("fold")[["fold"] + part_cols + [c for c in allr.columns if c.startswith("pos_")]]
        _save(P.sort_values("fold"), out, "supp_partition_sizes")
        sel = allr[allr.ssa].sort_values(["config", "budget", "feature_set", "fold"])
        _save(sel[["config", "budget", "feature_set", "fold", "seed", "n_selected", "selected_features", "hyperparameters",
                   "threshold_diabetes", "threshold_cvd", "ssa_fitness", "micro_f1"]], out, "supp_selections_per_fold")
        freq, subs = [], []
        for (cfg, b, fs), g in sel.groupby(["config", "budget", "feature_set"]):
            cnt = Counter(f for s in g.selected_features for f in s.split(";"))
            freq.append({"config": cfg, "budget": b, "feature_set": fs, "folds": len(g),
                         **{f: cnt.get(f, 0) for f in C.PREDICTORS}})
            sc = Counter(g.selected_features)
            subs.append({"config": cfg, "budget": b, "feature_set": fs, "distinct_subsets": len(sc),
                         "most_frequent_subset": sc.most_common(1)[0][0], "its_frequency": sc.most_common(1)[0][1],
                         "folds": len(g)})
        _save(pd.DataFrame(freq), out, "supp_feature_selection_frequency")
        _save(pd.DataFrame(subs), out, "supp_subset_frequency")

    versions = {"python": sys.version.split()[0], "platform": platform.platform()}
    for p in ["numpy", "pandas", "scipy", "scikit-learn", "imbalanced-learn", "joblib", "matplotlib"]:
        try:
            versions[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            pass
    json.dump(versions, open(os.path.join(out, "supp_software_versions.json"), "w"), indent=2)
    seeds = [{"purpose": "outer RepeatedStratifiedKFold", "seed": C.CV_SEED}] + \
            [{"purpose": f"3x2 outer fold {k}: inner split, SSA, SMOTE, classifiers", "seed": s} for k, s in enumerate(C.FOLD_SEEDS, 1)] + \
            [{"purpose": f"5x5 outer fold {k}: inner split, SSA, SMOTE, classifiers", "seed": s}
             for k, s in enumerate(C.DESIGN_FOLD_SEEDS["5x5"], 1)] + \
            [{"purpose": f"random-search experiment: search seed = fold seed + {o}", "seed": o} for o in C.SEARCH_SEED_OFFSETS]
    _save(pd.DataFrame(seeds), out, "supp_random_seeds")
    print(f"tables written to {out}")
