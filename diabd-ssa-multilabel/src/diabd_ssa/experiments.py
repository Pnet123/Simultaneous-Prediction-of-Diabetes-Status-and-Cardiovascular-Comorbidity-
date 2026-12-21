"""Experiment definitions and a parallel, resumable runner.

Every (configuration, predictor set, design, outer fold) evaluation is cached as JSON + NPZ under
results/_cache, keyed by its full specification, so configurations shared between experiments
(for example SSA-SMOTE BR in the ablation and in the main comparison) are computed once and an
interrupted run resumes where it stopped.

Experiments
-----------
ablation       3 classifiers x {conventional, SSA, SMOTE, SSA-SMOTE}, Binary Relevance, 3 x 2 CV (Section 3.7)
ablation_5x5   the same ablation under repeated 5 x 5 CV (Section 4.7.1)
main           3 classifiers x 5 strategies, SSA-SMOTE, 30 candidates (Sections 4.4-4.5)
budget         main with 12 and 30 candidate evaluations
sensitivity    SSA-SVM-CC and SSA-RF-BR on four predictor sets (Section 4.6)
random_search  untuned vs matched random search vs SSA, 3 search seeds per fold (Sections 3.7.1, 4.8)
"""
import hashlib
import json
import os
import time

import numpy as np
import pandas as pd
from joblib import Parallel, delayed

from . import config as C
from .data import load_diabd, outer_folds
from .metrics import multilabel_metrics
from .pipeline import run_fold

LABEL_ALGO = {"SVM": "SVM", "KNN": "k-NN", "RF": "RF"}
EXPERIMENTS = ["ablation", "ablation_5x5", "main", "budget", "sensitivity", "random_search"]


def spec(algo, strategy="BR", ssa=True, smote=True, budget=30, feature_set="S0_full", search=None,
         search_seed_offset=0, design="3x2"):
    """Specification of one configuration. search: "ssa", "random" or "none" (default from `ssa`)."""
    search = search or ("ssa" if ssa else "none")
    ssa = search != "none"                       # True for any tuned configuration
    pop, it = C.SSA_BUDGETS[budget]
    prefix = {"ssa": "SSA-", "random": "RS-", "none": ""}[search]
    if ssa and smote:
        name = f"{prefix}{LABEL_ALGO[algo]}-{strategy}"
    elif ssa:
        name = f"{prefix}{LABEL_ALGO[algo]}" + ("" if strategy == "BR" else f"-{strategy}")
    elif smote:
        name = f"{LABEL_ALGO[algo]}-SMOTE" + ("" if strategy == "BR" else f"-{strategy}")
    else:
        name = LABEL_ALGO[algo] + ("" if strategy == "BR" else f"-{strategy}")
    component = {(False, False): "Conventional", (True, False): "SSA only",
                 (False, True): "SMOTE only", (True, True): "SSA + SMOTE"}[(ssa, smote)]
    tuning = {"ssa": "SSA", "random": "Random", "none": "Untuned"}[search]
    return {"config": name, "algo": algo, "strategy": strategy, "ssa": ssa, "smote": smote,
            "budget": budget if ssa else 0, "n_pop": pop, "n_iter": it, "feature_set": feature_set,
            "component": component, "search": search, "tuning": tuning,
            "search_seed_offset": int(search_seed_offset), "design": design}


def experiment_specs(name):
    ablation = [(False, False), (True, False), (False, True), (True, True)]
    if name == "ablation":
        return [spec(a, "BR", ssa, sm) for a in C.CLASSIFIERS for ssa, sm in ablation]
    if name == "ablation_5x5":
        return [spec(a, "BR", ssa, sm, design="5x5") for a in C.CLASSIFIERS for ssa, sm in ablation]
    if name == "main":
        return [spec(a, s) for a in C.CLASSIFIERS for s in C.STRATEGIES]
    if name == "budget":
        return [spec(a, s, budget=b) for b in (12, 30) for a in C.CLASSIFIERS for s in C.STRATEGIES]
    if name == "sensitivity":
        return [spec(a, s, feature_set=f) for a, s in [("SVM", "CC"), ("RF", "BR")] for f in C.SENSITIVITY_SETS]
    if name == "random_search":
        out = []
        for a, s in C.RANDOM_SEARCH_CONFIGS:
            out.append(spec(a, s, search="none", smote=True))
            for off in C.SEARCH_SEED_OFFSETS:
                out += [spec(a, s, search="ssa", search_seed_offset=off),
                        spec(a, s, search="random", search_seed_offset=off)]
        return out
    raise ValueError(name)


def fold_seed(sp, fold):
    return C.DESIGN_FOLD_SEEDS[sp.get("design", "3x2")][fold - 1]


def _key(sp, fold):
    """Cache key. Fields added after the first release enter the key only when they differ from their
    defaults, so results cached by earlier versions remain valid."""
    base = {k: sp[k] for k in ("algo", "strategy", "ssa", "smote", "n_pop", "n_iter", "feature_set")}
    base |= {"fold": fold, "cv_seed": C.CV_SEED, "seed": fold_seed(sp, fold), "inner": C.INNER_FRACTIONS}
    if sp.get("search", "ssa" if sp["ssa"] else "none") == "random":
        base["search"] = "random"
    if int(sp.get("search_seed_offset", 0)):
        base["search_seed_offset"] = int(sp["search_seed_offset"])
    if sp.get("design", "3x2") != "3x2":
        base["design"] = sp["design"]
    return hashlib.sha1(json.dumps(base, sort_keys=True).encode()).hexdigest()[:16]


def key_from_row(r):
    """Cache key of a per-fold result row (as read back from per_fold.csv)."""
    ssa = bool(r["ssa"])
    search = r.get("search")
    design = r.get("design")
    offset = r.get("search_seed_offset")
    sp = {"algo": r["algo"], "strategy": r["strategy"], "ssa": ssa, "smote": bool(r["smote"]),
          "n_pop": int(r["n_pop"]), "n_iter": int(r["n_iter"]), "feature_set": r["feature_set"],
          "search": search if isinstance(search, str) else ("ssa" if ssa else "none"),
          "search_seed_offset": int(offset) if offset is not None and offset == offset else 0,
          "design": design if isinstance(design, str) else "3x2"}
    return _key(sp, int(r["fold"]))


def _run_one(sp, fold, X, Y, tr, te, cache_dir, feature_names):
    key = _key(sp, fold)
    jpath = os.path.join(cache_dir, key + ".json")
    if os.path.exists(jpath):
        return json.load(open(jpath))
    drop = C.SENSITIVITY_SETS.get(sp["feature_set"], [])
    keep = [j for j, f in enumerate(feature_names) if f not in drop]
    seed = fold_seed(sp, fold)
    t0 = time.time()
    res = run_fold(X[:, keep], Y, tr, te, algo=sp["algo"], strategy=sp["strategy"], seed=seed,
                   use_smote=sp["smote"], n_pop=sp["n_pop"], n_iter=sp["n_iter"],
                   feature_names=[feature_names[j] for j in keep], search=sp["search"],
                   search_seed=seed + sp["search_seed_offset"])
    arrays = res.pop("_test")
    np.savez_compressed(os.path.join(cache_dir, key + ".npz"), **arrays)
    row = {**sp, "fold": fold, "seed": seed, "n_predictors": len(keep), "runtime_s": round(time.time() - t0, 2), **res}
    row = {k: (float(v) if isinstance(v, (np.floating,)) else int(v) if isinstance(v, np.integer) else v)
           for k, v in row.items()}
    json.dump(row, open(jpath + ".tmp", "w"))
    os.replace(jpath + ".tmp", jpath)
    return row


def all_negative_baseline(Y, folds):
    rows = []
    for k, (tr, te) in enumerate(folds, 1):
        y = Y[te]
        m = multilabel_metrics(y, np.zeros_like(y), np.zeros(y.shape))
        rows.append({"config": "All-negative baseline", "component": "Baseline", "fold": k, **m})
    return pd.DataFrame(rows)


def design_folds(Y, design):
    k, r = C.CV_DESIGNS[design]
    return outer_folds(Y, n_splits=k, n_repeats=r)


def run_experiments(data_path, out_dir, experiments, n_jobs=-1, quick=False, verbose=10):
    """Run the named experiments; writes results/<experiment>/per_fold.csv for each."""
    X_df, Y = load_diabd(data_path)
    X, names = X_df.to_numpy(float), list(X_df.columns)
    folds = {d: design_folds(Y, d) for d in C.CV_DESIGNS}
    cache = os.path.join(out_dir, "_cache")
    os.makedirs(cache, exist_ok=True)
    all_negative_baseline(Y, folds["3x2"]).to_csv(os.path.join(out_dir, "baseline_per_fold.csv"), index=False)

    jobs = []
    for exp in experiments:
        for sp in experiment_specs(exp):
            if quick:                         # smoke-test budget
                sp = dict(sp, n_pop=2, n_iter=2)
            for k, (tr, te) in enumerate(folds[sp["design"]], 1):
                jobs.append((exp, sp, k, tr, te))
    unique = {}
    for exp, sp, k, tr, te in jobs:
        unique.setdefault(_key(sp, k), (sp, k, tr, te))
    print(f"{len(jobs)} evaluations requested, {len(unique)} unique; cache: {cache}")
    results = Parallel(n_jobs=n_jobs, verbose=verbose)(
        delayed(_run_one)(sp, k, X, Y, tr, te, cache, names) for sp, k, tr, te in unique.values())
    by_key = {_key(r_sp, r_k): r for (r_sp, r_k, _, _), r in zip(unique.values(), results)}
    for exp in experiments:
        # the cache is shared, so re-attach this experiment's own labels (name, component, budget)
        rows = [{**by_key[_key(sp, k)], **sp, "experiment": exp} for e, sp, k, _, _ in jobs if e == exp]
        d = os.path.join(out_dir, exp)
        os.makedirs(d, exist_ok=True)
        pd.DataFrame(rows).to_csv(os.path.join(d, "per_fold.csv"), index=False)
        print(f"wrote {d}/per_fold.csv ({len(rows)} rows)")
