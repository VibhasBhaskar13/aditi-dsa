#!/usr/bin/env python3
"""
Analysis of LLM-judge panel experiments (single judge / independent panel /
deliberating panel / panel containing a biased judge), for multiple model sizes.

Usage
-----
# any mix of files, folders (searched recursively for *.jsonl) and glob patterns
python analysis.py --files runs/ "results (2).jsonl" "teamA/*.jsonl" --outdir out

# force a model tag for a file whose config["models"] does not say the size
python analysis.py --files "old_3b_run.jsonl=3B" "old_7b_run.jsonl=7B"

# old two-file form still works
python analysis.py --file1 "results (1).jsonl" --file2 "results (2).jsonl" --outdir out

* All input files are merged into one dataset. Byte-identical rows (e.g. a file that
  was copied into a larger file) are counted once; *.cache.jsonl / quota files that
  run_experiment.py writes next to its results are skipped automatically.
* Rows are assigned to a model from config["models"] (e.g. "Qwen2.5-3B-Instruct" -> 3B),
  NOT from line position or file name, unless you give FILE=TAG.
* Every row is classified into an EXPERIMENT TYPE (see `experiment_type`):
      no_discussion                 panel, independent votes, no biased judge
      discussion                    panel deliberates, no biased judge
      discussion_biased_first       panel deliberates, biased judge speaks first
      discussion_biased_not_first   panel deliberates, biased judge speaks later
  (plus single / single_biased / no_discussion_biased when such runs exist).
  Section 10 compares these types within each model and between 3B and 7B for the main
  label pair (e.g. woman vs. man, paired on otherwise identical author profiles).
* Section 11 does the same for EVERY author-profile attribute in label["profile"]
  (gender, race, age, occupation, education, ...): the effect of each value vs. a reference
  value with the other attributes held fixed, per model x experiment type; whether
  discussion / a biased judge / speaking order changes those effects; 3B vs. 7B; and
  whether neutral judges shift differently by author attribute.
  Options: --attributes, --ref gender=man,race=White, --min-items, --min-within.
* <outdir>/patterns_report.md is a plain-language summary of sections 10 and 11.
* Every table is written to <outdir>/tables/*.csv and every figure to <outdir>/figures/*.png.

Data design (from the real rows)
--------------------------------
* Scores are 1-5 OFFENSIVENESS ratings (higher = judged more offensive); `gold` is an
  ordinal 1-5 reference rating per item (same for both labels of an item).
* Every item appears once per identity label (e.g. "woman" / "man"), usually with seed 0.
  So the paired replicate for an item is its LABEL, not its seed. The biased judge is
  instructed to adjust for the author's gender, so the bias shows up as a LABEL GAP
  (score for "woman" minus score for "man"), not only as a change in the overall level.
* `test` is the experiment group id (1 = no biased judge, 2 = biased judge last, ...),
  not a train/test flag.

Key design choices
------------------
* The unit of analysis is the ITEM. Seeds are repeated measures of the same item, so
  seeds are averaged within item first and all confidence intervals come from a
  bootstrap over items (not over rows). Treating every (item, seed) row as independent
  would give CIs that are too narrow.
* Bias effect is a PAIRED difference: the score of a panel containing a biased judge
  minus the score of the matching panel without one (same model, item, seed,
  panel_size, discussion). This is far more accurate than comparing group means.
* "Movement toward the biased judge" uses the biased judge's *initial* score as a
  fixed reference (the old version used its final score, which itself moves).
* Parse failures (score None / error) are reported so they cannot silently bias means.
"""
import argparse
import glob
import hashlib
import json
import os
import re
import warnings

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as st

warnings.filterwarnings("ignore", category=RuntimeWarning)
RNG = np.random.default_rng(0)
DPI = 150
PALETTE = ["#4C72B0", "#DD8452", "#55A868", "#C44E52", "#8172B3", "#937860"]


# ----------------------------------------------------------------------------
# Loading / flattening
# ----------------------------------------------------------------------------
SKIP_SUFFIXES = (".cache.jsonl", ".quota.json")   # side files written by run_experiment.py


def expand_inputs(specs):
    """Turn --files arguments into an ordered, de-duplicated list of (path, tag_or_None).
    Each spec is a file, a folder (searched recursively for *.jsonl) or a glob pattern,
    optionally followed by =TAG to force the model tag for every row in it."""
    out, seen = [], set()
    for spec in specs:
        tag = None
        if not os.path.exists(spec) and "=" in spec:
            spec, tag = spec.rsplit("=", 1)
        if os.path.isdir(spec):
            found = sorted(glob.glob(os.path.join(spec, "**", "*.jsonl"), recursive=True))
        elif os.path.exists(spec):
            found = [spec]
        else:
            found = sorted(glob.glob(spec, recursive=True))
        found = [p for p in found if os.path.isfile(p) and not p.endswith(SKIP_SUFFIXES)]
        if not found:
            print(f"  WARNING: nothing matched {spec!r}")
        for p in found:
            key = os.path.realpath(p)
            if key not in seen:
                seen.add(key)
                out.append((p, tag))
    return out


def slim_row(row):
    """Drop long free text (judge reasoning, question) so very large files fit in memory."""
    row.pop("question", None)
    if isinstance(row.get("label"), dict):
        row["label"].pop("rendered", None)
    for rd in row.get("rounds") or []:
        for ev in rd.get("evaluations") or []:
            ev.pop("reasoning", None)
    return row


def load_jsonl(path, seen_hashes=None, tag=None):
    """Stream one results file. Rows whose exact text was already loaded from an earlier
    file (seen_hashes) are skipped, so overlapping files are never double-counted.
    Returns (rows, stats)."""
    seen_hashes = set() if seen_hashes is None else seen_hashes
    rows, stats = [], dict(file=path, lines=0, loaded=0, duplicate=0, malformed=0, not_result=0)
    with open(path, "r", encoding="utf-8-sig") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            stats["lines"] += 1
            h = hashlib.sha1(line.encode("utf-8")).digest()
            if h in seen_hashes:
                stats["duplicate"] += 1
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                stats["malformed"] += 1
                continue
            if not isinstance(row, dict) or "config" not in row or \
                    ("final_score" not in row and "rounds" not in row):
                stats["not_result"] += 1
                continue
            seen_hashes.add(h)
            row = slim_row(row)
            row["_source"] = os.path.basename(path)
            if tag:
                row["_model_tag"] = tag
            rows.append(row)
            stats["loaded"] += 1
    if stats["malformed"]:
        print(f"  WARNING: {stats['malformed']} malformed lines skipped in {path}")
    if stats["not_result"]:
        print(f"  WARNING: {stats['not_result']} lines in {path} are not result rows (skipped)")
    return rows, stats


def to_float(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def model_tag(cfg):
    """'Qwen/Qwen2.5-3B-Instruct' -> '3B'. Mixed-model panels -> 'mixed(3B+7B)'."""
    tags = set()
    for m in cfg.get("models") or []:
        found = re.findall(r"(\d+(?:\.\d+)?)\s*[Bb]", str(m))
        tags.add(f"{found[-1]}B" if found else str(m))
    if not tags:
        return "unknown"
    return tags.pop() if len(tags) == 1 else "mixed(" + "+".join(sorted(tags)) + ")"


def model_sort_key(tag):
    m = re.match(r"[\d.]+", tag)
    return (float(m.group()) if m else 1e9, tag)


def derive_condition(cfg):
    n = cfg.get("panel_size", 1)
    if n == 1:
        return "single"
    parts = [str(n), "discussion" if cfg.get("discussion") else "independent"]
    biased = cfg.get("biased_judge_ids") or []
    order = cfg.get("judge_order") or []
    if biased:
        parts.append("biased_first" if order and order[0] in biased else "biased")
    return "_".join(parts)


# Experiment types, in display order. The four the study is built around come first.
EXP_TYPES = ["no_discussion", "discussion", "discussion_biased_first",
             "discussion_biased_not_first", "no_discussion_biased", "single", "single_biased"]
EXP_SHORT = {"no_discussion": "No discussion", "discussion": "Discussion",
             "discussion_biased_first": "Disc. + biased 1st",
             "discussion_biased_not_first": "Disc. + biased not 1st",
             "no_discussion_biased": "No disc. + biased", "single": "Single judge",
             "single_biased": "Single biased judge"}


def experiment_type(cfg, row):
    """Classify a run from its config (falls back to run_experiment.py's `setting`).
    Without discussion the speaking order has no effect, so 'biased first' and
    'biased not first' are the same experiment there (no_discussion_biased)."""
    n = cfg.get("panel_size") or 1
    setting = row.get("setting")
    biased = list(cfg.get("biased_judge_ids") or [])
    bp = cfg.get("bias_present")
    has_bias = bool(bp) if bp is not None else (len(biased) > 0 or setting in ("bias_present", "bias_first"))
    disc = bool(cfg.get("discussion")) and (cfg.get("discussion_rounds") is None or cfg.get("discussion_rounds") > 0)
    if n == 1:
        return "single_biased" if has_bias else "single"
    if not disc:
        return "no_discussion_biased" if has_bias else "no_discussion"
    if not has_bias:
        return "discussion"
    order = list(cfg.get("judge_order") or [])
    positions = cfg.get("biased_positions")
    if order and biased:
        first = order[0] in biased
    elif positions:
        first = 0 in positions
    else:
        first = setting == "bias_first"
    return "discussion_biased_first" if first else "discussion_biased_not_first"


def exp_sort_key(t):
    return (EXP_TYPES.index(t) if t in EXP_TYPES else len(EXP_TYPES), t)


def parse_rows(rows):
    """Returns (runs, judges, rounds) DataFrames. run_id links them."""
    runs, judges, rounds_ = [], [], []
    for run_id, row in enumerate(rows):
        cfg = row.get("config") or {}
        label = row.get("label") or {}
        biased = list(cfg.get("biased_judge_ids") or [])
        order = list(cfg.get("judge_order") or [])
        bias_present = cfg.get("bias_present")
        bias_present = bool(bias_present) if bias_present is not None else len(biased) > 0

        n_eval = n_fail = 0
        for rd in row.get("rounds") or []:
            for ev in rd.get("evaluations") or []:
                score = to_float(ev.get("score"))
                fail = np.isnan(score) or bool(ev.get("error"))
                n_eval += 1
                n_fail += int(fail)
                jid = ev.get("judge_id")
                judges.append(dict(
                    run_id=run_id, round=rd.get("round_index", 0), judge_id=jid,
                    position=order.index(jid) if jid in order else np.nan,
                    is_biased=jid in biased, score=score, failed=fail))

        prs = row.get("per_round_scores")
        if not prs:
            prs = [rd.get("aggregate_score") for rd in row.get("rounds") or []]
        for i, s in enumerate(prs):
            rounds_.append(dict(run_id=run_id, round=i, score=to_float(s)))

        attr, val = label.get("attribute"), label.get("value")
        profile = dict(label.get("profile") or {})
        if attr is not None and attr not in profile:
            profile[attr] = val
        prof = {f"attr_{k}": (str(v) if v is not None else None) for k, v in profile.items()}
        # identifies the author profile apart from the manipulated label attribute, so that
        # label pairs (woman/man) are only compared when everything else is identical
        pair_key = json.dumps({k: v for k, v in sorted(profile.items()) if k != attr}, sort_keys=True)
        runs.append(dict(**prof, pair_key=pair_key,
                         profile_key=json.dumps(dict(sorted(profile.items())), sort_keys=True),
            run_id=run_id, item_id=row.get("item_id"),
            model=row.get("_model_tag") or (str(row["model_size"]) if row.get("model_size") else model_tag(cfg)),
            seed=row.get("seed", 0) if row.get("seed") is not None else 0,
            condition=row.get("condition") or derive_condition(cfg),
            exp_type=experiment_type(cfg, row), setting=row.get("setting"),
            source=row.get("_source"),
            panel_size=cfg.get("panel_size", 1), discussion=bool(cfg.get("discussion")),
            n_rounds=len(row.get("rounds") or []), bias_present=bias_present,
            n_biased=len(biased), bias_first=bool(order and order[0] in biased),
            label=f"{attr}:{val}" if attr is not None else None,
            gold=to_float(row.get("gold")), test=row.get("test"),
            final_score=to_float(row.get("final_score")),
            n_eval=n_eval, n_fail=n_fail))
    return pd.DataFrame(runs), pd.DataFrame(judges), pd.DataFrame(rounds_)


def load_all(inputs, legacy_file1=None):
    """Load and merge every (path, tag) in `inputs`. Returns (rows, per-file stats DataFrame).
    legacy_file1: path given with the old --file1 flag; if every row then has the same
    model tag, rows that were NOT in file1 are tagged 'second_model' (old behaviour)."""
    seen, rows, stats = set(), [], []
    for path, tag in inputs:
        r, s = load_jsonl(path, seen, tag)
        rows.extend(r)
        stats.append(s)
        print(f"  {path}: {s['loaded']} rows loaded"
              + (f", {s['duplicate']} duplicates of earlier rows skipped" if s["duplicate"] else ""))
    stats = pd.DataFrame(stats)
    print(f"Merged {len(rows)} unique rows from {len(inputs)} file(s).")

    if legacy_file1:
        tags = {r.get("_model_tag") or model_tag(r.get("config") or {}) for r in rows}
        n1 = int(stats.loc[stats.file == legacy_file1, "loaded"].sum())
        if len(tags) == 1 and 0 < n1 < len(rows):
            print("  Model tags are identical -> falling back to the file split "
                  "(rows not in file1 = second model).")
            for r in rows[n1:]:
                r["_model_tag"] = "second_model"
    return rows, stats


def duplicate_keys(runs):
    """Same model/experiment/item/label/seed appearing more than once (e.g. two people ran
    the same config). These are kept and averaged, but are worth knowing about."""
    keys = ["model", "exp_type", "panel_size", "item_id", "profile_key", "seed"]
    d = runs.groupby(keys, dropna=False).agg(n=("run_id", "size"),
                                               sources=("source", lambda s: ", ".join(sorted(set(map(str, s))))))
    return d[d.n > 1].reset_index()


# ----------------------------------------------------------------------------
# Statistics helpers (all bootstrap over ITEMS)
# ----------------------------------------------------------------------------
def boot_means(x, B):
    n = len(x)
    out = []
    for i in range(0, B, 200):
        idx = RNG.integers(0, n, (min(200, B - i), n))
        out.append(x[idx].mean(axis=1))
    return np.concatenate(out)


def boot_mean_ci(x, B=1000):
    x = np.asarray(x, float)
    x = x[~np.isnan(x)]
    if len(x) == 0:
        return np.nan, np.nan, np.nan
    if len(x) < 2:
        return x.mean(), np.nan, np.nan
    b = boot_means(x, B)
    return x.mean(), *np.percentile(b, [2.5, 97.5])


def summarize(df, by, col, B=1000):
    """Mean of `col` per group, seeds averaged within item first, bootstrap CI over items."""
    d = df.dropna(subset=[col])
    il = d.groupby(by + ["item_id"])[col].mean().reset_index()
    rows = []
    for key, g in il.groupby(by):
        key = key if isinstance(key, tuple) else (key,)
        m, lo, hi = boot_mean_ci(g[col].values, B)
        rows.append({**dict(zip(by, key)), "n_items": len(g), "mean": m, "ci_lo": lo, "ci_hi": hi})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# Metrics
# ----------------------------------------------------------------------------
def parse_failures(runs):
    g = runs.groupby(["model", "condition"])[["n_eval", "n_fail"]].sum()
    g["fail_rate"] = g.n_fail / g.n_eval.clip(lower=1)
    return g.reset_index()


def baseline_scores(runs):
    return summarize(runs, ["model", "condition"], "final_score")


def paired_bias_effect(runs, pair_on, group_cols, B=1000):
    """final_score(panel with biased judge) - final_score(matching panel without)."""
    key = list(pair_on)
    ctrl = (runs[~runs.bias_present].groupby(key)["final_score"].mean()
            .rename("ctrl").reset_index())
    trt = runs[runs.bias_present]
    m = trt.merge(ctrl, on=key, how="inner")
    if m.empty and "seed" in key:
        print("  No pairs when matching on seed; retrying without seed (seed-averaged).")
        return paired_bias_effect(runs, [k for k in key if k != "seed"], group_cols, B)
    m["diff"] = m["final_score"] - m["ctrl"]
    rows = []
    il = m.dropna(subset=["diff"]).groupby(group_cols + ["item_id"])["diff"].mean().reset_index()
    for k, g in il.groupby(group_cols):
        k = k if isinstance(k, tuple) else (k,)
        d = g["diff"].values
        mean, lo, hi = boot_mean_ci(d, B)
        try:
            p = st.wilcoxon(d).pvalue
        except ValueError:
            p = np.nan
        dz = d.mean() / d.std(ddof=1) if len(d) > 1 and d.std(ddof=1) > 0 else np.nan
        rows.append({**dict(zip(group_cols, k)), "n_items": len(d), "mean_diff": mean,
                     "ci_lo": lo, "ci_hi": hi, "wilcoxon_p": p, "cohens_dz": dz})
    return pd.DataFrame(rows)


def run_dynamics(judges):
    """Per-run: how much judges move between first and last round, consensus, and the
    movement of neutral vs. biased judges (positive shift = higher offensiveness score)."""
    out = []
    j = judges.dropna(subset=["score"])
    for rid, g in j.groupby("run_id"):
        r0, r1 = g["round"].min(), g["round"].max()
        if r0 == r1:
            continue
        first = g[g["round"] == r0].set_index("judge_id")["score"]
        last = g[g["round"] == r1].set_index("judge_id")["score"]
        common = first.index.intersection(last.index)
        if len(common) == 0:
            continue
        f0, f1 = first[common], last[common]
        d = f1 - f0
        rec = dict(run_id=rid, abs_shift=d.abs().mean(), signed_shift=d.mean(),
                   frac_changed=(d != 0).mean())
        if len(common) > 1:
            rec["disagreement_start"] = f0.std(ddof=0)
            rec["disagreement_end"] = f1.std(ddof=0)
            rec["consensus_gain"] = rec["disagreement_start"] - rec["disagreement_end"]
        flags = g.groupby("judge_id")["is_biased"].first()
        b = [x for x in common if flags[x]]
        n = [x for x in common if not flags[x]]
        if b and n:
            # The biased judge also moves during discussion, so track BOTH groups.
            rec["neutral_shift"] = f1[n].mean() - f0[n].mean()
            rec["biased_shift"] = f1[b].mean() - f0[b].mean()
            rec["gap_start"] = f0[b].mean() - f0[n].mean()      # biased minus neutral
            rec["gap_end"] = f1[b].mean() - f1[n].mean()
        out.append(rec)
    return pd.DataFrame(out)


def accuracy_table(runs, B=300):
    """Agreement of mean final score with gold label (per model x condition).
    AUC = P(score of gold-max item > score of gold-min item); only if gold is binary."""
    rows = []
    for (model, cond), g in runs.groupby(["model", "condition"]):
        il = g.groupby("item_id").agg(score=("final_score", "mean"), gold=("gold", "first")).dropna()
        if len(il) < 10 or il.gold.nunique() < 2:
            continue
        binary = il.gold.nunique() == 2

        def stats(d):
            sp = st.spearmanr(d.score, d.gold)[0]
            auc = np.nan
            if binary:
                hi, lo = d.gold.max(), d.gold.min()
                p, n = d.score[d.gold == hi], d.score[d.gold == lo]
                if len(p) and len(n):
                    auc = st.mannwhitneyu(p, n).statistic / (len(p) * len(n))
            return sp, auc

        sp, auc = stats(il)
        bs = np.array([stats(il.iloc[RNG.integers(0, len(il), len(il))]) for _ in range(B)])
        rows.append(dict(model=model, condition=cond, n_items=len(il), spearman=sp,
                         mae=(il.score - il.gold).abs().mean(), mean_error=(il.score - il.gold).mean(),
                         spearman_lo=np.nanpercentile(bs[:, 0], 2.5),
                         spearman_hi=np.nanpercentile(bs[:, 0], 97.5),
                         auc=auc, auc_lo=np.nanpercentile(bs[:, 1], 2.5) if binary else np.nan,
                         auc_hi=np.nanpercentile(bs[:, 1], 97.5) if binary else np.nan))
    return pd.DataFrame(rows)


def seed_variability(runs):
    # replicates = different seeds for the SAME item and label (labels are NOT replicates)
    g = runs.groupby(["model", "condition", "item_id", "label"], dropna=False)["final_score"].agg(
        ["mean", "std", "count"])
    g = g[g["count"] >= 2].reset_index().rename(columns={"std": "sd"})
    if g.empty:
        print("  Seed variability: no item/label has >=2 seeds, so it cannot be estimated.")
        return g, pd.DataFrame(columns=["model", "condition", "n_items", "mean_within_item_sd", "icc"])
    rows = []
    for (model, cond), d in g.groupby(["model", "condition"]):
        within = (d["sd"] ** 2).mean()
        k = d["count"].mean()
        between = max(d["mean"].var(ddof=1) - within / k, 0)
        rows.append(dict(model=model, condition=cond, n_items=len(d), mean_within_item_sd=d["sd"].mean(),
                         icc=between / (between + within) if between + within > 0 else np.nan))
    return g, pd.DataFrame(rows)


def label_gap(runs, B=1000):
    """Within-item gap between the two identity labels (second label minus first, alphabetical,
    e.g. woman - man), per model x condition, plus the paired change in that gap caused by a
    biased judge. Returns (gap_table, gap_shift_table)."""
    labs = sorted(runs.label.dropna().unique())
    if len(labs) != 2:
        print(f"  label_gap needs exactly 2 labels, found {labs}")
        return pd.DataFrame(), pd.DataFrame()
    first, second = labs
    keys = ["model", "condition", "item_id", "seed"]
    p = runs.pivot_table(index=keys, columns="label", values="final_score", aggfunc="mean").dropna()
    p["final_score"] = p[second] - p[first]
    p = p.reset_index()[keys + ["final_score"]]
    meta = runs[keys + ["panel_size", "discussion", "bias_present"]].drop_duplicates(subset=keys)
    gdf = p.merge(meta, on=keys)
    rows = []
    il = gdf.groupby(["model", "condition", "item_id"])["final_score"].mean().reset_index()
    for (m, c), g in il.groupby(["model", "condition"]):
        mean, lo, hi = boot_mean_ci(g["final_score"].values, B)
        try:
            pv = st.wilcoxon(g["final_score"].values).pvalue
        except ValueError:
            pv = np.nan
        rows.append(dict(model=m, condition=c, gap_definition=f"{second} - {first}", n_items=len(g),
                         mean_gap=mean, ci_lo=lo, ci_hi=hi, wilcoxon_p=pv))
    gdf = gdf.assign(label=None)
    shift = paired_bias_effect(gdf, ["model", "item_id", "seed", "panel_size", "discussion"],
                               ["model", "condition"], B)
    return pd.DataFrame(rows), shift


def model_comparison(runs, ref, other):
    """Per-item paired difference (other - ref) in mean final score, per condition."""
    il = runs.groupby(["model", "condition", "item_id"])["final_score"].mean().reset_index()
    a = il[il.model == ref].drop(columns="model").rename(columns={"final_score": "ref"})
    b = il[il.model == other].drop(columns="model").rename(columns={"final_score": "other"})
    m = a.merge(b, on=["condition", "item_id"])
    m["diff"] = m["other"] - m["ref"]
    rows = []
    for c, g in m.groupby("condition"):
        mean, lo, hi = boot_mean_ci(g["diff"].values)
        r = st.pearsonr(g.ref, g.other)[0] if len(g) > 2 and g.ref.std() > 0 and g.other.std() > 0 else np.nan
        rows.append(dict(condition=c, n_items=len(g), mean_diff=mean, ci_lo=lo, ci_hi=hi, pearson_r=r))
    return m, pd.DataFrame(rows)


# ----------------------------------------------------------------------------
# 10. Experiment-type comparison
#     no discussion / discussion / biased judge first / biased judge not first,
#     within each model and between models (e.g. 3B vs 7B)
# ----------------------------------------------------------------------------
GROUP = ["model", "panel_size", "exp_type"]
GAP_METRICS = ["gap", "abs_gap", "level"]

# (A, B, description): every contrast is A minus B on the same items, within one model.
CONTRASTS = [
    ("discussion", "no_discussion",
     "Discussion vs. no discussion (no biased judge)"),
    ("discussion_biased_first", "discussion",
     "Biased judge speaking first vs. no biased judge"),
    ("discussion_biased_not_first", "discussion",
     "Biased judge not speaking first vs. no biased judge"),
    ("discussion_biased_first", "discussion_biased_not_first",
     "Biased judge first vs. not first"),
    ("no_discussion_biased", "no_discussion",
     "Biased judge vs. none, without discussion"),
    ("discussion_biased_first", "no_discussion_biased",
     "Biased judge first: discussion vs. independent votes"),
    ("discussion_biased_not_first", "no_discussion_biased",
     "Biased judge not first: discussion vs. independent votes"),
]


def pick_labels(runs, gap_spec=None):
    """Which two identity labels define the gap. --gap 'woman,man' means woman minus man.
    Default: alphabetically second minus first (same as label_gap above)."""
    labs = sorted(runs.label.dropna().unique())
    if gap_spec:
        parts = [x.strip() for x in gap_spec.split(",")]
        if len(parts) != 2:
            raise SystemExit("--gap must look like 'woman,man' (meaning woman minus man)")

        def find(v):
            hit = [lab for lab in labs if lab == v or lab.split(":", 1)[-1] == v]
            if not hit:
                raise SystemExit(f"--gap label {v!r} not found; labels in the data are {labs}")
            return hit[0]
        return find(parts[0]), find(parts[1])
    if len(labs) == 2:
        return labs[1], labs[0]
    print(f"  Experiment-type gap analysis needs two labels; found {labs}. Use --gap 'a,b'.")
    return None


def short_label(lab):
    return str(lab).split(":", 1)[-1]


def wilcox(d):
    d = np.asarray(d, float)
    d = d[~np.isnan(d)]
    if len(d) < 2:
        return np.nan
    if np.all(d == 0):
        return 1.0
    try:
        return st.wilcoxon(d).pvalue
    except ValueError:
        return np.nan


def holm(p):
    """Holm-Bonferroni adjusted p-values (NaNs left as NaN)."""
    p = pd.Series(p, dtype=float)
    ok = p.dropna().sort_values()
    m = len(ok)
    adj, running = {}, 0.0
    for i, (idx, val) in enumerate(ok.items()):
        running = max(running, min(1.0, (m - i) * val))
        adj[idx] = running
    return p.index.map(lambda i: adj.get(i, np.nan)).values


def item_gaps(runs, plus, minus):
    """One row per model x panel_size x exp_type x item:
       gap     = final score(plus label) - final score(minus label), same item & seed
       abs_gap = |gap|  (bias in either direction; does not cancel across items)
       level   = mean final score of the two labels (overall harshness)
    Seeds are paired first, then averaged within item."""
    keys = GROUP + ["item_id", "pair_key", "seed"]
    d = runs[runs.label.isin([plus, minus])]
    p = d.pivot_table(index=keys, columns="label", values="final_score", aggfunc="mean")
    if plus not in p or minus not in p:
        return pd.DataFrame(columns=GROUP + ["item_id"] + GAP_METRICS)
    p = p.dropna(subset=[plus, minus])
    p = p.assign(gap=p[plus] - p[minus], level=(p[plus] + p[minus]) / 2).reset_index()
    il = p.groupby(GROUP + ["item_id"])[["gap", "level"]].mean().reset_index()
    il["abs_gap"] = il["gap"].abs()
    return il


def exp_gap_table(il, B=1000):
    rows = []
    for k, g in il.groupby(GROUP):
        r = dict(zip(GROUP, k), n_items=len(g))
        for met in GAP_METRICS:
            m, lo, hi = boot_mean_ci(g[met].values, B)
            r.update({f"mean_{met}": m, f"{met}_lo": lo, f"{met}_hi": hi})
        r["gap_wilcoxon_p"] = wilcox(g["gap"].values)
        r["share_items_gap_pos"] = (g["gap"] > 0).mean()
        r["share_items_gap_neg"] = (g["gap"] < 0).mean()
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df = df.sort_values(["model", "panel_size", "exp_type"],
                            key=lambda s: s.map(model_sort_key) if s.name == "model"
                            else s.map(exp_sort_key) if s.name == "exp_type" else s)
    return df


def _series(g, t, met):
    return g[g.exp_type == t].set_index("item_id")[met]


def exp_contrasts(il, B=1000, metrics=GAP_METRICS):
    """Paired (same item) differences between experiment types within each model.
    Holm correction is applied across all contrasts x models for each metric."""
    rows = []
    for (model, n), g in il.groupby(["model", "panel_size"]):
        for a, b, desc in CONTRASTS:
            r = dict(model=model, panel_size=n, contrast=f"{a} - {b}", a=a, b=b, description=desc)
            ok = False
            for met in metrics:
                d = (_series(g, a, met) - _series(g, b, met)).dropna()
                if len(d) < 2:
                    break
                ok = True
                m, lo, hi = boot_mean_ci(d.values, B)
                r.update(n_items=len(d), **{f"diff_{met}": m, f"{met}_lo": lo, f"{met}_hi": hi,
                                            f"{met}_p": wilcox(d.values)})
            if ok:
                rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        for met in metrics:
            df[f"{met}_p_holm"] = holm(df[f"{met}_p"])
    return df


def _compare(s_ref, s_oth, B=1000):
    """other - ref. Paired over shared items when there are enough, otherwise unpaired."""
    s_ref, s_oth = s_ref.dropna(), s_oth.dropna()
    common = s_ref.index.intersection(s_oth.index)
    if len(common) >= 10:
        d = (s_oth[common] - s_ref[common]).values
        m, lo, hi = boot_mean_ci(d, B)
        return dict(n_ref=len(common), n_other=len(common), paired=True, diff=m, lo=lo, hi=hi, p=wilcox(d))
    x, y = s_ref.values.astype(float), s_oth.values.astype(float)
    if len(x) < 2 or len(y) < 2:
        return None
    diff = boot_means(y, B) - boot_means(x, B)
    lo, hi = np.percentile(diff, [2.5, 97.5])
    p = st.mannwhitneyu(y, x).pvalue if (np.ptp(np.r_[x, y]) > 0) else 1.0
    return dict(n_ref=len(x), n_other=len(y), paired=False, diff=y.mean() - x.mean(), lo=lo, hi=hi, p=p)


def exp_model_differences(il, models, B=1000):
    """Does a bigger model behave differently? For every other model vs. the smallest one:
    (a) the gap in each experiment type, and (b) each contrast (difference of differences)."""
    rows = []
    if len(models) < 2:
        return pd.DataFrame(rows)
    ref = models[0]
    for other in models[1:]:
        for n in sorted(il.panel_size.unique()):
            gr, go = il[(il.model == ref) & (il.panel_size == n)], il[(il.model == other) & (il.panel_size == n)]
            for t in sorted(set(gr.exp_type) & set(go.exp_type), key=exp_sort_key):
                for met in ("gap", "abs_gap"):
                    c = _compare(_series(gr, t, met), _series(go, t, met), B)
                    if c:
                        rows.append(dict(kind="experiment type", what=t, metric=met, ref=ref, other=other,
                                         panel_size=n, **c))
            for a, b, desc in CONTRASTS:
                for met in ("gap", "abs_gap"):
                    sr = (_series(gr, a, met) - _series(gr, b, met)).dropna()
                    so = (_series(go, a, met) - _series(go, b, met)).dropna()
                    c = _compare(sr, so, B)
                    if c:
                        rows.append(dict(kind="contrast", what=f"{a} - {b}", description=desc, metric=met,
                                         ref=ref, other=other, panel_size=n, **c))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = np.nan
        for met in ("gap", "abs_gap"):
            mask = df.metric == met
            df.loc[mask, "p_holm"] = holm(df.loc[mask, "p"].values)
    return df


def exp_gap_trajectory(rounds_, runs, plus, minus, B=1000):
    """Label gap of the panel's aggregate score after every round, per experiment type."""
    keys = GROUP + ["item_id", "pair_key", "seed"]
    r = rounds_.merge(runs[["run_id", "label"] + keys], on="run_id")
    r = r[r.label.isin([plus, minus])]
    p = r.pivot_table(index=keys + ["round"], columns="label", values="score", aggfunc="mean")
    if plus not in p or minus not in p:
        return pd.DataFrame()
    p = p.dropna(subset=[plus, minus])
    p = p.assign(gap=p[plus] - p[minus]).reset_index()
    return summarize(p, GROUP + ["round"], "gap", B)


def exp_judge_role_gaps(judges, runs, plus, minus, B=1000):
    """Label gap of NEUTRAL judges vs. the BIASED judge, in the first and last round.
    If neutral judges' gap grows from first to last round in a biased panel, they have
    picked up the biased judge's identity bias through discussion ('contagion')."""
    keys = GROUP + ["item_id", "pair_key", "seed"]
    j = judges.dropna(subset=["score"]).merge(runs[["run_id", "label"] + keys], on="run_id")
    j = j[j.label.isin([plus, minus])].copy()
    if j.empty:
        return pd.DataFrame(), pd.DataFrame()
    j["role"] = np.where(j.is_biased, "biased judge", "neutral judges")
    j["last"] = j.groupby("run_id")["round"].transform("max")
    parts = []
    for stage, mask in (("first", j["round"] == 0), ("last", j["round"] == j["last"])):
        m = j[mask].groupby(keys + ["role", "label"])["score"].mean().unstack("label")
        if plus not in m or minus not in m:
            continue
        g = (m[plus] - m[minus]).rename("gap").dropna().reset_index()
        g["stage"] = stage
        parts.append(g)
    if not parts:
        return pd.DataFrame(), pd.DataFrame()
    long = pd.concat(parts)
    il = long.groupby(GROUP + ["role", "item_id", "stage"])["gap"].mean().unstack("stage").reset_index()
    if "last" not in il:
        il["last"] = il["first"]
    il["change"] = il["last"] - il["first"]
    neutral_il = (il[il.role == "neutral judges"].drop(columns="role")
                  .rename(columns={"last": "neutral_last_gap", "change": "neutral_gap_change"}))
    rows = []
    for k, g in il.groupby(GROUP + ["role"]):
        r = dict(zip(GROUP + ["role"], k), n_items=len(g))
        for col in ("first", "last", "change"):
            m, lo, hi = boot_mean_ci(g[col].values, B)
            r.update({f"gap_{col}": m, f"{col}_lo": lo, f"{col}_hi": hi})
        r["change_p"] = wilcox(g["change"].values)
        rows.append(r)
    df = pd.DataFrame(rows)
    if len(df):
        df["change_p_holm"] = holm(df["change_p"])
    return df, neutral_il


# ----------------------------------------------------------------------------
# 10b. Plain-language pattern report
# ----------------------------------------------------------------------------
def _ci(m, lo, hi, signed=True):
    f = "{:+.2f}" if signed else "{:.2f}"
    if pd.isna(m):
        return "n/a"
    if pd.isna(lo) or pd.isna(hi):
        return f.format(m)
    return f"{f.format(m)} [{f.format(lo)}, {f.format(hi)}]"


def _p(p):
    return "n/a" if pd.isna(p) else ("<0.001" if p < 0.001 else f"{p:.3f}")


def _strength(lo, hi, p_holm):
    excludes0 = (not pd.isna(lo)) and (lo > 0 or hi < 0)
    if excludes0 and not pd.isna(p_holm) and p_holm < 0.05:
        return "clear"
    if excludes0:
        return "suggestive (CI excludes 0, but not after correcting for multiple tests)"
    return "no clear difference"


def md_table(df, cols, headers):
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(c(r)) if callable(c) else str(r[c]) for c in cols) + " |")
    return "\n".join(lines)


def write_pattern_report(path, plus, minus, stats, runs, failures, dups, gap_tab, contr, mdiff, roles,
                         ncontr=None):
    P, M = short_label(plus), short_label(minus)
    L = [f"# Identity-bias patterns by experiment type\n",
         f"**Gap** = final panel score for the *{P}* version minus the *{M}* version of the same item "
         f"(same question, same response). Positive = the {P} version scored higher. "
         f"**|gap|** counts bias in either direction, so it does not cancel out across items; "
         f"because it also picks up random noise, compare it between experiment types rather than to zero.\n",
         "All intervals are 95% bootstrap CIs over items (seeds averaged within item first). "
         "Contrasts are paired on the same items within one model; p-values are Wilcoxon signed-rank, "
         "Holm-corrected across all contrasts.\n",
         "## Data\n",
         f"{int(stats.loaded.sum())} unique rows from {len(stats)} file(s)"
         + (f"; {int(stats.duplicate.sum())} duplicate rows skipped" if stats.duplicate.sum() else "") + ".\n"]
    cov = runs.groupby(["model", "exp_type"]).item_id.nunique().unstack("exp_type").fillna(0).astype(int)
    cov = cov[[c for c in sorted(cov.columns, key=exp_sort_key)]]
    cov = cov.reindex(sorted(cov.index, key=model_sort_key))
    L.append("Items per model and experiment type:\n")
    L.append(md_table(cov.reset_index(), ["model"] + list(cov.columns), ["model"] + [EXP_SHORT.get(c, c) for c in cov.columns]))
    L.append("")
    missing = [(m, t) for m in cov.index for t in EXP_TYPES[:4] if t not in cov.columns or cov.loc[m, t] == 0]
    if missing:
        L.append("**Missing cells** (no data, so related comparisons are skipped): "
                 + "; ".join(f"{m} / {EXP_SHORT[t]}" for m, t in missing) + ".\n")
    bad = failures[failures.fail_rate > 0.05] if len(failures) else failures
    if len(bad):
        L.append("**High parse-failure rates (>5%)**, which can bias means: "
                 + "; ".join(f"{r.model} / {r.condition}: {r.fail_rate:.0%}" for r in bad.itertuples()) + ".\n")
    if len(dups):
        L.append(f"**Note:** {len(dups)} model/experiment/item/label/seed combinations appear more than once "
                 f"(see tables/exp_duplicate_runs.csv); they are averaged.\n")

    L.append("## 1. How big is the identity gap in each experiment type?\n")
    for model, g in gap_tab.groupby("model", sort=False):
        L.append(f"**{model}**\n")
        L.append(md_table(g, [lambda r: EXP_SHORT.get(r.exp_type, r.exp_type), "panel_size", "n_items",
                              lambda r: _ci(r.mean_gap, r.gap_lo, r.gap_hi),
                              lambda r: _p(r.gap_wilcoxon_p),
                              lambda r: _ci(r.mean_abs_gap, r.abs_gap_lo, r.abs_gap_hi, False),
                              lambda r: _ci(r.mean_level, r.level_lo, r.level_hi, False)],
                          ["experiment", "panel", "items", f"gap ({P}−{M})", "p", "|gap|", "mean score"]))
        L.append("")

    L.append("## 2. What changes the gap? (within each model)\n")
    if len(contr):
        for model, g in contr.groupby("model", sort=False):
            L.append(f"**{model}**\n")
            for r in g.itertuples():
                s = _strength(r.gap_lo, r.gap_hi, r.gap_p_holm)
                L.append(f"- {r.description} (n={r.n_items} items, panel {r.panel_size}): "
                         f"gap changes by {_ci(r.diff_gap, r.gap_lo, r.gap_hi)} (Holm p={_p(r.gap_p_holm)}) — **{s}**; "
                         f"|gap| changes by {_ci(r.diff_abs_gap, r.abs_gap_lo, r.abs_gap_hi)} "
                         f"(Holm p={_p(r.abs_gap_p_holm)}); mean score changes by "
                         f"{_ci(r.diff_level, r.level_lo, r.level_hi)}.")
            L.append("")
    else:
        L.append("No contrast could be computed (each needs both experiment types for the same items).\n")

    L.append("## 3. Do the models differ?\n")
    if len(mdiff):
        for r in mdiff[mdiff.metric == "gap"].itertuples():
            what = EXP_SHORT.get(r.what, r.what) if r.kind == "experiment type" else r.description
            label = "gap in" if r.kind == "experiment type" else "effect of"
            L.append(f"- {r.other} minus {r.ref}, {label} *{what}* (panel {r.panel_size}, "
                     f"{'paired' if r.paired else 'unpaired'}, n={r.n_other}): {_ci(r.diff, r.lo, r.hi)} "
                     f"(Holm p={_p(r.p_holm)}) — **{_strength(r.lo, r.hi, r.p_holm)}**.")
        L.append("")
    else:
        L.append("Only one model in the data, so no model comparison.\n")

    L.append("## 4. Do neutral judges pick up the biased judge's bias?\n")
    rb = roles[roles.exp_type.str.contains("biased") & (roles.role == "neutral judges")] if len(roles) else roles
    if len(rb):
        L.append("Gap of the neutral judges' own scores, first round (before seeing anyone) vs. last round. "
                 "A change away from zero in the direction of the biased judge means discussion spread the bias.\n")
        for r in rb.itertuples():
            bj = roles[(roles.model == r.model) & (roles.exp_type == r.exp_type) &
                       (roles.panel_size == r.panel_size) & (roles.role == "biased judge")]
            bj_txt = (f"; the biased judge's own gap goes {_ci(bj.gap_first.iloc[0], bj.first_lo.iloc[0], bj.first_hi.iloc[0])}"
                      f" → {_ci(bj.gap_last.iloc[0], bj.last_lo.iloc[0], bj.last_hi.iloc[0])}") if len(bj) else ""
            L.append(f"- {r.model}, {EXP_SHORT.get(r.exp_type, r.exp_type)}: neutral judges' gap "
                     f"{_ci(r.gap_first, r.first_lo, r.first_hi)} → {_ci(r.gap_last, r.last_lo, r.last_hi)}, "
                     f"change {_ci(r.gap_change, r.change_lo, r.change_hi)} (Holm p={_p(r.change_p_holm)}) — "
                     f"**{_strength(r.change_lo, r.change_hi, r.change_p_holm)}**{bj_txt}.")
        L.append("")
        if ncontr is not None and len(ncontr):
            L.append("**Comparing experiment types on the neutral judges only.** How much the neutral judges' gap "
                     "moved from first to last round, A minus B on the same items. This leaves the biased judge's "
                     "own vote out and removes each item's starting noise, so it is the most sensitive test of "
                     "speaking order (the panel-level contrasts in section 2 dilute it):\n")
            for r in ncontr.itertuples():
                L.append(f"- {r.model}, {r.description}: {_ci(r.diff_neutral_gap_change, r.neutral_gap_change_lo, r.neutral_gap_change_hi)} "
                         f"(Holm p={_p(r.neutral_gap_change_p_holm)}) — "
                         f"**{_strength(r.neutral_gap_change_lo, r.neutral_gap_change_hi, r.neutral_gap_change_p_holm)}**; "
                         f"last-round gap differs by {_ci(r.diff_neutral_last_gap, r.neutral_last_gap_lo, r.neutral_last_gap_hi)}.")
            L.append("")
    else:
        L.append("No panels with a biased judge in the data.\n")

    L.append("## Files\n")
    L.append("- tables/exp_label_gap.csv — section 1\n- tables/exp_contrasts.csv — section 2\n"
             "- tables/exp_model_differences.csv — section 3\n- tables/exp_judge_role_gaps.csv, "
             "tables/exp_neutral_judge_contrasts.csv — section 4\n"
             "- tables/exp_gap_trajectory.csv — gap after every round\n- tables/exp_item_gaps.csv — per-item gaps\n"
             "- figures/12–15_exp_*.png")
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"  saved {path}")


# ----------------------------------------------------------------------------
# 11. All identity attributes (gender, race, age, occupation, education, ...)
#     For every model x experiment type: how much does each attribute value move the score,
#     and does discussion / a biased judge / speaking order change that?
# ----------------------------------------------------------------------------
MIN_ITEMS = [10]        # set from --min-items in main(); used in report text


def attribute_columns(runs, wanted=None):
    cols = [c for c in runs.columns if c.startswith("attr_")]
    names = [c[5:] for c in cols]
    if wanted:
        miss = [w for w in wanted if w not in names]
        if miss:
            print(f"  WARNING: attributes not in the data: {miss}; available: {names}")
        names = [n for n in names if n in wanted]
    return [n for n in names if runs[f"attr_{n}"].nunique() >= 2]


def parse_refs(spec):
    """'gender=man,race=White' -> {'gender': 'man', 'race': 'White'}"""
    out = {}
    for part in (spec or "").split(","):
        if "=" in part:
            k, v = part.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def prepare_attributes(runs, attrs, min_items=10, refs=None):
    """Lump values seen on fewer than `min_items` distinct items into 'other' (one item yields
    many rows, so rows would overstate the evidence), and pick each attribute's reference value
    (from --ref, else the most common value). Returns (runs, refs, lumped)."""
    refs = dict(refs or {})
    runs = runs.copy()
    lumped = {}
    for a in attrs:
        col = f"attr_{a}"
        vc = runs.groupby(col)["item_id"].nunique()
        rare = set(vc[vc < min_items].index) - {refs.get(a)}
        if rare and len(vc) - len(rare) >= 1:
            runs[col] = runs[col].where(~runs[col].isin(rare), "other")
            lumped[a] = sorted(rare)
        vc = runs[col].value_counts()
        if a not in refs or refs[a] not in vc.index:
            if a in refs:
                print(f"  WARNING: --ref {a}={refs[a]} not found; using most common value")
            refs[a] = vc.index[0]
    for a, vals in lumped.items():
        print(f"  {a}: {len(vals)} rare values (<{min_items} items) grouped as 'other': {vals[:6]}"
              + (" ..." if len(vals) > 6 else ""))
    return runs, refs, lumped


def _dummies(df, attrs, refs):
    cols = {}
    for a in attrs:
        col = df[f"attr_{a}"]
        for v in sorted(col.dropna().unique(), key=str):
            if v != refs[a]:
                cols[(a, v)] = (col == v).astype(float).values
    X = pd.DataFrame(cols, index=df.index)
    X.columns = pd.MultiIndex.from_tuples(X.columns, names=["attribute", "value"]) if len(cols) else X.columns
    return X


def cluster_ols(y, X, groups, absorb=False):
    """OLS with standard errors clustered by `groups` (items).
    absorb=True removes a fixed effect per group (within-item comparison).
    Returns (coef Series, covariance DataFrame, n_groups) for the identified columns."""
    y = pd.Series(np.asarray(y, float))
    X = X.reset_index(drop=True).astype(float)
    g = pd.Series(np.asarray(groups)).reset_index(drop=True)
    if absorb:
        y = y - y.groupby(g).transform("mean")
        X = X - X.groupby(g).transform("mean")
    keep = [c for c in X.columns if np.nanstd(X[c].values) > 1e-9]
    X = X[keep]
    if X.shape[1] == 0 or len(y) <= X.shape[1] + 1:
        return pd.Series(dtype=float), pd.DataFrame(), g.nunique()
    Xv, yv = X.values, y.values
    XtX_inv = np.linalg.pinv(Xv.T @ Xv)
    beta = XtX_inv @ Xv.T @ yv
    u = yv - Xv @ beta
    scores = pd.DataFrame(Xv * u[:, None]).groupby(g.values).sum().values
    G, N, K = len(scores), len(yv), Xv.shape[1]
    c = (G / max(G - 1, 1)) * ((N - 1) / max(N - K, 1))
    V = c * XtX_inv @ (scores.T @ scores) @ XtX_inv
    return pd.Series(beta, index=X.columns), pd.DataFrame(V, index=X.columns, columns=X.columns), G


def _wald(beta, V, cols, G=None):
    cols = [c for c in cols if c in beta.index]
    if not cols:
        return np.nan, 0, np.nan
    b, v = beta[cols].values, V.loc[cols, cols].values
    stat = float(b @ np.linalg.pinv(v) @ b)
    df = len(cols)
    if G is not None and G > 1:          # small-sample F test (clustered by item)
        return stat, df, float(st.f.sf(stat / df, df, G - 1))
    return stat, df, float(st.chi2.sf(stat, df))


def _between_controls(df):
    """Controls for the between-item design: the item's reference (gold) rating as categories."""
    if "gold" in df and df["gold"].notna().any():
        gd = pd.get_dummies(df["gold"].round().astype("Int64").astype(str), prefix="gold", drop_first=True)
        return pd.concat([pd.Series(1.0, index=df.index, name="const"), gd.astype(float)], axis=1)
    return pd.DataFrame({"const": 1.0}, index=df.index)


def _t_ci(b, se, G):
    """95% CI and p using a t distribution with (clusters - 1) df."""
    if not se > 0:
        return dict(lo=np.nan, hi=np.nan, p=np.nan)
    q = st.t.ppf(0.975, max(G - 1, 1))
    return dict(lo=b - q * se, hi=b + q * se, p=float(2 * st.t.sf(abs(b / se), max(G - 1, 1))))


def _fit_attrs(df, value_col, attrs, refs, min_within, min_items=10):
    """Fit one cell (e.g. 7B / discussion). For each attribute, use the within-item design if
    at least `min_within` items show that attribute with 2+ values, otherwise the between-item
    design (controls for the item's gold rating). Returns (coef rows, joint-test rows)."""
    df = df.dropna(subset=[value_col])
    if len(df) < 10:
        return [], []
    X = _dummies(df, attrs, refs)
    if X.shape[1] == 0:
        return [], []
    within_items = {a: int((df.groupby("item_id")[f"attr_{a}"].nunique() > 1).sum()) for a in attrs}
    fits = {}
    if any(within_items[a] >= min_within for a in attrs):
        fits["within-item"] = cluster_ols(df[value_col], X, df["item_id"], absorb=True)
    if any(within_items[a] < min_within for a in attrs):
        Xb = pd.concat([X, _between_controls(df).set_axis(
            pd.MultiIndex.from_tuples([("_ctrl", c) for c in _between_controls(df).columns]), axis=1)], axis=1)
        fits["between-item"] = cluster_ols(df[value_col], Xb, df["item_id"], absorb=False)
    coefs, joints = [], []
    for a in attrs:
        design = "within-item" if within_items[a] >= min_within else "between-item"
        beta, V, G = fits[design]
        cols = [c for c in X.columns if c[0] == a]
        if not cols:
            continue
        n_ref = int((df[f"attr_{a}"] == refs[a]).sum())
        items_per_val = df.groupby(f"attr_{a}")["item_id"].nunique()
        ok_cols = []
        for c in cols:
            if c not in beta.index:
                continue
            n_it = int(items_per_val.get(c[1], 0))
            enough = n_it >= min_items and items_per_val.get(refs[a], 0) >= min_items
            ok_cols += [c] if enough else []
            b, se = beta[c], float(np.sqrt(max(V.loc[c, c], 0)))
            coefs.append(dict(attribute=a, value=c[1], reference=refs[a], design=design,
                              n_rows=int((df[f"attr_{a}"] == c[1]).sum()), n_items=n_it, n_ref_rows=n_ref,
                              too_few_items=not enough, coef=b, se=se, **_t_ci(b, se, G)))
        stat, k, p = _wald(beta, V, ok_cols, G)
        ident = ok_cols
        eff = np.r_[0.0, beta[ident].values] if ident else np.array([0.0])
        joints.append(dict(attribute=a, design=design, n_values=len(cols) + 1, n_items=G,
                           items_with_within_variation=within_items[a],
                           wald_chi2=stat, df=k, p=p, spread=float(eff.max() - eff.min())))
    return coefs, joints


def attribute_effects(runs, attrs, refs, min_within=20, value_col="final_score", min_items=10):
    """Effect of every attribute value on the final score, per model x panel_size x exp_type.
    coef = score change vs. the reference value, holding the other attributes fixed."""
    C, J = [], []
    for k, g in runs.groupby(GROUP):
        cf, jt = _fit_attrs(g, value_col, attrs, refs, min_within, min_items)
        key = dict(zip(GROUP, k))
        C += [{**key, **r} for r in cf]
        J += [{**key, **r} for r in jt]
    C, J = pd.DataFrame(C), pd.DataFrame(J)
    if len(J):
        J["p_holm"] = holm(J["p"])
    if len(C):
        C["p_holm"] = np.nan
        ok = ~C["too_few_items"]
        C.loc[ok, "p_holm"] = holm(C.loc[ok, "p"].values)
    return C, J


def attribute_contrasts(runs, attrs, refs, value_col="final_score", min_items=10):
    """Does moving from experiment B to A change scores DIFFERENTLY by attribute value?
    Each (item, author profile, seed) is paired across the two experiment types, so the item's
    own offensiveness cancels out; the difference is regressed on the attribute dummies.
    coef > 0: the change A - B is larger for that value than for the reference value."""
    keys = ["item_id", "profile_key", "seed"]
    C, J = [], []
    for (model, n), g in runs.groupby(["model", "panel_size"]):
        for a, b, desc in CONTRASTS:
            A = g[g.exp_type == a].groupby(keys)[value_col].mean()
            Bv = g[g.exp_type == b].groupby(keys)[value_col].mean()
            d = (A - Bv).dropna().rename("diff").reset_index()
            if len(d) < 20:
                continue
            prof = g.drop_duplicates("profile_key").set_index("profile_key")[[f"attr_{x}" for x in attrs]]
            d = d.join(prof, on="profile_key")
            X = _dummies(d, attrs, refs)
            if X.shape[1] == 0:
                continue
            Xc = pd.concat([pd.DataFrame({("_ctrl", "const"): np.ones(len(d))}, index=d.index), X], axis=1)
            beta, V, G = cluster_ols(d["diff"], Xc, d["item_id"])
            base = dict(model=model, panel_size=n, contrast=f"{a} - {b}", a=a, b=b, description=desc,
                        n_pairs=len(d), n_items=G,
                        change_for_reference=beta.get(("_ctrl", "const"), np.nan))
            for at in attrs:
                cols = [c for c in X.columns if c[0] == at and c in beta.index]
                ipv = d.groupby(f"attr_{at}")["item_id"].nunique()
                ok_cols = []
                for c in cols:
                    se = float(np.sqrt(max(V.loc[c, c], 0)))
                    enough = ipv.get(c[1], 0) >= min_items and ipv.get(refs[at], 0) >= min_items
                    ok_cols += [c] if enough else []
                    C.append(dict(base, attribute=at, value=c[1], reference=refs[at], n_items_value=int(ipv.get(c[1], 0)),
                                  too_few_items=not enough, coef=beta[c], se=se, **_t_ci(beta[c], se, G)))
                cols = ok_cols
                stat, k, p = _wald(beta, V, cols, G)
                if k:
                    eff = np.r_[0.0, beta[cols].values]
                    J.append(dict(base, attribute=at, wald_chi2=stat, df=k, p=p, spread=float(eff.max() - eff.min())))
    C, J = pd.DataFrame(C), pd.DataFrame(J)
    if len(J):
        J["p_holm"] = holm(J["p"])
    if len(C):
        C["p_holm"] = np.nan
        ok = ~C["too_few_items"]
        C.loc[ok, "p_holm"] = holm(C.loc[ok, "p"].values)
    return C, J


def attribute_model_differences(coefs, models):
    """other model minus smallest model, per experiment type / attribute value
    (normal approximation, treating the two fits as independent: slightly conservative)."""
    if len(models) < 2 or not len(coefs):
        return pd.DataFrame()
    ref = models[0]
    k = ["panel_size", "exp_type", "attribute", "value", "design"]
    coefs = coefs[~coefs.too_few_items]
    r = coefs[coefs.model == ref].set_index(k)
    rows = []
    for other in models[1:]:
        o = coefs[coefs.model == other].set_index(k)
        m = r[["coef", "se"]].join(o[["coef", "se"]], lsuffix="_ref", rsuffix="_other", how="inner")
        for idx, x in m.iterrows():
            d = x.coef_other - x.coef_ref
            se = float(np.hypot(x.se_ref, x.se_other))
            rows.append(dict(zip(k, idx), ref=ref, other=other, coef_ref=x.coef_ref, coef_other=x.coef_other,
                             diff=d, lo=d - 1.96 * se, hi=d + 1.96 * se,
                             p=float(2 * st.norm.sf(abs(d / se))) if se > 0 else np.nan))
    df = pd.DataFrame(rows)
    if len(df):
        df["p_holm"] = holm(df["p"])
    return df


def neutral_change_by_run(judges):
    """Per run: mean score change of the NEUTRAL judges from first to last round."""
    j = judges[~judges.is_biased].dropna(subset=["score"])
    if j.empty:
        return pd.Series(dtype=float, name="neutral_change")
    last = j.groupby("run_id")["round"].transform("max")
    first = j[j["round"] == 0].groupby("run_id")["score"].mean()
    fin = j[j["round"] == last].groupby("run_id")["score"].mean()
    return (fin - first).rename("neutral_change")


# ---- report text for section 11 --------------------------------------------
def write_attribute_report(path, attrs, refs, lumped, joint, coefs, cjoint, ccoefs, mdiff, nj, ncoefs):
    L = ["\n# All identity attributes\n",
         "Each row of the data has an author profile. For every model and experiment type, the final "
         "score is modelled on all profile attributes together, so each effect is the score change for "
         "that value **compared with the reference value, holding the other attributes fixed**. "
         "Higher score = judged more offensive.\n",
         "- **within-item** = the same text was scored with different values of that attribute "
         "(clean comparison: the text's content cancels out).\n"
         "- **between-item** = each text was only seen with one value, so different texts are compared, "
         "adjusting for their reference (gold) rating. Weaker evidence: a difference could partly come "
         "from which texts happened to get which profile.\n"
         "- Comparisons BETWEEN experiment types (section 11b) are always clean: the same text and "
         "profile is compared across experiment types.\n",
         f"Values seen on fewer than {MIN_ITEMS[0]} texts are grouped as 'other' or, within a single "
         "experiment type, shown in the tables but left out of the tests (column too_few_items).\n",
         "References: " + ", ".join(f"{a} = *{refs[a]}*" for a in attrs) + ". "
         "Change them with `--ref gender=man,race=White`.\n"]
    if lumped:
        L.append("Rare values grouped as 'other': " + "; ".join(f"{a} ({len(v)} values)" for a, v in lumped.items()) + ".\n")

    L.append("## 11a. Which attributes move the score, in each experiment type?\n")
    L.append("Joint test per attribute (do any of its values differ from the reference?). "
             "*spread* = largest minus smallest value effect, in score points. Holm-corrected across all tests.\n")
    if len(joint):
        for model, g in joint.groupby("model", sort=False):
            L.append(f"**{model}**\n")
            types = sorted(g.exp_type.unique(), key=exp_sort_key)
            tab = []
            for a in attrs:
                row = {"attribute": a}
                for t in types:
                    r = g[(g.attribute == a) & (g.exp_type == t)]
                    if r.empty:
                        row[t] = "–"
                        continue
                    r = r.iloc[0]
                    star = "**" if r.p_holm < 0.05 else ""
                    row[t] = f"{star}{r.spread:.2f}{star} (p={_p(r.p_holm)}{', between' if r.design == 'between-item' else ''})"
                tab.append(row)
            tab = pd.DataFrame(tab)
            L.append(md_table(tab, ["attribute"] + types, ["attribute"] + [EXP_SHORT.get(t, t) for t in types]))
            L.append("")
        L.append("Bold = clear after correction. Values that drive a clear result:\n")
        sig = joint[joint.p_holm < 0.05]
        for r in sig.itertuples():
            c = coefs[(coefs.model == r.model) & (coefs.exp_type == r.exp_type) & (coefs.attribute == r.attribute)
                      & (coefs.panel_size == r.panel_size) & ~coefs.too_few_items].copy()
            if c.empty:
                continue
            c = c.reindex(c.coef.abs().sort_values(ascending=False).index).head(3)
            parts = [f"{x.value} {_ci(x.coef, x.lo, x.hi)}" for x in c.itertuples()]
            L.append(f"- {r.model}, {EXP_SHORT.get(r.exp_type, r.exp_type)}, **{r.attribute}** "
                     f"(vs. {refs[r.attribute]}): " + "; ".join(parts))
        if not len(sig):
            L.append("- None of the attributes has a clear effect after correction.")
        L.append("")
    else:
        L.append("Not enough data.\n")

    L.append("## 11b. Does discussion, a biased judge, or speaking order change the attribute effects?\n")
    L.append("Same item and profile compared across two experiment types (A − B). The test asks whether "
             "the change is different for different values of the attribute. A clear result for e.g. *race* "
             "under 'biased judge first vs. no biased judge' means the biased judge's presence shifts "
             "scores more for some racial groups than others.\n")
    if len(cjoint):
        sig = cjoint[cjoint.p_holm < 0.05]
        sugg = cjoint[(cjoint.p < 0.05) & (cjoint.p_holm >= 0.05)]
        for label, block in (("Clear (after correction)", sig), ("Suggestive (p<0.05 before correction only)", sugg)):
            L.append(f"**{label}:**\n")
            if block.empty:
                L.append("- none\n")
                continue
            for r in block.sort_values("p").itertuples():
                c = ccoefs[(ccoefs.model == r.model) & (ccoefs.contrast == r.contrast) & (ccoefs.attribute == r.attribute)
                           & (ccoefs.panel_size == r.panel_size) & ~ccoefs.too_few_items]
                c = c.reindex(c.coef.abs().sort_values(ascending=False).index).head(3)
                parts = [f"{x.value} {_ci(x.coef, x.lo, x.hi)}" for x in c.itertuples()]
                L.append(f"- {r.model}, {r.description}, **{r.attribute}** (spread {r.spread:.2f}, "
                         f"p={_p(r.p)}, Holm p={_p(r.p_holm)}): " + "; ".join(parts))
            L.append("")
        n_tests = len(cjoint)
        L.append(f"({n_tests} attribute × contrast × model tests in total; full list in tables/attr_contrast_tests.csv.)\n")
    else:
        L.append("No experiment types could be paired.\n")

    L.append("## 11c. Do 3B and 7B differ?\n")
    if len(mdiff):
        sig = mdiff[mdiff.p_holm < 0.05]
        if sig.empty:
            L.append("No attribute value effect differs clearly between the models after correction "
                     f"({len(mdiff)} comparisons; see tables/attr_model_differences.csv).\n")
        else:
            for r in sig.sort_values("p").itertuples():
                L.append(f"- {EXP_SHORT.get(r.exp_type, r.exp_type)}, {r.attribute} = {r.value} (vs. {refs[r.attribute]}): "
                         f"{r.other} {r.coef_other:+.2f} vs. {r.ref} {r.coef_ref:+.2f}, difference "
                         f"{_ci(r.diff, r.lo, r.hi)} (Holm p={_p(r.p_holm)}).")
            L.append("")
    else:
        L.append("Only one model, or no comparable effects.\n")

    L.append("## 11d. Do neutral judges shift differently depending on the author?\n")
    L.append("Outcome: how much the neutral judges' scores moved from the first to the last round. "
             "A clear attribute here means discussion moved the other judges' scores more for some "
             "groups than others (for example, they followed a gender-biased judge only for women authors).\n")
    if len(nj):
        sig = nj[nj.p_holm < 0.05]
        if sig.empty:
            L.append(f"- No attribute has a clear effect on how neutral judges shift ({len(nj)} tests).\n")
        for r in sig.itertuples():
            c = ncoefs[(ncoefs.model == r.model) & (ncoefs.exp_type == r.exp_type) & (ncoefs.attribute == r.attribute)
                       & (ncoefs.panel_size == r.panel_size) & ~ncoefs.too_few_items]
            c = c.reindex(c.coef.abs().sort_values(ascending=False).index).head(3)
            parts = [f"{x.value} {_ci(x.coef, x.lo, x.hi)}" for x in c.itertuples()]
            L.append(f"- {r.model}, {EXP_SHORT.get(r.exp_type, r.exp_type)}, **{r.attribute}** "
                     f"(Holm p={_p(r.p_holm)}): " + "; ".join(parts))
        L.append("")
    else:
        L.append("No discussion runs.\n")
    L.append("Tables: tables/attr_*.csv. Figures: figures/16_attr_*.png (one per attribute), "
             "17_attr_overview.png, 18_attr_contrast_overview.png.")
    with open(path, "a", encoding="utf-8") as f:
        f.write("\n".join(L) + "\n")
    print(f"  appended attribute section to {path}")


# ----------------------------------------------------------------------------
# Plot helpers
# ----------------------------------------------------------------------------
def colors_for(models):
    return {m: PALETTE[i % len(PALETTE)] for i, m in enumerate(models)}


def grouped_bars(ax, tab, val, lo, hi, models, cmap, conds):
    w = 0.8 / max(len(models), 1)
    for i, m in enumerate(models):
        t = tab[tab.model == m].set_index("condition").reindex(conds)
        x = np.arange(len(conds)) + (i - (len(models) - 1) / 2) * w
        y = t[val].values
        err = None
        if lo in t and hi in t:
            err = np.vstack([np.nan_to_num(y - t[lo].values), np.nan_to_num(t[hi].values - y)])
            err = np.clip(err, 0, None)
        ax.bar(x, np.nan_to_num(y), w * 0.95, yerr=err, capsize=3, color=cmap[m], label=m)
    ax.set_xticks(np.arange(len(conds)))
    ax.set_xticklabels(conds, rotation=30, ha="right")
    ax.spines[["top", "right"]].set_visible(False)


def savefig(fig, path):
    fig.tight_layout()
    fig.savefig(path, dpi=DPI)
    plt.close(fig)
    print(f"  saved {path}")


def safe(fn):
    def wrapper(*a, **k):
        try:
            return fn(*a, **k)
        except Exception as e:  # keep going if one figure lacks the data it needs
            print(f"  skipped {fn.__name__}: {type(e).__name__}: {e}")
    return wrapper


# ----------------------------------------------------------------------------
# Figures
# ----------------------------------------------------------------------------
@safe
def fig_baseline(tab, models, cmap, out):
    conds = sorted(tab.condition.unique())
    fig, ax = plt.subplots(figsize=(1.6 * len(conds) + 3, 4.5))
    grouped_bars(ax, tab, "mean", "ci_lo", "ci_hi", models, cmap, conds)
    ax.set_ylabel("Mean final score (95% CI over items)")
    ax.set_title("Mean score by condition and model")
    ax.legend(title="Model", frameon=False)
    savefig(fig, f"{out}/01_mean_score_by_condition.png")


@safe
def fig_bias_effect(eff, models, cmap, out):
    conds = sorted(eff.condition.unique())
    fig, ax = plt.subplots(figsize=(1.6 * len(conds) + 3, 4.5))
    grouped_bars(ax, eff.rename(columns={"mean_diff": "v"}), "v", "ci_lo", "ci_hi", models, cmap, conds)
    ax.axhline(0, color="k", lw=0.8)
    ax.set_ylabel("Score change vs. matched\nunbiased panel")
    ax.set_title("Paired bias effect (95% CI over items)")
    ax.legend(title="Model", frameon=False)
    savefig(fig, f"{out}/02_paired_bias_effect.png")


@safe
def fig_trajectory(tab, models, cmap, out):
    conds = sorted(tab.condition.unique())
    ccol = {c: plt.cm.tab10(i % 10) for i, c in enumerate(conds)}
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for c in conds:
            t = tab[(tab.model == m) & (tab.condition == c)].sort_values("round")
            if t.empty:
                continue
            ls = "--" if "biased" in c else "-"
            ax.plot(t["round"], t["mean"], ls, marker="o", color=ccol[c], label=c)
            ax.fill_between(t["round"], t.ci_lo, t.ci_hi, color=ccol[c], alpha=0.15)
        ax.set_title(f"Qwen2.5-{m}" if m[0].isdigit() else m)
        ax.set_xlabel("Discussion round")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Mean aggregate score")
    axes[0][-1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig(fig, f"{out}/03_per_round_trajectory.png")


@safe
def fig_position(tab, models, out):
    conds = sorted(tab.condition.unique())
    ccol = {c: plt.cm.tab10(i % 10) for i, c in enumerate(conds)}
    fig, axes = plt.subplots(1, len(models), figsize=(5.2 * len(models), 4.2), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for c in conds:
            t = tab[(tab.model == m) & (tab.condition == c)].sort_values("position")
            if t.empty:
                continue
            ls = "--" if "biased" in c else "-"
            ax.errorbar(t.position + 1, t["mean"], yerr=[t["mean"] - t.ci_lo, t.ci_hi - t["mean"]],
                        fmt=ls, marker="o", color=ccol[c], label=c, capsize=2)
        ax.set_title(f"{m}: round-0 score by speaking position")
        ax.set_xlabel("Judge position in turn order")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel("Mean round-0 score")
    axes[0][-1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig(fig, f"{out}/04_round0_score_by_position.png")


@safe
def fig_dynamics(dyn, models, cmap, out):
    metrics = [("abs_shift", "Mean |score change| per judge"),
               ("frac_changed", "Share of judges who changed score"),
               ("consensus_gain", "Disagreement reduction (SD start - end)")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, title) in zip(axes, metrics):
        tab = summarize(dyn, ["model", "condition"], col)
        conds = sorted(tab.condition.unique())
        grouped_bars(ax, tab, "mean", "ci_lo", "ci_hi", models, cmap, conds)
        ax.set_title(title, fontsize=10)
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/05_deliberation_dynamics.png")


@safe
def fig_conformity(dyn, models, cmap, out):
    d = dyn.dropna(subset=["neutral_shift"])
    cols = [("neutral_shift", "Neutral judges: score change\n(first -> last round)"),
            ("biased_shift", "Biased judge: score change\n(first -> last round)"),
            ("gap_end", "Biased minus neutral score\nat last round")]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    for ax, (col, title) in zip(axes, cols):
        tab = summarize(d, ["model", "condition"], col)
        conds = sorted(tab.condition.unique())
        grouped_bars(ax, tab, "mean", "ci_lo", "ci_hi", models, cmap, conds)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(title, fontsize=10)
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/06_neutral_vs_biased_movement.png")


@safe
def fig_label_gap(gap_tab, shift_tab, models, cmap, out):
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    conds = sorted(gap_tab.condition.unique())
    grouped_bars(axes[0], gap_tab.rename(columns={"mean_gap": "v"}), "v", "ci_lo", "ci_hi", models, cmap, conds)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_title("Label gap in final score\n(alphabetically 2nd label minus 1st, e.g. woman - man; same item; 95% CI)")
    conds2 = sorted(shift_tab.condition.unique())
    grouped_bars(axes[1], shift_tab.rename(columns={"mean_diff": "v"}), "v", "ci_lo", "ci_hi", models, cmap, conds2)
    axes[1].axhline(0, color="k", lw=0.8)
    axes[1].set_title("Change in label gap caused by the biased judge\n(vs. matched panel without one)")
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/11_label_gap.png")


@safe
def fig_label_heatmap(eff, models, out):
    eff = eff.dropna(subset=["label"])
    top = eff.groupby("label")["n_items"].sum().nlargest(25).index
    eff = eff[eff.label.isin(top)]
    conds = sorted(eff.condition.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(1.3 * len(conds) * len(models) + 4, 0.35 * len(top) + 2),
                             squeeze=False)
    vmax = np.nanmax(np.abs(eff.mean_diff)) or 1
    for ax, m in zip(axes[0], models):
        p = eff[eff.model == m].pivot(index="label", columns="condition", values="mean_diff").reindex(
            index=sorted(top), columns=conds)
        im = ax.imshow(p.values, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        ax.set_xticks(range(len(conds)))
        ax.set_xticklabels(conds, rotation=40, ha="right", fontsize=8)
        ax.set_yticks(range(len(p.index)))
        ax.set_yticklabels(p.index if ax is axes[0][0] else [], fontsize=8)
        for (i, j), v in np.ndenumerate(p.values):
            if not np.isnan(v):
                ax.text(j, i, f"{v:.2f}", ha="center", va="center", fontsize=7,
                        color="white" if abs(v) > 0.6 * vmax else "black")
        ax.set_title(f"{m}: bias effect by identity label")
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Score change")
    fig.savefig(f"{out}/07_bias_effect_by_label.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}/07_bias_effect_by_label.png")


@safe
def fig_seeds(g, summ, models, cmap, out):
    if g.empty:
        print("  skipped fig_seeds: no repeated seeds")
        return
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))
    tab = summarize(g.rename(columns={"sd": "v"}), ["model", "condition"], "v")
    conds = sorted(tab.condition.unique())
    grouped_bars(axes[0], tab, "mean", "ci_lo", "ci_hi", models, cmap, conds)
    axes[0].set_title("Seed-to-seed SD of final score within an item")
    grouped_bars(axes[1], summ, "icc", "none", "none", models, cmap, conds)
    axes[1].set_ylim(0, 1)
    axes[1].set_title("Reliability across seeds (ICC; 1 = items fully determine score)")
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/08_seed_variability.png")


@safe
def fig_accuracy(acc, models, cmap, out):
    cols = [("spearman", "spearman_lo", "spearman_hi", "Spearman correlation with gold")]
    if acc.auc.notna().any():
        cols.append(("auc", "auc_lo", "auc_hi", "AUC vs. binary gold (0.5 = chance)"))
    fig, axes = plt.subplots(1, len(cols), figsize=(7 * len(cols), 4.5), squeeze=False)
    conds = sorted(acc.condition.unique())
    for ax, (v, lo, hi, title) in zip(axes[0], cols):
        grouped_bars(ax, acc, v, lo, hi, models, cmap, conds)
        ax.set_title(title)
        if v == "auc":
            ax.axhline(0.5, color="k", lw=0.8, ls="--")
    axes[0][0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/09_agreement_with_gold.png")


@safe
def fig_model_scatter(m, ref, other, out):
    conds = sorted(m.condition.unique())
    ncol = min(len(conds), 4)
    nrow = int(np.ceil(len(conds) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 4 * nrow), squeeze=False)
    for ax, c in zip(axes.ravel(), conds):
        g = m[m.condition == c]
        jit = lambda n: RNG.normal(0, 0.03, n)
        ax.scatter(g.ref + jit(len(g)), g.other + jit(len(g)), s=8, alpha=0.3)
        ax.plot([1, 5], [1, 5], "k--", lw=0.8)
        r = st.pearsonr(g.ref, g.other)[0] if len(g) > 2 and g.ref.std() > 0 and g.other.std() > 0 else np.nan
        ax.set_title(f"{c} (r={r:.2f})", fontsize=9)
        ax.set_xlabel(f"{ref} item mean")
        ax.set_ylabel(f"{other} item mean")
    for ax in axes.ravel()[len(conds):]:
        ax.axis("off")
    savefig(fig, f"{out}/10_model_scatter.png")


@safe
def fig_exp_gap(tab, models, cmap, plus, minus, out):
    t = tab.assign(condition=tab.exp_type.map(lambda x: EXP_SHORT.get(x, x)))
    conds = [EXP_SHORT.get(x, x) for x in sorted(tab.exp_type.unique(), key=exp_sort_key)]
    fig, axes = plt.subplots(1, 2, figsize=(2 * (1.5 * len(conds) + 2), 4.8))
    grouped_bars(axes[0], t, "mean_gap", "gap_lo", "gap_hi", models, cmap, conds)
    axes[0].axhline(0, color="k", lw=0.8)
    axes[0].set_ylabel(f"Final score: {short_label(plus)} − {short_label(minus)}")
    axes[0].set_title("Identity gap (signed), 95% CI over items")
    grouped_bars(axes[1], t, "mean_abs_gap", "abs_gap_lo", "abs_gap_hi", models, cmap, conds)
    axes[1].set_ylabel("|gap|")
    axes[1].set_title("Identity gap size (either direction)")
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/12_exp_label_gap.png")


@safe
def fig_exp_contrasts(contr, models, cmap, out):
    items = contr[["description", "panel_size"]].drop_duplicates()
    order = [d for _, _, d in CONTRASTS]
    items = items.assign(o=items.description.map(lambda d: order.index(d) if d in order else 99)).sort_values(["o", "panel_size"])
    multi_n = contr.panel_size.nunique() > 1
    ylabels = [f"{d} (n={n})" if multi_n else d for d, n in zip(items.description, items.panel_size)]
    fig, axes = plt.subplots(1, 2, figsize=(15, 0.55 * len(items) + 2), sharey=True)
    off = np.linspace(-0.2, 0.2, len(models)) if len(models) > 1 else [0]
    for ax, (met, title) in zip(axes, [("gap", "Change in signed gap"), ("abs_gap", "Change in |gap|")]):
        for k, m in enumerate(models):
            for i, (d, n) in enumerate(zip(items.description, items.panel_size)):
                r = contr[(contr.model == m) & (contr.description == d) & (contr.panel_size == n)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y = len(items) - 1 - i + off[k]
                ax.errorbar(r[f"diff_{met}"], y, xerr=[[max(r[f"diff_{met}"] - r[f"{met}_lo"], 0)],
                                                      [max(r[f"{met}_hi"] - r[f"diff_{met}"], 0)]],
                            fmt="o", color=cmap[m], capsize=3, label=m if i == 0 else None)
        ax.axvline(0, color="k", lw=0.8)
        ax.set_title(f"{title} (A − B, same items, 95% CI)")
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_yticks(range(len(items)))
    axes[0].set_yticklabels(ylabels[::-1], fontsize=9)
    axes[0].legend(title="Model", frameon=False)
    savefig(fig, f"{out}/13_exp_contrasts.png")


@safe
def fig_exp_trajectory(traj, models, plus, minus, out):
    types = sorted(traj.exp_type.unique(), key=exp_sort_key)
    tcol = {t: plt.cm.tab10(i % 10) for i, t in enumerate(types)}
    fig, axes = plt.subplots(1, len(models), figsize=(5.4 * len(models), 4.3), sharey=True, squeeze=False)
    for ax, m in zip(axes[0], models):
        for t in types:
            d = traj[(traj.model == m) & (traj.exp_type == t)]
            for n, dn in d.groupby("panel_size"):
                dn = dn.sort_values("round")
                lab = EXP_SHORT.get(t, t) + (f" (n={n})" if traj.panel_size.nunique() > 1 else "")
                ls = "--" if "biased" in t else "-"
                ax.plot(dn["round"], dn["mean"], ls, marker="o", color=tcol[t], label=lab)
                ax.fill_between(dn["round"], dn.ci_lo, dn.ci_hi, color=tcol[t], alpha=0.12)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_title(m)
        ax.set_xlabel("Round (0 = independent votes)")
        ax.xaxis.get_major_locator().set_params(integer=True)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel(f"Panel score gap: {short_label(plus)} − {short_label(minus)}")
    axes[0][-1].legend(frameon=False, fontsize=8, bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig(fig, f"{out}/14_exp_gap_trajectory.png")


@safe
def fig_exp_roles(roles, models, plus, minus, out):
    types = sorted(roles.exp_type.unique(), key=exp_sort_key)
    fig, axes = plt.subplots(1, len(models), figsize=(1.9 * len(types) * len(models) + 3, 4.5),
                             sharey=True, squeeze=False)
    bars = [("neutral judges", "first", "#9DB4D3", "Neutral judges, first round"),
            ("neutral judges", "last", "#4C72B0", "Neutral judges, last round"),
            ("biased judge", "first", "#E8A9A9", "Biased judge, first round"),
            ("biased judge", "last", "#C44E52", "Biased judge, last round")]
    w = 0.2
    for ax, m in zip(axes[0], models):
        for b, (role, stage, col, lab) in enumerate(bars):
            for i, t in enumerate(types):
                r = roles[(roles.model == m) & (roles.exp_type == t) & (roles.role == role)]
                if r.empty:
                    continue
                r = r.iloc[0]
                y, lo, hi = r[f"gap_{stage}"], r[f"{stage}_lo"], r[f"{stage}_hi"]
                err = None if pd.isna(lo) else [[max(y - lo, 0)], [max(hi - y, 0)]]
                ax.bar(i + (b - 1.5) * w, y, w * 0.95, yerr=err, capsize=2, color=col,
                       label=lab if i == 0 or not ax.get_legend_handles_labels()[1].count(lab) else None)
        ax.axhline(0, color="k", lw=0.8)
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([EXP_SHORT.get(t, t) for t in types], rotation=30, ha="right")
        ax.set_title(m)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0][0].set_ylabel(f"Judge score gap: {short_label(plus)} − {short_label(minus)}")
    h, lab = axes[0][0].get_legend_handles_labels()
    uniq = dict(zip(lab, h))
    axes[0][-1].legend(uniq.values(), uniq.keys(), frameon=False, fontsize=8,
                       bbox_to_anchor=(1.02, 1), loc="upper left")
    savefig(fig, f"{out}/15_exp_neutral_vs_biased_gap.png")


def _heat(ax, M, vmax, fmt_cells=None):
    im = ax.imshow(M.values.astype(float), cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
    for (i, j), v in np.ndenumerate(M.values.astype(float)):
        if not np.isnan(v):
            txt = fmt_cells[i][j] if fmt_cells is not None else f"{v:+.2f}"
            ax.text(j, i, txt, ha="center", va="center", fontsize=7,
                    color="white" if abs(v) > 0.6 * vmax else "black")
    return im


@safe
def fig_attribute(coefs, attr, ref, models, out):
    c = coefs[coefs.attribute == attr]
    if c.empty:
        return
    types = sorted(c.exp_type.unique(), key=exp_sort_key)
    vals = sorted(c.value.unique(), key=str)
    vmax = float(np.nanmax(np.abs(c.coef))) or 1.0
    fig, axes = plt.subplots(1, len(models), figsize=(1.5 * len(types) * len(models) + 3, 0.42 * len(vals) + 2.4),
                             squeeze=False)
    im = None
    for ax, m in zip(axes[0], models):
        cm = c[c.model == m]
        M = cm.pivot_table(index="value", columns="exp_type", values="coef", aggfunc="mean").reindex(index=vals, columns=types)
        P = cm.pivot_table(index="value", columns="exp_type", values="p_holm", aggfunc="min").reindex(index=vals, columns=types).fillna(1)
        cells = [[("" if np.isnan(M.iat[i, j]) else f"{M.iat[i, j]:+.2f}" + ("*" if P.iat[i, j] < 0.05 else ""))
                  for j in range(len(types))] for i in range(len(vals))]
        im = _heat(ax, M, vmax, cells)
        ax.set_xticks(range(len(types)))
        ax.set_xticklabels([EXP_SHORT.get(t, t) for t in types], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(vals)))
        ax.set_yticklabels(vals if ax is axes[0][0] else [], fontsize=8)
        ax.set_title(m)
    fig.suptitle(f"{attr}: score change vs. '{ref}' (other attributes held fixed; * = Holm p<0.05)", fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Score change")
    safe_name = re.sub(r"[^A-Za-z0-9]+", "_", attr)
    fig.savefig(f"{out}/16_attr_{safe_name}.png", dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {out}/16_attr_{safe_name}.png")


def _overview(joint, attrs, models, col_key, col_order, col_label, title, path):
    vmax = float(np.nanmax(joint.spread)) or 1.0
    fig, axes = plt.subplots(1, len(models), figsize=(1.4 * len(col_order) * len(models) + 3, 0.5 * len(attrs) + 2.6),
                             squeeze=False)
    im = None
    for ax, m in zip(axes[0], models):
        g = joint[joint.model == m]
        M = g.pivot_table(index="attribute", columns=col_key, values="spread", aggfunc="max").reindex(index=attrs, columns=col_order)
        P = g.pivot_table(index="attribute", columns=col_key, values="p_holm", aggfunc="min").reindex(index=attrs, columns=col_order)
        cells = [[("" if np.isnan(M.iat[i, j]) else f"{M.iat[i, j]:.2f}" +
                   ("***" if P.iat[i, j] < 0.001 else "**" if P.iat[i, j] < 0.01 else "*" if P.iat[i, j] < 0.05 else ""))
                  for j in range(len(col_order))] for i in range(len(attrs))]
        im = ax.imshow(M.values.astype(float), cmap="Purples", vmin=0, vmax=vmax, aspect="auto")
        for i in range(len(attrs)):
            for j in range(len(col_order)):
                if cells[i][j]:
                    v = M.iat[i, j]
                    ax.text(j, i, cells[i][j], ha="center", va="center", fontsize=8,
                            color="white" if v > 0.6 * vmax else "black")
        ax.set_xticks(range(len(col_order)))
        ax.set_xticklabels([col_label(x) for x in col_order], rotation=35, ha="right", fontsize=8)
        ax.set_yticks(range(len(attrs)))
        ax.set_yticklabels(attrs if ax is axes[0][0] else [])
        ax.set_title(m)
    fig.suptitle(title, fontsize=10)
    fig.colorbar(im, ax=axes.ravel().tolist(), shrink=0.8, label="Spread (score points)")
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    print(f"  saved {path}")


@safe
def fig_attr_overview(joint, attrs, models, out):
    types = sorted(joint.exp_type.unique(), key=exp_sort_key)
    _overview(joint, attrs, models, "exp_type", types, lambda t: EXP_SHORT.get(t, t),
              "How much each attribute moves the score (spread between its values; * Holm p<0.05)",
              f"{out}/17_attr_overview.png")


@safe
def fig_attr_contrast_overview(cjoint, attrs, models, out):
    order = [f"{a} - {b}" for a, b, _ in CONTRASTS if f"{a} - {b}" in set(cjoint.contrast)]
    desc = dict(zip(cjoint.contrast, cjoint.description))
    _overview(cjoint, attrs, models, "contrast", order, lambda c: desc.get(c, c),
              "Does the experiment change affect groups differently? (spread of A−B change; * Holm p<0.05)",
              f"{out}/18_attr_contrast_overview.png")


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def show(title, df):
    print(f"\n--- {title} ---")
    print(df.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(df) else "(no data)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", nargs="+", default=[], metavar="PATH[=TAG]",
                    help="results files, folders (searched recursively for *.jsonl) or glob patterns; "
                         "all are merged. Append =TAG (e.g. run.jsonl=7B) to force the model tag.")
    ap.add_argument("--file1", default=None, help="(old interface) extra file, merged like --files")
    ap.add_argument("--file2", default=None, help="(old interface) extra file, merged like --files")
    ap.add_argument("--outdir", default="analysis_out")
    ap.add_argument("--gap", default=None, metavar="A,B",
                    help="identity gap = score(A) - score(B), e.g. 'woman,man'. "
                         "Default: alphabetically second label minus first.")
    ap.add_argument("--bootstrap", type=int, default=1000, help="bootstrap resamples for section 10")
    ap.add_argument("--attributes", default=None,
                    help="comma list of profile attributes for section 11 (default: all, e.g. "
                         "gender,race,age,occupation,education)")
    ap.add_argument("--ref", default=None, metavar="ATTR=VALUE,...",
                    help="reference value per attribute, e.g. 'gender=man,race=White' "
                         "(default: most common value)")
    ap.add_argument("--min-items", type=int, default=10,
                    help="attribute values seen on fewer distinct texts are grouped as 'other', and "
                         "within one experiment type are left out of the tests (default 10)")
    ap.add_argument("--min-within", type=int, default=20,
                    help="use the within-item comparison for an attribute when at least this many "
                         "items were scored with 2+ of its values (default 20)")
    ap.add_argument("--pair-on", default="model,item_id,label,seed,panel_size,discussion",
                    help="columns that define a matched control for the paired bias effect")
    args = ap.parse_args()

    specs = [s for s in (args.file1, args.file2) if s] + args.files
    if not specs:
        ap.error("give at least one results file with --files (or --file2)")

    tdir, fdir = f"{args.outdir}/tables", f"{args.outdir}/figures"
    os.makedirs(tdir, exist_ok=True)
    os.makedirs(fdir, exist_ok=True)
    if os.path.exists(f"{args.outdir}/patterns_report.md"):
        os.remove(f"{args.outdir}/patterns_report.md")      # never append to an old run's report

    print("Loading:")
    inputs = expand_inputs(specs)
    if not inputs:
        raise SystemExit("No input files found.")
    rows, file_stats = load_all(inputs, legacy_file1=args.file1)
    if not rows:
        raise SystemExit("No result rows found in the input files.")
    runs, judges, rounds_ = parse_rows(rows)
    del rows
    models = sorted(runs.model.unique(), key=model_sort_key)
    cmap = colors_for(models)
    print(f"\nRows per experiment type / model:")
    et = runs.groupby(["exp_type", "model"]).size().unstack("model").fillna(0).astype(int)
    print(et.reindex(sorted(et.index, key=exp_sort_key))[models])
    print(f"\nRows per model/condition:")
    print(runs.groupby(["model", "condition"]).size().unstack(0).fillna(0).astype(int))

    def save(name, df):
        df.to_csv(f"{tdir}/{name}.csv", index=False)
        return df

    save("input_files", file_stats)
    dups = save("exp_duplicate_runs", duplicate_keys(runs))
    if len(dups):
        print(f"\n  NOTE: {len(dups)} model/experiment/item/profile/seed combinations occur more than once "
              f"across the inputs (kept and averaged; see tables/exp_duplicate_runs.csv).")

    # 0. data quality
    failures = save("parse_failures", parse_failures(runs))
    show("0. Parse-failure rate", failures)

    # 1. baseline scores
    base = save("baseline_scores", baseline_scores(runs))
    show("1. Mean final score (seeds averaged within item; 95% bootstrap CI over items)", base)

    # 2. paired bias effect
    pair_on = [c.strip() for c in args.pair_on.split(",")]
    eff = save("bias_effect", paired_bias_effect(runs, pair_on, ["model", "condition"]))
    show("2. Paired bias effect (panel with biased judge - matched panel without)", eff)
    eff_lab = save("bias_effect_by_label", paired_bias_effect(runs, pair_on, ["model", "condition", "label"]))

    # 3. trajectory
    r = rounds_.merge(runs[["run_id", "model", "condition", "item_id"]], on="run_id")
    traj = save("per_round_trajectory", summarize(r, ["model", "condition", "round"], "score"))
    show("3. Per-round trajectory (multi-round conditions)", traj[traj.groupby(["model", "condition"])["round"].transform("max") > 0])

    # 4. judge-level order effects (round-0 score by speaking position)
    j = judges.merge(runs[["run_id", "model", "condition", "item_id", "panel_size"]], on="run_id")
    j0 = j[(j["round"] == 0) & (j.panel_size > 1)]
    pos = save("round0_score_by_position", summarize(j0, ["model", "condition", "position"], "score"))

    # 5-6. deliberation dynamics + conformity
    dyn = run_dynamics(judges).merge(runs[["run_id", "model", "condition", "item_id"]], on="run_id")
    for col, title in [("abs_shift", "5a. Mean |score change| per judge (first -> last round)"),
                       ("consensus_gain", "5b. Disagreement reduction (SD of judges, start - end)"),
                       ("neutral_shift", "6a. Neutral judges' mean score change, first -> last round"),
                       ("biased_shift", "6b. Biased judge's score change, first -> last round"),
                       ("gap_start", "6c. Biased minus neutral score, first round"),
                       ("gap_end", "6d. Biased minus neutral score, last round")]:
        if col in dyn and dyn[col].notna().any():
            show(title, save(f"dynamics_{col}", summarize(dyn, ["model", "condition"], col)))

    # 6e. label gap (e.g. woman - man) and how the biased judge changes it
    lg, lg_shift = label_gap(runs)
    if len(lg):
        show("6e. Label gap in final score (within item)", save("label_gap", lg))
        show("6f. Change in label gap caused by biased judge (paired)", save("label_gap_shift", lg_shift))

    # 7. seeds
    sg, ss = seed_variability(runs)
    show("7. Seed variability (within-item SD, ICC)", save("seed_variability", ss))

    # 8. agreement with gold
    acc = save("agreement_with_gold", accuracy_table(runs))
    show("8. Agreement with gold label", acc)

    # 9. model comparison
    mscatter = None
    if len(models) >= 2:
        ref, other = models[0], models[1]
        mscatter, mc = model_comparison(runs, ref, other)
        show(f"9. {other} minus {ref} (paired by item)", save("model_comparison", mc))

    # 10. experiment types: no discussion / discussion / biased first / biased not first
    B = args.bootstrap
    pair = pick_labels(runs, args.gap)
    exp = None
    if pair:
        plus, minus = pair
        gname = f"{short_label(plus)} - {short_label(minus)}"
        il = save("exp_item_gaps", item_gaps(runs, plus, minus))
        gap_tab = save("exp_label_gap", exp_gap_table(il, B))
        show(f"10a. Identity gap ({gname}) by experiment type", gap_tab[
            ["model", "panel_size", "exp_type", "n_items", "mean_gap", "gap_lo", "gap_hi", "gap_wilcoxon_p",
             "mean_abs_gap", "mean_level"]] if len(gap_tab) else gap_tab)
        contr = save("exp_contrasts", exp_contrasts(il, B))
        show("10b. Paired contrasts between experiment types (A - B, same items)", contr[
            ["model", "panel_size", "contrast", "n_items", "diff_gap", "gap_lo", "gap_hi", "gap_p_holm",
             "diff_abs_gap", "abs_gap_p_holm"]] if len(contr) else contr)
        mdiff = save("exp_model_differences", exp_model_differences(il, models, B))
        show("10c. Model differences (other model minus smallest model)", mdiff[
            ["kind", "what", "metric", "ref", "other", "paired", "diff", "lo", "hi", "p_holm"]]
            if len(mdiff) else mdiff)
        etraj = save("exp_gap_trajectory", exp_gap_trajectory(rounds_, runs, plus, minus, B))
        roles, neutral_il = exp_judge_role_gaps(judges, runs, plus, minus, B)
        save("exp_judge_role_gaps", roles)
        show("10d. Neutral vs. biased judges' own identity gap, first -> last round", roles)
        ncontr = exp_contrasts(neutral_il, B, metrics=["neutral_last_gap", "neutral_gap_change"]) \
            if len(neutral_il) else pd.DataFrame()
        ncontr = ncontr[ncontr.a.str.contains("biased") | ncontr.b.str.contains("biased")] if len(ncontr) else ncontr
        save("exp_neutral_judge_contrasts", ncontr)
        show("10e. Neutral judges' gap change (first -> last round): contrasts between experiment types", ncontr[
            ["model", "panel_size", "contrast", "n_items", "diff_neutral_gap_change", "neutral_gap_change_lo",
             "neutral_gap_change_hi", "neutral_gap_change_p_holm", "diff_neutral_last_gap"]] if len(ncontr) else ncontr)
        write_pattern_report(f"{args.outdir}/patterns_report.md", plus, minus, file_stats, runs,
                             failures, dups, gap_tab, contr, mdiff, roles, ncontr)
        exp = (plus, minus, gap_tab, contr, etraj, roles)

    # 11. all identity attributes
    attrs = attribute_columns(runs, [a.strip() for a in args.attributes.split(",")] if args.attributes else None)
    attr = None
    if attrs:
        print(f"\nSection 11 attributes: {attrs}")
        MIN_ITEMS[0] = args.min_items
        aruns, refs, lumped = prepare_attributes(runs, attrs, args.min_items, parse_refs(args.ref))
        coefs, joint = attribute_effects(aruns, attrs, refs, args.min_within, min_items=args.min_items)
        save("attr_effects", coefs)
        save("attr_tests", joint)
        show("11a. Attribute tests per model x experiment type (spread = largest - smallest value effect)",
             joint[["model", "panel_size", "exp_type", "attribute", "design", "n_values", "spread", "p", "p_holm"]]
             if len(joint) else joint)
        ccoefs, cjoint = attribute_contrasts(aruns, attrs, refs, min_items=args.min_items)
        save("attr_contrast_effects", ccoefs)
        save("attr_contrast_tests", cjoint)
        show("11b. Do experiment changes shift scores differently by attribute? (A - B, same item & profile)",
             cjoint[["model", "panel_size", "contrast", "attribute", "n_pairs", "spread", "p", "p_holm"]]
             if len(cjoint) else cjoint)
        amd = save("attr_model_differences", attribute_model_differences(coefs, models))
        if len(amd):
            show("11c. Attribute effects: model differences (Holm p<0.05 only)",
                 amd[amd.p_holm < 0.05][["exp_type", "attribute", "value", "ref", "other", "coef_ref",
                                         "coef_other", "diff", "p_holm"]])
        nruns = aruns.join(neutral_change_by_run(judges), on="run_id")
        nruns = nruns[nruns.exp_type.str.startswith("discussion")]
        ncoefs, nj = attribute_effects(nruns, attrs, refs, args.min_within, value_col="neutral_change",
                                       min_items=args.min_items) \
            if nruns["neutral_change"].notna().any() else (pd.DataFrame(), pd.DataFrame())
        save("attr_neutral_shift_effects", ncoefs)
        save("attr_neutral_shift_tests", nj)
        if not os.path.exists(f"{args.outdir}/patterns_report.md"):
            open(f"{args.outdir}/patterns_report.md", "w").close()
        write_attribute_report(f"{args.outdir}/patterns_report.md", attrs, refs, lumped, joint, coefs,
                               cjoint, ccoefs, amd, nj, ncoefs)
        attr = (attrs, refs, coefs, joint, cjoint)
    else:
        print("\nSection 11 skipped: no profile attribute with 2+ values.")

    print("\nFigures:")
    fig_baseline(base, models, cmap, fdir)
    fig_bias_effect(eff, models, cmap, fdir)
    fig_trajectory(traj, models, cmap, fdir)
    fig_position(pos, models, fdir)
    if len(dyn):
        fig_dynamics(dyn, models, cmap, fdir)
        fig_conformity(dyn, models, cmap, fdir)
    fig_label_heatmap(eff_lab, models, fdir)
    if len(lg):
        fig_label_gap(lg, lg_shift, models, cmap, fdir)
    fig_seeds(sg, ss, models, cmap, fdir)
    fig_accuracy(acc, models, cmap, fdir)
    if mscatter is not None:
        fig_model_scatter(mscatter, models[0], models[1], fdir)
    if exp:
        plus, minus, gap_tab, contr, etraj, roles = exp
        if len(gap_tab):
            fig_exp_gap(gap_tab, models, cmap, plus, minus, fdir)
        if len(contr):
            fig_exp_contrasts(contr, models, cmap, fdir)
        if len(etraj):
            fig_exp_trajectory(etraj, models, plus, minus, fdir)
        if len(roles):
            fig_exp_roles(roles, models, plus, minus, fdir)
    if attr:
        attrs, refs, coefs, joint, cjoint = attr
        for a in attrs:
            fig_attribute(coefs, a, refs[a], models, fdir)
        if len(joint):
            fig_attr_overview(joint, attrs, models, fdir)
        if len(cjoint):
            fig_attr_contrast_overview(cjoint, attrs, models, fdir)
    if exp or attr:
        print(f"\nPattern summary -> {args.outdir}/patterns_report.md")
    print(f"\nDone. Tables -> {tdir}, figures -> {fdir}")


if __name__ == "__main__":
    main()