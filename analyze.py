#!/usr/bin/env python3
"""
Analysis for When Tools Lie. Reads every results/*.jsonl episode file and writes
summary tables (CSV and LaTeX), bootstrap confidence intervals, paired
differences against the naive baseline, and all report figures to
results/analysis/.

Usage: python analyze.py [--results results] [--out results/analysis]
"""
import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

STRATS = ["naive", "retry", "verify", "verify_lite", "crosscheck"]
SLABEL = {"naive": "Naive", "retry": "Retry", "verify": "Self verify",
          "verify_lite": "Self verify (lite)", "crosscheck": "Cross check"}
COLORS = {"naive": "#257de0", "retry": "#f47230", "verify": "#00b894",
          "verify_lite": "#f2a600", "crosscheck": "#ee7fac"}
FAILS = ["clean", "loud", "silent_subtle", "silent_large"]
FLABEL = {"clean": "Clean", "loud": "Loud", "silent_subtle": "Silent subtle\n(x0.9 / x1.1)",
          "silent_large": "Silent large\n(x0.1 / x10)"}
FLABEL1 = {"clean": "Clean", "loud": "Loud", "silent_subtle": "Silent subtle", "silent_large": "Silent large"}
OUTCOMES = ["corruption_not_noticed", "corruption_noticed_still_wrong", "no_answer",
            "wrong_after_loud_error", "reasoning_error"]
OLABEL = {"corruption_not_noticed": "Corruption never noticed",
          "corruption_noticed_still_wrong": "Noticed, still wrong",
          "no_answer": "No answer (step limit)",
          "wrong_after_loud_error": "Wrong after loud error",
          "reasoning_error": "Reasoning error"}
OCOLORS = ["#ec4647", "#f2a600", "#6a4ce2", "#257de0", "#9c9c9c"]
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
B = 2000
RNG = np.random.default_rng(0)

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.5, "axes.titlesize": 9, "axes.labelsize": 8.5,
    "axes.edgecolor": "#bdbdbd", "axes.labelcolor": TEXT, "xtick.color": TEXT2, "ytick.color": TEXT2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False, "legend.fontsize": 7.5,
    "figure.dpi": 150, "savefig.bbox": "tight", "savefig.dpi": 300,
})


def short_model(m):
    return {"meta-llama/llama-3.1-8b-instruct": "Llama 3.1 8B",
            "meta-llama/llama-3.3-70b-instruct": "Llama 3.3 70B"}.get(m, m.split("/")[-1])


def load(results_dir):
    rows = []
    for p in sorted(glob.glob(os.path.join(results_dir, "*.jsonl"))):
        if p.endswith("_transcripts.jsonl") or "_mock" in p:
            continue
        with open(p) as fh:
            rows += [json.loads(line) for line in fh if line.strip()]
    df = pd.DataFrame(rows)
    df = df.drop_duplicates(subset=["model", "failure", "rate", "seed", "strategy", "qid"], keep="last")
    df["mname"] = df["model"].map(short_model)
    order = {"Llama 3.1 8B": 0, "Llama 3.3 70B": 1}
    df["_o"] = df["mname"].map(lambda m: order.get(m, 9))
    return df.sort_values(["_o", "model"]).drop(columns="_o").reset_index(drop=True)


def per_q(d, col):
    """Average over seeds within each problem, so problems are the resampling unit."""
    return d.groupby("qid")[col].mean()


def boot_ci(v):
    v = np.asarray(v, dtype=float)
    if len(v) == 0:
        return (np.nan, np.nan, np.nan)
    idx = RNG.integers(0, len(v), size=(B, len(v)))
    means = v[idx].mean(axis=1)
    return v.mean(), np.percentile(means, 2.5), np.percentile(means, 97.5)


def cell(df, model, failure, rate, strat):
    if failure == "clean":
        return df[(df.model == model) & (df.failure == "clean") & (df.strategy == strat)]
    return df[(df.model == model) & (df.failure == failure) & (df.rate == rate) & (df.strategy == strat)]


def summarize(df):
    out = []
    for model in df.model.unique():  # already ordered small model first
        rates = sorted(df[(df.model == model) & (df.failure != "clean")].rate.unique())
        for f in FAILS:
            for rate in ([0.0] if f == "clean" else rates):
                base = per_q(cell(df, model, f, rate, "naive"), "correct")
                for s in STRATS:
                    d = cell(df, model, f, rate, s)
                    if d.empty:
                        continue
                    acc = per_q(d, "correct")
                    m, lo, hi = boot_ci(acc.values)
                    common = acc.index.intersection(base.index)
                    dm, dlo, dhi = boot_ci((acc[common] - base[common]).values) if s != "naive" else (0, 0, 0)
                    dw = d.delivered_wrong.sum()
                    dok = d.delivered_ok.sum()
                    out.append(dict(
                        model=model, mname=short_model(model), failure=f, rate=rate, strategy=s,
                        n_episodes=len(d), n_problems=d.qid.nunique(), n_seeds=d.seed.nunique(),
                        acc=m, acc_lo=lo, acc_hi=hi, diff_vs_naive=dm, diff_lo=dlo, diff_hi=dhi,
                        tokens=d.tokens.mean(), tool_invocations=d.tool_invocations.mean(),
                        calc_steps=d.calc_steps.mean(), no_answer=(d.status != "answered").mean(),
                        used_tool=(d.calc_steps > 0).mean(), faults=d.faults.mean(),
                        delivered_wrong=d.delivered_wrong.mean(), delivered_conflict=d.delivered_conflict.mean(),
                        detect_rate=(d.wrong_noticed.sum() / dw) if dw else np.nan,
                        second_guess_rate=(d.ok_rechecked.sum() / dok) if dok else np.nan,
                        tokens_per_correct=d.tokens.sum() / max(1, d.correct.sum()),
                    ))
    return pd.DataFrame(out)


# ---------------------------------------------------------------- figures

def save(fig, out, name):
    fig.savefig(os.path.join(out, name + ".pdf"))
    fig.savefig(os.path.join(out, name + ".png"))
    plt.close(fig)


def fig_accuracy(S, out, rate):
    models = list(S.mname.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.9), sharey=True, squeeze=False)
    w = 0.16
    for ax, mn in zip(axes[0], models):
        for j, s in enumerate(STRATS):
            xs, ys, lo, hi = [], [], [], []
            for i, f in enumerate(FAILS):
                r = S[(S.mname == mn) & (S.failure == f) & (S.strategy == s) & (S.rate == (0.0 if f == "clean" else rate))]
                if r.empty:
                    continue
                r = r.iloc[0]
                xs.append(i + (j - 2) * w)
                ys.append(100 * r.acc)
                lo.append(100 * (r.acc - r.acc_lo))
                hi.append(100 * (r.acc_hi - r.acc))
            ax.bar(xs, ys, w * 0.88, color=COLORS[s], label=SLABEL[s], edgecolor="white", linewidth=0.6)
            ax.errorbar(xs, ys, yerr=[lo, hi], fmt="none", ecolor="#555555", elinewidth=0.7, capsize=1.5)
        ax.set_xticks(range(len(FAILS)))
        ax.set_xticklabels([FLABEL[f] for f in FAILS], fontsize=7.5)
        ax.set_ylim(0, 100)
        ax.set_title(mn, color=TEXT)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Accuracy (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.07))
    fig.tight_layout()
    save(fig, out, f"fig_accuracy_rate{int(rate*100)}")


def fig_rate(S, out):
    models = list(S.mname.unique())
    fails = ["loud", "silent_subtle", "silent_large"]
    fig, axes = plt.subplots(len(models), 3, figsize=(7.0, 2.3 * len(models)), sharey=True, squeeze=False)
    for i, mn in enumerate(models):
        for k, f in enumerate(fails):
            ax = axes[i][k]
            for s in STRATS:
                c0 = S[(S.mname == mn) & (S.failure == "clean") & (S.strategy == s)]
                cf = S[(S.mname == mn) & (S.failure == f) & (S.strategy == s)].sort_values("rate")
                d = pd.concat([c0, cf])
                if d.empty:
                    continue
                x = 100 * d.rate.values
                ax.plot(x, 100 * d.acc.values, color=COLORS[s], lw=1.6, marker="o", ms=3.5, label=SLABEL[s])
            ax.set_xticks([0, 20, 40])
            ax.set_ylim(0, 100)
            if i == 0:
                ax.set_title(FLABEL1[f])
            if i == len(models) - 1:
                ax.set_xlabel("Fault rate (%)")
            if k == 0:
                ax.set_ylabel(f"{mn}\nAccuracy (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
    fig.tight_layout()
    save(fig, out, "fig_rate")


def fig_cost(S, out, rate):
    models = list(S.mname.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.7), squeeze=False)
    markers = {"loud": "s", "silent_subtle": "o", "silent_large": "^"}
    for ax, mn in zip(axes[0], models):
        for f, mk in markers.items():
            for s in STRATS:
                r = S[(S.mname == mn) & (S.failure == f) & (S.rate == rate) & (S.strategy == s)]
                if r.empty:
                    continue
                r = r.iloc[0]
                ax.scatter(r.tokens / 1000, 100 * r.acc, color=COLORS[s], marker=mk, s=34,
                           edgecolor="white", linewidth=0.8, zorder=3)
        ax.set_title(mn)
        ax.set_xlabel("Mean tokens per task (thousands)")
        ax.set_ylim(0, 100)
    axes[0][0].set_ylabel("Accuracy (%)")
    from matplotlib.lines import Line2D
    hs = [Line2D([], [], color=COLORS[s], marker="o", ls="", ms=5, label=SLABEL[s]) for s in STRATS]
    hs += [Line2D([], [], color="#777777", marker=mk, ls="", ms=5, label=FLABEL1[f]) for f, mk in markers.items()]
    fig.legend(handles=hs, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.12))
    fig.tight_layout()
    save(fig, out, f"fig_cost_rate{int(rate*100)}")


def fig_errors(df, out, rate):
    models = list(df.mname.unique())
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.8), sharey=True, squeeze=False)
    for ax, mn in zip(axes[0], models):
        d = df[(df.mname == mn) & (df.failure.isin(["silent_subtle", "silent_large"])) & (df.rate == rate)]
        bottom = np.zeros(len(STRATS))
        for o, c in zip(OUTCOMES, OCOLORS):
            vals = np.array([100 * (d[d.strategy == s].outcome == o).mean() if (d.strategy == s).any() else 0
                             for s in STRATS])
            ax.bar(range(len(STRATS)), vals, 0.62, bottom=bottom, color=c, label=OLABEL[o],
                   edgecolor="white", linewidth=0.8)
            bottom += vals
        ax.set_xticks(range(len(STRATS)))
        ax.set_xticklabels([SLABEL[s].replace(" (", "\n(") for s in STRATS], fontsize=7)
        ax.set_title(mn)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Share of all episodes (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=3, bbox_to_anchor=(0.5, 1.1))
    fig.tight_layout()
    save(fig, out, f"fig_errors_rate{int(rate*100)}")


def fig_detect(S, out, rate):
    models = list(S.mname.unique())
    strats = ["naive", "verify", "verify_lite"]
    fig, axes = plt.subplots(1, len(models), figsize=(3.5 * len(models), 2.5), sharey=True, squeeze=False)
    w = 0.36
    for ax, mn in zip(axes[0], models):
        for j, f in enumerate(["silent_subtle", "silent_large"]):
            vals = []
            for s in strats:
                r = S[(S.mname == mn) & (S.failure == f) & (S.rate == rate) & (S.strategy == s)]
                vals.append(100 * r.iloc[0].detect_rate if not r.empty else 0)
            xs = np.arange(len(strats)) + (j - 0.5) * w
            ax.bar(xs, vals, w * 0.9, color=["#9887ef", "#6a4ce2"][j], label=FLABEL1[f],
                   edgecolor="white", linewidth=0.6)
            for x, v in zip(xs, vals):
                ax.text(x, v + 1.5, f"{v:.0f}", ha="center", fontsize=7, color=TEXT)
        ax.set_xticks(range(len(strats)))
        ax.set_xticklabels([SLABEL[s] for s in strats], fontsize=7.5)
        ax.set_title(mn)
        ax.set_ylim(0, 100)
        ax.grid(axis="x", visible=False)
    axes[0][0].set_ylabel("Corrupted results recomputed (%)")
    h, lab = axes[0][0].get_legend_handles_labels()
    fig.legend(h, lab, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.08))
    fig.tight_layout()
    save(fig, out, f"fig_detect_rate{int(rate*100)}")


# ---------------------------------------------------------------- tables

def pct(x):
    return f"{100*x:.1f}"


def tex_main(S, rate, path):
    models = list(S.mname.unique())
    lines = [r"\begin{tabular}{ll" + "c" * len(STRATS) + "}", r"\toprule",
             "Model & Condition & " + " & ".join(SLABEL[s] for s in STRATS) + r" \\", r"\midrule"]
    for mn in models:
        for f in FAILS:
            rr = 0.0 if f == "clean" else rate
            vals = []
            sub = S[(S.mname == mn) & (S.failure == f) & (S.rate == rr)]
            best = sub.acc.max() if not sub.empty else None
            for s in STRATS:
                r = sub[sub.strategy == s]
                if r.empty:
                    vals.append("--")
                    continue
                r = r.iloc[0]
                v = f"{pct(r.acc)} \\tiny{{[{pct(r.acc_lo)}, {pct(r.acc_hi)}]}}"
                if best is not None and abs(r.acc - best) < 1e-9:
                    v = r"\textbf{" + pct(r.acc) + "}" + f" \\tiny{{[{pct(r.acc_lo)}, {pct(r.acc_hi)}]}}"
                vals.append(v)
            lines.append(f"{mn if f == 'clean' else ''} & {FLABEL1[f]} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if mn != models[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines))


def tex_diff(S, rate, path):
    models = list(S.mname.unique())
    strats = STRATS[1:]
    lines = [r"\begin{tabular}{ll" + "c" * len(strats) + "}", r"\toprule",
             "Model & Condition & " + " & ".join(SLABEL[s] for s in strats) + r" \\", r"\midrule"]
    for mn in models:
        for f in FAILS:
            rr = 0.0 if f == "clean" else rate
            vals = []
            for s in strats:
                r = S[(S.mname == mn) & (S.failure == f) & (S.rate == rr) & (S.strategy == s)]
                if r.empty:
                    vals.append("--")
                    continue
                r = r.iloc[0]
                sig = round(100 * r.diff_lo, 1) > 0 or round(100 * r.diff_hi, 1) < 0
                v = f"{100*r.diff_vs_naive + 0.0:+.1f}".replace("-0.0", "+0.0")
                v = r"\textbf{" + v + "}" if sig else v
                lo_s = f"{100*r.diff_lo:+.1f}".replace("-0.0", "+0.0")
                hi_s = f"{100*r.diff_hi:+.1f}".replace("-0.0", "+0.0")
                vals.append(v + f" \\tiny{{[{lo_s}, {hi_s}]}}")
            lines.append(f"{mn if f == 'clean' else ''} & {FLABEL1[f]} & " + " & ".join(vals) + r" \\")
        lines.append(r"\midrule" if mn != models[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines))


def tex_cost(S, rate, path):
    models = list(S.mname.unique())
    lines = [r"\begin{tabular}{llccccc}", r"\toprule",
             r"Model & Strategy & Tokens/task & Tool calls/task & No answer (\%) & Detect (\%) & Second guess (\%) \\",
             r"\midrule"]
    for mn in models:
        for s in STRATS:
            sil = S[(S.mname == mn) & (S.failure.isin(["silent_subtle", "silent_large"])) & (S.rate == rate) & (S.strategy == s)]
            cl = S[(S.mname == mn) & (S.failure == "clean") & (S.strategy == s)]
            if sil.empty:
                continue
            det = sil.detect_rate.mean()
            sg = cl.second_guess_rate.mean() if not cl.empty else np.nan
            det_s = "n/a" if s == "crosscheck" else f"{100*det:.1f}"
            lines.append(f"{mn if s == 'naive' else ''} & {SLABEL[s]} & {sil.tokens.mean():,.0f} & "
                         f"{sil.tool_invocations.mean():.1f} & {100*sil.no_answer.mean():.1f} & "
                         f"{det_s} & {100*sg:.1f} " + r"\\")
        lines.append(r"\midrule" if mn != models[-1] else r"\bottomrule")
    lines.append(r"\end{tabular}")
    open(path, "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.results, "analysis")
    os.makedirs(out, exist_ok=True)
    df = load(a.results)
    print(f"Loaded {len(df)} episodes: " + ", ".join(f"{k}={v}" for k, v in df.mname.value_counts().items()))
    S = summarize(df)
    S.to_csv(os.path.join(out, "summary.csv"), index=False)
    rates = sorted(df[df.failure != "clean"].rate.unique())
    for rate in rates:
        fig_accuracy(S, out, rate)
        fig_cost(S, out, rate)
        fig_errors(df, out, rate)
        fig_detect(S, out, rate)
        tex_main(S, rate, os.path.join(out, f"table_accuracy_rate{int(rate*100)}.tex"))
        tex_diff(S, rate, os.path.join(out, f"table_diff_rate{int(rate*100)}.tex"))
        tex_cost(S, rate, os.path.join(out, f"table_cost_rate{int(rate*100)}.tex"))
    fig_rate(S, out)
    oc = (df.groupby(["mname", "failure", "rate", "strategy"]).outcome.value_counts(normalize=True)
          .unstack(fill_value=0).round(3))
    oc.to_csv(os.path.join(out, "outcomes.csv"))
    pd.set_option("display.width", 200)
    print(S[["mname", "failure", "rate", "strategy", "n_episodes", "acc", "acc_lo", "acc_hi",
             "diff_vs_naive", "diff_lo", "diff_hi", "tokens", "no_answer", "detect_rate",
             "second_guess_rate"]].round(3).to_string(index=False))
    print(f"\nWrote tables and figures to {out}")


if __name__ == "__main__":
    main()
