"""Tier 0: redo the numbers from existing logs (no training).

  * x-axis = cumulative env steps (sum of steps_in_episode), not the logged global_step,
    which the old script reset to 0 on every resume.
  * duplicate episodes from resumes: last occurrence kept.
  * episodes cut short by the old wall-clock timeout: steps counted toward the budget,
    rewards excluded from statistics.
  * every run truncated at the same step budget (default 200k = 500 x 400).
  * fixed early / mid / late / cost definitions, per run and aggregated per method.
  * lazy-agent proxies over the last N in-budget episodes: empty-handed share and
    contribution imbalance |a0 - a1| / (a0 + a1) of productive events.

Usage:
  python analysis_tier0.py --root . --out evaluation/tier0
  python analysis_tier0.py --root runs --out evaluation/tier0_v2 --budget 200000
"""
import argparse
import os
import warnings
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import (METHOD_COLORS, behavior_summary, discover_runs, load_performance,
                             load_trajectory)

STEP_MARKS = (50_000, 100_000, 150_000, 200_000)


def first_cross(steps, values, thr):
    hit = np.where(values >= thr)[0]
    return float(steps[hit[0]]) if len(hit) else np.nan


def run_metrics(run, args):
    perf_path = run["dir"] / "performance_log.jsonl"
    df, raw_order = load_performance(perf_path, horizon=args.horizon)
    dfb = df[df["cum_steps"] <= args.budget].copy()
    full = dfb[~dfb["partial"]].copy()
    full["roll"] = full["env_reward"].rolling(args.window, min_periods=args.window).mean()
    full["roll_plot"] = full["env_reward"].rolling(args.window, min_periods=1).mean()

    steps = full["cum_steps"].to_numpy()
    m = {
        "layout": run["layout"], "method": run["method"], "seed": run["seed"],
        "dir": str(run["dir"]),
        "episodes_logged": len(df),
        "episodes_in_budget": len(dfb),
        "steps_in_budget": int(dfb["cum_steps"].max()) if len(dfb) else 0,
        "reached_budget": bool(len(df) and df["cum_steps"].max() >= 0.99 * args.budget),
        "partial_episodes_dropped": int(dfb["partial"].sum()),
        "duplicate_episodes_dropped": int(df.attrs.get("n_duplicates_dropped", 0)),
    }
    # Early
    m["steps_first_soup"] = first_cross(steps, full["env_reward"].to_numpy(), 1e-9)
    for thr in args.thresholds:
        m[f"steps_to_{thr:g}"] = first_cross(steps, full["roll"].to_numpy(), thr)
    # Reward at matched steps
    for mark in STEP_MARKS:
        if mark > args.budget:
            continue
        sub = full[full["cum_steps"] <= mark]
        reached = len(df) and df["cum_steps"].max() >= 0.99 * mark
        m[f"reward_at_{mark // 1000}k"] = float(sub["roll_plot"].iloc[-1]) if (reached and len(sub)) else np.nan
    # Late
    tail = full.tail(args.last_n)
    m[f"last{args.last_n}_mean"] = tail["env_reward"].mean()
    m[f"last{args.last_n}_std"] = tail["env_reward"].std()
    m[f"last{args.last_n}_soups"] = tail["soups"].mean()
    if len(tail) >= 5:
        m[f"last{args.last_n}_slope_per_10k"] = np.polyfit(tail["cum_steps"] / 1e4, tail["env_reward"], 1)[0]
    m["mean_reward_in_budget(AUC)"] = full["env_reward"].mean()
    m["max_episode_reward"] = full["env_reward"].max()
    # Cost (full-length episodes only, so timeouts/stalls don't distort it)
    m["sec_per_episode_mean"] = full["total_ep_sec"].mean()
    m["sec_per_episode_median"] = full["total_ep_sec"].median()
    m["llm_sec_per_episode"] = full["llm_eval_sec"].mean()
    m["ppo_sec_per_episode"] = full["ppo_update_sec"].mean()
    m["env_sec_per_episode"] = full["env_step_sec"].mean()
    m["hours_in_budget_incl_partial"] = dfb["total_ep_sec"].sum() / 3600

    # Behaviour over the last N in-budget full episodes
    traj = load_trajectory(run["dir"] / "trajectory_log.jsonl", raw_order)
    beh = None
    eps = list(tail["episode"])
    if traj:
        beh = behavior_summary(traj, eps)
        m["traj_episode_range"] = f"{min(traj)}-{max(traj)} ({len(traj)} eps)"
    if beh is None:
        m["has_trajectory"] = False
        if not traj:
            m["traj_note"] = "no trajectory log"
        elif not eps:
            m["traj_note"] = "no full-length episodes in budget to analyse"
        else:
            m["traj_note"] = (f"trajectory log covers episodes {m['traj_episode_range']}, "
                              f"not the analysed last-{args.last_n} episodes {eps[0]}-{eps[-1]}")
    else:
        m["has_trajectory"] = True
        beh.update({"layout": run["layout"], "method": run["method"], "seed": run["seed"],
                    "episodes": f"{eps[0]}-{eps[-1]}"})

    full = full.assign(layout=run["layout"], method=run["method"], seed=run["seed"])
    return m, beh, full


def aggregate(per_run):
    num = per_run.select_dtypes(include=[np.number, bool]).columns
    g = per_run.groupby(["layout", "method"])
    mean = g[num].mean().add_suffix("_mean")
    std = g[num].std().add_suffix("_std")
    n = g.size().rename("n_seeds")
    return pd.concat([n, mean, std], axis=1).reset_index()


def speedups(per_run, thresholds):
    rows = []
    cols = ["steps_first_soup"] + [f"steps_to_{t:g}" for t in thresholds]
    for layout, sub in per_run.groupby("layout"):
        base = sub[sub["method"] == "MAPPO Baseline"]
        if base.empty:
            continue
        for method in sub["method"].unique():
            if method == "MAPPO Baseline":
                continue
            other = sub[sub["method"] == method]
            for c in cols:
                b, o = base[c].mean(), other[c].mean()
                rows.append({
                    "layout": layout, "method": method, "milestone": c,
                    "baseline_steps": b, "method_steps": o,
                    "speedup_x (baseline/method)": b / o if (o and not np.isnan(o) and not np.isnan(b)) else np.nan,
                    "baseline_reached": f"{base[c].notna().sum()}/{len(base)}",
                    "method_reached": f"{other[c].notna().sum()}/{len(other)}",
                })
    return pd.DataFrame(rows)


def plot_curves(curves, layouts, xcol, xlabel, fname, out, budget=None):
    fig, axes = plt.subplots(1, len(layouts), figsize=(5.2 * len(layouts), 4.2), squeeze=False)
    for ax, layout in zip(axes[0], layouts):
        sub = curves[curves["layout"] == layout]
        for method, msub in sub.groupby("method"):
            color = METHOD_COLORS.get(method, None)
            seeds = list(msub.groupby("seed"))
            for _, s in seeds:
                ax.plot(s[xcol], s["roll_plot"], color=color, alpha=0.35 if len(seeds) > 1 else 1.0,
                        linewidth=1.0 if len(seeds) > 1 else 2.0)
            if len(seeds) > 1:
                xmax = min(s[xcol].max() for _, s in seeds)
                grid = np.linspace(0, xmax, 200)
                ys = np.vstack([np.interp(grid, s[xcol], s["roll_plot"]) for _, s in seeds])
                mu, sd = ys.mean(0), ys.std(0)
                ax.plot(grid, mu, color=color, linewidth=2.4, label=f"{method} (n={len(seeds)})")
                ax.fill_between(grid, mu - sd, mu + sd, color=color, alpha=0.15)
            else:
                ax.plot([], [], color=color, linewidth=2, label=f"{method} (n=1)")
        if budget and xcol == "cum_steps":
            ax.axvline(budget, color="k", linestyle=":", linewidth=1)
        ax.set_title(layout)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("Env reward (rolling mean)")
        ax.grid(alpha=0.25)
        ax.legend(frameon=False, fontsize=9)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
    plt.tight_layout()
    plt.savefig(out / fname, dpi=200)
    plt.close()


def plot_cost(per_run, layouts, out):
    fig, axes = plt.subplots(1, len(layouts), figsize=(4.6 * len(layouts), 4), squeeze=False, sharey=True)
    for ax, layout in zip(axes[0], layouts):
        sub = per_run[per_run["layout"] == layout].groupby("method")[
            ["env_sec_per_episode", "ppo_sec_per_episode", "llm_sec_per_episode"]].mean()
        bottom = np.zeros(len(sub))
        for col, lab, c in [("env_sec_per_episode", "Env rollout", "#4a5568"),
                            ("ppo_sec_per_episode", "PPO update", "#ed8936"),
                            ("llm_sec_per_episode", "LLM inference", "#2b6cb0")]:
            vals = sub[col].fillna(0).to_numpy()
            ax.bar(sub.index, vals, bottom=bottom, label=lab, color=c, width=0.5)
            bottom += vals
        for i, tot in enumerate(bottom):
            ax.text(i, tot, f"{tot:.1f}s", ha="center", va="bottom", fontsize=9)
        ax.set_title(layout)
        ax.tick_params(axis="x", rotation=15)
        ax.grid(axis="y", alpha=0.25)
    axes[0][0].set_ylabel("Seconds per full-length episode")
    axes[0][0].legend(frameon=False, fontsize=9)
    plt.tight_layout()
    plt.savefig(out / "fig_cost_per_episode.png", dpi=200)
    plt.close()


def plot_behavior(beh, out):
    if beh.empty:
        return
    layouts = sorted(beh["layout"].unique())
    fig, axes = plt.subplots(2, len(layouts), figsize=(4.8 * len(layouts), 7), squeeze=False)
    for j, layout in enumerate(layouts):
        sub = beh[beh["layout"] == layout].groupby("method").mean(numeric_only=True)
        x = np.arange(len(sub))
        for k, (a, c) in enumerate([("a0", "#3182ce"), ("a1", "#dd6b20")]):
            axes[0][j].bar(x + (k - 0.5) * 0.35, sub[f"{a}_empty_pct"], 0.35, color=c, label=f"Agent {a[1]}")
            axes[1][j].bar(x + (k - 0.5) * 0.35, sub[f"{a}_contrib_events"] / sub["n_episodes_with_traj"],
                           0.35, color=c, label=f"Agent {a[1]}")
        for i in (0, 1):
            axes[i][j].set_xticks(x)
            axes[i][j].set_xticklabels(sub.index, rotation=15)
            axes[i][j].grid(axis="y", alpha=0.25)
        axes[0][j].set_title(f"{layout}\nempty-handed % of steps")
        axes[1][j].set_title("productive events / episode\n(potting, dish, soup pickup, delivery)")
        axes[1][j].set_xticklabels([f"{m}\nimbalance={sub.loc[m, 'contrib_imbalance_pooled']:.2f}"
                                    for m in sub.index], rotation=0, fontsize=9)
    axes[0][0].legend(frameon=False)
    plt.tight_layout()
    plt.savefig(out / "fig_lazy_agent_proxies.png", dpi=200)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="evaluation/tier0")
    p.add_argument("--budget", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--window", type=int, default=25, help="rolling window (episodes)")
    p.add_argument("--last_n", type=int, default=50, help="'late' window (episodes)")
    p.add_argument("--thresholds", type=float, nargs="+", default=[20, 50, 100])
    p.add_argument("--seeds", nargs="*", default=None,
                   help="only these seed labels, e.g. --seeds seed0 seed1 seed2  or  --seeds legacy")
    p.add_argument("--layouts", nargs="*", default=None, help="restrict to these layout folders")
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = discover_runs(args.root)
    if args.layouts:
        runs = [r for r in runs if r["layout"] in args.layouts]
    if args.seeds:
        runs = [r for r in runs if r["seed"] in args.seeds]
    if not runs:
        raise SystemExit(f"No performance_log.jsonl found under {args.root}")
    print(f"Found {len(runs)} runs:")
    for r in runs:
        print(f"  {r['layout']:<28} {r['method']:<16} {r['seed']:<8} {r['dir']}")

    metrics, behs, curves = [], [], []
    for r in runs:
        try:
            m, b, c = run_metrics(r, args)
        except Exception as e:  # keep going so one bad log doesn't kill the report
            warnings.warn(f"Failed on {r['dir']}: {e}")
            continue
        metrics.append(m)
        curves.append(c)
        if b:
            behs.append(b)
        if not m["reached_budget"]:
            print(f"  NOTE: {r['layout']}/{r['method']}/{r['seed']} stops at "
                  f"{m['steps_in_budget']:,} steps (< budget {args.budget:,})")
        if not m["has_trajectory"]:
            print(f"  NOTE: no behaviour metrics for {r['dir']}: {m['traj_note']}")

    per_run = pd.DataFrame(metrics)
    curves = pd.concat(curves, ignore_index=True)
    beh = pd.DataFrame(behs)
    agg = aggregate(per_run)
    spd = speedups(per_run, args.thresholds)

    per_run.to_csv(out / "per_run_metrics.csv", index=False)
    agg.to_csv(out / "summary_by_method.csv", index=False)
    spd.to_csv(out / "matched_step_speedups.csv", index=False)
    beh.to_csv(out / "lazy_agent_proxies.csv", index=False)
    curves[["layout", "method", "seed", "episode", "cum_steps", "cum_hours", "steps_in_episode",
            "env_reward", "roll_plot"]].to_csv(out / "episode_curves.csv", index=False)

    layouts = sorted(per_run["layout"].unique())
    plot_curves(curves, layouts, "cum_steps", "Environment steps", "fig_learning_curves_steps.png", out, args.budget)
    plot_curves(curves, layouts, "cum_hours", "Wall-clock hours", "fig_learning_curves_hours.png", out)
    plot_cost(per_run, layouts, out)
    plot_behavior(beh, out)

    pd.set_option("display.width", 200)
    show = ["layout", "method", "seed", "episodes_in_budget", "partial_episodes_dropped",
            "steps_first_soup"] + [f"steps_to_{t:g}" for t in args.thresholds] + \
           [c for c in per_run.columns if c.startswith("reward_at_")] + \
           [f"last{args.last_n}_mean", "sec_per_episode_median"]
    print("\n=== Per run (within budget) ===")
    print(per_run[show].to_string(index=False, float_format=lambda v: f"{v:,.1f}"))
    if not spd.empty:
        print("\n=== Matched-step speedups (mean over seeds) ===")
        print(spd.to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    if not beh.empty:
        print(f"\n=== Lazy-agent proxies (last {args.last_n} in-budget episodes) ===")
        print(beh[["layout", "method", "seed", "a0_empty_pct", "a1_empty_pct", "empty_gap_pts",
                   "a0_contrib_events", "a1_contrib_events", "contrib_imbalance_pooled"]]
              .to_string(index=False, float_format=lambda v: f"{v:,.2f}"))
    print(f"\nWrote CSVs and figures to {out}/")


if __name__ == "__main__":
    main()
