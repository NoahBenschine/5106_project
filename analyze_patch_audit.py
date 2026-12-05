"""Tier 0: what did the LLM actually propose, and is it grounded in the game?

Per patched run (llm or random) it reports:
  1. Proposal stats: proposals/call, accepted vs rejected (by reason), offset of the target
     step from the window end (accepted vs rejected), sign/magnitude, per-agent totals.
  2. LLM call health from model_io_log: ok / invalid / timeout / exception, latency.
  3. Grounding check: how often an applied +patch lands on a step where the TARGET agent
     did something productive (onion pickup, potting, dish pickup, soup pickup, delivery),
     vs. the matched null rate (a random step of the same visible window, same agent).
     The offset profile (event at t-3 ... t+3) also shows whether the LLM is off by one.
  4. Echo check: do +patches just land where the env already paid shaping/sparse reward?
  5. manual_audit_sample.csv: N random applied patches with the window the LLM saw,
     inferred events and its reasoning, plus an empty 'label' column (correct/incorrect/irrelevant).
  6. random_patch_dist.json per layout, for the random-patch control in llm_training_mappo_v2.py.

Usage:
  python analyze_patch_audit.py --root . --out evaluation/patch_audit
"""
import argparse
import json
import math
import random
import warnings
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from analysis_common import (PRODUCTIVE_EVENTS, discover_runs, episode_events, load_jsonl,
                             load_performance, load_trajectory)

try:
    from prompt_builder_compact import format_trajectory_compact
except Exception:  # pragma: no cover
    format_trajectory_compact = None

OFFSETS = range(-3, 4)


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def load_batches(path):
    """Audit batches, de-duplicated after resumes (last contiguous block per episode wins)."""
    blocks = []
    for b in load_jsonl(path):
        if blocks and blocks[-1][0] == b["episode"]:
            blocks[-1][1].append(b)
        else:
            blocks.append((b["episode"], [b]))
    last = {}
    for ep, bs in blocks:
        last[ep] = bs
    return [b for ep in sorted(last) for b in last[ep]]


def proposal_rows(batches, vis_size):
    rows, calls = [], []
    for ci, b in enumerate(batches):
        steps = b.get("step_indices") or []
        if not steps:
            continue
        end = max(steps)
        vis = b.get("visible_window") or [max(min(steps), end - vis_size + 1), end]
        base = {s: r for s, r in zip(steps, b.get("base_rewards", []))}
        n_valid = 0
        for p in b["patch_audit"]:
            t = p.get("step")
            a = p.get("agent_idx", p.get("agent"))
            if t is not None:
                n_valid += 1
            br = base.get(t)
            rows.append({
                "call": ci, "episode": b["episode"], "window_end": end,
                "vis_start": vis[0], "vis_end": vis[1],
                "status": p["status"], "reason": p.get("reason", ""),
                "step": t, "agent_idx": a,
                "adj": p.get("llm_adjustment", np.nan),
                "offset": (t - end) if t is not None else np.nan,
                "in_visible": (vis[0] <= t <= vis[1]) if t is not None else False,
                "base_reward_target": (br[a] if (br is not None and a is not None and a < len(br)) else np.nan),
                "reasoning": p.get("reasoning", ""),
            })
        calls.append({"call": ci, "episode": b["episode"], "window_end": end, "vis": vis,
                      "n_valid": n_valid, "n_total": len(b["patch_audit"]), "base": base})
    return pd.DataFrame(rows), calls


def model_io_summary(path):
    if not path.exists():
        return {}
    recs = load_jsonl(path)
    st = Counter(r.get("status") for r in recs)
    lat = np.array([r["latency_sec"] for r in recs if r.get("latency_sec") is not None])
    timeouts = sum(1 for r in recs if r.get("status") == "timeout"
                   or "timeout" in str(r.get("error_message", "")).lower()
                   or "timed out" in str(r.get("error_message", "")).lower())
    out = {f"io_{k}": v for k, v in st.items()}
    out.update({
        "io_calls": len(recs),
        "io_timeouts": timeouts,
        "io_truncated_by_num_predict": sum(1 for r in recs if r.get("done_reason") == "length"),
        "latency_median_s": float(np.median(lat)) if len(lat) else np.nan,
        "latency_p95_s": float(np.percentile(lat, 95)) if len(lat) else np.nan,
        "latency_max_s": float(lat.max()) if len(lat) else np.nan,
    })
    return out


def grounding(df, calls, traj):
    """Returns (summary rows, per-patch rows) for applied non-zero patches."""
    ev_cache = {}

    def evs(ep):
        if ep not in ev_cache:
            ev_cache[ep] = episode_events(traj[ep]) if ep in traj else None
        return ev_cache[ep]

    def productive(ep_ev, t, agent):
        if ep_ev is None or t not in ep_ev:
            return None
        return any(e in PRODUCTIVE_EVENTS for e in ep_ev[t][f"a{agent}"])

    applied = df[(df["status"] == "applied") & (df["adj"] != 0)].copy()
    per_patch = []
    for _, r in applied.iterrows():
        ep_ev = evs(r["episode"])
        if ep_ev is None:
            continue
        t, a = int(r["step"]), int(r["agent_idx"])
        row = {"episode": r["episode"], "step": t, "agent_idx": a, "adj": r["adj"],
               "sign": "positive" if r["adj"] > 0 else "negative",
               "in_visible": r["in_visible"], "base_reward_target": r["base_reward_target"]}
        for d in OFFSETS:
            row[f"ev_{d:+d}"] = productive(ep_ev, t + d, a)
        row["ev_other_agent_0"] = productive(ep_ev, t, 1 - a)
        vis = [s for s in range(int(r["vis_start"]), int(r["vis_end"]) + 1)]
        flags = [productive(ep_ev, s, a) for s in vis]
        flags = [f for f in flags if f is not None]
        row["null_rate_same_window"] = float(np.mean(flags)) if flags else np.nan
        row["events_target"] = ",".join(sorted(ep_ev.get(t, {}).get(f"a{a}", [])))
        per_patch.append(row)
    pp = pd.DataFrame(per_patch)
    summary = []
    if pp.empty:
        return summary, pp
    # Echo-check null: share of cells in the visible windows with base reward > 0
    cells = [v[a] > 0 for c in calls for s, v in c["base"].items()
             if c["vis"][0] <= s <= c["vis"][1] for a in range(len(v))]
    echo_null = float(np.mean(cells)) if cells else np.nan
    for sign, s in pp.groupby("sign"):
        n = len(s)
        k0 = int(s["ev_+0"].fillna(False).sum())
        k1 = int((s["ev_-1"].fillna(False) | s["ev_+0"].fillna(False) | s["ev_+1"].fillna(False)).sum())
        null = s["null_rate_same_window"].mean()
        lo, hi = wilson(k0, n)
        row = {"sign": sign, "n_patches": n,
               "hit_rate_exact_step": k0 / n, "hit_rate_ci95": f"[{lo:.3f}, {hi:.3f}]",
               "hit_rate_within_1": k1 / n,
               "null_rate_random_step_same_window": null,
               "lift_exact (hit/null)": (k0 / n) / null if null else np.nan,
               "other_agent_event_rate_at_t": s["ev_other_agent_0"].fillna(False).mean(),
               "target_base_reward>0_rate": (s["base_reward_target"] > 0).mean(),
               "null_base_reward>0_rate_visible": echo_null}
        for d in OFFSETS:
            row[f"hit_at_{d:+d}"] = s[f"ev_{d:+d}"].fillna(False).mean()
        summary.append(row)
    return summary, pp


def manual_sample(df, traj, n, rng):
    applied = df[(df["status"] == "applied") & (df["adj"] != 0)]
    applied = applied[applied["episode"].isin(traj.keys())]
    if applied.empty:
        return pd.DataFrame()
    pick = applied.sample(min(n, len(applied)), random_state=rng)
    rows = []
    for _, r in pick.iterrows():
        recs = traj[r["episode"]]
        by_step = {x["step"]: x for x in recs}
        window = [by_step[s] for s in range(int(r["vis_start"]), int(r["vis_end"]) + 1) if s in by_step]
        ev = episode_events(recs)
        t, a = int(r["step"]), int(r["agent_idx"])
        if format_trajectory_compact:
            try:
                wtxt = format_trajectory_compact(window)
            except Exception:
                wtxt = json.dumps(window)
        else:
            wtxt = json.dumps(window)
        rows.append({
            "episode": r["episode"], "target_step": t, "agent_idx": a, "adjustment": r["adj"],
            "in_visible_window": r["in_visible"],
            "events_target_agent": ",".join(sorted(ev.get(t, {}).get(f"a{a}", []))),
            "events_other_agent": ",".join(sorted(ev.get(t, {}).get(f"a{1 - a}", []))),
            "llm_reasoning": r["reasoning"],
            "window_seen_by_llm": wtxt,
            "label (correct/incorrect/irrelevant)": "",
            "notes": "",
        })
    return pd.DataFrame(rows)


def random_dist(dfs_calls):
    n_counter, off, agent, val = Counter(), Counter(), Counter(), Counter()
    for df, calls in dfs_calls:
        for c in calls:
            n_counter[c["n_valid"]] += 1
        valid = df[df["step"].notna()]
        off.update(valid["offset"].astype(int).tolist())
        agent.update(valid["agent_idx"].astype(int).tolist())
        val.update((np.round(valid["adj"].astype(float) / 0.05) * 0.05).round(2).tolist())

    def norm(c):
        tot = sum(c.values())
        return {str(k): v / tot for k, v in sorted(c.items())} if tot else {}
    return {"n_proposals": norm(n_counter), "offset": norm(off), "agent_idx": norm(agent),
            "value": norm(val),
            "_note": "empirical LLM proposal distribution; used by --patch_mode random"}


def plot_run(df, pp_summary, title, path):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4))
    valid = df[df["step"].notna()]
    acc, rej = valid[valid["status"] == "applied"], valid[valid["status"] == "rejected"]
    lo = int(min(valid["offset"].min(), -10)) if len(valid) else -10
    hi = int(max(valid["offset"].max(), 1)) if len(valid) else 1
    bins = np.arange(lo - 0.5, hi + 1.5, 1)
    axes[0].hist([acc["offset"], rej["offset"]], bins=bins, stacked=True,
                 color=["#2f855a", "#c53030"], label=["applied", "rejected"])
    axes[0].set_title("Target step - window end")
    axes[0].set_xlabel("offset (steps)")
    axes[0].legend(frameon=False)

    applied = df[df["status"] == "applied"]
    axes[1].hist(applied["adj"].astype(float), bins=np.arange(-1.05, 1.1, 0.1), color="#2b6cb0")
    axes[1].set_title("Applied adjustment values")

    if len(applied):
        g = applied.groupby("agent_idx")["adj"].agg(["sum", "count"])
        axes[2].bar([f"Agent {int(i)}" for i in g.index], g["sum"], color=["#3182ce", "#dd6b20"][:len(g)])
        for i, (s, c) in enumerate(zip(g["sum"], g["count"])):
            axes[2].text(i, s, f"n={c}", ha="center", va="bottom")
    axes[2].set_title("Total bonus by agent")

    for row in pp_summary:
        ys = [row[f"hit_at_{d:+d}"] for d in OFFSETS]
        c = "#2f855a" if row["sign"] == "positive" else "#c53030"
        axes[3].plot(list(OFFSETS), ys, marker="o", color=c, label=f"{row['sign']} (n={row['n_patches']})")
        axes[3].axhline(row["null_rate_random_step_same_window"], color=c, linestyle=":", linewidth=1)
    axes[3].set_title("Grounding: P(target agent productive event at t+d)\n(dotted = random step, same window)")
    axes[3].set_xlabel("d (steps from patched step)")
    if pp_summary:
        axes[3].legend(frameon=False)
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.suptitle(title)
    plt.tight_layout()
    plt.savefig(path, dpi=160)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", default=".")
    p.add_argument("--out", default="evaluation/patch_audit")
    p.add_argument("--visible_window", type=int, default=10, help="llm_window_size used in training")
    p.add_argument("--audit_n", type=int, default=50)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--seeds", nargs="*", default=None,
                   help="only these seed labels, e.g. --seeds seed0 seed1 seed2  or  --seeds legacy")
    p.add_argument("--layouts", nargs="*", default=None)
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    runs = [r for r in discover_runs(args.root)
            if (r["method_dir"].lower().startswith("llm") or r["method_dir"].lower().startswith("random"))
            and (r["dir"] / "reward_patch_audit.jsonl").exists()]
    if args.layouts:
        runs = [r for r in runs if r["layout"] in args.layouts]
    if args.seeds:
        runs = [r for r in runs if r["seed"] in args.seeds]
    if not runs:
        raise SystemExit("No llm/random runs with reward_patch_audit.jsonl found")

    summaries, grounding_rows, samples = [], [], []
    by_layout_llm = defaultdict(list)
    for r in runs:
        tag = f"{r['layout']}/{r['method_dir']}/{r['seed']}"
        print(f"--> {tag}")
        batches = load_batches(r["dir"] / "reward_patch_audit.jsonl")
        df, calls = proposal_rows(batches, args.visible_window)
        if df.empty:
            df = pd.DataFrame(columns=["status", "reason", "step", "agent_idx", "adj", "offset",
                                       "in_visible", "episode", "vis_start", "vis_end",
                                       "base_reward_target", "reasoning"])
        _, raw_order = load_performance(r["dir"] / "performance_log.jsonl")
        traj = load_trajectory(r["dir"] / "trajectory_log.jsonl", raw_order)

        applied = df[df["status"] == "applied"]
        nz = applied[applied["adj"] != 0]
        s = {
            "layout": r["layout"], "method": r["method"], "seed": r["seed"],
            "calls": len(calls),
            "calls_with_>=1_proposal_pct": 100 * np.mean([c["n_total"] > 0 for c in calls]) if calls else np.nan,
            "proposals_per_call": np.mean([c["n_total"] for c in calls]) if calls else np.nan,
            "proposals": len(df),
            "applied": len(applied),
            "applied_nonzero": len(nz),
            "applied_zero": len(applied) - len(nz),
            "applied_in_visible_window_pct": 100 * applied["in_visible"].mean() if len(applied) else np.nan,
            "positive_share_of_nonzero_pct": 100 * (nz["adj"] > 0).mean() if len(nz) else np.nan,
            "mean_abs_adj": nz["adj"].abs().mean() if len(nz) else np.nan,
            "bonus_sum_agent0": applied.loc[applied["agent_idx"] == 0, "adj"].sum(),
            "bonus_sum_agent1": applied.loc[applied["agent_idx"] == 1, "adj"].sum(),
            "patches_agent0": int((applied["agent_idx"] == 0).sum()),
            "patches_agent1": int((applied["agent_idx"] == 1).sum()),
            "has_trajectory": bool(traj),
        }
        for reason, k in df[df["status"] == "rejected"]["reason"].value_counts().items():
            s[f"rejected_{reason}"] = int(k)
        s.update(model_io_summary(r["dir"] / "model_io_log.jsonl"))

        gsum, pp = ([], pd.DataFrame())
        if traj:
            gsum, pp = grounding(df, calls, traj)
            for g in gsum:
                g.update({"layout": r["layout"], "method": r["method"], "seed": r["seed"]})
            grounding_rows += gsum
            if r["method_dir"].lower().startswith("llm"):
                sm = manual_sample(df, traj, args.audit_n, args.seed)
                if not sm.empty:
                    sm.insert(0, "run", tag)
                    samples.append(sm)
        else:
            print(f"    no trajectory log -> grounding check skipped for {tag}")

        summaries.append(s)
        safe = tag.replace("/", "_")
        df.drop(columns=["reasoning"]).to_csv(out / f"proposals_{safe}.csv", index=False)
        plot_run(df, gsum, tag, out / f"audit_{safe}.png")
        if r["method_dir"].lower() == "llm":   # random control mimics the v1 LLM
            by_layout_llm[r["layout"]].append((df, calls))

    summary = pd.DataFrame(summaries)
    summary.to_csv(out / "patch_audit_summary.csv", index=False)
    grounding_df = pd.DataFrame(grounding_rows)
    grounding_df.to_csv(out / "grounding_check.csv", index=False)
    if samples:
        pd.concat(samples, ignore_index=True).to_csv(out / "manual_audit_sample.csv", index=False)

    for layout, items in by_layout_llm.items():
        d = out / layout
        d.mkdir(exist_ok=True)
        with open(d / "random_patch_dist.json", "w", encoding="utf-8") as f:
            json.dump(random_dist(items), f, indent=2)

    pd.set_option("display.width", 220)
    print("\n=== Patch audit summary ===")
    print(summary.T.to_string(header=False))
    if not grounding_df.empty:
        print("\n=== Grounding check (applied non-zero patches) ===")
        cols = ["layout", "method", "seed", "sign", "n_patches", "hit_rate_exact_step", "hit_rate_ci95",
                "null_rate_random_step_same_window", "lift_exact (hit/null)", "hit_rate_within_1",
                "target_base_reward>0_rate", "null_base_reward>0_rate_visible"]
        print(grounding_df[cols].to_string(index=False, float_format=lambda v: f"{v:.3f}"))
    print(f"\nWrote outputs to {out}/  (random_patch_dist.json per layout in {out}/<layout>/)")


if __name__ == "__main__":
    main()
