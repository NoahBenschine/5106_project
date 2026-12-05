"""Offline LLM replay: does the prompt bias the LLM toward agent 0? (no training)

Takes real 10-step windows from a run's trajectory_log.jsonl (the same windows the
training loop sends: the last 10 steps before step 100/200/300/400) and sends each
window to the LLM under three conditions:

  v1            original prompt + schema (what your existing LLM runs used)
  v2_noswap     per-agent prompt, A = real agent 0
  v2_swap       per-agent prompt, A = real agent 1   (same window, order flipped)
  v2nz_noswap   v2 without "use 0.0 if evidence is weak"   (opt-in: --conditions)
  v2nz_swap     same, order flipped

Then it measures, per condition:
  * share of the bonus going to real agent 0 (v1 runs: ~99.7%)
  * proposals rejected because they target a step outside the window (the off-by-one)
  * offset of the chosen step from the window end (does it always pick the last step?)
  * grounding: P(target agent had a productive event at the patched step) vs a random
    step of the same window, same agent
  * positional bias (v2 only, paired windows): does the bonus follow the LETTER
    (same bonus for "A" whoever A is) or the AGENT (same bonus for real agent 0 in
    both orders)? letter_consistency << agent_consistency means positional bias.

Calls are appended to <out>/replay_calls.jsonl as they finish; re-running the same
command skips calls already done, so you can stop and resume.

Usage:
  python llm_replay_bias_test.py --run_dir asymmetric_advantages/llm --n_windows 60            # v2 with layout grid
  python llm_replay_bias_test.py --run_dir asymmetric_advantages/llm --n_windows 60 --no_grid  # v2 without grid
  python llm_replay_bias_test.py --run_dir cramped_room/baseline --n_windows 60 --mock   # no Ollama, tests the script
Cost: n_windows x 3 calls x ~8 s  ->  60 windows is about 25 minutes.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from pydantic import ValidationError

from analysis_common import PRODUCTIVE_EVENTS, episode_events, load_jsonl, load_performance, load_trajectory
from prompt_builder_compact import (build_counterfactual_prompt, build_counterfactual_prompt_v2,
                                    build_environment_context)
from reward_patching import (CounterfactualFeedback, apply_reward_patches, parse_feedback,
                             parse_per_agent_feedback, per_agent_schema, verdicts_to_patches)

CONDITIONS = ("v1", "v2_noswap", "v2_swap", "v2nz_noswap", "v2nz_swap")
DEFAULT_CONDITIONS = ("v1", "v2_noswap", "v2_swap")
PAIRS = {"v2": ("v2_noswap", "v2_swap"), "v2nz": ("v2nz_noswap", "v2nz_swap")}
KNOWN_LAYOUTS = ("cramped_room", "asymmetric_advantages", "coordination_ring", "forced_coordination",
                 "counter_circuit", "counter_circuit_o_1order")


# ----------------------------------------------------------------------------
# Layout grid (environment context)
# ----------------------------------------------------------------------------
def infer_layout(run_dir):
    """--layout not given: try the run's config.json, then a known layout name in the path."""
    cfg = run_dir / "config.json"
    if cfg.exists():
        try:
            return json.loads(cfg.read_text(encoding="utf-8"))["layout"]
        except Exception:
            pass
    for part in reversed(run_dir.resolve().parts):
        if part in KNOWN_LAYOUTS:
            return part
    raise SystemExit(f"Can't tell the layout of {run_dir}; pass --layout")


def load_env_context(layout):
    here = os.path.dirname(os.path.abspath(__file__))
    src = os.environ.get("OVERCOOKED_SRC", os.path.join(here, "overcooked_ai", "src"))
    sys.path.insert(0, os.path.abspath(src))
    from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
    return build_environment_context(OvercookedGridworld.from_layout_name(layout), layout)


def check_grid_alignment(traj, env_ctx, max_checks=200):
    """Logged pot positions (x, y) must land on 'P' at grid[y][x]; otherwise the legend is wrong."""
    grid = env_ctx["grid"]
    ok = bad = 0
    examples = []
    for recs in traj.values():
        for r in recs:
            for pot in r.get("pots", []):
                x, y = pot["pos"]
                tile = grid[y][x] if 0 <= y < len(grid) and 0 <= x < len(grid[y]) else None
                if tile == "P":
                    ok += 1
                else:
                    bad += 1
                    if len(examples) < 3:
                        examples.append(((x, y), tile))
            if ok + bad >= max_checks:
                break
        if ok + bad >= max_checks:
            break
    if bad:
        raise SystemExit(f"Grid/position mismatch: {bad}/{ok + bad} logged pot positions are not on a 'P' "
                         f"tile at grid[y][x] (e.g. {examples}). The x/y legend in the prompt would be wrong.")
    print(f"Grid check: {ok}/{ok} logged pot positions land on 'P' at grid[y][x]"
          if ok else "Grid check: no logged pots to check against")


# ----------------------------------------------------------------------------
# Window sampling
# ----------------------------------------------------------------------------
def sample_windows(traj, n, rng, interval, window, ep_min, ep_max):
    cands = []
    for ep, recs in traj.items():
        if not (ep_min <= ep <= ep_max):
            continue
        last = recs[-1]["step"]
        for end in range(interval, last + 1, interval):
            cands.append((ep, end))
    if not cands:
        raise SystemExit("No windows in the chosen episode range")
    idx = rng.choice(len(cands), size=min(n, len(cands)), replace=False)
    out = []
    for wid, i in enumerate(sorted(idx)):
        ep, end = cands[i]
        by_step = {r["step"]: r for r in traj[ep]}
        vis = [by_step[s] for s in range(end - window + 1, end + 1) if s in by_step]
        cand_steps = [s for s in range(end - interval + 1, end + 1) if s in by_step]
        out.append({"window_id": wid, "episode": ep, "end_step": end,
                    "visible": vis, "candidate_steps": cand_steps})
    return out


# ----------------------------------------------------------------------------
# LLM call (real or mock)
# ----------------------------------------------------------------------------
class OllamaCaller:
    def __init__(self, args):
        import ollama
        self.client = ollama.Client(host=args.ollama_host, timeout=args.timeout)
        self.args = args

    def __call__(self, prompt, schema, num_predict):
        a = self.args
        resp = self.client.chat(
            model=a.model, messages=[{"role": "user", "content": prompt}], format=schema,
            keep_alive="24h",
            options={"num_ctx": a.num_ctx, "num_predict": num_predict, "num_thread": a.num_thread,
                     "temperature": a.temperature, "seed": a.seed},
        )
        try:
            done_reason = resp["done_reason"]
        except Exception:
            done_reason = getattr(resp, "done_reason", None)
        return resp["message"]["content"], done_reason


class MockCaller:
    """Imitates the observed bias (first-listed agent, last step) to test the script."""

    def __call__(self, prompt, schema, num_predict):
        last = int(prompt.strip().splitlines()[-1].split("|")[0])
        if "agent_A" in prompt:
            return json.dumps({"agent_A": {"step": last, "reward_bonus": 0.5, "reasoning": "mock"},
                               "agent_B": {"step": last, "reward_bonus": 0.0, "reasoning": "mock"}}), "stop"
        return json.dumps({"patches": [{"step": last + 1, "agent_idx": 0, "reward_bonus": 1.0,
                                        "reasoning": "mock"},
                                       {"step": last, "agent_idx": 0, "reward_bonus": 0.5,
                                        "reasoning": "mock"}]}), "stop"


def run_call(caller, w, condition, args, env_ctx=None):
    steps = [r["step"] for r in w["visible"]]
    swap = None
    label_to_agent = None
    if condition == "v1":
        prompt = build_counterfactual_prompt(w["visible"], env_ctx)   # v1 ignores it, as in training
        schema, parse, num_predict = CounterfactualFeedback.model_json_schema(), parse_feedback, args.num_predict_v1
    else:
        swap = condition.endswith("_swap")
        variant = "nozero" if condition.startswith("v2nz") else "default"
        prompt, label_to_agent = build_counterfactual_prompt_v2(w["visible"], env_ctx, swap, variant)
        schema, parse, num_predict = per_agent_schema(steps), parse_per_agent_feedback, args.num_predict_v2

    row = {"window_id": w["window_id"], "episode": w["episode"], "end_step": w["end_step"],
           "condition": condition, "swap": swap, "label_to_agent": label_to_agent,
           "status": None, "error": None, "raw_response": None, "done_reason": None}
    t0 = time.time()
    raw = None
    for attempt in range(args.retries + 1):
        try:
            raw, row["done_reason"] = caller(prompt, schema, num_predict)
            break
        except Exception as e:
            row["status"] = "timeout" if "timeout" in type(e).__name__.lower() else "error"
            row["error"] = f"{type(e).__name__}: {e}"
    row["latency_sec"] = time.time() - t0
    row["raw_response"] = raw
    patches, letter_bonus = [], None
    if raw is not None:
        try:
            parsed = parse(raw)
            if condition == "v1":
                patches = parsed.patches
            else:
                patches = verdicts_to_patches(parsed, label_to_agent)
                letter_bonus = {"A": parsed.agent_A.reward_bonus, "B": parsed.agent_B.reward_bonus}
            row["status"], row["error"] = "ok", None
        except (ValidationError, ValueError) as e:
            row["status"], row["error"] = "invalid_feedback", str(e)[:1000]

    # Same acceptance logic as training: candidates = the 100-step slice ending at end_step
    zeros = [[0.0, 0.0] for _ in w["candidate_steps"]]
    _, audit = apply_reward_patches(zeros, w["candidate_steps"], patches)
    row["audit"] = audit
    row["letter_bonus"] = letter_bonus
    return row


# ----------------------------------------------------------------------------
# Analysis
# ----------------------------------------------------------------------------
def summarize(calls, windows, traj):
    wmap = {w["window_id"]: w for w in windows}
    ev_cache = {}

    def evs(ep):
        if ep not in ev_cache:
            ev_cache[ep] = episode_events(traj[ep])
        return ev_cache[ep]

    def prod(ep, t, a):
        e = evs(ep).get(t)
        return None if e is None else any(x in PRODUCTIVE_EVENTS for x in e[f"a{a}"])

    rows, patch_rows = [], []
    for c in calls:
        w = wmap[c["window_id"]]
        vis_steps = [r["step"] for r in w["visible"]]
        b = [0.0, 0.0]
        for a in c["audit"]:
            if a.get("step") is None:
                continue
            pr = {"condition": c["condition"], "window_id": c["window_id"], "status": a["status"],
                  "reason": a.get("reason", ""), "agent_idx": a["agent_idx"],
                  "offset": a["step"] - c["end_step"], "adj": a.get("llm_adjustment", np.nan)}
            if a["status"] == "applied":
                b[a["agent_idx"]] += a["llm_adjustment"]
                if a["llm_adjustment"] != 0:
                    pr["hit"] = prod(c["episode"], a["step"], a["agent_idx"])
                    flags = [prod(c["episode"], s, a["agent_idx"]) for s in vis_steps]
                    flags = [f for f in flags if f is not None]
                    pr["null"] = float(np.mean(flags)) if flags else np.nan
            patch_rows.append(pr)
        rows.append({"condition": c["condition"], "window_id": c["window_id"], "status": c["status"],
                     "bonus_agent0": b[0], "bonus_agent1": b[1],
                     "bonus_A": (c["letter_bonus"] or {}).get("A"),
                     "bonus_B": (c["letter_bonus"] or {}).get("B"),
                     "latency_sec": c["latency_sec"],
                     "truncated": c.get("done_reason") == "length"})
    per_call = pd.DataFrame(rows)
    patches = pd.DataFrame(patch_rows)

    summary = []
    for cond in CONDITIONS:
        pc = per_call[per_call["condition"] == cond]
        if pc.empty:
            continue
        pp = patches[patches["condition"] == cond] if not patches.empty else pd.DataFrame()
        applied = pp[pp["status"] == "applied"] if len(pp) else pp
        nz = applied[applied["adj"] != 0] if len(applied) else applied
        abs0, abs1 = pc["bonus_agent0"].abs().sum(), pc["bonus_agent1"].abs().sum()
        pos = nz[nz["adj"] > 0] if len(nz) else nz
        hit = pos["hit"].dropna().astype(float) if len(pos) else pd.Series(dtype=float)
        null = pos["null"].dropna() if len(pos) else pd.Series(dtype=float)
        s = {
            "condition": cond, "calls": len(pc),
            "ok_pct": 100 * (pc["status"] == "ok").mean(),
            "timeout_or_error_pct": 100 * pc["status"].isin(["timeout", "error"]).mean(),
            "truncated_by_num_predict_pct": 100 * pc["truncated"].mean(),
            "proposals": len(pp),
            "rejected_outside_window_pct": 100 * (pp["reason"] == "step_outside_window").mean() if len(pp) else np.nan,
            "applied_nonzero": len(nz),
            "agent0_share_of_abs_bonus_pct": 100 * abs0 / (abs0 + abs1) if (abs0 + abs1) else np.nan,
            "agent0_share_of_nonzero_patches_pct": 100 * (nz["agent_idx"] == 0).mean() if len(nz) else np.nan,
            "last_step_share_pct": 100 * (applied["offset"] == 0).mean() if len(applied) else np.nan,
            "mean_bonus_agent0": pc["bonus_agent0"].mean(),
            "mean_bonus_agent1": pc["bonus_agent1"].mean(),
            "positive_patches": len(pos),
            "grounding_hit_rate": hit.mean() if len(hit) else np.nan,
            "grounding_null_rate": null.mean() if len(null) else np.nan,
            "latency_median_s": pc["latency_sec"].median(),
        }
        okc = pc[pc["status"] == "ok"]
        b0, b1 = okc["bonus_agent0"].fillna(0), okc["bonus_agent1"].fillna(0)
        acted = (b0 != 0) | (b1 != 0)
        s["calls_with_nonzero_bonus_pct"] = 100 * acted.mean() if len(okc) else np.nan
        # same nonzero bonus to both agents = extra reward, but no credit assignment
        s["same_bonus_both_agents_pct_of_acting"] = (100 * ((b0 == b1) & acted).sum() / acted.sum()
                                                    if acted.sum() else np.nan)
        s["grounding_lift"] = (s["grounding_hit_rate"] / s["grounding_null_rate"]
                               if s["grounding_null_rate"] else np.nan)
        if cond != "v1":
            s["mean_bonus_letter_A"] = pc["bonus_A"].mean()
            s["mean_bonus_letter_B"] = pc["bonus_B"].mean()
        summary.append(s)
    summary = pd.DataFrame(summary)

    # Positional-bias test on paired windows (both orders parsed OK), per v2 prompt variant
    paired = {}
    for name, (c_no, c_sw) in PAIRS.items():
        a = per_call[(per_call["condition"] == c_no) & (per_call["status"] == "ok")].set_index("window_id")
        b = per_call[(per_call["condition"] == c_sw) & (per_call["status"] == "ok")].set_index("window_id")
        common = a.index.intersection(b.index)
        if not len(common):
            continue
        a, b = a.loc[common], b.loc[common]
        agent_diff = ((a["bonus_agent0"] - b["bonus_agent0"]).abs()
                      + (a["bonus_agent1"] - b["bonus_agent1"]).abs()) / 2
        letter_diff = ((a["bonus_A"] - b["bonus_A"]).abs() + (a["bonus_B"] - b["bonus_B"]).abs()) / 2
        paired[name] = {
            "paired_windows": len(common),
            "agent_inconsistency (mean |bonus change| per real agent when order flips)": agent_diff.mean(),
            "letter_inconsistency (mean |bonus change| per letter when order flips)": letter_diff.mean(),
            "A_gets_more_pct (both orders)": 100 * np.mean(
                np.r_[(a["bonus_A"] > a["bonus_B"]), (b["bonus_A"] > b["bonus_B"])]),
            "B_gets_more_pct (both orders)": 100 * np.mean(
                np.r_[(a["bonus_A"] < a["bonus_B"]), (b["bonus_A"] < b["bonus_B"])]),
        }
    return summary, (paired or None), per_call, patches


def plot(summary, paired, patches, out):
    fig, axes = plt.subplots(1, 4, figsize=(20, 4.2))
    conds = list(summary["condition"])
    colors = {"v1": "#718096", "v2_noswap": "#2b6cb0", "v2_swap": "#805ad5",
              "v2nz_noswap": "#2f855a", "v2nz_swap": "#d69e2e"}
    cs = [colors.get(c, "#999") for c in conds]

    axes[0].bar(conds, summary["agent0_share_of_abs_bonus_pct"], color=cs)
    axes[0].axhline(50, color="k", linestyle=":", linewidth=1)
    axes[0].set_title("Share of |bonus| to real agent 0 (%)\n(50 = unbiased)")
    axes[0].set_ylim(0, 105)

    if not patches.empty:
        lo, hi = int(min(patches["offset"].min(), -9)), int(max(patches["offset"].max(), 1))
        bins = np.arange(lo - 0.5, hi + 1.5)
        for c in conds:
            sub = patches[patches["condition"] == c]
            axes[1].hist(sub["offset"], bins=bins, histtype="step", linewidth=2,
                         color=colors.get(c), label=c, density=True)
        axes[1].axvline(0.5, color="#c53030", linestyle="--", linewidth=1)
        axes[1].legend(frameon=False)
    axes[1].set_title("Target step - window end\n(right of red line = outside window)")

    x = np.arange(len(conds))
    axes[2].bar(x - 0.18, summary["grounding_hit_rate"], 0.36, color=cs, label="patched step")
    axes[2].bar(x + 0.18, summary["grounding_null_rate"], 0.36, color="#cbd5e0", label="random step, same window")
    axes[2].set_xticks(x)
    axes[2].set_xticklabels(conds)
    axes[2].set_title("Grounding: P(productive event)\nfor positive patches")
    axes[2].legend(frameon=False, fontsize=9)

    if paired:
        names = list(paired)
        x = np.arange(len(names))
        for j, (lab, col) in enumerate((("by real agent", "#2f855a"), ("by letter", "#c53030"))):
            vals = [[v for k, v in paired[n].items() if "inconsistency" in k][j] for n in names]
            axes[3].bar(x + (j - 0.5) * 0.36, vals, 0.36, color=col, label=lab)
        axes[3].set_xticks(x)
        axes[3].set_xticklabels([f"{n} (n={paired[n]['paired_windows']})" for n in names])
        axes[3].legend(frameon=False, fontsize=9)
        axes[3].set_title("Bonus change when A/B order flips\n(lower = what the bonus follows)")
    else:
        axes[3].set_title("No paired v2 windows")
    for ax in axes:
        ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(out / "fig_replay_bias.png", dpi=180)
    plt.close()


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--run_dir", required=True, help="folder with trajectory_log.jsonl + performance_log.jsonl")
    p.add_argument("--layout", default=None, help="default: from config.json or the run_dir path")
    p.add_argument("--no_grid", action="store_true",
                   help="leave the layout grid out of the v2 prompt (reproduces the earlier replay)")
    p.add_argument("--out", default=None)
    p.add_argument("--n_windows", type=int, default=60)
    p.add_argument("--conditions", nargs="+", default=list(DEFAULT_CONDITIONS), choices=CONDITIONS)
    p.add_argument("--episode_min", type=int, default=None, help="default: second half of the run")
    p.add_argument("--episode_max", type=int, default=None)
    p.add_argument("--interval", type=int, default=100, help="llm_patch_interval used in training")
    p.add_argument("--window", type=int, default=10, help="llm_window_size used in training")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", default="qwen2.5:1.5b")
    p.add_argument("--temperature", type=float, default=0.1)
    p.add_argument("--num_predict_v1", type=int, default=100)
    p.add_argument("--num_predict_v2", type=int, default=250)
    p.add_argument("--num_ctx", type=int, default=1024)
    p.add_argument("--num_thread", type=int, default=4)
    p.add_argument("--timeout", type=float, default=90)
    p.add_argument("--retries", type=int, default=1)
    p.add_argument("--ollama_host", default=None)
    p.add_argument("--mock", action="store_true", help="fake biased LLM, to test the script without Ollama")
    args = p.parse_args()

    run_dir = Path(args.run_dir)
    default_out = (f"evaluation/llm_replay/{run_dir.as_posix().strip('./').replace('/', '_')}"
                   + ("_nogrid" if args.no_grid else "_grid") + ("_mock" if args.mock else ""))
    out = Path(args.out or default_out)
    out.mkdir(parents=True, exist_ok=True)

    _, raw_order = load_performance(run_dir / "performance_log.jsonl")
    traj = load_trajectory(run_dir / "trajectory_log.jsonl", raw_order)
    if not traj:
        raise SystemExit(f"No trajectory_log.jsonl in {run_dir}")

    env_ctx = None
    if not args.no_grid:
        args.layout = args.layout or infer_layout(run_dir)
        env_ctx = load_env_context(args.layout)
        check_grid_alignment(traj, env_ctx)
        print(f"Layout {args.layout}:\n  " + "\n  ".join(env_ctx["grid"]))
    eps = sorted(traj)
    ep_min = args.episode_min if args.episode_min is not None else eps[len(eps) // 2]
    ep_max = args.episode_max if args.episode_max is not None else eps[-1]
    windows = sample_windows(traj, args.n_windows, np.random.default_rng(args.seed),
                             args.interval, args.window, ep_min, ep_max)
    print(f"{len(windows)} windows from episodes {ep_min}-{ep_max} of {run_dir}")

    calls_path = out / "replay_calls.jsonl"
    # Only reuse earlier calls made by the same caller/settings (never mix mock and real results)
    caller_id = "mock" if args.mock else (f"ollama:{args.model}:T{args.temperature}:"
                                          f"np{args.num_predict_v1}/{args.num_predict_v2}:seed{args.seed}")
    caller_id += ":nogrid" if args.no_grid else ":grid"   # never mix grid and no-grid answers
    done, ignored = {}, 0
    if calls_path.exists():
        for c in load_jsonl(calls_path):
            if c.get("caller_id") != caller_id:
                ignored += 1
                continue
            done[(c["window_id"], c["condition"], c["episode"], c["end_step"])] = c
    if ignored:
        print(f"[note] ignoring {ignored} earlier calls in {calls_path} made with a different "
              f"LLM/settings (or before this check existed); they are not counted")
    print(f"Caller: {caller_id} | reusing {len(done)} finished calls")
    caller = MockCaller() if args.mock else OllamaCaller(args)
    with open(out / "replay_config.json", "w", encoding="utf-8") as f:
        json.dump({**vars(args), "episode_range": [ep_min, ep_max], "env_context": env_ctx,
                   "windows": [(w["episode"], w["end_step"]) for w in windows]}, f, indent=2)

    calls = []
    todo = len(windows) * len(args.conditions)
    k = 0
    for w in windows:
        for cond in args.conditions:
            k += 1
            key = (w["window_id"], cond, w["episode"], w["end_step"])
            if key in done:
                calls.append(done[key])
                continue
            row = run_call(caller, w, cond, args, env_ctx)
            row["caller_id"] = caller_id
            calls.append(row)
            with open(calls_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(row, default=str) + "\n")
            print(f"  [{k}/{todo}] ep {w['episode']} step {w['end_step']} {cond:<10} "
                  f"{row['status']:<16} {row['latency_sec']:.1f}s")

    summary, paired, per_call, patches = summarize(calls, windows, traj)
    summary.to_csv(out / "replay_summary.csv", index=False)
    per_call.to_csv(out / "replay_per_call.csv", index=False)
    patches.to_csv(out / "replay_patches.csv", index=False)
    if paired:
        with open(out / "replay_positional_bias.json", "w", encoding="utf-8") as f:
            json.dump(paired, f, indent=2)
    plot(summary, paired, patches, out)

    pd.set_option("display.width", 200)
    print("\n=== Replay summary ===")
    print(summary.set_index("condition").T.to_string(float_format=lambda v: f"{v:.3f}"))
    if paired:
        print("\n=== Positional bias (paired v2 windows) ===")
        for kk, v in paired.items():
            print(f"  {kk}: {v:.3f}" if isinstance(v, float) else f"  {kk}: {v}")
        print("  -> if the 'by letter' inconsistency is much lower than 'by real agent', the bonus"
              " follows the position, not the agent.")
    print(f"\nWrote {out}/")


if __name__ == "__main__":
    main()
