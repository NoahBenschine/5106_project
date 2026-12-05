"""Partner ablation: the direct lazy-agent test on saved checkpoints (no training).

For each checkpoint, play paired evaluation episodes under:
    full        both agents use the trained policy
    a0->stay    agent 0 replaced by STAY      (how much does the team need agent 0?)
    a1->stay    agent 1 replaced by STAY
    a0->random  agent 0 replaced by uniform-random actions
    a1->random  agent 1 replaced by uniform-random actions
Episodes are paired across conditions (same seeds), so differences aren't sampling noise.

Lazy agent k  <=>  removing k barely lowers reward while removing the other agent collapses it.
Reported: reward drop % per removed agent, the asymmetry |drop0 - drop1| / (drop0 + drop1), and
per-agent productive-event counts in the full condition (contribution imbalance).
Caveat: a STAY partner can block a corridor (e.g. cramped_room), so a drop can come from blocking,
not lost work. That's why both STAY and RANDOM replacements and the event counts are reported.

Use final_model.pt / latest_checkpoint.pt rather than best_model.pt (picked on a noisy max).

Usage:

      python partner_ablation.py --layout asymmetric_advantages \
            --ckpt "Baseline=checkpoints/mappo/asymmetric_advantages/dry/latest_checkpoint.pt" \
            --ckpt "LLM=checkpoints/mappo/asymmetric_advantages/llm/latest_checkpoint.pt" --episodes 30
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from torch.distributions.categorical import Categorical

from llm_training_mappo_v2 import Action, build_model, snapshot_event_counts

CONTRIB_EVENTS = ("potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")
CONDITIONS = {
    "full": ("policy", "policy"),
    "a0->stay": ("stay", "policy"),
    "a1->stay": ("policy", "stay"),
    "a0->random": ("random", "policy"),
    "a1->random": ("policy", "random"),
}


def load_policy(path, layout, horizon, device):
    _, env, model, _, _ = build_model(layout, horizon, device)
    ck = torch.load(path, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    try:
        model.load_state_dict(sd)
    except RuntimeError as e:
        raise SystemExit(f"Could not load {path} for layout '{layout}' (wrong layout?):\n{e}")
    model.eval()
    ck_cfg = ck.get("config", {}) if isinstance(ck, dict) else {}
    if ck_cfg.get("layout") and ck_cfg["layout"] != layout:
        raise SystemExit(f"{path} was trained on {ck_cfg['layout']}, not {layout}")
    return env, model, (ck.get("episode") if isinstance(ck, dict) else None)


def run_episode(env, model, controllers, greedy, ep_seed, device):
    torch.manual_seed(ep_seed)
    rng = np.random.default_rng(ep_seed)
    n_actions = len(Action.ALL_ACTIONS)
    stay_idx = Action.ACTION_TO_INDEX[Action.STAY]
    env.reset()
    total, done = 0.0, False
    while not done:
        lossless = env.lossless_state_encoding_mdp(env.state)
        obs = torch.tensor(np.array([lossless[0], lossless[1]]), dtype=torch.float32, device=device)
        with torch.no_grad():
            logits = model.actor_logits(obs)
        idx = []
        for i, c in enumerate(controllers):
            if c == "policy":
                a = int(logits[i].argmax()) if greedy else int(Categorical(logits=logits[i]).sample())
            elif c == "stay":
                a = stay_idx
            else:
                a = int(rng.integers(n_actions))
            idx.append(a)
        _, r, done, _ = env.step(tuple(Action.INDEX_TO_ACTION[a] for a in idx))
        total += r
    counts = snapshot_event_counts(env)
    ev = {f"a{i}_{e}": counts.get(e, [0, 0])[i] for i in (0, 1) for e in CONTRIB_EVENTS}
    return total, ev


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", required=True)
    p.add_argument("--ckpt", action="append", required=True, help="LABEL=PATH (repeatable)")
    p.add_argument("--episodes", type=int, default=30)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--policy_mode", choices=["sample", "greedy", "both"], default="sample",
                   help="sample = stochastic policy as in training (recommended; greedy often deadlocks)")
    p.add_argument("--out", default=None)
    args = p.parse_args()

    out = Path(args.out or f"evaluation/partner_ablation/{args.layout}")
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cpu")
    modes = ["sample", "greedy"] if args.policy_mode == "both" else [args.policy_mode]

    rows = []
    for spec in args.ckpt:
        label, path = spec.split("=", 1)
        env, model, ep = load_policy(path, args.layout, args.horizon, device)
        print(f"--> {label}: {path} (episode {ep})")
        for mode in modes:
            for cond, ctrl in CONDITIONS.items():
                for e in range(args.episodes):
                    r, ev = run_episode(env, model, ctrl, mode == "greedy", args.seed * 100_000 + e, device)
                    rows.append({"checkpoint": label, "policy_mode": mode, "condition": cond,
                                 "episode": e, "reward": r, **ev})
                sub = [x["reward"] for x in rows if x["checkpoint"] == label and x["condition"] == cond
                       and x["policy_mode"] == mode]
                print(f"    [{mode}] {cond:<11} reward {np.mean(sub):6.1f} +- {np.std(sub):5.1f}")

    df = pd.DataFrame(rows)
    df.to_csv(out / "ablation_episodes.csv", index=False)

    summ = []
    for (label, mode), g in df.groupby(["checkpoint", "policy_mode"]):
        means = g.groupby("condition")["reward"].mean()
        sems = g.groupby("condition")["reward"].sem()
        full = means.get("full", np.nan)
        row = {"checkpoint": label, "policy_mode": mode, "n_episodes": args.episodes}
        for cond in CONDITIONS:
            row[f"reward_{cond}"] = means.get(cond, np.nan)
            row[f"sem_{cond}"] = sems.get(cond, np.nan)
        for rep in ("stay", "random"):
            d0 = (full - means[f"a0->{rep}"]) / full if full > 0 else np.nan
            d1 = (full - means[f"a1->{rep}"]) / full if full > 0 else np.nan
            row[f"drop_pct_remove_a0_{rep}"] = 100 * d0
            row[f"drop_pct_remove_a1_{rep}"] = 100 * d1
            pos0, pos1 = max(d0, 0) if d0 == d0 else np.nan, max(d1, 0) if d1 == d1 else np.nan
            row[f"ablation_asymmetry_{rep}"] = (abs(pos0 - pos1) / (pos0 + pos1)
                                                if (pos0 + pos1) > 0 else np.nan)
        f = g[g["condition"] == "full"]
        c0 = f[[f"a0_{e}" for e in CONTRIB_EVENTS]].sum(axis=1)
        c1 = f[[f"a1_{e}" for e in CONTRIB_EVENTS]].sum(axis=1)
        row["contrib_a0_per_ep"] = c0.mean()
        row["contrib_a1_per_ep"] = c1.mean()
        tot = c0.sum() + c1.sum()
        row["contrib_imbalance"] = abs(c0.sum() - c1.sum()) / tot if tot else np.nan
        for e in CONTRIB_EVENTS:
            row[f"a0_{e}_per_ep"] = f[f"a0_{e}"].mean()
            row[f"a1_{e}_per_ep"] = f[f"a1_{e}"].mean()
        summ.append(row)
    summary = pd.DataFrame(summ)
    summary.to_csv(out / "ablation_summary.csv", index=False)

    # Figure
    for mode in modes:
        s = summary[summary["policy_mode"] == mode]
        fig, ax = plt.subplots(figsize=(1.8 + 2.6 * len(s), 4.5))
        conds = list(CONDITIONS)
        w = 0.8 / len(conds)
        colors = ["#2d3748", "#3182ce", "#dd6b20", "#90cdf4", "#fbd38d"]
        x = np.arange(len(s))
        for k, cond in enumerate(conds):
            ax.bar(x + (k - (len(conds) - 1) / 2) * w, s[f"reward_{cond}"], w,
                   yerr=1.96 * s[f"sem_{cond}"], color=colors[k], label=cond, capsize=2)
        ax.set_xticks(x)
        ax.set_xticklabels(s["checkpoint"])
        ax.set_ylabel("Env reward per episode (95% CI)")
        ax.set_title(f"Partner ablation - {args.layout} ({mode} policy)")
        ax.legend(frameon=False, fontsize=9, ncol=3)
        ax.grid(axis="y", alpha=0.25)
        plt.tight_layout()
        plt.savefig(out / f"fig_partner_ablation_{mode}.png", dpi=200)
        plt.close()

    pd.set_option("display.width", 220)
    cols = ["checkpoint", "policy_mode", "reward_full", "drop_pct_remove_a0_stay", "drop_pct_remove_a1_stay",
            "drop_pct_remove_a0_random", "drop_pct_remove_a1_random", "ablation_asymmetry_stay",
            "contrib_a0_per_ep", "contrib_a1_per_ep", "contrib_imbalance"]
    print("\n" + summary[cols].to_string(index=False, float_format=lambda v: f"{v:.2f}"))
    print("\nRead: a small drop when removing agent k (and a big one for the other) => agent k is lazy."
          "\nasymmetry/imbalance: 0 = balanced, 1 = one agent does everything.")
    print(f"Wrote {out}/")


if __name__ == "__main__":
    main()
