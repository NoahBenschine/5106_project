"""Shared log loading for the Tier-0 analysis scripts.

Works with both the old logs (llm_training_mappo.py) and the v2 logs.

Run discovery: every performance_log.jsonl under --root is one run, named by its folders:
    <root>/<layout>/<method>/legacy/performance_log.jsonl   -> seed "legacy"
    <root>/<layout>/<method>/performance_log.jsonl          -> seed "legacy" (older layout)
    <root>/<layout>/<method>/seed<N>/performance_log.jsonl  -> seed "seed<N>"
<method> folder names: llm, baseline (or dry), random.
"""
import json
import warnings
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

METHOD_LABELS = {
    "llm": "MAPPO + LLM",
    "llm_v2_per_agent": "MAPPO + LLM (per-agent)",
    "baseline": "MAPPO Baseline",
    "dry": "MAPPO Baseline",
    "none": "MAPPO Baseline",
    "random": "Random patches",
    "baseline_shared": "Baseline (shared reward)",
    "llm_shared": "LLM (shared reward)",
    "random_shared": "Random patches (shared reward)",
    "llm_v2_per_agent_shared": "LLM per-agent (shared reward)",
    "llm_v2_per_agent_nozero": "MAPPO + LLM (per-agent, no 0.0 rule)",
    "llm_v2_per_agent_nozero_shared": "LLM per-agent, no 0.0 rule (shared reward)",
}
METHOD_COLORS = {
    "MAPPO + LLM": "#2b6cb0",
    "MAPPO Baseline": "#718096",
    "Random patches": "#dd6b20",
    "MAPPO + LLM (per-agent)": "#805ad5",
    "Baseline (shared reward)": "#4a5568",
    "LLM (shared reward)": "#1a4f8a",
    "Random patches (shared reward)": "#9c4221",
    "LLM per-agent (shared reward)": "#553c9a",
}
PRODUCTIVE_EVENTS = ("onion_pickup", "potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")
CONTRIB_EVENTS = ("potting_onion", "dish_pickup", "soup_pickup", "soup_delivery")


def load_jsonl(path):
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError:
                warnings.warn(f"{path}: skipping unreadable line {i + 1} (half-written?)")
    return rows


def discover_runs(root):
    root = Path(root)
    runs = []
    for perf in sorted(root.rglob("performance_log.jsonl")):
        parts = perf.parent.relative_to(root).parts
        # new runs: .../<layout>/<method>/seedN (any parent folders, e.g. runs/)
        # legacy runs: .../<layout>/<method>/legacy, or logs directly in <layout>/<method>
        last = parts[-1] if parts else ""
        if len(parts) >= 3 and (last == "legacy" or (last.startswith("seed") and last[4:].isdigit())):
            layout, method, seed = parts[-3:]
        elif len(parts) >= 2:
            # legacy runs: .../<layout>/<method> (e.g. runs/cramped_room/llm)
            layout, method, seed = parts[-2], parts[-1], "legacy"
        else:
            warnings.warn(f"Can't tell layout/method for {perf}; skipping")
            continue
        runs.append({
            "layout": layout,
            "method_dir": method,
            "method": METHOD_LABELS.get(method.lower(), method),
            "seed": seed,
            "dir": perf.parent,
        })
    return runs


# ------------------------------------------------------------------
# Performance log
# ------------------------------------------------------------------
def load_performance(path, horizon=400):
    """Returns (df, raw_order): raw_order = (episode, steps, env_reward) per log line, in file order.

    * Duplicate episodes (from resuming an old checkpoint) keep the LAST occurrence,
      i.e. the one consistent with the model that continued training.
    * cum_steps = cumulative env steps over kept episodes (old logs reset global_step on resume).
    * partial = episode cut short by the old wall-clock timeout. Its steps still count
      toward the sample budget; it is excluded from reward statistics.
    """
    raw = load_jsonl(path)
    # (episode, length, reward) per line in file order: lets load_trajectory line up old
    # trajectory logs that cover only part of the run
    raw_order = [(r["episode"], r["steps_in_episode"], float(r["episode_env_reward"])) for r in raw]
    rows = []
    for r in raw:
        tm = r.get("time_metrics", {})
        llm_stats = r.get("llm_stats") or {}
        rows.append({
            "episode": r["episode"],
            "steps_in_episode": r["steps_in_episode"],
            "logged_global_step": r.get("global_step"),
            "env_reward": float(r["episode_env_reward"]),
            "shaping_reward": float(r.get("episode_shaping_reward", np.nan)),
            "total_reward": float(r.get("episode_total_reward", np.nan)),
            "total_ep_sec": tm.get("total_ep_sec", np.nan),
            "env_step_sec": tm.get("env_step_sec", np.nan),
            "llm_eval_sec": tm.get("llm_eval_sec", np.nan),
            "ppo_update_sec": tm.get("ppo_update_sec", np.nan),
            "llm_timeouts": llm_stats.get("timeout", np.nan),
        })
    df = pd.DataFrame(rows)
    n_raw = len(df)
    df = df.drop_duplicates("episode", keep="last").sort_values("episode").reset_index(drop=True)
    df.attrs["n_duplicates_dropped"] = n_raw - len(df)
    df["soups"] = df["env_reward"] / 20.0
    df["partial"] = df["steps_in_episode"] < horizon
    df["cum_steps"] = df["steps_in_episode"].cumsum()
    df["cum_hours"] = df["total_ep_sec"].fillna(0).cumsum() / 3600.0
    return df, raw_order


# ------------------------------------------------------------------
# Trajectory log
# ------------------------------------------------------------------
def load_trajectory(path, perf_raw_order=None):
    """Returns {episode: [records]}; last occurrence of an episode wins.

    Handles three line formats, also mixed in one file (e.g. several trainings appended):
      * v2:        {"step":..., ..., "episode": N}
      * wrapped:   {"episode": N, "global_step":..., "record": {"step":..., ...}}
      * plain:     {"step":..., ...}   (no episode number)
    Plain records are split where 'step' resets and matched to performance-log lines by
    episode length + reward (see _align_blocks). If the file holds both numbered and plain
    records, each part is checked against this run's performance log and the part that
    agrees better is used; the other is assumed to come from a different training.
    """
    path = Path(path)
    if not path.exists():
        return {}
    numbered, plain = [], []          # lists of blocks; block = list of (episode|None, record)
    cur, cur_kind, prev_step = [], None, None
    for entry in load_jsonl(path):
        rec = entry.get("record", entry)
        kind = "numbered" if "episode" in entry else "plain"
        step = rec["step"]
        new_block = (
            not cur or kind != cur_kind
            or (kind == "numbered" and entry["episode"] != cur[0][0])
            or (kind == "plain" and (step == 1 or step <= prev_step))
        )
        if new_block and cur:
            (numbered if cur_kind == "numbered" else plain).append(cur)
            cur = []
        cur.append((entry["episode"] if kind == "numbered" else None, rec))
        cur_kind, prev_step = kind, step
    if cur:
        (numbered if cur_kind == "numbered" else plain).append(cur)

    candidates = {}
    if numbered:
        candidates["episode-numbered records"] = {b[0][0]: [r for _, r in b] for b in numbered}
    if plain:
        labels = _align_blocks(path, plain, perf_raw_order)
        candidates["plain step records"] = {ep: [r for _, r in b] for ep, b in zip(labels, plain)}
    if len(candidates) <= 1 or perf_raw_order is None:
        return next(iter(candidates.values()), {})

    # Mixed file: keep the part that matches this run's performance log
    scores = {name: _signature_agreement(d, perf_raw_order) for name, d in candidates.items()}
    # Rank by match rate on informative episodes (some reward or an unusual length):
    # zero-reward full-length episodes look the same in every run, so they prove nothing.
    best = max(scores, key=lambda k: (scores[k][0] / max(scores[k][1], 1), scores[k][0]))
    detail = "; ".join(f"{k}: {mi}/{ni} informative episodes match ({m}/{n} overall)"
                       for k, (mi, ni, m, n) in scores.items())
    warnings.warn(f"{path}: file mixes record formats ({detail}). Using the {best} only; "
                  f"the rest is assumed to be from a different training.")
    return candidates[best]


def _signature_agreement(traj_by_ep, perf_raw):
    """(informative matches, informative eps, all matches, all eps) vs the perf log.

    An episode's signature is (length, total sparse reward). 'Informative' = not the common
    zero-reward full-length signature, which every run produces early in training.
    """
    last = {}
    for p in perf_raw:
        if isinstance(p, (tuple, list)):
            last[p[0]] = (int(p[1]), round(float(p[2]), 3))
    lengths = [v[0] for v in last.values()]
    boring = (max(set(lengths), key=lengths.count), 0.0) if lengths else None
    mi = ni = m = 0
    for ep, recs in traj_by_ep.items():
        sig = (len(recs), round(sum(float(r.get("sparse", 0)) for r in recs), 3))
        hit = last.get(ep) == sig
        m += hit
        if sig != boring:
            ni += 1
            mi += hit
    return mi, ni, m, len(traj_by_ep)


def _align_blocks(path, blocks, perf_raw):
    """Episode labels for old (episode-less) trajectory blocks.

    perf_raw: list of (episode, steps_in_episode, env_reward) per performance-log line, in file
    order (plain episode numbers also accepted). Same count -> i-th block = i-th line. Otherwise
    the trajectory covers only part of the run (logging started late, file cleared, crash), so
    find the contiguous stretch of performance lines whose (length, reward) match the blocks.
    """
    if perf_raw is None:
        return list(range(1, len(blocks) + 1))
    eps = [p[0] if isinstance(p, (tuple, list)) else p for p in perf_raw]
    if len(eps) == len(blocks):
        return eps
    has_sig = all(isinstance(p, (tuple, list)) for p in perf_raw)
    T, P = len(blocks), len(perf_raw)
    if has_sig and 0 < T < P:
        sig_t = [(len(b), round(sum(float(r.get("sparse", 0)) for _, r in b), 3)) for b in blocks]
        sig_p = [(int(p[1]), round(float(p[2]), 3)) for p in perf_raw]
        scores = [sum(a == b for a, b in zip(sig_t, sig_p[k:k + T])) for k in range(P - T + 1)]
        best = max(scores)
        best_ks = [k for k, s in enumerate(scores) if s == best]
        if best / T >= 0.9:
            k = best_ks[-1]
            msg = (f"{path}: trajectory has {T} episodes, performance log {P} lines; matched them to "
                   f"performance lines {k + 1}-{k + T} (episodes {eps[k]}-{eps[k + T - 1]}) by episode "
                   f"length + reward ({best}/{T} agree)")
            if len(best_ks) > 1:
                msg += (f". WARNING: {len(best_ks)} equally good positions (e.g. many zero-reward "
                        f"episodes); used the latest one")
            warnings.warn(msg)
            return eps[k:k + T]
    warnings.warn(
        f"{path}: {T} trajectory episodes vs {P} performance lines and no matching stretch found; "
        f"numbering trajectory episodes 1..N (likely misaligned - treat behaviour metrics as unreliable)"
    )
    return list(range(1, T + 1))


def _pot_items(rec):
    return sum(int(p.get("items", 0)) for p in rec.get("pots", []))


def episode_events(records, agents=("a0", "a1")):
    """{step: {agent: set(events)}} for one episode.

    Uses logged events (v2) when present; otherwise infers them from held-object changes
    (old logs). The record at step t is the state AFTER the action at step t, so an event
    at step t was caused by that step's action - the same step a patch at t rewards.
    """
    out = {}
    prev_hold = {a: "empty" for a in agents}
    prev_items = 0
    for rec in records:
        t = rec["step"]
        ev = {a: set() for a in agents}
        if "events" in rec:
            for a in agents:
                ev[a] = set(rec["events"].get(a, []))
        else:
            items = _pot_items(rec)
            for a in agents:
                h0, h1 = prev_hold[a], rec["agents"][a]["hold"]
                if h0 == h1:
                    continue
                if h0 == "empty":
                    ev[a].add({"onion": "onion_pickup", "dish": "dish_pickup",
                               "tomato": "tomato_pickup", "soup": "soup_pickup"}.get(h1, f"{h1}_pickup"))
                elif h0 == "dish" and h1 == "soup":
                    ev[a].add("soup_pickup")
                elif h1 == "empty":
                    if h0 == "onion":
                        ev[a].add("potting_onion" if items > prev_items else "onion_drop")
                    elif h0 == "soup":
                        ev[a].add("soup_delivery" if rec.get("sparse", 0) > 0 else "soup_drop")
                    else:
                        ev[a].add(f"{h0}_drop")
            prev_items = items
        for a in agents:
            prev_hold[a] = rec["agents"][a]["hold"]
        out[t] = ev
    return out


def behavior_summary(traj_by_ep, episodes):
    """Per-agent role metrics over the given episodes."""
    agents = ("a0", "a1")
    steps = 0
    empty = defaultdict(int)
    contrib = {a: defaultdict(int) for a in agents}
    imbalances = []
    for ep in episodes:
        recs = traj_by_ep.get(ep)
        if not recs:
            continue
        evs = episode_events(recs)
        ep_c = {a: 0 for a in agents}
        for rec in recs:
            steps += 1
            for a in agents:
                if rec["agents"][a]["hold"] == "empty":
                    empty[a] += 1
                for e in evs[rec["step"]][a]:
                    if e in PRODUCTIVE_EVENTS:
                        contrib[a][e] += 1
                    if e in CONTRIB_EVENTS:
                        ep_c[a] += 1
        tot = ep_c["a0"] + ep_c["a1"]
        if tot > 0:
            imbalances.append(abs(ep_c["a0"] - ep_c["a1"]) / tot)
    if steps == 0:
        return None
    row = {"n_steps": steps, "n_episodes_with_traj": sum(1 for e in episodes if traj_by_ep.get(e))}
    for a in agents:
        row[f"{a}_empty_pct"] = 100.0 * empty[a] / steps
        for e in PRODUCTIVE_EVENTS:
            row[f"{a}_{e}"] = contrib[a][e]
        row[f"{a}_contrib_events"] = sum(contrib[a][e] for e in CONTRIB_EVENTS)
    row["empty_gap_pts"] = abs(row["a0_empty_pct"] - row["a1_empty_pct"])
    c0, c1 = row["a0_contrib_events"], row["a1_contrib_events"]
    row["contrib_share_a0"] = c0 / (c0 + c1) if (c0 + c1) else np.nan
    row["contrib_imbalance_pooled"] = abs(c0 - c1) / (c0 + c1) if (c0 + c1) else np.nan
    row["contrib_imbalance_mean_per_ep"] = float(np.mean(imbalances)) if imbalances else np.nan
    return row
