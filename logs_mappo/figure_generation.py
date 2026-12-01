import json
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def parse_performance_log(perf_path, run_name, window=25):
    rows = []
    for r in load_jsonl(perf_path):
        tm = r["time_metrics"]
        rows.append({
            "run": run_name,
            "episode": r["episode"],
            "global_step": r["global_step"],
            "steps_in_episode": r["steps_in_episode"],
            "env_reward": r["episode_env_reward"],
            "soups_delivered": r["episode_env_reward"] / 20.0,
            "shaping_reward": r["episode_shaping_reward"],
            "patched_reward": r.get("episode_patched_reward", np.nan),
            "total_reward": r["episode_total_reward"],
            "total_ep_sec": tm["total_ep_sec"],
            "env_step_sec": tm["env_step_sec"],
            "llm_eval_sec": tm["llm_eval_sec"],
            "ppo_update_sec": tm["ppo_update_sec"],
        })
    df = pd.DataFrame(rows).sort_values("episode").drop_duplicates("episode")
    df["cum_minutes"] = df["total_ep_sec"].cumsum() / 60.0
    df["reward_mean"] = df["env_reward"].rolling(window, min_periods=1).mean()
    df["reward_std"] = df["env_reward"].rolling(window, min_periods=1).std().fillna(0.0)
    df["soups_mean"] = df["soups_delivered"].rolling(window, min_periods=1).mean()
    return df


def summarize_patch_audit(audit_path):
    counts = {"nonzero_applied": 0, "zero_applied": 0, "rejected": 0}
    patch_rows = []
    for batch in load_jsonl(audit_path):
        for p in batch["patch_audit"]:
            status = p["status"]
            adj = p.get("llm_adjustment", 0.0)
            if status == "rejected":
                counts["rejected"] += 1
            elif adj == 0.0:
                counts["zero_applied"] += 1
            else:
                counts["nonzero_applied"] += 1

            patch_rows.append({
                "episode": batch["episode"],
                "global_step": batch["global_step"],
                "target_step": p.get("step"),
                "agent": p.get("agent"),
                "status": status,
                "reason": p.get("reason", ""),
                "llm_adjustment": adj,
            })
    return counts, pd.DataFrame(patch_rows)


def analyze_agent_behavior(traj_path, run_name, min_episode=500, grid_shape=(5, 4)):
    action_counts = {"a0": {}, "a1": {}}
    hold_counts = {"a0": {}, "a1": {}}
    pos_grids = {
        "a0": np.zeros((grid_shape[1], grid_shape[0]), dtype=int),
        "a1": np.zeros((grid_shape[1], grid_shape[0]), dtype=int),
    }
    pot_states = {"empty_or_partial": 0, "cooking": 0, "ready": 0}
    shaping_totals = {"a0": 0.0, "a1": 0.0}

    inferred_ep = 0
    prev_step = float("inf")
    total_steps = 0

    for entry in load_jsonl(traj_path):
        # Unwrap if nested under "record", otherwise use the line directly
        rec = entry["record"] if "record" in entry else entry
        step = rec["step"]

        # Track episode boundaries via step resets (step == 1 or step <= prev_step)
        if "episode" in entry:
            ep = entry["episode"]
        else:
            if step == 1 or step <= prev_step:
                inferred_ep += 1
            ep = inferred_ep
        prev_step = step

        if ep < min_episode:
            continue

        total_steps += 1

        # 1. Agent actions, held objects, and spatial positions
        for agent_id in ["a0", "a1"]:
            agent_data = rec["agents"][agent_id]
            act = str(agent_data["act"])
            hold = str(agent_data["hold"])
            x, y = agent_data["pos"]

            action_counts[agent_id][act] = action_counts[agent_id].get(act, 0) + 1
            hold_counts[agent_id][hold] = hold_counts[agent_id].get(hold, 0) + 1
            if 0 <= y < grid_shape[1] and 0 <= x < grid_shape[0]:
                pos_grids[agent_id][y, x] += 1

        # 2. Pot utilization
        pots = rec.get("pots", [])
        if any(p.get("ready", False) for p in pots):
            pot_states["ready"] += 1
        elif any(p.get("cooking", False) for p in pots):
            pot_states["cooking"] += 1
        else:
            pot_states["empty_or_partial"] += 1

        # 3. Per-agent shaping rewards
        shaping = rec.get("shaping", [0.0, 0.0])
        shaping_totals["a0"] += float(shaping[0])
        shaping_totals["a1"] += float(shaping[1])

    # Format into a flat summary DataFrame for CSV/Excel export & plotting
    rows = []
    for agent_id in ["a0", "a1"]:
        for act, count in action_counts[agent_id].items():
            rows.append({
                "run": run_name,
                "agent": agent_id,
                "category": "action",
                "label": act,
                "count": count,
                "pct": (count / total_steps * 100.0) if total_steps > 0 else 0.0,
            })
        for hold, count in hold_counts[agent_id].items():
            rows.append({
                "run": run_name,
                "agent": agent_id,
                "category": "hold",
                "label": hold,
                "count": count,
                "pct": (count / total_steps * 100.0) if total_steps > 0 else 0.0,
            })
        rows.append({
            "run": run_name,
            "agent": agent_id,
            "category": "shaping_per_step",
            "label": "mean_shaping",
            "count": total_steps,
            "pct": (shaping_totals[agent_id] / total_steps) if total_steps > 0 else 0.0,
        })

    for state_name, count in pot_states.items():
        rows.append({
            "run": run_name,
            "agent": "kitchen",
            "category": "pot_status",
            "label": state_name,
            "count": count,
            "pct": (count / total_steps * 100.0) if total_steps > 0 else 0.0,
        })

    return pd.DataFrame(rows), pos_grids


def steps_to_threshold(df, threshold=120.0):
    hit = df[df["reward_mean"] >= threshold]
    if hit.empty:
        return None, None
    first = hit.iloc[0]
    return int(first["episode"]), int(first["global_step"])


def export_all_metrics(llm_df, base_df, patch_df, behavior_df, out_dir="evaluation_outputs"):
    os.makedirs(out_dir, exist_ok=True)

    # 1. Export full episode-level dataframes
    llm_df.to_csv(os.path.join(out_dir, "llm_metrics.csv"), index=False)
    base_df.to_csv(os.path.join(out_dir, "baseline_metrics.csv"), index=False)
    combined_df = pd.concat([llm_df, base_df], ignore_index=True)
    combined_df.to_csv(os.path.join(out_dir, "all_episodes_combined.csv"), index=False)

    # 2. Export patch audit and behavior logs
    patch_df.to_csv(os.path.join(out_dir, "llm_patch_audit_details.csv"), index=False)
    behavior_df.to_csv(os.path.join(out_dir, "agent_behavior_breakdown.csv"), index=False)

    # 3. Build executive summary table (last 100 episodes + efficiency metrics)
    summary_rows = []
    for name, df in [("MAPPO + LLM", llm_df), ("MAPPO Baseline", base_df)]:
        tail = df.tail(100)
        ep_100, step_100 = steps_to_threshold(df, 100.0)
        ep_120, step_120 = steps_to_threshold(df, 120.0)
        summary_rows.append({
            "Method": name,
            "Total Episodes": len(df),
            "Final 100-Ep Mean Reward": round(tail["env_reward"].mean(), 2),
            "Final 100-Ep Std Reward": round(tail["env_reward"].std(), 2),
            "Final 100-Ep Mean Soups": round(tail["soups_delivered"].mean(), 2),
            "Max Single-Ep Reward": round(df["env_reward"].max(), 2),
            "Episodes to 100 Reward": ep_100,
            "Steps to 100 Reward": step_100,
            "Episodes to 120 Reward": ep_120,
            "Steps to 120 Reward": step_120,
            "Mean Episode Time (s)": round(df["total_ep_sec"].mean(), 2),
            "Mean LLM Eval Time (s)": round(df["llm_eval_sec"].mean(), 2),
            "Total Train Time (min)": round(df["cum_minutes"].iloc[-1], 1),
        })
    summary_df = pd.DataFrame(summary_rows)
    summary_df.to_csv(os.path.join(out_dir, "summary_comparison_table.csv"), index=False)

    # Save multi-sheet Excel workbook for easy review
    xlsx_path = os.path.join(out_dir, "mappo_evaluation_report.xlsx")
    with pd.ExcelWriter(xlsx_path, engine="openpyxl") as writer:
        summary_df.to_excel(writer, sheet_name="Summary", index=False)
        llm_df.to_excel(writer, sheet_name="LLM_Episodes", index=False)
        base_df.to_excel(writer, sheet_name="Baseline_Episodes", index=False)
        behavior_df.to_excel(writer, sheet_name="Behavior_Analysis", index=False)
        patch_df.to_excel(writer, sheet_name="LLM_Patch_Audit", index=False)

    print(f"Exported all CSVs and Excel workbook to '{out_dir}/'")
    return summary_df


def generate_figures(llm_df, base_df, patch_counts, behavior_df, out_dir="evaluation_outputs"):
    os.makedirs(out_dir, exist_ok=True)
    plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})

    # --- FIGURE 1: Sample Efficiency & Wall-Clock Trade-off ---
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for df, label, color in [(llm_df, "MAPPO + LLM", "#2b6cb0"), (base_df, "MAPPO Baseline", "#718096")]:
        axes[0].plot(df["global_step"], df["reward_mean"], label=label, color=color, linewidth=2.2)
        axes[0].fill_between(
            df["global_step"],
            df["reward_mean"] - df["reward_std"],
            df["reward_mean"] + df["reward_std"],
            color=color,
            alpha=0.16,
        )
    axes[0].set_xlim(0, llm_df["global_step"].max() * 1.05)
    axes[0].set_title("A. Sample Efficiency (Environment Steps)")
    axes[0].set_xlabel("Environment Steps")
    axes[0].set_ylabel("Env Reward (25-Ep Rolling Mean)")
    axes[0].legend(frameon=False)
    axes[0].grid(alpha=0.25)

    for df, label, color in [(llm_df, "MAPPO + LLM", "#2b6cb0"), (base_df, "MAPPO Baseline", "#718096")]:
        axes[1].plot(df["cum_minutes"], df["reward_mean"], label=label, color=color, linewidth=2.2)
        axes[1].fill_between(
            df["cum_minutes"],
            df["reward_mean"] - df["reward_std"],
            df["reward_mean"] + df["reward_std"],
            color=color,
            alpha=0.16,
        )
    axes[1].set_title("B. Wall-Clock Efficiency (Training Minutes)")
    axes[1].set_xlabel("Cumulative Wall-Clock Time (Minutes)")
    axes[1].set_ylabel("Env Reward (25-Ep Rolling Mean)")
    axes[1].legend(frameon=False)
    axes[1].grid(alpha=0.25)

    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig1_learning_curves.png"), dpi=300)
    plt.close()

    # --- FIGURE 2: Per-Episode Runtime Breakdown ---
    fig, ax = plt.subplots(figsize=(7, 5))
    methods = ["MAPPO Baseline", "MAPPO + LLM"]
    env_means = [base_df["env_step_sec"].mean(), llm_df["env_step_sec"].mean()]
    ppo_means = [base_df["ppo_update_sec"].mean(), llm_df["ppo_update_sec"].mean()]
    llm_means = [base_df["llm_eval_sec"].mean(), llm_df["llm_eval_sec"].mean()]

    ax.bar(methods, env_means, label="Env Rollout", color="#4a5568", width=0.45)
    ax.bar(methods, ppo_means, bottom=env_means, label="PPO Update", color="#ed8936", width=0.45)
    bottom_llm = np.add(env_means, ppo_means)
    ax.bar(methods, llm_means, bottom=bottom_llm, label="LLM Inference", color="#2b6cb0", width=0.45)

    for i, total in enumerate(bottom_llm + llm_means):
        ax.text(i, total + 0.5, f"{total:.1f}s", ha="center", fontweight="bold")

    ax.set_title("Average Per-Episode Runtime Breakdown")
    ax.set_ylabel("Seconds per Episode")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig2_runtime_breakdown.png"), dpi=300)
    plt.close()

    # --- FIGURE 3: LLM Patch Audit Breakdown ---
    fig, ax = plt.subplots(figsize=(7, 4.8))
    labels = ["Non-Zero Applied\n(Active Shaping)", "Zero-Delta Applied\n(No-Op)", "Rejected\n(Out-of-Window)"]
    values = [patch_counts["nonzero_applied"], patch_counts["zero_applied"], patch_counts["rejected"]]
    colors = ["#2f855a", "#a0aec0", "#c53030"]
    bars = ax.bar(labels, values, color=colors, width=0.5)

    total_patches = sum(values)
    for bar, val in zip(bars, values):
        pct = (val / total_patches * 100) if total_patches > 0 else 0
        ax.text(bar.get_x() + bar.get_width() / 2, val + max(values) * 0.02,
                f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=10)

    ax.set_ylim(0, max(values) * 1.18 if values else 1)
    ax.set_title("LLM Counterfactual Patch Outcomes")
    ax.set_ylabel("Total Patch Proposals")
    ax.grid(axis="y", alpha=0.25)
    plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "fig3_llm_patch_audit.png"), dpi=300)
    plt.close()

    # --- FIGURE 4: Agent Role Specialization (Held Object Distribution) ---
    hold_df = behavior_df[behavior_df["category"] == "hold"].copy()
    hold_df["pct"] = pd.to_numeric(hold_df["pct"], errors="coerce").fillna(0.0)

    if not hold_df.empty:
        fig, axes = plt.subplots(1, 2, figsize=(12, 4.8), sharey=True)
        for idx, run_name in enumerate(["MAPPO Baseline", "MAPPO + LLM"]):
            sub = hold_df[hold_df["run"] == run_name]
            if sub.empty:
                axes[idx].set_title(f"{run_name}: No Trajectory Data")
                axes[idx].axis("off")
                continue
            pivot = sub.pivot(index="label", columns="agent", values="pct").fillna(0.0)
            pivot.plot(kind="bar", ax=axes[idx], color=["#3182ce", "#dd6b20"], width=0.7)
            axes[idx].set_title(f"{run_name}: Held Item Share (Last 50 Eps)")
            axes[idx].set_xlabel("Held Object State")
            axes[idx].set_ylabel("Percentage of Steps (%)")
            axes[idx].tick_params(axis="x", rotation=0)
            axes[idx].legend(["Agent 0", "Agent 1"], frameon=False)
            axes[idx].grid(axis="y", alpha=0.25)

        plt.tight_layout()
        plt.savefig(os.path.join(out_dir, "fig4_role_specialization.png"), dpi=300)
        plt.close()

    print(f"Saved all figures to '{out_dir}/'")


if __name__ == "__main__":
    # Update these paths to match your two log folders
    LLM_DIR = "llm"
    BASE_DIR = "baseline"
    OUT_DIR = "evaluation/outputs"

    llm_df = parse_performance_log(f"{LLM_DIR}/performance_log.jsonl", run_name="MAPPO + LLM")
    base_df = parse_performance_log(f"{BASE_DIR}/performance_log.jsonl", run_name="MAPPO Baseline")

    patch_counts, patch_df = summarize_patch_audit(f"{LLM_DIR}/reward_patch_audit.jsonl")

    llm_beh, llm_grids = analyze_agent_behavior(
    f"{LLM_DIR}/trajectory_log.jsonl", run_name="MAPPO + LLM", min_episode=max(1, len(llm_df) - 50)
    )   
    base_beh, base_grids = analyze_agent_behavior(
        f"{BASE_DIR}/trajectory_log.jsonl", run_name="MAPPO Baseline", min_episode=max(1, len(base_df) - 50)
    )
    behavior_df = pd.concat([llm_beh, base_beh], ignore_index=True)

    summary_df = export_all_metrics(llm_df, base_df, patch_df, behavior_df, out_dir=OUT_DIR)
    print("\n--- SUMMARY TABLE ---")
    print(summary_df.to_string(index=False))

    generate_figures(llm_df, base_df, patch_counts, behavior_df, out_dir=OUT_DIR)