import argparse
import json
import os
import sys
import time
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from pydantic import ValidationError
import ollama

from reward_patching import (
    CounterfactualRewardPatch,
    CounterfactualFeedback,
    apply_reward_patches,
    parse_feedback,
)
from prompt_builder_compact import (
    build_environment_context,
    build_counterfactual_prompt,
)

# ----------------------------------------------------
# 0. Import Local Overcooked AI Package
# ----------------------------------------------------
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "overcooked_ai", "src")
    ),
)

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.actions import Action

# Gemini SDK Setup
from google import genai

# Standard Overcooked layouts (excluding cramped_room which you already ran)
DEFAULT_BATCH_LAYOUTS = [
    "asymmetric_advantages",
    "coordination_ring",
    "forced_coordination",
    "counter_circuit_o_1order",
]


# ----------------------------------------------------
# 1. MAPPO Centralized-Critic Actor-Critic (PyTorch)
# ----------------------------------------------------
class MAPPOActorCritic(nn.Module):
    """
    Decentralized Actor (takes individual agent obs: (B, H, W, C))
    Centralized Critic (takes joint global state obs: (B, H, W, num_agents * C))
    """
    def __init__(self, in_channels, num_agents, action_dim):
        super().__init__()
        self.in_channels = in_channels
        self.num_agents = num_agents
        self.action_dim = action_dim

        # Actor spatial feature extractor
        self.actor_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        # Centralized Critic spatial feature extractor (sees all agents' channels)
        self.critic_conv = nn.Sequential(
            nn.Conv2d(in_channels * num_agents, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

    def _build_fc(self, obs_x, state_x):
        with torch.no_grad():
            actor_flat_dim = self.actor_conv(obs_x).shape[1]
            critic_flat_dim = self.critic_conv(state_x).shape[1]

        self.actor_fc = nn.Sequential(
            nn.Linear(actor_flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, self.action_dim),
        ).to(obs_x.device)

        self.critic_fc = nn.Sequential(
            nn.Linear(critic_flat_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1),
        ).to(state_x.device)

    def _format_obs(self, x, expected_channels):
        if x.dim() == 4 and x.shape[-1] == expected_channels:
            return x.permute(0, 3, 1, 2)
        elif x.dim() == 3:
            return x.permute(2, 0, 1).unsqueeze(0)
        return x

    def get_action_and_value(self, obs, joint_state, action=None):
        """
        obs: (B, H, W, C)
        joint_state: (B, H, W, C * num_agents)
        """
        obs_c = self._format_obs(obs, self.in_channels)
        state_c = self._format_obs(joint_state, self.in_channels * self.num_agents)

        if not hasattr(self, "actor_fc"):
            self._build_fc(obs_c, state_c)

        logits = self.actor_fc(self.actor_conv(obs_c))
        probs = Categorical(logits=logits)
        if action is None:
            action = probs.sample()

        value = self.critic_fc(self.critic_conv(state_c)).squeeze(-1)
        return action, probs.log_prob(action), probs.entropy(), value

    def get_value(self, joint_state):
        state_c = self._format_obs(joint_state, self.in_channels * self.num_agents)
        return self.critic_fc(self.critic_conv(state_c)).squeeze(-1)


# ----------------------------------------------------
# 2. Counterfactual Evaluator & Logging Setup
# ----------------------------------------------------
def write_log(filepath, data):
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(data) + "\n")


def query_gemini_counterfactuals(
    client,
    trajectory_window,
    model_io_log_path,
    episode,
    global_step,
    environment_context=None,
):
    prompt = build_counterfactual_prompt(
        trajectory_window,
        environment_context,
    )
    start_time = time.time()
    try:
        options = {
            "num_ctx": 1024,       # Smaller KV cache saves RAM & speeds up prefill
            "num_predict": 100,    # Prevents runaway generation
            "num_thread": 4,       # Match physical cores minus 1-2 for PyTorch/OS
            "temperature": 0.1,
        }
        response = ollama.chat(
            model="qwen2.5:1.5b",
            messages=[{"role": "user", "content": prompt}],
            format=CounterfactualFeedback.model_json_schema(),
            keep_alive="24h",
            options=options,
        )

        latency = time.time() - start_time
        prompt_tokens = response.get("prompt_eval_count", 0)
        eval_tokens = response.get("eval_count", 0)
        token_info = {
            "prompt_tokens": prompt_tokens,
            "candidates_tokens": eval_tokens,
            "total_tokens": prompt_tokens + eval_tokens,
        }

        if hasattr(response, "message"):
            raw_json = response.message.content
        else:
            raw_json = response["message"]["content"]

        try:
            feedback = parse_feedback(raw_json)
        except ValidationError as error:
            print(f"[LLM Validation Error] Invalid feedback JSON from LLM: {error}")
            write_log(model_io_log_path, {
                "timestamp": time.time(),
                "episode": episode,
                "global_step": global_step,
                "status": "invalid_feedback",
                "error_message": str(error),
            })
            return []

        write_log(model_io_log_path, {
            "timestamp": time.time(),
            "episode": episode,
            "global_step": global_step,
            "status": "validated",
            "patch_count": len(feedback.patches),
            "tokens": token_info,
            "latency_sec": latency,
        })
        return feedback.patches

    except Exception as e:
        print(f"[LLM API Exception] {e}")
        write_log(model_io_log_path, {
            "timestamp": time.time(),
            "episode": episode,
            "global_step": global_step,
            "status": "exception",
            "error_message": str(e),
            "prompt": prompt,
        })
        return []


def extract_rich_step_info(env, joint_action, step_count, reward, info=None):
    state = env.state
    mdp = env.mdp

    ACTION_MAP = {
        (0, -1): "up",
        (0, 1): "down",
        (1, 0): "right",
        (-1, 0): "left",
        (0, 0): "stay",
        "interact": "interact",
    }

    agent_data = {}
    for i, player in enumerate(state.players):
        held = player.held_object.name if player.has_object() else "empty"
        act = joint_action[i] if joint_action else (0, 0)
        act_str = ACTION_MAP.get(act, str(act))
        agent_data[f"a{i}"] = {
            "pos": list(player.position),
            "hold": held,
            "act": act_str,
        }

    active_pots = []
    for pot_pos in mdp.get_pot_locations():
        if state.has_object(pot_pos):
            obj = state.get_object(pot_pos)
            active_pots.append({
                "pos": list(pot_pos),
                "items": len(obj.ingredients),
                "ready": getattr(obj, "is_ready", False),
                "cooking": getattr(obj, "is_cooking", False),
            })

    info = info or {}
    shaping = [float(v) for v in info.get("shaped_r_by_agent", [0.0, 0.0])]

    return {
        "step": step_count,
        "agents": agent_data,
        "pots": active_pots,
        "sparse": float(reward),
        "shaping": shaping,
    }


def make_joint_states(obs_tensor):
    """
    Builds agent-centric centralized states of shape (num_agents, H, W, num_agents * C).
    For agent i, puts agent i's channels first, followed by teammates' channels.
    """
    num_agents = obs_tensor.shape[0]
    joint_states = []
    for i in range(num_agents):
        ordered = [obs_tensor[i]] + [obs_tensor[j] for j in range(num_agents) if j != i]
        joint_states.append(torch.cat(ordered, dim=-1))
    return torch.stack(joint_states, dim=0)


# ----------------------------------------------------
# 3. Main MAPPO + LLM Training Loop
# ----------------------------------------------------
SAVE_INTERVAL = 25


def train_overcooked_mappo(
    layout_name="cramped_room",
    total_episodes=1500,
    llm_patch_interval=400,    # How often to query LLM and patch the last chunk of rewards
    ppo_rollout_steps=800,     # Collect this many env steps (e.g., 2 full episodes) before PPO update
    ppo_epochs=4,              # Number of passes over the collected rollout
    minibatch_size=200,        # Minibatch size (in agent-steps) per gradient step
    clip_coef=0.2,             # PPO clipping epsilon
    gae_lambda=0.95,           # GAE smoothing parameter
    gamma=0.99,                # Discount factor
    entropy_coef=0.01,         # Exploration bonus
    vf_coef=0.5,               # Critic loss weight
    lr=3e-4,
    num_agents=2,
    dry_run=True,
    verbose_trajectory=False,
    max_episode_seconds=120.0,
    log_dir=None,
    checkpoint_dir=None,
    horizon=400,
):
    torch.set_num_threads(2)

    # Resolve directories dynamically based on layout_name and dry_run
    ckpt_subdir = "dry" if dry_run else "llm"
    log_subdir = "baseline" if dry_run else "llm"

    if checkpoint_dir is None:
        checkpoint_dir = os.path.join("checkpoints", "mappo", layout_name, ckpt_subdir)
    if log_dir is None:
        log_dir = os.path.join("logs_mappo", layout_name, log_subdir)

    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    print(f"\n========================================================")
    print(f"Starting Run | Layout: {layout_name} | Mode: {log_subdir.upper()} (dry_run={dry_run})")
    print(f"Checkpoints  | {checkpoint_dir}")
    print(f"Logs         | {log_dir}")
    print(f"========================================================\n")

    trajectory_log_path = os.path.join(log_dir, "trajectory_log.jsonl")
    model_io_log_path = os.path.join(log_dir, "model_io_log.jsonl")
    performance_log_path = os.path.join(log_dir, "performance_log.jsonl")
    patch_audit_log_path = os.path.join(log_dir, "reward_patch_audit.jsonl")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    gemini_client = genai.Client() if not dry_run else None

    mdp = OvercookedGridworld.from_layout_name(layout_name)
    environment_context = build_environment_context(mdp, layout_name)
    env = OvercookedEnv.from_mdp(mdp, horizon=horizon)

    action_dim = len(Action.ALL_ACTIONS)

    env.reset()
    sample_obs = env.lossless_state_encoding_mdp(env.state)
    obs_shape = sample_obs[0].shape  # (H, W, C)
    in_channels = obs_shape[-1]
    joint_obs_shape = (obs_shape[0], obs_shape[1], in_channels * num_agents)

    model = MAPPOActorCritic(in_channels, num_agents, action_dim).to(device)

    # Trigger lazy initialization before loading checkpoints or building optimizer
    dummy_obs = torch.tensor(np.array([sample_obs[0]]), dtype=torch.float32, device=device)
    dummy_joint = torch.zeros((1, *joint_obs_shape), dtype=torch.float32, device=device)
    with torch.no_grad():
        model.get_action_and_value(dummy_obs, dummy_joint)

    optimizer = optim.Adam(model.parameters(), lr=lr, eps=1e-5)

    latest_checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")

    start_episode = 0
    best_reward = -float("inf")

    if os.path.exists(latest_checkpoint_path):
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_reward = checkpoint.get("best_reward", -float("inf"))
        start_episode = checkpoint.get("episode", 0)
        print(f"--> Resumed MAPPO from Episode {start_episode} | Best Reward: {best_reward:.2f}")

    # Persistent PPO rollout buffers (can span across multiple episodes!)
    ppo_obs_buf = []          # [T, num_agents, H, W, C]
    ppo_joint_state_buf = []  # [T, num_agents, H, W, C * num_agents]
    ppo_actions_buf = []      # [T, num_agents]
    ppo_logprobs_buf = []     # [T, num_agents]
    ppo_values_buf = []       # [T, num_agents]
    ppo_rewards_buf = []      # [T, num_agents] (patched in-place every llm_patch_interval)
    ppo_dones_buf = []        # [T] (1.0 if episode ended AFTER this step, else 0.0)

    global_step = 0
    ppo_update_count = 0

    for episode in range(start_episode, total_episodes):
        env.reset()
        ep_shaping_reward = 0.0
        episode_env_reward = 0.0
        episode_patched_reward = 0.0
        step_count = 0
        episode_start_time = time.time()
        done = False

        time_env_step = 0.0
        time_llm_eval = 0.0
        time_ppo_update = 0.0

        # Per-episode buffers for LLM trajectory context & patching slice
        ep_trajectory_log = []
        unpatched_rewards_slice = []
        unpatched_step_indices = []
        unpatched_ppo_start_idx = len(ppo_rewards_buf)

        while not done:
            step_count += 1
            global_step += 1

            timed_out = (time.time() - episode_start_time) > max_episode_seconds
            if timed_out:
                print(f"[Timeout] Episode {episode + 1} exceeded {max_episode_seconds}s limit.")

            # --- STEP 1: Rollout Step ---
            t_env_start = time.time()
            lossless_obs = env.lossless_state_encoding_mdp(env.state)
            obs_array = np.array([lossless_obs[i] for i in range(num_agents)])
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=device)
            joint_state_tensor = make_joint_states(obs_tensor)

            with torch.no_grad():
                actions, log_probs, _, values = model.get_action_and_value(
                    obs_tensor, joint_state_tensor
                )

            joint_action = tuple(Action.INDEX_TO_ACTION[a.item()] for a in actions)
            _, sparse_reward, env_done, info = env.step(joint_action)
            done = env_done or timed_out
            episode_env_reward += sparse_reward

            shaped_rewards = info.get("shaped_r_by_agent", [0.0] * num_agents)
            step_base_rewards = [float(sparse_reward + shaped_rewards[i]) for i in range(num_agents)]
            ep_shaping_reward += sum(shaped_rewards)

            ppo_obs_buf.append(obs_tensor)
            ppo_joint_state_buf.append(joint_state_tensor)
            ppo_actions_buf.append(actions)
            ppo_logprobs_buf.append(log_probs)
            ppo_values_buf.append(values)
            ppo_rewards_buf.append(step_base_rewards)
            ppo_dones_buf.append(1.0 if done else 0.0)

            unpatched_rewards_slice.append(step_base_rewards)
            unpatched_step_indices.append(step_count)

            step_record = extract_rich_step_info(
                env, joint_action, step_count, sparse_reward, info=info
            )
            ep_trajectory_log.append(step_record)
            time_env_step += time.time() - t_env_start

            # --- STEP 2: Periodic LLM Reward Patching ---
            if step_count % llm_patch_interval == 0 or done:
                t_llm_start = time.time()
                llm_window_size = 10
                recent_window = ep_trajectory_log[-llm_window_size:]
                patches = []

                if not dry_run and gemini_client:
                    patches = query_gemini_counterfactuals(
                        gemini_client,
                        recent_window,
                        model_io_log_path,
                        episode + 1,
                        global_step,
                        environment_context=environment_context,
                    )

                base_slice = [list(r) for r in unpatched_rewards_slice]
                patched_slice, patch_audit = apply_reward_patches(
                    base_slice,
                    unpatched_step_indices,
                    patches,
                )

                for offset, patched_r in enumerate(patched_slice):
                    ppo_rewards_buf[unpatched_ppo_start_idx + offset] = patched_r
                    episode_patched_reward += sum(patched_r)

                write_log(patch_audit_log_path, {
                    "timestamp": time.time(),
                    "episode": episode + 1,
                    "global_step": global_step,
                    "llm_enabled": not dry_run,
                    "step_indices": list(unpatched_step_indices),
                    "base_rewards": base_slice,
                    "final_rewards": patched_slice,
                    "patch_audit": patch_audit,
                    "applied_count": sum(i["status"] == "applied" for i in patch_audit),
                    "rejected_count": sum(i["status"] == "rejected" for i in patch_audit),
                })

                unpatched_rewards_slice.clear()
                unpatched_step_indices.clear()
                unpatched_ppo_start_idx = len(ppo_rewards_buf)
                time_llm_eval += time.time() - t_llm_start

            # --- STEP 3: MAPPO Update Once Buffer Reaches `ppo_rollout_steps` ---
            if len(ppo_obs_buf) >= ppo_rollout_steps and len(unpatched_rewards_slice) == 0:
                t_ppo_start = time.time()
                ppo_update_count += 1

                # Stack rollout tensors: shape [T, num_agents, ...]
                b_obs = torch.stack(ppo_obs_buf).to(device)
                b_joint_states = torch.stack(ppo_joint_state_buf).to(device)
                b_actions = torch.stack(ppo_actions_buf).to(device)
                b_old_logprobs = torch.stack(ppo_logprobs_buf).to(device)
                b_values = torch.stack(ppo_values_buf).to(device)
                b_rewards = torch.tensor(ppo_rewards_buf, dtype=torch.float32, device=device)
                b_dones = torch.tensor(ppo_dones_buf, dtype=torch.float32, device=device)

                T = b_obs.shape[0]

                # Bootstrap value if the last step in the buffer wasn't terminal
                with torch.no_grad():
                    if done:
                        next_value = torch.zeros(num_agents, device=device)
                    else:
                        next_lossless = env.lossless_state_encoding_mdp(env.state)
                        next_obs_arr = np.array([next_lossless[i] for i in range(num_agents)])
                        next_obs_t = torch.tensor(next_obs_arr, dtype=torch.float32, device=device)
                        next_joint_t = make_joint_states(next_obs_t)
                        next_value = model.get_value(next_joint_t)

                    # Compute Generalized Advantage Estimation (GAE)
                    advantages = torch.zeros_like(b_rewards)
                    last_gae_lam = torch.zeros(num_agents, device=device)
                    for t in reversed(range(T)):
                        if t == T - 1:
                            next_non_terminal = 1.0 - b_dones[t]
                            next_val = next_value
                        else:
                            next_non_terminal = 1.0 - b_dones[t]
                            next_val = b_values[t + 1]

                        delta = b_rewards[t] + gamma * next_val * next_non_terminal - b_values[t]
                        last_gae_lam = delta + gamma * gae_lambda * next_non_terminal * last_gae_lam
                        advantages[t] = last_gae_lam

                    returns = advantages + b_values

                # Flatten [T, num_agents, ...] -> [T * num_agents, ...]
                total_samples = T * num_agents
                flat_obs = b_obs.view(total_samples, *obs_shape)
                flat_joint_states = b_joint_states.view(total_samples, *joint_obs_shape)
                flat_actions = b_actions.view(total_samples)
                flat_old_logprobs = b_old_logprobs.view(total_samples)
                flat_advantages = advantages.view(total_samples)
                flat_returns = returns.view(total_samples)

                # Multi-epoch PPO minibatch optimization
                batch_indices = np.arange(total_samples)
                ep_actor_losses, ep_critic_losses, ep_entropies = [], [], []

                for _ in range(ppo_epochs):
                    np.random.shuffle(batch_indices)
                    for start in range(0, total_samples, minibatch_size):
                        mb_idx = batch_indices[start : start + minibatch_size]

                        _, new_logprob, entropy, new_value = model.get_action_and_value(
                            flat_obs[mb_idx],
                            flat_joint_states[mb_idx],
                            action=flat_actions[mb_idx],
                        )

                        logratio = new_logprob - flat_old_logprobs[mb_idx]
                        ratio = logratio.exp()

                        mb_adv = flat_advantages[mb_idx]
                        if mb_adv.numel() > 1:
                            mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        # Clipped surrogate actor loss
                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - clip_coef, 1.0 + clip_coef)
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        # Critic MSE loss
                        v_loss = 0.5 * ((new_value - flat_returns[mb_idx]) ** 2).mean()
                        entropy_loss = entropy.mean()

                        loss = pg_loss + vf_coef * v_loss - entropy_coef * entropy_loss

                        optimizer.zero_grad()
                        loss.backward()
                        nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                        optimizer.step()

                        ep_actor_losses.append(pg_loss.item())
                        ep_critic_losses.append(v_loss.item())
                        ep_entropies.append(entropy_loss.item())

                # Clear PPO rollout buffers after update
                ppo_obs_buf.clear()
                ppo_joint_state_buf.clear()
                ppo_actions_buf.clear()
                ppo_logprobs_buf.clear()
                ppo_values_buf.clear()
                ppo_rewards_buf.clear()
                ppo_dones_buf.clear()
                unpatched_rewards_slice.clear()
                unpatched_step_indices.clear()
                unpatched_ppo_start_idx = 0
                time_ppo_update += time.time() - t_ppo_start
                print(
                    f"  [{layout_name} | Update #{ppo_update_count} @ Ep {episode + 1}] "
                    f"Actor Loss: {np.mean(ep_actor_losses):.4f} | "
                    f"Critic Loss: {np.mean(ep_critic_losses):.4f} | "
                    f"Entropy: {np.mean(ep_entropies):.4f}"
                )

        # Episode Summary & Checkpointing
        total_ep_time = time.time() - episode_start_time
        if (episode + 1) % 10 == 0 or episode_env_reward > best_reward:
            print(
                f"[{layout_name}] Ep {episode + 1}/{total_episodes} | "
                f"Env Reward: {episode_env_reward:.1f} | "
                f"Shaped: {ep_shaping_reward:.1f} | "
                f"Patched Total: {episode_patched_reward:.1f} | "
                f"Time: {total_ep_time:.2f}s"
            )

        write_log(performance_log_path, {
            "timestamp": time.time(),
            "episode": episode + 1,
            "global_step": global_step,
            "steps_in_episode": step_count,
            "episode_env_reward": float(episode_env_reward),
            "episode_shaping_reward": float(ep_shaping_reward),
            "episode_total_reward": float(episode_patched_reward),
            "time_metrics": {
                "total_ep_sec": total_ep_time,
                "env_step_sec": time_env_step,
                "llm_eval_sec": time_llm_eval,
                "ppo_update_sec": time_ppo_update,
            },
        })
        with open(trajectory_log_path, "a", encoding="utf-8") as f:
            for entry in ep_trajectory_log:
                f.write(json.dumps(entry) + "\n")

        if (episode + 1) % SAVE_INTERVAL == 0 or (episode + 1) == total_episodes:
            torch.save({
                "episode": episode + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_reward": best_reward,
            }, latest_checkpoint_path)

        if episode_env_reward > best_reward:
            print(f"  --> [{layout_name}] New Best Env Reward: {best_reward:.2f} -> {episode_env_reward:.2f}")
            best_reward = episode_env_reward
            torch.save({
                "episode": episode + 1,
                "model_state_dict": model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "best_reward": best_reward,
            }, best_model_path)


def run_batch(layouts, modes=("baseline", "llm"), total_episodes=750, llm_patch_interval=100):
    """
    Runs multiple layouts and modes sequentially (ideal for overnight runs).
    """
    for layout in layouts:
        for mode in modes:
            is_dry = (mode == "baseline")
            try:
                train_overcooked_mappo(
                    layout_name=layout,
                    total_episodes=total_episodes,
                    llm_patch_interval=llm_patch_interval,
                    ppo_rollout_steps=800,
                    ppo_epochs=4,
                    minibatch_size=200,
                    dry_run=is_dry,
                    horizon=400,
                )
            except Exception as e:
                print(f"\n[ERROR] Failed on layout='{layout}', mode='{mode}': {e}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train MAPPO with optional LLM reward patching on Overcooked.")
    parser.add_argument(
        "--layout",
        type=str,
        default="cramped_room",
        help="Single layout name to run (ignored if --run-all or --layouts is used).",
    )
    parser.add_argument(
        "--layouts",
        nargs="+",
        default=None,
        help="List of specific layouts to run sequentially (e.g. --layouts coordination_ring forced_coordination).",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run all remaining standard layouts (excludes cramped_room) overnight.",
    )
    parser.add_argument(
        "--dry-run",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use --dry-run (baseline) or --no-dry-run (llm) for single-layout runs.",
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["baseline", "llm"],
        default=["baseline", "llm"],
        help="Which modes to run in batch mode (--run-all or --layouts). Default: baseline llm",
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=750,
        help="Total episodes per run (default: 750).",
    )
    parser.add_argument(
        "--patch-interval",
        type=int,
        default=100,
        help="Steps between LLM reward patch evaluations (default: 100).",
    )

    args = parser.parse_args()

    if args.run_all:
        run_batch(
            layouts=DEFAULT_BATCH_LAYOUTS,
            modes=args.modes,
            total_episodes=args.episodes,
            llm_patch_interval=args.patch_interval,
        )
    elif args.layouts:
        run_batch(
            layouts=args.layouts,
            modes=args.modes,
            total_episodes=args.episodes,
            llm_patch_interval=args.patch_interval,
        )
    else:
        train_overcooked_mappo(
            layout_name=args.layout,
            total_episodes=args.episodes,
            llm_patch_interval=args.patch_interval,
            ppo_rollout_steps=800,
            ppo_epochs=4,
            minibatch_size=200,
            dry_run=args.dry_run,
            horizon=400,
        )