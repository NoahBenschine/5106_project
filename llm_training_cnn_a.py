import json
import os
import random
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
    CounterfactualFeedback,
    apply_reward_patches,
)
from prompt_builder import (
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

ACTION_MAP = {
    (0, -1): "up",
    (0, 1): "down",
    (1, 0): "right",
    (-1, 0): "left",
    (0, 0): "stay",
    "interact": "interact",
}

DEBUG_MODE = False
SAVE_INTERVAL = 25


# ----------------------------------------------------
# 1. Shared CNN Actor-Critic Neural Network (PyTorch)
# ----------------------------------------------------
class ActorCritic(nn.Module):
    def __init__(self, in_channels, action_dim):
        super().__init__()

        # Spatial feature extraction via Convolutional layers
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )

        self.action_dim = action_dim
        self.fc = None
        self.actor = None
        self.critic = None

    def _build_fc(self, x):
        with torch.no_grad():
            conv_out = self.conv(x)
            flattened_dim = conv_out.shape[1]

        self.fc = nn.Sequential(
            nn.Linear(flattened_dim, 128),
            nn.ReLU(),
        ).to(x.device)
        self.actor = nn.Linear(128, self.action_dim).to(x.device)
        self.critic = nn.Linear(128, 1).to(x.device)

    def get_action_and_value(self, x, action=None):
        # (Batch, H, W, C) -> (Batch, C, H, W)
        if x.dim() == 4 and x.shape[-1] == self.conv[0].in_channels:
            x = x.permute(0, 3, 1, 2)
        # Single grid (H, W, C) -> (1, C, H, W)
        elif x.dim() == 3:
            x = x.permute(2, 0, 1).unsqueeze(0)

        if self.fc is None:
            self._build_fc(x)

        hidden = self.fc(self.conv(x))
        logits = self.actor(hidden)
        probs = Categorical(logits=logits)

        if action is None:
            action = probs.sample()

        return (
            action,
            probs.log_prob(action),
            probs.entropy(),
            self.critic(hidden).squeeze(-1),
        )


# ----------------------------------------------------
# 2. Buffered JSONL Logger & State Helpers
# ----------------------------------------------------
class JsonlLogger:
    """Keeps append-only JSONL file handles open for the duration of a run."""

    def __init__(self, filepaths):
        self._handles = {
            name: open(path, "a", encoding="utf-8")
            for name, path in filepaths.items()
        }

    def write(self, name, payload):
        handle = self._handles[name]
        handle.write(json.dumps(payload) + "\n")
        handle.flush()

    def close(self):
        for handle in self._handles.values():
            try:
                handle.close()
            except OSError:
                pass


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _ollama_chat_json(prompt, model_name="qwen2.5:1.5b"):
    options = {
        "num_ctx": 2048,
        "num_predict": 128,
        "num_thread": 6,
        "temperature": 0.1,
        "use_mmap": True,
        "use_mlock": True,
        "flash_attn": True,
    }

    # Prefer strict JSON schema when supported by the installed Ollama library/server
    schema = CounterfactualFeedback.model_json_schema()
    try:
        return ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            format=schema,
            keep_alive="24h",
            options=options,
        )
    except TypeError:
        return ollama.chat(
            model=model_name,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            keep_alive="24h",
            options=options,
        )


def query_counterfactuals(
    trajectory_window,
    logger,
    episode,
    global_step,
    environment_context=None,
    model_name="qwen2.5:1.5b",
    verbose_prompt=False,
):
    """Queries local Ollama model for counterfactual reward patches over recent steps."""
    prompt = build_counterfactual_prompt(
        trajectory_window,
        environment_context,
    )
    if verbose_prompt:
        print(prompt)

    start_time = time.time()
    try:
        response = _ollama_chat_json(prompt, model_name=model_name)
        latency = time.time() - start_time

        prompt_eval_time = response.get("prompt_eval_duration", 0) / 1e9
        eval_time = response.get("eval_duration", 0) / 1e9
        prompt_tokens = response.get("prompt_eval_count", 0)
        eval_tokens = response.get("eval_count", 0)
        tok_per_sec = eval_tokens / max(eval_time, 1e-6)

        print(f"Input Processing: {prompt_eval_time:.2f}s ({prompt_tokens} tokens)")
        print(f"Output Generation: {eval_time:.2f}s ({eval_tokens} tokens @ {tok_per_sec:.1f} t/s)")

        token_info = {
            "prompt_tokens": prompt_tokens,
            "candidates_tokens": eval_tokens,
            "total_tokens": prompt_tokens + eval_tokens,
        }

        if hasattr(response, "message"):
            raw_json = response.message.content
        else:
            raw_json = response["message"]["content"]

        logger.write("model_io", {
            "timestamp": time.time(),
            "episode": episode,
            "global_step": global_step,
            "status": "response_received",
            "latency_sec": latency,
            "prompt": prompt,
            "raw_response": raw_json,
            "tokens": token_info,
        })

        if not raw_json:
            logger.write("model_io", {
                "timestamp": time.time(),
                "episode": episode,
                "global_step": global_step,
                "status": "empty_response",
            })
            return []

        try:
            feedback = CounterfactualFeedback.model_validate_json(raw_json)
        except ValidationError as error:
            logger.write("model_io", {
                "timestamp": time.time(),
                "episode": episode,
                "global_step": global_step,
                "status": "invalid_feedback",
                "error_message": str(error),
            })
            return []

        logger.write("model_io", {
            "timestamp": time.time(),
            "episode": episode,
            "global_step": global_step,
            "status": "validated",
            "patch_count": len(feedback.patches),
        })
        return feedback.patches

    except Exception as exc:
        print(f"[Counterfactual LLM Exception] {exc}")
        logger.write("model_io", {
            "timestamp": time.time(),
            "episode": episode,
            "global_step": global_step,
            "status": "exception",
            "error_message": str(exc),
            "prompt": prompt,
        })
        return []


def extract_rich_step_info(env, joint_action, step_count, reward, info=None):
    state = env.state
    mdp = env.mdp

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


def compute_discounted_returns(
    env,
    model,
    rewards_buffer,
    num_agents,
    gamma,
    done,
    device,
):
    batch_rewards = torch.tensor(rewards_buffer, dtype=torch.float32, device=device)
    batch_len = batch_rewards.shape[0]
    batch_returns = torch.zeros_like(batch_rewards)
    running_return = torch.zeros(num_agents, device=device)

    if not done and batch_len > 0:
        with torch.no_grad():
            next_lossless = env.lossless_state_encoding_mdp(env.state)
            next_obs_arr = np.array([next_lossless[i] for i in range(num_agents)])
            next_obs_tensor = torch.tensor(next_obs_arr, dtype=torch.float32, device=device)
            _, _, _, next_val = model.get_action_and_value(next_obs_tensor)
            running_return = next_val.detach().view(num_agents)

    for t in reversed(range(batch_len)):
        running_return = batch_rewards[t] + gamma * running_return
        batch_returns[t] = running_return

    return batch_rewards, batch_returns


def save_checkpoint(path, episode, global_step, model, optimizer, best_reward):
    torch.save(
        {
            "episode": episode,
            "global_step": global_step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_reward": best_reward,
        },
        path,
    )


# ----------------------------------------------------
# 3. Main Training Loop
# ----------------------------------------------------
def train_overcooked_marl(
    layout_name="cramped_room",
    total_episodes=200,
    k_steps=100,
    num_agents=2,
    dry_run=True,
    verbose_trajectory=False,
    max_episode_seconds=45.0,
    log_dir="logs",
    checkpoint_dir="checkpoints/cnn",
    horizon=400,
    gamma=0.99,
    entropy_coef=0.01,
    llm_model="qwen2.5:1.5b",
    seed=42,
):
    set_seed(seed)
    os.makedirs(log_dir, exist_ok=True)
    os.makedirs(checkpoint_dir, exist_ok=True)

    logger = JsonlLogger({
        "trajectory": os.path.join(log_dir, "trajectory_log.jsonl"),
        "model_io": os.path.join(log_dir, "model_io_log.jsonl"),
        "performance": os.path.join(log_dir, "performance_log.jsonl"),
        "patch_audit": os.path.join(log_dir, "reward_patch_audit.jsonl"),
    })

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    max_steps_per_episode = 20 if DEBUG_MODE else horizon

    mdp = OvercookedGridworld.from_layout_name(layout_name)
    environment_context = build_environment_context(mdp, layout_name)
    env = OvercookedEnv.from_mdp(mdp, horizon=horizon)

    action_dim = len(Action.ALL_ACTIONS)
    env.reset()
    sample_obs = env.lossless_state_encoding_mdp(env.state)
    obs_shape = sample_obs[0].shape  # (H, W, C)
    in_channels = obs_shape[-1]

    model = ActorCritic(in_channels, action_dim).to(device)
    dummy_obs = torch.tensor(np.array([sample_obs[0]]), dtype=torch.float32, device=device)
    with torch.no_grad():
        model.get_action_and_value(dummy_obs)

    optimizer = optim.Adam(model.parameters(), lr=3e-4)

    latest_checkpoint_path = os.path.join(checkpoint_dir, "latest_checkpoint.pt")
    best_model_path = os.path.join(checkpoint_dir, "best_model.pt")

    start_episode = 0
    global_step = 0
    best_reward = -float("inf")

    if os.path.exists(latest_checkpoint_path):
        checkpoint = torch.load(latest_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        best_reward = checkpoint.get("best_reward", -float("inf"))
        start_episode = checkpoint.get("episode", 0)
        global_step = checkpoint.get("global_step", 0)
        print(
            f"--> Resumed from Episode {start_episode} "
            f"(global_step={global_step}) | Best Env Reward: {best_reward:.2f}"
        )

    llm_window_size = 10

    try:
        for episode in range(start_episode, total_episodes):
            env.reset()
            episode_env_reward = 0.0
            episode_total_reward = 0.0
            step_count = 0
            episode_start_time = time.time()
            done = False

            time_env_step = 0.0
            time_llm_eval = 0.0
            time_return_calc = 0.0
            time_policy_update = 0.0

            obs_buffer = []
            actions_buffer = []
            rewards_buffer = []
            step_indices_buffer = []
            trajectory_log = []

            print(f"\n--- Starting Episode {episode + 1}/{total_episodes} ---")

            while not done:
                step_count += 1
                global_step += 1

                if time.time() - episode_start_time > max_episode_seconds:
                    print(f"[Timeout] Episode {episode + 1} exceeded {max_episode_seconds}s limit.")
                    break

                # --- STEP 1: Environment Rollout Execution ---
                t_env_start = time.time()
                lossless_obs = env.lossless_state_encoding_mdp(env.state)
                obs_array = np.array([lossless_obs[i] for i in range(num_agents)])
                obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=device)

                with torch.no_grad():
                    actions, _, _, _ = model.get_action_and_value(obs_tensor)

                joint_action = tuple(Action.INDEX_TO_ACTION[a.item()] for a in actions)
                _, sparse_reward, done, info = env.step(joint_action)
                episode_env_reward += sparse_reward

                shaped_rewards = info.get("shaped_r_by_agent", [0.0] * num_agents)
                step_base_rewards = [sparse_reward + shaped_rewards[i] for i in range(num_agents)]

                obs_buffer.append(obs_tensor)
                actions_buffer.append(actions)
                rewards_buffer.append(step_base_rewards)
                step_indices_buffer.append(step_count)

                step_record = extract_rich_step_info(
                    env,
                    joint_action,
                    step_count,
                    sparse_reward,
                    info=info,
                )
                trajectory_log.append(step_record)
                logger.write("trajectory", {
                    "episode": episode + 1,
                    "global_step": global_step,
                    "record": step_record,
                })
                time_env_step += time.time() - t_env_start

                reached_step_cap = bool(max_steps_per_episode and step_count >= max_steps_per_episode)
                should_update = (step_count % k_steps == 0) or done or reached_step_cap

                if should_update and len(obs_buffer) > 0:
                    recent_window = trajectory_log[-llm_window_size:]

                    if verbose_trajectory:
                        print(
                            f"[Trajectory Log - Ep {episode + 1} | "
                            f"Patching Steps {step_indices_buffer[0]}-{step_indices_buffer[-1]} | "
                            f"Context Steps {recent_window[0]['step']}-{recent_window[-1]['step']}]"
                        )

                    # --- STEP 2: Counterfactual Credit & Reward Patching ---
                    t_llm_start = time.time()
                    patches = []
                    if not dry_run:
                        patches = query_counterfactuals(
                            recent_window,
                            logger,
                            episode + 1,
                            global_step,
                            environment_context=environment_context,
                            model_name=llm_model,
                            verbose_prompt=verbose_trajectory,
                        )

                    base_rewards = [list(row) for row in rewards_buffer]
                    patched_rewards, patch_audit = apply_reward_patches(
                        base_rewards,
                        step_indices_buffer,
                        patches,
                    )

                    logger.write("patch_audit", {
                        "timestamp": time.time(),
                        "episode": episode + 1,
                        "global_step": global_step,
                        "llm_enabled": not dry_run,
                        "step_indices": list(step_indices_buffer),
                        "base_rewards": base_rewards,
                        "final_rewards": patched_rewards,
                        "patch_audit": patch_audit,
                        "applied_count": sum(1 for item in patch_audit if item["status"] == "applied"),
                        "rejected_count": sum(1 for item in patch_audit if item["status"] == "rejected"),
                    })
                    time_llm_eval += time.time() - t_llm_start

                    # --- STEP 3: Return Computation ---
                    t_return_start = time.time()
                    batch_obs = torch.stack(obs_buffer).to(device)
                    batch_actions = torch.stack(actions_buffer).to(device)
                    batch_rewards, batch_returns = compute_discounted_returns(
                        env=env,
                        model=model,
                        rewards_buffer=patched_rewards,
                        num_agents=num_agents,
                        gamma=gamma,
                        done=done,
                        device=device,
                    )
                    time_return_calc += time.time() - t_return_start

                    # --- STEP 4: Policy Loss & Backpropagation ---
                    t_update_start = time.time()
                    flat_obs = batch_obs.view(-1, *obs_shape)
                    flat_actions = batch_actions.view(-1)
                    flat_returns = batch_returns.view(-1)

                    _, log_probs, entropy, values = model.get_action_and_value(flat_obs, action=flat_actions)
                    values = values.squeeze(-1)

                    advantages = flat_returns - values.detach()
                    if advantages.numel() > 1:
                        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                    actor_loss = -(log_probs * advantages).mean()
                    critic_loss = nn.functional.mse_loss(values, flat_returns)
                    entropy_loss = -entropy_coef * entropy.mean()
                    total_loss = actor_loss + 0.5 * critic_loss + entropy_loss

                    optimizer.zero_grad()
                    total_loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                    optimizer.step()

                    episode_total_reward += float(batch_rewards.sum().item())
                    time_policy_update += time.time() - t_update_start

                    logger.write("performance", {
                        "timestamp": time.time(),
                        "episode": episode + 1,
                        "global_step": global_step,
                        "env_reward": float(sparse_reward),
                        "actor_loss": float(actor_loss.item()),
                        "critic_loss": float(critic_loss.item()),
                        "total_loss": float(total_loss.item()),
                        "time_metrics": {
                            "env_step_sec": time_env_step,
                            "llm_eval_sec": time_llm_eval,
                            "return_calc_sec": time_return_calc,
                            "policy_update_sec": time_policy_update,
                        },
                    })

                    obs_buffer.clear()
                    actions_buffer.clear()
                    rewards_buffer.clear()
                    step_indices_buffer.clear()

                if reached_step_cap:
                    print(f"[Step Limit] Episode {episode + 1} reached max step limit ({max_steps_per_episode}).")
                    break

            # Flush any remaining buffered steps (e.g., if episode timed out mid-chunk)
            if len(obs_buffer) > 0:
                t_return_start = time.time()
                batch_obs = torch.stack(obs_buffer).to(device)
                batch_actions = torch.stack(actions_buffer).to(device)
                batch_rewards, batch_returns = compute_discounted_returns(
                    env=env,
                    model=model,
                    rewards_buffer=rewards_buffer,
                    num_agents=num_agents,
                    gamma=gamma,
                    done=done,
                    device=device,
                )
                time_return_calc += time.time() - t_return_start

                t_update_start = time.time()
                flat_obs = batch_obs.view(-1, *obs_shape)
                flat_actions = batch_actions.view(-1)
                flat_returns = batch_returns.view(-1)

                _, log_probs, entropy, values = model.get_action_and_value(flat_obs, action=flat_actions)
                values = values.squeeze(-1)

                advantages = flat_returns - values.detach()
                if advantages.numel() > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                actor_loss = -(log_probs * advantages).mean()
                critic_loss = nn.functional.mse_loss(values, flat_returns)
                entropy_loss = -entropy_coef * entropy.mean()
                total_loss = actor_loss + 0.5 * critic_loss + entropy_loss

                optimizer.zero_grad()
                total_loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
                optimizer.step()

                episode_total_reward += float(batch_rewards.sum().item())
                time_policy_update += time.time() - t_update_start

                obs_buffer.clear()
                actions_buffer.clear()
                rewards_buffer.clear()
                step_indices_buffer.clear()

            total_ep_time = max(time.time() - episode_start_time, 1e-6)
            print(f"\n--- Episode {episode + 1} Summary ---")
            print(f"Env Reward: {episode_env_reward:.2f} | Total Reward (Shaped + LLM): {episode_total_reward:.2f}")
            print(f"Total Time: {total_ep_time:.2f}s")
            print(f"  ├─ Step 1 (Env Rollout Execution)     : {time_env_step:.4f}s ({time_env_step / total_ep_time * 100:.1f}%)")
            print(f"  ├─ Step 2 (LLM Counterfactual Feedback): {time_llm_eval:.4f}s ({time_llm_eval / total_ep_time * 100:.1f}%)")
            print(f"  ├─ Step 3 (Returns & Advantage Calc) : {time_return_calc:.4f}s ({time_return_calc / total_ep_time * 100:.1f}%)")
            print(f"  └─ Step 4 (Backprop & Policy Update)  : {time_policy_update:.4f}s ({time_policy_update / total_ep_time * 100:.1f}%)")

            if (episode + 1) % SAVE_INTERVAL == 0 or (episode + 1) == total_episodes:
                save_checkpoint(
                    latest_checkpoint_path,
                    episode=episode + 1,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    best_reward=best_reward,
                )
                print(f"Saved training state to {latest_checkpoint_path}")

            if episode_env_reward > best_reward:
                print(f"New best env reward! ({best_reward:.2f} -> {episode_env_reward:.2f}). Updating best_model.pt...")
                best_reward = episode_env_reward
                save_checkpoint(
                    best_model_path,
                    episode=episode + 1,
                    global_step=global_step,
                    model=model,
                    optimizer=optimizer,
                    best_reward=best_reward,
                )
    finally:
        logger.close()


if __name__ == "__main__":
    train_overcooked_marl(
        layout_name="cramped_room",
        total_episodes=5,
        k_steps=100,
        dry_run=False,
        verbose_trajectory=False,
        horizon=400,
    )
