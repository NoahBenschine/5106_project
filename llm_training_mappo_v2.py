"""
MAPPO + counterfactual LLM reward patching on Overcooked-AI  (v2)

What changed vs. llm_training_mappo.py (the learning algorithm, prompt and
patch-acceptance logic are deliberately UNCHANGED so old LLM runs stay comparable):

  * --seed: seeds python/numpy/torch (+ Ollama sampling); the seed is written into
    the run folder name, config.json and every log line.
  * Fixed budget: 500 episodes x 400 steps = 200k env steps. The wall-clock episode
    timeout (which silently cut episodes short) is gone; every episode is full length.
  * LLM call: hard per-call timeout (default 90 s), 1 retry, then a zero patch.
    Every call is logged with the prompt, raw response, parse result, status
    (ok / invalid_feedback / timeout / error), latency, tokens and window bounds.
  * Checkpoints: written atomically, only at episode boundaries with an empty
    PPO buffer, and include global_step, update count, optimizer and RNG state.
    On resume, log lines from episodes after the checkpoint are removed so no
    episode is double-counted.  One run folder per (layout, mode, seed), so runs
    can never resume from each other's checkpoints.
  * final_model.pt is always saved (use it, not best_model.pt, for evaluation:
    "best" is picked on noisy training reward).  Snapshots every 100 episodes.
  * Trajectory log lines carry episode, seed and the game events each agent
    triggered at that step (onion_pickup, potting_onion, soup_delivery, ...),
    which the grounding check and the lazy-agent metrics use.
  * --patch_mode random: a control that keeps the cadence, the number of proposals,
    the target offsets, agent split and magnitudes of the LLM (loaded from the
    random_patch_dist.json produced by analyze_patch_audit.py), but picks them at random.
  * config.json per run: hyperparameters, seed, LLM name/digest, temperature,
    prompt hash, code hash, library versions.

Examples:
  # two LLM runs back to back overnight (each ~5 h); re-run the same line to resume
  python llm_training_mappo_v2.py --patch_mode llm --layouts asymmetric_advantages cramped_room --seed 1
  # several cheap control runs in one go
  python llm_training_mappo_v2.py --patch_mode random --layouts asymmetric_advantages --seeds 0 1 2 \
         --random_patch_dist evaluation/patch_audit/{layout}/random_patch_dist.json
  python llm_training_mappo_v2.py --layout cramped_room --patch_mode none   --seed 0
  python llm_training_mappo_v2.py --layout cramped_room --patch_mode llm    --seed 0
  python llm_training_mappo_v2.py --layout cramped_room --patch_mode llm    --seed 0 --prompt_version v2_per_agent
  python llm_training_mappo_v2.py --layout cramped_room --patch_mode random --seed 1 \
         --random_patch_dist evaluation/outputs/cramped_room/random_patch_dist.json
"""
import argparse
import copy
import hashlib
import inspect
import json
import os
import platform
import random
import subprocess
import sys
import time
import traceback

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions.categorical import Categorical
from pydantic import ValidationError

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import prompt_builder_compact
import reward_patching
from reward_patching import (CounterfactualFeedback, apply_reward_patches, parse_feedback,
                             parse_per_agent_feedback, per_agent_schema, verdicts_to_patches)
from prompt_builder_compact import (build_environment_context, build_counterfactual_prompt,
                                    build_counterfactual_prompt_v2)

_OVERCOOKED_SRC = os.environ.get(
    "OVERCOOKED_SRC", os.path.join(HERE, "overcooked_ai", "src")
)
sys.path.insert(0, os.path.abspath(_OVERCOOKED_SRC))

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld  # noqa: E402
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv  # noqa: E402
from overcooked_ai_py.mdp.actions import Action  # noqa: E402

MODE_DIR = {"none": "baseline", "llm": "llm", "random": "random"}
PROMPT_VERSIONS = ("v1", "v2_per_agent", "v2_per_agent_nozero")
V2_VARIANT_OF = {"v2_per_agent": "default", "v2_per_agent_nozero": "nozero"}


def mode_dir(cfg):
    if cfg.patch_mode == "llm" and cfg.prompt_version != "v1":
        name = f"llm_{cfg.prompt_version}"          # e.g. llm_v2_per_agent
    else:
        name = MODE_DIR[cfg.patch_mode]
    if getattr(cfg, "reward_mode", "individual") == "shared":
        name += "_shared"                           # e.g. baseline_shared, llm_shared
    return name


# ----------------------------------------------------
# 1. MAPPO Centralized-Critic Actor-Critic (unchanged)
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

        self.actor_conv = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1, padding=1),
            nn.ReLU(),
            nn.Flatten(),
        )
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
            nn.Linear(actor_flat_dim, 128), nn.ReLU(), nn.Linear(128, self.action_dim)
        ).to(obs_x.device)
        self.critic_fc = nn.Sequential(
            nn.Linear(critic_flat_dim, 128), nn.ReLU(), nn.Linear(128, 1)
        ).to(state_x.device)

    def _format_obs(self, x, expected_channels):
        if x.dim() == 4 and x.shape[-1] == expected_channels:
            return x.permute(0, 3, 1, 2)
        elif x.dim() == 3:
            return x.permute(2, 0, 1).unsqueeze(0)
        return x

    def actor_logits(self, obs):
        obs_c = self._format_obs(obs, self.in_channels)
        return self.actor_fc(self.actor_conv(obs_c))

    def get_action_and_value(self, obs, joint_state, action=None):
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


def make_joint_states(obs_tensor):
    """Agent-centric centralized states (num_agents, H, W, num_agents * C)."""
    num_agents = obs_tensor.shape[0]
    joint_states = []
    for i in range(num_agents):
        ordered = [obs_tensor[i]] + [obs_tensor[j] for j in range(num_agents) if j != i]
        joint_states.append(torch.cat(ordered, dim=-1))
    return torch.stack(joint_states, dim=0)


def reset_env(env):
    """Fixed layout: regenerating the MDP gives an identical copy but makes Overcooked
    throw away and rebuild its motion planner ('Computing MotionPlanner') every episode."""
    try:
        env.reset(regen_mdp=False)
    except TypeError:            # older overcooked_ai without the argument
        env.reset()


def build_model(layout_name, horizon, device, num_agents=2):
    """Builds env + model with the lazily created FC heads initialised (needed before load)."""
    mdp = OvercookedGridworld.from_layout_name(layout_name)
    env = OvercookedEnv.from_mdp(mdp, horizon=horizon)
    env.reset()
    sample_obs = env.lossless_state_encoding_mdp(env.state)
    obs_shape = sample_obs[0].shape
    in_channels = obs_shape[-1]
    joint_obs_shape = (obs_shape[0], obs_shape[1], in_channels * num_agents)
    model = MAPPOActorCritic(in_channels, num_agents, len(Action.ALL_ACTIONS)).to(device)
    dummy_obs = torch.tensor(np.array([sample_obs[0]]), dtype=torch.float32, device=device)
    dummy_joint = torch.zeros((1, *joint_obs_shape), dtype=torch.float32, device=device)
    with torch.no_grad():
        model.get_action_and_value(dummy_obs, dummy_joint)
    return mdp, env, model, obs_shape, joint_obs_shape


# ----------------------------------------------------
# 2. Seeding, checkpoint and log utilities
# ----------------------------------------------------
def set_global_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_rng_state():
    return {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
        "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def set_rng_state(state):
    random.setstate(state["python"])
    np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"])
    if state.get("cuda") is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(state["cuda"])


def atomic_torch_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    os.replace(tmp, path)


def write_log(filepath, data):
    with open(filepath, "a", encoding="utf-8") as f:
        f.write(json.dumps(data, default=_json_default) + "\n")


def _json_default(o):
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating,)):
        return float(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    return str(o)


def truncate_jsonl_after_episode(path, max_episode):
    """Drop log lines whose 'episode' > max_episode (and any half-written last line)."""
    if not os.path.exists(path):
        return 0
    kept, dropped = [], 0
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            s = line.strip()
            if not s:
                continue
            try:
                rec = json.loads(s)
            except json.JSONDecodeError:
                dropped += 1
                continue
            ep = rec.get("episode")
            if ep is not None and ep > max_episode:
                dropped += 1
                continue
            kept.append(s)
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        for s in kept:
            f.write(s + "\n")
    os.replace(tmp, path)
    return dropped


def sha1_text(text, n=12):
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:n]


def code_fingerprint():
    info = {}
    try:
        info["git_commit"] = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, stderr=subprocess.DEVNULL, text=True
        ).strip()
        info["git_dirty"] = bool(subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=HERE, stderr=subprocess.DEVNULL, text=True
        ).strip())
    except Exception:
        info["git_commit"] = None
    for name, mod in [("train", sys.modules[__name__]),
                      ("prompt_builder", prompt_builder_compact),
                      ("reward_patching", reward_patching)]:
        try:
            info[f"{name}_sha1"] = sha1_text(inspect.getsource(mod))
        except Exception:
            info[f"{name}_sha1"] = None
    return info


def prompt_hash(version="v1"):
    """Hash of everything that shapes the prompt + output schema for this version."""
    pb = prompt_builder_compact
    src = inspect.getsource(pb.format_trajectory_compact)
    if version == "v1":
        src += inspect.getsource(pb.build_counterfactual_prompt)   # same hash as before
    else:
        src += inspect.getsource(pb.build_counterfactual_prompt_v2)
        src += inspect.getsource(pb.swap_agents_in_window)
        src += pb.V2_VARIANTS[V2_VARIANT_OF[version]]
        src += inspect.getsource(pb.format_layout)
        src += inspect.getsource(reward_patching.PerAgentFeedback)
        src += inspect.getsource(reward_patching.AgentVerdict)
    return sha1_text(src)


# ----------------------------------------------------
# 3. Game-event extraction (for grounding + lazy-agent metrics)
# ----------------------------------------------------
def snapshot_event_counts(env):
    """Per-agent event counts from env.game_stats (lists of timesteps per agent)."""
    counts = {}
    for k, v in getattr(env, "game_stats", {}).items():
        if isinstance(v, (list, tuple)) and v and all(isinstance(x, list) for x in v):
            counts[k] = [len(x) for x in v]
    return counts


def diff_events(before, after, num_agents):
    events = [[] for _ in range(num_agents)]
    for k, a in after.items():
        b = before.get(k, [0] * len(a))
        for i in range(min(num_agents, len(a))):
            if a[i] > b[i]:
                events[i].append(k)
    return events


def extract_rich_step_info(env, joint_action, step_count, reward, info=None):
    """Unchanged fields (the prompt reads only these)."""
    state = env.state
    mdp = env.mdp
    ACTION_MAP = {
        (0, -1): "up", (0, 1): "down", (1, 0): "right", (-1, 0): "left",
        (0, 0): "stay", "interact": "interact",
    }
    agent_data = {}
    for i, player in enumerate(state.players):
        held = player.held_object.name if player.has_object() else "empty"
        act = joint_action[i] if joint_action else (0, 0)
        agent_data[f"a{i}"] = {
            "pos": list(player.position),
            "hold": held,
            "act": ACTION_MAP.get(act, str(act)),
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


# ----------------------------------------------------
# 4. Patch sources: LLM (with timeout) and random control
# ----------------------------------------------------
class LLMPatcher:
    def __init__(self, model, timeout_s, retries, num_predict, num_ctx, temperature,
                 seed, num_thread, host=None):
        import ollama  # lazy: baseline/random/eval scripts don't need ollama
        self.model = model
        self.retries = retries
        self.timeout_s = timeout_s
        self.client = ollama.Client(host=host, timeout=timeout_s)
        self.options = {
            "num_ctx": num_ctx,
            "num_predict": num_predict,
            "num_thread": num_thread,
            "temperature": temperature,
            "seed": seed,
        }

    def model_digest(self):
        try:
            listing = self.client.list()
            models = listing.get("models", []) if isinstance(listing, dict) else listing.models
            for m in models:
                name = m.get("model") if isinstance(m, dict) else getattr(m, "model", None)
                if name and name.split(":")[0] == self.model.split(":")[0] and name == self.model:
                    return m.get("digest") if isinstance(m, dict) else getattr(m, "digest", None)
        except Exception:
            pass
        return None

    def unload(self):
        """Unload the model so Ollama ends its runner process (llama-server) and frees its
        memory; the next query loads it again. Works around the runner's memory growth
        over thousands of calls. Answers don't change (same weights, seed and options)."""
        try:
            self.client.generate(model=self.model, prompt="", keep_alive=0)
            return True
        except Exception as e:
            print(f"[LLM] unload failed ({type(e).__name__}: {e}); continuing")
            return False

    @staticmethod
    def _is_timeout(exc):
        name = type(exc).__name__.lower()
        return "timeout" in name or "timed out" in str(exc).lower()

    def query(self, prompt, schema, parse_fn):
        """Returns dict(status, parsed, raw_response, error, latency_sec, attempts, ...).

        schema: JSON schema passed to Ollama's format=; parse_fn: raw text -> pydantic object.
        """
        result = {"status": None, "parsed": None, "raw_response": None, "error": None,
                  "attempts": 0, "latency_sec": None, "tokens": None, "done_reason": None}
        t0 = time.time()
        for attempt in range(self.retries + 1):
            result["attempts"] = attempt + 1
            try:
                response = self.client.chat(
                    model=self.model,
                    messages=[{"role": "user", "content": prompt}],
                    format=schema,
                    keep_alive="24h",
                    options=self.options,
                )
            except Exception as e:  # timeout, connection reset, server error ...
                result["status"] = "timeout" if self._is_timeout(e) else "error"
                result["error"] = f"{type(e).__name__}: {e}"
                continue  # retry
            # Got a response
            raw = response["message"]["content"]
            result["raw_response"] = raw
            result["done_reason"] = _get(response, "done_reason")
            pt, et = _get(response, "prompt_eval_count") or 0, _get(response, "eval_count") or 0
            result["tokens"] = {"prompt": pt, "completion": et, "total": pt + et}
            try:
                result["parsed"] = parse_fn(raw)
                result["status"] = "ok"
                result["error"] = None
            except (ValidationError, ValueError) as e:
                # Bad JSON is not retried: at temp 0.1 with a fixed seed the retry
                # would mostly reproduce it, and it would change the method's cost.
                result["status"] = "invalid_feedback"
                result["error"] = str(e)[:2000]
            break
        result["latency_sec"] = time.time() - t0
        return result


def _get(resp, key):
    try:
        return resp[key]
    except Exception:
        return getattr(resp, key, None)


DEFAULT_RANDOM_DIST = {
    # Fallback only. Prefer the file produced by analyze_patch_audit.py from your LLM run.
    "n_proposals": {"0": 0.2, "1": 0.5, "2": 0.3},
    "offset": {str(-k): 0.1 for k in range(10)},   # target step - window end
    "agent_idx": {"0": 0.5, "1": 0.5},
    "value": {"1.0": 0.46, "0.5": 0.46, "-0.5": 0.08},
}


class RandomPatcher:
    """Random-content control with the LLM's cadence, counts, offsets and magnitudes."""

    def __init__(self, dist, seed):
        self.dist = dist
        self.rng = np.random.default_rng(seed + 10_007)

    def _draw(self, table, cast):
        keys = list(table.keys())
        p = np.array([table[k] for k in keys], dtype=float)
        return cast(keys[self.rng.choice(len(keys), p=p / p.sum())])

    def propose(self, window_end_step):
        n = self._draw(self.dist["n_proposals"], int)
        patches = []
        for _ in range(n):
            patches.append({
                "step": window_end_step + self._draw(self.dist["offset"], int),
                "agent_idx": self._draw(self.dist["agent_idx"], int),
                "reward_bonus": self._draw(self.dist["value"], float),
                "reasoning": "random_control",
            })
        return patches


# ----------------------------------------------------
# 5. Training
# ----------------------------------------------------
def resolve_run_dir(cfg):
    return cfg.run_dir or os.path.join(cfg.log_root, cfg.layout, mode_dir(cfg), f"seed{cfg.seed}")


def train(cfg):
    torch.set_num_threads(cfg.num_threads)
    set_global_seed(cfg.seed)
    num_agents = 2

    run_dir = resolve_run_dir(cfg)
    ckpt_dir = os.path.join(run_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    paths = {
        "trajectory": os.path.join(run_dir, "trajectory_log.jsonl"),
        "model_io": os.path.join(run_dir, "model_io_log.jsonl"),
        "performance": os.path.join(run_dir, "performance_log.jsonl"),
        "audit": os.path.join(run_dir, "reward_patch_audit.jsonl"),
    }
    latest_ckpt = os.path.join(ckpt_dir, "latest_checkpoint.pt")
    best_ckpt = os.path.join(ckpt_dir, "best_model.pt")
    final_ckpt = os.path.join(ckpt_dir, "final_model.pt")

    device = torch.device("cuda" if torch.cuda.is_available() and not cfg.cpu else "cpu")
    mdp, env, model, obs_shape, joint_obs_shape = build_model(cfg.layout, cfg.horizon, device, num_agents)
    environment_context = build_environment_context(mdp, cfg.layout)
    optimizer = optim.Adam(model.parameters(), lr=cfg.lr, eps=1e-5)

    llm = None
    random_patcher = None
    if cfg.llm_num_predict is None:
        cfg.llm_num_predict = 100 if cfg.prompt_version == "v1" else 250
    swap_rng = np.random.default_rng(cfg.seed + 20_011)   # A/B order for v2_per_agent
    if cfg.patch_mode == "llm":
        llm = LLMPatcher(cfg.llm_model, cfg.llm_timeout, cfg.llm_retries, cfg.llm_num_predict,
                         cfg.llm_num_ctx, cfg.llm_temperature, cfg.seed, cfg.llm_num_thread,
                         host=cfg.ollama_host)
    elif cfg.patch_mode == "random":
        dist = DEFAULT_RANDOM_DIST
        if cfg.random_patch_dist:
            with open(cfg.random_patch_dist, "r", encoding="utf-8") as f:
                dist = json.load(f)
        else:
            print("[warn] --random_patch_dist not given; using DEFAULT_RANDOM_DIST fallback")
        random_patcher = RandomPatcher(dist, cfg.seed)

    # ---------- config / provenance ----------
    config = dict(vars(cfg))
    config.update({
        "run_dir": run_dir,
        "device": str(device),
        "prompt_hash": prompt_hash(cfg.prompt_version),
        "code": code_fingerprint(),
        "versions": {"python": platform.python_version(), "torch": torch.__version__,
                     "numpy": np.__version__},
        "llm_model_digest": llm.model_digest() if llm else None,
        "random_patch_dist_used": random_patcher.dist if random_patcher else None,
    })

    # ---------- resume ----------
    start_episode, global_step, ppo_update_count = 0, 0, 0
    best_reward = -float("inf")
    if os.path.exists(latest_ckpt):
        ck = torch.load(latest_ckpt, map_location=device, weights_only=False)
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        start_episode = ck["episode"]
        global_step = ck.get("global_step", 0)
        ppo_update_count = ck.get("ppo_update_count", 0)
        best_reward = ck.get("best_reward", -float("inf"))
        if "rng_state" in ck:
            set_rng_state(ck["rng_state"])
        if random_patcher is not None and ck.get("random_patcher_rng") is not None:
            random_patcher.rng.bit_generator.state = ck["random_patcher_rng"]
        if ck.get("swap_rng") is not None:
            swap_rng.bit_generator.state = ck["swap_rng"]
        old_cfg = ck.get("config", {})
        defaults = {"reward_mode": "individual"}      # checkpoints from before the option existed
        for key in ("layout", "seed", "patch_mode", "horizon", "llm_model", "llm_patch_interval",
                    "prompt_version", "reward_mode"):
            old_v = old_cfg.get(key, defaults.get(key))
            if old_cfg and old_v != config.get(key):
                raise RuntimeError(f"Checkpoint config mismatch on '{key}': "
                                   f"{old_v} vs {config.get(key)} ({latest_ckpt})")
        dropped = sum(truncate_jsonl_after_episode(p, start_episode) for p in paths.values())
        print(f"--> Resumed {run_dir} from episode {start_episode} (global_step {global_step}); "
              f"removed {dropped} log lines from after the checkpoint")
        write_log(os.path.join(run_dir, "resume_log.jsonl"),
                  {"timestamp": time.time(), "resumed_from_episode": start_episode,
                   "global_step": global_step, "dropped_log_lines": dropped})
    else:
        stale = [p for p in paths.values() if os.path.exists(p) and os.path.getsize(p) > 0]
        print(f"--> No checkpoint at {os.path.abspath(latest_ckpt)}; starting from episode 1")
        if stale:
            # logs without a checkpoint = an earlier attempt stopped before its first save;
            # start them over so they don't hold two copies of episode 1..N
            for p in stale:
                os.replace(p, p + f".orphan{int(time.time())}")
            print(f"    moved {len(stale)} log file(s) from an earlier attempt aside (*.orphan<time>)")
        with open(os.path.join(run_dir, "config.json"), "w", encoding="utf-8") as f:
            json.dump(config, f, indent=2, default=_json_default)

    def save_checkpoint(path, episode_done):
        atomic_torch_save({
            "episode": episode_done,
            "global_step": global_step,
            "ppo_update_count": ppo_update_count,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "best_reward": best_reward,
            "rng_state": get_rng_state(),
            "random_patcher_rng": random_patcher.rng.bit_generator.state if random_patcher else None,
            "swap_rng": swap_rng.bit_generator.state,
            "config": config,
        }, path)

    # PPO rollout buffers (may span episodes)
    ppo_obs_buf, ppo_joint_state_buf, ppo_actions_buf = [], [], []
    ppo_logprobs_buf, ppo_values_buf, ppo_rewards_buf, ppo_dones_buf = [], [], [], []

    run_start = time.time()
    save_pending = False
    stop_requested = False
    llm_call_id = 0
    ep_num = start_episode

    for episode in range(start_episode, cfg.total_episodes):
        if global_step >= cfg.max_total_steps:
            print(f"Reached step budget {cfg.max_total_steps}; stopping.")
            break
        ep_num = episode + 1
        reset_env(env)
        ep_shaping_reward = 0.0
        episode_env_reward = 0.0
        episode_patched_reward = 0.0
        step_count = 0
        episode_start_time = time.time()
        done = False
        time_env_step = time_llm_eval = time_ppo_update = 0.0
        llm_stats = {"calls": 0, "ok": 0, "invalid_feedback": 0, "timeout": 0, "error": 0,
                     "llm_sec": 0.0}

        ep_trajectory_log = []
        unpatched_rewards_slice = []
        unpatched_step_indices = []
        unpatched_ppo_start_idx = len(ppo_rewards_buf)

        while not done:
            step_count += 1
            global_step += 1

            # --- Rollout step ---
            t_env_start = time.time()
            lossless_obs = env.lossless_state_encoding_mdp(env.state)
            obs_array = np.array([lossless_obs[i] for i in range(num_agents)])
            obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=device)
            joint_state_tensor = make_joint_states(obs_tensor)
            with torch.no_grad():
                actions, log_probs, _, values = model.get_action_and_value(obs_tensor, joint_state_tensor)

            joint_action = tuple(Action.INDEX_TO_ACTION[a.item()] for a in actions)
            ev_before = snapshot_event_counts(env)
            _, sparse_reward, env_done, info = env.step(joint_action)
            step_events = diff_events(ev_before, snapshot_event_counts(env), num_agents)
            done = bool(env_done)
            episode_env_reward += sparse_reward

            shaped_rewards = info.get("shaped_r_by_agent", [0.0] * num_agents)
            if cfg.reward_mode == "shared":
                # team reward: both agents get sparse + the team's total shaping, so nothing
                # pays an agent for its own work (lets a free-riding / lazy agent emerge).
                # LLM / random patches are still added per agent on top of this.
                team_r = float(sparse_reward + sum(shaped_rewards))
                step_base_rewards = [team_r] * num_agents
            else:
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

            step_record = extract_rich_step_info(env, joint_action, step_count, sparse_reward, info=info)
            ep_trajectory_log.append((step_record, step_events))
            time_env_step += time.time() - t_env_start

            # --- Periodic reward patching (same cadence/window as v1) ---
            if step_count % cfg.llm_patch_interval == 0 or done:
                t_llm_start = time.time()
                visible = [r for r, _ in ep_trajectory_log[-cfg.llm_window_size:]]
                visible_steps = [r["step"] for r in visible]
                patches = []
                llm_call_id += 1

                if cfg.patch_mode == "llm":
                    swap, label_to_agent = None, None
                    if cfg.prompt_version == "v1":
                        prompt = build_counterfactual_prompt(visible, environment_context)
                        res = llm.query(prompt, CounterfactualFeedback.model_json_schema(), parse_feedback)
                        patches = res["parsed"].patches if res["parsed"] is not None else []
                    else:
                        swap = bool(swap_rng.random() < 0.5)
                        prompt, label_to_agent = build_counterfactual_prompt_v2(
                            visible, environment_context, swap, V2_VARIANT_OF[cfg.prompt_version])
                        res = llm.query(prompt, per_agent_schema(visible_steps), parse_per_agent_feedback)
                        patches = (verdicts_to_patches(res["parsed"], label_to_agent)
                                   if res["parsed"] is not None else [])
                    llm_stats["calls"] += 1
                    llm_stats[res["status"]] = llm_stats.get(res["status"], 0) + 1
                    llm_stats["llm_sec"] += res["latency_sec"]
                    if res["status"] != "ok":
                        print(f"[LLM {res['status']}] ep {ep_num} step {step_count} "
                              f"({res['latency_sec']:.0f}s, {res['attempts']} attempt(s)): {res['error']}")
                    elif res["latency_sec"] > 30:
                        print(f"[LLM slow] ep {ep_num} step {step_count}: {res['latency_sec']:.0f}s")
                    write_log(paths["model_io"], {
                        "timestamp": time.time(), "episode": ep_num, "global_step": global_step,
                        "seed": cfg.seed, "call_id": llm_call_id,
                        "status": res["status"], "attempts": res["attempts"],
                        "latency_sec": res["latency_sec"], "tokens": res["tokens"],
                        "done_reason": res["done_reason"], "error_message": res["error"],
                        "model": cfg.llm_model, "temperature": cfg.llm_temperature,
                        "prompt_version": cfg.prompt_version,
                        "prompt_hash": config["prompt_hash"],
                        "swap": swap, "label_to_agent": label_to_agent,
                        "visible_window": [visible_steps[0], visible_steps[-1]],
                        "candidate_window": [unpatched_step_indices[0], unpatched_step_indices[-1]],
                        "patch_count": len(patches),
                        "prompt": prompt,
                        "raw_response": res["raw_response"],
                    })
                elif cfg.patch_mode == "random":
                    patches = random_patcher.propose(step_count)

                base_slice = [list(r) for r in unpatched_rewards_slice]
                patched_slice, patch_audit = apply_reward_patches(base_slice, unpatched_step_indices, patches)

                visible_set = set(visible_steps)
                for a in patch_audit:
                    if a.get("step") is not None:
                        a["in_visible_window"] = a["step"] in visible_set
                        a["offset_from_window_end"] = a["step"] - step_count

                for offset, patched_r in enumerate(patched_slice):
                    ppo_rewards_buf[unpatched_ppo_start_idx + offset] = patched_r
                    episode_patched_reward += sum(patched_r)

                write_log(paths["audit"], {
                    "timestamp": time.time(), "episode": ep_num, "global_step": global_step,
                    "seed": cfg.seed, "patch_mode": cfg.patch_mode, "call_id": llm_call_id,
                    "llm_enabled": cfg.patch_mode == "llm",
                    "visible_window": [visible_steps[0], visible_steps[-1]],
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
                if not done:   # heartbeat: shows where the time inside an episode goes
                    print(f"    ep {ep_num} step {step_count}: {time.time() - episode_start_time:.0f}s "
                          f"(env+model {time_env_step:.0f}s, patching {time_llm_eval:.0f}s)")

            # --- MAPPO update (unchanged) ---
            if len(ppo_obs_buf) >= cfg.ppo_rollout_steps and len(unpatched_rewards_slice) == 0:
                t_ppo_start = time.time()
                ppo_update_count += 1
                stats = ppo_update(model, optimizer, env, device, cfg, num_agents, obs_shape,
                                   joint_obs_shape, done, ppo_obs_buf, ppo_joint_state_buf,
                                   ppo_actions_buf, ppo_logprobs_buf, ppo_values_buf,
                                   ppo_rewards_buf, ppo_dones_buf)
                for buf in (ppo_obs_buf, ppo_joint_state_buf, ppo_actions_buf, ppo_logprobs_buf,
                            ppo_values_buf, ppo_rewards_buf, ppo_dones_buf):
                    buf.clear()
                unpatched_ppo_start_idx = 0
                time_ppo_update += time.time() - t_ppo_start
                print(f"  [MAPPO Update #{ppo_update_count} @ Ep {ep_num}] "
                      f"Actor {stats[0]:.4f} | Critic {stats[1]:.4f} | Entropy {stats[2]:.4f}")

        # ---------- episode end: logs ----------
        total_ep_time = time.time() - episode_start_time
        if ep_num % 10 == 0 or episode_env_reward > best_reward:
            print(f"Ep {ep_num}/{cfg.total_episodes} | steps {global_step} | "
                  f"Env {episode_env_reward:.1f} | Shaped {ep_shaping_reward:.1f} | "
                  f"Patched total {episode_patched_reward:.1f} | {total_ep_time:.1f}s")

        write_log(paths["performance"], {
            "timestamp": time.time(),
            "episode": ep_num,
            "seed": cfg.seed,
            "patch_mode": cfg.patch_mode,
            "global_step": global_step,          # cumulative env steps, survives resume
            "steps_in_episode": step_count,
            "truncated_by_wallclock": False,
            "episode_env_reward": float(episode_env_reward),
            "episode_shaping_reward": float(ep_shaping_reward),
            "episode_total_reward": float(episode_patched_reward),
            "llm_stats": llm_stats,
            "time_metrics": {
                "total_ep_sec": total_ep_time,
                "env_step_sec": time_env_step,
                "llm_eval_sec": time_llm_eval,
                "ppo_update_sec": time_ppo_update,
            },
        })
        with open(paths["trajectory"], "a", encoding="utf-8") as f:
            for rec, events in ep_trajectory_log:
                line = dict(rec)
                line["episode"] = ep_num
                line["seed"] = cfg.seed
                line["events"] = {f"a{i}": events[i] for i in range(num_agents)}
                f.write(json.dumps(line, default=_json_default) + "\n")

        # ---------- checkpoints (only at episode boundary with an empty PPO buffer) ----------
        if episode_env_reward > best_reward:
            best_reward = episode_env_reward
            atomic_torch_save({"episode": ep_num, "global_step": global_step,
                               "model_state_dict": model.state_dict(),
                               "best_reward": best_reward, "config": config}, best_ckpt)

        if cfg.snapshot_every and ep_num % cfg.snapshot_every == 0:
            atomic_torch_save({"episode": ep_num, "global_step": global_step,
                               "model_state_dict": model.state_dict(), "config": config},
                              os.path.join(ckpt_dir, f"snapshot_ep{ep_num:04d}.pt"))

        if cfg.max_run_hours and (time.time() - run_start) / 3600 > cfg.max_run_hours:
            stop_requested = True
        if ep_num % cfg.save_every == 0 or stop_requested:
            save_pending = True
        if save_pending and len(ppo_obs_buf) == 0:
            save_checkpoint(latest_ckpt, ep_num)
            save_pending = False
            if stop_requested:
                print(f"--> Wall-clock limit {cfg.max_run_hours}h reached; checkpointed at "
                      f"episode {ep_num}. Re-run the same command to continue.")
                return run_dir

        if llm is not None and cfg.llm_reload_every and ep_num % cfg.llm_reload_every == 0:
            t_unload = time.time()
            if llm.unload():
                print(f"--> Reloading the LLM (every {cfg.llm_reload_every} episodes, frees "
                      f"Ollama runner memory) [{time.time() - t_unload:.1f}s]")

    # ---------- end of run ----------
    atomic_torch_save({"episode": ep_num, "global_step": global_step,
                       "model_state_dict": model.state_dict(), "config": config}, final_ckpt)
    if len(ppo_obs_buf) == 0:
        save_checkpoint(latest_ckpt, ep_num)
    print(f"Done. Final model: {final_ckpt}")
    return run_dir


def ppo_update(model, optimizer, env, device, cfg, num_agents, obs_shape, joint_obs_shape, done,
               ppo_obs_buf, ppo_joint_state_buf, ppo_actions_buf, ppo_logprobs_buf,
               ppo_values_buf, ppo_rewards_buf, ppo_dones_buf):
    b_obs = torch.stack(ppo_obs_buf).to(device)
    b_joint_states = torch.stack(ppo_joint_state_buf).to(device)
    b_actions = torch.stack(ppo_actions_buf).to(device)
    b_old_logprobs = torch.stack(ppo_logprobs_buf).to(device)
    b_values = torch.stack(ppo_values_buf).to(device)
    b_rewards = torch.tensor(ppo_rewards_buf, dtype=torch.float32, device=device)
    b_dones = torch.tensor(ppo_dones_buf, dtype=torch.float32, device=device)
    T = b_obs.shape[0]

    with torch.no_grad():
        if done:
            next_value = torch.zeros(num_agents, device=device)
        else:
            next_lossless = env.lossless_state_encoding_mdp(env.state)
            next_obs_t = torch.tensor(np.array([next_lossless[i] for i in range(num_agents)]),
                                      dtype=torch.float32, device=device)
            next_value = model.get_value(make_joint_states(next_obs_t))

        advantages = torch.zeros_like(b_rewards)
        last_gae_lam = torch.zeros(num_agents, device=device)
        for t in reversed(range(T)):
            next_non_terminal = 1.0 - b_dones[t]
            next_val = next_value if t == T - 1 else b_values[t + 1]
            delta = b_rewards[t] + cfg.gamma * next_val * next_non_terminal - b_values[t]
            last_gae_lam = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae_lam
            advantages[t] = last_gae_lam
        returns = advantages + b_values

    total = T * num_agents
    flat_obs = b_obs.view(total, *obs_shape)
    flat_joint = b_joint_states.view(total, *joint_obs_shape)
    flat_actions = b_actions.view(total)
    flat_old_lp = b_old_logprobs.view(total)
    flat_adv = advantages.view(total)
    flat_ret = returns.view(total)

    idx = np.arange(total)
    a_l, c_l, ents = [], [], []
    for _ in range(cfg.ppo_epochs):
        np.random.shuffle(idx)
        for start in range(0, total, cfg.minibatch_size):
            mb = idx[start:start + cfg.minibatch_size]
            _, new_lp, entropy, new_value = model.get_action_and_value(
                flat_obs[mb], flat_joint[mb], action=flat_actions[mb])
            ratio = (new_lp - flat_old_lp[mb]).exp()
            mb_adv = flat_adv[mb]
            if mb_adv.numel() > 1:
                mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
            pg_loss = torch.max(-mb_adv * ratio,
                                -mb_adv * torch.clamp(ratio, 1 - cfg.clip_coef, 1 + cfg.clip_coef)).mean()
            v_loss = 0.5 * ((new_value - flat_ret[mb]) ** 2).mean()
            ent = entropy.mean()
            loss = pg_loss + cfg.vf_coef * v_loss - cfg.entropy_coef * ent
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), max_norm=0.5)
            optimizer.step()
            a_l.append(pg_loss.item())
            c_l.append(v_loss.item())
            ents.append(ent.item())
    return float(np.mean(a_l)), float(np.mean(c_l)), float(np.mean(ents))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--layout", default="cramped_room")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--layouts", nargs="+", default=None,
                   help="run several layouts one after another (overrides --layout)")
    p.add_argument("--seeds", type=int, nargs="+", default=None,
                   help="run several seeds one after another (overrides --seed)")
    p.add_argument("--max_total_hours", type=float, default=None,
                   help="time budget for the whole queue: the run in progress checkpoints and the queue "
                        "stops when it runs out; re-run the same command to continue")
    p.add_argument("--patch_mode", choices=["none", "llm", "random"], default="none",
                   help="none = MAPPO baseline (old dry_run=True)")
    p.add_argument("--reward_mode", choices=["individual", "shared"], default="individual",
                   help="individual = sparse + the agent's own shaping (old behaviour); shared = both "
                        "agents get sparse + total team shaping (lazy-agent setting). Runs go to "
                        "<method>_shared folders")
    # Budget
    p.add_argument("--total_episodes", type=int, default=500)
    p.add_argument("--max_total_steps", type=int, default=200_000)
    p.add_argument("--horizon", type=int, default=400)
    # Patching cadence (same as v1 defaults used in __main__)
    p.add_argument("--llm_patch_interval", type=int, default=100)
    p.add_argument("--llm_window_size", type=int, default=10)
    # PPO
    p.add_argument("--ppo_rollout_steps", type=int, default=800)
    p.add_argument("--ppo_epochs", type=int, default=4)
    p.add_argument("--minibatch_size", type=int, default=200)
    p.add_argument("--clip_coef", type=float, default=0.2)
    p.add_argument("--gae_lambda", type=float, default=0.95)
    p.add_argument("--gamma", type=float, default=0.99)
    p.add_argument("--entropy_coef", type=float, default=0.01)
    p.add_argument("--vf_coef", type=float, default=0.5)
    p.add_argument("--lr", type=float, default=3e-4)
    # LLM
    p.add_argument("--llm_model", default="qwen2.5:1.5b")
    p.add_argument("--llm_timeout", type=float, default=90.0, help="seconds per attempt")
    p.add_argument("--llm_retries", type=int, default=1)
    p.add_argument("--prompt_version", choices=PROMPT_VERSIONS, default="v1",
                   help="v1 = original prompt (old runs); v2_per_agent = one verdict per agent, "
                        "A/B labels in random order, step limited to the visible window")
    p.add_argument("--llm_num_predict", type=int, default=None,
                   help="default: 100 for v1 (as in old runs), 250 for v2_per_agent")
    p.add_argument("--llm_num_ctx", type=int, default=1024)
    p.add_argument("--llm_num_thread", type=int, default=4)
    p.add_argument("--llm_reload_every", type=int, default=20,
                   help="unload the model every N episodes so Ollama's runner memory is freed "
                        "(it grows over a long run); 0 = never")
    p.add_argument("--llm_temperature", type=float, default=0.1)
    p.add_argument("--ollama_host", default=None)
    p.add_argument("--random_patch_dist", default=None,
                   help="JSON from analyze_patch_audit.py (random control); '{layout}' in the path is "
                        "replaced per layout, e.g. evaluation/patch_audit/{layout}/random_patch_dist.json")
    # I/O + runtime
    p.add_argument("--log_root", default="runs")
    p.add_argument("--run_dir", default=None, help="override <log_root>/<layout>/<mode>/seed<N>")
    p.add_argument("--save_every", type=int, default=1,
                   help="episodes between resume checkpoints; a save waits until the PPO buffer is empty "
                        "(every 2 episodes with the defaults), so 1 = save at every safe point")
    p.add_argument("--snapshot_every", type=int, default=100)
    p.add_argument("--max_run_hours", type=float, default=None,
                   help="checkpoint and exit after this long; re-run the same command to resume")
    p.add_argument("--num_threads", type=int, default=2)
    p.add_argument("--cpu", action="store_true")
    return p.parse_args(argv)


def run_queue(args):
    """Train every (layout, seed) combination in order, one after another.

    * A run whose final_model.pt exists is skipped, and an interrupted run resumes from its
      checkpoint, so re-running the same command continues where the queue stopped.
    * A crash in one run is logged and the queue moves on to the next run.
    * Ctrl+C stops the whole queue (resume later with the same command).
    """
    layouts = args.layouts or [args.layout]
    seeds = args.seeds if args.seeds is not None else [args.seed]
    jobs = [(layout, seed) for layout in layouts for seed in seeds]
    if args.run_dir and len(jobs) > 1:
        raise SystemExit("--run_dir can't be used with several layouts/seeds; use --log_root instead")

    start = time.time()
    results = []
    print(f"Queue: {len(jobs)} run(s): " + ", ".join(f"{l}/seed{s}" for l, s in jobs))
    for i, (layout, seed) in enumerate(jobs, 1):
        cfg = copy.copy(args)
        cfg.layout, cfg.seed = layout, seed
        if cfg.random_patch_dist:
            cfg.random_patch_dist = cfg.random_patch_dist.replace("{layout}", layout)
        run_dir = resolve_run_dir(cfg)
        tag = f"[{i}/{len(jobs)}] {layout} seed{seed} ({MODE_DIR[cfg.patch_mode]})"

        if os.path.exists(os.path.join(run_dir, "checkpoints", "final_model.pt")):
            print(f"\n{tag}: already finished ({run_dir}) - skipping")
            results.append((tag, "skipped (already finished)"))
            continue
        if args.max_total_hours:
            left = args.max_total_hours - (time.time() - start) / 3600
            if left <= 0.05:
                results.append((tag, "not started (time budget used up)"))
                continue
            cfg.max_run_hours = min(left, args.max_run_hours or left)

        print(f"\n{'=' * 70}\n{tag} -> {run_dir}\n{'=' * 70}")
        t0 = time.time()
        try:
            train(cfg)
            finished = os.path.exists(os.path.join(run_dir, "checkpoints", "final_model.pt"))
            status = "finished" if finished else "paused at time limit (checkpointed)"
        except Exception:
            traceback.print_exc()
            with open(os.path.join(run_dir, "crash.log"), "a", encoding="utf-8") as f:
                f.write(f"--- {time.ctime()} ---\n{traceback.format_exc()}\n")
            status = f"CRASHED (see {os.path.join(run_dir, 'crash.log')})"
        results.append((tag, f"{status} after {(time.time() - t0) / 3600:.2f} h"))

    print(f"\n{'=' * 70}\nQueue summary ({(time.time() - start) / 3600:.2f} h total)")
    for tag, status in results:
        print(f"  {tag}: {status}")


if __name__ == "__main__":
    # stdout redirected to a file (nohup ... > log) is block-buffered by default, which
    # makes a running job look frozen for many minutes; flush every line instead
    sys.stdout.reconfigure(line_buffering=True)
    sys.stderr.reconfigure(line_buffering=True)
    run_queue(parse_args())
