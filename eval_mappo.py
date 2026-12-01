import os
import sys
import numpy as np
import torch

# Match the exact local import path from your training script
sys.path.insert(
    0,
    os.path.abspath(
        os.path.join(os.path.dirname(__file__), "overcooked_ai", "src")
    ),
)

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld
from overcooked_ai_py.mdp.overcooked_env import OvercookedEnv
from overcooked_ai_py.mdp.actions import Action
from overcooked_ai_py.agents.agent import Agent, AgentPair

# Import your exact model class and joint-state helper
from llm_training_mappo import MAPPOActorCritic, make_joint_states


class MAPPOTrainedAgent(Agent):
    """Wraps your decentralized MAPPOActorCritic for OvercookedEnv evaluation."""
    def __init__(self, model, env, agent_index, device, deterministic=True):
        super().__init__()
        self.model = model
        self.env = env
        self.agent_index = agent_index
        self.device = device
        self.deterministic = deterministic

    def action(self, state):
        # 1. Extract the exact lossless grid encoding used during training
        lossless_obs = self.env.lossless_state_encoding_mdp(state)
        obs_array = np.array([lossless_obs[i] for i in range(self.model.num_agents)])
        obs_tensor = torch.tensor(obs_array, dtype=torch.float32, device=self.device)
        
        # 2. Build joint state (required by get_action_and_value signature)
        joint_state_tensor = make_joint_states(obs_tensor)

        with torch.no_grad():
            if self.deterministic:
                # Greedy action selection (recommended for evaluation)
                obs_c = self.model._format_obs(
                    obs_tensor[self.agent_index : self.agent_index + 1],
                    self.model.in_channels,
                )
                logits = self.model.actor_fc(self.model.actor_conv(obs_c))
                action_idx = torch.argmax(logits, dim=-1).item()
            else:
                # Stochastic sampling (matches training rollouts)
                actions, _, _, _ = self.model.get_action_and_value(
                    obs_tensor, joint_state_tensor
                )
                action_idx = actions[self.agent_index].item()

        return Action.INDEX_TO_ACTION[action_idx], {}


def run_evaluation(
    checkpoint_path="checkpoints/mappo/llm/best_model.pt",
    layout_name="cramped_room",
    horizon=400,
    num_games=5,
    deterministic=True,
    display=True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 1. Initialize MDP and Environment
    mdp = OvercookedGridworld.from_layout_name(layout_name)
    env = OvercookedEnv.from_mdp(mdp, horizon=horizon)
    env.reset()

    num_agents = 2
    action_dim = len(Action.ALL_ACTIONS)
    sample_obs = env.lossless_state_encoding_mdp(env.state)
    obs_shape = sample_obs[0].shape  # (H, W, C)
    in_channels = obs_shape[-1]
    joint_obs_shape = (obs_shape[0], obs_shape[1], in_channels * num_agents)

    # 2. Instantiate model and trigger lazy FC layer initialization
    model = MAPPOActorCritic(in_channels, num_agents, action_dim).to(device)
    dummy_obs = torch.tensor(np.array([sample_obs[0]]), dtype=torch.float32, device=device)
    dummy_joint = torch.zeros((1, *joint_obs_shape), dtype=torch.float32, device=device)
    with torch.no_grad():
        model.get_action_and_value(dummy_obs, dummy_joint)

    # 3. Load trained weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(
        f"Loaded {checkpoint_path} "
        f"(Episode {checkpoint.get('episode')}, Best Training Reward: {checkpoint.get('best_reward', 0):.2f})"
    )

    # 4. Pair both agents (shared policy weights) and run rollouts
    agent_0 = MAPPOTrainedAgent(model, env, agent_index=0, device=device, deterministic=deterministic)
    agent_1 = MAPPOTrainedAgent(model, env, agent_index=1, device=device, deterministic=deterministic)
    agent_pair = AgentPair(agent_0, agent_1)

    trajectories = env.get_rollouts(
        agent_pair,
        num_games=num_games,
        display=display,
        display_phi=False,
    )

    returns = trajectories["ep_returns"]
    print(f"\nEvaluation Results over {num_games} episodes:")
    print(f"  Scores per episode: {returns}")
    print(f"  Mean Episode Reward: {np.mean(returns):.2f} +/- {np.std(returns):.2f}")


if __name__ == "__main__":
    run_evaluation(
        checkpoint_path="checkpoints/mappo/llm/best_model.pt",  # or checkpoints/mappo/dry/best_model.pt
        layout_name="cramped_room",
        horizon=400,
        num_games=3,
        deterministic=False,
        display=True,
    )