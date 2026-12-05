from pydantic import BaseModel, Field, ValidationError


class CounterfactualRewardPatch(BaseModel):
    step: int = Field(ge=1, strict=True)
    agent_idx: int = Field(ge=0, strict=True)
    reward_bonus: float = Field(
        ge=-1.0,
        le=1.0,
        allow_inf_nan=False,
        strict=True,
        description="Counterfactual reward adjustment between -1 and 1",
    )
    reasoning: str


class CounterfactualFeedback(BaseModel):
    patches: list[CounterfactualRewardPatch]


def apply_reward_patches(base_rewards, step_indices, patches):
    """Return patched rewards and an audit trail without changing the input.

    Steps are episode-relative, matching the trajectory's step field.
    For duplicate agent-step targets, the first valid patch wins.
    """
    if len(base_rewards) != len(step_indices):
        raise ValueError("Each reward row must have a corresponding step")
    if len(set(step_indices)) != len(step_indices):
        raise ValueError("Step indices must be unique")

    rewards = [list(row) for row in base_rewards]
    num_agents = len(rewards[0]) if rewards else 0
    if any(len(row) != num_agents for row in rewards):
        raise ValueError("Reward rows must have equal lengths")

    step_to_row = {
        step: row for row, step in enumerate(step_indices)
    }
    seen = set()
    audit = []
    for raw_patch in patches:
        try:
            data = (
                raw_patch.model_dump()
                if isinstance(raw_patch, BaseModel)
                else raw_patch
            )
            patch = CounterfactualRewardPatch.model_validate(data)
        except ValidationError:
            audit.append({
                "status": "rejected",
                "reason": "invalid_patch",
            })
            continue

        target = (patch.step, patch.agent_idx)
        rejection = None

        if patch.step not in step_to_row:
            rejection = "step_outside_window"
        elif patch.agent_idx >= num_agents:
            rejection = "invalid_agent"
        elif target in seen:
            rejection = "duplicate_target"

        if rejection:
            audit.append({
                "status": "rejected",
                "step": patch.step,
                "agent_idx": patch.agent_idx,
                "reason": rejection,
            })
            continue

        row = step_to_row[patch.step]
        before = rewards[row][patch.agent_idx]
        after = before + patch.reward_bonus
        rewards[row][patch.agent_idx] = after
        seen.add(target)

        audit.append({
            "status": "applied",
            "step": patch.step,
            "agent_idx": patch.agent_idx,
            "base_reward": before,
            "llm_adjustment": patch.reward_bonus,
            "final_reward": after,
            "reasoning": patch.reasoning,
        })

    return rewards, audit


def parse_feedback(raw_text: str) -> CounterfactualFeedback:
    raw_text = raw_text.strip()
    try:
        return CounterfactualFeedback.model_validate_json(raw_text)
    except ValidationError:
        # Recover if num_predict cut off only the final outer '}'
        if raw_text.endswith("]"):
            return CounterfactualFeedback.model_validate_json(raw_text + "\n}")
        raise  # Re-raise so your caller's except ValidationError logs it


# ---------------------------------------------------------------------------
# v2_per_agent output format: one required verdict per agent, agents shown to
# the LLM as letters A/B (see prompt_builder_compact.build_counterfactual_prompt_v2).
# The v1 classes above are unchanged so v1 runs stay reproducible.
# ---------------------------------------------------------------------------
class AgentVerdict(BaseModel):
    step: int = Field(ge=1, strict=True)
    reward_bonus: float = Field(ge=-1.0, le=1.0, allow_inf_nan=False, strict=True)
    reasoning: str


class PerAgentFeedback(BaseModel):
    agent_A: AgentVerdict
    agent_B: AgentVerdict


AGENT_LABELS = ("agent_A", "agent_B")


def per_agent_schema(visible_steps):
    """JSON schema for Ollama's `format=`: `step` may only be a step the LLM was shown."""
    schema = PerAgentFeedback.model_json_schema()
    schema["$defs"]["AgentVerdict"]["properties"]["step"]["enum"] = [int(s) for s in visible_steps]
    return schema


def parse_per_agent_feedback(raw_text: str) -> PerAgentFeedback:
    return PerAgentFeedback.model_validate_json(raw_text.strip())


def verdicts_to_patches(feedback: PerAgentFeedback, label_to_agent):
    """Map the A/B verdicts back to real agent indices -> input for apply_reward_patches."""
    return [
        CounterfactualRewardPatch(
            step=getattr(feedback, label).step,
            agent_idx=label_to_agent[label],
            reward_bonus=getattr(feedback, label).reward_bonus,
            reasoning=getattr(feedback, label).reasoning,
        )
        for label in AGENT_LABELS
    ]
