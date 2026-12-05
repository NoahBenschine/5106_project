import json


def build_environment_context(mdp, layout_name):
    return {
        "layout": layout_name,
        "grid": ["".join(row) for row in mdp.terrain_mtx],
        # Removed verbose legends and reward rules.
        # Small models infer 'X'=wall, 'P'=pot, 'S'=serve from pre-training.
    }


def format_trajectory_compact(trajectory_window):
    """Converts a list of step dicts into a token-lean pipe-delimited table."""
    lines = ["step|a0(x,y,hold,act)|a1(x,y,hold,act)|pots|sparse|shaping"]

    for r in trajectory_window:
        a0 = r["agents"]["a0"]
        a1 = r["agents"]["a1"]

        a0_str = f"{a0['pos'][0]},{a0['pos'][1]},{a0['hold']},{a0['act']}"
        a1_str = f"{a1['pos'][0]},{a1['pos'][1]},{a1['hold']},{a1['act']}"

        if r["pots"]:
            pot_str = ";".join(
                f"{p['pos'][0]},{p['pos'][1]}:{p['items']}/3"
                f"{'_ready' if p['ready'] else '_cook' if p['cooking'] else ''}"
                for p in r["pots"]
            )
        else:
            pot_str = "-"

        shaping_str = f"{r['shaping'][0]:.1f},{r['shaping'][1]:.1f}"
        lines.append(
            f"{r['step']}|{a0_str}|{a1_str}|{pot_str}|{r['sparse']:.1f}|{shaping_str}"
        )

    return "\n".join(lines)

def build_counterfactual_prompt(trajectory_window, environment_context):
    payload = {
        "env": environment_context,
        "traj": trajectory_window,
    }
    compact = format_trajectory_compact(payload["traj"])

    instructions = """Evaluate Overcooked trajectories for reward adjustments (-1.0 to 1.0).
Rules:
- Compare actual vs alternative action holding teammate fixed.
- Ignore existing shaped/sparse rewards. Do not patch if evidence is weak.
- Max 1 sentence reasoning per patch. Output ONLY valid JSON.

JSON Schema:
{"patches": [{"step": int, "agent_idx": 0|1, "reward_bonus": float, "reasoning": "string"}]}

INPUT:
"""
    return instructions + compact


# ---------------------------------------------------------------------------
# v2_per_agent: agents shown as letters A/B in a random order, one verdict
# required per agent. Pair with reward_patching.per_agent_schema /
# verdicts_to_patches. The v1 functions above are unchanged.
# ---------------------------------------------------------------------------
V1_HEADER = "a0(x,y,hold,act)|a1(x,y,hold,act)"
V2_HEADER = "A(x,y,hold,act)|B(x,y,hold,act)"

V2_INSTRUCTIONS = """Evaluate Overcooked trajectories for reward adjustments (-1.0 to 1.0).
Rules:
- Give one verdict for EACH agent (A and B): the step where its own action mattered most.
- Compare actual vs alternative action holding teammate fixed.
- Ignore existing shaped/sparse rewards. Use reward_bonus 0.0 if evidence is weak.
- Max 1 sentence reasoning per verdict. Output ONLY valid JSON.

JSON Schema:
{"agent_A": {"step": int, "reward_bonus": float, "reasoning": "string"},
 "agent_B": {"step": int, "reward_bonus": float, "reasoning": "string"}}

INPUT:
"""


def format_layout(environment_context):
    """Layout grid block for the v2 prompt ('' when no context is given)."""
    if not environment_context:
        return ""
    return ("LAYOUT (X=counter, P=pot, O=onion, D=dish, S=serve, space=floor; "
            "x=column, y=row, 0,0=top-left):\n"
            + "\n".join(environment_context["grid"]) + "\n\nTRAJECTORY:\n")


def swap_agents_in_window(trajectory_window, swap):
    """Copy of the window with the two agents' columns (and shaping) exchanged if swap."""
    if not swap:
        return [dict(r) for r in trajectory_window]
    shown = []
    for r in trajectory_window:
        a0, a1 = r["agents"]["a0"], r["agents"]["a1"]
        shown.append({
            **r,
            "agents": {"a0": a1, "a1": a0},
            "shaping": list(r["shaping"])[::-1],
        })
    return shown


# Same as V2_INSTRUCTIONS minus "Use reward_bonus 0.0 if evidence is weak.", which made the
# small model answer 0.0 almost every time (ablation: does it act without that line?)
V2_INSTRUCTIONS_NOZERO = V2_INSTRUCTIONS.replace(
    "Ignore existing shaped/sparse rewards. Use reward_bonus 0.0 if evidence is weak.",
    "Ignore existing shaped/sparse rewards.")
assert V2_INSTRUCTIONS_NOZERO != V2_INSTRUCTIONS
V2_VARIANTS = {"default": V2_INSTRUCTIONS, "nozero": V2_INSTRUCTIONS_NOZERO}


def build_counterfactual_prompt_v2(trajectory_window, environment_context, swap, variant="default"):
    """Returns (prompt, label_to_agent).

    variant: "default" (V2_INSTRUCTIONS) or "nozero" (without the "0.0 if evidence is weak" rule).

    When swap is False, A = real agent 0; when True, A = real agent 1. Flip a fair coin
    per call so any preference for the first-listed agent is spread over both real agents.
    """
    shown = swap_agents_in_window(trajectory_window, swap)
    table = format_trajectory_compact(shown).replace(V1_HEADER, V2_HEADER, 1)
    label_to_agent = {"agent_A": 1 if swap else 0, "agent_B": 0 if swap else 1}
    return V2_VARIANTS[variant] + format_layout(environment_context) + table, label_to_agent
