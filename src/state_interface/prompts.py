"""Fixed instruction wrapper.

The wrapper is identical for every serializer; only the serialized state block
differs. It asks for the action label only (no reasoning), and lists the
action labels in the fixed ``ACTIONS`` order.

Changing any text here requires a new template id: prompt hashes, and
therefore resume keys, depend on it.
"""

from __future__ import annotations

import hashlib
from dataclasses import asdict, dataclass

from state_interface.renderers import Renderer
from state_interface.state import ACTIONS, CanonicalGridState

_ACTION_LIST = ", ".join(ACTIONS)
_ACTION_OR = ", ".join(ACTIONS[:-1]) + f", or {ACTIONS[-1]}"

TEMPLATES: dict[str, tuple[str, str]] = {
    "minimal_action_only/v1": (
        "You control an agent in a grid world. Your task is to reach the goal in as few moves as possible.\n"
        "Each action moves the agent one cell. Moving into a wall or outside the grid is not allowed.\n"
        "Every wall is listed in the state description; all other cells in the grid are open.\n"
        "\n"
        "State description:\n",
        "\n"
        "\n"
        f"Available actions: {_ACTION_LIST}\n"
        f"Reply with exactly one action label ({_ACTION_OR}) and nothing else.",
    ),
}
DEFAULT_TEMPLATE_ID = "minimal_action_only/v1"

# ---------------------------------------------------------------------------
# CALIBRATION-ONLY templates (competence diagnosis; never used in the primary
# POC). Same task text as minimal_action_only/v1; only the answer elicitation
# differs, plus (valid_actions variant) one line of DERIVED information, the
# legal moves at the agent's position. That variant is therefore deliberately
# NOT information-equivalent to the others.
# ---------------------------------------------------------------------------
LEGAL_MOVES_PLACEHOLDER = "{legal_moves}"
_FINAL_INSTRUCTION = (
    "You may reason briefly before answering. The last line of your reply must have exactly this form:\n"
    "FINAL: <action>\n"
    f"where <action> is one of {_ACTION_OR}."
)
TEMPLATES["brief_reasoning_final/v1"] = (
    TEMPLATES["minimal_action_only/v1"][0],
    f"\n\nAvailable actions: {_ACTION_LIST}\n" + _FINAL_INSTRUCTION,
)
TEMPLATES["brief_reasoning_final_valid_actions/v1"] = (
    TEMPLATES["minimal_action_only/v1"][0],
    f"\n\nLegal moves from the agent's current position: {LEGAL_MOVES_PLACEHOLDER}\n"
    f"Available actions: {_ACTION_LIST}\n" + _FINAL_INSTRUCTION,
)
# Legal-action extraction diagnostic: no goal planning, answer is a set of actions.
TEMPLATES["legal_moves_reasoning/v1"] = (
    "You control an agent in a grid world.\n"
    "Each action moves the agent one cell. Moving into a wall or outside the grid is not allowed.\n"
    "Every wall is listed in the state description; all other cells in the grid are open.\n"
    "\n"
    "State description:\n",
    f"\n\nAvailable actions: {_ACTION_LIST}\n"
    "Task: identify every action that is legal from the agent's current position, meaning that it moves the "
    "agent into an open cell inside the grid. You do not need to plan a route to the goal.\n"
    "You may reason briefly before answering. The last line of your reply must have exactly this form:\n"
    "LEGAL: <actions>\n"
    "where <actions> is a comma-separated list of all legal actions (for example: LEGAL: N, E).",
)
CALIBRATION_TEMPLATES = ("brief_reasoning_final/v1", "brief_reasoning_final_valid_actions/v1",
                         "legal_moves_reasoning/v1")


def template_needs_state(template_id: str) -> bool:
    return LEGAL_MOVES_PLACEHOLDER in _template(template_id)[1]


def _render_suffix(template_id: str, state: CanonicalGridState | None) -> str:
    suffix = _template(template_id)[1]
    if LEGAL_MOVES_PLACEHOLDER in suffix:
        if state is None:
            raise ValueError(f"template {template_id!r} needs the state to list legal moves")
        from state_interface.gridworld import valid_actions  # noqa: PLC0415

        suffix = suffix.replace(LEGAL_MOVES_PLACEHOLDER, ", ".join(valid_actions(state)))
    return suffix


def build_prompt(state_text: str, template_id: str = DEFAULT_TEMPLATE_ID,
                 state: CanonicalGridState | None = None) -> str:
    return _template(template_id)[0] + state_text + _render_suffix(template_id, state)


def extract_state_block(prompt: str, template_id: str = DEFAULT_TEMPLATE_ID) -> str:
    prefix, suffix = _template(template_id)
    if LEGAL_MOVES_PLACEHOLDER in suffix:
        head, tail = suffix.split(LEGAL_MOVES_PLACEHOLDER)
        cut = prompt.rfind(head)
        if not prompt.startswith(prefix) or cut < len(prefix) or not prompt.endswith(tail):
            raise ValueError(f"prompt does not use template {template_id!r}")
        return prompt[len(prefix) : cut]
    if not (prompt.startswith(prefix) and prompt.endswith(suffix)):
        raise ValueError(f"prompt does not use template {template_id!r}")
    return prompt[len(prefix) : len(prompt) - len(suffix)]


def _template(template_id: str) -> tuple[str, str]:
    try:
        return TEMPLATES[template_id]
    except KeyError:
        raise KeyError(f"unknown prompt template {template_id!r}; known: {sorted(TEMPLATES)}") from None


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class RenderedObservation:
    state_id: str
    canonical_state_hash: str
    serializer_id: str
    serializer_version: str
    prompt_template_id: str
    state_text: str
    prompt_text: str
    prompt_hash: str

    def to_dict(self) -> dict[str, str]:
        return asdict(self)


def render_observation(
    state: CanonicalGridState,
    renderer: Renderer,
    template_id: str = DEFAULT_TEMPLATE_ID,
    state_id: str | None = None,
) -> RenderedObservation:
    state_text = renderer.render(state)
    prompt = build_prompt(state_text, template_id, state)
    return RenderedObservation(
        state_id=state_id or state.state_id(),
        canonical_state_hash=state.state_hash(),
        serializer_id=renderer.serializer_id,
        serializer_version=renderer.version,
        prompt_template_id=template_id,
        state_text=state_text,
        prompt_text=prompt,
        prompt_hash=sha256_text(prompt),
    )
