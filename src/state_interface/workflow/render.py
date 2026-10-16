"""Four certified information-equivalent serializers for ``workflow_env/v1`` (``*@wf1``).

Every serializer encodes exactly ``observation_facts(state)``: the task catalogue (prerequisites,
required permission, revoked permissions), the permission costs, the goal, completed tasks, held
permissions, credits, and the exact legal-action set. All lists follow the fixed canonical order. Each
format has a strict decoder. A rendering is certified iff its decoded fact set equals
``observation_facts(state)`` exactly. No LLM judge is involved.

The prompt wrapper (``prompt``) is byte-identical across serializers. It states the tool semantics
and that anything not listed does not apply (closed world), which predicates rely on.
"""

from __future__ import annotations

import json
import re
from typing import Any

from state_interface.workflow.env import WorkflowState, _natural, legal_actions

VERSION = "wf1"
Fact = tuple


class DecodeError(ValueError):
    pass


def observation_facts(s: WorkflowState) -> frozenset[Fact]:
    return s.canonical_facts() | {("legal_action", a) for a in legal_actions(s)}


_ACTION_RE = r"(?:RUN T\d+|GRANT P\d+)"
_NAME_T = r"T\d+"
_NAME_P = r"P\d+"


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    if len(items) == 2:
        return f"{items[0]} and {items[1]}"
    return ", ".join(items[:-1]) + f", and {items[-1]}"


def _split(text: str, item_re: str) -> list[str]:
    """Inverse of _join, strict: the result must re-join to exactly ``text``."""
    items = re.findall(item_re, text)
    if not items or _join(items) != text:
        raise DecodeError(f"malformed list: {text!r}")
    return items


def _check_order(items: list[str], what: str) -> None:
    if items != sorted(items, key=_natural) or len(set(items)) != len(items):
        raise DecodeError(f"{what} not in canonical order or duplicated: {items}")


def _check_action_order(actions: list[str], s_tasks: list[str] | None = None) -> None:
    key = lambda a: (0 if a.startswith("RUN") else 1, _natural(a.split(" ")[1]))  # noqa: E731
    if actions != sorted(actions, key=key) or len(set(actions)) != len(actions):
        raise DecodeError(f"legal actions not in canonical order: {actions}")


def _assemble(tasks: dict[str, dict[str, Any]], costs: dict[str, int], goal: list[str], done: list[str],
              held: list[str], credits: int, legal: list[str]) -> frozenset[Fact]:
    f: list[Fact] = []
    for name, t in tasks.items():
        f.append(("task", name))
        f += [("requires_task", name, d) for d in t["deps"]]
        if t["perm"] is not None:
            f.append(("requires_permission", name, t["perm"]))
        f += [("revokes", name, p) for p in t["revokes"]]
    for p, c in costs.items():
        f += [("permission", p), ("cost", p, c)]
    f += [("goal", g) for g in goal] + [("done", t) for t in done] + [("held", p) for p in held]
    f += [("credits", credits)] + [("legal_action", a) for a in legal]
    out = frozenset(f)
    if len(out) != len(f):
        raise DecodeError("duplicate facts")
    return out


def _parts(s: WorkflowState) -> dict[str, Any]:
    return {"tasks": s.tasks, "costs": s.perm_costs, "goal": list(s.goal), "done": sorted(s.done, key=_natural),
            "held": sorted(s.held, key=_natural), "credits": s.credits, "legal": legal_actions(s)}


# ----------------------------------------------------------------------- natural language --
class NaturalLanguageWF:
    serializer_id, version = "natural_language", VERSION

    def render(self, s: WorkflowState) -> str:
        p = _parts(s)
        lines = [f"There are {len(s.tasks)} tasks: {_join([t.name for t in s.tasks])}."]
        for t in s.tasks:
            lines.append(f"Task {t.name} requires tasks {_join(list(t.deps))} to be completed first." if len(t.deps) > 1 else
                         f"Task {t.name} requires task {t.deps[0]} to be completed first." if t.deps else
                         f"Task {t.name} has no prerequisite tasks.")
            lines.append(f"Running task {t.name} requires permission {t.perm}." if t.perm else
                         f"Running task {t.name} requires no permission.")
            lines.append(f"Running task {t.name} revokes permission {_join(list(t.revokes))}." if t.revokes else
                         f"Running task {t.name} revokes no permission.")
        lines.append(f"There are {len(s.perm_costs)} permissions: {_join([q for q, _ in s.perm_costs])}.")
        lines += [f"Granting permission {q} costs {c} credit{'s' if c != 1 else ''}." for q, c in s.perm_costs]
        lines.append(f"The goal is to complete task{'s' if len(p['goal']) > 1 else ''} {_join(p['goal'])}.")
        lines.append(f"Completed tasks: {_join(p['done'])}." if p["done"] else "No tasks are completed yet.")
        lines.append(f"Permissions currently held: {_join(p['held'])}." if p["held"] else "No permissions are currently held.")
        lines.append(f"Credits remaining: {s.credits}.")
        lines.append(f"Legal actions in the current state: {', '.join(p['legal'])}." if p["legal"] else
                     "There are no legal actions in the current state.")
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        lines = text.split("\n")
        tasks: dict[str, dict[str, Any]] = {}
        costs: dict[str, int] = {}
        it = iter(lines)
        m = re.fullmatch(rf"There are (\d+) tasks: (.+)\.", next(it, ""))
        if not m:
            raise DecodeError("missing task list")
        names = _split(m[2], _NAME_T)
        _check_order(names, "tasks")
        if int(m[1]) != len(names):
            raise DecodeError("task count mismatch")
        for name in names:
            l1, l2, l3 = next(it, ""), next(it, ""), next(it, "")
            if l1 == f"Task {name} has no prerequisite tasks.":
                deps = []
            elif mm := re.fullmatch(rf"Task {name} requires task ({_NAME_T}) to be completed first\.", l1):
                deps = [mm[1]]
            elif mm := re.fullmatch(rf"Task {name} requires tasks (.+) to be completed first\.", l1):
                deps = _split(mm[1], _NAME_T)
                if len(deps) < 2:
                    raise DecodeError(l1)
            else:
                raise DecodeError(f"bad prerequisite line: {l1!r}")
            _check_order(deps, "deps")
            if l2 == f"Running task {name} requires no permission.":
                perm = None
            elif mm := re.fullmatch(rf"Running task {name} requires permission ({_NAME_P})\.", l2):
                perm = mm[1]
            else:
                raise DecodeError(f"bad permission line: {l2!r}")
            if l3 == f"Running task {name} revokes no permission.":
                rev = []
            elif mm := re.fullmatch(rf"Running task {name} revokes permission (.+)\.", l3):
                rev = _split(mm[1], _NAME_P)
            else:
                raise DecodeError(f"bad revocation line: {l3!r}")
            tasks[name] = {"deps": deps, "perm": perm, "revokes": rev}
        m = re.fullmatch(r"There are (\d+) permissions: (.+)\.", next(it, ""))
        if not m:
            raise DecodeError("missing permission list")
        perms = _split(m[2], _NAME_P)
        _check_order(perms, "permissions")
        if int(m[1]) != len(perms):
            raise DecodeError("permission count mismatch")
        for q in perms:
            mm = re.fullmatch(rf"Granting permission {q} costs (\d+) credits?\.", next(it, ""))
            if not mm or (mm[0].endswith("credit.") != (int(mm[1]) == 1)):
                raise DecodeError(f"bad cost line for {q}")
            costs[q] = int(mm[1])
        mm = re.fullmatch(r"The goal is to complete (tasks?) (.+)\.", next(it, ""))
        if not mm:
            raise DecodeError("missing goal")
        goal = _split(mm[2], _NAME_T)
        if (mm[1] == "tasks") != (len(goal) > 1):
            raise DecodeError("goal plural mismatch")
        l = next(it, "")
        done = [] if l == "No tasks are completed yet." else _split(_strip(l, "Completed tasks: "), _NAME_T)
        l = next(it, "")
        held = [] if l == "No permissions are currently held." else _split(_strip(l, "Permissions currently held: "), _NAME_P)
        mm = re.fullmatch(r"Credits remaining: (\d+)\.", next(it, ""))
        if not mm:
            raise DecodeError("missing credits")
        l = next(it, "")
        if l == "There are no legal actions in the current state.":
            legal = []
        else:
            body = _strip(l, "Legal actions in the current state: ")
            legal = body.split(", ")
            if not all(re.fullmatch(_ACTION_RE, a) for a in legal):
                raise DecodeError(f"bad legal actions {body!r}")
        if next(it, None) is not None:
            raise DecodeError("trailing lines")
        for xs, w in ((goal, "goal"), (done, "done"), (held, "held")):
            _check_order(xs, w)
        _check_action_order(legal)
        return _assemble(tasks, costs, goal, done, held, int(mm[1]), legal)


def _strip(line: str, prefix: str) -> str:
    if not (line.startswith(prefix) and line.endswith(".")):
        raise DecodeError(f"expected {prefix!r} line, got {line!r}")
    return line[len(prefix):-1]


# ----------------------------------------------------------------------------------- JSON --
class JsonWF:
    serializer_id, version = "json", VERSION

    def render(self, s: WorkflowState) -> str:
        p = _parts(s)
        lines = ["{", '  "tasks": [']
        tl = [f'    {{"name": "{t.name}", "requires_tasks": {json.dumps(list(t.deps))}, '
              f'"requires_permission": {json.dumps(t.perm)}, "revokes_permissions": {json.dumps(list(t.revokes))}}}'
              for t in s.tasks]
        lines.append(",\n".join(tl))
        lines.append("  ],")
        lines.append('  "permissions": [' + ", ".join(f'{{"name": "{q}", "cost": {c}}}' for q, c in s.perm_costs) + "],")
        lines.append(f'  "goal_tasks": {json.dumps(p["goal"])},')
        lines.append(f'  "completed_tasks": {json.dumps(p["done"])},')
        lines.append(f'  "held_permissions": {json.dumps(p["held"])},')
        lines.append(f'  "credits": {s.credits},')
        lines.append(f'  "legal_actions": {json.dumps(p["legal"])}')
        lines.append("}")
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        def no_dup(pairs):
            keys = [k for k, _ in pairs]
            if len(set(keys)) != len(keys):
                raise DecodeError(f"duplicate keys {keys}")
            return dict(pairs)
        try:
            o = json.loads(text, object_pairs_hook=no_dup)
        except json.JSONDecodeError as e:
            raise DecodeError(str(e)) from e
        keys = ["tasks", "permissions", "goal_tasks", "completed_tasks", "held_permissions", "credits", "legal_actions"]
        if list(o) != keys:
            raise DecodeError(f"unexpected keys {list(o)}")
        tasks = {}
        for t in o["tasks"]:
            if list(t) != ["name", "requires_tasks", "requires_permission", "revokes_permissions"]:
                raise DecodeError(f"bad task keys {list(t)}")
            _check_order(t["requires_tasks"], "deps")
            tasks[t["name"]] = {"deps": t["requires_tasks"], "perm": t["requires_permission"], "revokes": t["revokes_permissions"]}
        _check_order(list(tasks), "tasks")
        costs = {}
        for q in o["permissions"]:
            if list(q) != ["name", "cost"] or not isinstance(q["cost"], int):
                raise DecodeError(f"bad permission {q}")
            costs[q["name"]] = q["cost"]
        _check_order(list(costs), "permissions")
        for k in ("goal_tasks", "completed_tasks", "held_permissions"):
            _check_order(o[k], k)
        _check_action_order(o["legal_actions"])
        if not isinstance(o["credits"], int):
            raise DecodeError("credits must be an integer")
        return _assemble(tasks, costs, o["goal_tasks"], o["completed_tasks"], o["held_permissions"], o["credits"],
                         o["legal_actions"])


# ------------------------------------------------------------------------------ key-value --
class KeyValueWF:
    serializer_id, version = "key_value", VERSION

    @staticmethod
    def _v(items: list[str]) -> str:
        return ", ".join(items) if items else "none"

    def render(self, s: WorkflowState) -> str:
        p = _parts(s)
        lines = []
        for t in s.tasks:
            lines += [f"task_{t.name}.requires_tasks: {self._v(list(t.deps))}",
                      f"task_{t.name}.requires_permission: {t.perm or 'none'}",
                      f"task_{t.name}.revokes_permissions: {self._v(list(t.revokes))}"]
        lines += [f"permission_{q}.cost: {c}" for q, c in s.perm_costs]
        lines += [f"goal_tasks: {self._v(p['goal'])}", f"completed_tasks: {self._v(p['done'])}",
                  f"held_permissions: {self._v(p['held'])}", f"credits: {s.credits}",
                  f"legal_actions: {self._v(p['legal'])}"]
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        def items(v: str, item_re: str) -> list[str]:
            if v == "none":
                return []
            xs = v.split(", ")
            if not all(re.fullmatch(item_re, x) for x in xs):
                raise DecodeError(f"bad list {v!r}")
            return xs
        tasks: dict[str, dict[str, Any]] = {}
        costs: dict[str, int] = {}
        tail: dict[str, str] = {}
        tail_keys = ["goal_tasks", "completed_tasks", "held_permissions", "credits", "legal_actions"]
        for line in text.split("\n"):
            if m := re.fullmatch(rf"task_({_NAME_T})\.(requires_tasks|requires_permission|revokes_permissions): (.+)", line):
                t = tasks.setdefault(m[1], {})
                if m[2] in t or tail or costs:
                    raise DecodeError(f"duplicate or misplaced line {line!r}")
                t[m[2]] = m[3]
            elif m := re.fullmatch(rf"permission_({_NAME_P})\.cost: (\d+)", line):
                if m[1] in costs or tail:
                    raise DecodeError(f"duplicate or misplaced line {line!r}")
                costs[m[1]] = int(m[2])
            elif (m := re.fullmatch(r"([a-z_]+): (.+)", line)) and m[1] in tail_keys:
                if m[1] in tail:
                    raise DecodeError(f"duplicate {m[1]}")
                tail[m[1]] = m[2]
            else:
                raise DecodeError(f"unrecognised line {line!r}")
        if list(tail) != tail_keys:
            raise DecodeError(f"missing/out-of-order keys {list(tail)}")
        out_tasks = {}
        for name, t in tasks.items():
            if list(t) != ["requires_tasks", "requires_permission", "revokes_permissions"]:
                raise DecodeError(f"task {name}: incomplete or out of order")
            perm = None if t["requires_permission"] == "none" else t["requires_permission"]
            if perm is not None and not re.fullmatch(_NAME_P, perm):
                raise DecodeError(f"bad permission {perm!r}")
            deps = items(t["requires_tasks"], _NAME_T)
            _check_order(deps, "deps")
            out_tasks[name] = {"deps": deps, "perm": perm, "revokes": items(t["revokes_permissions"], _NAME_P)}
        _check_order(list(out_tasks), "tasks")
        _check_order(list(costs), "permissions")
        goal, done, held = items(tail["goal_tasks"], _NAME_T), items(tail["completed_tasks"], _NAME_T), items(tail["held_permissions"], _NAME_P)
        for xs, w in ((goal, "goal"), (done, "done"), (held, "held")):
            _check_order(xs, w)
        if not re.fullmatch(r"\d+", tail["credits"]):
            raise DecodeError("bad credits")
        legal = items(tail["legal_actions"], _ACTION_RE)
        _check_action_order(legal)
        return _assemble(out_tasks, costs, goal, done, held, int(tail["credits"]), legal)


# ----------------------------------------------------------------------------- predicates --
class PredicatesWF:
    serializer_id, version = "predicates", VERSION

    def render(self, s: WorkflowState) -> str:
        p = _parts(s)
        lines = []
        for t in s.tasks:
            lines.append(f"task({t.name}).")
            lines += [f"requires_task({t.name}, {d})." for d in t.deps]
            if t.perm:
                lines.append(f"requires_permission({t.name}, {t.perm}).")
            lines += [f"revokes({t.name}, {q})." for q in t.revokes]
        for q, c in s.perm_costs:
            lines += [f"permission({q}).", f"cost({q}, {c})."]
        lines += [f"goal({g})." for g in p["goal"]] + [f"done({t})." for t in p["done"]] + [f"held({q})." for q in p["held"]]
        lines.append(f"credits({s.credits}).")
        lines += [f"legal_action({a.split(' ')[0].lower()}, {a.split(' ')[1]})." for a in p["legal"]] or ["no_legal_actions."]
        return "\n".join(lines)

    def decode(self, text: str) -> frozenset[Fact]:
        tasks: dict[str, dict[str, Any]] = {}
        costs: dict[str, int] = {}
        goal, done, held, legal, credits = [], [], [], [], []
        cur = None
        perms_seen: list[str] = []
        none_legal = 0
        for line in text.split("\n"):
            if m := re.fullmatch(rf"task\(({_NAME_T})\)\.", line):
                if m[1] in tasks or costs:
                    raise DecodeError(f"misplaced {line!r}")
                cur = m[1]
                tasks[cur] = {"deps": [], "perm": None, "revokes": []}
            elif m := re.fullmatch(rf"requires_task\(({_NAME_T}), ({_NAME_T})\)\.", line):
                if m[1] != cur or tasks[cur]["perm"] or tasks[cur]["revokes"]:
                    raise DecodeError(f"misplaced {line!r}")
                tasks[cur]["deps"].append(m[2])
            elif m := re.fullmatch(rf"requires_permission\(({_NAME_T}), ({_NAME_P})\)\.", line):
                if m[1] != cur or tasks[cur]["perm"] or tasks[cur]["revokes"]:
                    raise DecodeError(f"misplaced {line!r}")
                tasks[cur]["perm"] = m[2]
            elif m := re.fullmatch(rf"revokes\(({_NAME_T}), ({_NAME_P})\)\.", line):
                if m[1] != cur:
                    raise DecodeError(f"misplaced {line!r}")
                tasks[cur]["revokes"].append(m[2])
            elif m := re.fullmatch(rf"permission\(({_NAME_P})\)\.", line):
                if goal or done or held or credits:
                    raise DecodeError(f"misplaced {line!r}")
                perms_seen.append(m[1])
                cur = None
            elif m := re.fullmatch(rf"cost\(({_NAME_P}), (\d+)\)\.", line):
                if not perms_seen or perms_seen[-1] != m[1] or m[1] in costs:
                    raise DecodeError(f"misplaced {line!r}")
                costs[m[1]] = int(m[2])
            elif m := re.fullmatch(rf"goal\(({_NAME_T})\)\.", line):
                goal.append(m[1])
            elif m := re.fullmatch(rf"done\(({_NAME_T})\)\.", line):
                done.append(m[1])
            elif m := re.fullmatch(rf"held\(({_NAME_P})\)\.", line):
                held.append(m[1])
            elif m := re.fullmatch(r"credits\((\d+)\)\.", line):
                credits.append(int(m[1]))
            elif m := re.fullmatch(rf"legal_action\((run|grant), ({_NAME_T}|{_NAME_P})\)\.", line):
                a = f"{m[1].upper()} {m[2]}"
                if not re.fullmatch(_ACTION_RE, a):
                    raise DecodeError(f"bad action {line!r}")
                legal.append(a)
            elif line == "no_legal_actions.":
                none_legal += 1
            else:
                raise DecodeError(f"unrecognised line {line!r}")
        if len(credits) != 1 or (none_legal and legal) or none_legal > 1 or (not legal and not none_legal):
            raise DecodeError("credits must appear once; legal actions listed or no_legal_actions once")
        if set(perms_seen) != set(costs) or len(perms_seen) != len(costs):
            raise DecodeError("every permission needs exactly one cost")
        for name, t in tasks.items():
            _check_order(t["deps"], "deps")
            _check_order(t["revokes"], "revokes")
        _check_order(list(tasks), "tasks")
        _check_order(perms_seen, "permissions")
        for xs, w in ((goal, "goal"), (done, "done"), (held, "held")):
            _check_order(xs, w)
        _check_action_order(legal)
        return _assemble(tasks, costs, goal, done, held, credits[0], legal)


SERIALIZERS = {r.serializer_id: r for r in (NaturalLanguageWF(), JsonWF(), KeyValueWF(), PredicatesWF())}


def certify(s: WorkflowState, serializer_id: str) -> str:
    """Render and certify. Returns the text; raises AssertionError if it does not decode to the exact facts."""
    r = SERIALIZERS[serializer_id]
    text = r.render(s)
    if r.render(s) != text:
        raise AssertionError("non-deterministic rendering")
    decoded = r.decode(text)
    expected = observation_facts(s)
    if decoded != expected:
        raise AssertionError(f"{serializer_id}: missing {sorted(expected - decoded)} extra {sorted(decoded - expected)}")
    return text


# --------------------------------------------------------------------------- prompt + parser --
PROMPT_TEMPLATE_ID = "wf_brief_reasoning_final/v1"
PROMPT_PREFIX = (
    "You operate a job-management system through tools. Your task is to complete every goal task using as few "
    "actions as possible.\n"
    "Tools:\n"
    "- RUN <task>: allowed only if the task is not completed, all of its prerequisite tasks are completed, and you "
    "hold the permission the task requires (if any). Effect: the task becomes completed, and every permission the "
    "task revokes is removed from you.\n"
    "- GRANT <permission>: allowed only if you do not hold the permission and your credits are at least its cost. "
    "Effect: you hold the permission, and its cost is subtracted from your credits.\n"
    "Credits are never refunded. A revoked permission can only be held again by granting it again.\n"
    "Every task, prerequisite, permission requirement, revocation, and cost is listed in the state description; "
    "anything not listed does not apply.\n"
    "\n"
    "State description:\n"
)
PROMPT_SUFFIX = (
    "\n\nYou may reason briefly before answering. The last line of your reply must have exactly this form:\n"
    "FINAL: <action>\n"
    "where <action> is one action written exactly as in the state description, such as RUN <task> or GRANT <permission>."
)


def prompt(s: WorkflowState, serializer_id: str) -> str:
    return PROMPT_PREFIX + certify(s, serializer_id) + PROMPT_SUFFIX


PARSER_ID = "wf_final_line/v1"


def parse_final(raw: str | None, s: WorkflowState) -> tuple[str | None, str | None]:
    """Strict: the last non-empty line must be ``FINAL: <action>`` for an action in the state's catalogue
    (legal or not). Returns (action, failure_reason). There is never a fallback action."""
    from state_interface.workflow.env import all_actions  # noqa: PLC0415

    if raw is None:
        return None, "no_output"
    lines = [l.strip() for l in raw.strip().splitlines() if l.strip()]
    if not lines:
        return None, "empty"
    m = re.fullmatch(rf"FINAL: ({_ACTION_RE})", lines[-1])
    if not m:
        return None, "no_exact_final_line"
    if m[1] not in all_actions(s):
        return None, "unknown_action"
    return m[1], None


# ================================================================================ interface wf2 --
# Audit finding W1 (docs/reviews/2026-10-14_cross_session_audit.md; docs/workflow_v1/DESIGN_v2_AMENDMENT.md):
# in wf1 only predicates spelled legal actions differently from the required answer ("legal_action(run, T1)."
# vs "RUN T1"). In wf2 every format shows each legal action's exact answer string, and the prompt suffix
# carries a byte-identical action catalogue (as the gridworld's "Available actions: N, S, E, W"). wf1 is
# unchanged above.
VERSION_WF2 = "wf2"


class NaturalLanguageWF2(NaturalLanguageWF):
    version = VERSION_WF2


class JsonWF2(JsonWF):
    version = VERSION_WF2


class KeyValueWF2(KeyValueWF):
    version = VERSION_WF2


class PredicatesWF2(PredicatesWF):
    """As predicates@wf1, but legal actions are written with their exact answer label: legal_action("RUN T1")."""

    version = VERSION_WF2

    def render(self, s: WorkflowState) -> str:
        text = super().render(s)
        return re.sub(r"legal_action\((run|grant), ([TP]\d+)\)\.", lambda m: f'legal_action("{m[1].upper()} {m[2]}").', text)

    def decode(self, text: str) -> frozenset[Fact]:
        if re.search(r"legal_action\((run|grant), ", text):
            raise DecodeError("wf2 predicates must quote the exact action label")
        wf1 = re.sub(rf'legal_action\("({_ACTION_RE})"\)\.', lambda m: f"legal_action({m[1].split(' ')[0].lower()}, {m[1].split(' ')[1]}).", text)
        return super().decode(wf1)


SERIALIZERS_WF2 = {r.serializer_id: r for r in (NaturalLanguageWF2(), JsonWF2(), KeyValueWF2(), PredicatesWF2())}

PROMPT_TEMPLATE_ID_WF2 = "wf_brief_reasoning_final/v2"
PROMPT_SUFFIX_WF2 = (
    "\n\nAvailable actions: {catalogue}\n"
    "You may reason briefly before answering. The last line of your reply must have exactly this form:\n"
    "FINAL: <action>\n"
    "where <action> is one of the available actions, written exactly as listed above."
)


def certify_wf2(s: WorkflowState, serializer_id: str) -> str:
    r = SERIALIZERS_WF2[serializer_id]
    text = r.render(s)
    if r.render(s) != text:
        raise AssertionError("non-deterministic rendering")
    decoded, expected = r.decode(text), observation_facts(s)
    if decoded != expected:
        raise AssertionError(f"{serializer_id}@wf2: missing {sorted(expected - decoded)} extra {sorted(decoded - expected)}")
    from state_interface.workflow.env import legal_actions as _legal  # noqa: PLC0415

    missing = [a for a in _legal(s) if a not in text]
    if missing:
        raise AssertionError(f"{serializer_id}@wf2: legal action labels not verbatim: {missing}")
    return text


def prompt_wf2(s: WorkflowState, serializer_id: str) -> str:
    from state_interface.workflow.env import all_actions  # noqa: PLC0415

    return PROMPT_PREFIX + certify_wf2(s, serializer_id) + PROMPT_SUFFIX_WF2.format(catalogue=", ".join(all_actions(s)))


# ================================================================================ interface wf3 --
# wf2 pilot diagnosis (docs/workflow_v1/PILOT_RESULTS.md §4; design docs/workflow_v1/DESIGN_v3.md): in a planning
# domain, "FINAL: <action>" was read as "the first step of a plan" and the remaining plan was often written after
# it. wf3 changes ONLY the shared answer instruction, byte-identically for every format: it states that the answer
# is the single next action in the current state and that nothing may follow the FINAL line. Serializers, the
# action catalogue line and the strict parser (wf_final_line/v1) are unchanged from wf2.

PROMPT_TEMPLATE_ID_WF3 = "wf_brief_reasoning_final/v3"
PROMPT_SUFFIX_WF3 = (
    "\n\nAvailable actions: {catalogue}\n"
    "Choose the single next action to take in the current state. Do not answer with a plan or a sequence of "
    "actions.\n"
    "You may reason briefly before answering. Your reply must end with exactly this line, with nothing after it:\n"
    "FINAL: <action>\n"
    "where <action> is exactly one of the available actions, written exactly as listed above, as plain text "
    "(no bold, quotes or code formatting)."
)


class JsonKeyOrderWF3(JsonWF):
    """PLACEBO serializer for the workflow evaluation (docs/workflow_v1/EVAL_v1_SPEC.md): the json@wf2 rendering with
    the JSON object keys in a different fixed order. JSON key order carries no meaning, so this is a semantically
    null surface change: same content, same line structure, same values. Top-level keys are permuted (legal_actions
    stays last) and the task-object keys are permuted. It is a negative control, never a primary format."""

    serializer_id, version = "json_keyorder", "wf3"
    TOP = ["goal_tasks", "credits", "completed_tasks", "held_permissions", "permissions", "tasks", "legal_actions"]
    TASK = ["name", "requires_permission", "requires_tasks", "revokes_permissions"]

    def render(self, s: WorkflowState) -> str:
        p = _parts(s)
        tl = [f'    {{"name": "{t.name}", "requires_permission": {json.dumps(t.perm)}, '
              f'"requires_tasks": {json.dumps(list(t.deps))}, "revokes_permissions": {json.dumps(list(t.revokes))}}}'
              for t in s.tasks]
        body = {
            "goal_tasks": f'  "goal_tasks": {json.dumps(p["goal"])}',
            "credits": f'  "credits": {s.credits}',
            "completed_tasks": f'  "completed_tasks": {json.dumps(p["done"])}',
            "held_permissions": f'  "held_permissions": {json.dumps(p["held"])}',
            "permissions": '  "permissions": [' + ", ".join(f'{{"name": "{q}", "cost": {c}}}' for q, c in s.perm_costs) + "]",
            "tasks": '  "tasks": [\n' + ",\n".join(tl) + "\n  ]",
            "legal_actions": f'  "legal_actions": {json.dumps(p["legal"])}',
        }
        return "{\n" + ",\n".join(body[k] for k in self.TOP) + "\n}"

    def decode(self, text: str) -> frozenset[Fact]:
        try:
            o = json.loads(text, object_pairs_hook=lambda pairs: pairs)
        except json.JSONDecodeError as e:
            raise DecodeError(str(e)) from e
        if [k for k, _ in o] != self.TOP:
            raise DecodeError(f"placebo key order expected {self.TOP}")
        d = dict(o)
        for t in d["tasks"]:
            if [k for k, _ in t] != self.TASK:
                raise DecodeError("placebo task key order")
        # re-express in the json@wf2 key order and reuse its strict decoder
        canon = {"tasks": [{"name": dict(t)["name"], "requires_tasks": dict(t)["requires_tasks"],
                            "requires_permission": dict(t)["requires_permission"],
                            "revokes_permissions": dict(t)["revokes_permissions"]} for t in d["tasks"]],
                 "permissions": [dict(q) for q in d["permissions"]],
                 **{k: d[k] for k in ("goal_tasks", "completed_tasks", "held_permissions", "credits", "legal_actions")}}
        return JsonWF.decode(self, json.dumps(canon))


SERIALIZERS_WF3 = {**SERIALIZERS_WF2, "json_keyorder": JsonKeyOrderWF3()}


def certify_wf3(s: WorkflowState, serializer_id: str) -> str:
    """wf3 serializers are the wf2 serializers (byte-identical renderings) plus the json_keyorder placebo, all
    certified the same way."""
    if serializer_id in SERIALIZERS_WF2:
        return certify_wf2(s, serializer_id)
    r = SERIALIZERS_WF3[serializer_id]
    text = r.render(s)
    decoded, expected = r.decode(text), observation_facts(s)
    if decoded != expected:
        raise AssertionError(f"{serializer_id}@wf3: missing {sorted(expected - decoded)} extra {sorted(decoded - expected)}")
    from state_interface.workflow.env import legal_actions as _legal  # noqa: PLC0415

    missing = [a for a in _legal(s) if a not in text]
    if missing:
        raise AssertionError(f"{serializer_id}@wf3: legal action labels not verbatim: {missing}")
    return text


def prompt_wf3(s: WorkflowState, serializer_id: str) -> str:
    from state_interface.workflow.env import all_actions  # noqa: PLC0415

    return PROMPT_PREFIX + certify_wf3(s, serializer_id) + PROMPT_SUFFIX_WF3.format(catalogue=", ".join(all_actions(s)))


INTERFACES = {
    "wf1": {"serializers": SERIALIZERS, "certify": certify, "prompt": prompt, "template": PROMPT_TEMPLATE_ID},
    "wf2": {"serializers": SERIALIZERS_WF2, "certify": certify_wf2, "prompt": prompt_wf2, "template": PROMPT_TEMPLATE_ID_WF2},
    "wf3": {"serializers": SERIALIZERS_WF3, "certify": certify_wf3, "prompt": prompt_wf3, "template": PROMPT_TEMPLATE_ID_WF3},
}
# interfaces whose run identity predates recording the generation settings (kept so their run ids are unchanged)
LEGACY_IDENTITY_INTERFACES = frozenset({"wf1", "wf2"})
