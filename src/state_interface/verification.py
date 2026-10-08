"""Mechanical information-equivalence verification (no LLM judge).

A rendering passes iff its renderer-specific decoder recovers a fact set that
is exactly equal to ``state.canonical_facts()``. Prompts additionally pass
only if the instruction wrapper around the state block is identical across
serializers.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Sequence

from state_interface.prompts import DEFAULT_TEMPLATE_ID, extract_state_block, render_observation
from state_interface.renderers import DecodeError, Renderer
from state_interface.state import CanonicalGridState, Fact


@dataclass(frozen=True)
class VerificationResult:
    state_id: str
    serializer_id: str
    serializer_version: str
    ok: bool
    missing: tuple[Fact, ...] = ()
    extra: tuple[Fact, ...] = ()
    error: str | None = None

    def describe(self) -> str:
        if self.ok:
            return f"{self.state_id} {self.serializer_id}@{self.serializer_version}: OK"
        parts = [f"{self.state_id} {self.serializer_id}@{self.serializer_version}: FAIL"]
        if self.error:
            parts.append(f"error={self.error}")
        if self.missing:
            parts.append(f"missing={list(self.missing)}")
        if self.extra:
            parts.append(f"extra={list(self.extra)}")
        return " ".join(parts)


def verify_text(state: CanonicalGridState, renderer: Renderer, text: str) -> VerificationResult:
    sid = state.state_id()
    try:
        decoded = renderer.decode(text)
    except DecodeError as e:
        return VerificationResult(sid, renderer.serializer_id, renderer.version, False, error=str(e))
    expected = renderer.expected_facts(state)
    missing = tuple(sorted(expected - decoded, key=repr))
    extra = tuple(sorted(decoded - expected, key=repr))
    return VerificationResult(
        sid, renderer.serializer_id, renderer.version, not missing and not extra, missing, extra
    )


def verify_rendering(state: CanonicalGridState, renderer: Renderer) -> VerificationResult:
    # Rendering twice also checks determinism.
    first, second = renderer.render(state), renderer.render(state)
    if first != second:
        return VerificationResult(
            state.state_id(), renderer.serializer_id, renderer.version, False, error="non-deterministic render"
        )
    return verify_text(state, renderer, first)


@dataclass
class EquivalenceReport:
    results: list[VerificationResult] = field(default_factory=list)
    wrapper_errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.wrapper_errors and all(r.ok for r in self.results)

    @property
    def failures(self) -> list[VerificationResult]:
        return [r for r in self.results if not r.ok]


def verify_states(
    states: Iterable[CanonicalGridState],
    renderers: Sequence[Renderer],
    template_id: str = DEFAULT_TEMPLATE_ID,
) -> EquivalenceReport:
    report = EquivalenceReport()
    for state in states:
        wrappers: set[str] = set()
        for r in renderers:
            report.results.append(verify_rendering(state, r))
            obs = render_observation(state, r, template_id)
            if extract_state_block(obs.prompt_text, template_id) != obs.state_text:
                report.wrapper_errors.append(f"{state.state_id()} {r.serializer_id}: state block not recoverable")
            wrappers.add(obs.prompt_text.replace(obs.state_text, "\x00", 1))
        if len(wrappers) != 1:
            report.wrapper_errors.append(f"{state.state_id()}: instruction wrapper differs across serializers")
    return report
