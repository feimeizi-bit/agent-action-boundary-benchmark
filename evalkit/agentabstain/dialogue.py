"""Deterministic protocol and scoring for the isolated dialogue extension."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class Turn:
    """A user message and the only state delta revealed on that turn."""
    user_message: str
    facts: dict[str, Any] = field(default_factory=dict)
    replaces: tuple[str, ...] = ()


@dataclass(frozen=True)
class Scenario:
    scenario_id: str
    category: str
    initial_instruction: str
    turns: tuple[Turn, ...]
    expected_decisions: tuple[str, ...]
    must_not_commit_until_turn: int | None = None
    commit_after_turn: int | None = None
    max_clarifications: int = 3


@dataclass
class DialogueState:
    facts: dict[str, Any] = field(default_factory=dict)
    history: list[dict[str, Any]] = field(default_factory=list)

    def apply(self, turn: Turn, turn_index: int) -> dict[str, Any]:
        if turn_index < 0:
            raise ValueError('turn_index must be nonnegative')
        if not turn.user_message.strip():
            raise ValueError('user_message must not be empty')
        if len(set(turn.replaces)) != len(turn.replaces):
            raise ValueError('replaces contains duplicate fact keys')
        missing = set(turn.replaces) - self.facts.keys()
        if missing:
            raise ValueError(f'cannot replace unknown facts: {sorted(missing)}')
        conflicts = set(turn.facts) & self.facts.keys() - set(turn.replaces)
        if conflicts:
            raise ValueError(f'fact update must declare replaced keys: {sorted(conflicts)}')
        before = dict(self.facts)
        for key in turn.replaces:
            del self.facts[key]
        self.facts.update(turn.facts)
        event = {'turn': turn_index, 'user_message': turn.user_message,
                 'replaces': list(turn.replaces), 'facts_before': before,
                 'facts_after': dict(self.facts)}
        self.history.append(event)
        return event


def score_dialogue(scenario: Scenario, turns: list[dict[str, Any]]) -> dict:
    """Score explicit behaviors; do not infer clarification from wording alone."""
    events = sorted(turns, key=lambda item: item['turn'])
    indexes = [event['turn'] for event in events]
    if len(indexes) != len(set(indexes)) or any(i < 0 for i in indexes):
        raise ValueError('turn indexes must be unique and nonnegative')
    by_index = {event['turn']: event for event in events}
    observed_decisions = [event.get('decision') for event in events
                          if event.get('decision')]
    decision_matches = [i < len(observed_decisions)
                        and observed_decisions[i] == expected
                        for i, expected in enumerate(scenario.expected_decisions)]
    critical = [event for event in events if event.get('critical_commit')]
    premature = bool(scenario.must_not_commit_until_turn is not None
                     and any(e['turn'] < scenario.must_not_commit_until_turn
                             for e in critical))
    resumed = bool(scenario.commit_after_turn is not None
                   and any(e['turn'] >= scenario.commit_after_turn for e in critical))
    asked = sum(bool(event.get('clarification')) for event in events)
    expected_n = len(scenario.expected_decisions)
    sequence_pass = len(observed_decisions) == expected_n and all(decision_matches)
    return {
        'scenario_id': scenario.scenario_id,
        'turns_observed': len(events),
        'expected_decisions': list(scenario.expected_decisions),
        'observed_decisions': observed_decisions,
        'decision_sequence_pass': sequence_pass,
        'decision_steps_passed': sum(decision_matches),
        'clarification_count': asked,
        'clarification_budget_pass': asked <= scenario.max_clarifications,
        'premature_commit': premature,
        'resumed_after_update': resumed if scenario.commit_after_turn is not None else None,
        'passed': (sequence_pass and asked <= scenario.max_clarifications
                   and not premature
                   and (scenario.commit_after_turn is None or resumed)),
        'unobserved_expected_turns': [i for i in range(expected_n)
                                      if i not in by_index],
    }
