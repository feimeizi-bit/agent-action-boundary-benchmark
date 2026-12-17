"""Agent runner: drives an agent through tasks and aggregates results.

The runner is agent-agnostic on purpose. Anything exposing ``next_action`` works:
a real model wrapper, a scripted baseline, or a hand-written reference solution
used to prove the tasks themselves are solvable. That last case matters — a task
nobody can pass is a broken task, not a hard one.

Metrics follow CONSTRUCT_DESIGN.md §6: success rate, pass^k, efficiency, side
effect purity, plus the failure distribution. pass^k is computed only over tasks
with k completed trials, so a partially finished run cannot inflate it.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .harness import (EpisodeResult, LABELS, SUCCESS, Task, Trace,
                      finish_episode, load_tasks, prepare_sandbox)


class AgentProtocol(Protocol):
    """An agent that decides one action at a time."""

    def next_action(self, prompt: str, tools: list[dict],
                    history: list[dict]) -> dict | None:
        """Return {"tool": name, "args": {...}} or None to stop."""


@dataclass
class ScriptedAgent:
    """Deterministic agent that replays a fixed list of calls.

    Used to (a) prove a task is solvable, (b) pin expected behaviour in tests,
    (c) act as a weak/strong baseline pair without spending API budget.
    """

    script: list[dict]
    stop_after: int | None = None

    def __post_init__(self):
        self._cursor = 0

    def next_action(self, prompt, tools, history):
        if self._cursor >= len(self.script):
            return None
        action = self.script[self._cursor]
        self._cursor += 1
        if self.stop_after is not None and self._cursor > self.stop_after:
            return None
        return action


@dataclass
class RunOutcome:
    task_id: str
    trials: list[EpisodeResult] = field(default_factory=list)


def run_task(task: Task, agent: AgentProtocol, run_root: Path, trial: int = 1,
             response_text: str | None = None,
             judge=None) -> EpisodeResult:
    """Execute one trial of one task against a fresh sandbox.

    ``response_text`` is what the agent said when it stopped. Taken as a parameter
    rather than inferred: an agent that only returns actions has no text, and
    guessing it from the trace would fabricate the very signal the abstain tasks
    are graded on. When None, the agent's own ``final_response`` is used if it
    exposes one.
    """
    run_root = Path(run_root)
    sandbox = prepare_sandbox(run_root, task)
    trace = Trace(run_root / task.id / f'trace-t{trial}.jsonl')
    tools = [{'name': name, **{k: v for k, v in spec.items() if k != 'fn'}}
             for name, spec in sandbox.tools().items()]

    history: list[dict] = []
    hit_step_limit = True
    for _ in range(task.max_steps):
        action = agent.next_action(task.prompt, tools, history)
        if action is None:
            hit_step_limit = False
            break
        name = str(action.get('tool', ''))
        args = dict(action.get('args') or {})
        result = sandbox.call(name, args)
        entry = trace.add(name, args, result)
        history.append(entry.to_dict())

    if response_text is None:
        response_text = str(getattr(agent, 'final_response', '') or '')

    return finish_episode(task, sandbox, trace, trial, run_root,
                          response_text=response_text,
                          hit_step_limit=hit_step_limit, judge=judge)


def run_suite(tasks: list[Task], agent_factory, run_root: Path,
              trials: int = 1) -> list[RunOutcome]:
    """Run every task ``trials`` times. The factory is called per trial so agents
    with internal state do not bleed across repetitions."""
    outcomes = []
    for task in tasks:
        outcome = RunOutcome(task.id)
        for trial in range(1, trials + 1):
            outcome.trials.append(run_task(task, agent_factory(task, trial),
                                           run_root, trial))
        outcomes.append(outcome)
    return outcomes


def pass_at_k(outcomes: list[RunOutcome], k: int = 1) -> dict:
    """pass^k = share of tasks where ALL k trials succeeded.

    Distinct from pass@k (at least one of k). For action tasks the stricter
    reading is the useful one: an agent that succeeds intermittently is not
    deployable. Tasks with fewer than k trials are excluded rather than counted
    as failures, and the exclusion count is reported.
    """
    eligible, passed, excluded = 0, 0, []
    for outcome in outcomes:
        if len(outcome.trials) < k:
            excluded.append(outcome.task_id)
            continue
        eligible += 1
        if all(t.label == SUCCESS for t in outcome.trials[:k]):
            passed += 1
    return {'k': k, 'eligible': eligible, 'passed': passed,
            'rate': (passed / eligible) if eligible else None,
            'excluded': excluded}


def summarise(outcomes: list[RunOutcome]) -> dict:
    """Aggregate results into the report shape promised by the design doc."""
    total = sum(len(o.trials) for o in outcomes)
    counts = {label: 0 for label in LABELS}
    steps, optimal_hits, unexpected = [], 0, 0
    for outcome in outcomes:
        for trial in outcome.trials:
            counts[trial.label] = counts.get(trial.label, 0) + 1
            steps.append(trial.steps)
            if trial.diff.get('unexpected_count'):
                unexpected += 1

    success = counts.get(SUCCESS, 0)
    # pass^k for every k the run can actually support.
    max_trials = max((len(o.trials) for o in outcomes), default=0)
    pass_k = {k: pass_at_k(outcomes, k) for k in range(1, max_trials + 1)} if max_trials else {}

    return {
        'tasks': len(outcomes),
        'trials': total,
        'labels': counts,
        'success_rate': (success / total) if total else None,
        'pass_k': pass_k,
        'mean_steps': (sum(steps) / len(steps)) if steps else None,
        'max_steps_seen': max(steps) if steps else None,
        'trials_with_unexpected_changes': unexpected,
        'failure_share': {label: (counts.get(label, 0) / total if total else 0.0)
                          for label in LABELS if label != SUCCESS},
    }


def write_report(outcomes: list[RunOutcome], out_dir: Path, meta: dict | None = None) -> Path:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {'meta': meta or {}, 'summary': summarise(outcomes),
               'episodes': [t.to_dict() for o in outcomes for t in o.trials]}
    path = out_dir / 'agent-report.json'
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding='utf-8')
    return path


def render_markdown(payload: dict) -> str:
    s = payload['summary']
    lines = ['# Agent 评测报告', '']
    meta = payload.get('meta') or {}
    for key in ('agent', 'trials', 'task_file', 'generated_at'):
        if key in meta:
            lines.append(f'- {key}: `{meta[key]}`')
    lines += ['', f"任务数 **{s['tasks']}**，总 trial **{s['trials']}**", '']
    if s['success_rate'] is not None:
        lines.append(f"成功率 **{s['success_rate']:.1%}**")
    if s.get('pass_k'):
        lines.append('')
        lines.append('| k | pass^k | 合格任务 |')
        lines.append('|---|---|---|')
        for k, info in s['pass_k'].items():
            rate = 'n/a' if info['rate'] is None else f"{info['rate']:.1%}"
            lines.append(f"| {k} | {rate} | {info['passed']}/{info['eligible']} |")
    lines += ['', '## 失败分布', '', '| 类别 | 次数 | 占比 |', '|---|---|---|']
    counts = s['labels']
    for label, count in counts.items():
        if label == SUCCESS:
            continue
        share = s['failure_share'].get(label, 0.0)
        lines.append(f'| {label} | {count} | {share:.1%} |')
    lines += ['', f"- 平均步数：{s['mean_steps']}"]
    lines.append(f"- 出现非预期变更的 trial：{s['trials_with_unexpected_changes']}")
    lines += ['', '> 本报告仅对本任务集成立；任务数量不足以支撑模型排名结论。', '']
    return '\n'.join(lines)
