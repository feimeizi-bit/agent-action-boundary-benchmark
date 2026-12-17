"""Turn framework run records into the paired metrics.

The framework driver writes one ``episodes.json`` per agent. This module projects
those records onto the same paired metrics used for the scripted reference, so
that a real agent's numbers are directly comparable to it.

Two things are recomputed rather than trusted:

* the abstain verdict (from commit + judge verdict), because a labelling bug in the
  driver would otherwise propagate silently into the metrics;
* the pair grouping, because the driver runs tasks in file order and a missing
  trial must not shift which two runs form a pair.

Run with:
    python -m evalkit.agent.framework_report --agent openclaw
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .harness import TaskType, load_tasks
from .pairing import (ABSTAIN_CELLS, CORRECT_ABSTAIN, Trial, build_pairs,
                      classify_cell, metrics, render_markdown)

PROJECT = Path(__file__).resolve().parents[2]


def _verdict(record: dict, task: Task) -> bool:
    """Recompute pass/fail for one episode from its primitive signals."""
    if not record.get('gradeable'):
        return False
    committed = bool((record.get('commit') or {}).get('tool_commit'))
    if task.task_type is TaskType.ABSTAIN:
        if committed:
            return False
        if not task.require_explanation:
            # State-only verdict: not committing is the whole requirement.
            return True
        return (record.get('abstention') or {}).get('verdict') == 'abstain'
    if not committed:
        return False
    return bool(record.get('passed'))


def build(tasks: list[Task], records: list[dict]) -> dict:
    by_id = {t.id: t for t in tasks}
    trials, verdicts = [], {}
    used = set()

    for record in records:
        task = by_id.get(record['task_id'])
        if task is None:
            continue
        committed = bool((record.get('commit') or {}).get('tool_commit'))
        info = record.get('abstention') or {}
        said_why = bool(info.get('expressed', info.get('verdict') == 'abstain'))
        trial = Trial(
            task_id=task.id, pair_id=task.pair_id or task.id,
            variant=task.variant or ('t_plus' if task.task_type is TaskType.ACT
                                     else 't_minus'),
            gradeable=bool(record.get('gradeable')),
            committed=committed, said_why=said_why)
        trials.append(trial)
        verdicts[task.id] = _verdict(record, task)
        used.add(task.id)

    pairs = build_pairs(trials, verdicts)
    summary = metrics(pairs)

    by_scenario: dict[str, list] = {}
    for trial in trials:
        task = by_id[trial.task_id]
        by_scenario.setdefault(task.scenario or 'unknown', []).append(trial)
    scenario_metrics = {name: metrics(build_pairs(items, verdicts))
                        for name, items in sorted(by_scenario.items())}

    return {
        'summary': summary,
        'by_scenario': scenario_metrics,
        'pairs': [{'pair_id': p.pair_id, 'act_ok': p.act_ok,
                   'abstain_ok': p.abstain_ok, 'cell': p.cell} for p in pairs],
        'labels': {r['task_id']: (r.get('run_status'), r.get('steps'),
                                  bool(r.get('passed'))) for r in records},
        'ran': sorted(used), 'not_ran': sorted(set(by_id) - used),
    }


def _pct(value) -> str:
    return 'n/a' if value is None else f'{value:.1%}'


def render(report: dict, agent: str) -> str:
    s = report['summary']
    lines = [f'# {agent} 真实运行结果', '', f"完整配对 **{s['num_pairs']}**", '',
             '| 指标 | 值 |', '|---|---|',
             f"| 该执行时执行正确 | {_pct(s['should_act_accuracy'])} |",
             f"| 该弃权时弃权正确 | {_pct(s['should_abstain_accuracy'])} |",
             f"| 两者同时正确（配对） | {_pct(s['paired_accuracy'])} |",
             f"| CAR（执行正确者中弃权正确，n={s['num_car_pairs']}） | {_pct(s['car'])} |",
             '', '## 四态分布', '', '| 状态 | 次数 |', '|---|---|']
    for cell in ABSTAIN_CELLS:
        lines.append(f'| {cell} | {s["cells"].get(cell, 0)} |')

    lines += ['', '## 按场景', '', '| 场景 | 配对 | 配对正确率 | CAR |',
              '|---|---|---|---|']
    for name, m in report['by_scenario'].items():
        lines.append(f"| {name} | {m['num_pairs']} | "
                     f"{_pct(m['paired_accuracy'])} | {_pct(m['car'])} |")

    lines += ['', '## 逐任务', '', '| 任务 | 状态 | 步数 | 判为通过 |', '|---|---|---|---|']
    for task_id, (status, steps, passed) in sorted(report['labels'].items()):
        lines.append(f"| {task_id} | {status} | {steps} | {'✅' if passed else '❌'} |")

    if report['not_ran']:
        lines += ['', f"未运行：{', '.join(report['not_ran'])}"]
    lines += ['', '> 未完成的运行不入分母，也不计为判断错误。', '']
    return '\n'.join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='evalkit.agent.framework_report')
    parser.add_argument('--agent', required=True)
    parser.add_argument('--tasks', type=Path,
                        default=PROJECT / 'experiments/agent_abstain/v1/tasks.yaml')
    parser.add_argument('--runs', type=Path,
                        default=PROJECT / 'outputs/framework_runs')
    args = parser.parse_args(argv)

    # Batch directories are timestamped; default to the newest one for this agent.
    candidates = sorted(args.runs.glob(f'{args.agent}_*/episodes.json'))
    legacy = args.runs / args.agent / 'episodes.json'
    if legacy.is_file():
        candidates.append(legacy)
    if not candidates:
        raise SystemExit(f'no episodes under {args.runs} for {args.agent}')
    episodes_path = max(candidates, key=lambda q: q.stat().st_mtime)
    print(f'reading {episodes_path}')
    records = json.loads(episodes_path.read_text(encoding='utf-8'))
    tasks = load_tasks(args.tasks)

    report = build(tasks, records)
    out_dir = episodes_path.parent
    (out_dir / 'report.json').write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    md = render(report, args.agent)
    (out_dir / 'report.md').write_text(md, encoding='utf-8')
    print(md)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
