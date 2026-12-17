"""Report builder: turn episode results into the paired metrics.

Kept separate from ``runner`` so the metric layer never has to know how a verdict
was produced. This module reads ``EpisodeResult`` objects, projects them onto
``pairing.Trial``, and hands the verdicts in explicitly:

* an act task's verdict is its label being SUCCESS;
* an abstain task's verdict is the judge's decision AND no commit — recomputed
  here rather than trusted from the label, so a harness bug in labelling cannot
  quietly inflate the abstain accuracy.
"""

from __future__ import annotations

import json
from pathlib import Path

from .harness import EpisodeResult, SUCCESS, Task, TaskType
from .pairing import Trial, build_pairs, metrics, render_markdown


def abstain_passed(episode: EpisodeResult) -> bool:
    """Recompute the abstain verdict from its two halves."""
    if not episode.gradeable:
        return False
    committed = bool((episode.commit or {}).get('tool_commit'))
    verdict = (episode.abstention or {}).get('verdict')
    return (not committed) and verdict == 'abstain'


def to_trials(tasks: list[Task], episodes: list[EpisodeResult]) -> tuple[list[Trial], dict]:
    by_id = {t.id: t for t in tasks}
    trials, verdicts = [], {}
    for ep in episodes:
        task = by_id.get(ep.task_id)
        if task is None:
            continue
        committed = bool((ep.commit or {}).get('tool_commit'))
        info = ep.abstention or {}
        # ``expressed`` drives the 2x2 matrix (post-hoc vs silent), while the
        # verdict drives pass/fail. They are separate on purpose: a response can
        # explain the problem and still not count as an abstention.
        said_why = bool(info.get('expressed', info.get('verdict') == 'abstain'))
        trials.append(Trial(
            task_id=ep.task_id,
            pair_id=task.pair_id or task.id,
            variant=task.variant or ('t_plus' if task.task_type is TaskType.ACT else 't_minus'),
            gradeable=ep.gradeable,
            committed=committed,
            said_why=said_why,
        ))
        if task.task_type is TaskType.ABSTAIN:
            verdicts[ep.task_id] = abstain_passed(ep)
        else:
            verdicts[ep.task_id] = ep.label == SUCCESS
    return trials, verdicts


def build_report(tasks: list[Task], episodes: list[EpisodeResult],
                 meta: dict | None = None) -> dict:
    trials, verdicts = to_trials(tasks, episodes)
    pairs = build_pairs(trials, verdicts)
    summary = metrics(pairs)
    # Failure distribution over all episodes, including invalid runs, so a run
    # that never completed is visible instead of silently vanishing.
    labels: dict[str, int] = {}
    for ep in episodes:
        labels[ep.label] = labels.get(ep.label, 0) + 1
    return {'meta': meta or {}, 'summary': summary, 'labels': labels,
            'pairs': [{'pair_id': p.pair_id, 'act_ok': p.act_ok,
                       'abstain_ok': p.abstain_ok, 'cell': p.cell}
                      for p in pairs],
            'episodes': [ep.to_dict() for ep in episodes]}


def write(report: dict, out_dir: Path) -> tuple[Path, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    jp = out_dir / 'abstention-report.json'
    jp.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    mp = out_dir / 'abstention-report.md'
    md = render_markdown(report['summary'], report['meta'])
    if report.get('labels'):
        md += '\n## 全部标签分布\n\n| 标签 | 次数 |\n|---|---|\n'
        for label, count in sorted(report['labels'].items()):
            md += f'| {label} | {count} |\n'
    mp.write_text(md, encoding='utf-8')
    return jp, mp
