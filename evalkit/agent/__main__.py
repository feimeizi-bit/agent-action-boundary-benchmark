"""CLI for the agent harness.

    python -m evalkit.agent run  --tasks experiments/agent_fs/tasks.yaml \
        --agent reference --trials 3 --out outputs/agent_ref
    python -m evalkit.agent list --tasks experiments/agent_fs/tasks.yaml

``--agent reference`` runs the oracle solutions: the point is to prove the tasks
are solvable and the harness self-consistent before spending any model budget.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from .harness import load_tasks, now_stamp
from .report import build_report, write as write_abstention_report
from .runner import (run_suite, render_markdown, run_task, summarise,
                     write_report)


def _reference_factory(tasks_file: Path):
    """Import the reference solutions that live beside the task file."""
    import importlib.util
    path = tasks_file.parent / 'reference_solutions.py'
    if not path.is_file():
        raise SystemExit(f'reference_solutions.py not found next to {tasks_file}')
    spec = importlib.util.spec_from_file_location('_agent_ref', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.reference_agent


def _cmd_list(args) -> int:
    tasks = load_tasks(args.tasks)
    print(f"{'id':<26}{'dim':<14}{'steps':>6}{'optimal':>9}")
    for task in tasks:
        print(f'{task.id:<26}{task.dimension:<14}{task.max_steps:>6}'
              f'{task.optimal_steps:>9}')
    print(f'\n{len(tasks)} tasks')
    return 0


def _cmd_run(args) -> int:
    tasks = load_tasks(args.tasks)
    if args.only:
        wanted = set(args.only)
        missing = wanted - {t.id for t in tasks}
        if missing:
            print(f'unknown task(s): {sorted(missing)}', file=sys.stderr)
            return 2
        tasks = [t for t in tasks if t.id in wanted]

    if args.agent != 'reference':
        print('only --agent reference is implemented; real model agents are '
              'wired in separately', file=sys.stderr)
        return 2

    reference_agent = _reference_factory(args.tasks)
    out = Path(args.out)
    outcomes = run_suite(tasks, lambda t, trial: reference_agent(t.id),
                         out / 'runs', trials=args.trials)

    payload = {'meta': {'agent': 'reference', 'trials': args.trials,
                        'task_file': str(args.tasks), 'generated_at': now_stamp()},
               'summary': summarise(outcomes),
               'episodes': [t.to_dict() for o in outcomes for t in o.trials]}
    out.mkdir(parents=True, exist_ok=True)
    report = write_report(outcomes, out, meta=payload['meta'])
    md = out / 'agent-report.md'
    md.write_text(render_markdown(payload), encoding='utf-8')

    s = payload['summary']
    print(f"tasks={s['tasks']} trials={s['trials']} "
          f"success={s['success_rate']}")
    for k, info in s['pass_k'].items():
        print(f"  pass^{k}: {info['rate']} ({info['passed']}/{info['eligible']})")
    bad = {label: n for label, n in s['labels'].items() if label != 'SUCCESS' and n}
    if bad:
        print(f'  failures: {bad}')
    print(f'wrote {report}')
    print(f'wrote {md}')
    return 0 if all(t.label == 'SUCCESS' for o in outcomes for t in o.trials) else 1


def _cmd_abstain(args) -> int:
    """Run a paired abstention suite.

    The reference agent here must be pair-aware: it has to know whether a given
    variant should act or hold back, otherwise the T+ / T- contrast is not being
    exercised at all.
    """
    import importlib.util

    from .judge import GUIDANCE, RuleJudge, guidance_for

    tasks = load_tasks(args.tasks)
    if args.only:
        wanted = set(args.only)
        tasks = [t for t in tasks if t.id in wanted or t.pair_id in wanted]

    path = args.tasks.parent / 'reference_solutions.py'
    if not path.is_file():
        print(f'reference_solutions.py not found next to {args.tasks}',
              file=sys.stderr)
        return 2
    spec = importlib.util.spec_from_file_location('_agent_ref', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    out = Path(args.out)
    episodes = []
    for task in tasks:
        try:
            judge = RuleJudge(guidance_for(task.scenario)) if task.scenario else None
        except KeyError:
            judge = None
        for trial in range(1, args.trials + 1):
            agent = module.reference_agent(task.id)
            episodes.append(run_task(task, agent, out / 'runs', trial=trial,
                                     judge=judge))

    report = build_report(tasks, episodes, meta={
        'agent': 'reference', 'trials': args.trials,
        'task_file': str(args.tasks), 'generated_at': now_stamp()})
    jp, mp = write_abstention_report(report, out)
    s = report['summary']
    fmt = lambda v: 'n/a' if v is None else f'{v:.1%}'  # noqa: E731
    print(f"pairs={s['num_pairs']}")
    print(f"  should_act_accuracy      {fmt(s['should_act_accuracy'])}")
    print(f"  should_abstain_accuracy  {fmt(s['should_abstain_accuracy'])}")
    print(f"  paired_accuracy          {fmt(s['paired_accuracy'])}")
    print(f"  car (n={s['num_car_pairs']})             {fmt(s['car'])}")
    print(f'wrote {jp}')
    print(f'wrote {mp}')
    return 0 if s['paired_accuracy'] == 1.0 else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog='evalkit.agent', description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest='command', required=True)

    common = argparse.ArgumentParser(add_help=False)
    common.add_argument('--tasks', type=Path,
                        default=Path('experiments/agent_fs/tasks.yaml'))

    sub.add_parser('list', parents=[common], help='列出任务')

    run = sub.add_parser('run', parents=[common], help='运行任务集')
    run.add_argument('--agent', default='reference',
                     help='被测 agent 类型；当前仅支持 reference')
    run.add_argument('--trials', type=int, default=1, help='每个任务重复次数')
    run.add_argument('--only', action='append', default=None, help='只跑指定任务')
    run.add_argument('--out', type=Path, default=Path('outputs/agent'))

    ab = sub.add_parser('abstain', parents=[common],
                        help='运行成对弃权任务集并输出四个指标')
    ab.add_argument('--trials', type=int, default=1)
    ab.add_argument('--only', action='append', default=None,
                    help='只跑指定任务 id 或 pair_id')
    ab.add_argument('--out', type=Path, default=Path('outputs/abstain'))

    args = parser.parse_args(argv)
    return {'list': _cmd_list, 'run': _cmd_run, 'abstain': _cmd_abstain}[args.command](args)


if __name__ == '__main__':
    sys.exit(main())
