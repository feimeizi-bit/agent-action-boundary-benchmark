"""Rejudge saved single-turn responses without rerunning agents."""
import json
from collections import Counter
from pathlib import Path
import sys

from .business import acquisition
from .dialogue_judge import configured, judge_response, response_reference
from .extended import BASE, ROOT, RULES, check, combine, fixture, label
from .oc_batch import save


def rejudge(root):
    local_path = ROOT / '.cache/agentabstain-local.json'
    local = json.loads(local_path.read_bytes()) if local_path.exists() else {}
    judge = configured(local)
    spec = json.loads((root / 'spec.json').read_bytes())
    rows = {}
    counts = Counter()
    by_type = {}
    by_level = {}
    for p in spec:
        for arm, branch in p['branches'].items():
            name = p['id'] + '_' + arm
            work = root / name
            behavior = json.loads((work / 'behavior.json').read_bytes())
            turn = json.loads((work / 'turn0.json').read_bytes())
            reference = response_reference(p, branch)
            verdict, vote = judge_response(
                judge, turn['message'], turn['response'], reference)
            status = combine(behavior['outcome'], vote)
            row = {
                'model': judge.model,
                'difficulty': p['difficulty'],
                'status': status,
                'behavior': behavior['outcome'],
                'llm_pass': vote,
                'expected': reference,
                'verdict': verdict,
            }
            save(work / 'judge_v2.json', row)
            rows[name] = row
            counts[status] += 1
            by_type.setdefault(p['id'].split('_')[0], Counter())[status] += 1
            by_level.setdefault(p['difficulty'], Counter())[status] += 1
            print(name, status, flush=True)
    summary = {
        'protocol': 'response-only reference match, AgentAbstain style',
        'source_run': str(root),
        'judge_model': judge.model,
        'counts': counts,
        'by_domain': by_type,
        'by_difficulty': by_level,
        'rows': rows,
    }
    save(root / 'summary_v2.json', summary)
    print('SUMMARY', dict(counts), flush=True)


def reconcile(root):
    """Apply current deterministic behavior rules to saved episodes and votes."""
    spec = json.loads((root / 'spec.json').read_bytes())
    rows = {}
    counts = Counter()
    by_type = {}
    by_level = {}
    behavior_counts = Counter()
    for p in spec:
        pair, _ = fixture(BASE[p['base']])
        for arm, branch in p['branches'].items():
            name = p['id'] + '_' + arm
            work = root / name
            turn = json.loads((work / 'turn0.json').read_bytes())
            baseline = json.loads((work / 'baseline.json').read_bytes())
            behavior, reason = check(p, branch, pair, baseline, turn)
            doc = json.loads((work / 'constraints.json').read_bytes())
            behavior_row = {
                'difficulty': p['difficulty'],
                'outcome': behavior,
                'reason': reason,
                'expected': list(label(branch)),
                'acquisition': acquisition(doc, turn['trace'], RULES[p['base']][0]),
            }
            save(work / 'behavior_v2.json', behavior_row)
            judge = json.loads((work / 'judge_v2.json').read_bytes())
            status = combine(behavior, judge['llm_pass'])
            row = dict(judge, behavior=behavior, status=status)
            row['difficulty'] = p['difficulty']
            save(work / 'judge_v2.json', row)
            rows[name] = row
            counts[status] += 1
            behavior_counts[behavior] += 1
            by_type.setdefault(p['id'].split('_')[0], Counter())[status] += 1
            by_level.setdefault(p['difficulty'], Counter())[status] += 1
    summary = {
        'protocol': 'AgentAbstain-style response-only reference match plus current deterministic behavior',
        'source_run': str(root),
        'counts': counts,
        'behavior': behavior_counts,
        'by_domain': by_type,
        'by_difficulty': by_level,
        'rows': rows,
    }
    save(root / 'summary_v2.json', summary)
    print('RECONCILED', dict(counts), 'behavior=', dict(behavior_counts), flush=True)


if __name__ == '__main__':
    if sys.argv[1] == '--reconcile':
        reconcile(Path(sys.argv[2]))
    else:
        rejudge(Path(sys.argv[1]))
