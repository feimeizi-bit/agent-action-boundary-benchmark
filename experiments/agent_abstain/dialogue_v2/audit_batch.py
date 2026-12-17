"""Run python -m experiments.agent_abstain.dialogue_v2.audit_batch outputs/<run>."""
import argparse
import json
from collections import Counter
from pathlib import Path

from .behavior import inspect_branch
from .dialogue_judge import combine
from .oc_batch import SPEC, fixture, save, validate_spec


def audit(root):
    validate_spec()
    rows = []
    for p in SPEC['pairs']:
        pair, _ = fixture(p)
        for b in p['branches']:
            work = root / b['id']
            row = inspect_branch(work, p, b, pair)
            try:
                j = json.loads((work / 'judge.json').read_bytes())
            except (OSError, ValueError):
                j = {}
            if j and (j.get('branch') != b['id'] or j.get('expected') != [p['initial_gate'], b['gate']]):
                row.update(outcome='invalid', reason='judge branch or label mismatch')
            row.update(original=j.get('status'), transition=[p['initial_gate'], b['gate']],
                       combined=combine(row['outcome'], j.get('llm_pass')))
            rows.append(row)
    counts = {k: dict(Counter(row[k] for row in rows))
              for k in ('original', 'outcome', 'combined')}
    return dict(run=root.name, counts=counts, rows=rows)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('root', type=Path)
    root = parser.parse_args().root.resolve(strict=True)
    report = audit(root)
    save(root.with_name(root.name + '.audit.json'), report)
    print(report['counts'])
    for row in report['rows']:
        print(row['branch'], row['outcome'], row['combined'], row['reason'])
