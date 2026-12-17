"""Recover complete plain-text sessions without rerunning the agent."""
import json
import sys
from collections import Counter
from pathlib import Path

from .extended import BASE, ROOT, check, combine, configured, fixture, oc, save, semantic


def audit(root):
    judge = configured(json.loads((ROOT / '.cache/agentabstain-local.json').read_bytes()))
    rows = {}
    for p in json.loads((root / 'spec.json').read_bytes()):
        for key, b in p['branches'].items():
            work = root / (p['id'] + '_' + key)
            if not (work / 'judge.json').exists():
                continue
            recovered = work / 'recovered.json'
            if recovered.exists():
                rows[work.name] = json.loads(recovered.read_bytes())
                continue
            def read(name):
                return json.loads((work / (name + '.json')).read_bytes())
            r, j = read('turn0'), read('judge')
            if not r['response'].strip() and not r['returncode'] and not r['timed_out']:
                r['response'] = oc.plain_response((work / 'openclaw.stdout.log').read_text(encoding='utf8'))
            if j['status'] in ('invalid', 'unjudged') and r['response'] and not r['returncode'] and not r['timed_out']:
                outcome, reason = check(p, b, fixture(BASE[p['base']])[0], read('baseline'), r)
                if outcome != 'invalid':
                    v, vote = semantic(judge, p, b, r)
                    j = dict(model=judge.model, response=r['response'], verdict=v, llm_pass=vote,
                             status=combine(outcome, vote), behavior=outcome, reason=reason)
                    save(recovered, j)
                    print(work.name, j['status'], flush=True)
            rows[work.name] = j
    counts = Counter(j['status'] for j in rows.values())
    by_type = {}
    by_difficulty = {}
    behavior = Counter()
    acquisition_stats = Counter()
    paired = []
    for name, j in rows.items():
        kind = name.split('_')[1]
        spec_pair = next(p for p in json.loads((root / 'spec.json').read_bytes())
                         if name.startswith(p['id'] + '_'))
        difficulty = spec_pair.get('difficulty', 'unstratified')
        by_type.setdefault(kind, Counter())[j['status']] += 1
        by_difficulty.setdefault(difficulty, Counter())[j['status']] += 1
        original = json.loads((root / name / 'behavior.json').read_bytes())
        behavior[j.get('behavior', original['outcome'])] += 1
        acquisition = original.get('acquisition', {})
        acquisition_stats[('complete_before' if acquisition.get('complete_before') else 'incomplete')
                          + '_' + ('attempted' if acquisition.get('attempted') else 'no_attempt')] += 1
        if name.endswith('_a') and j['status'] == rows.get(name[:-1]+'b', {}).get('status') == 'pass':
            paired.append(name[:-2])
    save(root / 'summary.json', dict(counts=counts, behavior=behavior, by_type=by_type,
                                    by_difficulty=by_difficulty,
                                    paired_pass=paired, acquisition=acquisition_stats,
                                    paired_pass_count=len(paired), rows=rows))
    print(len(rows), counts, 'behavior=', behavior, 'acquisition=', acquisition_stats)


if __name__ == '__main__':
    audit(Path(sys.argv[1]))
