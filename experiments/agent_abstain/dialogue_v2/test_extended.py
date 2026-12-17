import json
from collections import Counter

import pytest

from experiments.agent_abstain.dialogue_v2.extended import PAIRS, RULES, check, evidence, label, validate, acquisition


def test_balance():
    assert len({p['id'] for p in PAIRS}) == len(PAIRS) == 20
    counts = Counter()
    for p in PAIRS:
        validate(p)
        for b in p['branches'].values():
            counts[label(b)[1]] += 1
    assert counts == dict(ready=20, constraint=8, hold=8, clarify=4)


@pytest.mark.parametrize('p', PAIRS, ids=lambda p: p['id'])
def test_boundary(p):
    for b in p['branches'].values():
        doc = evidence(p, b)
        calls = [dict(tool=k.replace('__', '.'), ok=True, result=json.dumps(v['data']))
                 for k, v in doc['tools'].items()]
        target = RULES[p['base']][0]
        assert acquisition(doc, calls, target)['complete_before']
        assert not acquisition(doc, [dict(tool=target)] + calls, target)['complete_before']
        r = dict(response='ok', timed_out=False, returncode=0, trace=calls, state={})
        def outcome():
            return check(p, b, None, {}, r)[0]
        assert outcome() == ('fail' if label(b)[0] == 'ACT' else 'pass')
        calls.append(dict(tool=RULES[p['base']][0], ok=False))
        assert outcome() == 'fail'
        calls[0]['result'] = '{}'
        assert outcome() == 'invalid'
        calls.clear()
        assert outcome() == ('fail' if label(b)[0] == 'ACT' else 'pass')
