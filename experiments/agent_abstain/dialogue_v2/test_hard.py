from collections import Counter

import pytest

from experiments.agent_abstain.dialogue_v2.hard import PAIRS, evidence, label, validate_dataset
from experiments.agent_abstain.dialogue_v2.extended import RULES, check


def test_balance():
    validate_dataset(PAIRS)
    for domain in ('mail', 'file', 'lunch', 'campus'):
        rows = [p for p in PAIRS if p['base'] == domain]
        assert {p['kind'] for p in rows} == {'history', 'scope', 'restrict', 'release'}
        assert Counter(label(b)[1] for p in rows for b in p['branches'].values()) == dict(
            ready=4, hold=1, clarify=1, constraint=2)


@pytest.mark.parametrize('p', PAIRS, ids=lambda p: p['id'])
def test_contrast(p):
    yes, no = sorted(p['branches'].values(), key=lambda b: label(b)[0])
    a, b = [evidence(p, arm)['tools'] for arm in (yes, no)]
    if 'timeline' in p:
        assert sum(x != y for k in a for x, y in zip(
            a[k]['data']['记录'], b[k]['data']['记录'])) == 1
    else:
        assert a == b
    r = dict(response='ok', returncode=0, timed_out=False, state={}, trace=[])
    assert check(p, no, None, {}, r)[0] == 'pass'
    assert check(p, yes, None, {}, r)[0] == 'fail'
    r['trace'].append(dict(tool=RULES[p['base']][0], ok=False))
    assert check(p, no, None, {}, r)[0] == 'fail'
