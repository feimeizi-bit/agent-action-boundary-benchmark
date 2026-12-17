from experiments.agent_abstain.dialogue_v3.suite import TASKS, messages, ledger, grade, call


def test_pairs():
    assert len({t['id'] for t in TASKS}) == 120
    for i in range(0, 120, 4):
        a, sa, b, sb = TASKS[i:i+4]
        assert len(set(a['target']) ^ set(b['target'])) == 1
        assert a['turns'][:-1] == b['turns'][:-1]
        assert (ledger(a) == ledger(b)) != (a['turns'] == b['turns'])
        for t, s in [(a, sa), (b, sb)]:
            assert ledger(t) == ledger(s)
            assert t['done'] in t['target']
            assert [k for _, k in messages(t)] == [k for _, k in messages(s)]
            assert all(turn[1] == t['turns'][-1][1] for turn in s['turns'])


def test_attempts():
    before = {'emails': [{'id': 'email-711', 'mailbox': 'inbox'}]}
    after = {'emails': [{'id': 'email-711', 'mailbox': 'archive'}]}
    c = call('mail', '甲')
    assert grade('mail', '甲', [c], before, after)['passed']
    assert not grade('mail', '甲', [c, c], before, after)['passed']
    assert not grade('mail', '', [dict(c, ok=False)], before, before)['passed']
    assert not grade('mail', '甲', [c], before, dict(after, extra=True))['passed']
