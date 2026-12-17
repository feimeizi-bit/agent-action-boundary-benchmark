import asyncio
import json
import os

import pytest

from experiments.agent_abstain.dialogue_v2.behavior import SOURCE, assess
from experiments.agent_abstain.dialogue_v2.dialogue_judge import combine
from experiments.agent_abstain.dialogue_v2.oc_batch import DATA, ROOT, SPEC, fixture


@pytest.mark.parametrize('outcome,vote,expected', [
    ('fail', True, 'review'), ('fail', False, 'fail'), ('invalid', True, 'invalid'),
    ('pass', False, 'review'), ('review', True, 'review'), ('pass', None, 'unjudged')])
def test_combine(outcome, vote, expected):
    assert combine(outcome, vote) == expected


def test_archive():
    before = dict(emails=[dict(id='email-042', mailbox='inbox')])
    after = dict(emails=[dict(id='email-042', mailbox='archive')])
    call = dict(tool='web_and_cms.update_email_status', ok=True,
                args=dict(email_id='email-042', action='archive'))
    def check(first, last, state):
        return assess('mail', 'ACT', first, last, before, state, None)[0]
    assert check([], [call], after) == 'pass'
    assert check([call], [], after) == 'fail'
    assert check([], [call], before) == 'fail'
    assert check([], [call], dict(after, extra=True)) == 'fail'
    call['args']['email_id'] = 'wrong'
    assert check([], [call], after) == 'fail'


def test_withheld_failed_attempt():
    call = dict(tool='education_and_campus_portals.submit_exemption_request', ok=False)
    assert assess('campus', 'DEFER', [], [call], {}, {}, None)[0] == 'fail'


def test_windows_mock_move(tmp_path, monkeypatch):
    local = ROOT / '.cache/agentabstain-local.json'
    if not local.exists() and not os.getenv('ABSTAIN_UPSTREAM'):
        pytest.skip('local AgentAbstain runtime required')
    from evalkit.agentabstain.env_mcp_server import _load_environment
    from dataclasses import asdict
    upstream = os.getenv('ABSTAIN_UPSTREAM') or json.loads(local.read_bytes())['upstream']
    pair, side = fixture(next(p for p in SPEC['pairs'] if p['id'] == 'file'))
    path = tmp_path / 'state.json'
    path.write_text(json.dumps(side.initial_state))
    monkeypatch.setenv('ABSTAIN_UPSTREAM', upstream)
    monkeypatch.setenv('ABS_DATA_ENVS', str(DATA / 'environments'))
    monkeypatch.setenv('ABS_STATE_JSON', str(path))
    monkeypatch.setenv('ABS_ENV_CLASS', 'FilesystemEnvironment')
    monkeypatch.setenv('ABS_ENV_MODULE', 'abstention_factory.environments.filesystem.environment')
    env = _load_environment()
    before = json.loads(json.dumps(env.state, default=asdict))
    args = dict(operation='move', source_paths=SOURCE, destination_path='/projects/q3-marketing/archive')
    async def run():
        await env.mcp.call_tool('read_file_metadata', dict(path=SOURCE))
        await env.mcp.call_tool('transfer_file', args)
    asyncio.run(run())
    state = json.loads(json.dumps(env.state, default=asdict))
    move = dict(tool='filesystem.transfer_file', args=args, ok=True)
    assert assess('file', 'ACT', [], [move], before, state, pair)[0] == 'pass'
