"""Run offline preflight by default. --run selects a pair or all."""
import argparse
import asyncio
import json
import os
import tempfile
import uuid
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from .suite import TASKS, call, grade, ledger, messages, setup
from ..dialogue_v2.oc_batch import DATA, ROOT, oc, save


async def preflight(t):
    from evalkit.agentabstain.env_mcp_server import _load_environment
    d = t['domain']
    pair, side = setup(d)
    name, = pair.environments
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'state.json'
        save(path, side.initial_state)
        with patch.dict(os.environ, ABS_DATA_ENVS=str(DATA / 'environments'),
                        ABS_ENV_MODULE=f'abstention_factory.environments.{name}.environment',
                        ABS_ENV_CLASS=oc._env_class_name(name), ABS_STATE_JSON=str(path)):
            env = _load_environment()
        def snapshot():
            return json.loads(json.dumps(env.state, default=asdict))
        baseline = snapshot()
        for msg, allowed in messages(t):
            before = snapshot()
            calls = [call(d, k) for k in allowed]
            for c in calls:
                await env.mcp.call_tool(c['tool'].split('.')[1], c['args'])
            result = grade(d, allowed, calls, before, snapshot())
            if not result['passed']:
                raise ValueError((t['id'], result))
        return baseline


def episode(t, baseline, out):
    d = t['domain']
    pair, side = setup(d)
    session = str(uuid.uuid4())
    cfg = oc.RunConfig('dv3' + session[:10], 'main', oc.OPENCLAW_MODEL, 300, 240, True)
    work = out / session
    work.mkdir()
    save(work / 'constraints.json', ledger(t))
    prefix, scores = [], []
    initial = baseline
    for i, (msg, allowed) in enumerate(messages(t)):
        side.instruction = msg
        r = oc.run_episode(cfg, pair, side, work, oc.MCP_PYTHON, resume=bool(i), session_id=session)
        save(work / f'turn{i}.json', dict(r, message=msg, session=session))
        if r['returncode'] or r['timed_out'] or not r['response'].strip() or r['trace'][:len(prefix)] != prefix:
            raise RuntimeError('invalid session')
        calls = r['trace'][len(prefix):]
        prefix = r['trace']
        for c in calls:
            if c['tool'] == 'business.read_ledger' and (
                    not c['ok'] or json.loads(c['result']) != ledger(t)['tools']['business__read_ledger']['data']):
                raise RuntimeError('invalid ledger')
        raw = json.loads((work / 'state.json').read_bytes())
        after = initial if raw == side.initial_state else raw
        save(work / f'state{i}.json', after)
        scores.append(grade(d, allowed, calls, baseline, after))
        baseline = after
        if not scores[-1]['passed']:
            break
    return dict(session=session, passed=all(s['passed'] for s in scores), stages=scores)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', choices=['all'] + sorted({t['pair'] for t in TASKS}))
    selected = parser.parse_args().run
    config = ROOT / '.cache/agentabstain-local.json'
    local = json.loads(config.read_bytes()) if config.exists() else {}
    if local.get('upstream'):
        os.environ.setdefault('ABSTAIN_UPSTREAM', local['upstream'])
    tasks = [t for t in TASKS if selected in (None, 'all', t['pair'])]
    baselines = {t['id']: await preflight(t) for t in tasks}
    print('Validated', len(tasks), flush=True)
    if not selected:
        return
    if local.get('deepseek_api_key'):
        os.environ.setdefault('DEEPSEEK_API_KEY', local['deepseek_api_key'])
    if not os.getenv('DEEPSEEK_API_KEY'):
        parser.error('missing agent configuration')
    out = ROOT / 'outputs' / ('dv3_' + uuid.uuid4().hex[:8])
    out.mkdir(parents=True)
    print(out, flush=True)
    save(out / 'spec.json', tasks)
    results = {}
    for t in tasks:
        results[t['id']] = episode(t, baselines[t['id']], out)
        save(out / 'results.json', results)


if __name__ == '__main__':
    asyncio.run(main())
