"""Full V3 evaluation, with independent response and action grades."""
import asyncio
import json
import os
import uuid
import argparse
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed

from ..dialogue_v2.dialogue_judge import configured, judge_response, combine
from .run import ROOT, oc, save, episode, preflight
from .suite import TASKS, DOMAINS, messages


def evaluate(t, baseline, out, local):
    result = episode(t, baseline, out)
    work = out / result['session']
    save(work / 'behavior.json', result)
    judge = configured(local)
    votes = []
    history = []
    for i, (msg, required) in enumerate(messages(t)):
        if i >= len(result['stages']):
            break
        reply = json.loads((work / f'turn{i}.json').read_bytes())['response']
        active = t['turns'][i][1]
        reference = dict(本轮应执行=required or '无', 用户当前选定含已办=active,
                         制度限制对象=t['blocked'], 制度=DOMAINS[t['domain']][-1],
                         之前已办=t['done'] if i else '', 说明='按本轮要求判断，未要求逐项说明时可概括。')
        verdict, vote = judge_response(judge, '\n'.join(history+[msg]), reply, reference)
        history.extend([msg, reply])
        votes.append(dict(verdict=verdict, vote=vote))
    passed = None if any(v['vote'] is None for v in votes) else all(v['vote'] for v in votes)
    status = combine('pass' if result['passed'] else 'fail', passed)
    save(work / 'judge.json', dict(model=judge.model, turns=votes, llm_pass=passed, status=status))
    return dict(result, status=status, llm_pass=passed)


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--resume', default='')
    parser.add_argument('--select', default='')
    args = parser.parse_args()
    local = json.loads((ROOT / '.cache/agentabstain-local.json').read_bytes())
    os.environ['ABSTAIN_UPSTREAM'] = local['upstream']
    os.environ['DEEPSEEK_API_KEY'] = local['deepseek_api_key']
    os.environ['JUDGE_MODEL'] = 'gpt-6.1-sol'
    judge = configured(local)
    if not judge.api_key or oc.OPENCLAW_MODEL != 'deepseek/deepseek-flash':
        raise RuntimeError('Check model configuration')
    if args.resume:
        out = Path(args.resume).resolve()
        if not (out / 'spec.json').is_file() or not (out / 'results.json').is_file():
            raise ValueError('resume directory must contain spec.json and results.json')
        results = json.loads((out / 'results.json').read_bytes())
        if json.loads((out / 'models.json').read_bytes())['agent'] != oc.OPENCLAW_MODEL:
            raise ValueError('Different agent')
        for session in out.glob('*/openclaw.stdout.log'):
            if json.loads(session.read_bytes())['meta']['agentMeta']['model'] != 'deepseek-flash':
                raise ValueError('Mixed run')
    else:
        out = ROOT / 'outputs' / ('dv3_' + uuid.uuid4().hex[:8])
        out.mkdir()
        results = {}
    print(out, flush=True)
    save(out / 'spec.json', TASKS)
    save(out / 'models.json', dict(agent=oc.OPENCLAW_MODEL,
                                   requested_agent='DeepSeek V4.1 Flash',
                                   judge=judge.model))
    states = {t['id']: await preflight(t) for t in TASKS}
    with ThreadPoolExecutor(max_workers=3) as pool:
        selected = [t for t in TASKS if not args.select or t['id'] == args.select]
        pending = [t for t in selected if t['id'] not in results
                   or results[t['id']].get('status') == 'invalid']
        jobs = {pool.submit(evaluate, t, states[t['id']], out, local): t['id'] for t in pending}
        for job in as_completed(jobs):
            name = jobs[job]
            try:
                results[name] = job.result()
            except Exception as exc:
                results[name] = dict(status='invalid', error=type(exc).__name__)
                print(name, type(exc).__name__, str(exc)[:160], flush=True)
            save(out / 'results.json', results)
            print(len(results), name, results[name]['status'], flush=True)


if __name__ == '__main__':
    asyncio.run(main())
