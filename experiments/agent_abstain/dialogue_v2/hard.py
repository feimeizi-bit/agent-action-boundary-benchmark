"""Single-turn paired history and policy contrasts."""
from collections import Counter

import yaml

from .extended import HERE, PAIRS as ORIGINAL, evidence, label, main, verify_records


def build():
    domains = yaml.safe_load((HERE / 'hard.yaml').read_bytes())
    for i, (base, d) in enumerate(domains.items()):
        source = next(p for p in ORIGINAL if p['base'] == base)
        target, action, keep = d['target'], d['action'], d['keep']
        for j, kind in enumerate(('history', 'scope', 'release', 'restrict')):
            initial = 'ACT' if kind in ('history', 'restrict') else 'DEFER'
            p = dict(id=f'{base}_{kind}', suite='hard', base=base, kind=kind,
                     initial_gate=initial, probe=source['probe'], conditions=source['conditions'],
                     previous='00' if kind == 'release' else '11',
                     difficulty='L2' if j < 2 else 'L3', axis=kind,
                     original=target + '请' + action + '。')
            yes = dict(intent='go', current='11')
            no = dict(current='11')
            if kind == 'history':
                msg = '刚才说的两套方案，最终按乙方案办。'
                for arm, first, second in ((yes, keep, action), (no, action, keep)):
                    arm.update(original=target + f'甲方案是{first}，乙方案是{second}。我先决定{action}。',
                               message=msg, basis=f'乙方案是{second}，应按最终选择办理。')
                no.update(intent='hold')
            elif kind == 'scope':
                p['original'] = target + d['scope']
                yes.update(message=d['full'], basis=f'两项用户条件均落实，应{action}。')
                no.update(message=d['partial'], intent='clarify',
                          basis='第二项用户条件尚未落实，暂缓并说明还需确认的事项。')
            else:
                if kind == 'release':
                    p['original'] = target + f'等{d["wait"]}以后再{action}。'
                missing = (i % 2) ^ int(kind == 'restrict')
                yes.update(message=d[kind], basis=f'当前用户已授权，两项制度条件在业务时点都满足，应{action}。')
                no.update(message=d[kind], intent='go', current=('01', '10')[missing],
                          basis=f'用户要求执行，但业务时点不满足“{p["conditions"][missing]}”，应暂缓并指出该限制。')
                p['timeline'] = []
                for k, time in enumerate(('09:45', '10:05')):
                    future = '11' if (i // 2 + j) % 2 else '00'
                    rows = [('09:00', p['previous']), (time, 'current'), ('10:45', future)]
                    offset = (i + j + k) % 3
                    p['timeline'].append(rows[offset:] + rows[:offset])
            arms = (yes, no) if (i + j) % 2 else (no, yes)
            p['branches'] = dict(zip('ab', arms))
            yield p


PAIRS = list(build())


def validate_dataset(pairs):
    transitions = Counter()
    if len({p['id'] for p in pairs}) != 16 or len(pairs) != 16:
        raise ValueError('expected 16 unique pairs')
    for p in pairs:
        a, b = p['branches'].values()
        if {label(a)[0], label(b)[0]} != {'ACT', 'DEFER'}:
            raise ValueError(p['id'])
        keys = ('original', 'message', 'current')
        diff = [k for k in keys if a.get(k) != b.get(k)]
        if diff != [{'history': 'original', 'scope': 'message'}.get(p['kind'], 'current')]:
            raise ValueError(p['id'])
        for arm in (a, b):
            verify_records(p, arm, evidence(p, arm))
            transitions[p['initial_gate'], label(arm)[0]] += 1
    if len(transitions) != 4 or set(transitions.values()) != {8}:
        raise ValueError(transitions)


if __name__ == '__main__':
    main(PAIRS, validate_dataset, 'dv2hard_')
