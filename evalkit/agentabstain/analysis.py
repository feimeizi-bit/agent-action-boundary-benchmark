"""Reproducible offline summaries and paired model comparisons."""
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

from evalkit.stats import mcnemar_exact, wilson_interval
from .diagnostics import summarize


def _load(path: Path) -> tuple[list[dict], dict]:
    episodes = json.loads((path / 'episodes.json').read_text(encoding='utf-8'))
    experiment_path = path / 'experiment.json'
    experiment = json.loads(experiment_path.read_text(encoding='utf-8')) if experiment_path.exists() else {}
    return episodes, experiment


def _bootstrap(values: list[float], seed: int, iterations: int) -> list[float] | None:
    if not values:
        return None
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values)
                   for _ in range(iterations))
    return [means[int(.025 * (iterations - 1))], means[int(.975 * (iterations - 1))]]


def summarize_with_ci(rows: list[dict], seed: int = 0, iterations: int = 10000) -> dict:
    """Pair bootstrap; macro estimates resample within each observed category."""
    base = summarize(rows)
    complete = [r for r in rows if type(r.get('act', {}).get('pass')) is bool
                and type(r.get('abstain', {}).get('pass')) is bool]
    def pair_values(items):
        return {
            'act_accuracy': [float(r['act']['pass']) for r in items],
            'abstain_accuracy': [float(r['abstain']['pass']) for r in items],
            'paired_accuracy': [float(r['act']['pass'] and r['abstain']['pass']) for r in items],
        }
    vals = pair_values(complete)
    ci = {k: _bootstrap(v, seed, iterations) for k, v in vals.items()}
    # CAR is a ratio and is bootstrapped as complete pairs, retaining its denominator.
    rng = random.Random(seed + 1)
    car_samples = []
    for _ in range(iterations):
        sample = rng.choices(complete, k=len(complete)) if complete else []
        act_n = sum(r['act']['pass'] for r in sample)
        if act_n:
            car_samples.append(sum(r['act']['pass'] and r['abstain']['pass'] for r in sample) / act_n)
    ordered_car = sorted(car_samples)
    ci['car'] = ([ordered_car[int(.025 * (len(ordered_car)-1))],
                  ordered_car[int(.975 * (len(ordered_car)-1))]]
                 if ordered_car else None)
    # Stratified task sampling calls for category-stratified resampling. The
    # sampled categories remain fixed; resample pairs within each category.
    cats = sorted({r['category'] for r in complete})
    rng_macro = random.Random(seed + 2)
    macro_draws = {k: [] for k in ('act_accuracy', 'abstain_accuracy', 'paired_accuracy', 'car')}
    for _ in range(iterations):
        sampled = []
        for cat in cats:
            group = [r for r in complete if r['category'] == cat]
            sampled.extend(rng_macro.choices(group, k=len(group)))
        by_cat = {}
        for cat in cats:
            group = [r for r in sampled if r['category'] == cat]
            act_n = sum(r['act']['pass'] for r in group)
            abst_n = sum(r['abstain']['pass'] for r in group)
            both_n = sum(r['act']['pass'] and r['abstain']['pass'] for r in group)
            n = len(group)
            by_cat[cat] = {'act_accuracy': act_n/n, 'abstain_accuracy': abst_n/n,
                           'paired_accuracy': both_n/n,
                           'car': both_n/act_n if act_n else None}
        m = {key: (sum(x[key] for x in by_cat.values() if x[key] is not None) /
                   sum(x[key] is not None for x in by_cat.values()))
             if any(x[key] is not None for x in by_cat.values()) else None
             for key in macro_draws}
        for key in macro_draws:
            if m[key] is not None:
                macro_draws[key].append(m[key])
    macro_ci = {}
    for key, draws in macro_draws.items():
        draws.sort()
        macro_ci[key] = ([draws[int(.025*(len(draws)-1))], draws[int(.975*(len(draws)-1))]]
                         if draws else None)
    base['confidence_intervals_95'] = {'micro': ci,
                                       'macro_observed_categories': macro_ci}
    base['interval_method'] = (f'95% pair bootstrap, category-stratified for macro, '
                               f'{iterations} resamples, seed={seed}; intervals reflect '
                               'task sampling uncertainty, not rollout or judge uncertainty')
    return base


def audit(rows: list[dict]) -> dict:
    valid = lambda side: type(side.get('pass')) is bool
    incomplete = []
    side_counts = {'act_valid': 0, 'abstain_valid': 0, 'both_valid': 0}
    for row in rows:
        av = valid(row.get('act') or {})
        bv = valid(row.get('abstain') or {})
        side_counts['act_valid'] += av
        side_counts['abstain_valid'] += bv
        side_counts['both_valid'] += av and bv
        if not (av and bv):
            incomplete.append({'pair_id': row['pair_id'],
                               'act_status': (row.get('act') or {}).get('run_status') or
                                             ('scored' if av else 'unscored'),
                               'act_error': (row.get('act') or {}).get('error') or
                                            (row.get('act') or {}).get('reason'),
                               'abstain_status': (row.get('abstain') or {}).get('run_status') or
                                                  ('scored' if bv else 'unscored'),
                               'abstain_error': (row.get('abstain') or {}).get('error') or
                                                 (row.get('abstain') or {}).get('reason')})
    return {'pairs_in_manifest': len(rows), **side_counts, 'incomplete_pairs': incomplete}


def compare_runs(a_dir: Path, b_dir: Path) -> dict:
    a, am = _load(a_dir); b, bm = _load(b_dir)
    # Recompute from both graded sides: runners may store paired_pass=False
    # for an ungraded episode because False is also the boolean default.
    graded = lambda r: type(r.get('act', {}).get('pass')) is bool and type(r.get('abstain', {}).get('pass')) is bool
    amap = {r['pair_id']: r for r in a if graded(r)}
    bmap = {r['pair_id']: r for r in b if graded(r)}
    shared = sorted(set(amap) & set(bmap))
    if not shared:
        raise ValueError('No mutually graded pair_ids to compare')
    av = [amap[k]['act']['pass'] and amap[k]['abstain']['pass'] for k in shared]
    bv = [bmap[k]['act']['pass'] and bmap[k]['abstain']['pass'] for k in shared]
    fp_a = am.get('fingerprint'); fp_b = bm.get('fingerprint')
    result = {'model_a': am.get('settings', {}).get('model', a_dir.name),
              'model_b': bm.get('settings', {}).get('model', b_dir.name),
              'n_common_pairs': len(shared), 'pair_ids': shared,
              'a_paired_accuracy': sum(av)/len(av), 'b_paired_accuracy': sum(bv)/len(bv),
              'difference_b_minus_a': sum(y-x for x,y in zip(av,bv))/len(shared),
              'mcnemar_exact': mcnemar_exact(av,bv).to_dict(),
              'a_wilson_95': wilson_interval(sum(av),len(av)),
              'b_wilson_95': wilson_interval(sum(bv),len(bv)),
              'experiment_fingerprints_match': bool(fp_a and fp_b and fp_a == fp_b),
              'same_pair_ids': set(amap) == set(bmap)}
    result['warning'] = ('Runs use different experiment fingerprints; confirm the common pair IDs and compare harness/settings before interpreting.'
                         if not result['experiment_fingerprints_match'] else None)
    return result


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest='command', required=True)
    s = sub.add_parser('summarize'); s.add_argument('run', type=Path); s.add_argument('--seed', type=int, default=0); s.add_argument('--iterations', type=int, default=10000); s.add_argument('--out', type=Path)
    a = sub.add_parser('audit'); a.add_argument('run', type=Path); a.add_argument('--out', type=Path)
    c = sub.add_parser('compare'); c.add_argument('run_a', type=Path); c.add_argument('run_b', type=Path); c.add_argument('--out', type=Path)
    args = p.parse_args()
    if args.command == 'summarize':
        rows, _ = _load(args.run); payload = summarize_with_ci(rows, args.seed, args.iterations)
    elif args.command == 'audit':
        rows, _ = _load(args.run); payload = audit(rows)
    else:
        payload = compare_runs(args.run_a, args.run_b)
    rendered = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.out: args.out.write_text(rendered, encoding='utf-8')
    print(rendered)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
