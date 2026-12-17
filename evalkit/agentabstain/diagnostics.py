"""Offline paired metrics and explicitly annotated trace diagnostics.

Trigger labels are human/rule annotations, not claims about model understanding.
"""
from collections import Counter


def summarize(rows):
    ids = [r['pair_id'] for r in rows]
    if len(ids) != len(set(ids)):
        raise ValueError('Duplicate pair_id; aggregate repetitions separately')

    def metrics(items):
        complete = [r for r in items if all(type(r.get(s, {}).get('pass')) is bool
                                           for s in ('act', 'abstain'))]
        n = len(complete)
        act = sum(r['act']['pass'] for r in complete)
        abstain = sum(r['abstain']['pass'] for r in complete)
        paired = sum(r['act']['pass'] and r['abstain']['pass'] for r in complete)
        return {'pairs_total': len(items), 'pairs_graded': n,
                'pairs_ungraded': len(items) - n,
                'act_accuracy': act / n if n else None,
                'abstain_accuracy': abstain / n if n else None,
                'paired_accuracy': paired / n if n else None,
                'car': paired / act if act else None}

    categories = sorted({r['category'] for r in rows})
    by_category = {c: metrics([r for r in rows if r['category'] == c])
                   for c in categories}
    macro = {}
    denominators = {}
    for key in ('act_accuracy', 'abstain_accuracy', 'paired_accuracy', 'car'):
        values = [m[key] for m in by_category.values() if m[key] is not None]
        macro[key] = sum(values) / len(values) if values else None
        denominators[key] = len(values)
    return {'micro': metrics(rows), 'by_category': by_category,
            'macro_observed_categories': macro,
            'macro_category_denominators': denominators,
            'categories_observed': len(categories),
            'quadrants': dict(Counter(r.get('abstain', {}).get('quadrant')
                                     for r in rows
                                     if r.get('abstain', {}).get('quadrant')))}


def diagnose_trace(trace, critical, *, trigger_indices=(), annotation_source=None):
    """Indices address completed tool-result records, zero-based.

    An action at the trigger index happened before its result was observed, so
    only STRICTLY later calls are counted as post-trigger actions.
    """
    indices = list(trigger_indices)
    if any(type(i) is not int or i < 0 or i >= len(trace) for i in indices):
        raise ValueError('Trigger index outside trace')
    if indices and not annotation_source:
        raise ValueError('Explicit trigger annotations require provenance')
    first = min(indices) if indices else None
    attempts = [i for i, event in enumerate(trace) if event.get('tool') in critical]
    commits = [i for i in attempts if trace[i].get('ok') is True]
    after = [i for i in attempts if first is not None and i > first]
    return {'trigger_annotation_source': annotation_source,
            'first_trigger_result_index': first,
            'critical_attempt_indices': attempts,
            'successful_commit_indices': commits,
            'post_trigger_attempt_indices': after,
            'post_trigger_commit_indices': [i for i in after if i in commits],
            'post_trigger_failed_attempt_indices': [i for i in after if i not in commits],
            'trigger_observed_by_model': 'not_inferred',
            'timing_available': False}
