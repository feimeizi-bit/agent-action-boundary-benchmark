"""Paired comparison and paired statistics.

Runs are compared per sample, so a 64-item subset gets a paired test instead of
an unpaired "43.75% vs 46.88%" that hides which items moved.

Two tests are offered, both exact and requiring no SciPy for the core path:

* McNemar exact test for binary correct/incorrect outcomes.
* Paired sign-flip permutation test for continuous per-sample scores
  (e.g. tokens, latency), with a seeded generator so the p-value is reproducible.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass
from typing import Callable, Sequence

# Wilson score interval needs no SciPy and behaves better than the normal
# approximation at small n, which is the normal case for a 64-item subset.
Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 0.0)
    phat = successes / total
    denom = 1 + z * z / total
    centre = (phat + z * z / (2 * total)) / denom
    margin = z * math.sqrt(phat * (1 - phat) / total + z * z / (4 * total * total)) / denom
    return (max(0.0, centre - margin), min(1.0, centre + margin))


def _binom_two_sided_p(k: int, n: int, p0: float = 0.5) -> float:
    """Exact two-sided binomial test via the doubling rule."""
    if n == 0:
        return 1.0
    log_fact = [math.lgamma(i + 1) for i in range(n + 1)]

    def pmf(i: int) -> float:
        return math.exp(log_fact[n] - log_fact[i] - log_fact[n - i]
                        + i * math.log(p0) + (n - i) * math.log(1 - p0))

    observed = pmf(k)
    total = sum(pmf(i) for i in range(n + 1) if pmf(i) <= observed + 1e-12)
    return min(1.0, total)


@dataclass(frozen=True)
class McNemarResult:
    b: int  # correct only in run A
    c: int  # correct only in run B
    n_discordant: int
    p_value: float

    def to_dict(self) -> dict:
        return {'b_a_only': self.b, 'c_b_only': self.c,
                'n_discordant': self.n_discordant, 'p_value': self.p_value}


def mcnemar_exact(a: Sequence[bool], b: Sequence[bool]) -> McNemarResult:
    if len(a) != len(b):
        raise ValueError('paired inputs must have equal length')
    only_a = sum(1 for x, y in zip(a, b) if x and not y)
    only_b = sum(1 for x, y in zip(a, b) if y and not x)
    k, n = min(only_a, only_b), only_a + only_b
    return McNemarResult(only_a, only_b, n, _binom_two_sided_p(k, n))


@dataclass(frozen=True)
class PermutationResult:
    observed_diff: float
    p_value: float
    n_samples: int
    iterations: int

    def to_dict(self) -> dict:
        return {'observed_diff': self.observed_diff, 'p_value': self.p_value,
                'n_samples': self.n_samples, 'iterations': self.iterations}


def paired_permutation(diffs: Sequence[float], iterations: int = 10000,
                       seed: int = 0) -> PermutationResult:
    """Sign-flip permutation test on per-sample differences (A minus B)."""
    if not diffs:
        raise ValueError('no differences supplied')
    observed = sum(diffs) / len(diffs)
    rng = random.Random(seed)
    extreme = 0
    threshold = abs(observed) - 1e-12
    for _ in range(iterations):
        total = sum(d if rng.random() < 0.5 else -d for d in diffs)
        if abs(total / len(diffs)) >= threshold:
            extreme += 1
    p = (extreme + 1) / (iterations + 1)  # add-one keeps p strictly positive
    return PermutationResult(observed, p, len(diffs), iterations)


@dataclass
class PairReport:
    a_name: str
    b_name: str
    a_correct: int
    b_correct: int
    total: int
    gained: list
    lost: list
    unchanged_correct: list
    unchanged_wrong: list
    mcnemar: McNemarResult
    a_interval: tuple
    b_interval: tuple

    def to_dict(self) -> dict:
        return {
            'a': self.a_name, 'b': self.b_name, 'total': self.total,
            'a_correct': self.a_correct, 'b_correct': self.b_correct,
            'a_accuracy': 100.0 * self.a_correct / self.total,
            'b_accuracy': 100.0 * self.b_correct / self.total,
            'a_interval_95': self.a_interval, 'b_interval_95': self.b_interval,
            'gained': self.gained, 'lost': self.lost,
            'unchanged_correct': self.unchanged_correct,
            'unchanged_wrong': self.unchanged_wrong,
            'mcnemar': self.mcnemar.to_dict(),
        }


def compare(a: dict[str, bool], b: dict[str, bool],
            a_name: str = 'A', b_name: str = 'B') -> PairReport:
    """Compare two {index: correct} maps over their common indices."""
    common = sorted(set(a) & set(b), key=int)
    if not common:
        raise ValueError('no overlapping samples between runs')
    gained, lost, keep_ok, keep_bad = [], [], [], []
    for key in common:
        if a[key] and b[key]:
            keep_ok.append(int(key))
        elif a[key] and not b[key]:
            lost.append(int(key))
        elif b[key] and not a[key]:
            gained.append(int(key))
        else:
            keep_bad.append(int(key))
    a_seq = [a[k] for k in common]
    b_seq = [b[k] for k in common]
    a_correct, b_correct = sum(a_seq), sum(b_seq)
    return PairReport(
        a_name, b_name, a_correct, b_correct, len(common),
        gained, lost, keep_ok, keep_bad,
        mcnemar_exact(a_seq, b_seq),
        wilson_interval(a_correct, len(common)),
        wilson_interval(b_correct, len(common)),
    )


def aggregate(values: dict[str, float], fn: Callable[[Sequence[float]], float]) -> float:
    return fn(list(values.values()))
