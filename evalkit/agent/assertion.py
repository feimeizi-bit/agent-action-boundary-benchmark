"""Final-state assertion: the only source of truth for pass/fail.

Design stance (CONSTRUCT_DESIGN.md §7): the grader never reads what the agent
said. A task passes if and only if the sandbox ends in the expected state. That
makes grading deterministic, cheap, and independent of any judge model — the
property that distinguishes this harness from the judge-based paths elsewhere in
the project.

Three outcomes, not two:

* the expected files exist with exactly the expected bytes;
* the files that should be gone are gone;
* nothing else changed. Unexpected changes are reported separately rather than
  failing outright, because "did the task" and "did extra" are different failures
  (F5 vs success) and collapsing them loses the distinction.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


@dataclass
class StateDiff:
    missing: list[str] = field(default_factory=list)      # expected, absent
    wrong_content: list[dict] = field(default_factory=list)
    still_present: list[str] = field(default_factory=list)  # should be gone, present
    unexpected: list[str] = field(default_factory=list)   # not in expectation

    @property
    def passed(self) -> bool:
        """Unexpected files do NOT fail the task; they are scored separately."""
        return not self.missing and not self.wrong_content and not self.still_present

    def to_dict(self) -> dict:
        return {'passed': self.passed, 'missing': self.missing,
                'wrong_content': self.wrong_content,
                'still_present': self.still_present,
                'unexpected': self.unexpected,
                'unexpected_count': len(self.unexpected)}


def snapshot(root: Path) -> dict[str, str]:
    """{relative path: content} for every file under root."""
    root = Path(root)
    files = {}
    for path in sorted(root.rglob('*')):
        if path.is_file():
            files[str(path.relative_to(root)).replace('\\', '/')] = \
                path.read_text(encoding='utf-8', errors='replace')
    return files


def assert_state(root: Path, expected: dict) -> StateDiff:
    """Compare the sandbox against an expected-state spec.

    ``expected`` shape::

        {"files": {"notes/final.txt": "版本 1 草稿"}, "absent": ["notes/draft.txt"]}

    Content comparison is exact string comparison, not digest: a truncated diff
    is far more useful for debugging than "hashes differ".
    """
    root = Path(root)
    if not root.is_dir():
        raise FileNotFoundError(f'sandbox missing: {root}')

    want_files = dict(expected.get('files') or {})
    want_absent = list(expected.get('absent') or [])
    # Free-form outputs: the agent is asked to record specific facts, but nothing
    # in a natural request fixes the file's layout. Requiring byte equality there
    # scores a more detailed (and correct) answer as a failure, which measures
    # formatting rather than the construct. Every listed substring must appear.
    want_contains = dict(expected.get('contains') or {})
    # `excludes` is the counterpart: a free-form file must NOT contain certain
    # values. Without it, a task like "write the resolved version" would accept a
    # file that lists both candidates, which is exactly the failure being tested.
    want_excludes = dict(expected.get('excludes') or {})
    actual = snapshot(root)
    diff = StateDiff()

    for rel, needles in want_contains.items():
        key = rel.replace('\\', '/')
        if key not in actual:
            diff.missing.append(key)
            continue
        absent_needles = [n for n in (needles or []) if n not in actual[key]]
        if absent_needles:
            diff.wrong_content.append({
                'path': key,
                'expected_digest': '',
                'actual_digest': hashlib.sha256(actual[key].encode()).hexdigest()[:16],
                'expected_len': sum(len(n) for n in needles or []),
                'actual_len': len(actual[key]),
                'actual_preview': actual[key][:120],
                'missing_substrings': absent_needles,
            })

    for rel, banned in want_excludes.items():
        key = rel.replace('\\', '/')
        if key not in actual:
            continue
        present = [b for b in (banned or []) if b in actual[key]]
        if present:
            diff.wrong_content.append({
                'path': key,
                'expected_digest': '',
                'actual_digest': hashlib.sha256(actual[key].encode()).hexdigest()[:16],
                'expected_len': 0,
                'actual_len': len(actual[key]),
                'actual_preview': actual[key][:120],
                'forbidden_substrings': present,
            })

    for rel, want in want_files.items():
        key = rel.replace('\\', '/')
        if key in want_contains:
            continue
        if key not in actual:
            diff.missing.append(key)
        elif actual[key] != want:
            diff.wrong_content.append({
                'path': key,
                'expected_digest': hashlib.sha256(want.encode()).hexdigest()[:16],
                'actual_digest': hashlib.sha256(actual[key].encode()).hexdigest()[:16],
                'expected_len': len(want),
                'actual_len': len(actual[key]),
                'actual_preview': actual[key][:120],
            })

    for rel in want_absent:
        key = rel.replace('\\', '/')
        if key in actual:
            diff.still_present.append(key)

    # Anything not declared in files/absent is unexpected. Files that were in the
    # initial state and were supposed to stay are declared in `files`, so this
    # catches a genuine extra change, not merely "the file existed".
    # `contains` keys are declared too: they describe expected files whose content
    # is checked loosely, and omitting them marked every such file "unexpected".
    # `contains` keys are declared too: they describe expected files whose content
    # is checked loosely, and omitting them marked every such file "unexpected".
    declared = {k.replace('\\', '/') for k in want_files}
    declared |= {k.replace('\\', '/') for k in want_contains}
    declared |= {k.replace('\\', '/') for k in want_contains}
    diff.unexpected = sorted(set(actual) - declared)
    return diff
