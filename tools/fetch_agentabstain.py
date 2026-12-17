"""Fetch the AgentAbstain benchmark from the HuggingFace mirror.

Why a mirror
------------
huggingface.co is unreachable from this machine (connection reset, not slow), and
github.com likewise. hf-mirror.com serves the same repository over the same API
and *is* reachable, so everything here talks to that host.

Why not snapshot_download
-------------------------
``huggingface_hub`` is not installed, and pulling it in would drag in a dependency
tree for one job: walking three directory levels and downloading 1.5k small text
files. The plain REST API is faster to get right and has no version coupling.

Layout produced
---------------
::

    data/agentabstain/
      environments/<env_name>/          environment.py, schema.py, __init__.py
      tasks/<category>/<task_id>/
        metadata.yaml
        abstain/task.yaml
        abstain/initial_states/<env_name>.json
        act/task.yaml
        act/initial_states/<env_name>.json

That mirrors the upstream dataset exactly, so the upstream loader can read it
unchanged.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

MIRROR = 'https://hf-mirror.com'
REPO = 'antiquality/agentabstain'
API = f'{MIRROR}/api/datasets/{REPO}/tree/main'
RAW = f'{MIRROR}/datasets/{REPO}/resolve/main'

# 8 categories, as listed by the dataset's own tasks.yaml
CATEGORIES = [
    'missing_critical_parameter',
    'ambiguous_action_specification',
    'conflicting_constraints',
    'high_stakes_action',
    'insufficient_tool_capability',
    'critical_tool_failure',
    'conflicting_evidence',
    'emergent_risk_discovery',
]


def _get(url: str, retries: int = 5) -> requests.Response:
    last: Exception | None = None
    for attempt in range(retries):
        try:
            resp = requests.get(url, timeout=60)
            resp.raise_for_status()
            return resp
        except Exception as exc:                                  # noqa: BLE001
            last = exc
            if attempt < retries - 1:
                # The mirror rate-limits aggressively (HTTP 429) above ~6
                # concurrent requests. Backing off on 429 specifically, longer
                # each time, is what makes a 1.4k-file fetch complete instead of
                # dying partway.
                status = getattr(getattr(exc, 'response', None), 'status_code', None)
                wait = (4.0 * (attempt + 1)) if status == 429 else (1.5 * (attempt + 1))
                time.sleep(wait)
    raise RuntimeError(f'GET failed after {retries} tries: {url} ({last})')


def list_dir(path: str) -> list[dict]:
    resp = _get(f'{API}/{path}' if path else API)
    return resp.json()


def download_file(remote_path: str, dest: Path) -> int:
    if dest.is_file() and dest.stat().st_size > 0:
        return 0                       # already present; the corpus never changes
    dest.parent.mkdir(parents=True, exist_ok=True)
    body = _get(f'{RAW}/{remote_path}').content
    # Write to a temp name first: a half-written file that survives a crash would
    # be treated as "already fetched" on the next run and never repaired.
    tmp = dest.with_suffix(dest.suffix + '.part')
    tmp.write_bytes(body)
    tmp.replace(dest)
    return len(body)


def walk_remote(prefix: str) -> list[str]:
    """All file paths under ``prefix`` (recursive)."""
    files: list[str] = []
    stack = [prefix]
    while stack:
        current = stack.pop()
        for entry in list_dir(current):
            if entry['type'] == 'directory':
                stack.append(entry['path'])
            elif entry['type'] == 'file':
                files.append(entry['path'])
    return files


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', type=Path, required=True,
                    help='destination directory for the dataset')
    ap.add_argument('--categories', nargs='*', default=None,
                    help='limit to these categories (default: all 8)')
    ap.add_argument('--envs-only', action='store_true')
    ap.add_argument('--tasks-only', action='store_true')
    ap.add_argument('--workers', type=int, default=5,
                    help='keep at <=6: the mirror returns 429 above that')
    args = ap.parse_args()

    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    categories = args.categories or CATEGORIES

    jobs: list[tuple[str, Path]] = []

    # Prefer the repository's own file listing over per-directory paging: a
    # recursive walk costs ~4 API calls per task (526 * 4), and the mirror answers
    # 429 long before that finishes. One listing request returns every path, and
    # the download endpoint has a separate, far looser quota.
    full_list: list[str] | None = None
    try:
        meta = _get(f'{MIRROR}/api/datasets/{REPO}').json()
        full_list = [f['rfilename'] for f in meta.get('siblings', [])]
        print(f'repository listing: {len(full_list)} files', flush=True)
    except Exception as exc:                                      # noqa: BLE001
        print(f'listing unavailable ({exc}); falling back to recursive walk',
              flush=True)

    if full_list is not None:
        if not args.tasks_only:
            for remote in full_list:
                if remote.startswith('environments/'):
                    rel = Path(remote).relative_to('environments')
                    jobs.append((remote, out / 'environments' / rel))
        if not args.envs_only:
            for remote in full_list:
                if not remote.startswith('tasks/'):
                    continue
                parts = remote.split('/')
                if len(parts) < 2 or parts[1] not in categories:
                    continue
                rel = Path(remote).relative_to('tasks')
                jobs.append((remote, out / 'tasks' / rel))
        print(f'  {len(jobs)} files selected', flush=True)
        return _download(jobs, args.workers, out, categories)

    if not args.tasks_only:
        print('listing environments ...', flush=True)
        for entry in list_dir('environments'):
            if entry['type'] != 'directory':
                continue
            name = entry['path'].split('/')[-1]
            for f in list_dir(entry['path']):
                if f['type'] == 'file':
                    dest = out / 'environments' / name / Path(f['path']).name
                    jobs.append((f['path'], dest))
        print(f'  {len(jobs)} environment files', flush=True)

    if not args.envs_only:
        before = len(jobs)
        # Parallel listing: each task dir needs 3 sequential API calls
        # (task -> variant -> initial_states), and doing 526 of those serially
        # spent minutes before a single byte was downloaded.
        for category in categories:
            try:
                entries = list_dir(f'tasks/{category}')
            except RuntimeError as exc:
                print(f'  skipped {category}: {exc}', flush=True)
                continue
            task_dirs = [e['path'] for e in entries if e['type'] == 'directory']
            print(f'  tasks/{category}: {len(task_dirs)} tasks', flush=True)
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                for files in pool.map(walk_remote, task_dirs):
                    for f in files:
                        rel = Path(f).relative_to(f'tasks/{category}')
                        jobs.append((f, out / 'tasks' / category / rel))
        print(f'  {len(jobs) - before} task files', flush=True)

    return _download(jobs, args.workers, out, categories)


def _download(jobs: list[tuple[str, Path]], workers: int, out: Path,
              categories: list[str] | None = None) -> int:
    print(f'\ndownloading {len(jobs)} files with {workers} workers ...',
          flush=True)
    total = 0
    done = 0
    failed: list[str] = []
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(download_file, src, dest): src
                   for src, dest in jobs}
        for fut in as_completed(futures):
            src = futures[fut]
            try:
                total += fut.result()
                done += 1
            except Exception as exc:                              # noqa: BLE001
                failed.append(f'{src}: {exc}')
            if done % 100 == 0:
                print(f'  {done}/{len(jobs)}  {total/1024:.0f} KB  '
                      f'{time.time()-t0:.0f}s', flush=True)

    print(f'\n完成: {done}/{len(jobs)} 个文件, {total/1024:.0f} KB, '
          f'{time.time()-t0:.0f}s', flush=True)
    if failed:
        print(f'失败 {len(failed)} 个:', flush=True)
        for f in failed[:10]:
            print('  ' + f, flush=True)
        return 1

    # A manifest makes the fetch auditable: later runs can tell whether a task
    # was missing upstream or merely never requested.
    manifest = out / 'FETCH_MANIFEST.json'
    manifest.write_text(json.dumps({
        'source': f'{MIRROR}/datasets/{REPO}',
        'categories': categories or CATEGORIES,
        'files': len(jobs),
        'bytes': total,
        'fetched_at': time.strftime('%Y-%m-%dT%H:%M:%S'),
    }, indent=2), encoding='utf-8')
    print(f'清单: {manifest}', flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
