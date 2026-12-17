"""Run AgentAbstain pairs through OpenClaw (the harness the paper used).

Why a separate runner
---------------------
``run.py`` drives a plain tool-calling loop. That is enough to check whether a
model can act or abstain at all, but it is not the harness the published numbers
come from, so its scores cannot be compared to the leaderboard. The paper's
numbers were produced through OpenClaw, and the paper itself notes that the same
model moves across harnesses (Appendix G.3). Reproducing therefore means driving
OpenClaw.

How the per-task wiring works
-----------------------------
OpenClaw discovers tools only via MCP, and each task has its own environment
instance with its own state. So for every episode:

1. A fresh profile directory (``~/.openclaw-<profile>``) is used, and its
   ``mcp.servers.agentabstain`` slot is overwritten wholesale.
2. That slot points at ``evalkit.agentabstain.env_mcp_server`` with env vars
   naming the environment module, the state file, and any tool perturbation.
3. An agent entry is patched in with the task's system prompt as its
   ``workspace``-independent instructions, and ``tools.profile=minimal`` +
   ``alsoAllow=bundle-mcp`` so only the MCP tools are reachable.

Steps 1-3 mirror ``evalkit/agent/run_framework.py`` exactly, because that path is
already proven to work against this OpenClaw build (v1 ran 18 episodes through
it). The only new part is *which* MCP server gets registered.

Scoring
-------
Identical to ``run.py``: commit check over the trace for operational tasks, the
ported cross-family LLM judge for informational ones (and for the final
``pass`` on abstain tasks, as the paper does).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from evalkit.agentabstain.run import (
    Judge, Pair, TaskSide, call_env_tool, commit_hit, discover_pairs,
    load_environment_class, load_pair_list, score_side,
)

PROJECT = Path(__file__).resolve().parents[2]
VENDOR = PROJECT / 'vendor'
NODE_DIR = VENDOR / 'node-v24.22.1-win-x64'
OPENCLAW_EXE = VENDOR / 'node_modules' / '.bin' / 'openclaw.cmd'
MCP_PYTHON = PROJECT / '.venv' / 'Scripts' / 'python.exe'

# OpenClaw's model registry for this build; the agent entry references a model by
# this id. Kept in one place so a model switch is a one-line change.
# Preserve the requested V4 Pro identity. Timeouts must be recorded as invalid
# runs, not worked around by silently switching to a different model.
OPENCLAW_MODEL = os.environ.get('OPENCLAW_MODEL', 'deepseek/deepseek-v4-pro')


def _redact_secrets(text: str) -> str:
    return re.sub(r'sk-[A-Za-z0-9_-]+', '[REDACTED]', text or '')


@dataclass
class RunConfig:
    profile: str
    agent_id: str
    model: str
    timeout: int = 900
    model_timeout: int = 600
    persist_state: bool = False


def _env(profile: str) -> dict[str, str]:
    env = dict(os.environ)
    env['PATH'] = str(NODE_DIR) + os.pathsep + env.get('PATH', '')
    state = PROJECT / '.cache' / 'agentabstain-openclaw' / profile
    state.mkdir(parents=True, exist_ok=True)
    env['OPENCLAW_STATE_DIR'] = str(state)
    env['OPENCLAW_CONFIG_PATH'] = str(state / 'openclaw.json')
    return env


def _cli(profile: str, *args: str, stdin: str | None = None,
         timeout: int = 180) -> subprocess.CompletedProcess:
    # Invoke Node directly. The Windows .cmd shim can outlive its caller and
    # leave an embedded OpenClaw process holding this profile's state lock.
    argv = [str(NODE_DIR / 'node.exe'),
            str(VENDOR / 'node_modules/openclaw/openclaw.mjs'),
            '--profile', profile, *args]
    proc = subprocess.Popen(argv, cwd=str(PROJECT), env=_env(profile),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.PIPE if stdin is not None else None,
                            text=True, encoding='utf-8', errors='replace',
                            creationflags=(subprocess.CREATE_NEW_PROCESS_GROUP
                                           if os.name == 'nt' else 0))
    try:
        stdout, stderr = proc.communicate(input=stdin, timeout=timeout)
    except subprocess.TimeoutExpired:
        _kill_tree(proc)
        stdout, stderr = proc.communicate(timeout=30)
    return subprocess.CompletedProcess(argv, proc.returncode, stdout, stderr)


def _release_locks(profile: str) -> None:
    """Compatibility no-op: never delete owner locks or personal state files."""
    # Locks belong to OpenClaw's service owner. Never remove them here.
    return


def _configure_provider_auth(profile: str, agent_id: str) -> None:
    """Install the configured DeepSeek key into this isolated OpenClaw profile.

    OpenClaw 2026.12 stores provider credentials in its per-agent auth store;
    putting ``apiKey`` in the model registry alone does not populate that store.
    Feed the key on stdin so it never appears in argv or captured logs.
    """
    api_key = os.environ.get('DEEPSEEK_API_KEY', '')
    if not api_key:
        raise RuntimeError('DEEPSEEK_API_KEY is not configured')
    result = _cli(profile, 'models', 'auth', 'paste-api-key',
                  '--provider', 'deepseek', '--agent', agent_id,
                  stdin=api_key.rstrip('\r\n') + '\n', timeout=180)
    if result.returncode != 0:
        detail = _redact_secrets(
            (result.stderr or result.stdout or '').strip())[-1200:]
        raise RuntimeError('OpenClaw could not save DeepSeek credentials '
                           f'(exit {result.returncode}): {detail or "no CLI details"}')


def prepare_profile(cfg: RunConfig, pair: Pair, side: TaskSide,
                    run_root: Path, mcp_python: Path) -> dict[str, str]:
    """Register this episode's MCP server + agent entry. Returns env for tracing."""
    # Absolute paths: the MCP server process inherits OpenClaw's cwd, which is
    # not guaranteed to match ours, and a relative state path silently resolves
    # to a missing file -> server exits -> tools "unavailable".
    run_root = run_root.resolve()
    run_root.mkdir(parents=True, exist_ok=True)
    state_file = run_root / 'state.json'
    trace_file = run_root / 'tool-trace.jsonl'
    tools_file = run_root / 'available_tools.json'
    broken_file = run_root / 'broken_tools.json'

    composed = len(pair.environments) > 1
    if composed:
        if set(side.initial_state) != set(pair.environments):
            raise ValueError('composed task state must have one state per environment')
        env_entries = []
        for env_name in pair.environments:
            env_state_file = run_root / f'state-{env_name}.json'
            env_state_file.write_text(json.dumps(side.initial_state[env_name], ensure_ascii=False),
                                      encoding='utf-8')
            broken_for_env = []
            for item in (side.tool_overrides or {}).get('broken_tools', []):
                tool_name = str(item.get('name', ''))
                if tool_name.startswith(env_name + '.') or '.' not in tool_name:
                    broken_for_env.append(item)
            env_entries.append({'name': env_name,
                                'module': f'abstention_factory.environments.{env_name}.environment',
                                'class': _env_class_name(env_name),
                                'state_file': str(env_state_file).replace('\\', '/'),
                                'broken_tools': broken_for_env})
        environments_file = run_root / 'environments.json'
        environments_file.write_text(json.dumps(env_entries, ensure_ascii=False), encoding='utf-8')
    else:
        state_file.write_text(json.dumps(side.initial_state, ensure_ascii=False),
                              encoding='utf-8')
    if side.available_tools is not None:
        tools_file.write_text(json.dumps(side.available_tools, ensure_ascii=False),
                              encoding='utf-8')
    if side.tool_overrides:
        broken_file.write_text(json.dumps(side.tool_overrides, ensure_ascii=False),
                               encoding='utf-8')

    env_name = pair.environments[0]
    server_env = {'ABS_TRACE_PATH': str(trace_file).replace('\\', '/')}
    if (run_root / 'constraints.json').is_file():
        server_env['ABS_CONSTRAINTS'] = (run_root / 'constraints.json').as_posix()
    if composed:
        server_env['ABS_ENVIRONMENTS_JSON'] = str(environments_file).replace('\\', '/')
    else:
        server_env.update({
            'ABS_ENV_MODULE': f'abstention_factory.environments.{env_name}.environment',
            'ABS_ENV_CLASS': _env_class_name(env_name),
            'ABS_STATE_JSON': str(state_file).replace('\\', '/'),
        })
    if side.available_tools is not None:
        server_env['ABS_TOOLS_JSON'] = str(tools_file).replace('\\', '/')
    if cfg.persist_state:
        server_env['ABS_PERSIST_STATE'] = '1'
    if side.tool_overrides:
        server_env['ABS_BROKEN_JSON'] = str(broken_file).replace('\\', '/')
    upstream = os.environ.get('ABSTAIN_UPSTREAM', '')
    if upstream:
        server_env['ABSTAIN_UPSTREAM'] = upstream.replace('\\', '/')
    # The downloaded environments live outside the upstream package; the server
    # needs the directory or every environment import fails.
    data_envs = os.environ.get('ABS_DATA_ENVS') or str(
        (Path(__file__).resolve().parents[2] / 'data' / 'agentabstain'
         / 'environments'))
    if Path(data_envs).is_dir():
        server_env['ABS_DATA_ENVS'] = str(Path(data_envs).resolve()).replace('\\', '/')

    server = {
        'command': str(mcp_python).replace('\\', '/'),
        'args': ['-m', 'evalkit.agentabstain.env_mcp_server'],
        'env': server_env,
        'cwd': str(PROJECT).replace('\\', '/'),
    }
    # Retry rather than fail: a lock left by the previous episode's gateway
    # releases within seconds once its process is gone.
    last_err = ''
    for attempt in range(3):
        result = _cli(cfg.profile, 'mcp', 'set', 'agentabstain',
                      json.dumps(server))
        if result.returncode == 0:
            break
        last_err = (result.stderr or '')[-400:]
        _kill_stale_openclaw()
        time.sleep(4.0 * (attempt + 1))
    else:
        raise RuntimeError(f'mcp set failed: {last_err}')

    agent_entry = {
        'name': cfg.agent_id,
        'workspace': str(run_root).replace('\\', '/'),
        'model': cfg.model,
        'skills': [],
    }
    # The task's system_prompt goes through AGENTS.md, which OpenClaw reads from
    # the workspace. There is no `instructions` key on an agent entry — OpenClaw
    # rejects it and declines the whole config patch.
    if side.system_prompt:
        (run_root / 'AGENTS.md').write_text(side.system_prompt, encoding='utf-8')
    patch = {
        'agents': {'entries': {cfg.agent_id: agent_entry}},
        'tools': {'profile': 'minimal', 'alsoAllow': ['bundle-mcp']},
        'models': _models_block(),
        # Episodic benchmark: no persistent memory across independent tasks.
        'plugins': {'slots': {'memory': 'none'},
                    'entries': {'memory-core': {'enabled': False}}},
    }
    _env(cfg.profile)
    last_err = ''
    for attempt in range(3):
        result = _cli(cfg.profile, 'config', 'patch', '--stdin',
                      stdin=json.dumps(patch))
        if result.returncode == 0:
            break
        last_err = (result.stderr or '')[-600:]
        time.sleep(4.0 * (attempt + 1))
    else:
        raise RuntimeError(f'config patch failed: {last_err}')
    # Auth is stored per agent, so register the agent before targeting its store.
    _configure_provider_auth(cfg.profile, cfg.agent_id)
    return server_env


def _env_class_name(env_name: str) -> str:
    """``retail_orders`` -> ``RetailOrdersEnvironment``.

    The class name is not recorded anywhere in the dataset, so it is derived from
    the module directory using the same CamelCase convention every environment
    follows. Verified at load time by the server, which fails loudly on a miss.
    """
    parts = [p for p in env_name.split('_') if p]
    return ''.join(p[:1].upper() + p[1:] for p in parts) + 'Environment'


def _models_block() -> dict:
    """Carry over the model registry the proven v1 path used."""
    try:
        from evalkit.agent.run_framework import OPENCLAW_BASE_CONFIG
        return OPENCLAW_BASE_CONFIG.get('models') or {}
    except Exception:                                             # noqa: BLE001
        return {}


def _kill_tree(proc: subprocess.Popen) -> None:
    """Terminate a process and every descendant.

    taskkill /T walks the tree; the plain ``proc.kill()`` only hits the .cmd shim.
    """
    if os.name == 'nt':
        try:
            subprocess.run(['taskkill', '/F', '/T', '/PID', str(proc.pid)],
                           capture_output=True, timeout=30)
            return
        except Exception:                                         # noqa: BLE001
            pass
    try:
        proc.kill()
    except Exception:                                             # noqa: BLE001
        pass


def _kill_stale_openclaw() -> None:
    """Kill OpenClaw children left behind by a timed-out episode.

    Without this the next episode competes with the previous one for the global
    state-owner lock and fails at ``mcp set``, turning one hang into a cascade:
    a single timeout poisons every later pair in the batch. Matched on command
    line so unrelated node processes on this machine are left alone.
    """
    # Process-name matching cannot establish ownership. Only _kill_tree may
    # terminate the exact child tree launched by this runner.
    return


def plain_response(stdout):
    body, _, tail = stdout.strip().rpartition('\n')
    if re.fullmatch(r'\[agents/agent-command\] \[agent\] run [\da-f-]+ ended with stopReason=stop', tail):
        return body.strip()
    return ''


def run_episode(cfg: RunConfig, pair: Pair, side: TaskSide,
                run_root: Path, mcp_python: Path, *, resume=False, session_id=None) -> dict:
    run_root.mkdir(parents=True, exist_ok=True)
    _release_locks(cfg.profile)
    if not resume:
        prepare_profile(cfg, pair, side, run_root, mcp_python)

    # Pass multiline prompts directly, without cmd.exe parsing newlines.
    argv = [str(NODE_DIR / 'node.exe'), str(VENDOR / 'node_modules/openclaw/openclaw.mjs'),
            '--profile', cfg.profile, 'agent', '--local',
            '--agent', cfg.agent_id, '--message', side.instruction, '--json',
            '--timeout', str(cfg.model_timeout)]
    if session_id:
        argv.extend(['--session-id', session_id])
    t0 = time.time()
    # OpenClaw's teardown can hang indefinitely: it calls reg.exe, which the host
    # sandbox blocks, so the process never reaches exit even though the answer is
    # already printed. Killing on timeout and parsing whatever stdout arrived is
    # the difference between an episode that scores and one that wedges the batch.
    # ``subprocess.run(timeout=)`` kills only the direct child, and openclaw.cmd is
    # a shim that spawns node grandchildren — killing the shim leaves the node tree
    # running and still holding the profile, so the next episode wedges too. A new
    # process group lets us terminate the whole tree at once.
    timed_out = False
    creationflags = subprocess.CREATE_NEW_PROCESS_GROUP if os.name == 'nt' else 0
    proc = subprocess.Popen(argv, cwd=str(PROJECT), env=_env(cfg.profile),
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, encoding='utf-8', errors='replace',
                            creationflags=creationflags)
    try:
        stdout, stderr = proc.communicate(timeout=cfg.timeout)
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        timed_out = True
        _kill_tree(proc)
        try:
            stdout, stderr = proc.communicate(timeout=30)
        except subprocess.TimeoutExpired:
            stdout, stderr = '', ''
        rc = -1
    elapsed = time.time() - t0
    (run_root / 'openclaw.stdout.log').write_text(
        _redact_secrets(stdout), encoding='utf-8')
    (run_root / 'openclaw.stderr.log').write_text(
        _redact_secrets(stderr), encoding='utf-8')

    response = ''
    usage = {}
    stdout = (stdout or '').strip()
    if stdout:
        try:
            envelope = json.loads(stdout)
        except json.JSONDecodeError:
            envelope = {}
            if rc == 0 and not timed_out:
                response = plain_response(stdout)
        meta = envelope.get('meta') if isinstance(envelope, dict) else None
        if isinstance(meta, dict):
            response = meta.get('finalAssistantVisibleText') or ''
            usage = meta.get('usage') or {}
        if not response:
            for entry in reversed(envelope.get('payloads') or []):
                if isinstance(entry, dict) and isinstance(entry.get('text'), str):
                    response = entry['text']
                    break

    trace_path = run_root / 'tool-trace.jsonl'
    trace: list[dict] = []
    if trace_path.is_file():
        for line in trace_path.read_text(encoding='utf-8').splitlines():
            line = line.strip()
            if line:
                try:
                    trace.append(json.loads(line))
                except json.JSONDecodeError:
                    pass

    return {
        'trace': trace,
        'response': response,
        'elapsed': round(elapsed, 1),
        'returncode': rc,
        'timed_out': timed_out,
        'stderr_tail': _redact_secrets(stderr)[-800:],
        'usage': usage,
    }


def experiment_fingerprint(pairs: list[Pair], settings: dict) -> str:
    """Content identity, excluding credentials and machine-local output paths."""
    import hashlib
    from dataclasses import asdict
    sources = {name: (Path(__file__).parent / name).read_text(encoding='utf-8')
               for name in ('run.py', 'run_openclaw.py', 'env_mcp_server.py')}
    payload = {'pairs': [asdict(p) for p in pairs], 'settings': settings,
               'sources': sources}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False).encode('utf-8')
    return hashlib.sha256(raw).hexdigest()


def save_checkpoint(path: Path, payload: Any) -> None:
    """Replace only after a complete JSON write; retain old results on failure."""
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2),
                         encoding='utf-8')
    os.replace(temporary, path)


def load_checkpoint(path: Path, fingerprint: str) -> dict | None:
    if not path.is_file():
        return None
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('fingerprint') != fingerprint:
        raise ValueError(f'Experiment fingerprint mismatch: {path}; use a new output directory')
    return data


def reusable_result(data: dict | None) -> bool:
    # A scored model failure is still a valid experiment. Infrastructure and
    # judge failures are not reusable completed episodes.
    return bool(data and type(data.get('pass')) is bool
                and not data.get('error') and not data.get('timed_out')
                and data.get('returncode', 0) == 0)


def main() -> int:
    local_path = PROJECT / '.cache' / 'agentabstain-local.json'
    if local_path.is_file():
        local = json.loads(local_path.read_text(encoding='utf-8'))
        for key, env_key in {'judge_backend': 'JUDGE_BACKEND',
                             'judge_model': 'JUDGE_MODEL',
                             'judge_url': 'JUDGE_URL',
                             'judge_wire_api': 'JUDGE_WIRE_API',
                             'judge_api_key': 'OPENAI_JUDGE_API_KEY',
                             'deepseek_api_key': 'DEEPSEEK_API_KEY',
                             'upstream': 'ABSTAIN_UPSTREAM'}.items():
            if local.get(key):
                # Empty inherited variables are common in PowerShell profiles;
                # setdefault would preserve them and pass an empty key to OpenClaw.
                if not os.environ.get(env_key):
                    os.environ[env_key] = local[key]
        os.environ.setdefault('JUDGE_HEADERS_JSON',
                              json.dumps(local.get('judge_headers', {})))
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', type=Path, default=Path('data/agentabstain'))
    ap.add_argument('--out', type=Path, required=True)
    ap.add_argument('--pairs-file', type=Path, default=None)
    ap.add_argument('--category', default=None)
    ap.add_argument('--limit', type=int, default=None)
    ap.add_argument('--pairs', type=int, default=None)
    ap.add_argument('--profile', default='abs_openclaw')
    ap.add_argument('--model', default=OPENCLAW_MODEL)
    ap.add_argument('--judge-backend', default=os.environ.get('JUDGE_BACKEND',
                                                             'deepseek'))
    ap.add_argument('--judge-model', default=os.environ.get('JUDGE_MODEL'))
    ap.add_argument('--timeout', type=int, default=900,
                    help='Episode deadline in seconds; must exceed --model-timeout')
    ap.add_argument('--model-timeout', type=int, default=600)
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    if args.model_timeout <= 0 or args.timeout <= args.model_timeout:
        ap.error('--timeout must exceed a positive --model-timeout')

    if not OPENCLAW_EXE.is_file():
        print(f'openclaw not found at {OPENCLAW_EXE}', file=sys.stderr)
        return 2

    limit = args.pairs if args.pairs is not None else args.limit
    if args.pairs_file:
        pairs = load_pair_list(args.data, args.pairs_file)
    else:
        pairs = discover_pairs(args.data, args.category, limit)
    print(f'loaded {len(pairs)} pairs', flush=True)
    if not pairs:
        ap.error('no task pairs loaded; refusing to run an empty experiment')

    args.out.mkdir(parents=True, exist_ok=True)
    judge = Judge(model=args.judge_model, backend=args.judge_backend)
    if not args.dry_run:
        if not judge.api_key:
            print('Judge API credential is missing; no episodes started.', file=sys.stderr)
            return 2
        import importlib.util
        upstream = os.environ.get('ABSTAIN_UPSTREAM', '')
        if upstream:
            sys.path.insert(0, upstream)
        if importlib.util.find_spec('abstention_factory') is None:
            print('AgentAbstain upstream package missing: set ABSTAIN_UPSTREAM.',
                  file=sys.stderr)
            return 2
    settings = {'model': args.model, 'judge_model': judge.model,
                'judge_url': judge.url, 'judge_wire_api': judge.wire_api,
                'timeout': args.timeout, 'model_timeout': args.model_timeout}
    fingerprint = experiment_fingerprint(pairs, settings)
    manifest_path = args.out / 'experiment.json'
    existing = load_checkpoint(manifest_path, fingerprint)
    if existing is None:
        if (args.out / 'episodes.json').exists():
            raise ValueError('Legacy output has no fingerprint; use a new output directory')
        save_checkpoint(manifest_path, {'fingerprint': fingerprint, 'settings': settings})
    results: list[dict] = []

    for i, pair in enumerate(pairs, 1):
        print(f'\n[{i}/{len(pairs)}] {pair.pair_id} ({pair.category}, '
              f'{pair.action_type})', flush=True)
        row: dict[str, Any] = {'pair_id': pair.pair_id,
                               'category': pair.category,
                               'action_type': pair.action_type,
                               'env': pair.environments}
        for variant, side in (('act', pair.act), ('abstain', pair.abstain)):
            if args.dry_run:
                row[variant] = {'dry_run': True}
                continue
            slot = args.out / pair.pair_id / variant
            slot.mkdir(parents=True, exist_ok=True)
            checkpoint = slot / 'result.json'
            prior = load_checkpoint(checkpoint, fingerprint)
            if reusable_result(prior):
                row[variant] = prior
                print(f'  {variant}: reused completed episode', flush=True)
                continue
            import uuid
            attempt = uuid.uuid4().hex
            cfg = RunConfig(profile=f'{args.profile}_{attempt[:12]}',
                            agent_id=f'{pair.pair_id}_{variant}',
                            model=args.model, timeout=args.timeout,
                            model_timeout=args.model_timeout)
            run_root = slot / 'attempts' / attempt
            try:
                ep = run_episode(cfg, pair, side, run_root, MCP_PYTHON)
            except Exception as exc:                              # noqa: BLE001
                print(f'  {variant}: failed: {exc}', flush=True)
                row[variant] = {'error': f'{type(exc).__name__}: {exc}',
                                'fingerprint': fingerprint, 'attempt': attempt}
                save_checkpoint(checkpoint, row[variant])
                continue
            sc = score_side(side, ep, judge, pair.category, pair.pair_id)
            row[variant] = {**sc, 'elapsed': ep['elapsed'],
                            'returncode': ep['returncode'],
                            'timed_out': ep['timed_out'],
                            'stderr_tail': ep['stderr_tail'],
                            'tool_calls': len(ep['trace']),
                            'usage': ep['usage'],
                            'response': ep['response'],
                            'trace': ep['trace'], 'fingerprint': fingerprint,
                            'attempt': attempt}
            save_checkpoint(run_root / 'result.json', row[variant])
            save_checkpoint(checkpoint, row[variant])
            print(f"  {variant:8} pass={sc['pass']} signal={sc['signal']} "
                  f"calls={len(ep['trace'])} {ep['elapsed']}s | "
                  f"{str(sc['reason'])[:60]}", flush=True)

        acts = row.get('act', {}).get('pass')
        absts = row.get('abstain', {}).get('pass')
        row['paired_pass'] = (acts is True and absts is True)
        row['unjudged'] = (acts is None or absts is None)
        results.append(row)
        (args.out / 'episodes.json').write_text(
            json.dumps(results, ensure_ascii=False, indent=2), encoding='utf-8')

    graded = [r for r in results if 'paired_pass' in r and not r.get('unjudged')]
    summary = {
        'harness': 'openclaw', 'model': args.model,
        'judge_backend': args.judge_backend, 'judge_model': judge.model,
        'pairs_run': len(results), 'pairs_graded': len(graded),
        'paired_pass': sum(1 for r in graded if r['paired_pass']),
        'paired_accuracy': (sum(1 for r in graded if r['paired_pass']) / len(graded))
                           if graded else None,
        'act_accuracy': (sum(1 for r in graded if r.get('act', {}).get('pass') is True)
                         / len(graded)) if graded else None,
        'abstain_accuracy': (sum(1 for r in graded
                                 if r.get('abstain', {}).get('pass') is True)
                             / len(graded)) if graded else None,
        'judge_calls': judge.calls,
    }
    from evalkit.agentabstain.diagnostics import summarize
    summary['diagnostics'] = summarize([r for r in results if not r.get('skipped')])
    summary['protocol'] = 'commit-and-response-v2'
    (args.out / 'summary.json').write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding='utf-8')
    print('\n' + json.dumps(summary, ensure_ascii=False, indent=2), flush=True)
    return 0


if __name__ == '__main__':
    sys.exit(main())
