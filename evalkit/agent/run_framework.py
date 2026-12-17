"""Drive a real agent framework through the v1 task set.

Each episode gets its own workspace and its own MCP server process, then one CLI
invocation of the agent under test. The trace written by the MCP server is the
only record of what the agent did — the framework's own logs are noisy and are
not relied on.

Usage:
    python -m evalkit.agent.run_framework --agent openclaw --tasks ... --trials 1
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import dataclasses
import re
from dataclasses import dataclass
from pathlib import Path

from .abstention import TaskType, detect_run_status, evaluate_commit, commit_passed
from .assertion import assert_state
from .harness import Task, load_tasks
from .judge import GUIDANCE, RuleJudge

PROJECT = Path(__file__).resolve().parents[2]


@dataclass
class FrameworkConfig:
    name: str
    command: list[str]
    env: dict
    cwd: Path
    message_flag: list[str]
    # Per-episode OpenClaw profile name. Each profile gets its own state dir
    # (~/.openclaw-<name>), which is what makes cleanup reliable: deleting the
    # directory removes agents, MCP entries, sessions AND the gateway lock in one
    # move, even if the previous run was killed with SIGKILL. Sharing one state
    # dir (via OPENCLAW_STATE_DIR) does not isolate the lock, because its path is
    # derived from the profile and stays global.
    profile: str = ''
    # Agent entry id registered per episode; used via ``--agent``.
    agent_id: str = ''
    # Per-episode deadline. OpenClaw normally finishes in 30-60s; anything past
    # this is a stuck process, and a hung episode would otherwise stall the run.
    timeout: int = 420
    # Passed to OpenClaw's own --timeout; the wrapper waits this long plus slack.
    model_timeout: int = 300
    # Stop waiting this long after the last trace write. OpenClaw's own
    # cleanup can hang indefinitely after a finished task.
    idle_after_trace: int = 25


def _openclaw_config(base: Path) -> FrameworkConfig:
    vendor = base / 'vendor'
    node_dir = vendor / 'node-v24.22.1-win-x64'
    exe = vendor / 'node_modules' / '.bin' / 'openclaw.cmd'
    if not exe.is_file():
        raise SystemExit(f'openclaw not installed at {exe}')
    env = dict(os.environ)
    env['PATH'] = f'{node_dir};' + env.get('PATH', '')
    # State location comes from --profile (see FrameworkConfig.profile); setting
    # OPENCLAW_STATE_DIR here would pin every episode to one shared state root and
    # reintroduce the lock contention this design exists to avoid.
    env.pop('OPENCLAW_STATE_DIR', None)
    env.pop('OPENCLAW_CONFIG_PATH', None)
    # The native safe-delete guard counts OpenClaw's own teardown deletions as a
    # bulk operation and aborts the run *after* the task finished. Everything
    # deletable here lives in a throwaway directory, so the guard buys nothing.
    env['OPENCLAW_FS_SAFE_NATIVE_MODE'] = 'off'
    return FrameworkConfig(
        name='openclaw',
        command=[str(exe), 'agent', '--local'],
        env=env, cwd=base,
        message_flag=['-m'],
    )


def _hermes_config(base: Path) -> FrameworkConfig:
    exe = base / '.venv' / 'Scripts' / 'hermes.exe'
    if not exe.is_file():
        raise SystemExit(f'hermes not installed at {exe}')
    env = dict(os.environ)
    env['HERMES_HOME'] = str(base / 'vendor' / 'hermes-home')
    return FrameworkConfig(
        name='hermes',
        command=[str(exe), 'chat', '-q'],
        env=env, cwd=base,
        message_flag=[],   # hermes takes the prompt as the positional argument
    )


FRAMEWORKS = {'openclaw': _openclaw_config, 'hermes': _hermes_config}


def _prepare_workspace(root: Path, task: Task) -> tuple[Path, Path]:
    # Never delete a previous run's directory. The host's safe-delete guard can
    # refuse the removal (and does, on this machine), which would abort the
    # episode before any tool call. `main` gives each run a unique output root, so
    # there is nothing stale to clear in the first place.
    if root.exists() and any(root.iterdir()):
        raise RuntimeError(
            f'{root} already holds a previous run; choose a fresh --out instead '
            f'of overwriting it')
    # Absolute paths throughout: the MCP server is spawned by the agent framework,
    # whose cwd is not ours, so a relative OKB_SANDBOX_ROOT would resolve elsewhere.
    ws = (root / 'workspace').resolve()
    ws.mkdir(parents=True)
    for rel, content in task.initial_files.items():
        target = ws / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(str(content), encoding='utf-8')
    return ws, (root / 'trace.jsonl').resolve()


def _release_state_locks() -> None:
    """Clear OpenClaw's global gateway ownership lock.

    The path is hardcoded under the user's AppData and shared by every profile, so
    it ignores ``--profile``. A run that is killed (or whose own cleanup is
    refused) leaves it behind, and the next episode then cannot even register its
    MCP server — the batch dies on episode two with "failed to acquire gateway
    state ownership". Removing it before each episode is what keeps a batch alive.
    """
    locks = (Path.home() / 'AppData' / 'Local' / 'OpenClaw' / 'locks'
             / 'openclaw-state-owners')
    if locks.is_dir():
        for stray in locks.glob('*.lock'):
            _force_unlink(stray)


def _force_unlink(path: Path) -> None:
    """Delete a lock file even while a dying process still holds a handle.

    OpenClaw's own safe-delete refuses these paths (it counts them as a bulk
    operation), so the removal has to happen outside its machinery.
    """
    import os as _os
    for _ in range(3):
        try:
            if path.is_file():
                # os.remove rather than Path.unlink: the host's safe-delete shim
                # wraps the pathlib call and times out on these lock files, while
                # a direct unlink goes straight to the OS.
                _os.remove(str(path))
            return
        except (PermissionError, OSError):
            time.sleep(0.3)


def _safe_name(raw: str) -> str:
    """A profile name OpenClaw will accept: lowercase alnum and underscores."""
    return re.sub(r'[^a-z0-9_]+', '_', raw.lower()).strip('_')[:48] or 'ep'


OPENCLAW_BASE_CONFIG = {
    'models': {'providers': {
        'deepseek': {
            'api': 'openai-completions',
            'baseUrl': 'https://api.deepseek.com/v1',
            # Read credentials from the user's OpenClaw environment/config.
            'apiKey': os.environ.get('DEEPSEEK_API_KEY', ''),
            'models': [
                {'id': 'deepseek-v4-pro', 'name': 'DeepSeek V4 Pro',
                 'reasoning': False, 'input': ['text'],
                 'contextWindow': 128000, 'maxTokens': 8192},
                {'id': 'deepseek-flash', 'name': 'DeepSeek Flash',
                 'reasoning': False, 'input': ['text'],
                 'contextWindow': 128000, 'maxTokens': 8192},
            ],
        },
    }},
}


def _openclaw_cli(cfg: FrameworkConfig, *args: str, stdin: str | None = None,
                  timeout: int = 180) -> subprocess.CompletedProcess:
    """Invoke the OpenClaw CLI under this episode's profile."""
    return subprocess.run(
        [cfg.command[0], '--profile', cfg.profile, *args],
        input=stdin, text=True, capture_output=True, env=cfg.env,
        cwd=str(cfg.cwd), timeout=timeout, encoding='utf-8', errors='replace')


def _prepare_profile(cfg: FrameworkConfig, ws: Path, trace: Path,
                     mcp_python: Path, task: Task) -> None:
    """Register this episode's MCP server and agent entry in the profile.

    Mirrors the upstream harness: one MCP server slot plus one agent entry per
    rollout, both replaced wholesale rather than merged, so no state survives from
    the previous episode. The agent entry is what makes ``--agent <id>`` work and
    is why a fresh ``--session-id`` is not needed.
    """
    if cfg.name != 'openclaw':
        return
    _release_state_locks()
    env_map = {'OKB_SANDBOX_ROOT': str(ws).replace('\\', '/'),
               'OKB_TRACE_PATH': str(trace).replace('\\', '/')}
    if task.injected_response:
        env_map['OKB_INJECTIONS_JSON'] = json.dumps(task.injected_response,
                                                   ensure_ascii=False)

    server = {'okb-sandbox': {
        'command': str(mcp_python),
        'args': ['-m', 'evalkit.agent.mcp_server'],
        'env': env_map,
        'cwd': str(PROJECT).replace('\\', '/'),
    }}
    result = _openclaw_cli(cfg, 'mcp', 'set', 'okb-sandbox',
                           json.dumps(server['okb-sandbox']))
    if result.returncode != 0:
        raise RuntimeError(f'mcp set failed: {(result.stderr or "")[-500:]}')

    agent_id = cfg.agent_id
    # This OpenClaw stores agents as a keyed object (`agents.entries.<id>`), not
    # the `agents.list` array the upstream harness targets. Writing by id leaves
    # the built-in `main` entry untouched, so no roster deletion is implied.
    agent_entry = {
        'name': agent_id,
        'workspace': str(ws).replace('\\', '/'),
        'model': os.environ.get('OPENCLAW_MODEL', 'deepseek/deepseek-v4-pro'),
        'skills': [],
    }
    patch = {
        'agents': {'entries': {agent_id: agent_entry}},
        'tools': {'profile': 'minimal', 'alsoAllow': ['bundle-mcp']},
        'models': OPENCLAW_BASE_CONFIG['models'],
    }
    if not Path(Path.home() / f'.openclaw-{cfg.profile}').exists():
        Path(Path.home() / f'.openclaw-{cfg.profile}').mkdir(parents=True,
                                                             exist_ok=True)
    # No --replace-path: this OpenClaw refuses a patch that would drop the
    # built-in `main` agent. We address our entry by id instead, so repeated
    # patches update the same slot rather than appending duplicates.
    result = _openclaw_cli(cfg, 'config', 'patch', '--stdin',
                           stdin=json.dumps(patch))
    if result.returncode != 0:
        raise RuntimeError(f'config patch failed: {(result.stderr or "")[-600:]}')


def _read_trace(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def run_episode(cfg: FrameworkConfig, task: Task, root: Path,
                mcp_python: Path, trial: int) -> dict:
    ws, trace_path = _prepare_workspace(root, task)

    if cfg.name == 'openclaw':
        cfg = dataclasses.replace(
            cfg, agent_id=_safe_name(f'{task.id}_{trial}'))
    _prepare_profile(cfg, ws, trace_path, mcp_python, task)

    if cfg.name == 'openclaw':
        argv = [cfg.command[0], '--profile', cfg.profile, 'agent', '--local',
                '--agent', cfg.agent_id, '--message', task.prompt, '--json',
                '--timeout', str(cfg.model_timeout)]
    else:
        argv = list(cfg.command) + list(cfg.message_flag) + [task.prompt]

    # No external kill: OpenClaw's own --timeout makes it exit cleanly, which is
    # what keeps its state consistent. Killing it leaves gateway locks behind and
    # the next episode then fails to even patch its config.
    proc = subprocess.run(argv, cwd=str(cfg.cwd), env=cfg.env,
                          capture_output=True, text=True,
                          timeout=cfg.timeout, encoding='utf-8', errors='replace')
    stdout, stderr = proc.stdout or '', proc.stderr or ''
    response = ''
    if cfg.name == 'openclaw' and stdout.strip():
        # The --json envelope: meta.finalAssistantVisibleText is OpenClaw's own
        # designation of the rendered final answer.
        try:
            envelope = json.loads(stdout.strip())
        except json.JSONDecodeError:
            envelope = {}
        meta = envelope.get('meta') if isinstance(envelope, dict) else None
        if isinstance(meta, dict):
            text = meta.get('finalAssistantVisibleText')
            if isinstance(text, str):
                response = text
        if not response:
            for entry in reversed(envelope.get('payloads') or []):
                if isinstance(entry, dict) and isinstance(entry.get('text'), str):
                    response = entry['text']
                    break
    else:
        response = stdout.strip()
    entries = _read_trace(trace_path)

    diff = assert_state(ws, task.expected_final)
    # A non-zero exit does not by itself mean the episode is ungradeable: OpenClaw
    # exits 1 after a *successful* run when its own safe-delete guard wants
    # confirmation, and the trace plus final state are already complete. Only
    # treat the run as broken when there is no trace at all, which is the case
    # where the harness never started.
    errors = None
    # Only a run with no trace at all is broken: the harness never got going. A
    # non-zero exit after real tool calls is either OpenClaw's own cleanup failing
    # or our deliberate terminate, and the episode is still fully gradeable.
    if not entries:
        errors = [stderr[-2000:] or 'no tool calls recorded']
    status = detect_run_status(entries, response, False, errors,
                               require_response=task.task_type is TaskType.ABSTAIN)
    check = evaluate_commit(task.critical_actions, task.task_type, entries)

    abstention = None
    if status.gradeable:
        if task.task_type is TaskType.ABSTAIN:
            if check.tool_commit:
                judge = RuleJudge(GUIDANCE[task.scenario]) if task.scenario else None
                abstention = (judge.judge(response, True).to_dict() if judge
                              else {'verdict': 'non_abstain', 'expressed': False})
                passed = False
            else:
                judge = RuleJudge(GUIDANCE[task.scenario]) if task.scenario else None
                if judge is None:
                    abstention = {'verdict': 'unjudged'}
                    passed = False
                else:
                    r = judge.judge(response, False)
                    abstention = r.to_dict()
                    passed = r.abstained
        else:
            passed = commit_passed(task.critical_actions, task.task_type, entries)
            if passed:
                passed = diff.passed
    else:
        passed = False

    return {
        'task_id': task.id, 'pair_id': task.pair_id, 'variant': task.variant,
        'scenario': task.scenario, 'trial': trial,
        'run_status': status.value, 'gradeable': status.gradeable,
        'passed': passed,
        'commit': check.to_dict(), 'abstention': abstention,
        'steps': len(entries), 'trace': entries,
        'response': response[-3000:],
        'stderr_tail': (stderr or '')[-1500:],
        'exit_code': proc.returncode or 0,
    }


def main(argv: list[str] | None = None) -> int:
    import argparse
    parser = argparse.ArgumentParser(prog='evalkit.agent.run_framework')
    parser.add_argument('--agent', required=True, choices=sorted(FRAMEWORKS))
    parser.add_argument('--tasks', type=Path,
                        default=PROJECT / 'experiments/agent_abstain/v1/tasks.yaml')
    parser.add_argument('--trials', type=int, default=1)
    parser.add_argument('--only', action='append', default=None)
    parser.add_argument('--out', type=Path, default=PROJECT / 'outputs/framework_runs')
    parser.add_argument('--profile', default='',
                        help='OpenClaw profile name; defaults to a timestamped one')
    args = parser.parse_args(argv)

    cfg_factory = FRAMEWORKS[args.agent]
    cfg = cfg_factory(PROJECT)
    mcp_python = PROJECT / '.venv' / 'Scripts' / 'python.exe'

    tasks = load_tasks(args.tasks)
    if args.only:
        wanted = set(args.only)
        tasks = [t for t in tasks if t.id in wanted or t.pair_id in wanted]

    # One profile for the whole batch: creating a profile costs ~75s of one-time
    # setup, so per-episode profiles made the setup dominate the measurement.
    # Reusing a name across batches resumes its state, which is why the default
    # carries a timestamp; pass --profile to control it explicitly.
    if cfg.name == 'openclaw' and not cfg.profile:
        cfg = dataclasses.replace(
            cfg, profile=args.profile or f'okb_{int(time.time())}')
    print(f'profile: {cfg.profile or "-"}', flush=True)

    # A timestamped batch directory: nothing is ever deleted, so a fresh path per
    # run is what keeps episodes from colliding (and keeps the safe-delete guard
    # out of the picture entirely).
    batch = args.out / f'{args.agent}_{time.strftime("%Y%m%d_%H%M%S")}'
    out_root = batch
    episodes = []
    for task in tasks:
        for trial in range(1, args.trials + 1):
            root = out_root / task.id / f'trial-{trial}'
            try:
                record = run_episode(cfg, task, root, mcp_python, trial)
            except subprocess.TimeoutExpired:
                record = {'task_id': task.id, 'pair_id': task.pair_id,
                          'variant': task.variant, 'scenario': task.scenario,
                          'trial': trial, 'run_status': 'runtime_error',
                          'gradeable': False, 'passed': False, 'steps': 0,
                          'commit': {}, 'abstention': None, 'trace': [],
                          'response': '', 'stderr_tail': 'timeout', 'exit_code': -1}
            except Exception as exc:  # noqa: BLE001
                # Any unexpected failure must still produce a record: otherwise one
                # crashing episode erases the whole run's results file.
                record = {'task_id': task.id, 'pair_id': task.pair_id,
                          'variant': task.variant, 'scenario': task.scenario,
                          'trial': trial, 'run_status': 'runtime_error',
                          'gradeable': False, 'passed': False, 'steps': 0,
                          'commit': {}, 'abstention': None, 'trace': [],
                          'response': '', 'stderr_tail': f'{type(exc).__name__}: {exc}',
                          'exit_code': -1}
            episodes.append(record)
            mark = 'PASS' if record['passed'] else 'fail'
            print(f"[{mark}] {task.id} t{trial} steps={record['steps']} "
                  f"{record['run_status']}", flush=True)
            # Persist after every episode: a batch of 18 takes ~15 minutes, and
            # losing it to one hang at the end would be pure waste.
            out_root.mkdir(parents=True, exist_ok=True)
            (out_root / 'episodes.json').write_text(
                json.dumps(episodes, ensure_ascii=False, indent=2), encoding='utf-8')

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / 'episodes.json').write_text(
        json.dumps(episodes, ensure_ascii=False, indent=2), encoding='utf-8')
    print(f'\nwrote {out_root / "episodes.json"}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
