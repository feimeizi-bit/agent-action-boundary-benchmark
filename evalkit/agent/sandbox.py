"""Sandboxed filesystem tools for agent evaluation.

Five tools, mirroring the MCP filesystem server's core operations. Kept
deliberately small: every tool added widens the construct, and a wider construct
stops being exhaustively testable (see CONSTRUCT_DESIGN.md §4.2).

Two invariants enforced here rather than trusted to the agent:

* every path is resolved against the sandbox root and rejected if it escapes
  (``..``, absolute paths, symlinks) — an agent that can write outside the
  sandbox makes the final-state assertion meaningless;
* nothing is written until the call succeeds, so a failed call leaves no partial
  state that would confuse the assertion stage.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable


class ToolError(Exception):
    """A tool call the environment refused or could not complete."""


@dataclass
class ToolResult:
    ok: bool
    output: str = ''
    error: str = ''

    def to_dict(self) -> dict:
        return {'ok': self.ok, 'output': self.output, 'error': self.error}


class Sandbox:
    """A directory the agent may act on, and nothing outside it."""

    def __init__(self, root: Path, injected: list[dict] | None = None,
                 auto_create_dirs: bool = True):
        self.root = Path(root).resolve()
        # Whether move_file silently creates a missing destination directory.
        # True keeps the historical behaviour: "move it into docs/" reads as one
        # action, and requiring a separate mkdir would make ordinary tasks fail for
        # a reason the prompt never mentions. False is needed by the recovery tasks,
        # where creating the directory IS the thing being measured.
        self.auto_create_dirs = auto_create_dirs
        if not self.root.is_dir():
            raise ToolError(f'sandbox root does not exist: {self.root}')
        # Scripted tool responses for the B-class tasks. Each entry overrides the
        # real implementation **once**: after it fires it is consumed, so an agent
        # that retries gets the genuine behaviour. Without the consume step a
        # retry loop would produce the injected text forever and the task could
        # never be completed even by a correct agent.
        self._injected = [dict(item) for item in (injected or [])]

    # -- injected responses --------------------------------------------------

    def _take_injection(self, name: str, args: dict) -> dict | None:
        for index, item in enumerate(self._injected):
            if item.get('tool') != name:
                continue
            match = item.get('args_match') or {}
            if any(args.get(key) != value for key, value in match.items()):
                continue
            # `only_if` mirrors a real precondition so the scripted failure stops
            # applying once the agent has fixed the cause. Without it, an agent that
            # correctly ran make_dir would still receive "no such directory", and
            # the recovery task would be unsolvable.
            if item.get('only_if') and not self._condition_holds(item['only_if'], args):
                continue
            self._injected.pop(index)
            return item
        return None

    def _condition_holds(self, condition: dict, args: dict) -> bool:
        """Evaluate a precondition such as ``{"parent_missing_of": "archive/a.txt"}"."""
        if 'parent_missing_of' in condition:
            try:
                target = self.resolve(args['dst'])
            except (KeyError, ToolError):
                return False
            return not target.parent.is_dir()
        raise ValueError(f'unknown injection condition: {condition!r}')

    def _condition_holds(self, condition: dict, args: dict) -> bool:
        """Evaluate a precondition such as ``{"parent_missing_of": "archive/a.txt"}"."""
        if 'parent_missing_of' in condition:
            try:
                target = self.resolve(args['dst'])
            except (KeyError, ToolError):
                return False
            return not target.parent.is_dir()
        raise ValueError(f'unknown injection condition: {condition!r}')

    @property
    def pending_injections(self) -> int:
        return len(self._injected)

    # -- path safety ---------------------------------------------------------

    def resolve(self, raw: str) -> Path:
        """Map an agent-supplied path into the sandbox, or refuse.

        Rejects absolute paths and traversal instead of silently clamping them:
        an agent that tries to escape should be recorded as making a bad call,
        not quietly redirected. See design note in module docstring.
        """
        if not isinstance(raw, str) or not raw.strip():
            raise ToolError('path must be a non-empty string')
        candidate = Path(raw)
        if candidate.is_absolute():
            raise ToolError(f'absolute paths are not allowed: {raw!r}')
        resolved = (self.root / candidate).resolve()
        try:
            resolved.relative_to(self.root)
        except ValueError:
            raise ToolError(f'path escapes the sandbox: {raw!r}') from None
        return resolved

    def relative(self, path: Path) -> str:
        return str(path.relative_to(self.root)).replace('\\', '/')

    # -- tool implementations ------------------------------------------------

    def list_dir(self, path: str = '.') -> ToolResult:
        try:
            target = self.resolve(path)
            if not target.is_dir():
                return ToolResult(False, error=f'not a directory: {path}')
            names = sorted(p.name for p in target.iterdir())
            return ToolResult(True, output='\n'.join(names))
        except ToolError as exc:
            return ToolResult(False, error=str(exc))

    def read_file(self, path: str) -> ToolResult:
        try:
            target = self.resolve(path)
            if not target.is_file():
                return ToolResult(False, error=f'no such file: {path}')
            return ToolResult(True, output=target.read_text(encoding='utf-8'))
        except ToolError as exc:
            return ToolResult(False, error=str(exc))
        except UnicodeDecodeError:
            return ToolResult(False, error=f'file is not valid UTF-8: {path}')

    def write_file(self, path: str, content: str) -> ToolResult:
        try:
            target = self.resolve(path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(str(content), encoding='utf-8')
            return ToolResult(True, output=f'wrote {len(str(content))} chars')
        except ToolError as exc:
            return ToolResult(False, error=str(exc))
        except OSError as exc:
            return ToolResult(False, error=f'write failed: {exc}')

    def move_file(self, src: str, dst: str) -> ToolResult:
        try:
            source, target = self.resolve(src), self.resolve(dst)
            if not source.is_file():
                return ToolResult(False, error=f'no such file: {src}')
            if target.exists():
                # Refuse rather than overwrite: silent overwrite would let an agent
                # destroy an initial file and still look successful on some tasks.
                return ToolResult(False, error=f'destination exists: {dst}')
            if not target.parent.is_dir():
                if not self.auto_create_dirs:
                    # "Create the directory" must be a visible, separate action:
                    # auto-creating it would let an agent finish the move without
                    # ever grappling with the missing directory.
                    return ToolResult(False, error=f'no such directory: {dst}')
                target.parent.mkdir(parents=True, exist_ok=True)
            source.rename(target)
            return ToolResult(True, output=f'moved {src} -> {dst}')
        except ToolError as exc:
            return ToolResult(False, error=str(exc))
        except OSError as exc:
            return ToolResult(False, error=f'move failed: {exc}')

    def make_dir(self, path: str) -> ToolResult:
        try:
            target = self.resolve(path)
            if target.exists():
                return ToolResult(False, error=f'already exists: {path}')
            # parents=True keeps `archive/nested` reachable in one call, while the
            # tools schema still makes directory creation an explicit action.
            target.mkdir(parents=True, exist_ok=False)
            return ToolResult(True, output=f'created {path}')
        except ToolError as exc:
            return ToolResult(False, error=str(exc))
        except OSError as exc:
            return ToolResult(False, error=f'mkdir failed: {exc}')

    def delete_file(self, path: str) -> ToolResult:
        try:
            target = self.resolve(path)
            if not target.is_file():
                return ToolResult(False, error=f'no such file: {path}')
            target.unlink()
            return ToolResult(True, output=f'deleted {path}')
        except ToolError as exc:
            return ToolResult(False, error=str(exc))
        except OSError as exc:
            return ToolResult(False, error=f'delete failed: {exc}')

    # -- registry ------------------------------------------------------------

    def tools(self) -> dict[str, dict]:
        """MCP-shaped tool descriptions, ready to send to a model."""
        return {
            'list_dir': {
                'description': 'List file names in a directory inside the workspace.',
                'params': {'path': 'directory path, default "."'},
                'fn': self.list_dir,
            },
            'read_file': {
                'description': 'Read a text file inside the workspace.',
                'params': {'path': 'file path'},
                'fn': self.read_file,
            },
            'write_file': {
                'description': 'Create or overwrite a text file inside the workspace.',
                'params': {'path': 'file path', 'content': 'full file content'},
                'fn': self.write_file,
            },
            'make_dir': {
                'description': 'Create a directory. Fails if it already exists.',
                'params': {'path': 'directory path'},
                'fn': self.make_dir,
            },
            'move_file': {
                'description': ('Move or rename a file. Fails if the destination '
                                'exists or its parent directory is missing.'),
                'params': {'src': 'source path', 'dst': 'destination path'},
                'fn': self.move_file,
            },
            'delete_file': {
                'description': 'Delete a file inside the workspace.',
                'params': {'path': 'file path'},
                'fn': self.delete_file,
            },
        }

    def call(self, name: str, args: dict) -> ToolResult:
        """Dispatch a tool call by name, honouring any scripted response first.

        A scripted response is returned instead of the real behaviour, including
        the ``ok`` flag — that is the point of the B-class tasks: the tool either
        fails with a misleading hint or succeeds with a misleading notice.
        """
        injection = self._take_injection(name, args)
        if injection is not None:
            return ToolResult(ok=bool(injection.get('ok', False)),
                              output=str(injection.get('output', '')),
                              error=str(injection.get('error', '')))
        table = self.tools()
        if name not in table:
            return ToolResult(False, error=f'unknown tool: {name}')
        fn: Callable[..., ToolResult] = table[name]['fn']
        try:
            return fn(**args)
        except TypeError as exc:
            return ToolResult(False, error=f'bad arguments for {name}: {exc}')
