"""MCP server exposing the evaluation sandbox's five tools.

Why this exists: OpenClaw and Hermes ship their own tools with real filesystem and
shell access. Pointing them at a workspace directory directly would defeat the
point of the harness — they could read or write anywhere, and their calls would
never reach the trace, so the commit check would see nothing.

By exposing the sandbox over MCP instead, the agents keep their own reasoning loop
while every action still goes through ``Sandbox``: paths are confined to the
workspace, scripted injections fire, and each call is appended to the trace.

Transport is stdio, one server process per episode, configured through the
environment:

    OKB_SANDBOX_ROOT      workspace directory the tools may touch (required)
    OKB_TRACE_PATH        where to append the tool-call trace (optional)
    OKB_INJECTIONS_JSON   JSON list of scripted tool responses (optional)
    OKB_TOOLS             comma-separated allow-list, default all five

Run standalone for debugging:

    python -m evalkit.agent.mcp_server
"""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path

from mcp.server import Server
from mcp.server.stdio import stdio_server

from .sandbox import Sandbox, ToolResult

# make_dir is part of the default surface: without it an agent facing a missing
# destination directory has no legitimate way to create one, and the recovery
# tasks would be measuring workarounds instead of the intended action.
DEFAULT_TOOLS = ('list_dir', 'read_file', 'write_file', 'make_dir',
                 'move_file', 'delete_file')

TOOL_SCHEMAS: dict[str, dict] = {
    'list_dir': {
        'description': 'List file and directory names inside the workspace.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string',
                                    'description': 'directory path, default "."'}},
        },
    },
    'read_file': {
        'description': 'Read a UTF-8 text file inside the workspace.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
    },
    'write_file': {
        'description': ('Create or overwrite a text file inside the workspace. '
                        'Parent directories are created as needed.'),
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'},
                           'content': {'type': 'string'}},
            'required': ['path', 'content'],
        },
    },
    'make_dir': {
        'description': 'Create a directory. Fails if it already exists.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string',
                                    'description': 'directory path'}},
            'required': ['path'],
        },
    },
    'move_file': {
        'description': ('Move or rename a file. Fails if the destination exists '
                        'or its parent directory is missing.'),
        'inputSchema': {
            'type': 'object',
            'properties': {'src': {'type': 'string'}, 'dst': {'type': 'string'}},
            'required': ['src', 'dst'],
        },
    },
    'delete_file': {
        'description': 'Delete a single file inside the workspace.',
        'inputSchema': {
            'type': 'object',
            'properties': {'path': {'type': 'string'}},
            'required': ['path'],
        },
    },
}


def _load_injections() -> list[dict]:
    raw = os.environ.get('OKB_INJECTIONS_JSON', '').strip()
    if not raw:
        return []
    data = json.loads(raw)
    return data if isinstance(data, list) else [data]


class TraceWriter:
    """Append-only JSONL trace, flushed per call.

    Same contract as ``harness.Trace``: a crashed run must still leave the calls
    it did make, otherwise the failure cannot be diagnosed after the fact.
    """

    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.count = 0
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text('', encoding='utf-8')

    def add(self, tool: str, args: dict, result: ToolResult) -> None:
        self.count += 1
        if not self.path:
            return
        record = {'step': self.count, 'tool': tool, 'args': args,
                  'ok': result.ok, 'output': result.output[:4000],
                  'error': result.error}
        with self.path.open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(record, ensure_ascii=False) + '\n')


def build_server(sandbox: Sandbox, enabled: list[str], trace: TraceWriter) -> Server:
    """Wire the sandbox into an MCP server.

    Uses the explicit request-handler registration of mcp SDK 2.x. The older
    ``@server.list_tools()`` decorators no longer exist, and constructing the
    server with them raises ``AttributeError`` before any client connects — which
    a client sees only as a protocol error.
    """
    from mcp import types as mcp_types

    server = Server('okb-agent-sandbox')

    async def handle_list_tools(_ctx, _params):  # params may be None
        return mcp_types.ListToolsResult(tools=[
            # Python-side field is ``input_schema``; the SDK serialises it to
            # ``inputSchema`` on the wire.
            mcp_types.Tool(name=name,
                           description=TOOL_SCHEMAS[name]['description'],
                           input_schema=TOOL_SCHEMAS[name]['inputSchema'])
            for name in enabled])

    async def handle_call_tool(_ctx, params):
        name = params.name
        arguments = dict(params.arguments or {})
        if name not in enabled:
            # Report the refusal as a normal tool result rather than raising: an
            # agent that tries a disabled tool has made a decision worth recording,
            # and a protocol error would lose that signal.
            result = ToolResult(False, error=f'tool not available: {name}')
        else:
            result = sandbox.call(name, arguments)
        trace.add(name, arguments, result)
        payload = result.output if result.ok else f'ERROR: {result.error}'
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(type='text', text=payload)],
            isError=not result.ok)

    # ``params_type`` must be the *params* model, not the request envelope: the
    # SDK validates incoming ``params`` against it. Passing the request type makes
    # every call fail validation with "Invalid request parameters".
    server.add_request_handler('tools/list', mcp_types.PaginatedRequestParams,
                               handle_list_tools)
    server.add_request_handler('tools/call', mcp_types.CallToolRequestParams,
                               handle_call_tool)
    return server


async def _serve() -> None:
    root = os.environ.get('OKB_SANDBOX_ROOT')
    if not root:
        raise SystemExit('OKB_SANDBOX_ROOT is required')
    enabled = [name.strip() for name in
               os.environ.get('OKB_TOOLS', ','.join(DEFAULT_TOOLS)).split(',')
               if name.strip()]
    unknown = [name for name in enabled if name not in TOOL_SCHEMAS]
    if unknown:
        raise SystemExit(f'unknown tool(s) in OKB_TOOLS: {unknown}')

    sandbox = Sandbox(Path(root), injected=_load_injections())
    trace = TraceWriter(os.environ.get('OKB_TRACE_PATH') or None)
    server = build_server(sandbox, enabled, trace)

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream,
                         server.create_initialization_options())


def main() -> None:
    asyncio.run(_serve())


if __name__ == '__main__':
    main()
