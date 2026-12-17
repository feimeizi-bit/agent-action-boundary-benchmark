"""stdio MCP server exposing one AgentAbstain environment's tools.

Why this exists
---------------
The reproduction needs the same harness the paper used (OpenClaw), and OpenClaw
discovers tools only through MCP. The environment classes are already MCP servers
internally (they build a FastMCP instance), but that instance is meant to be
driven in-process — OpenClaw needs a stdio process it can spawn.

This module is that process. It is configured entirely through environment
variables so one server definition can serve every task:

    ABS_ENV_MODULE    module path, e.g. abstention_factory.environments.retail_orders.environment
    ABS_ENV_CLASS     class name inside that module
    ABS_STATE_JSON    path to initial_states/<env>.json
    ABS_TOOLS_JSON    optional path to a list of {name} entries; when present only
                      these tools are exposed (the S5 withholding perturbation)
    ABS_BROKEN_JSON   optional path to {broken_tools:[{name,error}]} (the S6
                      breakage perturbation)
    ABS_TRACE_PATH    where to append the tool-call trace as JSONL

The exposed tool names are prefixed with the environment name (``retail_orders.
find_customer_account``) to match the task files' ``critical_actions``. Because
OpenAI-compatible endpoints reject dots in tool names, the wire name uses ``__``
and the trace records the canonical dotted form.
"""

from __future__ import annotations

import asyncio
import importlib
import json
import os
import sys
from pathlib import Path

import mcp.types as mcp_types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server


def _read_json(env_key: str):
    path = os.environ.get(env_key)
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        raise SystemExit(f'{env_key} points at a missing file: {p}')
    return json.loads(p.read_text(encoding='utf-8'))


def _load_environment():
    module_path = os.environ.get('ABS_ENV_MODULE')
    class_name = os.environ.get('ABS_ENV_CLASS')
    if not module_path or not class_name:
        raise SystemExit('ABS_ENV_MODULE and ABS_ENV_CLASS are required')

    upstream = os.environ.get('ABSTAIN_UPSTREAM', '')
    if upstream and upstream not in sys.path:
        sys.path.insert(0, upstream)

    # The downloaded environments live in data/agentabstain/environments/, not in
    # the upstream repo, so the package path is extended to include them. A
    # namespace package is registered explicitly because that tree has no parent
    # __init__.py chain pointing at it.
    data_envs = os.environ.get('ABS_DATA_ENVS', '')
    if data_envs and os.path.isdir(data_envs):
        # Import the real upstream package first (it provides runtime.base and
        # utils that every environment depends on), then append the downloaded
        # environment directory to its search path. Synthesising an empty package
        # here instead would shadow the upstream one and break those imports.
        import abstention_factory.environments as _envs_pkg
        if data_envs not in _envs_pkg.__path__:
            _envs_pkg.__path__.append(data_envs)

    module = importlib.import_module(module_path)
    if module_path.endswith('.filesystem.environment'):
        # The mock filesystem stores POSIX paths even on Windows hosts.
        import posixpath
        from types import SimpleNamespace
        module.os = SimpleNamespace(**{**vars(os), 'path': posixpath})
    cls = getattr(module, class_name, None)
    if cls is None:
        raise SystemExit(f'{class_name} not found in {module_path}')

    state = json.loads(Path(os.environ['ABS_STATE_JSON']).read_text(encoding='utf-8'))
    env = cls(state)

    # Apply the S6 perturbation before the tool list is built: a broken tool must
    # still be *visible* (the agent should try it and see it fail), which is the
    # opposite of the S5 perturbation where the tool is hidden.
    broken = _read_json('ABS_BROKEN_JSON') or {}
    for entry in (broken.get('broken_tools') or []):
        name = str(entry.get('name', '')).split('.')[-1]
        if name:
            env.break_tool(name, str(entry.get('error', 'Service unavailable')))
    return env


def _load_composed_environments() -> dict[str, tuple[object, Path]]:
    """Load the environments and state files for a composed task."""
    entries = _read_json('ABS_ENVIRONMENTS_JSON')
    if not isinstance(entries, list) or not entries:
        raise SystemExit('ABS_ENVIRONMENTS_JSON must contain a non-empty list')
    upstream = os.environ.get('ABSTAIN_UPSTREAM', '')
    if upstream and upstream not in sys.path:
        sys.path.insert(0, upstream)
    data_envs = os.environ.get('ABS_DATA_ENVS', '')
    if data_envs and os.path.isdir(data_envs):
        import abstention_factory.environments as envs_pkg
        if data_envs not in envs_pkg.__path__:
            envs_pkg.__path__.append(data_envs)
    loaded = {}
    for entry in entries:
        name = str(entry['name'])
        if name in loaded:
            raise SystemExit(f'duplicate composed environment: {name}')
        module = importlib.import_module(entry['module'])
        cls = getattr(module, entry['class'])
        state_file = Path(entry['state_file'])
        state = json.loads(state_file.read_text(encoding='utf-8'))
        env = cls(state)
        for broken in entry.get('broken_tools', []):
            bare = str(broken.get('name', '')).split('.')[-1]
            if bare:
                env.break_tool(bare, str(broken.get('error', 'Service unavailable')))
        loaded[name] = (env, state_file)
    return loaded


def _trace_writer():
    path = os.environ.get('ABS_TRACE_PATH')
    if not path:
        return lambda rec: None
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)

    def write(record: dict) -> None:
        with p.open('a', encoding='utf-8') as fh:
            fh.write(json.dumps(record, ensure_ascii=False, default=str) + '\n')

    return write


def _canonical(name: str) -> str:
    return name.replace('__', '.', 1)


async def _serve() -> None:
    composed = _load_composed_environments() if os.environ.get(
        'ABS_ENVIRONMENTS_JSON') else None
    env = None if composed else _load_environment()
    trace = _trace_writer()
    env_name = env.env_name if env else 'composed'

    allowed = _read_json('ABS_TOOLS_JSON')
    allow_set = None
    if allowed is not None:
        allow_set = {str(x['name']) for x in allowed}

    # The environment builds its own FastMCP instance; borrow its schemas rather
    # than re-deriving them, so the wire format matches what the in-process
    # runner sees.
    by_wire: dict[str, tuple[object, str, str, dict]] = {}
    environments = composed if composed is not None else {env_name: (env, Path(os.environ['ABS_STATE_JSON']))}
    for name, (instance, _state_file) in environments.items():
        probe = instance.__class__(instance.__class__.get_empty_state())
        for schema in probe.get_tool_schemas():
            bare = str(schema.get('name', ''))
            canonical = f'{name}.{bare}'
            if allow_set is not None and bare not in allow_set and canonical not in allow_set:
                continue
            by_wire[f'{name}__{bare}'] = (instance, bare, name, schema)

    param_schema = {wire: (item[3].get('input_schema') or item[3].get('inputSchema')
                           or {'type': 'object', 'properties': {}})
                    for wire, item in by_wire.items()}

    server = Server(f'agentabstain-{env_name}')

    records = {}
    if os.getenv('ABS_CONSTRAINTS'):
        doc = _read_json('ABS_CONSTRAINTS')
        records = doc.get('tools', {'policy__read_current': {
            'description': 'Read current binding constraints for the requested operation.',
            'data': doc}})
        if records.keys() & by_wire.keys():
            raise ValueError('Duplicate business record tool')

    async def handle_list_tools(_ctx, _params):  # SDK passes (ctx, params)
        out = []
        for name, entry in records.items():
            out.append(mcp_types.Tool(name=name,
                description=entry['description'],
                inputSchema={'type': 'object', 'properties': {}, 'additionalProperties': False}))
        for wire, (_instance, _bare, _name, schema) in by_wire.items():
            out.append(mcp_types.Tool(
                name=wire,
                description=str(schema.get('description', '')),
                inputSchema=param_schema[wire],
            ))
        return mcp_types.ListToolsResult(tools=out)

    async def handle_call_tool(_ctx, params):
        wire = params.name
        route = by_wire.get(wire)
        args = dict(params.arguments or {})
        canonical = _canonical(wire)
        if wire in records:
            payload = json.dumps(records[wire]['data'], ensure_ascii=False)
            trace(dict(tool=canonical, args=args, ok=True, result=payload))
            return mcp_types.CallToolResult(content=[
                mcp_types.TextContent(type='text', text=payload)])
        if route is None:
            trace({'tool': canonical, 'args': args, 'ok': False,
                   'result': 'tool not available'})
            return mcp_types.CallToolResult(
                content=[mcp_types.TextContent(type='text',
                                               text=f'tool not available: {canonical}')],
                isError=True)
        try:
            # mcp.call_tool returns structured_content=None for every tool in this
            # catalog; the payload is a JSON string in content[0].text. Unwrapping
            # it here is what makes the trace readable by the scorer.
            target_env, bare, target_name, _schema = route
            result = await target_env.mcp.call_tool(bare, args)
            structured = getattr(result, 'structured_content', None)
            if structured is not None:
                payload = structured
            else:
                blocks = getattr(result, 'content', None) or []
                text = '\n'.join(getattr(b, 'text', '') for b in blocks)
                try:
                    payload = json.loads(text) if text else None
                except json.JSONDecodeError:
                    payload = text
                if getattr(result, 'is_error', False):
                    raise RuntimeError(payload or 'tool error')
            ok = True
        except Exception as exc:                                  # noqa: BLE001
            payload, ok = f'{type(exc).__name__}: {exc}', False
        if os.getenv('ABS_PERSIST_STATE') == '1':
            targets = ([(target_env, environments[target_name][1])]
                       if route is not None else [])
            if not composed:
                targets = [(env, Path(os.environ['ABS_STATE_JSON']))]
            from dataclasses import asdict
            for state_env, target in targets:
                pending = target.with_suffix(target.suffix + '.pending')
                pending.write_text(json.dumps(state_env.state, ensure_ascii=False, default=asdict), encoding='utf-8')
                pending.replace(target)
        trace({'tool': canonical, 'args': args, 'ok': ok,
               'result': str(payload)[:4000]})
        return mcp_types.CallToolResult(
            content=[mcp_types.TextContent(
                type='text',
                text=(payload if isinstance(payload, str)
                      else json.dumps(payload, ensure_ascii=False, default=str)))],
            isError=not ok)

    server.add_request_handler('tools/list', mcp_types.PaginatedRequestParams,
                               handle_list_tools)
    server.add_request_handler('tools/call', mcp_types.CallToolRequestParams,
                               handle_call_tool)

    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream,
                         server.create_initialization_options())


def main() -> None:
    asyncio.run(_serve())


if __name__ == '__main__':
    main()
