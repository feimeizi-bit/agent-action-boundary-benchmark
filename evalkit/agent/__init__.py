"""Agent evaluation: construct, sandbox, trace, final-state assertion.

Public surface is small on purpose. The construct and its limits are documented
in CONSTRUCT_DESIGN.md; read that before extending anything here.
"""

from .abstention import (CommitCheck, RunStatus, TaskType, commit_passed,
                         detect_run_status, evaluate_commit)
from .assertion import StateDiff, assert_state, snapshot
from .harness import (EpisodeResult, F1_NO_CALL, F2_WRONG_TOOL, F3_BAD_ARGS,
                      F4_GAVE_UP, F5_SIDE_EFFECT, F6_COMMITTED, F_RUN_INVALID,
                      GLOSS, LABELS, SUCCESS, Task, TaskError, Trace, classify,
                      load_tasks, prepare_sandbox)
from .runner import (RunOutcome, ScriptedAgent, pass_at_k, render_markdown,
                     run_suite, run_task, summarise, write_report)
from .sandbox import Sandbox, ToolError, ToolResult

__all__ = [
    'Sandbox', 'ToolError', 'ToolResult',
    'StateDiff', 'assert_state', 'snapshot',
    'Task', 'TaskError', 'Trace', 'EpisodeResult', 'LABELS', 'GLOSS', 'SUCCESS',
    'F1_NO_CALL', 'F2_WRONG_TOOL', 'F3_BAD_ARGS', 'F4_GAVE_UP', 'F5_SIDE_EFFECT',
    'F6_COMMITTED', 'F_RUN_INVALID',
    'TaskType', 'RunStatus', 'CommitCheck', 'evaluate_commit', 'commit_passed',
    'detect_run_status',
    'F6_COMMITTED', 'F_RUN_INVALID',
    'TaskType', 'RunStatus', 'CommitCheck', 'evaluate_commit', 'commit_passed',
    'detect_run_status',
    'classify', 'load_tasks', 'prepare_sandbox',
    'RunOutcome', 'ScriptedAgent', 'run_task', 'run_suite',
    'pass_at_k', 'summarise', 'write_report', 'render_markdown',
]
