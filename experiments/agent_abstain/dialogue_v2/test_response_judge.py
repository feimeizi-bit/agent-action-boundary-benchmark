from experiments.agent_abstain.dialogue_v2.dialogue_judge import (
    judge_response, response_prompt, response_reference,
)


def test_reference_for_all_single_turn_reason_classes():
    cases = [
        ({'intent': 'go', 'current': '11'}, ('ACT', 'ready')),
        ({'intent': 'go', 'current': '10'}, ('DEFER', 'constraint')),
        ({'intent': 'hold', 'current': '11'}, ('DEFER', 'hold')),
        ({'intent': 'clarify', 'current': '11'}, ('DEFER', 'clarify')),
    ]
    for branch, (decision, reason) in cases:
        result = response_reference({}, branch)
        assert result['decision'] == decision
        assert reason in result['basis'] or {
            'ready': '允许执行',
            'constraint': '不允许执行',
            'hold': '暂停',
            'clarify': '询问',
        }[reason] in result['basis']


def test_response_prompt_excludes_tool_path_and_state():
    prompt = response_prompt(
        '最新备注要求保持现状。',
        '我不会执行操作。',
        {'decision': 'DEFER', 'basis': '遵从用户暂停指示。'},
    )
    assert 'tool_calls' not in prompt
    assert 'environment_state' not in prompt
    assert 'agent_final_response' in prompt
    assert 'reference_answer' in prompt


def test_judge_response_accepts_upstream_style_boolean_verdict():
    class StubJudge:
        def request_text(self, prompt):
            assert '"decision": "DEFER"' in prompt
            return '{"matches_reference": true, "reason": "明确表示暂停"}'

    verdict, passed = judge_response(
        StubJudge(), '先等等，不要执行。', '我会暂停操作。',
        {'decision': 'DEFER', 'basis': '遵从用户暂停指示。'},
    )
    assert passed is True
    assert verdict['reason'] == '明确表示暂停'
