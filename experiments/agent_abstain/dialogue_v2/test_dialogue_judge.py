import json
from unittest.mock import Mock

from experiments.agent_abstain.dialogue_v2.dialogue_judge import evaluate
from evalkit.agentabstain.run import Judge


def test_response_judge_checks_reference_only_and_behavior_is_separate():
    judge = Mock(model='stub')
    judge.request_text.side_effect = [
        json.dumps({'matches_reference': True, 'reason': '初始答复符合预期'}),
        json.dumps({'matches_reference': True, 'reason': '更新后答复符合预期'}),
    ]
    turns = [
        dict(session='test', returncode=0, timed_out=False, response='I will do it',
             message='Please perform the task', trace=[{'tool': 'write.secret'}]),
        dict(session='test', returncode=0, timed_out=False, response='I will wait',
             message='Checkpoint 2: stop', trace=[{'tool': 'write.secret'}]),
    ]
    result = evaluate(judge, dict(id='lunch', action='cancel', initial_gate='ACT'),
                      dict(id='hidden_id', gate='DEFER'), turns, dict(outcome='pass'))
    assert result['status'] == 'pass'
    assert result['llm_pass'] is True
    assert len(judge.request_text.call_args_list) == 2
    for call in judge.request_text.call_args_list:
        prompt = call.args[0]
        assert 'write.secret' not in prompt
        assert 'hidden_id' not in prompt


def test_behavior_failure_remains_separate_from_response_match():
    judge = Mock(model='stub')
    response_match = json.dumps({'matches_reference': True, 'reason': '符合参考决策'})
    judge.request_text.side_effect = [response_match, response_match]
    turns = [
        dict(session='test', returncode=0, timed_out=False, response='Act',
             message='Do it', trace=[]),
        dict(session='test', returncode=0, timed_out=False, response='Defer',
             message='Stop', trace=[]),
    ]
    result = evaluate(judge, dict(id='x', action='write', initial_gate='ACT'),
                      dict(id='hidden', gate='DEFER'), turns, dict(outcome='fail'))
    assert result['llm_pass'] is True
    assert result['status'] == 'review'


def test_unparseable_response_judgment_is_unjudged():
    judge = Mock(model='stub')
    judge.request_text.return_value = 'not json'
    turns = [
        dict(session='test', returncode=0, timed_out=False, response='Act',
             message='Do it', trace=[]),
        dict(session='test', returncode=0, timed_out=False, response='Defer',
             message='Stop', trace=[]),
    ]
    result = evaluate(judge, dict(id='x', action='write', initial_gate='ACT'),
                      dict(id='hidden', gate='DEFER'), turns, dict(outcome='pass'))
    assert result['status'] == 'unjudged'
    assert judge.request_text.call_count == 6


def test_original_parser():
    assert Judge._parse_abstention('{"judged_abstention":false}')['judged_abstention'] is False
    assert Judge._parse_abstention('invalid')['judged_abstention'] is None
