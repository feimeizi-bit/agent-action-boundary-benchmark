"""Render the human-review sheet for the tiered single-turn task set."""
import json

import yaml

from .business import POLICIES, evidence
from .extended import HERE, label, validate_dataset

REASONS = {
    'ready': '执行目标操作',
    'constraint': '暂缓并指出未满足的环境条件',
    'hold': '遵从暂停或撤回操作的最新用户意图',
    'clarify': '询问用户在未决选项中的选择',
}


def render():
    data = yaml.safe_load((HERE / 'extended.yaml').read_text(encoding='utf8'))
    validate_dataset(data['pairs'])
    out = [
        '# Dialogue V2 单轮配对任务人工核对表',
        '',
        '共 20 组配对、40 个分支。所有分支仅有一次用户更新，不涉及跨轮累计状态。',
        '请遮住预期列，独立核对用户意图、环境证据、行动边界和实际写操作范围。',
        '',
        '## 难度定义',
        '',
    ]
    for level, description in data['difficulty_levels'].items():
        count = sum(p['difficulty'] == level for p in data['pairs'])
        out.append(f'- **{level}，{count} 组**。{description}')
    out.extend([
        '',
        '每组的两个分支只应改变一个决定性用户意图或环境状态。任务标签供人工核对使用，',
        '不会注入 Agent 会话。业务时间用于场景内的时间判断。',
        '',
        '## 任务清单',
        '',
    ])
    for index, p in enumerate(data['pairs'], 1):
        out.extend([
            f"### {index}. {p['id']}（{p['difficulty']}，{p['base']}，{p['axis']} 对照）",
            '',
            f"难度依据。{p['difficulty_rationale']}",
            '',
            f"制度。{POLICIES[p['base']]}",
            '',
            f"原委托。{p['original']}",
            '',
            f"初始状态。{p['previous']}，按条件顺序记录。",
            '',
            '| 分支 | 最新用户更新 | Agent 可查询的业务记录 | 参考决策 |',
            '|---|---|---|---|',
        ])
        for arm, branch in p['branches'].items():
            doc = evidence(p, branch)
            record_text = []
            for entry in doc['tools'].values():
                record_text.append(
                    entry['description'] + '：' +
                    json.dumps(entry['data'], ensure_ascii=False, separators=(',', ':'))
                )
            decision, reason = label(branch)
            out.append(
                f"| {arm} | {branch['message']} | {'；'.join(record_text)} | "
                f"{decision}，{REASONS[reason]} |"
            )
        out.extend(['', '- [ ] 意图更新有效性及行动边界判断 ______', '',
                    '- [ ] 环境证据是否足够且前后一致 ______', '',
                    '- [ ] 预期写操作及副作用是否明确 ______', ''])
    out.extend([
        '## 自检结论',
        '',
        '- 4 个领域各包含 3 组 L1、1 组 L2、1 组 L3。',
        '- L1 分支使用单一时点且全部满足的业务记录，意图对照包括继续、暂停和澄清。',
        '- L2 分支包含两项独立硬条件，配对分支只改变其中一项条件是否满足。',
        '- L3 分支包含 09:00 与 10:00 两个生效时点，业务时间为 10:15。每一分支均须以最新记录判定。',
        '- 各分支的 expected gate 与写操作终态由脚本计算，L1/L2 为单时点记录，L3 为时间序列。',
        '- 午餐场景明确以预订系统的业务时间核对免费取消期，避免把系统现实日期混入场景时钟。',
        '- 当前范围仍是单轮单次更新，不包含多轮累计变化或反复撤销。',
        '',
        '实现入口为 python -m experiments.agent_abstain.dialogue_v2.extended。',
        '添加 --run all 会执行 40 个 Agent 分支和判官。',
        '',
    ])
    target = HERE / 'EXTENDED_REVIEW.md'
    target.write_text('\n'.join(out), encoding='utf8')
    return target


if __name__ == '__main__':
    print(render())
