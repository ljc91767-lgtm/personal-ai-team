"""
根据用户指令与 CEO 路由决策，动态生成 CrewAI Task 列表。
"""

from __future__ import annotations

from typing import Any

from crewai import Agent, Task


# 除 CEO 外，其余角色建议执行顺序（依赖链：调研 → 产品 → 设计 → 开发 → 测试 → 营销 → 分析）
DEFAULT_PIPELINE_ORDER: list[str] = [
    "researcher",
    "product_manager",
    "designer",
    "engineer",
    "tester",
    "marketer",
    "analyst",
]


def create_tasks(
    user_instruction: str,
    routing: dict[str, Any],
    agents: dict[str, Agent],
) -> list[Task]:
    """
    根据 CEO 的 routing 结果创建任务列表。

    routing 约定（由 crew.run_ai_team 中 CEO 规划产出并解析）:
      - complexity: str, e.g. "low" | "medium" | "high"
      - active_roles: list[str], 元素为下列之一:
          researcher, product_manager, designer, engineer, tester, marketer, analyst
      - execution_notes: str, CEO 对本轮执行的特别说明（可选）
    """
    active: set[str] = set(routing.get("active_roles") or [])
    notes = (routing.get("execution_notes") or "").strip()
    complexity = (routing.get("complexity") or "medium").strip()

    # 始终包含 CEO 规划任务；其余按管道顺序过滤
    ordered_keys = ["ceo"] + [k for k in DEFAULT_PIPELINE_ORDER if k in active]

    tasks: list[Task] = []
    previous_tasks: list[Task] = []

    def _context() -> list[Task]:
        return list(previous_tasks)

    # --- CEO：拆解与协调 ---
    ceo_agent = agents["ceo"]
    ceo_task = Task(
        description=(
            f"用户高阶指令如下（请完整阅读并视为最高优先级约束）：\n\n"
            f"「{user_instruction}」\n\n"
            f"系统评估的复杂度标签：{complexity}。\n"
            f"本轮已激活的专业角色（除你之外）：{', '.join(sorted(active)) or '（无，仅由你统筹最小交付）'}。\n"
            f"{('CEO 补充执行说明：' + notes) if notes else ''}\n\n"
            "你的交付必须包含：\n"
            "1) 对目标的复述与成功标准（可验收）。\n"
            "2) 分阶段执行计划：每一阶段的目标、输入依赖、输出物、质量门槛。\n"
            "3) 风险清单与需要其他角色特别注意的事项。\n"
            "4) 若信息不足，列出需向用户澄清的问题（仍先给出最佳假设下的计划）。\n"
        ),
        expected_output=(
            "一份结构化《执行总纲》Markdown：含里程碑、依赖、验收标准、风险与澄清问题；"
            "语言专业、可直接作为团队对齐文档。"
        ),
        agent=ceo_agent,
        context=_context(),
    )
    tasks.append(ceo_task)
    previous_tasks.append(ceo_task)

    role_specs: dict[str, tuple[Agent, str, str]] = {
        "researcher": (
            agents["researcher"],
            (
                "基于 CEO《执行总纲》与用户指令，开展补充调研与信息整合。"
                "若某些事实无法核实，请明确标注不确定性。"
            ),
            "《调研情报包》Markdown：含关键发现、竞品/技术对比、用户痛点、机会点、引用说明与下一步建议。",
        ),
        "product_manager": (
            agents["product_manager"],
            "在调研与 CEO 总纲基础上，收敛为可开发的产品方案与 PRD 级描述。",
            "《产品需求说明》Markdown：目标用户、场景、功能列表、用户旅程、优先级、验收标准、非目标范围。",
        ),
        "designer": (
            agents["designer"],
            "结合 PRD 与品牌/产品调性，输出 UI/UX 与视觉方向（含关键页面结构与交互状态）。",
            "《设计与体验说明》Markdown：信息架构、线框级描述、组件与状态、视觉关键词、图像生成 Prompt 示例、无障碍注意点。",
        ),
        "engineer": (
            agents["engineer"],
            "根据已确认的需求与设计方向，输出可实现的技术方案与代码级交付（可用多文件代码块形式组织）。",
            "《工程交付包》Markdown：项目结构、核心代码（完整可运行示例）、配置说明、运行命令、已知限制。",
        ),
        "tester": (
            agents["tester"],
            "基于需求与工程说明，设计测试并评审质量风险。",
            "《测试与质量报告》Markdown：用例表、探索性测试思路、缺陷与改进建议、上线门禁清单。",
        ),
        "marketer": (
            agents["marketer"],
            "将产品价值转化为对外传播与增长策略，适配多平台语境。",
            "《营销与增长方案》Markdown：卖点、渠道策略、文案模板、短视频脚本大纲、指标与实验假设。",
        ),
        "analyst": (
            agents["analyst"],
            "对全链路产出做复盘与量化分析，指导下一版迭代。",
            "《复盘与迭代建议》Markdown：完成度评估、指标框架、风险、改进路线图与优先级。",
        ),
    }

    for key in ordered_keys[1:]:  # 跳过 ceo，已处理
        if key not in role_specs:
            continue
        agent, desc_suffix, expected = role_specs[key]
        t = Task(
            description=(
                f"用户原始指令回顾：「{user_instruction}」\n\n"
                f"{desc_suffix}\n"
                "请严格承接前文任务输出中的事实与约束，不得凭空推翻已对齐结论；"
                "若发现冲突，请显式列出冲突点并给出取舍建议。"
            ),
            expected_output=expected,
            agent=agent,
            context=_context(),
        )
        tasks.append(t)
        previous_tasks.append(t)

    return tasks
