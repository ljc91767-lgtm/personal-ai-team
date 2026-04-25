"""
Crew 编排：CEO 动态路由 → 按序执行任务 → 输出写入 output/。
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from crewai import Crew, LLM, Process
from dotenv import load_dotenv

from agents import build_agents
from tasks import DEFAULT_PIPELINE_ORDER, create_tasks

OUTPUT_DIR = Path(__file__).resolve().parent / "output"

VALID_ROLES = {
    "researcher",
    "product_manager",
    "designer",
    "engineer",
    "tester",
    "marketer",
    "analyst",
}

def _normalize_xai_litellm_model(model_name: str) -> str:
    """CrewAI LLM 经 LiteLLM 调用 xAI 时需使用 ``xai/<model>`` 形式。"""
    name = (model_name or "").strip()
    if not name:
        return "xai/grok-3-latest"
    lower = name.lower()
    if lower.startswith("xai/"):
        return name
    return f"xai/{name}"


ROUTING_SYSTEM = """你是 Personal AI Team 的「路由与调度」模块（非对话角色）。
你会收到用户的一句高阶指令。请评估任务复杂度，并决定除 CEO 外，哪些专业角色必须参与。

可选角色（active_roles 只能包含以下英文 key，不要包含 ceo）：
- researcher: 需要外部情报、竞品、技术资料或市场判断
- product_manager: 需要 PRD/用户旅程/优先级等产品层定义
- designer: 需要 UI/UX、视觉方向或图像 Prompt
- engineer: 需要代码、架构、脚本或可运行交付
- tester: 需要测试用例、质量评审、风险与门禁
- marketer: 需要文案、增长策略或短视频/小红书等内容
- analyst: 需要复盘、指标体系、迭代路线与风险评估

规则：
1) complexity 取 low / medium / high。
2) low：尽量小团队，但 engineer 通常仍建议参与除非纯分析/纯文案且用户明确只要文档。
3) medium：包含 researcher、product_manager、engineer、tester、analyst 为常见默认。
4) high：应覆盖多数角色（至少 5 个非 CEO 角色），除非用户指令极窄且你能在 execution_notes 中证明某些角色完全无关。
5) analyst 建议在绝大多数任务中启用，用于最终复盘。
6) 只输出 JSON 对象本身，不要 Markdown 围栏，不要额外解释。

JSON 格式：
{
  "complexity": "low|medium|high",
  "active_roles": ["researcher", "engineer"],
  "execution_notes": "字符串，可为空"
}
"""


def _strip_json_fence(text: str) -> str:
    t = text.strip()
    if t.startswith("```"):
        t = re.sub(r"^```(?:json)?\s*", "", t, flags=re.IGNORECASE)
        t = re.sub(r"\s*```$", "", t)
    return t.strip()


def _parse_routing(raw: str) -> dict[str, Any]:
    cleaned = _strip_json_fence(raw)
    data = json.loads(cleaned)
    roles = [str(x).strip() for x in (data.get("active_roles") or [])]
    roles = [r for r in roles if r in VALID_ROLES]
    complexity = str(data.get("complexity") or "medium").lower()
    if complexity not in {"low", "medium", "high"}:
        complexity = "medium"
    notes = data.get("execution_notes")
    return {
        "complexity": complexity,
        "active_roles": roles,
        "execution_notes": notes if isinstance(notes, str) else "",
    }


def _default_routing(complexity_guess: str = "medium") -> dict[str, Any]:
    """LLM 路由失败时的安全默认。"""
    if complexity_guess == "low":
        return {
            "complexity": "low",
            "active_roles": ["engineer", "analyst"],
            "execution_notes": "路由解析失败，已启用最小工程+复盘组合。",
        }
    if complexity_guess == "high":
        return {
            "complexity": "high",
            "active_roles": sorted(VALID_ROLES),
            "execution_notes": "路由解析失败，已启用全角色流水线以保证覆盖度。",
        }
    return {
        "complexity": "medium",
        "active_roles": [
            "researcher",
            "product_manager",
            "engineer",
            "tester",
            "analyst",
        ],
        "execution_notes": "路由解析失败，已启用中型跨职能组合。",
    }


def decide_routing(user_instruction: str, llm: LLM) -> dict[str, Any]:
    """调用 LLM 产出 JSON 路由决策（使用 CrewAI LLM.call，与 Agent 所用后端一致）。"""
    messages: list[dict[str, str]] = [
        {"role": "system", "content": ROUTING_SYSTEM},
        {
            "role": "user",
            "content": (
                "用户高阶指令：\n"
                f"{user_instruction}\n\n"
                "请输出符合约定的 JSON。"
            ),
        },
    ]
    resp = llm.call(messages)
    raw = resp if isinstance(resp, str) else str(resp)
    try:
        routing = _parse_routing(raw)
        if not routing["active_roles"]:
            return _default_routing("medium")
        return routing
    except (json.JSONDecodeError, TypeError, ValueError):
        # 二次尝试：截取第一个 { 到最后一个 }
        try:
            start = raw.index("{")
            end = raw.rindex("}") + 1
            routing = _parse_routing(raw[start:end])
            if not routing["active_roles"]:
                return _default_routing("medium")
            return routing
        except Exception:
            return _default_routing("high")


def run_ai_team(
    user_instruction: str,
    *,
    model: str | None = None,
    progress_callback: Callable[[str, str], None] | None = None,
) -> dict[str, Any]:
    """
    执行 AI Team。

    progress_callback(stage, message) 用于 UI 汇报进度。
    返回 dict: run_id, output_dir, delivery_file, routing, raw_result
    """
    load_dotenv()

    def _prog(stage: str, message: str) -> None:
        if progress_callback:
            progress_callback(stage, message)

    _prog("init", "加载环境变量与模型配置…")

    import os

    api_key = os.getenv("XAI_API_KEY")
    if not api_key:
        raise RuntimeError("缺少 XAI_API_KEY：请在 .env 中配置（可参考 .env.example）。")

    model_name = model or os.getenv("XAI_MODEL", "grok-3-latest")
    litellm_model = _normalize_xai_litellm_model(model_name)
    timeout_raw = os.getenv("XAI_TIMEOUT")
    timeout = float(timeout_raw) if timeout_raw else None
    llm = LLM(
        model=litellm_model,
        api_key=api_key,
        temperature=float(os.getenv("XAI_TEMPERATURE", "0.2")),
        timeout=timeout,
    )

    _prog("routing", "CEO 路由：分析复杂度并选择参与角色…")
    routing = decide_routing(user_instruction, llm)
    _prog(
        "routing_done",
        f"复杂度={routing['complexity']}；参与角色={', '.join(routing['active_roles'])}",
    )

    agents_map = build_agents(llm)
    tasks = create_tasks(user_instruction, routing, agents_map)

    active_set = set(routing["active_roles"])
    pipeline_keys = ["ceo"] + [k for k in DEFAULT_PIPELINE_ORDER if k in active_set]
    crew_agents_ordered = [agents_map[k] for k in pipeline_keys]

    log_lines: list[str] = []

    def _step_callback(formatted_answer: Any) -> None:
        """CrewAI 在每个 agent 步骤后回调，参数为 AgentAction | AgentFinish。"""
        try:
            text = getattr(formatted_answer, "text", None) or str(formatted_answer)
            snippet = text.strip().replace("\n", " ")[:240]
            line = snippet + ("…" if len(snippet) == 240 else "")
            log_lines.append(line)
            _prog("crew_step", line or "执行中…")
        except Exception:
            _prog("crew_step", "执行中…")

    _prog("crew", "启动 Crew 顺序执行…")
    crew = Crew(
        agents=crew_agents_ordered,
        tasks=tasks,
        process=Process.sequential,
        verbose=True,
        step_callback=_step_callback,
    )

    result = crew.kickoff()
    raw_text = str(result)

    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + f"_{uuid.uuid4().hex[:8]}"
    out_path = OUTPUT_DIR / run_id
    out_path.mkdir(parents=True, exist_ok=True)

    delivery = out_path / "DELIVERY.md"
    routing_file = out_path / "routing.json"
    log_file = out_path / "RUN_LOG.txt"

    delivery.write_text(
        "# Personal AI Team — 交付汇总\n\n"
        f"**Run ID**: `{run_id}`\n\n"
        "## 路由决策\n\n"
        f"```json\n{json.dumps(routing, ensure_ascii=False, indent=2)}\n```\n\n"
        "## 用户指令\n\n"
        f"> {user_instruction}\n\n"
        "## 最终输出\n\n"
        f"{raw_text}\n",
        encoding="utf-8",
    )
    routing_file.write_text(
        json.dumps(routing, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    log_file.write_text("\n".join(log_lines) or "(no step logs)", encoding="utf-8")

    _prog("done", f"已写入：{delivery}")

    return {
        "run_id": run_id,
        "output_dir": str(out_path),
        "delivery_file": str(delivery),
        "routing": routing,
        "raw_result": raw_text,
        "logs": list(log_lines),
    }
