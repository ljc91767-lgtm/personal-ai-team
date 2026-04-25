# Grok Personal AI Team

**你的私人 AI 公司** — 只需一句高阶指令，一支由 8 个专业角色组成的「微型公司」会自主完成从战略拆解、调研、产品、设计、工程、测试、营销到数据复盘的全链路协作，并在 `output/` 中留下可追溯的完整交付物。

本项目基于 **CrewAI** 编排多智能体流程；Agent 使用的 `llm` 为 CrewAI 自带的 **`LLM`**（底层经 **LiteLLM** 调用 xAI 的 `xai/<model>`）。依赖中的 **langchain-xai** 便于你在其他脚本里直接使用 Grok，与本项目控制台无冲突。界面由 **Streamlit** 提供。

## 核心能力

- **CEO / Planner 动态路由**：先评估复杂度，再决定本轮激活哪些角色（非「全家桶硬跑」）。
- **8 角色专业分工**：Researcher、Product Manager、Designer、Engineer、Tester/QA、Marketer、Analyst 与 CEO 形成顺序流水线，任务间带上下文传递。
- **可下载交付**：每次运行生成独立目录，含 `DELIVERY.md`、`routing.json` 与 `RUN_LOG.txt`。

## 快速开始

### 1. 环境

- Python 3.10+
- 有效的 [xAI API Key](https://console.x.ai)

### 2. 安装

```bash
cd grok-personal-ai-team
pip install -r requirements.txt
```

### 3. 配置

复制环境变量模板并填写 Key：

```bash
copy .env.example .env
```

编辑 `.env`，设置 `XAI_API_KEY`。可按需设置 `XAI_MODEL`、`XAI_TEMPERATURE` 等（见 `.env.example` 注释）。

### 4. 启动控制台

```bash
streamlit run main.py
```

在页面中输入一句清晰的高阶目标，点击 **启动 AI Team**，等待完成后即可预览并下载 `DELIVERY.md` 或整包 ZIP。

## 项目结构

| 文件 | 说明 |
|------|------|
| `agents.py` | 8 个 Agent 的 role / goal / backstory 定义 |
| `tasks.py` | `create_tasks`：根据 CEO 路由动态生成任务链 |
| `crew.py` | `run_ai_team`：路由 + Crew 执行 + 写入 `output/` |
| `main.py` | Streamlit UI |
| `requirements.txt` | Python 依赖 |

## 说明与建议

- **指令越具体越好**：用户画像、技术栈偏好、交付格式（例如「必须含 REST API + Dockerfile」）会显著提升产出可用性。
- **运行时间与费用**：高复杂度 + 多角色会触发更多轮 LLM 调用，耗时与 Token 消耗更高。
- **crewai-tools**：已在依赖中列出，便于你后续为 Researcher 等角色接入检索类工具；默认示例未强制绑定第三方搜索 Key，以降低上手门槛。

## 许可证

MIT（若你用于商业项目，请自行遵守 xAI 与相关平台的服务条款。）

---

*Built with CrewAI, LangChain xAI, and Streamlit.*
