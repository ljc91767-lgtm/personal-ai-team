"""
Personal AI Team — Streamlit 控制台。
一键启动 8 Agent 微型公司流水线，查看结果并下载交付物。
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import streamlit as st

from crew import OUTPUT_DIR, run_ai_team

st.set_page_config(
    page_title="Grok Personal AI Team",
    page_icon="🏢",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _zip_run_folder(run_dir: Path) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as zf:
        for file in run_dir.rglob("*"):
            if file.is_file():
                arc = file.relative_to(run_dir)
                zf.write(file, arcname=str(arc))
    return buf.getvalue()


def main() -> None:
    st.title("🏢 Grok Personal AI Team")
    st.caption("你的私人 AI 公司 — 一句高阶指令，从 0 到 1 的完整协作交付。")

    with st.sidebar:
        st.header("使用说明")
        st.markdown(
            """
1. 在项目根目录创建 `.env`，填入 `XAI_API_KEY`（见 `.env.example`）。  
2. 在右侧输入**一句**清晰的高阶目标（背景、约束、交付形态越具体越好）。  
3. 点击 **启动 AI Team**，等待路由与多角色顺序执行完成。  
4. 在 `output/` 下每次运行会生成独立子目录；可在此页预览并下载。  
            """
        )
        st.divider()
        st.markdown(
            "**可选环境变量**（写入 `.env`）  \n"
            "`XAI_MODEL`（默认 `grok-3-latest`，内部会转为 `xai/...`）  \n"
            "`XAI_TEMPERATURE`  \n"
            "`XAI_TIMEOUT`（秒，可选）"
        )

    col_a, col_b = st.columns([2, 1])

    with col_a:
        instruction = st.text_area(
            "高阶指令",
            height=220,
            placeholder=(
                "示例：为独立开发者做一个「习惯打卡」MVP：含 Flutter 前端、FastAPI 后端、"
                "SQLite、基础测试与上线检查清单，并附小红书冷启动文案。"
            ),
            label_visibility="visible",
        )

    with col_b:
        st.subheader("团队角色")
        st.markdown(
            "CEO / Planner → Researcher → PM → Designer → "
            "Engineer → QA → Marketer → Analyst  \n"
            "*实际参与角色由 CEO 根据复杂度动态决定。*"
        )

    run = st.button("🚀 启动 AI Team", type="primary", use_container_width=True)

    log_box = st.empty()
    result_area = st.container()

    if run:
        if not instruction.strip():
            st.warning("请先输入高阶指令。")
            return

        progress = st.progress(0, text="准备中…")
        status_lines: list[str] = []

        def on_progress(stage: str, message: str) -> None:
            status_lines.append(f"**[{stage}]** {message}")
            # 粗粒度进度条（Streamlit 在同一次 run 中仍会批量刷新 UI）
            if stage == "init":
                progress.progress(5, text="初始化…")
            elif stage == "routing":
                progress.progress(15, text="CEO 路由中…")
            elif stage == "routing_done":
                progress.progress(30, text="路由完成，组建任务…")
            elif stage == "crew":
                progress.progress(40, text="Crew 执行中（可能较久）…")
            elif stage == "crew_step":
                progress.progress(min(90, 40 + len(status_lines)), text="Agent 执行中…")
            elif stage == "done":
                progress.progress(100, text="完成")
            log_box.markdown("\n\n".join(status_lines[-12:]))

        try:
            with st.spinner("正在调用 xAI 与 CrewAI，请稍候…"):
                result = run_ai_team(instruction.strip(), progress_callback=on_progress)
        except RuntimeError as e:
            progress.progress(100, text="出错")
            st.error(str(e))
            return
        except Exception as e:
            progress.progress(100, text="出错")
            st.exception(e)
            return

        log_box.markdown("\n\n".join(status_lines[-20:]))

        with result_area:
            st.success("本次运行已完成。")
            st.subheader("路由摘要")
            st.json(result["routing"])

            st.subheader("执行日志（节选）")
            for line in (result.get("logs") or [])[-25:]:
                st.text(line[:500])

            st.subheader("交付物")
            delivery_path = Path(result["delivery_file"])
            if delivery_path.is_file():
                content = delivery_path.read_text(encoding="utf-8")
                with st.expander("预览 DELIVERY.md", expanded=False):
                    st.markdown(content[:12000] + ("\n\n…（已截断）" if len(content) > 12000 else ""))

                c1, c2 = st.columns(2)
                with c1:
                    st.download_button(
                        label="下载 DELIVERY.md",
                        data=content.encode("utf-8"),
                        file_name=f"{result['run_id']}_DELIVERY.md",
                        mime="text/markdown",
                        use_container_width=True,
                    )
                with c2:
                    zbytes = _zip_run_folder(Path(result["output_dir"]))
                    st.download_button(
                        label="下载本 Run 目录 ZIP",
                        data=zbytes,
                        file_name=f"{result['run_id']}.zip",
                        mime="application/zip",
                        use_container_width=True,
                    )

            st.caption(f"输出目录：`{result['output_dir']}`")

    else:
        st.info("输入指令后点击 **启动 AI Team** 开始。")


if __name__ == "__main__":
    main()
