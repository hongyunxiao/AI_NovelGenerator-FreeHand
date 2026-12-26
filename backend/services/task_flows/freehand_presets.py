"""面向前沿模型的 FreeHand 任务流预设。

在不改动原有 25 套内置默认流程（保证弱模型兼容性与迁移基线稳定）的前提下，
提供一套遵循 microsoft/FreeHand 苦涩教训原则的前沿模型精简预设：
- write_chapter_by_ai: FreeHand 极简正文流（极简事实语义 + 自主上下文管理 + Turn Meter + 完整前文视野）
- create_novel_by_ai: 单步直出流（将原 4 步串行 LLM 压缩为 1 步，减少 75% 模型调用与多跳信息失真）
- plan_chapters_by_ai / plan_scenes_by_ai / plan_arcs_by_ai: FreeHand 精简规划流（去除冗余二次审校 LLM 节点）
- generate_volume_plot_by_ai / generate_arc_plot_by_ai: FreeHand 精简剧情流（合并草稿+精修两步为一步直出）
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

from backend.services.task_flows.contracts import Edge, Flow, Node
from backend.services.task_flows.defaults import builtin_flow
from backend.services.task_flows.registry import validate_task_definition


FREEHAND_TOOLS = [
    "get_scope",
    "list_directory",
    "search_book",
    "search_entities",
    "read_entity",
    "read_volume_state",
    "read_previous",
    "manage_context",
]

FREEHAND_WRITE_CHAPTER_AGENT_PROMPT = (
    "为本章正文自主整理必要资料（作者要求：{user_guidance}；目标字数：{target_word_count}）。\n{writing_context}"
)

FREEHAND_WRITE_CHAPTER_STORY_PROMPT = (
    "你是小说作者，正在撰写当前章节正文。直接输出自然流畅的纯文本正文（不要 JSON、标题说明、Markdown 围栏或自评）。\n\n"
    "只需守住三条客观边界，其余叙事节奏、细节张力与文风发挥完全由你自主把握：\n"
    "1. 事实与信息差：仅以 facts.values 和已写前文 previous_text 为既成事实；design_plan 与上级终点属于未来规划而非已发生事实；人物只能依据当时已知信息行动。\n"
    "2. 资源与因果：已消耗或丧失的物品、资格与状态不可重复使用；按本章计划与边界推进，保留属于后续章的高潮。\n"
    "3. 风格优先：优先贴合前文语感与作者要求（user_guidance / target_word_count），避免套话与机械总结结尾。\n\n"
    "本章资料与前文：\n{writing_context}"
)

FREEHAND_PLAN_AGENT_PROMPT = (
    "为下级规划整理资料（数量：{count} / {count_mode}；目标字数：{target_word_count}；作者要求：{user_guidance}）。\n{writing_context}"
)

FREEHAND_PLAN_STORY_PROMPTS = {
    "plan_arcs_by_ai": (
        "根据当前卷剧情、已保存篇章和已读资料，规划接下来的篇章候选（按顺序追加，不重复已覆盖剧情）。\n"
        "事实边界：仅采用本次已读取的正式实体 ID，区分 facts.values（已确认事实）与 design_plan（未来规划）；"
        "严格遵守 count 数量与上级字数/章节预算（若有）。\n\n"
        "当前资料：\n{writing_context}\n\n"
        "整理摘要：\n{prepared_context}"
    ),
    "plan_scenes_by_ai": (
        "根据当前篇章剧情、已保存场景和已读资料，规划接下来的场景候选（按顺序追加，衔接前后状态）。\n"
        "事实边界：仅采用本次已读取的正式实体 ID，区分 facts.values（已确认事实）与 design_plan（未来规划）；"
        "严格遵守 count 数量与上级字数/章节预算（若有）。\n\n"
        "当前资料：\n{writing_context}\n\n"
        "整理摘要：\n{prepared_context}"
    ),
    "plan_chapters_by_ai": (
        "根据当前场景规划、已保存章节和已读资料，规划接下来的章计划（每章含目标、起止状态与节拍，不写正文）。\n"
        "事实边界：仅采用本次已读取的正式实体 ID；每章 end_state 只写本章 beats 实际推进到的结果，不提前透支未来节拍；"
        "严格遵守 count 数量与上级字数/章节预算（若有）。\n\n"
        "当前资料：\n{writing_context}\n\n"
        "整理摘要：\n{prepared_context}"
    ),
}

FREEHAND_PLOT_AGENT_PROMPT = (
    "为本部分详细剧情自主整理必要资料（作者要求：{user_guidance}）。\n{writing_context}"
)

FREEHAND_PLOT_PROMPT = (
    "基于已整理的上下文、人物与事实边界，直接撰写本部分的完整详细剧情（纯 JSON 输出目标字段）。\n"
    "保持因果连贯、冲突鲜明、前后边界自然衔接，不虚构未在资料中出现的硬设定，也不把未来规划误写为既成事实。\n\n"
    "当前资料：\n{writing_context}\n\n"
    "整理摘要：\n{prepared_context}"
)

FREEHAND_CREATE_NOVEL_PROMPT = (
    "你是一名擅长长篇叙事的小说策划与作者。请基于用户创意，一次性构思并输出完整、自洽的长篇小说立项档案。\n"
    "- 篇幅预期：约 {number_of_chapters} 章，每章约 {words_per_chapter} 字。\n"
    "- plot 字段请写成约 2500–3500 字具有完整故事感与明确结局的全书压缩叙事（非提纲列表）；"
    "其余字段（书名、题材、基调、标签、简介、核心种子、世界观、文风、视角、时代背景等）与 plot 保持高度统一且保留原创锐度。\n\n"
    "用户创意：\n{user_idea}"
)


FREEHAND_PRESET_DESCRIPTIONS: dict[str, dict[str, str]] = {
    "write_chapter_by_ai": {
        "name": "本章正文 · FreeHand 前沿模式",
        "summary": "极简描述性环境说明 + 放宽前文视野（支持整章阅读）+ Turn Meter + 模型自主上下文裁剪（manage_context），适合 Gemini Neon 等前沿旗舰模型。",
    },
    "create_novel_by_ai": {
        "name": "AI 创建小说 · FreeHand 一步直出",
        "summary": "将原 4 步串行 LLM 流程合并为单次结构化直出，减少 75% API 调用次数并避免多跳信息压缩失真。",
    },
    "plan_chapters_by_ai": {
        "name": "逐级生成章计划 · FreeHand 前沿模式",
        "summary": "Agent 开启 FreeHand 自治模式与上下文裁剪，并移除冗余二次审校 LLM 节点，降低延迟与 Token 消耗。",
    },
    "plan_scenes_by_ai": {
        "name": "逐级生成场景 · FreeHand 前沿模式",
        "summary": "Agent 开启 FreeHand 自治模式与上下文裁剪，移除冗余二次审校 LLM 节点。",
    },
    "plan_arcs_by_ai": {
        "name": "逐级生成篇章 · FreeHand 前沿模式",
        "summary": "Agent 开启 FreeHand 自治模式与上下文裁剪，移除冗余二次审校 LLM 节点。",
    },
    "generate_volume_plot_by_ai": {
        "name": "本卷详细剧情 · FreeHand 前沿模式",
        "summary": "Agent 开启 FreeHand 自治模式，并将草稿+精修两步 LLM 合并为一步高质量直出。",
    },
    "generate_arc_plot_by_ai": {
        "name": "篇章详细剧情 · FreeHand 前沿模式",
        "summary": "Agent 开启 FreeHand 自治模式，并将草稿+精修两步 LLM 合并为一步高质量直出。",
    },
}


def _upgrade_agent_node(node: Node, prompt: str) -> None:
    node.config["harness_mode"] = "freehand"
    node.config["enable_meter"] = True
    node.config["max_rounds"] = 16
    node.config["max_tool_calls"] = 48
    node.config["deduplicate_tool_budget"] = True
    node.config["reference_unchanged_entities"] = True
    node.config["tools"] = list(FREEHAND_TOOLS)
    node.config["skills"] = []
    node.config["prompt"] = prompt


def _build_freehand_write_chapter() -> Flow:
    flow = builtin_flow("write_chapter_by_ai").model_copy(deep=True)
    flow.id = "freehand_write_chapter_by_ai"
    flow.name = FREEHAND_PRESET_DESCRIPTIONS["write_chapter_by_ai"]["name"]
    for node in flow.nodes:
        if node.type == "agent":
            _upgrade_agent_node(node, FREEHAND_WRITE_CHAPTER_AGENT_PROMPT)
        elif node.type == "llm":
            node.config["prompt"] = FREEHAND_WRITE_CHAPTER_STORY_PROMPT
    return validate_task_definition(flow)


def _build_freehand_create_novel() -> Flow:
    base = builtin_flow("create_novel_by_ai").model_copy(deep=True)
    start = next(node for node in base.nodes if node.type == "input")
    result = next(node for node in base.nodes if node.type == "output")

    # 直接复刻 result 节点期望的全部非输入参数输出端口 Schema，保证与 NovelCreateFieldsV1 100% 一致。
    passthrough = {"number_of_chapters", "words_per_chapter"}
    llm_outputs = {
        port: deepcopy(schema)
        for port, schema in result.inputs.items()
        if port not in passthrough
    }
    design_node = Node(
        id="design_novel",
        type="llm",
        label="一次性构思完整立项",
        inputs=deepcopy(start.outputs),
        outputs=llm_outputs,
        values={},
        config={
            "mode": "json",
            "provider": "",
            "model": "",
            "parameters": {},
            "prompt": FREEHAND_CREATE_NOVEL_PROMPT,
            "append_output_schema": True,
        },
    )
    edges = [
        Edge(id=f"start-{port}-design-{port}", source="start", source_port=port, target="design_novel", target_port=port)
        for port in start.outputs
    ]
    edges.extend(
        Edge(id=f"design-{port}-result-{port}", source="design_novel", source_port=port, target="result", target_port=port)
        for port in llm_outputs
    )
    edges.extend(
        Edge(id=f"start-{port}-result-{port}", source="start", source_port=port, target="result", target_port=port)
        for port in sorted(passthrough)
    )
    flow = Flow(
        format_version=1,
        id="freehand_create_novel_by_ai",
        task="create_novel_by_ai",
        revision=1,
        name=FREEHAND_PRESET_DESCRIPTIONS["create_novel_by_ai"]["name"],
        default_provider="",
        nodes=[start, design_node, result],
        edges=edges,
        control_edges=[],
        subflows={},
        editor={"positions": {"start": {"x": 0, "y": 80}, "design_novel": {"x": 380, "y": 80}, "result": {"x": 760, "y": 80}}},
        max_node_executions=1000,
    )
    return validate_task_definition(flow)


def _build_freehand_planning(task: str) -> Flow:
    flow = builtin_flow(task).model_copy(deep=True)
    flow.id = f"freehand_{task}"
    flow.name = FREEHAND_PRESET_DESCRIPTIONS[task]["name"]

    # 移除冗余的 review_coverage LLM 节点及其连线，减少一次完整模型调用与延迟。
    flow.nodes = [node for node in flow.nodes if node.id != "review_coverage"]
    flow.edges = [edge for edge in flow.edges if edge.source != "review_coverage" and edge.target != "review_coverage"]
    flow.control_edges = [edge for edge in flow.control_edges if edge.source != "review_coverage" and edge.target != "review_coverage"]
    if isinstance(flow.editor, dict) and isinstance(flow.editor.get("positions"), dict):
        flow.editor["positions"].pop("review_coverage", None)

    for node in flow.nodes:
        if node.type == "agent":
            _upgrade_agent_node(node, FREEHAND_PLAN_AGENT_PROMPT)
        elif node.type == "llm" and node.id == "generate":
            node.config["prompt"] = FREEHAND_PLAN_STORY_PROMPTS[task]
        elif node.type == "output":
            node.inputs.pop("review", None)
            if isinstance(node.config.get("output_fields"), dict):
                node.config["output_fields"].pop("review", None)
    return validate_task_definition(flow)


def _build_freehand_plot(task: str) -> Flow:
    flow = builtin_flow(task).model_copy(deep=True)
    flow.id = f"freehand_{task}"
    flow.name = FREEHAND_PRESET_DESCRIPTIONS[task]["name"]

    result_node = next(node for node in flow.nodes if node.type == "output")
    agent_node = next(node for node in flow.nodes if node.type == "agent")
    prepared_ctx_node = next(node for node in flow.nodes if node.type == "context" and "prepared_context" in node.inputs)
    plot_llm = next((node for node in flow.nodes if node.id == "generate_plot"), None)
    plan_llm = next((node for node in flow.nodes if node.id == "generate"), None)

    if plot_llm is not None and plan_llm is not None:
        merged_outputs = {
            **deepcopy(plot_llm.outputs),
            **{k: deepcopy(v) for k, v in plan_llm.outputs.items() if k != "source_conflicts"},
        }
        merged_defs = {
            **deepcopy(plot_llm.config.get("schema_defs", {})),
            **deepcopy(plan_llm.config.get("schema_defs", {})),
        }
        direct_config: dict[str, Any] = {
            "mode": "json",
            "provider": "",
            "model": "",
            "parameters": {},
            "prompt": FREEHAND_PLOT_PROMPT,
            "append_output_schema": True,
        }
        if merged_defs:
            direct_config["schema_defs"] = merged_defs

        direct_llm = Node(
            id="generate_plot",
            type="llm",
            label="一次性生成剧情与规划",
            inputs={
                "writing_context": {"type": "string"},
                "prepared_context": deepcopy(agent_node.outputs["prepared_context"]),
            },
            outputs=merged_outputs,
            values={},
            config=direct_config,
        )
        drop_ids = {plot_llm.id, plan_llm.id}
        flow.nodes = [node for node in flow.nodes if node.id not in drop_ids] + [direct_llm]
        flow.edges = [edge for edge in flow.edges if edge.source not in drop_ids and edge.target not in drop_ids]
        flow.control_edges = [edge for edge in flow.control_edges if edge.source not in drop_ids and edge.target not in drop_ids]
        result_node.inputs.pop("source_conflicts", None)
        if isinstance(result_node.config.get("candidate_fields"), dict):
            result_node.config["candidate_fields"].pop("source_conflicts", None)
        flow.edges.extend([
            Edge(id="prepared_data-writing_context-generate_plot", source=prepared_ctx_node.id, source_port="writing_context", target="generate_plot", target_port="writing_context"),
            Edge(id="prepare-prepared_context-generate_plot", source=agent_node.id, source_port="prepared_context", target="generate_plot", target_port="prepared_context"),
        ])
        for port in merged_outputs:
            if port in result_node.inputs:
                flow.edges.append(
                    Edge(id=f"generate_plot-{port}-result-{port}", source="generate_plot", source_port=port, target=result_node.id, target_port=port)
                )
        if isinstance(flow.editor, dict) and isinstance(flow.editor.get("positions"), dict):
            pos = flow.editor["positions"].get("generate_plot", {"x": 1000, "y": 80})
            flow.editor["positions"].pop("generate", None)
            flow.editor["positions"]["generate_plot"] = pos

    for node in flow.nodes:
        if node.type == "agent":
            _upgrade_agent_node(node, FREEHAND_PLOT_AGENT_PROMPT)
        elif node.type == "llm":
            node.config["prompt"] = FREEHAND_PLOT_PROMPT
    return validate_task_definition(flow)


_BUILDERS = {
    "write_chapter_by_ai": _build_freehand_write_chapter,
    "create_novel_by_ai": _build_freehand_create_novel,
    "plan_chapters_by_ai": lambda: _build_freehand_planning("plan_chapters_by_ai"),
    "plan_scenes_by_ai": lambda: _build_freehand_planning("plan_scenes_by_ai"),
    "plan_arcs_by_ai": lambda: _build_freehand_planning("plan_arcs_by_ai"),
    "generate_volume_plot_by_ai": lambda: _build_freehand_plot("generate_volume_plot_by_ai"),
    "generate_arc_plot_by_ai": lambda: _build_freehand_plot("generate_arc_plot_by_ai"),
}


def list_freehand_presets() -> list[dict[str, Any]]:
    """列出所有内置的 FreeHand 前沿模型任务流预设摘要。"""
    return [
        {
            "task": task,
            "preset_id": f"freehand_{task}",
            "name": meta["name"],
            "summary": meta["summary"],
        }
        for task, meta in FREEHAND_PRESET_DESCRIPTIONS.items()
    ]


def freehand_preset_flow(task: str) -> Flow:
    """生成并通过严格静态校验的 FreeHand 前沿模型预设流程。"""
    builder = _BUILDERS.get(task)
    if builder is None:
        raise KeyError(task)
    return builder()
