"""FreeHand 前沿模型改造全量自动化测试套件。

覆盖范围：
1. 向后兼容性：全部 25 套原有内置流程与经典模式提示词零破坏。
2. FreeHand 预设校验：全部 7 套 FreeHand 预设通过 validate_task_definition 与 require_prepared_generation。
3. 5 家 LLM 客户端缓存 Token 提取（OpenAI Chat / Responses / Gemini GenerateContent / Gemini Interactions / Claude）。
4. Turn Meter 计量与定价准确性（含 gemini-4-neon、长上下文阶梯定价与未知模型兜底）。
5. 5 种原生对话历史格式的签名安全上下文裁剪（manage_context），保证思考签名零改动与原子回滚。
6. 端到端异步 execute_agent 集成测试：验证 FreeHand 模式、manage_context 裁剪后服务端审计 reads 完整保留、硬一致性校验仍生效、续跑状态可 pickle 序列化。
7. BookTools 前文完整阅读（full_chapter=True）及旧版 replay 参数零变化。
8. FastAPI 任务流预设路由（list / get / activate）端到端测试。
"""

from __future__ import annotations

from copy import deepcopy
import json
import pickle
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

from bson import ObjectId
from fastapi import FastAPI
from fastapi.testclient import TestClient
import pytest

from backend.api.default_routers.task_flow_router import router as task_flow_router
from backend.llm.claude_client import ClaudeClient
from backend.llm.config import LLMConfig, LLMProviderConfig
from backend.llm.gemini_client import GeminiClient
from backend.llm.gemini_interactions_client import GeminiInteractionsClient
from backend.llm.models import LLMToolCall, LLMToolTurn, TokenUsage
from backend.llm.openai_client import OpenAICompatibleClient
from backend.llm.responses_client import ResponsesClient
from backend.services.task_flows import store as task_flow_store
from backend.services.task_flows.agent import build_agent_request, execute_agent
from backend.services.task_flows.agent_contract import AgentNodeConfigV1
from backend.services.task_flows.book_tools import BookTools, ReadPreviousArgs
from backend.services.task_flows.contracts import Node
from backend.services.task_flows.defaults import builtin_flow
from backend.services.task_flows.freehand_harness import (
    ManageContextEdit,
    build_meter_snapshot,
    estimate_cost_usd,
    inspect_history_tool_results,
    measure_history_chars,
    prune_history_tool_results,
)
from backend.services.task_flows.freehand_presets import (
    freehand_preset_flow,
    list_freehand_presets,
)
from backend.services.task_flows.llm import FlowModels
from backend.services.task_flows.registry import (
    TASKS,
    require_prepared_generation,
    validate_task_definition,
)
from backend.services.task_flows.store import FlowStore


# ---------------------------------------------------------------------------
# 1. 向后兼容与全部预设校验
# ---------------------------------------------------------------------------


def test_all_25_classic_builtin_flows_still_validate():
    assert len(TASKS) == 25
    for task in TASKS:
        flow = validate_task_definition(builtin_flow(task))
        require_prepared_generation(flow)
        for node in flow.nodes:
            if node.type == "agent":
                cfg = AgentNodeConfigV1.model_validate(node.config)
                assert cfg.harness_mode == "classic"
                assert cfg.enable_meter is False


def test_all_freehand_presets_validate_and_reduce_pipeline_overhead():
    presets = list_freehand_presets()
    assert len(presets) == 7

    for item in presets:
        task = item["task"]
        classic = builtin_flow(task)
        freehand = freehand_preset_flow(task)
        validate_task_definition(freehand)
        require_prepared_generation(freehand)

        classic_llms = [n for n in classic.nodes if n.type == "llm"]
        freehand_llms = [n for n in freehand.nodes if n.type == "llm"]
        assert len(freehand_llms) <= len(classic_llms)

        if task == "create_novel_by_ai":
            # 原 4 步串行 LLM 压缩为 1 步直出
            assert len(classic_llms) == 4
            assert len(freehand_llms) == 1
        elif task in {"plan_chapters_by_ai", "plan_scenes_by_ai", "plan_arcs_by_ai", "generate_volume_plot_by_ai", "generate_arc_plot_by_ai"}:
            # 原 2 步 LLM 精简为 1 步
            assert len(classic_llms) == 2
            assert len(freehand_llms) == 1

        for node in freehand.nodes:
            if node.type == "agent":
                cfg = AgentNodeConfigV1.model_validate(node.config)
                assert cfg.harness_mode == "freehand"
                assert cfg.enable_meter is True
                assert "manage_context" in cfg.tools
                assert cfg.max_rounds == 16
                assert cfg.max_tool_calls == 48


def test_freehand_agent_prompt_is_significantly_leaner_than_classic():
    scope = {
        "novel_id": str(ObjectId()),
        "target_type": "chapter",
        "target_id": str(ObjectId()),
        "reading_version": 1,
        "reading_intent": "chapter_before",
    }
    classic_flow = builtin_flow("write_chapter_by_ai")
    freehand_flow = freehand_preset_flow("write_chapter_by_ai")
    classic_agent = next(n for n in classic_flow.nodes if n.type == "agent")
    freehand_agent = next(n for n in freehand_flow.nodes if n.type == "agent")

    sample_inputs = {"writing_context": json.dumps({"position": {"order": [1, 1, 1, 5]}}, ensure_ascii=False), "user_guidance": "自然推进剧情", "target_word_count": 3000}
    classic_req, _ = build_agent_request(AgentNodeConfigV1.model_validate(classic_agent.config), sample_inputs, task="write_chapter_by_ai", scope=scope, parameters={})
    freehand_req, _ = build_agent_request(AgentNodeConfigV1.model_validate(freehand_agent.config), sample_inputs, task="write_chapter_by_ai", scope=scope, parameters={})

    classic_sys_len = len(classic_req.system_prompt)
    freehand_sys_len = len(freehand_req.system_prompt)
    assert freehand_sys_len < classic_sys_len * 0.45, f"Expected >55% system prompt reduction: classic={classic_sys_len}, freehand={freehand_sys_len}"

    classic_llm = next(n for n in classic_flow.nodes if n.type == "llm")
    freehand_llm = next(n for n in freehand_flow.nodes if n.type == "llm")
    assert len(freehand_llm.config["prompt"]) < len(classic_llm.config["prompt"]) * 0.50


# ---------------------------------------------------------------------------
# 2. 缓存 Token 提取与 Turn Meter 定价计算
# ---------------------------------------------------------------------------


def test_cached_token_extraction_across_all_five_clients():
    assert OpenAICompatibleClient._extract_usage(
        SimpleNamespace(prompt_tokens=1000, completion_tokens=200, total_tokens=1200, prompt_tokens_details=SimpleNamespace(cached_tokens=400))
    ).cached_input_tokens == 400

    assert ResponsesClient._extract_usage(
        SimpleNamespace(input_tokens=1000, output_tokens=200, total_tokens=1200, input_tokens_details=SimpleNamespace(cached_tokens=600))
    ).cached_input_tokens == 600

    assert GeminiClient._extract_usage(
        SimpleNamespace(prompt_token_count=1000, candidates_token_count=150, thoughts_token_count=50, total_token_count=1200, cached_content_token_count=700)
    ).cached_input_tokens == 700

    assert GeminiInteractionsClient._extract_usage(
        SimpleNamespace(total_input_tokens=1000, total_output_tokens=150, total_thought_tokens=50, total_tokens=1200, total_cached_tokens=800)
    ).cached_input_tokens == 800

    assert ClaudeClient._extract_usage(
        SimpleNamespace(input_tokens=1000, output_tokens=200, cache_read_input_tokens=500)
    ).cached_input_tokens == 500


def test_meter_pricing_and_formatting():
    # Gemini 4 Neon: $3.00 / $0.15 cached / $15.00 out per 1M
    usage = TokenUsage(input_tokens=100_000, cached_input_tokens=60_000, output_tokens=2_000, total_tokens=102_000)
    cost = estimate_cost_usd("gemini-4-neon", usage)
    # 40k * 3/1M = 0.12; 60k * 0.15/1M = 0.009; 2k * 15/1M = 0.03 => 0.159
    assert cost == pytest.approx(0.159, abs=1e-6)

    # 长上下文阶梯定价（gpt-6-astra > 272k input）
    long_usage = TokenUsage(input_tokens=300_000, cached_input_tokens=0, output_tokens=1_000, total_tokens=301_000)
    assert estimate_cost_usd("gpt-6-astra", long_usage) == pytest.approx(6.075, abs=1e-6)

    # 未知模型绝不编造费用
    assert estimate_cost_usd("my-private-finetuned-model", usage) is None

    snap = build_meter_snapshot(
        turn=3, round_limit=16, call_count=5, call_limit=48,
        history=[{"role": "user", "content": "x" * 2600}],
        usage=usage, model="gemini-4-neon", started_at=100.0, now=104.5,
        pruned_chars_saved=12000, prune_count=2,
    )
    line = snap.format_line()
    assert "[meter] turn=3/16" in line
    assert "cost=$0.1590" in line
    assert "elapsed=4.5s" in line
    assert "pruned_saved=12000 chars (2x)" in line


# ---------------------------------------------------------------------------
# 3. 5 种原生客户端格式的签名安全上下文裁剪（manage_context）
# ---------------------------------------------------------------------------


def _provider_histories() -> list[tuple[str, list[dict[str, Any]], str]]:
    bulky = "冗长检索内容" * 800  # ~4800 chars
    return [
        (
            "openai_chat",
            [
                {"role": "user", "content": "整理资料"},
                {"role": "assistant", "content": None, "reasoning_content": "PRIVATE_REASONING_INTACT", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "search_book", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": json.dumps({"items": [bulky]}, ensure_ascii=False)},
            ],
            "call_1",
        ),
        (
            "openai_responses",
            [
                {"role": "user", "content": "整理资料"},
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "SIG_REASONING_OPENAI"},
                {"type": "function_call", "call_id": "call_r1", "name": "search_book", "arguments": "{}"},
                {"type": "function_call_output", "call_id": "call_r1", "output": json.dumps({"items": [bulky]}, ensure_ascii=False)},
            ],
            "call_r1",
        ),
        (
            "gemini_interactions",
            [
                {"type": "user_input", "content": [{"type": "text", "text": "整理资料"}]},
                {"type": "thought", "signature": "GEMINI_INTERACTION_SIG_XYZ"},
                {"type": "function_call", "id": "call_gi1", "name": "read_previous", "arguments": {}},
                {"type": "function_result", "name": "read_previous", "call_id": "call_gi1", "result": [{"type": "text", "text": json.dumps({"items": [bulky]}, ensure_ascii=False)}]},
            ],
            "call_gi1",
        ),
        (
            "gemini_generate_content",
            [
                {"role": "user", "parts": [{"text": "整理资料"}]},
                {"role": "model", "parts": [{"thought": True, "text": "thinking...", "thought_signature": "GEMINI_GC_SIG_ABC"}, {"function_call": {"id": "call_gc1", "name": "read_previous", "args": {}}}]},
                {"role": "user", "parts": [{"function_response": {"id": "call_gc1", "name": "read_previous", "response": {"items": [bulky]}}}]},
            ],
            "call_gc1",
        ),
        (
            "claude_messages",
            [
                {"role": "user", "content": "整理资料"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": "deep thought", "signature": "CLAUDE_SIG_999"}, {"type": "tool_use", "id": "toolu_1", "name": "search_book", "input": {}}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": json.dumps({"items": [bulky]}, ensure_ascii=False), "is_error": False}]},
            ],
            "toolu_1",
        ),
    ]


@pytest.mark.parametrize("provider_kind,history,call_id", _provider_histories())
def test_prune_history_preserves_signatures_across_all_5_providers(provider_kind: str, history: list[dict[str, Any]], call_id: str):
    original = deepcopy(history)
    before_chars = measure_history_chars(history)

    entries = inspect_history_tool_results(history)
    assert len(entries) == 1
    assert entries[0]["call_id"] == call_id
    assert entries[0]["pruned"] is False
    assert entries[0]["chars"] > 4000

    updated, stats = prune_history_tool_results(history, [ManageContextEdit(call_id=call_id, summary="已提取关键线索：林默曾归还钥匙。")])
    after_chars = measure_history_chars(updated)

    # 1. 原对象不被就地修改，且新历史大幅瘦身
    assert history == original
    assert stats["pruned_count"] == 1
    assert stats["saved_chars"] > 4000
    assert after_chars < before_chars * 0.25

    # 2. 严禁修改任何 assistant/model/reasoning/thought_signature 块
    for old_item, new_item in zip(original, updated):
        role = old_item.get("role")
        itype = old_item.get("type")
        if role in {"assistant", "model"} or itype in {"reasoning", "thought", "function_call"}:
            assert new_item == old_item, f"{provider_kind} mutated assistant/signature item!"

    # 3. 再次盘点应标记 pruned=True
    entries_after = inspect_history_tool_results(updated)
    assert entries_after[0]["pruned"] is True


def test_prune_history_atomic_rollback_on_missing_call_id():
    _, history, call_id = _provider_histories()[0]
    snapshot = deepcopy(history)
    with pytest.raises(ValueError, match="nonexistent_id"):
        prune_history_tool_results(
            history,
            [
                ManageContextEdit(call_id=call_id, summary="有效项"),
                ManageContextEdit(call_id="nonexistent_id", summary="无效项"),
            ],
        )
    assert history == snapshot


# ---------------------------------------------------------------------------
# 4. BookTools 前文整章阅读与旧版重放指纹兼容
# ---------------------------------------------------------------------------


def test_read_previous_args_backward_compatibility_and_full_chapter():
    # 默认调用序列化时省略 full_chapter，与旧 BookReadV1 哈希完全一致
    legacy = ReadPreviousArgs().model_dump(mode="json")
    assert "full_chapter" not in legacy
    assert legacy == {"offset": 0, "limit": 1, "excerpt_characters": 6000}

    # 前沿模式开启整章阅读与大窗口
    frontier = ReadPreviousArgs(limit=5, excerpt_characters=40000, full_chapter=True).model_dump(mode="json")
    assert frontier["full_chapter"] is True
    assert frontier["excerpt_characters"] == 40000


# ---------------------------------------------------------------------------
# 5. 端到端异步 execute_agent 测试（FreeHand 裁剪 + 服务端审计隔离 + 硬校验）
# ---------------------------------------------------------------------------


class _FakeToolClient:
    """模拟支持多轮原生工具调用（Gemini Interactions 历史格式）的前沿模型客户端。"""

    def __init__(self, scripted_turns: list[list[LLMToolCall]], model: str = "gemini-4-neon"):
        self.scripted_turns = list(scripted_turns)
        self.model = model
        self.turn_index = 0
        self.observed_histories: list[list[dict[str, Any]]] = []
        self.observed_requests: list[Any] = []
        self.observed_tools: list[list[str]] = []
        self.before_send = None
        self._http_client = None

    async def tool_turn(self, request, tools, *, history=None, results=None) -> LLMToolTurn:
        self.observed_requests.append(request)
        self.observed_tools.append([t.name for t in tools])
        steps = deepcopy(history) if history is not None else [
            {"type": "user_input", "content": [{"type": "text", "text": request.messages[0]["content"]}]}
        ]
        for res in results or []:
            steps.append({
                "type": "function_result",
                "name": res.name,
                "call_id": res.id,
                "result": [{"type": "text", "text": json.dumps(res.content, ensure_ascii=False)}],
            })
        self.observed_histories.append(deepcopy(steps))
        calls = self.scripted_turns[self.turn_index]
        self.turn_index += 1
        # 带上模拟 Gemini thought_signature，确保裁剪绝不损坏签名块
        steps.append({"type": "thought", "signature": f"SIG_TURN_{self.turn_index}"})
        for c in calls:
            steps.append({"type": "function_call", "id": c.id, "name": c.name, "arguments": c.arguments})
        in_tok = max(500, measure_history_chars(steps) // 3)
        cached_tok = int(in_tok * 0.5) if self.turn_index > 1 else 0
        out_tok = 180
        return LLMToolTurn(
            content="",
            calls=calls,
            history=steps,
            usage=TokenUsage(input_tokens=in_tok, cached_input_tokens=cached_tok, output_tokens=out_tok, total_tokens=in_tok + out_tok),
            finish_reason="requires_action",
        )


@pytest.mark.asyncio
async def test_execute_agent_freehand_prunes_context_while_preserving_audit_reads():
    novel_id = str(ObjectId())
    chap_id = str(ObjectId())
    prev_chap_id = str(ObjectId())
    scope = {
        "novel_id": novel_id,
        "target_type": "chapter",
        "target_id": chap_id,
        "reading_version": 1,
        "reading_intent": "chapter_before",
    }
    freehand_flow = freehand_preset_flow("write_chapter_by_ai")
    agent_node = next(n for n in freehand_flow.nodes if n.type == "agent")

    bulky_prev_text = "【第一章早期伏笔：铜钥匙藏在灯塔夹层】" + ("潮水拍打礁石的细节描写。" * 500)

    async def fake_book_execute(self: BookTools, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "get_scope":
            out = {"target": self.scope, "plan": [{"resource_type": "chapter", "id": chap_id, "title": "第4章"}], "neighbors": {}, "existing_children": []}
        elif name == "read_entity":
            item = {"resource_type": "character", "id": "char_000001", "name": "林默", "facts": {"values": {"psychological_state": "警觉"}}}
            self.selected_entities[("character", "char_000001")] = item
            self.sources[("character", "char_000001")] = {"resource_type": "character", "id": "char_000001", "version": 1}
            out = {"items": [item]}
        elif name == "read_volume_state":
            st = {"id": "vs_1", "character_id": "char_000001", "current_goal": "查明灯塔真相"}
            self.volume_states["vs_1"] = st
            out = {"states": [st], "relations": [], "character_facts": []}
        elif name == "read_previous":
            prev_item = {"id": prev_chap_id, "title": "第3章", "excerpt": bulky_prev_text, "excerpt_start": 0, "truncated": False, "content_fingerprint": "a" * 64}
            self.previous_text[f"{prev_chap_id}:0:{len(bulky_prev_text)}"] = prev_item
            out = {"items": [prev_item], "offset": 0, "limit": 1, "has_more": False}
        else:
            out = {"items": []}
        self.reads.append({"tool": name, "arguments": arguments, "scope": self.scope, "fingerprint": "0" * 64})
        return out

    scripted_turns = [
        # Turn 1: 并行读取范围、主角、前文整章
        [
            LLMToolCall(id="c_scope", name="get_scope", arguments={}),
            LLMToolCall(id="c_char", name="read_entity", arguments={"resource_type": "character", "ids": ["char_000001"]}),
            LLMToolCall(id="c_prev", name="read_previous", arguments={"offset": 0, "limit": 1, "full_chapter": True}),
        ],
        # Turn 2: 查询卷状态 + 主动用 manage_context 折叠冗长前文返回，保持上下文精炼
        [
            LLMToolCall(id="c_vs", name="read_volume_state", arguments={"resource_type": "character", "ids": ["char_000001"]}),
            LLMToolCall(id="c_prune", name="manage_context", arguments={"action": "prune", "edits": [{"call_id": "c_prev", "summary": "第3章整章已读：铜钥匙在灯塔夹层，林默在雨夜抵达码头。"}]}),
        ],
        # Turn 3: 提交整理报告
        [
            LLMToolCall(
                id="c_done",
                name="finish_preparation",
                arguments={
                    "target": scope,
                    "chapter_sources": {"parent_excerpts": [], "previous_chapter_ids": [prev_chap_id], "relation_ids": []},
                    "boundaries": "承接第3章码头雨夜，本章进入灯塔查证钥匙。",
                    "selected_entities": {"character_ids": ["char_000001"], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []},
                    "selection_reasons": [{"resource_type": "character", "id": "char_000001", "reason": "本章主角"}],
                    "entity_needs": [],
                    "new_counts": {"character": 0, "faction": 0, "location": 0, "item": 0, "world_rule": 0},
                    "suggested_count": 1,
                    "coverage": "已读主角、卷状态与第3章完整正文",
                    "remaining": True,
                    "missing_required": [],
                },
            )
        ],
    ]

    fake_client = _FakeToolClient(scripted_turns)
    llm_cfg = LLMConfig(
        default_provider="gemini_neon",
        providers={
            "gemini_neon": LLMProviderConfig(
                type="gemini", api_key="test-key", default_model="gemini-4-neon", enabled=True, supports_function_calling=True,
            )
        },
    )
    models = FlowModels(freehand_flow, llm_cfg, parameters={}, use_stream=False)
    writing_ctx = json.dumps({"required_entities": {"character_ids": ["char_000001"], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []}}, ensure_ascii=False)
    inputs = {"writing_context": writing_ctx, "user_guidance": "保持悬疑克制", "target_word_count": 3200}
    collected_reads: list[dict[str, Any]] = []
    events: list[dict[str, Any]] = []

    with (
        patch.object(BookTools, "execute", fake_book_execute),
        patch("backend.services.task_flows.llm.create_llm_client_from_config", return_value=fake_client),
    ):
        async for ev in execute_agent(agent_node, inputs, "freehand/prepare", models=models, scope=scope, reads=collected_reads):
            events.append(ev)

    # 1. 成功完成，且携带 Meter 计量信息
    done = events[-1]
    assert done["status"] == "done"
    assert "meter" in done
    assert done["meter"]["turn"] == 3
    assert done["meter"]["prune_count"] == 1
    assert done["meter"]["pruned_chars_saved"] > 5000
    assert done["meter"]["cost_usd"] is not None and done["meter"]["cost_usd"] > 0

    # 2. 第 3 轮发给模型的上下文体积显著小于第 2 轮（自主上下文裁剪生效）
    turn2_chars = measure_history_chars(fake_client.observed_histories[1])
    turn3_chars = measure_history_chars(fake_client.observed_histories[2])
    assert turn3_chars < turn2_chars * 0.55

    # 3. 所有思考签名块在第 3 轮历史中 100% 完好无损
    thoughts = [s for s in fake_client.observed_histories[2] if s.get("type") == "thought"]
    assert [t["signature"] for t in thoughts] == ["SIG_TURN_1", "SIG_TURN_2"]

    # 4. 服务端审计读取记录（collected_reads）100% 完整保留，未被 manage_context 删除
    assert [r["tool"] for r in collected_reads] == ["get_scope", "read_entity", "read_previous", "read_volume_state"]

    # 5. 最终报告里的 previous_text 仍包含服务端保存的完整原始前文（不是模型摘要）
    report = done["outputs"]["prepared_context"]
    assert len(report["previous_text"]) == 1
    assert report["previous_text"][0]["excerpt"] == bulky_prev_text

    # 6. 验证工具返回中附带了 FreeHand 单行 [meter] 状态行
    turn2_last_result = json.loads(fake_client.observed_histories[1][-1]["result"][0]["text"])
    assert "[meter] turn=" in turn2_last_result["agent_budget"]["meter"]


@pytest.mark.asyncio
async def test_freehand_mode_still_enforces_hard_unread_entity_guard():
    """验证 FreeHand 模式绝不放松硬防幻觉护栏：未调用 read_entity 的角色会被拒绝。"""
    novel_id = str(ObjectId())
    chap_id = str(ObjectId())
    scope = {"novel_id": novel_id, "target_type": "chapter", "target_id": chap_id, "reading_version": 1, "reading_intent": "chapter_before"}
    freehand_flow = freehand_preset_flow("write_chapter_by_ai")
    agent_node = next(n for n in freehand_flow.nodes if n.type == "agent")

    async def fake_book_execute(self: BookTools, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        self.reads.append({"tool": name, "arguments": arguments, "scope": self.scope, "fingerprint": "0" * 64})
        return {"target": self.scope, "plan": [], "neighbors": {}, "existing_children": []}

    # Turn 1 调 get_scope；Turn 2 试图直接采用未读的 char_999999；Turn 3 才正常结束（测错误反馈）
    scripted_turns = [
        [LLMToolCall(id="c1", name="get_scope", arguments={})],
        [
            LLMToolCall(
                id="c2",
                name="finish_preparation",
                arguments={
                    "target": scope,
                    "chapter_sources": {"parent_excerpts": [], "previous_chapter_ids": [], "relation_ids": []},
                    "boundaries": "b",
                    "selected_entities": {"character_ids": ["char_999999"], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []},
                    "selection_reasons": [{"resource_type": "character", "id": "char_999999", "reason": "幻觉角色"}],
                    "entity_needs": [],
                    "new_counts": {"character": 0, "faction": 0, "location": 0, "item": 0, "world_rule": 0},
                    "suggested_count": 1,
                    "coverage": "c",
                    "remaining": True,
                    "missing_required": [],
                },
            )
        ],
        [
            LLMToolCall(
                id="c3",
                name="finish_preparation",
                arguments={
                    "target": scope,
                    "chapter_sources": {"parent_excerpts": [], "previous_chapter_ids": [], "relation_ids": []},
                    "boundaries": "b",
                    "selected_entities": {"character_ids": [], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []},
                    "selection_reasons": [],
                    "entity_needs": [],
                    "new_counts": {"character": 0, "faction": 0, "location": 0, "item": 0, "world_rule": 0},
                    "suggested_count": 1,
                    "coverage": "c",
                    "remaining": True,
                    "missing_required": [],
                },
            )
        ],
    ]
    fake_client = _FakeToolClient(scripted_turns)
    llm_cfg = LLMConfig(
        default_provider="gemini_neon",
        providers={"gemini_neon": LLMProviderConfig(type="gemini", api_key="k", default_model="gemini-4-neon", enabled=True, supports_function_calling=True)},
    )
    models = FlowModels(freehand_flow, llm_cfg, parameters={}, use_stream=False)
    inputs = {"writing_context": json.dumps({"required_entities": {"character_ids": [], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []}}), "user_guidance": "", "target_word_count": 3000}

    with (
        patch.object(BookTools, "execute", fake_book_execute),
        patch("backend.services.task_flows.llm.create_llm_client_from_config", return_value=fake_client),
    ):
        events = [ev async for ev in execute_agent(agent_node, inputs, "freehand/prepare", models=models, scope=scope, reads=[])]

    # Turn 2 的未读实体调用必须收到 AGENT_REFERENCE_UNREAD 错误，绝不被放行
    turn3_input = fake_client.observed_histories[2]
    err_payload = json.loads(turn3_input[-1]["result"][0]["text"])
    assert err_payload["code"] == "AGENT_REFERENCE_UNREAD"
    assert events[-1]["status"] == "done"


# ---------------------------------------------------------------------------
# 6. FastAPI 预设 API 端到端测试（隔离临时目录）
# ---------------------------------------------------------------------------


def test_task_flow_presets_api_list_get_and_activate(tmp_path):
    app = FastAPI()
    app.include_router(task_flow_router)
    isolated_store = FlowStore(default_factory=builtin_flow, root=tmp_path)

    with patch.object(task_flow_store, "flow_store", return_value=isolated_store):
        client = TestClient(app)

        res_list = client.get("/api/task-flows/presets")
        assert res_list.status_code == 200
        presets = res_list.json()["presets"]
        assert len(presets) == 7
        assert any(p["task"] == "write_chapter_by_ai" for p in presets)

        res_get = client.get("/api/task-flows/presets/write_chapter_by_ai")
        assert res_get.status_code == 200
        assert res_get.json()["id"] == "freehand_write_chapter_by_ai"

        # 激活 FreeHand 预设为默认，且原有 classic 默认修订依然保存在 FlowStore 中可随时切回
        res_act = client.post("/api/task-flows/presets/write_chapter_by_ai/activate")
        assert res_act.status_code == 200
        body = res_act.json()
        assert body["default_ref"] == {"id": "freehand_write_chapter_by_ai", "revision": 1}

        res_flows = client.get("/api/task-flows", params={"task": "write_chapter_by_ai"})
        assert res_flows.status_code == 200
        flow_ids = {f["id"] for f in res_flows.json()["flows"]}
        assert {"default_write_chapter_by_ai", "freehand_write_chapter_by_ai"} <= flow_ids
        assert res_flows.json()["default_ref"]["id"] == "freehand_write_chapter_by_ai"

        # 重复激活幂等，不产生无意义重复修订
        res_act2 = client.post("/api/task-flows/presets/write_chapter_by_ai/activate")
        assert res_act2.status_code == 200
        assert res_act2.json()["default_ref"]["revision"] == 1


def test_agent_continuation_pickle_roundtrip_with_freehand_state():
    """验证新增的 FreeHand Meter 状态字段完全支持 agent_continuation 序列化与续跑。"""
    from backend.services.task_flows.agent import _AgentState
    from backend.services.task_flows.agent_continuation import (
        AgentContinuation,
        FlowContinuationState,
        claim_agent_continuation,
        release_agent_continuation,
        save_agent_continuation,
    )
    from backend.llm.models import LLMRequest

    scope = {"novel_id": str(ObjectId()), "target_type": "chapter", "target_id": str(ObjectId()), "reading_version": 1, "reading_intent": "chapter_before"}
    book = BookTools(scope, [])
    agent_state = _AgentState(
        instance_path="freehand/prepare",
        input_hash="a" * 64,
        request=LLMRequest(messages=[{"role": "user", "content": "hi"}]),
        tools=[],
        book=book,
        provider="gemini_neon",
        provider_config=LLMProviderConfig(type="gemini", api_key="k", default_model="gemini-4-neon", enabled=True),
        round_limit=16,
        call_limit=48,
        pruned_chars_saved=14200,
        prune_count=2,
    )
    flow_state = FlowContinuationState(agent=agent_state)
    raw = pickle.dumps(flow_state, protocol=5)
    restored = pickle.loads(raw)
    assert restored.agent.pruned_chars_saved == 14200
    assert restored.agent.prune_count == 2

    saved = save_agent_continuation(flow_state, binding="bind_hash", size=flow_state.size(), reason="budget")
    claimed = claim_agent_continuation(AgentContinuation(token=saved["token"], additional_rounds=4), binding="bind_hash", instance_path="freehand/prepare")
    assert claimed.agent.round_limit == 20
    assert claimed.agent.pruned_chars_saved == 14200
    release_agent_continuation(saved["token"], size=flow_state.size(), discard=True)


@pytest.mark.asyncio
async def test_freehand_presets_support_editor_preview():
    """验证 FreeHand 预设可在任务流编辑器的 preview_task_flow 中无报错预览。"""
    from backend.services.task_flows.preview import preview_task_flow

    for task in ("create_novel_by_ai", "write_chapter_by_ai"):
        flow = freehand_preset_flow(task)
        result = await preview_task_flow(flow.model_dump(mode="json"), scope={}, overrides=[])
        assert result["valid"] is True, f"Preview failed for {task}: {result['errors']}"
        assert result["status"] == "ready"
        assert len(result["steps"]) >= 3

