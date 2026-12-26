#!/usr/bin/env python3
"""Classic Harness vs. FreeHand Harness 定量对比评测脚本。

用法：
  # 1. 零费用离线确定性基准评测（执行真实后端引擎、真实 Agent 循环、真实计量表与上下文裁剪）
  python benchmarks/freehand_eval/run_benchmark.py --mode simulated

  # 2. 真实模型 A/B 对比评测（需要 user_data/config/config.yaml 中已启用对应 Provider，如 gemini_neon）
  python benchmarks/freehand_eval/run_benchmark.py --mode live --provider gemini_neon
"""

from __future__ import annotations

import argparse
import asyncio
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path
import sys
import time
from typing import Any
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from bson import ObjectId

from backend.llm.config import LLMConfig, LLMProviderConfig, get_llm_config
from backend.llm.factory import create_llm_client
from backend.llm.models import LLMRequest, LLMToolCall, LLMToolTurn, TokenUsage
from backend.services.task_flows.agent import build_agent_request, execute_agent
from backend.services.task_flows.agent_contract import AgentNodeConfigV1
from backend.services.task_flows.book_tools import BookTools
from backend.services.task_flows.defaults import builtin_flow
from backend.services.task_flows.freehand_harness import (
    estimate_cost_usd,
    estimate_tokens_from_chars,
    measure_history_chars,
)
from backend.services.task_flows.freehand_presets import (
    freehand_preset_flow,
    list_freehand_presets,
)
from backend.services.task_flows.llm import FlowModels


BENCHMARK_MODEL = "gemini-4-neon"
OUTPUT_JSON = Path(__file__).with_name("latest_report.json")


def _build_realistic_fixture() -> dict[str, Any]:
    """构造带早段伏笔、信息差秘密与多章前文的长篇小说测试语料。"""
    novel_id = str(ObjectId())
    chap_id = str(ObjectId())
    prev_chaps = [str(ObjectId()) for _ in range(3)]
    # 第 3 章长达 10,500 字，关键伏笔埋在开头第 120 字处——classic 6000 字尾段截断会直接丢失！
    early_clue = "【关键伏笔·第3章开头】沈砚将半块裂纹铜符藏进了潮汐闸门右侧第三块砖缝，并嘱咐林默不到满月潮汐绝不可触碰。"
    ch3_body = early_clue + "\n" + ("海雾沿着锈蚀的铁梯缓缓上升，港口值夜人的提灯在远处忽明忽暗，浪涛一次次冲刷着老码头的石阶。" * 235)
    ch2_body = "【第2章线索】林默在档案馆里发现海事局旧账本被人撕去三页，只剩下一枚潮汐学会的暗印。" + ("档案室里弥漫着旧纸与咸涩海风的气息。" * 180)
    ch1_body = "【第1章开篇】暴雨之夜，林默接到失踪十年的兄长沈砚寄来的匿名潮汐表。" + ("雨滴密集地敲打着阁楼玻璃窗。" * 160)
    return {
        "novel_id": novel_id,
        "target_chapter_id": chap_id,
        "prev_chapter_ids": prev_chaps,
        "chapters": {
            prev_chaps[0]: {"title": "第3章 满潮前的闸门", "content": ch3_body},
            prev_chaps[1]: {"title": "第2章 缺页的旧账", "content": ch2_body},
            prev_chaps[2]: {"title": "第1章 匿名潮汐表", "content": ch1_body},
        },
        "early_clue_marker": "半块裂纹铜符藏进了潮汐闸门右侧第三块砖缝",
        "search_dump": [
            {"id": f"ev_{i}", "title": f"历史航运档案条目 #{i}", "snippet": "海事局例行潮位记录与无关船只停靠明细。" * 20}
            for i in range(12)
        ],
    }


def eval_static_prompt_and_topology() -> dict[str, Any]:
    """评测 1：对比 7 套核心工作流的静态提示词体积、LLM 节点数与技能目录冗余。"""
    scope = {
        "novel_id": str(ObjectId()),
        "target_type": "chapter",
        "target_id": str(ObjectId()),
        "reading_version": 1,
        "reading_intent": "chapter_before",
    }
    rows = []
    total_classic_llm_nodes = 0
    total_freehand_llm_nodes = 0
    total_classic_prompt_chars = 0
    total_freehand_prompt_chars = 0

    for item in list_freehand_presets():
        task = item["task"]
        classic = builtin_flow(task)
        freehand = freehand_preset_flow(task)

        def _measure_flow(flow) -> dict[str, int]:
            llm_nodes = [n for n in flow.nodes if n.type == "llm"]
            agent_nodes = [n for n in flow.nodes if n.type == "agent"]
            llm_prompt_chars = sum(len(n.config.get("prompt", "")) + len(n.config.get("system_prompt", "")) for n in llm_nodes)
            agent_sys_chars = 0
            agent_user_chars = 0
            for a in agent_nodes:
                cfg = AgentNodeConfigV1.model_validate(a.config)
                dummy_inputs = {k: "" for k in a.inputs}
                if "writing_context" in dummy_inputs:
                    dummy_inputs["writing_context"] = "{}"
                if "count" in dummy_inputs:
                    dummy_inputs["count"] = 3
                if "count_mode" in dummy_inputs:
                    dummy_inputs["count_mode"] = "fixed"
                if "target_word_count" in dummy_inputs:
                    dummy_inputs["target_word_count"] = 3000
                t_type = "chapter" if task == "write_chapter_by_ai" else "scene" if task == "plan_chapters_by_ai" else "arc" if task in {"plan_scenes_by_ai", "generate_arc_plot_by_ai"} else "volume"
                req, _ = build_agent_request(cfg, dummy_inputs, task=task, scope={**scope, "target_type": t_type}, parameters={})
                agent_sys_chars += len(req.system_prompt)
                agent_user_chars += len(a.config.get("prompt", ""))
            return {
                "total_nodes": len(flow.nodes),
                "llm_nodes": len(llm_nodes),
                "llm_prompt_chars": llm_prompt_chars,
                "agent_system_chars": agent_sys_chars,
                "agent_prompt_chars": agent_user_chars,
                "total_static_chars": llm_prompt_chars + agent_sys_chars + agent_user_chars,
            }

        c_stat = _measure_flow(classic)
        f_stat = _measure_flow(freehand)
        total_classic_llm_nodes += c_stat["llm_nodes"]
        total_freehand_llm_nodes += f_stat["llm_nodes"]
        total_classic_prompt_chars += c_stat["total_static_chars"]
        total_freehand_prompt_chars += f_stat["total_static_chars"]
        reduction_pct = round((1 - f_stat["total_static_chars"] / max(1, c_stat["total_static_chars"])) * 100, 1)
        rows.append({
            "task": task,
            "classic": c_stat,
            "freehand": f_stat,
            "prompt_reduction_pct": reduction_pct,
            "llm_nodes_saved": c_stat["llm_nodes"] - f_stat["llm_nodes"],
        })

    return {
        "tasks": rows,
        "summary": {
            "total_classic_llm_nodes": total_classic_llm_nodes,
            "total_freehand_llm_nodes": total_freehand_llm_nodes,
            "llm_node_reduction_pct": round((1 - total_freehand_llm_nodes / total_classic_llm_nodes) * 100, 1),
            "total_classic_static_chars": total_classic_prompt_chars,
            "total_freehand_static_chars": total_freehand_prompt_chars,
            "overall_prompt_reduction_pct": round((1 - total_freehand_prompt_chars / total_classic_prompt_chars) * 100, 1),
        },
    }


class _BenchmarkLLMClient:
    """精确按实际送入模型的真实字节/字符计算 Token 与费用，对比 Classic 与 FreeHand 的上下文膨胀曲线。"""

    def __init__(self, scripted_turns: list[list[LLMToolCall]], model: str = BENCHMARK_MODEL):
        self.scripted_turns = list(scripted_turns)
        self.model = model
        self.turn = 0
        self.per_turn_context_chars: list[int] = []
        self.per_turn_input_tokens: list[int] = []
        self.total_usage = TokenUsage()
        self.before_send = None
        self._http_client = None

    async def tool_turn(self, request, tools, *, history=None, results=None) -> LLMToolTurn:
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
        system_chars = len(request.system_prompt or "")
        tools_chars = len(json.dumps([t.model_dump() for t in tools], ensure_ascii=False))
        history_chars = measure_history_chars(steps)
        total_in_chars = system_chars + tools_chars + history_chars
        in_tokens = estimate_tokens_from_chars(total_in_chars)
        # 模拟前缀缓存命中（仅系统提示 + 首轮固定输入在后续轮次命中缓存）
        cached = estimate_tokens_from_chars(system_chars + tools_chars) if self.turn > 0 else 0
        out_tokens = 220

        self.per_turn_context_chars.append(total_in_chars)
        self.per_turn_input_tokens.append(in_tokens)

        calls = self.scripted_turns[self.turn]
        self.turn += 1
        steps.append({"type": "thought", "signature": f"GEMINI_NEON_SIG_{self.turn}"})
        for c in calls:
            steps.append({"type": "function_call", "id": c.id, "name": c.name, "arguments": c.arguments})

        usage = TokenUsage(input_tokens=in_tokens, cached_input_tokens=cached, output_tokens=out_tokens, total_tokens=in_tokens + out_tokens)
        self.total_usage = TokenUsage(
            input_tokens=self.total_usage.input_tokens + usage.input_tokens,
            cached_input_tokens=self.total_usage.cached_input_tokens + usage.cached_input_tokens,
            output_tokens=self.total_usage.output_tokens + usage.output_tokens,
            total_tokens=self.total_usage.total_tokens + usage.total_tokens,
        )
        return LLMToolTurn(content="", calls=calls, history=steps, usage=usage, finish_reason="requires_action")


async def eval_agent_multi_round_efficiency() -> dict[str, Any]:
    """评测 2：5 轮真实 Agent 循环对照实验（Classic vs FreeHand），量化上下文膨胀、成本、前文伏笔召回与审计完整性。"""
    fixture = _build_realistic_fixture()
    scope = {
        "novel_id": fixture["novel_id"],
        "target_type": "chapter",
        "target_id": fixture["target_chapter_id"],
        "reading_version": 1,
        "reading_intent": "chapter_before",
    }
    ch3_id, ch2_id, ch1_id = fixture["prev_chapter_ids"]

    async def fake_execute(self: BookTools, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
        if name == "get_scope":
            out = {"target": self.scope, "plan": [{"resource_type": "chapter", "id": fixture["target_chapter_id"], "title": "第4章 灯塔潮汐"}], "neighbors": {}, "existing_children": []}
        elif name == "search_book":
            out = {"items": fixture["search_dump"], "offset": 0, "limit": 20, "has_more": False, "total_matches": len(fixture["search_dump"])}
        elif name == "search_entities":
            out = {"items": [{"resource_type": "character", "id": f"char_{i:06d}", "name": f"人物{i}", "summary": "港口档案无关背景人物描述。" * 12} for i in range(1, 15)], "offset": 0, "limit": 20, "has_more": False}
        elif name == "read_entity":
            item = {"resource_type": "character", "id": "char_000001", "name": "林默", "facts": {"values": {"psychological_state": "怀疑兄长遇害但尚未见到铜符", "abilities": ["潮汐测绘"]}}}
            self.selected_entities[("character", "char_000001")] = item
            self.sources[("character", "char_000001")] = {"resource_type": "character", "id": "char_000001", "version": 1}
            out = {"items": [item]}
        elif name == "read_volume_state":
            st = {"id": "vs_1", "character_id": "char_000001", "current_goal": "核查灯塔闸门异常"}
            self.volume_states["vs_1"] = st
            out = {"states": [st], "relations": [], "character_facts": []}
        elif name == "read_previous":
            offset = arguments.get("offset", 0)
            limit = arguments.get("limit", 1)
            max_chars = 50000 if arguments.get("full_chapter") else arguments.get("excerpt_characters", 6000)
            items = []
            for cid in fixture["prev_chapter_ids"][offset:offset + limit]:
                body = fixture["chapters"][cid]["content"]
                excerpt = body[-max_chars:] if len(body) > max_chars else body
                rec = {
                    "id": cid, "title": fixture["chapters"][cid]["title"],
                    "excerpt": excerpt, "excerpt_start": len(body) - len(excerpt),
                    "truncated": len(body) > max_chars, "content_fingerprint": "f" * 64,
                }
                self.previous_text[f"{cid}:{rec['excerpt_start']}:{len(body)}"] = rec
                items.append(rec)
            out = {"items": items, "offset": offset, "limit": limit, "has_more": False}
        else:
            out = {"items": []}
        self.reads.append({"tool": name, "arguments": arguments, "scope": self.scope, "fingerprint": "0" * 64})
        return out

    final_report_args = {
        "target": scope,
        "chapter_sources": {"parent_excerpts": [], "previous_chapter_ids": [ch3_id, ch2_id], "relation_ids": []},
        "boundaries": "紧接第3章，进入灯塔检查砖缝铜符线索。",
        "selected_entities": {"character_ids": ["char_000001"], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []},
        "selection_reasons": [{"resource_type": "character", "id": "char_000001", "reason": "视角主角"}],
        "entity_needs": [],
        "new_counts": {"character": 0, "faction": 0, "location": 0, "item": 0, "world_rule": 0},
        "suggested_count": 1,
        "coverage": "已完成前文与核心人物核对",
        "remaining": True,
        "missing_required": [],
    }

    # Classic 模式：传统 6000 字尾段阅读 + 无上下文裁剪，历史持续堆积 5 轮
    classic_turns = [
        [LLMToolCall(id="c1", name="get_scope", arguments={}), LLMToolCall(id="c2", name="search_book", arguments={"resource_type": "chapter", "query": "潮汐"})],
        [LLMToolCall(id="c3", name="search_entities", arguments={"resource_type": "character", "query": ""})],
        [LLMToolCall(id="c4", name="read_previous", arguments={"offset": 0, "limit": 2, "excerpt_characters": 6000})],
        [LLMToolCall(id="c5", name="read_entity", arguments={"resource_type": "character", "ids": ["char_000001"]}), LLMToolCall(id="c6", name="read_volume_state", arguments={"resource_type": "character", "ids": ["char_000001"]})],
        [LLMToolCall(id="c7", name="finish_preparation", arguments=final_report_args)],
    ]

    # FreeHand 模式：full_chapter=True 完整召回第 3 章早段伏笔 + 消化完大段搜索/前文后主动 manage_context 裁剪冗余
    freehand_turns = [
        [LLMToolCall(id="f1", name="get_scope", arguments={}), LLMToolCall(id="f2", name="search_book", arguments={"resource_type": "chapter", "query": "潮汐"})],
        [
            LLMToolCall(id="f3", name="search_entities", arguments={"resource_type": "character", "query": ""}),
            LLMToolCall(id="f_prune_1", name="manage_context", arguments={"action": "prune", "edits": [{"call_id": "f2", "summary": "检索 12 条航运档案均为例行记录，无新增硬约束。"}]}),
        ],
        [
            LLMToolCall(id="f4", name="read_previous", arguments={"offset": 0, "limit": 2, "full_chapter": True}),
            LLMToolCall(id="f_prune_2", name="manage_context", arguments={"action": "prune", "edits": [{"call_id": "f3", "summary": "人物列表中仅需读取主角 char_000001（林默）。"}]}),
        ],
        [
            LLMToolCall(id="f5", name="read_entity", arguments={"resource_type": "character", "ids": ["char_000001"]}),
            LLMToolCall(id="f6", name="read_volume_state", arguments={"resource_type": "character", "ids": ["char_000001"]}),
            LLMToolCall(id="f_prune_3", name="manage_context", arguments={"action": "prune", "edits": [{"call_id": "f4", "summary": "已读第2/3章全文：第3章开头埋有半块裂纹铜符藏在潮汐闸门右侧第三块砖缝的伏笔。"}]}),
        ],
        [LLMToolCall(id="f7", name="finish_preparation", arguments=final_report_args)],
    ]

    async def _run_one(flow, turns) -> dict[str, Any]:
        node = next(n for n in flow.nodes if n.type == "agent")
        client = _BenchmarkLLMClient(turns, model=BENCHMARK_MODEL)
        cfg = LLMConfig(
            default_provider="gemini_neon",
            providers={"gemini_neon": LLMProviderConfig(type="gemini", api_key="bench", default_model=BENCHMARK_MODEL, enabled=True, supports_function_calling=True)},
        )
        models = FlowModels(flow, cfg, parameters={}, use_stream=False)
        inputs = {"writing_context": json.dumps({"required_entities": {"character_ids": ["char_000001"], "faction_ids": [], "location_ids": [], "item_ids": [], "rule_ids": []}}, ensure_ascii=False), "user_guidance": "自然推进，贴合前文雨夜悬疑语感", "target_word_count": 3200}
        reads: list[dict[str, Any]] = []
        with (
            patch.object(BookTools, "execute", fake_execute),
            patch("backend.services.task_flows.llm.create_llm_client_from_config", return_value=client),
        ):
            events = [ev async for ev in execute_agent(node, inputs, f"{flow.id}/prepare", models=models, scope=scope, reads=reads)]
        done = events[-1]
        report = done["outputs"]["prepared_context"]
        ch3_rec = next(item for item in report["previous_text"] if item["id"] == ch3_id)
        clue_preserved = fixture["early_clue_marker"] in ch3_rec["excerpt"]
        cost = estimate_cost_usd(BENCHMARK_MODEL, client.total_usage)
        return {
            "rounds": client.turn,
            "cumulative_input_tokens": client.total_usage.input_tokens,
            "cumulative_cached_tokens": client.total_usage.cached_input_tokens,
            "cumulative_output_tokens": client.total_usage.output_tokens,
            "peak_context_chars": max(client.per_turn_context_chars),
            "final_turn_context_chars": client.per_turn_context_chars[-1],
            "per_turn_context_chars": client.per_turn_context_chars,
            "estimated_cost_usd": cost,
            "early_clue_recalled": clue_preserved,
            "server_audit_reads_count": len(reads),
            "meter_emitted": "meter" in done,
            "pruned_chars_saved": done.get("meter", {}).get("pruned_chars_saved", 0),
        }

    classic_res = await _run_one(builtin_flow("write_chapter_by_ai"), classic_turns)
    freehand_res = await _run_one(freehand_preset_flow("write_chapter_by_ai"), freehand_turns)

    return {
        "model": BENCHMARK_MODEL,
        "classic": classic_res,
        "freehand": freehand_res,
        "deltas": {
            "input_tokens_change_pct": round((freehand_res["cumulative_input_tokens"] - classic_res["cumulative_input_tokens"]) / classic_res["cumulative_input_tokens"] * 100, 1),
            "final_context_change_pct": round((freehand_res["final_turn_context_chars"] - classic_res["final_turn_context_chars"]) / classic_res["final_turn_context_chars"] * 100, 1),
            "cost_change_pct": round((freehand_res["estimated_cost_usd"] - classic_res["estimated_cost_usd"]) / classic_res["estimated_cost_usd"] * 100, 1),
            "early_clue_recall_gain": f"{classic_res['early_clue_recalled']} -> {freehand_res['early_clue_recalled']}",
            "audit_reads_intact": classic_res["server_audit_reads_count"] == freehand_res["server_audit_reads_count"],
        },
    }


async def eval_live_ab(provider_alias: str) -> dict[str, Any]:
    """可选真实 LLM A/B 对比（仅在显式 --mode live 时运行，会产生真实 API 费用）。"""
    client = create_llm_client(provider_alias)
    sample_ctx = json.dumps({
        "plan": [{"resource_type": "chapter", "title": "第4章 满潮前的闸门", "planning": {"goal": "林默在潮汐闸门第三块砖缝找到半块裂纹铜符，但遭遇港务巡夜人盘查，凭急智脱身。"}}],
        "selected_entities": [{"resource_type": "character", "id": "char_000001", "name": "林默", "facts": {"values": {"personality": "冷静克制、观察入微", "psychological_state": "急切寻找兄长下落但不敢惊动海事局"}}}],
        "previous_text": [{"title": "第3章", "excerpt": "雨势越来越急，潮水漫过了最底层的石阶。林默收起潮汐表，抬头望向雾中那座熄灭已久的旧闸门。"}],
        "user_guidance": "写 900 字左右片段，注重环境细节和克制悬疑感，不要结尾总结升华。",
    }, ensure_ascii=False)

    ai_cliches = ["深吸一口气", "眼中闪过一丝", "嘴角勾起一抹", "不禁", "仿佛", "这一刻", "他知道，", "总而言之"]

    async def _call(label: str, template: str) -> dict[str, Any]:
        prompt = template.replace("{writing_context}", sample_ctx)
        t0 = time.perf_counter()
        resp = await client.text_generate(LLMRequest(messages=[{"role": "user", "content": prompt}]))
        elapsed = round(time.perf_counter() - t0, 2)
        cliche_hits = sum(resp.content.count(word) for word in ai_cliches)
        return {
            "label": label,
            "model": resp.model,
            "elapsed_seconds": elapsed,
            "usage": resp.usage.model_dump(),
            "estimated_cost_usd": estimate_cost_usd(resp.model, resp.usage),
            "output_chars": len(resp.content),
            "ai_cliche_hits": cliche_hits,
            "preview": resp.content[:300],
        }

    classic_llm = next(n for n in builtin_flow("write_chapter_by_ai").nodes if n.type == "llm")
    freehand_llm = next(n for n in freehand_preset_flow("write_chapter_by_ai").nodes if n.type == "llm")
    try:
        c_out = await _call("classic", classic_llm.config["prompt"])
        f_out = await _call("freehand", freehand_llm.config["prompt"])
        return {"provider": provider_alias, "classic": c_out, "freehand": f_out}
    finally:
        http_client = getattr(client, "_http_client", None)
        if http_client is not None:
            await http_client.aclose()


async def main() -> None:
    parser = argparse.ArgumentParser(description="Classic vs. FreeHand A/B Benchmark")
    parser.add_argument("--mode", choices=["simulated", "live"], default="simulated")
    parser.add_argument("--provider", default="", help="Provider alias in config.yaml (for --mode live)")
    args = parser.parse_args()

    report: dict[str, Any] = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "mode": args.mode,
        "static_topology_and_prompt": eval_static_prompt_and_topology(),
        "agent_multi_round_efficiency": await eval_agent_multi_round_efficiency(),
    }
    if args.mode == "live":
        if not args.provider:
            raise SystemExit("--mode live 需要指定 --provider <alias>")
        report["live_ab"] = await eval_live_ab(args.provider)

    OUTPUT_JSON.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

    s = report["static_topology_and_prompt"]["summary"]
    a = report["agent_multi_round_efficiency"]
    d = a["deltas"]
    print("=== Classic vs. FreeHand Quantitative Evaluation ===")
    print(f"1. 静态提示词总字符削减: {s['total_classic_static_chars']} -> {s['total_freehand_static_chars']} ({s['overall_prompt_reduction_pct']}% reduction)")
    print(f"2. 核心 7 套流程 LLM 节点总数: {s['total_classic_llm_nodes']} -> {s['total_freehand_llm_nodes']} ({s['llm_node_reduction_pct']}% reduction)")
    print(f"3. 5 轮 Agent 累计输入 Token ({a['model']}): {a['classic']['cumulative_input_tokens']} -> {a['freehand']['cumulative_input_tokens']} ({d['input_tokens_change_pct']:+.1f}%)")
    print(f"4. 终轮上下文体积 (chars): {a['classic']['final_turn_context_chars']} -> {a['freehand']['final_turn_context_chars']} ({d['final_context_change_pct']:+.1f}%)")
    print(f"5. 估算费用 ({a['model']}): ${a['classic']['estimated_cost_usd']:.5f} -> ${a['freehand']['estimated_cost_usd']:.5f} ({d['cost_change_pct']:+.1f}%)")
    print(f"6. 前文早段伏笔召回 (10.5k 字第3章): Classic={a['classic']['early_clue_recalled']} -> FreeHand={a['freehand']['early_clue_recalled']}")
    print(f"7. 服务端事务审计读取记录完整保留: {d['audit_reads_intact']} (classic={a['classic']['server_audit_reads_count']}, freehand={a['freehand']['server_audit_reads_count']})")
    print(f"Report written to: {OUTPUT_JSON}")


if __name__ == "__main__":
    asyncio.run(main())
