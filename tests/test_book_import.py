"""TXT 一键拆书导入工具的解析、FreeHand AI 提取、严格契约落库与 HTTP 路由测试。"""

from __future__ import annotations

import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import httpx
import pytest
from bson import ObjectId

from backend.app import app
from backend.llm.schemas.location_pydantic import LocationCreateV1
from backend.llm.schemas.volume_planning_pydantic import VolumePlanningV1
from backend.services.llm.novel_generation_contract import NovelCreateFieldsV1
from backend.services.novel.arc_contract import ArcCreateV1
from backend.services.novel.book_import_contract import (
    BookImportAIExtractionV1,
    BookImportApplyRequestV1,
    BookImportCharacterDraftV1,
    BookImportFactionDraftV1,
    BookImportForeshadowingDraftV1,
    BookImportItemDraftV1,
    BookImportLocationDraftV1,
    BookImportNextChapterDraftV1,
    BookImportNovelDraftV1,
    BookImportVolumePlanDraftV1,
    BookImportWorldRuleDraftV1,
)
from backend.services.novel.book_import_extractor import (
    build_book_import_sample_prompt,
    build_rule_based_extraction,
    extract_book_metadata,
)
from backend.services.novel.book_import_service import BookImportService
from backend.services.novel.chapter_contract import ChapterCreateV2
from backend.services.novel.character_fact_contract import (
    CharacterFactPreviewInputV1,
    CharacterFactValuesV1,
)
from backend.services.novel.faction_fact_contract import (
    FactionFactPreviewInputV1,
    FactionFactValuesV1,
)
from backend.services.novel.foreshadowing_contract import ForeshadowingCreateV1
from backend.services.novel.item_fact_contract import (
    ItemFactPreviewInputV1,
    ItemFactValuesV1,
)
from backend.services.novel.scene_contract import SceneCreateV1
from backend.services.novel.txt_parser_service import (
    MAX_CHAPTER_CONTENT_CHARS,
    TxtParserService,
    infer_title_from_filename,
)
from backend.services.novel.world_rule_service import _normalize_rule_content
from backend.services.novel.writing_context import require_volume_ready


SAMPLE_MULTI_VOL_TXT = """这是一段超过一百二十字的书前引子与内容简介。十年前，远洋货轮海燕号在东海大潮夜神秘失联，所有原始水文日志与液压闸门检修记录都在台风过境的混乱中人间蒸发。测绘员林默在老港口蛰伏十年，只为在旧堤封堰灌浆之前，找出兄长留下的最后一件铁证，揭开港口之下深埋的真相。

第一卷 暗潮初涌

第1章 沉船档案
雨滴敲在测绘站地下档案室的铁窗上。林默翻开泛黄的简报，发现附件页被人用美工刀齐根裁走。
他皱眉低声说道：“第一章的时候，或者说十年前那晚，到底是谁提前落下了闸门？”
2026年秋，港口突然发布了提前清淤的通知。

第2章 锚链小馆
傍晚六点半，老船长陈伯递来一碗滚烫的葱油面。酒馆角落两个轮机工压低声音议论着灰色快艇。
林默摸了摸口袋里只剩三根干火柴的火柴盒，心知今晚是最后的机会。

第二卷 满潮闸门

第3章 铁梯第四级
海雾比十分钟前更浓。林默翻过护栏踩上生锈的铁梯，发现第四级横梁早已蚀穿半截。
在闸门右侧第三块青砖缝里，他撬出了半块刻着04-17编号的黄铜潮汐符。

第4章 折返的强光
巡夜皮卡提前折返，惨白的手电光刺破雨幕。林默反手拿捏对方换班空岗的软肋，顺利脱身回到红砖窄巷。
"""


# =====================================================================
# 1. TXT 解析引擎测试
# =====================================================================


def test_infer_title_from_filename():
    assert infer_title_from_filename("《暗潮港口》作者：林渊（精校全本）.txt") == "暗潮港口"
    assert infer_title_from_filename("潮下六小时[完结]作者：某人.txt") == "潮下六小时"
    assert infer_title_from_filename("  dark_tide.txt ") == "dark_tide"


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "gb18030", "gbk"])
def test_decode_and_parse_multi_volume_chinese_txt(encoding: str):
    parser = TxtParserService()
    raw_bytes = SAMPLE_MULTI_VOL_TXT.encode(encoding)
    parsed = parser.parse_bytes(
        raw_bytes,
        filename="《暗潮港口》精校版.txt",
        chapters_per_arc=2,
        chapters_per_scene=2,
    )
    assert parsed.inferred_title == "暗潮港口"
    assert parsed.total_detected_chapters == 4
    assert len(parsed.selected_chapters) == 4
    assert parsed.preface.startswith("这是一段超过一百二十字")
    # 确认对话中的“第一章的时候...”和“2026年秋...”没有造成误切
    assert "第一章的时候" in parsed.selected_chapters[0].content
    assert "2026年秋" in parsed.selected_chapters[0].content
    # 确认正确识别了两卷
    assert len(parsed.volumes) == 2
    assert parsed.volumes[0].title == "第一卷 暗潮初涌"
    assert parsed.volumes[0].chapter_count == 2
    assert parsed.volumes[1].title == "第二卷 满潮闸门"
    assert parsed.volumes[1].chapter_count == 2
    assert parsed.total_selected_words == sum(ch.word_count for ch in parsed.selected_chapters)


def test_tail_and_range_extract_modes():
    parser = TxtParserService()
    tail_book = parser.parse_text(
        SAMPLE_MULTI_VOL_TXT,
        filename="暗潮港口.txt",
        extract_mode="tail",
        tail_chapter_count=2,
    )
    assert tail_book.total_detected_chapters == 4
    assert [c.source_index for c in tail_book.selected_chapters] == [3, 4]
    assert len(tail_book.volumes) == 1
    assert tail_book.volumes[0].title == "第二卷 满潮闸门"
    assert any(w.code == "tail_trimmed" for w in tail_book.warnings)

    range_book = parser.parse_text(
        SAMPLE_MULTI_VOL_TXT,
        filename="暗潮港口.txt",
        extract_mode="range",
        range_start=2,
        range_end=3,
    )
    assert [c.source_index for c in range_book.selected_chapters] == [2, 3]
    assert len(range_book.volumes) == 2
    assert any(w.code == "range_trimmed" for w in range_book.warnings)


def test_english_headings_and_fallback_window_split():
    parser = TxtParserService()
    en_txt = "Chapter 1 The Harbor\nRain poured over the pier.\n\nChapter 2 The Gate\nThe tide rose fast."
    en_book = parser.parse_text(en_txt, filename="harbor.txt")
    assert len(en_book.selected_chapters) == 2
    assert en_book.selected_chapters[0].title == "Chapter 1 The Harbor"

    # 纯无标题长文触发句末标点自动切分
    plain_txt = ("海风刮过锈蚀的防波堤，远处的航标灯在浓雾中一明一灭。" * 350)
    plain_book = parser.parse_text(plain_txt, filename="plain.txt")
    assert plain_book.used_fallback_split is True
    assert len(plain_book.selected_chapters) >= 2
    assert any(w.code == "fallback_window_split" for w in plain_book.warnings)


def test_oversized_chapter_auto_split_under_100k_limit():
    parser = TxtParserService()
    huge_body = ("林默沿着湿滑的青石堤岸一路向东走去，潮声在耳畔轰鸣。\n\n" * 4000)
    assert len(huge_body) > MAX_CHAPTER_CONTENT_CHARS
    parsed = parser.parse_text(f"第1章 超长章测试\n{huge_body}", filename="huge.txt")
    assert len(parsed.selected_chapters) >= 2
    assert all(len(ch.content) <= MAX_CHAPTER_CONTENT_CHARS for ch in parsed.selected_chapters)
    assert any(w.code == "oversized_chapter_split" for w in parsed.warnings)


# =====================================================================
# 2. FreeHand AI 拆书提取与优雅降级测试
# =====================================================================


def test_sample_prompt_respects_budget_for_long_books():
    parser = TxtParserService()
    chapters = [f"第{i}章 测试标题{i}\n" + ("这是第" + str(i) + "章的正文内容。") * 80 for i in range(1, 151)]
    parsed = parser.parse_text("\n\n".join(chapters), filename="百章长文.txt")
    prompt = build_book_import_sample_prompt(parsed, max_chars=12_000)
    assert len(prompt) <= 13_500
    assert "第1章" in prompt
    assert "第150章" in prompt
    assert "第 151 章" in prompt


@pytest.mark.asyncio
async def test_ai_extractor_success_and_graceful_fallback():
    parser = TxtParserService()
    parsed = parser.parse_text(SAMPLE_MULTI_VOL_TXT, filename="暗潮港口.txt")

    # 模拟 LLM 返回未标 protagonist 且含重复转折的提取结果，验证 normalize 自动纠偏
    fake_extraction = build_rule_based_extraction(parsed)
    fake_extraction.characters[0].role_type = "supporting"
    fake_extraction.volume_plan.key_turning_points = ["重复转折", "重复转折"]

    class FakeLLM:
        async def generate_structured(self, **kwargs):
            assert kwargs["schema"] is BookImportAIExtractionV1
            return fake_extraction

    extracted, used_ai, warnings = await extract_book_metadata(
        parsed,
        analysis_mode="ai_freehand",
        llm_service=FakeLLM(),
    )
    assert used_ai is True
    assert warnings == []
    assert any(c.role_type == "protagonist" for c in extracted.characters)
    assert len(extracted.volume_plan.key_turning_points) == 1

    # 模拟 LLM 异常，验证自动优雅降级为规则拆书且不报错
    class FailingLLM:
        async def generate_structured(self, **kwargs):
            raise RuntimeError("API key not configured")

    fallback, used_ai2, warnings2 = await extract_book_metadata(
        parsed,
        analysis_mode="ai_freehand",
        llm_service=FailingLLM(),
    )
    assert used_ai2 is False
    assert any(w.code == "ai_extraction_fallback" for w in warnings2)
    assert fallback.novel.title == "暗潮港口"
    assert any(c.role_type == "protagonist" for c in fallback.characters)


# =====================================================================
# 3. 端到端 HTTP 路由 + 官方严格契约全链路校验测试
# =====================================================================


@pytest.mark.asyncio
async def test_book_import_http_preview_and_apply_validates_all_domain_contracts(tmp_path, monkeypatch):
    service = BookImportService()
    monkeypatch.setattr("backend.api.default_routers.book_import_router.book_import_service", service)

    # 1. 通过真实 multipart 上传 GBK 编码 TXT 并预览（fast_rule）
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
        resp = await client.post(
            "/api/book-import/preview",
            files={"file": ("《暗潮港口》精校版.txt", SAMPLE_MULTI_VOL_TXT.encode("gbk"), "text/plain")},
            data={
                "extract_mode": "full",
                "chapters_per_arc": "2",
                "chapters_per_scene": "2",
                "analysis_mode": "fast_rule",
            },
        )
        assert resp.status_code == 200, resp.text
        preview_data = resp.json()
        preview_id = preview_data["preview_id"]
        assert preview_data["encoding"] in ("gb18030", "gbk")
        assert preview_data["selected_chapter_count"] == 4
        assert len(preview_data["volumes"]) == 2

        # 确认 GET /preview/{id} 可重读
        get_resp = await client.get(f"/api/book-import/preview/{preview_id}")
        assert get_resp.status_code == 200
        assert get_resp.json()["preview_id"] == preview_id

    # 构造一份全实体拉满的 extraction，专门用来验证每一个官方严格契约
    rich_extraction = BookImportAIExtractionV1(
        novel=BookImportNovelDraftV1(
            title="暗潮港口",
            genre="现实悬疑",
            tags=["海事悬疑", "港口", "海事悬疑"],  # 含重复，测试自动去重
            introduction="测绘员林默追查十年前沉船真相。",
            worldview="老港区与新港区并存的潮汐海港。",
            writing_style="冷峻克制",
            plot="前四章林默已取回04-17黄铜潮汐符。",
            number_of_chapters=60,
            words_per_chapter=2000,
        ),
        volume_plan=BookImportVolumePlanDraftV1(
            goal="查清东堤旧闸门与十年前沉船案的联系",
            premise="十年前海燕号失联疑点重重。",
            major_conflict="港务局抢在满潮前封堰灌浆销毁痕迹。",
            key_turning_points=["取得04-17黄铜潮汐符", "巡夜盘查脱身"],
            start_state="林默翻查被裁切的档案。",
            end_state="带着铜符撤离东堤。",
        ),
        factions=[
            BookImportFactionDraftV1(
                name="港务局",
                faction_type="官方机构",
                positioning="掌控东堤与航道权限",
                resources=["巡夜队", "巡夜队", "施工队"],  # 测试去重
                power_level=4,
                story_status="active",
            )
        ],
        characters=[
            BookImportCharacterDraftV1(
                name="林默",
                role_type="protagonist",
                importance_level="core",
                is_core_character=True,
                gender="男",
                age_group="青年",
                race="人类",
                identity="海事测绘站测绘员",
                appearance="瘦削沉静",
                personality="冷静克制",
                core_desire="查明兄长失踪真相",
                core_fear="线索被水泥永埋",
                psychological_state="高度警觉",
                public_state="普通测绘员",
                actual_goal="解读04-17潮汐符",
            )
        ],
        locations=[
            BookImportLocationDraftV1(
                name="东堤旧闸门",
                location_type="废弃设施",
                description="七十年代建成的潮汐纳潮闸门。",
            )
        ],
        items=[
            BookImportItemDraftV1(
                name="黄铜潮汐符",
                item_type="关键证物",
                description="刻着04-17的半块黄铜符。",
                owner_character_name="林默",
                lifecycle_status="held",
            ),
            BookImportItemDraftV1(
                name="旧铝合金手电筒",
                item_type="报废工具",
                description="进水短路的旧手电。",
                owner_character_name="林默",  # destroyed 时必须自动清零 owner
                lifecycle_status="destroyed",
            ),
            BookImportItemDraftV1(
                name="无主油布包",
                item_type="待查物件",
                description="归属未明的包裹。",
                owner_character_name="不存在的路人",  # held 无匹配人时必须自动降级 available
                lifecycle_status="held",
            ),
        ],
        world_rules=[
            BookImportWorldRuleDraftV1(
                name="朔望满潮窗口",
                category="自然规律",
                statement="大潮夜仅在平潮前后有二十分钟可下检修台。",
                priority=80,
            )
        ],
        foreshadowings=[
            BookImportForeshadowingDraftV1(
                title="04-17编号指向",
                content="半块黄铜潮汐符背面刻有04-17。",
                target_effect="引出十年前另一半铜符持有者。",
            )
        ],
        last_chapter_summary="林默避开巡夜人盘查带走铜符。",
        next_chapter=BookImportNextChapterDraftV1(
            title="第5章 锈铁与编号",
            goal="林默回到宿舍比对04-17与兄长水文日记",
            start_state="林默刚躲进红砖窄巷屋檐下",
            end_state="锁定编号对应的旧仓库位置",
            beats=["擦拭铜符", "翻查日记", "发现新线索"],
        ),
    )

    novel_oid = ObjectId()
    counters = {"vol": 0, "arc": 0, "scene": 0, "ch": 0, "fac": 0, "char": 0, "item": 0}
    captured = {"chapters": [], "next_chapter": None, "volumes": [], "items_after": []}

    async def fake_create_novel(req_dict, *, idempotency_key):
        payload = {k: v for k, v in req_dict.items() if k != "request_type"}
        NovelCreateFieldsV1.model_validate(payload)
        return {"_id": novel_oid, "version": 1, **payload}

    async def fake_preview_faction(nid, data):
        parsed_in = FactionFactPreviewInputV1.model_validate(data)
        return {"basis": {"validated_op": parsed_in.root.operation, "fields": parsed_in.root.fields}}

    async def fake_confirm_faction(nid, data, *, idempotency_key):
        assert data["confirmed"] is True
        FactionFactValuesV1.model_validate(data["after"])
        counters["fac"] += 1
        return {"faction_id": f"fac_{counters['fac']:06d}"}

    async def fake_preview_char(nid, data):
        parsed_in = CharacterFactPreviewInputV1.model_validate(data)
        return {"basis": {"validated_op": parsed_in.root.operation, "fields": parsed_in.root.fields}}

    async def fake_confirm_char(nid, data, *, idempotency_key):
        assert data["confirmed"] is True
        CharacterFactValuesV1.model_validate(data["after"])
        counters["char"] += 1
        return {"character_id": f"char_{counters['char']:06d}"}

    async def fake_create_loc(nid, loc_dto, *, idempotency_key):
        LocationCreateV1.model_validate(loc_dto.model_dump())
        return {"location_id": "loc_000001"}

    async def fake_create_rule(nid, rule_dict, *, idempotency_key):
        _normalize_rule_content(rule_dict, partial=False)
        return {"rule_id": "rule_000001"}

    async def fake_preview_item(nid, data):
        ItemFactPreviewInputV1.model_validate(data)
        return {"basis": {"operation": "create"}}

    async def fake_confirm_item(nid, data, *, idempotency_key):
        assert data["confirmed"] is True
        validated = ItemFactValuesV1.model_validate(data["after"])
        captured["items_after"].append(validated.model_dump())
        counters["item"] += 1
        return {"item_id": f"item_{counters['item']:06d}"}

    async def fake_create_vol(vol_dict, *, idempotency_key):
        VolumePlanningV1.model_validate(vol_dict["planning"])
        require_volume_ready(vol_dict)
        counters["vol"] += 1
        doc = {"_id": ObjectId(), **vol_dict}
        captured["volumes"].append(doc)
        return doc

    async def fake_create_arc(vid, arc_dto, *, idempotency_key):
        ArcCreateV1.model_validate(arc_dto.model_dump())
        counters["arc"] += 1
        return {"_id": ObjectId()}

    async def fake_create_scene(aid, scene_dto, *, idempotency_key):
        SceneCreateV1.model_validate(scene_dto.model_dump())
        counters["scene"] += 1
        return {"_id": ObjectId()}

    async def fake_run_tx(fn, name, require_transaction=True):
        return await fn(session=None)

    async def fake_create_chapters_batch(sid, items, *, session):
        docs = []
        for ch_dto, _key in items:
            ChapterCreateV2.model_validate(ch_dto.model_dump())
            counters["ch"] += 1
            wc = sum(not c.isspace() for c in ch_dto.content)
            doc = {"_id": ObjectId(), "title": ch_dto.title, "word_count": wc}
            captured["chapters"].append(doc)
            docs.append(doc)
        return docs

    async def fake_create_next_chapter(sid, ch_dto, *, idempotency_key):
        ChapterCreateV2.model_validate(ch_dto.model_dump())
        assert ch_dto.content == ""
        assert ch_dto.planning.pov_character_id == "char_000001"
        captured["next_chapter"] = ch_dto
        return {"_id": ObjectId()}

    async def fake_create_foreshadowing(nid, fs_dto, *, idempotency_key):
        ForeshadowingCreateV1.model_validate(fs_dto.model_dump())
        return {"foreshadowing_id": "fo_000001"}

    async def fake_readiness(nid):
        return SimpleNamespace(ready_for_world_and_volume=True)

    # 隔离 task_flow_store 到临时目录，顺带测试 activate_freehand_preset=True
    from backend.services.task_flows import store as tf_store
    from backend.services.task_flows.defaults import builtin_flow
    isolated_store = tf_store.FlowStore(default_factory=builtin_flow, root=tmp_path / "task_flows")
    monkeypatch.setattr(tf_store, "flow_store", lambda: isolated_store)

    with (
        patch("backend.services.novel.book_import_service.NovelService.create_manual_novel", side_effect=fake_create_novel),
        patch("backend.services.novel.book_import_service.preview_faction_facts", side_effect=fake_preview_faction),
        patch("backend.services.novel.book_import_service.confirm_faction_facts", side_effect=fake_confirm_faction),
        patch("backend.services.novel.book_import_service.preview_character_facts", side_effect=fake_preview_char),
        patch("backend.services.novel.book_import_service.confirm_character_facts", side_effect=fake_confirm_char),
        patch("backend.services.novel.book_import_service.LocationService.create_location", side_effect=fake_create_loc),
        patch("backend.services.novel.book_import_service.WorldRuleService.create_world_rule", side_effect=fake_create_rule),
        patch("backend.services.novel.book_import_service.preview_item_facts", side_effect=fake_preview_item),
        patch("backend.services.novel.book_import_service.confirm_item_facts", side_effect=fake_confirm_item),
        patch("backend.services.novel.book_import_service.VolumeService.create_volume", side_effect=fake_create_vol),
        patch("backend.services.novel.book_import_service.ArcService.create_arc", side_effect=fake_create_arc),
        patch("backend.services.novel.book_import_service.SceneService.create_scene", side_effect=fake_create_scene),
        patch("backend.services.novel.book_import_service.run_mongo_write_unit", side_effect=fake_run_tx),
        patch("backend.services.novel.book_import_service.ChapterService.create_chapters_in_session", side_effect=fake_create_chapters_batch),
        patch("backend.services.novel.book_import_service.ChapterService.create_chapter", side_effect=fake_create_next_chapter),
        patch("backend.services.novel.book_import_service.ForeshadowingService.create", side_effect=fake_create_foreshadowing),
        patch("backend.services.novel.book_import_service.InitializationReadinessService.get_readiness", side_effect=fake_readiness),
    ):
        apply_req = BookImportApplyRequestV1(
            preview_id=preview_id,
            extraction=rich_extraction,
            excluded_source_indices=[2],  # 故意排除第2章，验证仅导入3章
            create_next_chapter_placeholder=True,
            ensure_writing_ready=True,
            activate_freehand_preset=True,
        )
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            apply_resp = await client.post(
                "/api/book-import/apply",
                json=apply_req.model_dump(mode="json"),
                headers={"Idempotency-Key": "test-import-key-001"},
            )
            assert apply_resp.status_code == 200, apply_resp.text
            res = apply_resp.json()

            # 同幂等键重放应直接返回缓存结果且不重复写入
            replay_resp = await client.post(
                "/api/book-import/apply",
                json=apply_req.model_dump(mode="json"),
                headers={"Idempotency-Key": "test-import-key-001"},
            )
            assert replay_resp.status_code == 200
            assert replay_resp.json() == res

    assert res["novel_id"] == str(novel_oid)
    assert res["ready_for_world_and_volume"] is True
    assert res["volumes_created"] == 2
    assert res["chapters_created"] == 3
    assert res["factions_created"] == 1
    assert res["characters_created"] == 1
    assert res["locations_created"] == 1
    assert res["items_created"] == 3
    assert res["world_rules_created"] == 1
    assert res["foreshadowings_created"] == 1
    assert res["next_chapter_id"] is not None
    assert res["freehand_preset_activated"] is True

    # 验证 3 件物品的生命周期与持有人边界处理完全合法
    assert captured["items_after"][0] == {
        "lifecycle_status": "held",
        "owner_character_id": "char_000001",
        "controlling_faction_id": None,
        "current_location_id": None,
    }
    assert captured["items_after"][1]["lifecycle_status"] == "destroyed"
    assert captured["items_after"][1]["owner_character_id"] is None
    assert captured["items_after"][2]["lifecycle_status"] == "available"
    assert captured["items_after"][2]["owner_character_id"] is None
    # 验证已排除第2章
    assert [c["title"] for c in captured["chapters"]] == ["第1章 沉船档案", "第3章 铁梯第四级", "第4章 折返的强光"]
    # 验证 FreeHand 预设确实被设为 write_chapter_by_ai 默认方案
    default_flow = tf_store.flow_store().get_default("write_chapter_by_ai")
    assert default_flow.id == "freehand_write_chapter_by_ai"
