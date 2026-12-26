# AI_NovelGenerator × FreeHand 前沿模型优化与评估报告

本项目基于 [YILING0013/AI_NovelGenerator](https://github.com/YILING0013/AI_NovelGenerator)（AGPL-3.0）构建，借鉴微软研究院 [microsoft/FreeHand](https://github.com/microsoft/FreeHand)（*Freehand: The Bitter Lesson Comes to Agent Harnesses*, `arXiv:2612.02442`）的核心理念，针对 **Gemini Neon 等前沿旗舰模型** 进行了工程级 Harness 优化，同时 100% 保留原版经典模式（Classic）与强事务/位置事实账本护栏。

---

## 一、优化动机（为什么原版对前沿模型存在“牢笼效应”）

`AI_NovelGenerator` 原版在数据层拥有极高水准的**剧情位置事实账本、不可变原文引文、防剧透边界与 MongoDB 事务重放校验**；但在 Agent Harness 与任务流层，部分面向早期/弱模型设计的护栏对前沿旗舰模型形成了明显制约：

1. **防御性法条与冗长规训提示词**：资料整理 Agent 注入超过 1,500 字符的步进指令与技能目录，正文提示词超过 1,000 字符且通篇是负面禁止清单，消耗前沿模型注意力并压抑叙事张力。
2. **过度串行拆解的工作流**：立项（`create_novel_by_ai`）强拆 4 步串行 LLM 调用；篇章/场景/章计划（`plan_*_by_ai`）与剧情（`generate_*_plot_by_ai`）附带冗余的二次审校/精修 LLM 节点，成倍增加调用成本与延迟。
3. **只增不减的上下文膨胀与盲飞循环**：Agent 历史工具返回持续堆积产生 $O(R^2)$ 令牌开销，且每轮不向模型反馈当前上下文体积、缓存命中、估算费用与耗时。
4. **人为切碎前文视野**：`max_rounds` 硬锁死 8 轮，`read_previous` 默认仅返回 6,000 字尾段（上限 12,000 字），导致超过 6,000 字章节开头埋下的关键伏笔在续写时被截断丢失。

---

## 二、核心工程改造清单

| 模块 | 新增/修改文件 | 核心改动 |
| :--- | :--- | :--- |
| **FreeHand 核心护栏引擎** | `backend/services/task_flows/freehand_harness.py` | 极简描述性环境提示（~200 词）；`FreehandMeter` 每轮上下文/Token/缓存/USD费用/耗时计量表；覆盖全部 **5 种 LLM 客户端原生历史格式**（OpenAI Chat、OpenAI/DeepSeek Responses、Gemini Interactions、Gemini GenerateContent、Anthropic Claude）的签名安全上下文裁剪引擎（`manage_context`） |
| **Agent 运行循环升级** | `backend/services/task_flows/agent.py`<br>`backend/services/task_flows/agent_contract.py`<br>`backend/services/task_flows/engine.py`<br>`backend/services/task_flows/preview.py` | 新增 `harness_mode: "classic" \| "freehand"` 与 `enable_meter`；放宽预算上限（`max_rounds <= 32`、`max_tool_calls <= 96`）；接入 `manage_context`（`list`/`prune`）工具，**严格隔离服务端 `state.reads` 与 `book.guards` 审计记录**（与 FreeHand 外部 `calltrace` 一致，不破坏事务重放） |
| **前文整章阅读** | `backend/services/task_flows/book_tools.py` | `read_previous` 支持 `full_chapter=true` 与最高 50,000 字窗口，同时保持 `full_chapter=False` 时序列化完全省略该键，与历史 `BookReadV1` 指纹 100% 兼容；绝不越界读取当前或未来章节 |
| **5 家客户端缓存 Token 计量** | `backend/llm/models.py`<br>`backend/llm/{openai,responses,gemini,gemini_interactions,claude}_client.py` | `TokenUsage` 新增 `cached_input_tokens`，统一提取 5 家协议的缓存命中 Token 以支持精准计费 |
| **7 套 FreeHand 预设与 API** | `backend/services/task_flows/freehand_presets.py`<br>`backend/api/default_routers/task_flow_router.py` | 提供 `write_chapter_by_ai`、`create_novel_by_ai`、`plan_{arcs,scenes,chapters}_by_ai`、`generate_{volume,arc}_plot_by_ai` 7 套已通过严格校验的 FreeHand 预设，新增 `GET /api/task-flows/presets`、`GET /api/task-flows/presets/{task}`、`POST /api/task-flows/presets/{task}/activate`（保留原 Classic 修订可随时回切） |
| **前端编辑器与双语支持** | `frontend/src/types/taskFlow.ts`<br>`frontend/src/components/task-flows/TaskFlowEditor.tsx`<br>`frontend/src/i18n/messages/{zh,en}.json` | 在节点属性面板开放 `harness_mode`、`enable_meter`、`manage_context` 工具勾选与放宽后的轮次/调用上限 |

---

## 三、自动化测试验证结果

运行命令：`pytest -v tests/test_freehand_harness.py`（完整结果：**17 / 17 PASSED**，0 失败）：

- **向后兼容**：全部 25 套原版内置流程均通过 `validate_task_definition` + `require_prepared_generation`，且默认 `harness_mode="classic"` 零变化。
- **FreeHand 预设合法性**：全部 7 套 FreeHand 预设均通过静态拓扑校验、前置整理连线校验及编辑器无损预览（`preview_task_flow`）。
- **5 家客户端思考签名零破坏**：参数化测试覆盖 OpenAI Chat、OpenAI Responses、Gemini Interactions、Gemini GenerateContent、Anthropic Claude，裁剪冗长工具返回后，所有 `assistant`/`model`/`reasoning`/`thought_signature`/`thinking` 块字节级保持不变；缺失 `call_id` 触发原子回滚。
- **审计隔离与硬防幻觉守恒**：端到端异步测试证实，模型通过 `manage_context` 裁掉冗长前文后，服务端 `collected_reads` 与最终传给正文生成的原始 `previous_text` 100% 保留；尝试采用未读取的幻觉角色 ID 仍会被 `AGENT_REFERENCE_UNREAD` 严格拦截。
- **续跑序列化与预设 API**：`FlowContinuationState` 新增计量字段通过 `pickle` 往返及续跑加轮测试；预设激活 API 幂等且不覆盖原默认修订。

---

## 四、定量对比基准测试（Classic vs. FreeHand）

运行命令：`python benchmarks/freehand_eval/run_benchmark.py --mode simulated`（原始 JSON 数据见 `benchmarks/freehand_eval/latest_report.json`）。

### 1. 静态拓扑与提示词开销对比（7 套核心任务流）

| 任务流 | Classic LLM 节点 | FreeHand LLM 节点 | Classic 静态提示字符 | FreeHand 静态提示字符 | 提示词削减 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `write_chapter_by_ai` | 1 | 1 | 3,166 | 1,024 | **-67.7%** |
| `create_novel_by_ai` | 4 | **1** (-75%) | 2,477 | 243 | **-90.2%** |
| `plan_chapters_by_ai` | 2 | **1** (-50%) | 3,127 | 866 | **-72.3%** |
| `plan_scenes_by_ai` | 2 | **1** (-50%) | 3,134 | 858 | **-72.6%** |
| `plan_arcs_by_ai` | 2 | **1** (-50%) | 3,110 | 862 | **-72.3%** |
| `generate_volume_plot_by_ai` | 2 | **1** (-50%) | 3,081 | 763 | **-75.2%** |
| `generate_arc_plot_by_ai` | 2 | **1** (-50%) | 3,025 | 760 | **-74.9%** |
| **合计** | **15** | **7 (-53.3%)** | **21,120** | **5,376** | **-74.5%** |

### 2. 多轮 Agent 资料整理效率与召回对照（5 轮，按 `gemini-4-neon` 定价测算）

测试场景：3 章前文（其中第 3 章 10.5k 字，关键铜符伏笔埋在开头第 120 字处）+ 12 条干扰航运检索记录 + 14 个干扰人物记录。

| 指标 | Classic 模式 | FreeHand 模式 | 变化幅度 |
| :--- | :---: | :---: | :---: |
| **5 轮累计输入 Token** | 51,965 | **40,975** | **-21.1%** |
| **上下文峰值（chars）** | 36,996 | **31,896** | **-13.8%** |
| **终轮上下文体积（chars）** | 36,996 | **19,154** | **-48.2%** |
| **估算整理成本（`gemini-4-neon`）** | \$0.11028 | **\$0.07801** | **-29.3%** |
| **主动上下文裁剪回收字节** | 0 | **22,898 chars** | 自主降噪 |
| **第 3 章早段伏笔召回（10.5k 字章）** | **False（被 6k 截断丢失）** | **True（整章完整召回）** | **关键修复** |
| **服务端事务审计读取保留数** | 6 / 6 | **6 / 6** | **100% 完整** |
| **每轮 Turn Meter 反馈** | 无 | **已启用** | 实时成本/上下文感知 |

---

## 五、客观评价：这次优化是否成功？

### 已明确验证成功的部分（工程与系统效率维度：✅ 成功）
1. **显著降本提效**：静态提示词总量削减 **74.5%**，核心工作流 LLM 节点减少 **53.3%**（立项少 75% 往返、规划/剧情少 50% 往返）；5 轮重度资料整理中，即便多读了整章前文，累计输入 Token 仍下降 **21.1%**、终轮上下文收缩 **48.2%**、按 `gemini-4-neon` 定价单次整理成本下降 **29.3%**。
2. **信息召回与护栏双赢**：修复了原版 6,000 字尾段截断丢失长章开头伏笔的结构性缺陷，同时通过外部审计隔离和签名安全裁剪，在 5 种客户端协议下 **0 破坏** 原项目的强事务重放、防剧透与防幻觉契约。
3. **平滑演进与可控切换**：遵循 FreeHand 论文的另一半结论——**弱模型仍应使用 Classic 模式**。原版 25 套默认流程与迁移基线完全不受影响，用户可通过 API 或画布按模型强弱随时切换。

### 尚未在本次离线环境中实测的部分（诚实边界说明）
- **真实模型文学质感与自主裁剪频率**：本次自动化测试在无 API Key 环境下以确定性模拟基准完成了系统层、Token 曲线、召回率与协议安全性的严格验证；**真实长篇小说的文笔自然度、AI 味下降幅度，以及 Gemini Neon 在真实对话中主动调用 `manage_context` 的实际频率**，需要配置真实 API Key 后运行下述实测命令进行人工/盲评确认：

```bash
# 配置好 user_data/config/config.yaml 中已启用的模型别名（如 gemini_neon）后运行：
python benchmarks/freehand_eval/run_benchmark.py --mode live --provider gemini_neon
```

### 一键启用 FreeHand 前沿模式（后端启动后）

```bash
# 查看可用预设
curl http://127.0.0.1:8200/api/task-flows/presets

# 激活正文 FreeHand 模式（原有经典版本保留在历史列表中，随时可在流程编辑器切回）
curl -X POST http://127.0.0.1:8200/api/task-flows/presets/write_chapter_by_ai/activate
```
