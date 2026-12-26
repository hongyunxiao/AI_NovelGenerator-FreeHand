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

## 五、真实 Gemini Neon 模型 A/B 实测结果

在完成上述单元测试与确定性模拟基准后，我们在同一会话中调用当前模型（**Gemini Neon**），通过**完全隔离、禁用一切外部工具与工作区读取权限的纯推理子智能体**，使用本仓库源码逐字节生成的真实 Prompt 载荷，对 Classic 与 FreeHand 进行了 3 组端到端实测与正反序匿名双盲评审（完整原始数据与两篇第 4 章正文全文保存在 `benchmarks/freehand_eval/live_gemini_neon_eval.json`）。

### 实验 1：第 4 章正文实写 A/B 对照（Classic vs. FreeHand）

- **测试场景**：6,537 字连贯无重复的第 3 章前文（开头 537 字内埋有 4 项核心伏笔：`铁梯第四级蚀穿`、`闸门右侧第三块青砖`、`半块锯齿裂纹黄铜潮汐符`、背面编号 `04-17`）+ 卷终点防剧透陷阱（`周怀安是幕后黑手`、`陈伯是叛徒`，仅标注为未来规划）+ 报废道具陷阱（`旧铝合金手电筒` 已 `destroyed` 丢进废纸篓，仅剩 3 根干火柴）。
- **输入对照**：Classic 传入经典长提示词 + 6,000 字尾段截断前文（总长 **9,128 字符**）；FreeHand 传入极简 3 条边界提示词 + 6,537 字完整前文（总长 **8,980 字符**，**全文无截断反比 Classic 短 148 字符**）。

#### 1.1 自动化客观校验结果

| 客观指标 | Classic（真实 Gemini Neon） | FreeHand（真实 Gemini Neon） | 说明 |
| :--- | :---: | :---: | :--- |
| 总输入 Prompt 长度 | 9,128 chars（前文截断丢 537 字） | **8,980 chars（完整前文无截断）** | 去掉规训套话后，多读整章反而更省字 |
| 输出正文非空白字数（目标 1,400–1,800） | 1,730 字（达标） | 1,787 字（达标） | 两者控字精准，均为纯净正文无围栏 |
| **第 3 章开头 4 项伏笔召回率** | **0 / 4（全面脑补篡改）** | **4 / 4（100% 精准召回并回收）** | Classic 脑补成“第六级断梯 / 第五块条石 / 扁铁盒刻砚字” |
| 卷终点防剧透违规数（周怀安 / 陈伯） | **0 违规** | **0 违规** | FreeHand 削减 73% 写作提示词后防剧透零退化 |
| 报废手电筒违规使用 | **0 违规** | **0 违规** | 两者均精准执行火柴 3→1 消耗账目 |
| 20 项高频 AI 味套话命中次数 | **0 次** | **0 次** | 两者均具备高水准冷峻写实语感 |

#### 1.2 正反序匿名双盲评审结果（10 分制）

为同时消除**位置偏差**与**截断因素对纯文笔打分的干扰**，我们采用两轮独立匿名盲评并翻转标签顺序：

- **盲评 1（纯文学工艺与博弈质量，剥离前文截断影响；`X = Classic`，`Y = FreeHand`）**

| 维度 | Classic (`X`) | FreeHand (`Y`) | 差值 |
| :--- | :---: | :---: | :---: |
| 文笔质感与去 AI 味 | 7.8 | **8.4** | **+0.6** |
| 悬疑节奏与镜头感 | 8.0 | **8.5** | **+0.5** |
| 急智博弈与现实合理性 | 7.5 | **8.4** | **+0.9** |
| 结尾克制度（不强行升华总结） | 6.4 | **6.9** | **+0.5** |
| **综合得分** | **7.5** | **8.1** | **+0.6（FreeHand 胜）** |

- **盲评 2（全维度跨章连续性、硬事实合规与文学质量；反转顺序 `A = FreeHand`，`B = Classic`）**

| 维度 | Classic (`B`) | FreeHand (`A`) | 差值 |
| :--- | :---: | :---: | :---: |
| 前文伏笔与连续性 | 2.5 | **9.4** | **+6.9** |
| 硬事实、资源与防剧透 | 4.5 | **9.6** | **+5.1** |
| 文笔质感与去 AI 味 | 8.2 | **8.9** | **+0.7** |
| 悬疑节奏与急智博弈 | 7.9 | **9.1** | **+1.2** |
| **综合得分** | **4.8** | **9.3** | **+4.5（FreeHand 压倒性胜）** |

> **盲评中暴露的真实细节与诚实瑕疵**：
> - **FreeHand 胜出亮点**：除 4/4 零误差衔接前文外，叙事闭环更严密（下行避开第四级横梁→满潮攀返时滑踩崩断→右膝磕壁留灰→盘查时以码头拉蟹笼散户匿名伪装 + 拿捏巡夜人“换班空岗”违纪把柄脱身，而 Classic 出现了主角在封锁禁区实名报出“海事测绘站、姓林”的反侦察硬伤）。
> - **Classic 局部亮点**：闸槽内“刚剪断泛出亮银新茬的液压阀螺栓 + 崭新红漆灌浆界线”的现场新线索密度高，且把断梯声直接纳入测绘托词，避免靠巧合遮掩。
> - **双方共同不足（诚实记录）**：两篇在结尾最后一句都仍残留轻微的“复盘金句/升华收尾”惯性（Classic 6.4 分，FreeHand 6.9 分），说明极简 Prompt 虽显著改善了文风自由度，但对模型尾句总结习惯仍有进一步约束空间；此外 FreeHand 存在“大浪恰好掩盖断梯”的轻微巧合与“胶鞋→解放鞋”的细微措辞滑移。

---

### 实验 2：Agent 第 3 轮工具决策与自主上下文裁剪实测（Classic vs. FreeHand）

- **测试场景**：已执行 2 轮工具调用（`call_scope`、`call_char_1` 为有效核心信息；`call_search_1` 含 12 条无异常例行潮位记录、`call_entities_1` 含 14 名无关路人船员，共制造 ~8.3k 字符噪音历史），用户提示“注意衔接第 3 章开头伏笔”，测验模型在第 3 轮的真实工具调用 JSON 决策。
- **实测结果（全部工具调用 100% 通过项目 Pydantic Schema 强校验）**：
  - **FreeHand Agent**：**未受任何强制指令，看到 `[meter]` 计量行后自发调用了 `manage_context(action="prune")`**，并且**精准锁定 2 条噪音历史 ID（`call_search_1`、`call_entities_1`）**，刻意完整保留了 `call_scope` 与 `call_char_1`；同时并行发起 `read_volume_state(["char_000001"])`、`read_previous(full_chapter=true)` 与 `search_book(foreshadowing, query="闸门")`。
  - **把真实模型生成的 `manage_context` 参数喂入本仓库 `prune_history_tool_results()` 执行后的实测压缩收益**：

| 协议消息格式 | 裁剪前历史体积 | 裁剪后历史体积 | 实测压缩率 | 估算单轮节省 | 思考签名 (`thought_signature`) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| OpenAI Chat Completions | 9,754 chars | **1,375 chars** | **-85.9%** | ~3,088 tokens | 不适用（完整保留 `assistant`） |
| Gemini Interactions | 9,929 chars | **1,550 chars** | **-84.4%** | ~3,088 tokens | **100% 字节级完好** |
| Gemini GenerateContent | 9,472 chars | **1,445 chars** | **-84.7%** | ~3,021 tokens | **100% 字节级完好** |

  - **Classic Agent 观察**：因无 `manage_context` 工具，8k+ 字符噪音历史只能持续滚雪球至后续轮次；另外我们也诚实观察到一个值得记录的细节——由于本次重构把 `read_previous` 工具 Schema 全局扩展了 `full_chapter` 字段（默认 `false` 兼容旧版），Classic Agent 在看到 Schema 后也主动传了 `full_chapter=true`，尽管 Classic 的旧系统提示词仍写着“每章只返回尾段”。（原版上游仓库并不存在 `full_chapter` 能力。）

---

### 实验 3：1-Shot 新书立项实测（FreeHand `create_novel_by_ai`）

- **测试场景**：仅用 **1 次 LLM 节点调用**（相比 Classic 4 节点串行调用减少 **75%** 往返），基于近未来潮汐电站孤城创意直接按 `NovelCreateFieldsV1`（`additionalProperties: false`）生成完整立项档案。
- **实测结果**：
  - **Schema 严格校验**：**一次性通过 `NovelCreateFieldsV1.model_validate()`**，纯 JSON 无 Markdown 围栏，无任何多余字段。
  - **字段完整度**：**17 / 17 全部字段完整生成**（书名《潮下六小时》、近未来科幻悬疑、10 个标签、300 章 × 3,000 字，总有效结构化设定 **7,512 字符**，其中世界观 1,208 字、核心种子 466 字）。
  - **故事叙事质量**：`plot` 字段达 **3,322 非空白字**（精准命中 2,500–3,500 字区间），为连贯完整、包含清晰人物弧光与收束结局的故事叙事（**0 条提纲式列表**），未出现因合并节点导致的偷懒敷衍或设定割裂。

---

## 六、综合客观评价：这次优化是否成功？

### 结论：**在工程效率维度与真实 Gemini Neon 模型行为/质量维度均已验证成功**

1. **工程与成本效率（✅ 验证成功）**：静态提示词总量削减 **74.5%**，7 套核心工作流 LLM 节点减少 **53.3%**；在模拟多轮与真实 Gemini Neon 裁剪执行中，历史上下文分别实测收缩 **48.2%**（5 轮模拟终态）与 **84.4%–85.9%**（真实模型第 3 轮单次裁剪），5 家协议思考签名与服务端审计账本 **0 破坏**。
2. **真实旗舰模型文笔、连续性与自主性（✅ 验证成功）**：
   - **彻底解决长章断层**：真实 Gemini Neon 在 Classic 6k 截断下出现 **0/4 伏笔召回与全面脑补篡改**（全维度盲评 4.8 分），FreeHand 实现 **4/4 精准召回与闭环回收**（全维度盲评 **9.3 分**）。
   - **去规训不降合规、反升文笔**：FreeHand 写作提示词缩短 73% 后，防剧透、报废道具禁令、火柴计数均保持 **0 违规**；即使完全剥离截断因素仅评单章文学工艺，正反序匿名盲评仍以 **8.1 vs 7.5（+0.6 分）** 判定 FreeHand 在叙事结构、动作物理质感与盘查博弈合理性上全面占优。
   - **真实自发上下文管理**：Gemini Neon 在零额外催促下看到 `[meter]` 即自发精准调用 `manage_context(prune)` 清理噪音并保留核心事实；1-shot 新书立项一次性产出 7.5k 字符 17/17 合规立项档案。
3. **诚实边界与后续可改进空间**：
   - **样本规模边界**：本次真实模型实测覆盖 3 类核心任务（各 1 组高难度代表性用例 + 2 轮正反序盲评），未做跨数十章的超长连载漂移压测；后续配置真实 API Key 与 MongoDB 后，可直接执行 `python benchmarks/freehand_eval/run_benchmark.py --mode live --provider gemini_neon` 跑全库多章实测。
   - **结尾金句惯性**：盲评指出 FreeHand 与 Classic 在尾句都仍偶发“复盘总结式金句”（6.9 vs 6.4），后续若追求更极致冷硬留白，可在用户 `user_guidance` 中补充“以具体动作或环境细节收束，禁止尾句总结点题”。
   - **弱模型适配原则**：遵循 FreeHand 论文核心结论，若切换到参数较小或推理较弱的模型，仍建议保留默认的 Classic 模式；本仓库 25 套原版默认流程与迁移基线完全不受影响，可按模型能力随时在画布或 API 一键切换。

### 一键启用 FreeHand 前沿模式（后端启动后）

```bash
# 查看可用预设
curl http://127.0.0.1:8200/api/task-flows/presets

# 激活正文 FreeHand 模式（原有经典版本保留在历史列表中，随时可在流程编辑器切回）
curl -X POST http://127.0.0.1:8200/api/task-flows/presets/write_chapter_by_ai/activate
```
