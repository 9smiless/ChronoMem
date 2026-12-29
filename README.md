# ChronoMem · 可评测的 Agent 长期记忆引擎与双范式对照基准

**ChronoMem** 是一个面向生产级 Agent 的**双时间轴长期记忆引擎（Temporal Long-Term Memory Engine）**与**多基线消融评测平台**，围绕 Agent 长期记忆的四大核心难题设计：

1. **状态变更与矛盾冲突（Conflict Reconciliation）**：通过 `ADD / UPDATE / SUPERSEDE / DELETE / NOOP` 状态机对过时记忆执行**软失效（Soft Invalidation）**并维护 `superseded_by` 版本链——问“现在”只采信最新有效状态，问“以前/演变过程”可完整回溯历史链。
2. **相对时间绝对化（Temporal Normalization）**：写入期自动将“昨天 / 三天前 / 上周三”按会话日期归一化为标准 `YYYY-MM-DD`，查询期自动识别历史/时间范围意图并叠加时间衰减重排。
3. **三路混合检索与防幻觉拒答**：`Milvus Lite`（BGE-M3 稠密向量 + 标量 `status` 过滤）+ `SQLite CJK-BM25` + **实体 1-hop 邻接扩展**，经 RRF 与 `bge-reranker-v2-m3` 重排后结合证据充分性拒答门控，严防记忆幻觉。
4. **双范式同台对比（Mem0 Pipeline vs Letta/MemGPT Agentic）**：基于 `LangGraph` 同时实现 **Pipeline 旁路记忆 Agent** 与 **Agentic 自主工具调用记忆 Agent**，并封装为标准 **FastMCP Server**（支持直接挂载至 `Tester_Agent_v2` 沉淀仓库规范与 HITL 误报偏好）和带 `/ui` 时间线调试台的 **FastAPI 异步服务**。

---

## 系统架构

```text
用户多轮对话 ──▶ [Working Memory: 最近对话]
                     │
       ┌─────────────┴─────────────┐
       ▼ (同步读取 / 低延迟)        ▼ (FastAPI BackgroundTasks + user 级锁)
  [Read Pipeline]             [Write Pipeline]
  1. 无泄露 Query 时间/历史路由  1. Write Gate 过滤寒暄噪声
  2. 三路混合召回:               2. 原子事实抽取 + 相对时间绝对化
     - Milvus Lite (BGE-M3)     3. 候选召回 + 冲突消解状态机:
     - SQLite BM25 / FTS5          ADD / UPDATE / SUPERSEDE / DELETE / NOOP
     - 实体 1-hop 邻接表扩展     4. 版本链落库 (valid_from/valid_to/superseded_by)
  3. RRF + bge-reranker-v2-m3
     + 时间衰减/访问强化打分
  4. Token 预算打包 + 拒答门控
       │
       ├──▶ PipelineMemoryAgent (LangGraph StateGraph · Mem0 范式)
       ├──▶ AgenticMemoryAgent  (LangGraph ReAct Tools · Letta/MemGPT 范式)
       └──▶ FastMCP Server      (memory_search / ingest / timeline / forget / repo_pref)
```

---

## 阿里云 PAI-DSW 实测消融结果（v1 · 真实 GPU + Milvus Lite + BGE-M3）

> **评测环境**：阿里云 PAI-DSW `NVIDIA A10 (24GB)`；推理服务 `vLLM` 部署 `Qwen/Qwen3.5-9B`（`--language-model-only` + `qwen3_coder` Tool Calling + Prefix Caching）；向量检索 `Milvus Lite` + `BAAI/bge-m3`；重排 `BAAI/bge-reranker-v2-m3`（为避免 24G 卡与 vLLM 抢显存 OOM，BGE 跑 CPU）；LLM-as-a-Judge 评测。完整原始日志与 Badcase 归档见 `results_pai_v1/`。

### 1. 五组基线端到端效果对比（`cn_dev_memory_bench_v1`，60 题）

| 基线方案 | Overall | 单会话 | 多会话 | 知识更新 (冲突) | 时间推理 | 拒答率 | 平均 Prompt Token | 检索 P95 (ms) | 总耗时 P95 (ms) | 平均工具步数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_full_context` | **86.7%** | 91.7% | 100.0% | **100.0%** | **41.7%** | **100.0%** | 955.8 | 0.0 | 4811.4 | 0.0 |
| `B1_naive_rag` | **80.0%** | 100.0% | 83.3% | **100.0%** | **16.7%** | **100.0%** | 298.4 | 207.3 | 6421.1 | 0.0 |
| `B2_atomic_no_reconcile` | **85.0%** | 91.7% | 50.0% | **85.7%** | **100.0%** | **100.0%** | 658.2 | 201.4 | 4849.7 | 0.0 |
| `B3_chronomem_pipeline` | **81.7%** | 91.7% | 50.0% | **85.7%** | **83.3%** | **100.0%** | 758.3 | 1626.8 | 4742.1 | 0.0 |
| `B4_chronomem_agentic` | **86.7%** | 83.3% | 58.3% | **92.9%** | **100.0%** | **100.0%** | 2436.8 | 1638.1 | 7427.2 | 1.07 |

### 2. 写入压缩与冲突消解统计

| 基线 | 总轮次 | 写门控过滤 | 抽取事实 | ADD | SUPERSEDE (软失效覆盖) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `B1_naive_rag` | 124 | 0 | 0 | 62 | 0 |
| `B2_atomic_no_reconcile` | 124 | 0 | 76 | 76 | 0 |
| `B3 / B4 (ChronoMem)` | 124 | 3 | 77 | 60 | **17** |

### 3. 核心工程洞察与 Badcase 归因（v1 实测复盘）

1. **相对时间绝对化收益极大**：`B1_naive_rag`（16.7%）与全量上下文 `B0`（41.7%）在“昨天 / 三天前 / 上周三”等跨会话时间推算上大面积失分；引入写入期绝对时间归一化后，时间推理直接跃升至 **100.0%**（`B2` / `B4`）。
2. **Mem0（Pipeline）vs Letta（Agentic）量化权衡**：
   * `B4_chronomem_agentic` 平均仅调用 **1.07 次**记忆工具，端到端准确率达 **86.7%**（打平全量上下文 `B0`，知识更新 **92.9%**、时间推理 **100.0%**、拒答率 **100.0%**）；
   * `B3_chronomem_pipeline` 平均 Prompt Token 仅为 **758.3**，较 `B4 Agentic`（**2436.8**）节省 **68.9%**（免去了工具 Schema 定义与多轮 ReAct 往返开销），且总延迟 P95（**4742ms**）低于 `B4`（**7427ms**）与 `B1`（**6421ms**）。
3. **误差归因与后续优化方向（已沉淀至 `results_pai_v1/cn_badcases.json`）**：
   * `B3` 的 11 条错题中 **10 条为 `abstention_false_positive`（误拒答）**：原子化切分把一条复合陈述拆成多条短记忆后，多跳综合题（一次追问 3～4 个属性）在 `top_k=6` 下易漏掉 1 条子事实，叠加二阶段 JSON 核验对“全字段齐全”过严，导致整题误拒答；下一步可将多跳 `top_k` 提至 10 并允许部分命中如实作答。
   * **延迟瓶颈定位**：对比 `B2`（无重排检索 P95 **201ms**）与 `B3/B4`（CPU 重排 P95 **1627ms**），568M 的 `bge-reranker-v2-m3` 在 CPU 上对 18 条候选精排占用了 ~1.4s；生产环境应将重排部署至独立 GPU 或改用轻量 Cross-Encoder / 仅重排 Top-8。

---

## 快速开始

### 1. 本地离线验证（零 GPU、零 API Key，秒级跑通单测与 5 基线干跑）

```bash
cd ChronoMem
python3 eval/build_cn_dataset.py
python3 -m unittest discover -s tests -v
python3 eval/run_benchmark.py --offline-mock --judge-mode rule
```

### 2. 启动 FastAPI 服务与可视化时间线调试台

```bash
pip install -r requirements.txt
CHRONOMEM_OFFLINE_MOCK=true python3 app.py
# 打开浏览器访问 http://127.0.0.1:8090/ui 查看记忆演化时间线与冲突 Diff 日志
```

### 3. 启动 FastMCP 工具服务

```bash
python3 mcp_server.py
```

### 4. 阿里云 PAI-DSW 一键复现 GPU 评测

```bash
export QWEN_API_KEY="你的百炼API_Key"
export QWEN_BASE_URL="https://dashscope.aliyuncs.com/compatible-mode/v1"
export QWEN_MODEL="qwen-plus"

# 默认跑中文 60 题 + LongMemEval-S 分层子集；加 SKIP_LONGMEMEVAL=1 可仅跑中文 60 题
bash pai_scripts/04_run_memory_eval.sh
```

---

## 仓库目录结构

```text
ChronoMem/
├── chronomem/
│   ├── config.py            # 全局配置（PAI 本地模型 / 环境变量 / 显式离线 Mock）
│   ├── schemas.py           # Pydantic v2 数据契约（三层记忆 / 决策 / 意图 / 评测输出）
│   ├── storage.py           # SQLite 双时间轴版本链 + 实体 1-hop 邻接表 + CJK-BM25
│   ├── vector_store.py      # 真实 PyMilvus (Milvus Lite/Standalone) + InMemoryVectorStore
│   ├── embeddings.py        # BGE-M3 / OpenAI Embedder + bge-reranker-v2-m3 + OfflineHash
│   ├── write_pipeline.py    # Write Gate + 相对时间绝对化 + ADD/UPDATE/SUPERSEDE/DELETE/NOOP
│   ├── retrieval.py         # 无泄露时间/历史意图路由 + 三路混合检索 + RRF/衰减 + 拒答门控
│   ├── engine.py            # ChronoMemEngine 统一门面（含 user 级锁异步写入 + 二阶段核验）
│   └── langgraph_agent.py   # PipelineMemoryAgent (Mem0) & AgenticMemoryAgent (Letta)
├── app.py                   # FastAPI 异步服务 + /ui 记忆时间线与冲突 Diff 调试台
├── mcp_server.py            # FastMCP 工具服务（支持挂载至 Tester_Agent_v2）
├── eval/
│   ├── build_cn_dataset.py  # 60 题中文跨会话研发/安全记忆基准生成器
│   ├── download_longmemeval.py # LongMemEval-S 自动下载与分层抽样脚本
│   ├── baselines.py         # B0~B4 五组严格对照基线实现
│   ├── judge.py             # LLM-as-a-Judge + 误差归因 + Cohen's κ 校准工具
│   └── run_benchmark.py     # 消融评测主入口（输出 JSON / Markdown / Badcase / 校准表）
├── results_pai_v1/          # 阿里云 PAI-DSW A10 真实评测原始报告、Badcase 与 50 条校准表
└── tests/                   # 离线全链路单元测试
```
