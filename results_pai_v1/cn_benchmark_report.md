# ChronoMem 消融对照评测报告（cn_dev_memory_bench_v1）

- 题目总数：`60`
- 推理模型：`qwen3.5-9b-local` | 向量模型：`/mnt/workspace/models/bge-m3` | 向量库：`milvus` | 重排：`True`

## 1. 五组基线端到端效果对比

| 基线方案 | Overall | 单会话 | 多会话 | 知识更新 (冲突) | 时间推理 | 拒答率 | 平均 Prompt Token | 较 B0 省 Token | 检索 P95 (ms) | 平均工具步数 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_full_context` | **86.7%** | 91.7% | 100.0% | **100.0%** | **41.7%** | **100.0%** | 955.8 | 0.0% | 0.0 | 0.0 |
| `B1_naive_rag` | **80.0%** | 100.0% | 83.3% | **100.0%** | **16.7%** | **100.0%** | 298.4 | 68.8% | 207.31 | 0.0 |
| `B2_atomic_no_reconcile` | **85.0%** | 91.7% | 50.0% | **85.7%** | **100.0%** | **100.0%** | 658.2 | 31.1% | 201.43 | 0.0 |
| `B3_chronomem_pipeline` | **81.7%** | 91.7% | 50.0% | **85.7%** | **83.3%** | **100.0%** | 758.3 | 20.7% | 1626.77 | 0.0 |
| `B4_chronomem_agentic` | **86.7%** | 83.3% | 58.3% | **92.9%** | **100.0%** | **100.0%** | 2436.8 | -155.0% | 1638.05 | 1.07 |

## 2. 写入压缩与冲突消解统计

| 基线 | 总轮次 | 写门控过滤 | 抽取事实 | ADD | UPDATE | SUPERSEDE | DELETE | NOOP | 写压缩率 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `B0_full_context` | 124 | 0 | 0 | 0 | 0 | 0 | 0 | 0 | 0.0% |
| `B1_naive_rag` | 124 | 0 | 0 | 62 | 0 | 0 | 0 | 0 | 0.0% |
| `B2_atomic_no_reconcile` | 124 | 0 | 76 | 76 | 0 | 0 | 0 | 0 | 0.0% |
| `B3_chronomem_pipeline` | 124 | 3 | 77 | 60 | 0 | 17 | 0 | 0 | 2.4% |
| `B4_chronomem_agentic` | 124 | 3 | 77 | 60 | 0 | 17 | 0 | 0 | 2.4% |

## 3. 失败样本误差归因分布

- **`B0_full_context`**: `{"abstention_false_positive": 1, "temporal_reasoning_error": 7}`
- **`B1_naive_rag`**: `{"generation_or_synthesis_error": 2, "temporal_reasoning_error": 10}`
- **`B2_atomic_no_reconcile`**: `{"abstention_false_positive": 5, "generation_or_synthesis_error": 3, "conflict_stale_or_mixed": 1}`
- **`B3_chronomem_pipeline`**: `{"abstention_false_positive": 10, "generation_or_synthesis_error": 1}`
- **`B4_chronomem_agentic`**: `{"abstention_false_positive": 5, "generation_or_synthesis_error": 3}`
