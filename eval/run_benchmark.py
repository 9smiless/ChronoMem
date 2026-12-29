# -*- coding: utf-8 -*-
"""
ChronoMem 5 组消融对照评测主入口：
  - 支持中文自建评测集 (cn_dev_memory_bench.json) 与公开 LongMemEval-S 分层子集
  - 同条件对比 B0_full_context / B1_naive_rag / B2_atomic_no_reconcile / B3_chronomem_pipeline / B4_chronomem_agentic
  - 输出：
      1. 汇总 JSON（含 5 大维度拆分准确率、Token 节省率、P50/P95 延迟、写入压缩率、误差归因）
      2. Markdown 对比报告（可直接贴进 README 与简历复核）
      3. Badcase 回归集 JSON + 50 条 Judge 人工盲审校准表
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np

# 允许直接以 `python eval/run_benchmark.py` 运行
ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chronomem.config import ChronoMemConfig
from chronomem.embeddings import build_embedder, build_reranker
from chronomem.engine import ChronoMemEngine
from chronomem.llm_client import MockLLMClient, OpenAICompatibleLLMClient
from eval.baselines import (
    BaseMemoryBaseline,
    ChronoMemEngineBaseline,
    FullContextBaseline,
    NaiveVectorRAGBaseline,
)
from eval.judge import BenchmarkJudge, export_calibration_sheet

CATEGORIES = [
    "single_session",
    "multi_session",
    "knowledge_update",
    "temporal_reasoning",
    "abstention",
]


def percentile(vals: List[float], p: float) -> float:
    if not vals:
        return 0.0
    return round(float(np.percentile(np.asarray(vals, dtype=np.float64), p)), 2)


def run_benchmark(
    dataset_path: Path,
    baseline_names: List[str],
    cfg: ChronoMemConfig,
    judge_mode: str = "hybrid",
    limit_questions: int = 0,
    output_json: Optional[Path] = None,
    output_md: Optional[Path] = None,
    badcase_out: Optional[Path] = None,
    calibration_out: Optional[Path] = None,
) -> Dict[str, Any]:
    data = json.loads(dataset_path.read_text(encoding="utf-8"))
    users_by_id = {u["user_id"]: u for u in data["users"]}
    questions: List[Dict[str, Any]] = data["questions"]
    if limit_questions > 0:
        questions = questions[:limit_questions]
    active_uids = list(dict.fromkeys(q["user_id"] for q in questions))

    # 构建共享底层模型实例（避免重复加载 BGE-M3 / Reranker 占显存！）
    if cfg.offline_mock:
        main_llm: Any = MockLLMClient()
        judge_llm: Any = MockLLMClient()
    else:
        main_llm = OpenAICompatibleLLMClient(
            model=cfg.llm_model,
            base_url=cfg.llm_base_url,
            api_key=cfg.llm_api_key,
            temperature=0.0,
            timeout_s=cfg.llm_timeout_s,
            max_retries=cfg.llm_max_retries,
        )
        if cfg.judge_model and cfg.judge_base_url:
            judge_llm = OpenAICompatibleLLMClient(
                model=cfg.judge_model,
                base_url=cfg.judge_base_url,
                api_key=cfg.judge_api_key or cfg.llm_api_key,
                temperature=0.0,
                timeout_s=cfg.llm_timeout_s,
                max_retries=cfg.llm_max_retries,
            )
        else:
            judge_llm = main_llm

    embedder = build_embedder(
        backend=cfg.embed_backend,
        model=cfg.embed_model,
        dim=cfg.embed_dim,
        device=cfg.embed_device,
        base_url=cfg.llm_base_url,
        api_key=cfg.llm_api_key,
    )
    reranker = build_reranker(
        enabled=cfg.rerank_enabled,
        model=cfg.rerank_model,
        device=cfg.rerank_device,
    )
    judge = BenchmarkJudge(llm_client=judge_llm, mode="rule" if cfg.offline_mock and judge_mode == "rule" else judge_mode)

    all_summaries: Dict[str, Any] = {}
    all_details: List[Dict[str, Any]] = []
    badcases: List[Dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="chronomem_eval_") as tmpdir:
        tmp_path = Path(tmpdir)
        # B3 和 B4 共享同一套已入库的完整 ChronoMem 记忆引擎（省一半写入时间与 Token，且确保公平对比读写范式！）
        shared_full_engine: Optional[ChronoMemEngine] = None
        shared_full_ingested = False
        shared_full_write_summary: Dict[str, Any] = {}

        def _get_full_engine() -> ChronoMemEngine:
            nonlocal shared_full_engine
            if shared_full_engine is None:
                c_full = ChronoMemConfig(**{**cfg.__dict__})
                c_full.sqlite_path = str(tmp_path / "full_chronomem.db")
                c_full.milvus_uri = str(tmp_path / "full_milvus.db")
                c_full.milvus_collection = "chronomem_full_eval"
                c_full.enable_write_gate = True
                c_full.enable_reconciliation = True
                c_full.enable_temporal_normalization = True
                c_full.enable_entity_expansion = True
                c_full.enable_temporal_routing = True
                c_full.enable_abstention_gate = True
                shared_full_engine = ChronoMemEngine(
                    config=c_full, llm_client=main_llm, embedder=embedder, reranker=reranker
                )
            return shared_full_engine

        for bname in baseline_names:
            print(f"\n==================== 运行基线: {bname} ====================")
            baseline: BaseMemoryBaseline
            skip_ingest = False

            if bname == "B0_full_context":
                baseline = FullContextBaseline(llm_client=main_llm)
            elif bname == "B1_naive_rag":
                baseline = NaiveVectorRAGBaseline(llm_client=main_llm, embedder=embedder, top_k=cfg.final_top_k)
            elif bname == "B2_atomic_no_reconcile":
                c_b2 = ChronoMemConfig(**{**cfg.__dict__})
                c_b2.sqlite_path = str(tmp_path / "b2_no_reconcile.db")
                c_b2.milvus_uri = str(tmp_path / "b2_milvus.db")
                c_b2.milvus_collection = "chronomem_b2_eval"
                c_b2.enable_write_gate = False
                c_b2.enable_reconciliation = False
                c_b2.enable_temporal_normalization = False
                c_b2.enable_entity_expansion = False
                c_b2.enable_temporal_routing = False
                c_b2.enable_abstention_gate = False
                c_b2.rerank_enabled = False
                baseline = ChronoMemEngineBaseline(
                    name=bname, config=c_b2, llm_client=main_llm, embedder=embedder, reranker=None, agent_mode="pipeline"
                )
            elif bname == "B3_chronomem_pipeline":
                eng = _get_full_engine()
                baseline = ChronoMemEngineBaseline(
                    name=bname, config=eng.config, llm_client=main_llm, embedder=embedder, reranker=reranker, agent_mode="pipeline", shared_engine=eng
                )
                skip_ingest = shared_full_ingested
            elif bname == "B4_chronomem_agentic":
                eng = _get_full_engine()
                baseline = ChronoMemEngineBaseline(
                    name=bname, config=eng.config, llm_client=main_llm, embedder=embedder, reranker=reranker, agent_mode="agentic", shared_engine=eng
                )
                skip_ingest = shared_full_ingested
            else:
                raise ValueError(f"未知基线名称: {bname}")

            # 1. 写入阶段
            write_agg = Counter()
            if skip_ingest:
                write_dict = dict(shared_full_write_summary)
                print(f"[{bname}] 复用已构建的完整 ChronoMem 记忆库（跳过重复入库）")
            else:
                for uid in active_uids:
                    w = baseline.ingest_user(users_by_id[uid])
                    for k, v in w.to_dict().items():
                        if isinstance(v, (int, float)) and k != "write_dedup_ratio":
                            write_agg[k] += v
                turns_t = max(int(write_agg["turns_total"]), 1)
                write_dict = {
                    **{k: (round(v, 1) if isinstance(v, float) else int(v)) for k, v in write_agg.items()},
                    "write_dedup_ratio": round(
                        (write_agg["skipped_by_gate"] + write_agg["noop"] + write_agg["updated"]) / turns_t, 4
                    ),
                }
                if bname in {"B3_chronomem_pipeline", "B4_chronomem_agentic"}:
                    shared_full_ingested = True
                    shared_full_write_summary = dict(write_dict)
                print(f"[{bname}] 入库完成: {write_dict}")

            # 2. 评测问答阶段
            cat_stats: Dict[str, List[int]] = defaultdict(list)
            ret_latencies: List[float] = []
            tot_latencies: List[float] = []
            prompt_tokens_list: List[int] = []
            tool_calls_counts: List[int] = []
            error_counts: Counter = Counter()
            abstain_tp = abstain_fp = abstain_fn = 0

            for q in questions:
                uid = q["user_id"]
                ref_date = users_by_id[uid].get("reference_date")
                res = baseline.answer(user_id=uid, question=q["question"], reference_date=ref_date)
                jdg = judge.evaluate(q, res)

                cat = q["category"]
                cat_stats[cat].append(1 if jdg.correct else 0)
                ret_latencies.append(res.retrieval_latency_ms)
                tot_latencies.append(res.total_latency_ms)
                prompt_tokens_list.append(res.prompt_tokens)
                tool_calls_counts.append(len(res.tool_calls))
                if not jdg.correct:
                    error_counts[jdg.error_type] += 1

                should_abs = bool(q.get("should_abstain", False))
                if should_abs and jdg.correct:
                    abstain_tp += 1
                elif should_abs and not jdg.correct:
                    abstain_fn += 1
                elif (not should_abs) and jdg.error_type == "abstention_false_positive":
                    abstain_fp += 1

                row = {
                    "baseline": bname,
                    "qid": q["qid"],
                    "user_id": uid,
                    "category": cat,
                    "question": q["question"],
                    "gold_answer": q["gold_answer"],
                    "prediction": res.answer,
                    "correct": jdg.correct,
                    "score": jdg.score,
                    "reason": jdg.reason,
                    "error_type": jdg.error_type,
                    "abstained": res.abstained,
                    "prompt_tokens": res.prompt_tokens,
                    "retrieval_latency_ms": round(res.retrieval_latency_ms, 2),
                    "total_latency_ms": round(res.total_latency_ms, 2),
                    "tool_calls": len(res.tool_calls),
                    "retrieved_ids": [h.record.id for h in res.retrieved_hits],
                }
                all_details.append(row)
                if not jdg.correct:
                    badcases.append(row)

            total_n = len(questions)
            total_correct = sum(sum(v) for v in cat_stats.values())
            abs_prec = abstain_tp / max(abstain_tp + abstain_fp, 1)
            abs_rec = abstain_tp / max(abstain_tp + abstain_fn, 1)
            abs_f1 = 2 * abs_prec * abs_rec / max(abs_prec + abs_rec, 1e-9) if (abstain_tp > 0) else 0.0

            summary = {
                "baseline": bname,
                "n_questions": total_n,
                "overall_accuracy": round(total_correct / max(total_n, 1), 4),
                "by_category": {
                    c: round(sum(cat_stats[c]) / max(len(cat_stats[c]), 1), 4)
                    for c in CATEGORIES
                    if cat_stats[c]
                },
                "abstention_metrics": {
                    "precision": round(abs_prec, 4),
                    "recall": round(abs_rec, 4),
                    "f1": round(abs_f1, 4),
                },
                "avg_prompt_tokens": round(float(np.mean(prompt_tokens_list)) if prompt_tokens_list else 0.0, 1),
                "retrieval_p50_ms": percentile(ret_latencies, 50),
                "retrieval_p95_ms": percentile(ret_latencies, 95),
                "total_p50_ms": percentile(tot_latencies, 50),
                "total_p95_ms": percentile(tot_latencies, 95),
                "avg_tool_calls": round(float(np.mean(tool_calls_counts)) if tool_calls_counts else 0.0, 2),
                "write_stats": write_dict,
                "error_attribution": dict(error_counts),
            }
            all_summaries[bname] = summary
            print(
                f"[{bname}] Overall={summary['overall_accuracy']*100:.1f}% | "
                f"KU={summary['by_category'].get('knowledge_update', 0)*100:.1f}% | "
                f"Temp={summary['by_category'].get('temporal_reasoning', 0)*100:.1f}% | "
                f"Abs={summary['by_category'].get('abstention', 0)*100:.1f}% | "
                f"AvgTok={summary['avg_prompt_tokens']} | RetP95={summary['retrieval_p95_ms']}ms"
            )
            baseline.close()

        if shared_full_engine is not None:
            shared_full_engine.close()

    # 计算相对 B0 Full Context 的 Token 节省率
    b0_tok = all_summaries.get("B0_full_context", {}).get("avg_prompt_tokens", 0.0)
    if b0_tok and b0_tok > 0:
        for bname, s in all_summaries.items():
            s["token_savings_vs_b0"] = round(1.0 - s["avg_prompt_tokens"] / b0_tok, 4)

    report = {
        "dataset": data.get("name", dataset_path.name),
        "n_questions": len(questions),
        "llm_model": cfg.llm_model if not cfg.offline_mock else "offline-deterministic-mock",
        "embed_model": cfg.embed_model if not cfg.offline_mock else "offline-hash-256d",
        "vector_backend": cfg.vector_backend,
        "rerank_enabled": cfg.rerank_enabled,
        "summaries": all_summaries,
        "details": all_details,
    }

    if output_json:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    if output_md:
        output_md.parent.mkdir(parents=True, exist_ok=True)
        output_md.write_text(render_markdown_report(report), encoding="utf-8")
    if badcase_out:
        badcase_out.parent.mkdir(parents=True, exist_ok=True)
        badcase_out.write_text(json.dumps(badcases, ensure_ascii=False, indent=2), encoding="utf-8")
    if calibration_out:
        # 优先抽取 B3 / B4 的结果做 50 条 Judge 人工盲审表
        cal_pool = [r for r in all_details if r["baseline"] in {"B3_chronomem_pipeline", "B4_chronomem_agentic"}]
        export_calibration_sheet(cal_pool or all_details, calibration_out, sample_size=50)

    return report


def render_markdown_report(report: Dict[str, Any]) -> str:
    lines = [
        f"# ChronoMem 消融对照评测报告（{report['dataset']}）",
        "",
        f"- 题目总数：`{report['n_questions']}`",
        f"- 推理模型：`{report['llm_model']}` | 向量模型：`{report['embed_model']}` | 向量库：`{report['vector_backend']}` | 重排：`{report['rerank_enabled']}`",
        "",
        "## 1. 五组基线端到端效果对比",
        "",
        "| 基线方案 | Overall | 单会话 | 多会话 | 知识更新 (冲突) | 时间推理 | 拒答率 | 平均 Prompt Token | 较 B0 省 Token | 检索 P95 (ms) | 平均工具步数 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for bname, s in report["summaries"].items():
        bc = s["by_category"]
        sav = s.get("token_savings_vs_b0")
        sav_str = f"{sav*100:.1f}%" if sav is not None else "—"
        lines.append(
            f"| `{bname}` | **{s['overall_accuracy']*100:.1f}%** | "
            f"{bc.get('single_session', 0)*100:.1f}% | "
            f"{bc.get('multi_session', 0)*100:.1f}% | "
            f"**{bc.get('knowledge_update', 0)*100:.1f}%** | "
            f"**{bc.get('temporal_reasoning', 0)*100:.1f}%** | "
            f"**{bc.get('abstention', 0)*100:.1f}%** | "
            f"{s['avg_prompt_tokens']} | {sav_str} | {s['retrieval_p95_ms']} | {s['avg_tool_calls']} |"
        )

    lines.extend(["", "## 2. 写入压缩与冲突消解统计", "", "| 基线 | 总轮次 | 写门控过滤 | 抽取事实 | ADD | UPDATE | SUPERSEDE | DELETE | NOOP | 写压缩率 |", "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |"])
    for bname, s in report["summaries"].items():
        w = s.get("write_stats") or {}
        lines.append(
            f"| `{bname}` | {w.get('turns_total', 0)} | {w.get('skipped_by_gate', 0)} | {w.get('extracted_facts', 0)} | "
            f"{w.get('added', 0)} | {w.get('updated', 0)} | {w.get('superseded', 0)} | {w.get('deleted', 0)} | "
            f"{w.get('noop', 0)} | {w.get('write_dedup_ratio', 0)*100:.1f}% |"
        )

    lines.extend(["", "## 3. 失败样本误差归因分布", ""])
    for bname, s in report["summaries"].items():
        err = s.get("error_attribution") or {}
        lines.append(f"- **`{bname}`**: `{json.dumps(err, ensure_ascii=False)}`")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="ChronoMem 5 组消融对照评测")
    parser.add_argument("--dataset", default="eval/datasets/cn_dev_memory_bench.json")
    parser.add_argument(
        "--baselines",
        default="B0_full_context,B1_naive_rag,B2_atomic_no_reconcile,B3_chronomem_pipeline,B4_chronomem_agentic",
    )
    parser.add_argument("--offline-mock", action="store_true")
    parser.add_argument("--vector-backend", default=None)
    parser.add_argument("--embed-backend", default=None)
    parser.add_argument("--embed-model", default=None)
    parser.add_argument("--rerank-model", default=None)
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--llm-model", default=None)
    parser.add_argument("--llm-base-url", default=None)
    parser.add_argument("--llm-api-key", default=None)
    parser.add_argument("--judge-model", default=None)
    parser.add_argument("--judge-base-url", default=None)
    parser.add_argument("--judge-api-key", default=None)
    parser.add_argument("--judge-mode", default="hybrid", choices=["rule", "llm", "hybrid"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--output-json", default="outputs/benchmark_report.json")
    parser.add_argument("--output-md", default="outputs/benchmark_report.md")
    parser.add_argument("--badcase-out", default="outputs/badcases.json")
    parser.add_argument("--calibration-out", default="outputs/judge_calibration_50.json")
    args = parser.parse_args()

    cfg = ChronoMemConfig.from_env(
        offline_mock=args.offline_mock,
        vector_backend=args.vector_backend,
        embed_backend=args.embed_backend,
        embed_model=args.embed_model,
        rerank_model=args.rerank_model,
        rerank_enabled=(False if args.no_rerank else None),
        llm_model=args.llm_model,
        llm_base_url=args.llm_base_url,
        llm_api_key=args.llm_api_key,
        judge_model=args.judge_model,
        judge_base_url=args.judge_base_url,
        judge_api_key=args.judge_api_key,
    )
    bnames = [b.strip() for b in args.baselines.split(",") if b.strip()]
    run_benchmark(
        dataset_path=Path(args.dataset),
        baseline_names=bnames,
        cfg=cfg,
        judge_mode=args.judge_mode,
        limit_questions=args.limit,
        output_json=Path(args.output_json),
        output_md=Path(args.output_md),
        badcase_out=Path(args.badcase_out),
        calibration_out=Path(args.calibration_out),
    )
    print(f"\n评测报告已输出至: {args.output_md} 与 {args.output_json}")


if __name__ == "__main__":
    main()
