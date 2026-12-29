# -*- coding: utf-8 -*-
"""ChronoMem 全链路单元测试（零外部依赖，本地秒跑验证全部核心逻辑）。"""

from __future__ import annotations

import asyncio
import json
import sys
import tempfile
import unittest
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from chronomem.config import ChronoMemConfig
from chronomem.engine import ChronoMemEngine
from chronomem.langgraph_agent import AgenticMemoryAgent, PipelineMemoryAgent
from chronomem.schemas import MemoryStatus, MemoryTier, Turn
from chronomem.write_pipeline import resolve_relative_dates
from eval.build_cn_dataset import build_dataset
from eval.judge import compute_cohens_kappa
from eval.run_benchmark import run_benchmark


class TestChronoMemCore(unittest.TestCase):
    def setUp(self) -> None:
        self.cfg = ChronoMemConfig.from_env(offline_mock=True, sqlite_path=":memory:")
        self.engine = ChronoMemEngine(self.cfg)

    def tearDown(self) -> None:
        self.engine.close()

    def test_relative_date_normalization(self) -> None:
        txt, dt = resolve_relative_dates("昨天完成了压测，三天前发现漏洞", "2026-11-04")
        self.assertIn("2026-11-03", txt)
        self.assertIn("2026-11-01", txt)
        self.assertEqual(dt, "2026-11-01")

        txt2, dt2 = resolve_relative_dates("上周三完成了星海银行验收", "2026-11-17")
        # 2026-11-17 是周二，上周三是 2026-11-11
        self.assertIn("2026-11-11", txt2)
        self.assertEqual(dt2, "2026-11-11")

    def test_write_gate_and_supersede_version_chain(self) -> None:
        uid = "u_conflict"
        # 1. 寒暄应被写门控过滤
        rep0 = self.engine.ingest_turns(
            uid,
            [Turn(role="user", content="你好！", timestamp="2026-10-01", session_id="s0")],
        )
        self.assertEqual(rep0.skipped_by_gate, 1)
        self.assertEqual(rep0.added, 0)

        # 2. 初始事实写入
        rep1 = self.engine.ingest_turns(
            uid,
            [
                Turn(role="user", content="我目前常驻杭州滨江，向量库选用 Chroma。", timestamp="2026-10-05", session_id="s1"),
            ],
        )
        self.assertGreaterEqual(rep1.added, 1)

        # 3. 重复事实应触发 NOOP 去重
        rep_dup = self.engine.ingest_turns(
            uid,
            [
                Turn(role="user", content="我目前常驻杭州滨江，向量库选用 Chroma。", timestamp="2026-10-06", session_id="s1b"),
            ],
        )
        self.assertEqual(rep_dup.added, 0)
        self.assertGreaterEqual(rep_dup.noop, 1)

        # 4. 状态变更应触发 SUPERSEDE 软失效旧记录并建立版本链
        rep2 = self.engine.ingest_turns(
            uid,
            [
                Turn(role="user", content="我常驻城市从杭州滨江搬到上海浦东了。", timestamp="2026-12-03", session_id="s2"),
            ],
        )
        self.assertEqual(rep2.superseded, 1)

        # 查询“目前”只召回 active（上海），不混入 superseded（杭州）
        hits_now, intent_now = self.engine.search(uid, "用户目前常驻哪个城市？", reference_date="2026-12-20")
        self.assertFalse(intent_now.include_superseded)
        self.assertTrue(all(h.record.status == MemoryStatus.ACTIVE for h in hits_now))
        self.assertTrue(any("上海" in h.record.content for h in hits_now))

        # 查询“以前/之前”自动放开历史版本链，能同时查出杭州与上海
        hits_hist, intent_hist = self.engine.search(uid, "用户搬到上海之前原本常驻哪个城市？", reference_date="2026-12-20")
        self.assertTrue(intent_hist.include_superseded)
        self.assertTrue(any(h.record.status == MemoryStatus.SUPERSEDED for h in hits_hist))
        self.assertTrue(any("杭州" in h.record.content for h in hits_hist))

        timeline = self.engine.get_timeline(uid)
        self.assertTrue(any(item["superseded_by"] is not None for item in timeline))

    def test_entity_1hop_and_procedural_memory(self) -> None:
        uid = "u_graph"
        self.engine.add_manual_memory(
            user_id=uid,
            content="李明负责紧急修复支付网关 SSRF 漏洞",
            entities=["李明", "支付网关", "SSRF"],
            topic_key="security_fix",
            event_time="2026-11-01",
            tier="episodic",
        )
        self.engine.add_manual_memory(
            user_id=uid,
            content="李明同时担任风控中台架构师",
            entities=["李明", "风控中台"],
            topic_key="team_lead",
            event_time="2026-11-12",
            tier="semantic",
        )
        self.engine.add_manual_memory(
            user_id=uid,
            content="代码规范偏好：所有 Python 函数必须加类型注解",
            entities=["Python"],
            topic_key="code_style",
            event_time="2026-10-25",
            tier="procedural",
        )

        hits, _ = self.engine.search(uid, "李明在团队里做了什么？", top_k=5)
        contents = " ".join(h.record.content for h in hits)
        self.assertIn("SSRF", contents)
        self.assertIn("风控中台", contents)
        self.assertTrue(any("entity_1hop" in h.channels for h in hits))

        pref_hits, pref_intent = self.engine.search(uid, "我的代码规范偏好是什么？", top_k=5)
        self.assertTrue(pref_intent.prefer_procedural)
        self.assertTrue(any(h.record.tier == MemoryTier.PROCEDURAL for h in pref_hits))

    def test_abstention_on_unmentioned_fact(self) -> None:
        uid = "u_abs"
        self.engine.add_manual_memory(
            user_id=uid,
            content="项目部署在 L20 48GB 显卡上",
            entities=["L20"],
            event_time="2026-11-22",
        )
        res = self.engine.answer_pipeline(uid, "请问用户的银行卡密码和家庭住址是多少？", reference_date="2026-12-20")
        self.assertTrue(res.abstained)

    def test_langgraph_pipeline_and_agentic_modes_and_async_ingest(self) -> None:
        uid = "u_agents"
        # 验证异步非阻塞写入 + 协程锁
        rep = asyncio.run(
            self.engine.ingest_turns_async(
                uid,
                [
                    Turn(role="user", content="我们把向量库从 Chroma 切换为 Milvus Lite。", timestamp="2026-11-04", session_id="a1"),
                ],
            )
        )
        self.assertGreaterEqual(rep.added, 1)

        pipe_agent = PipelineMemoryAgent(self.engine)
        res_p = pipe_agent.ask(uid, "现在使用什么向量库？", reference_date="2026-12-20")
        self.assertIn("Milvus", res_p.answer)

        agentic_agent = AgenticMemoryAgent(self.engine)
        res_a = agentic_agent.ask(uid, "现在使用什么向量库？", reference_date="2026-12-20")
        self.assertEqual(res_a.mode, "agentic")
        self.assertGreaterEqual(len(res_a.tool_calls), 1)
        self.assertIn("Milvus", res_a.answer)

    def test_cohens_kappa_and_offline_benchmark_e2e(self) -> None:
        stats = compute_cohens_kappa([1, 1, 0, 1, 0, 0, 1, 0], [1, 1, 0, 0, 0, 0, 1, 0])
        self.assertAlmostEqual(stats["agreement"], 0.875, places=3)
        self.assertGreater(stats["cohens_kappa"], 0.7)

        # 验证 60 题自建数据集结构 + 5 基线端到端冒烟
        data = build_dataset()
        self.assertEqual(len(data["questions"]), 60)
        with tempfile.TemporaryDirectory() as td:
            ds_path = Path(td) / "bench.json"
            ds_path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
            out_json = Path(td) / "rep.json"
            out_md = Path(td) / "rep.md"
            cfg = ChronoMemConfig.from_env(offline_mock=True)
            report = run_benchmark(
                dataset_path=ds_path,
                baseline_names=[
                    "B0_full_context",
                    "B1_naive_rag",
                    "B2_atomic_no_reconcile",
                    "B3_chronomem_pipeline",
                    "B4_chronomem_agentic",
                ],
                cfg=cfg,
                judge_mode="rule",
                limit_questions=15,
                output_json=out_json,
                output_md=out_md,
            )
            self.assertEqual(len(report["summaries"]), 5)
            self.assertTrue(out_json.exists())
            self.assertTrue(out_md.exists())


if __name__ == "__main__":
    unittest.main()
