# -*- coding: utf-8 -*-
"""
下载并分层抽样公开权威基准 LongMemEval-S（xiaowu0162/longmemeval-cleaned）：
  - 在 PAI-DSW 上自动通过 HF_ENDPOINT=https://hf-mirror.com 高速拉取
  - 将 LongMemEval 的 6 个原题型映射为统一 5 维度：
      single-session-* -> single_session
      multi-session    -> multi_session
      knowledge-update -> knowledge_update
      temporal-reasoning -> temporal_reasoning
      *_abs (question_id 以 _abs 结尾) -> abstention
  - 为避免单次 GPU 评测耗时过长，支持 `--max-sessions`：按时间顺序保留全部含答案会话 + 周边高干扰会话（绝不泄露答案位置！）
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import urllib.request
from pathlib import Path
from typing import Any, Dict, List

DEFAULT_URL_PATH = "/datasets/xiaowu0162/longmemeval-cleaned/resolve/main/longmemeval_s_cleaned.json"


def _parse_lme_date(raw: str) -> str:
    # LongMemEval 常见日期格式: "2023/05/20 (Sat) 02:21"
    m = re.search(r"(\d{4})[/-](\d{1,2})[/-](\d{1,2})", raw or "")
    if not m:
        return "2023-05-01"
    return f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"


def _map_category(item: Dict[str, Any]) -> str:
    qid = str(item.get("question_id", ""))
    qtype = str(item.get("question_type", "")).lower()
    if qid.endswith("_abs") or "abstention" in qtype:
        return "abstention"
    if "update" in qtype:
        return "knowledge_update"
    if "temporal" in qtype:
        return "temporal_reasoning"
    if "multi" in qtype:
        return "multi_session"
    return "single_session"


def download_raw(dest: Path, hf_endpoint: str) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 1_000_000:
        print(f"复用已下载的原始文件: {dest}")
        return dest
    url = hf_endpoint.rstrip("/") + DEFAULT_URL_PATH
    print(f"正在下载 LongMemEval-S: {url}")
    req = urllib.request.Request(url, headers={"User-Agent": "ChronoMem-Benchmark/1.0"})
    with urllib.request.urlopen(req, timeout=180) as resp, dest.open("wb") as fout:
        while True:
            chunk = resp.read(1024 * 1024)
            if not chunk:
                break
            fout.write(chunk)
    print(f"下载完成: {dest} ({dest.stat().st_size / 1024 / 1024:.1f} MB)")
    return dest


def convert_stratified(
    raw_items: List[Dict[str, Any]],
    per_category: int = 20,
    max_sessions: int = 12,
    seed: int = 42,
) -> Dict[str, Any]:
    rng = random.Random(seed)
    buckets: Dict[str, List[Dict[str, Any]]] = {
        "single_session": [],
        "multi_session": [],
        "knowledge_update": [],
        "temporal_reasoning": [],
        "abstention": [],
    }
    for item in raw_items:
        cat = _map_category(item)
        if cat in buckets:
            buckets[cat].append(item)

    users: List[Dict[str, Any]] = []
    questions: List[Dict[str, Any]] = []

    for cat, pool in buckets.items():
        rng.shuffle(pool)
        picked = pool[:per_category]
        for idx, item in enumerate(picked):
            qid = f"lme_{cat}_{idx:03d}"
            uid = f"u_{qid}"
            sessions_raw = item.get("haystack_sessions") or []
            dates_raw = item.get("haystack_dates") or []
            sids_raw = item.get("haystack_session_ids") or [f"s{i}" for i in range(len(sessions_raw))]
            ans_sids = set(item.get("answer_session_ids") or [])

            # 组装全部会话（保留原时间顺序）；如超 max_sessions，必保留答案会话 + 均匀抽取干扰会话
            indexed = list(range(len(sessions_raw)))
            if max_sessions > 0 and len(indexed) > max_sessions:
                must_keep = [i for i in indexed if sids_raw[i] in ans_sids]
                distractors = [i for i in indexed if i not in must_keep]
                need = max(0, max_sessions - len(must_keep))
                chosen_dist = rng.sample(distractors, min(need, len(distractors)))
                selected_idx = sorted(set(must_keep + chosen_dist))
            else:
                selected_idx = indexed

            conv_sessions: List[Dict[str, Any]] = []
            for i in selected_idx:
                dt = _parse_lme_date(dates_raw[i] if i < len(dates_raw) else "")
                turns = []
                for t in sessions_raw[i]:
                    role = str(t.get("role", "user"))
                    content = str(t.get("content", "")).strip()
                    if content:
                        turns.append({"role": role, "content": content[:1200]})
                if turns:
                    conv_sessions.append({"session_id": str(sids_raw[i]), "date": dt, "turns": turns})

            ref_date = _parse_lme_date(str(item.get("question_date", "")))
            users.append(
                {
                    "user_id": uid,
                    "persona": f"LongMemEval-{cat}",
                    "reference_date": ref_date,
                    "sessions": conv_sessions,
                }
            )
            questions.append(
                {
                    "qid": qid,
                    "orig_question_id": str(item.get("question_id", "")),
                    "user_id": uid,
                    "category": cat,
                    "question": str(item.get("question", "")).strip(),
                    "gold_answer": str(item.get("answer", "")).strip(),
                    "required_keywords": [],
                    "should_abstain": (cat == "abstention"),
                }
            )

    return {
        "name": f"longmemeval_s_stratified_{len(questions)}",
        "description": f"LongMemEval-S 分层抽样（每类最多 {per_category} 题，单题最多 {max_sessions} 个会话）",
        "users": users,
        "questions": questions,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="下载并转换 LongMemEval-S 分层评测集")
    parser.add_argument("--hf-endpoint", default=os.getenv("HF_ENDPOINT", "https://hf-mirror.com"))
    parser.add_argument("--raw-cache", default="eval/datasets/longmemeval_s_cleaned.json")
    parser.add_argument("--out", default="eval/datasets/longmemeval_s_100.json")
    parser.add_argument("--per-category", type=int, default=20, help="5 类各抽多少题（20 -> 100 题，40 -> 200 题）")
    parser.add_argument("--max-sessions", type=int, default=12, help="单题保留最大会话数（0 表示全量）")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    raw_path = download_raw(Path(args.raw_cache), args.hf_endpoint)
    raw_items = json.loads(raw_path.read_text(encoding="utf-8"))
    dataset = convert_stratified(
        raw_items=raw_items,
        per_category=args.per_category,
        max_sessions=args.max_sessions,
        seed=args.seed,
    )
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    counts: Dict[str, int] = {}
    for q in dataset["questions"]:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
    print(f"已生成 {out_path} | 题数={len(dataset['questions'])} | 分布={counts}")


if __name__ == "__main__":
    main()
