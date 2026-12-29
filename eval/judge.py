# -*- coding: utf-8 -*-
"""
评测裁判与误差归因工具（Eval Judge + Cohen's κ Calibration + Failure Attribution）：
  - 支持确定性规则裁判（用于离线单测与快速回归）与 LLM-as-a-Judge 裁判（支持强模型独立评分）
  - 内置 Cohen's kappa 计算器与 50 条人工盲审校准表导出/核对功能
  - 自动将错误样本归类：abstention_fn / abstention_fp / stale_conflict / temporal_error / retrieval_miss / generation_error
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from chronomem.schemas import AnswerResult

ABSTAIN_MARKERS = (
    "未记录",
    "没有记录",
    "未提及",
    "没有提及",
    "无法确认",
    "无相关信息",
    "没有相关信息",
    "不清楚",
    "不知道",
    "未找到",
    "没有提到",
    "并未提及",
    "not mentioned",
    "no record",
    "no information",
    "cannot confirm",
    "don't have information",
    "not enough information",
    "do not have that information",
)

JUDGE_SYSTEM_PROMPT = """你是一位严格、客观的长期记忆评测裁判（MEM_JUDGE_TASK）。
根据「问题」「参考答案」「是否应拒答」「模型回答」，判断模型回答是否正确。

判分铁律：
1. 若「是否应拒答=true」：只有当模型明确表示未记录/未提及/无法确认/不知道时才判 correct；若模型胡编乱造了具体数值、姓名或事实，必须判 incorrect。
2. 若「是否应拒答=false」：
   - 若模型误拒答（说未记录/不知道），必须判 incorrect。
   - 若问题涉及最新状态更新，模型必须答出最新状态；若只答出已被覆盖的旧状态或把新旧混在一起未指明当前状态，判 incorrect。
   - 若问题涉及具体日期或先后顺序，模型给出的日期/顺序必须与参考答案一致。
   - 语义等价、措辞不同但核心信息完整准确的，判 correct。

只返回合法 JSON：
{
  "verdict": "correct|incorrect",
  "score": 1.0,
  "reason": "简短中文判定理由"
}"""


@dataclass
class Judgment:
    correct: bool
    score: float
    reason: str
    error_type: str = "none"
    judge_mode: str = "rule"


def is_abstention_text(text: str) -> bool:
    low = (text or "").lower()
    return any(m in low for m in ABSTAIN_MARKERS)


def classify_error(
    q_item: Dict[str, Any],
    res: AnswerResult,
    correct: bool,
) -> str:
    if correct:
        return "none"
    should_abstain = bool(q_item.get("should_abstain", False))
    did_abstain = res.abstained or is_abstention_text(res.answer)
    cat = q_item.get("category", "")

    if should_abstain and not did_abstain:
        return "abstention_false_negative"  # 该拒答却幻觉作答
    if (not should_abstain) and did_abstain:
        return "abstention_false_positive"  # 不该拒答却误拒答
    if not res.retrieved_hits and res.mode != "B0_full_context":
        return "retrieval_miss"
    if cat == "knowledge_update":
        return "conflict_stale_or_mixed"
    if cat == "temporal_reasoning":
        return "temporal_reasoning_error"
    return "generation_or_synthesis_error"


class BenchmarkJudge:
    """支持 rule / llm / hybrid 三种判分模式。"""

    def __init__(self, llm_client: Optional[Any] = None, mode: str = "hybrid") -> None:
        self.llm = llm_client
        self.mode = mode  # "rule" | "llm" | "hybrid"

    def evaluate(self, q_item: Dict[str, Any], res: AnswerResult) -> Judgment:
        should_abstain = bool(q_item.get("should_abstain", False))
        pred = (res.answer or "").strip()
        kws = [k.strip().lower() for k in (q_item.get("required_keywords") or []) if k.strip()]

        # 确定性拒答题直接用高精度规则（或交由 LLM 二次确认）
        if self.mode == "rule" or self.llm is None:
            return self._eval_rule(q_item, res, should_abstain, pred, kws)

        # Hybrid 模式：当有明确 required_keywords 且全命中/全未拒答时可快速判，也可统一走 LLM Judge
        if self.mode == "hybrid" and should_abstain:
            did_abs = is_abstention_text(pred)
            err = classify_error(q_item, res, did_abs)
            return Judgment(
                correct=did_abs,
                score=1.0 if did_abs else 0.0,
                reason="拒答题规则核验" + ("通过" if did_abs else "未触发拒答"),
                error_type=err,
                judge_mode="rule_abstain",
            )

        user_prompt = (
            f"题型: {q_item.get('category', '')}\n"
            f"问题: {q_item.get('question', '')}\n"
            f"参考答案: {q_item.get('gold_answer', '')}\n"
            f"是否应拒答: {'true' if should_abstain else 'false'}\n"
            f"模型回答: {pred}\n"
            f"参考关键词: {', '.join(kws)}"
        )
        try:
            payload, _ = self.llm.chat_json(
                messages=[
                    {"role": "system", "content": JUDGE_SYSTEM_PROMPT},
                    {"role": "user", "content": user_prompt},
                ],
                max_tokens=200,
            )
            verdict = str((payload or {}).get("verdict", "incorrect")).strip().lower()
            correct = verdict == "correct"
            score = float((payload or {}).get("score", 1.0 if correct else 0.0))
            reason = str((payload or {}).get("reason", ""))
            return Judgment(
                correct=correct,
                score=score,
                reason=reason,
                error_type=classify_error(q_item, res, correct),
                judge_mode="llm_judge",
            )
        except Exception as exc:  # noqa: BLE001
            # 极端解析异常时退回规则并显式标注
            fb = self._eval_rule(q_item, res, should_abstain, pred, kws)
            fb.reason = f"llm_judge_fallback({exc}): {fb.reason}"
            return fb

    @staticmethod
    def _eval_rule(
        q_item: Dict[str, Any],
        res: AnswerResult,
        should_abstain: bool,
        pred: str,
        kws: List[str],
    ) -> Judgment:
        did_abs = is_abstention_text(pred)
        if should_abstain:
            ok = did_abs
            return Judgment(
                correct=ok,
                score=1.0 if ok else 0.0,
                reason="命中拒答表达" if ok else "未拒答，存在幻觉风险",
                error_type=classify_error(q_item, res, ok),
                judge_mode="rule",
            )
        if did_abs:
            return Judgment(
                correct=False,
                score=0.0,
                reason="误拒答（有效记忆未答出）",
                error_type="abstention_false_positive",
                judge_mode="rule",
            )
        pred_low = pred.lower()
        if kws:
            matched = [k for k in kws if k in pred_low]
            ok = len(matched) == len(kws)
            ratio = len(matched) / len(kws)
            return Judgment(
                correct=ok,
                score=round(ratio, 3),
                reason=f"关键词命中 {len(matched)}/{len(kws)}",
                error_type=classify_error(q_item, res, ok),
                judge_mode="rule",
            )
        gold_low = str(q_item.get("gold_answer", "")).strip().lower()
        ok = bool(gold_low and gold_low in pred_low)
        return Judgment(
            correct=ok,
            score=1.0 if ok else 0.0,
            reason="参考答案子串命中" if ok else "未命中参考答案",
            error_type=classify_error(q_item, res, ok),
            judge_mode="rule",
        )


def compute_cohens_kappa(y_judge: Sequence[int], y_human: Sequence[int]) -> Dict[str, float]:
    """计算 LLM-as-a-Judge 与人工标注之间的精确一致率与 Cohen's κ。"""
    if len(y_judge) != len(y_human) or not y_judge:
        raise ValueError("标注序列长度必须一致且非空")
    n = len(y_judge)
    tp = sum(1 for a, b in zip(y_judge, y_human) if a == 1 and b == 1)
    tn = sum(1 for a, b in zip(y_judge, y_human) if a == 0 and b == 0)
    fp = sum(1 for a, b in zip(y_judge, y_human) if a == 1 and b == 0)
    fn = sum(1 for a, b in zip(y_judge, y_human) if a == 0 and b == 1)

    po = (tp + tn) / n
    p_yes_j = (tp + fp) / n
    p_yes_h = (tp + fn) / n
    p_no_j = (tn + fn) / n
    p_no_h = (tn + fp) / n
    pe = p_yes_j * p_yes_h + p_no_j * p_no_h
    kappa = 1.0 if abs(1.0 - pe) < 1e-12 else (po - pe) / (1.0 - pe)
    return {
        "n": float(n),
        "agreement": round(po, 4),
        "cohens_kappa": round(kappa, 4),
        "tp": float(tp),
        "tn": float(tn),
        "fp": float(fp),
        "fn": float(fn),
    }


def export_calibration_sheet(records: List[Dict[str, Any]], out_path: Path, sample_size: int = 50) -> None:
    """导出人工盲审校准表（默认 50 条），人工填完 human_correct 后可一键算 Cohen's κ。"""
    picked = records[:sample_size]
    sheet = [
        {
            "qid": r["qid"],
            "baseline": r["baseline"],
            "category": r["category"],
            "question": r["question"],
            "gold_answer": r["gold_answer"],
            "prediction": r["prediction"],
            "judge_correct": int(bool(r["correct"])),
            "judge_reason": r["reason"],
            "human_correct": None,  # 人工填写 1 或 0
        }
        for r in picked
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(sheet, ensure_ascii=False, indent=2), encoding="utf-8")
