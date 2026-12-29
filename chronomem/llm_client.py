# -*- coding: utf-8 -*-
"""统一 LLM 客户端（OpenAI 兼容，适配 PAI 本地 vLLM 与百炼 API）+ 离线确定性 Mock 客户端。"""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence


def estimate_tokens(text: str) -> int:
    """中英文混合近似 Token 估算，用于在无 usage 字段时兜底统计。"""
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    other = max(len(text) - cjk, 0)
    return int(cjk * 1.15 + other / 3.8) + 1


def extract_json_payload(raw_text: str) -> Any:
    """容错解析模型输出的 JSON（兼容 markdown code fence 与思维链前缀）。"""
    text = (raw_text or "").strip()
    # 剔除 Qwen3 / DeepSeek 偶发残留的 <think>...</think>
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()
    fence = re.search(r"```(?:json)?\s*([\s\S]*?)```", text)
    if fence:
        text = fence.group(1).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    for open_ch, close_ch in (("{", "}"), ("[", "]")):
        start = text.find(open_ch)
        end = text.rfind(close_ch)
        if start != -1 and end != -1 and end > start:
            try:
                return json.loads(text[start : end + 1])
            except json.JSONDecodeError:
                continue
    raise ValueError(f"无法解析 LLM JSON 输出: {raw_text[:200]!r}")


@dataclass
class LLMResponse:
    content: str
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: float = 0.0
    tool_calls: List[Dict[str, Any]] = field(default_factory=list)
    raw_model: str = ""


class OpenAICompatibleLLMClient:
    """支持 vLLM / DashScope / OpenAI 的轻量重试客户端，自动追踪 Token 与延迟。"""

    def __init__(
        self,
        model: str,
        base_url: str,
        api_key: str = "EMPTY",
        temperature: float = 0.0,
        timeout_s: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        from openai import OpenAI

        self.model = model
        self.base_url = base_url
        self.temperature = temperature
        self.max_retries = max_retries
        self.client = OpenAI(api_key=api_key or "EMPTY", base_url=base_url, timeout=timeout_s)
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        json_mode: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        temp = self.temperature if temperature is None else temperature
        last_err: Optional[Exception] = None
        for attempt in range(self.max_retries + 1):
            t0 = time.perf_counter()
            try:
                kwargs: Dict[str, Any] = {
                    "model": self.model,
                    "messages": list(messages),
                    "temperature": temp,
                    "max_tokens": max_tokens,
                }
                if json_mode and not tools:
                    kwargs["response_format"] = {"type": "json_object"}
                if tools:
                    kwargs["tools"] = tools
                    kwargs["tool_choice"] = "auto"

                resp = self.client.chat.completions.create(**kwargs)
                latency_ms = (time.perf_counter() - t0) * 1000.0
                msg = resp.choices[0].message
                content = msg.content or ""
                content = re.sub(r"<think>.*?</think>", "", content, flags=re.DOTALL).strip()

                parsed_tools: List[Dict[str, Any]] = []
                if getattr(msg, "tool_calls", None):
                    for tc in msg.tool_calls:
                        raw_args = tc.function.arguments or "{}"
                        try:
                            args = json.loads(raw_args)
                        except json.JSONDecodeError:
                            args = {"_raw": raw_args}
                        parsed_tools.append(
                            {
                                "id": tc.id,
                                "name": tc.function.name,
                                "arguments": args,
                            }
                        )

                usage = getattr(resp, "usage", None)
                pt = int(getattr(usage, "prompt_tokens", 0) or 0)
                ct = int(getattr(usage, "completion_tokens", 0) or 0)
                if pt == 0:
                    pt = sum(estimate_tokens(str(m.get("content", ""))) for m in messages)
                if ct == 0:
                    ct = estimate_tokens(content)

                self.total_prompt_tokens += pt
                self.total_completion_tokens += ct
                self.total_calls += 1

                return LLMResponse(
                    content=content,
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=latency_ms,
                    tool_calls=parsed_tools,
                    raw_model=self.model,
                )
            except Exception as exc:  # noqa: BLE001
                last_err = exc
                # 部分旧版 OpenAI 兼容服务端不支持 response_format=json_object
                if json_mode and "response_format" in str(exc).lower():
                    json_mode = False
                if attempt < self.max_retries:
                    time.sleep(0.8 * (attempt + 1))
        raise RuntimeError(f"LLM 调用失败 ({self.model} @ {self.base_url}): {last_err}") from last_err

    def chat_json(
        self,
        messages: Sequence[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> tuple[Any, LLMResponse]:
        resp = self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        try:
            return extract_json_payload(resp.content), resp
        except ValueError:
            # 再做一次明确要求 JSON 的轻量修复重试
            fix_messages = list(messages) + [
                {"role": "assistant", "content": resp.content},
                {"role": "user", "content": "请只输出合法 JSON，不要包含任何解释性文字。"},
            ]
            resp2 = self.chat(messages=fix_messages, temperature=0.0, max_tokens=max_tokens, json_mode=False)
            resp2.prompt_tokens += resp.prompt_tokens
            resp2.completion_tokens += resp.completion_tokens
            resp2.latency_ms += resp.latency_ms
            return extract_json_payload(resp2.content), resp2


class MockLLMClient:
    """
    显式离线确定性客户端（仅用于 --offline-mock 单测与本地流水线干跑）。
    通过规则化语义抽取、冲突识别与证据作答验证整个 ChronoMem 工程链路零 Bug。
    """

    def __init__(self) -> None:
        self.model = "offline-deterministic-mock"
        self.total_prompt_tokens = 0
        self.total_completion_tokens = 0
        self.total_calls = 0

    def chat(
        self,
        messages: Sequence[Dict[str, Any]],
        temperature: Optional[float] = None,
        max_tokens: int = 1024,
        json_mode: bool = False,
        tools: Optional[List[Dict[str, Any]]] = None,
    ) -> LLMResponse:
        t0 = time.perf_counter()
        sys_prompt = messages[0].get("content", "") if messages else ""
        user_prompt = messages[-1].get("content", "") if messages else ""
        pt = sum(estimate_tokens(str(m.get("content", ""))) for m in messages)

        # Agentic Tool-Calling 循环模拟
        if tools:
            has_tool_result = any(m.get("role") == "tool" for m in messages)
            if not has_tool_result:
                # 决定调 timeline 还是 search
                q = user_prompt
                is_hist = any(
                    k in q for k in ("以前", "之前", "曾经", "变化", "从哪", "改用", "演变", "历史", "顺序", "先", "previously", "before", "used to")
                )
                tool_name = "memory_timeline" if is_hist else "memory_search"
                args = {"query": q, "top_k": 6} if tool_name == "memory_search" else {"query": q, "limit": 8}
                tc = [{"id": "mock_call_1", "name": tool_name, "arguments": args}]
                ct = 24
                self.total_prompt_tokens += pt
                self.total_completion_tokens += ct
                self.total_calls += 1
                return LLMResponse(
                    content="",
                    prompt_tokens=pt,
                    completion_tokens=ct,
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    tool_calls=tc,
                    raw_model=self.model,
                )
            # 已有工具结果 -> 基于工具返回直接作答
            tool_obs = "\n".join(str(m.get("content", "")) for m in messages if m.get("role") == "tool")
            question = next((str(m.get("content", "")) for m in messages if m.get("role") == "user"), "")
            answer = self._mock_answer_from_context(question, tool_obs)
            ct = estimate_tokens(answer)
            self.total_prompt_tokens += pt
            self.total_completion_tokens += ct
            self.total_calls += 1
            return LLMResponse(
                content=answer,
                prompt_tokens=pt,
                completion_tokens=ct,
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                raw_model=self.model,
            )

        if "MEM_EXTRACTION_TASK" in sys_prompt:
            content = json.dumps(self._mock_extract(user_prompt), ensure_ascii=False)
        elif "MEM_RECONCILE_TASK" in sys_prompt:
            content = json.dumps(self._mock_reconcile(user_prompt), ensure_ascii=False)
        elif "MEM_JUDGE_TASK" in sys_prompt:
            content = json.dumps(self._mock_judge(user_prompt), ensure_ascii=False)
        elif "MEM_GROUNDED_ANSWER_TASK" in sys_prompt:
            ans = self._mock_answer(user_prompt)
            is_abs = "未记录" in ans or "无法确认" in ans
            ids = re.findall(r"\[(mem_[a-f0-9]+)\s*\|", user_prompt)
            content = json.dumps(
                {
                    "sufficient": not is_abs,
                    "evidence_ids": [] if is_abs else ids[:3],
                    "answer": ans,
                },
                ensure_ascii=False,
            )
        else:
            content = self._mock_answer(user_prompt)

        ct = estimate_tokens(content)
        self.total_prompt_tokens += pt
        self.total_completion_tokens += ct
        self.total_calls += 1
        return LLMResponse(
            content=content,
            prompt_tokens=pt,
            completion_tokens=ct,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            raw_model=self.model,
        )

    def chat_json(
        self,
        messages: Sequence[Dict[str, Any]],
        max_tokens: int = 1024,
        temperature: float = 0.0,
    ) -> tuple[Any, LLMResponse]:
        resp = self.chat(messages=messages, temperature=temperature, max_tokens=max_tokens, json_mode=True)
        return extract_json_payload(resp.content), resp

    # ---- Mock 确定性启发式逻辑 ----

    @staticmethod
    def _mock_extract(user_prompt: str) -> Dict[str, Any]:
        date_m = re.search(r"会话日期:\s*(\d{4}-\d{2}-\d{2})", user_prompt)
        session_date = date_m.group(1) if date_m else "2026-10-01"
        text_m = re.search(r"对话内容:\n([\s\S]*)", user_prompt)
        body = text_m.group(1).strip() if text_m else user_prompt
        # 只保留 user 发言行，避免 assistant 复述重复抽取
        user_lines: List[str] = []
        for line in body.splitlines():
            s = line.strip()
            if s.startswith("user:") or s.startswith("用户:"):
                user_lines.append(s.split(":", 1)[1].strip())
        if not user_lines:
            user_lines = [body]

        facts: List[Dict[str, Any]] = []
        for line in user_lines:
            for clause in re.split(r"[。！？!?；;]\s*", line):
                c = clause.strip()
                if len(c) < 4:
                    continue
                if re.fullmatch(r"(你好|谢谢|好的|收到|明白|ok|hi|hello|再见|辛苦了)[!！。,.]*", c, re.I):
                    continue
                topic_key = MockLLMClient._infer_topic_key(c)
                tier = "procedural" if any(k in c for k in ("偏好", "请总是", "要求", "规范", "不要用", "必须用", "习惯", "prefer", "always")) else "semantic"
                is_del = any(k in c for k in ("取消了", "不再", "忘记", "删掉", "停用", "放弃了"))
                entities = MockLLMClient._extract_entities(c)
                facts.append(
                    {
                        "content": c,
                        "tier": tier,
                        "entities": entities,
                        "topic_key": topic_key,
                        "event_time": session_date,
                        "importance": 0.85 if tier == "procedural" or topic_key else 0.65,
                        "is_negation_or_delete": is_del,
                    }
                )
        return {"facts": facts}

    @staticmethod
    def _infer_topic_key(text: str) -> str:
        t = text.lower()
        rules = [
            ("city", ("搬到", "住在", "城市", "杭州", "上海", "北京", "深圳", "成都", "常驻", "迁往")),
            ("vector_db", ("向量库", "向量数据库", "milvus", "qdrant", "chroma", "pgvector", "faiss")),
            ("web_framework", ("后端框架", "web框架", "fastapi", "django", "flask", "spring boot")),
            ("llm_model", ("主力模型", "推理模型", "换成", "切换为", "改用", "qwen", "deepseek", "llama", "gpt")),
            ("queue", ("消息队列", "kafka", "rabbitmq", "rocketmq", "pulsar")),
            ("db", ("主数据库", "关系库", "mysql", "postgresql", "postgres", "tidb", "oceanbase")),
            ("cache", ("缓存", "redis", "valkey", "memcached")),
            ("oncall", ("值班", "oncall", "告警通道", "钉钉", "飞书", "企微", "pagerduty")),
            ("code_style", ("代码规范", "注释", "类型注解", "单测", "测试框架", "pytest", "unittest")),
            ("team_lead", ("负责人", "组长", "mentor", "对接人", "架构师")),
            ("budget", ("预算", "显存", "显卡", "a10", "l20", "a100", "4090", "v100")),
            ("schedule", ("上线", "截止", "发布日", "ddl", "评审会", "压测")),
        ]
        for key, kws in rules:
            if any(k in t for k in kws):
                return key
        return ""

    @staticmethod
    def _extract_entities(text: str) -> List[str]:
        found: List[str] = []
        # 英文专有名词/项目名/版本号
        for m in re.findall(r"[A-Za-z][A-Za-z0-9_\-\.]{1,24}", text):
            low = m.lower()
            if low not in {"the", "and", "for", "with", "use", "using", "now", "from"} and m not in found:
                found.append(m)
        # 常见中文实体词
        cn_ents = [
            "杭州", "上海", "北京", "深圳", "成都", "南京", "滨江", "浦东",
            "张工", "李明", "王敏", "陈磊", "赵雪", "周凯", "林涛",
            "风控中台", "告警平台", "工单系统", "知识库", "支付网关", "代码审查",
            "钉钉", "飞书", "企微", "邮件", "阿里云", "百炼", "安全团队",
        ]
        for ent in cn_ents:
            if ent in text and ent not in found:
                found.append(ent)
        return found[:8]

    @staticmethod
    def _mock_reconcile(user_prompt: str) -> Dict[str, Any]:
        new_m = re.search(r"新事实JSON:\s*(\{.*?\})\n", user_prompt, flags=re.DOTALL)
        cand_m = re.search(r"已有候选记忆JSON:\s*(\[[\s\S]*\])", user_prompt)
        new_fact = json.loads(new_m.group(1)) if new_m else {}
        candidates = json.loads(cand_m.group(1)) if cand_m else []

        new_content = str(new_fact.get("content", "")).strip()
        new_topic = str(new_fact.get("topic_key", "")).strip()
        is_del = bool(new_fact.get("is_negation_or_delete", False))
        update_markers = ("改成", "改用", "换成", "换到", "切到", "切换", "搬到", "迁往", "改为", "更新为", "不再用", "替换", "弃用", "调整为", "推迟到", "提前到", "升级为", "升级到")
        has_update_marker = any(m in new_content for m in update_markers)

        for cand in candidates:
            old_content = str(cand.get("content", "")).strip()
            old_topic = str(cand.get("topic_key", "")).strip()
            cid = cand.get("id")
            if old_content == new_content:
                return {"action": "NOOP", "target_memory_id": cid, "reason": "完全重复事实", "confidence": 0.99}

            same_topic = bool(new_topic and old_topic and new_topic == old_topic)
            if is_del and same_topic:
                return {"action": "DELETE", "target_memory_id": cid, "reason": "用户显式取消/停用", "confidence": 0.92}
            if same_topic and has_update_marker:
                return {"action": "SUPERSEDE", "target_memory_id": cid, "reason": f"同槽位({new_topic})状态变更，软失效旧记录", "confidence": 0.94}
            if same_topic and (new_content in old_content or old_content in new_content):
                merged = new_content if len(new_content) >= len(old_content) else old_content
                return {"action": "UPDATE", "target_memory_id": cid, "merged_content": merged, "reason": "同槽位细节补充", "confidence": 0.88}

        return {"action": "ADD", "target_memory_id": None, "reason": "无冲突新事实", "confidence": 0.9}

    @staticmethod
    def _mock_answer(user_prompt: str) -> str:
        q_m = re.search(r"用户问题:\s*(.*?)(?:\n|$)", user_prompt)
        question = q_m.group(1).strip() if q_m else user_prompt
        ctx_m = re.search(r"已检索记忆证据:\n([\s\S]*?)\n\n请严格依据", user_prompt)
        context = ctx_m.group(1).strip() if ctx_m else user_prompt
        return MockLLMClient._mock_answer_from_context(question, context)

    @staticmethod
    def _mock_answer_from_context(question: str, context: str) -> str:
        if not context or "（无相关记忆）" in context or "NO_MEMORY_FOUND" in context:
            return "根据现有长期记忆，未记录相关信息，无法确认。"
        lines = [ln.strip() for ln in context.splitlines() if ln.strip() and not ln.strip().startswith("{")]
        if not lines:
            return "根据现有长期记忆，未记录相关信息，无法确认。"
        # 提取问题实词做重叠度校验（离线拒答模拟）
        q_tokens = set(re.findall(r"[A-Za-z0-9_]{2,}|[\u4e00-\u9fff]{2}", question.lower()))
        stop = {"目前", "现在", "什么", "哪个", "哪些", "请问", "我们", "项目", "系统", "已经", "之前", "以前", "多少", "怎么", "是谁", "时候"}
        q_core = {t for t in q_tokens if t not in stop}
        ctx_low = context.lower()
        overlap = sum(1 for t in q_core if t in ctx_low)
        if q_core and overlap == 0:
            return "根据现有长期记忆，未记录相关信息，无法确认。"

        # 拼接最相关 1-3 条证据返回
        ranked = sorted(
            lines,
            key=lambda ln: sum(1 for t in q_core if t in ln.lower()),
            reverse=True,
        )
        top = ranked[:3]
        return "根据长期记忆记录：" + "；".join(top)

    @staticmethod
    def _mock_judge(user_prompt: str) -> Dict[str, Any]:
        gt_m = re.search(r"参考答案:\s*(.*)", user_prompt)
        pred_m = re.search(r"模型回答:\s*([\s\S]*?)\n参考关键词:", user_prompt)
        kw_m = re.search(r"参考关键词:\s*(.*)", user_prompt)
        abs_m = re.search(r"是否应拒答:\s*(true|false)", user_prompt, re.I)

        gt = gt_m.group(1).strip() if gt_m else ""
        pred = pred_m.group(1).strip() if pred_m else ""
        kws = [k.strip().lower() for k in (kw_m.group(1) if kw_m else "").split(",") if k.strip()]
        should_abstain = (abs_m.group(1).lower() == "true") if abs_m else False

        abstain_markers = ("未记录", "没有记录", "未提及", "没有提及", "无法确认", "不清楚", "不知道", "无相关信息", "not mentioned", "no record", "cannot confirm")
        pred_low = pred.lower()
        did_abstain = any(m in pred_low for m in abstain_markers)

        if should_abstain:
            ok = did_abstain
            return {"verdict": "correct" if ok else "incorrect", "score": 1.0 if ok else 0.0, "reason": "mock abstention check"}

        if did_abstain:
            return {"verdict": "incorrect", "score": 0.0, "reason": "false abstention"}

        if kws:
            hit = all(k in pred_low for k in kws)
        else:
            hit = gt.lower() in pred_low
        return {"verdict": "correct" if hit else "incorrect", "score": 1.0 if hit else 0.0, "reason": "mock keyword match"}
