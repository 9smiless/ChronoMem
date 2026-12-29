# -*- coding: utf-8 -*-
"""
ChronoMem FastAPI 服务：
  - 读写分离异步写入（BackgroundTasks + 按 user_id 协程锁）
  - 支持 pipeline（Mem0 范式）与 agentic（Letta/MemGPT 范式）双模式问答
  - 内置 /ui 记忆时间线与冲突覆盖 Diff 可视化调试页
"""

from __future__ import annotations

from typing import List, Literal, Optional

from fastapi import BackgroundTasks, FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from chronomem.config import ChronoMemConfig
from chronomem.engine import ChronoMemEngine
from chronomem.langgraph_agent import AgenticMemoryAgent, PipelineMemoryAgent
from chronomem.schemas import Turn


class ChatRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    question: str = Field(..., min_length=1)
    mode: Literal["pipeline", "agentic"] = "pipeline"
    reference_date: Optional[str] = None
    session_id: str = "live"
    async_memorize: bool = True


class IngestRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    turns: List[Turn]
    async_mode: bool = False


class SearchRequest(BaseModel):
    user_id: str = Field(..., min_length=1)
    query: str = Field(..., min_length=1)
    top_k: int = 6
    reference_date: Optional[str] = None
    include_superseded: Optional[bool] = None


def create_app(config: Optional[ChronoMemConfig] = None) -> FastAPI:
    cfg = config or ChronoMemConfig.from_env()
    engine = ChronoMemEngine(cfg)
    pipeline_agent = PipelineMemoryAgent(engine)
    agentic_agent = AgenticMemoryAgent(engine)

    app = FastAPI(title="ChronoMem Long-Term Memory Engine", version="1.0.0")
    app.state.engine = engine

    @app.get("/health")
    def health():
        return {
            "status": "ok",
            "vector_backend": cfg.vector_backend,
            "embed_model": cfg.embed_model,
            "llm_model": cfg.llm_model,
            "offline_mock": cfg.offline_mock,
        }

    @app.post("/v1/chat")
    async def chat(req: ChatRequest, background_tasks: BackgroundTasks):
        if req.mode == "agentic":
            res = agentic_agent.ask(
                user_id=req.user_id,
                question=req.question,
                reference_date=req.reference_date,
            )
        else:
            res = pipeline_agent.ask(
                user_id=req.user_id,
                question=req.question,
                reference_date=req.reference_date,
                auto_memorize=False,
            )

        if req.async_memorize:
            ts = req.reference_date or "2026-12-29"
            turns = [
                Turn(role="user", content=req.question, timestamp=ts, session_id=req.session_id),
                Turn(role="assistant", content=res.answer, timestamp=ts, session_id=req.session_id),
            ]
            background_tasks.add_task(engine.ingest_turns_async, req.user_id, turns)

        return res.model_dump()

    @app.post("/v1/memories/ingest")
    async def ingest(req: IngestRequest, background_tasks: BackgroundTasks):
        if req.async_mode:
            background_tasks.add_task(engine.ingest_turns_async, req.user_id, req.turns)
            return {"queued": True, "user_id": req.user_id, "turns": len(req.turns)}
        report = await engine.ingest_turns_async(req.user_id, req.turns)
        return report.model_dump()

    @app.post("/v1/memories/search")
    def search(req: SearchRequest):
        hits, intent = engine.search(
            user_id=req.user_id,
            query=req.query,
            top_k=req.top_k,
            reference_date=req.reference_date,
            include_superseded=req.include_superseded,
        )
        return {
            "intent": intent.model_dump(),
            "hits": [h.model_dump() for h in hits],
        }

    @app.get("/v1/memories/timeline/{user_id}")
    def timeline(user_id: str, topic_key: Optional[str] = None, limit: int = 100):
        return {
            "user_id": user_id,
            "stats": engine.get_stats(user_id),
            "timeline": engine.get_timeline(user_id, topic_key=topic_key, limit=limit),
        }

    @app.get("/v1/memories/events/{user_id}")
    def events(user_id: str, limit: int = 100):
        return {"user_id": user_id, "events": engine.get_events(user_id, limit=limit)}

    @app.delete("/v1/memories/{memory_id}")
    def forget(memory_id: str):
        rec = engine.forget_memory(memory_id)
        if not rec:
            raise HTTPException(status_code=404, detail="Memory not found")
        return {"deleted": True, "memory_id": memory_id}

    @app.get("/ui", response_class=HTMLResponse)
    def debug_ui():
        return _DEBUG_UI_HTML

    return app


_DEBUG_UI_HTML = """<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<title>ChronoMem 记忆时间线与冲突覆盖调试台</title>
<style>
  body { font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background:#0f172a; color:#e2e8f0; margin:0; padding:24px; }
  .wrap { max-width: 1080px; margin: 0 auto; }
  h1 { margin: 0 0 8px; color: #38bdf8; font-size: 22px; }
  .bar { display:flex; gap:10px; margin:16px 0; flex-wrap:wrap; }
  input, select, button { padding:8px 12px; border-radius:8px; border:1px solid #334155; background:#1e293b; color:#f8fafc; }
  button { background:#0284c7; border:none; cursor:pointer; font-weight:600; }
  button:hover { background:#0369a1; }
  .grid { display:grid; grid-template-columns: 1.2fr 1fr; gap:16px; }
  .card { background:#1e293b; border:1px solid #334155; border-radius:12px; padding:16px; }
  .item { padding:10px 12px; border-radius:8px; margin-bottom:10px; background:#0f172a; border-left:4px solid #22c55e; }
  .item.superseded { border-left-color:#f59e0b; opacity:0.78; }
  .item.deleted { border-left-color:#ef4444; text-decoration: line-through; opacity:0.6; }
  .meta { font-size:12px; color:#94a3b8; margin-bottom:4px; }
  .badge { display:inline-block; padding:2px 6px; border-radius:4px; font-size:11px; margin-right:6px; background:#334155; }
  .diff-old { color:#fca5a5; text-decoration: line-through; font-size:13px; }
  .diff-new { color:#86efac; font-size:13px; }
</style>
</head>
<body>
<div class="wrap">
  <h1>ChronoMem · Agent 长期记忆时间线与冲突覆盖调试台</h1>
  <div class="bar">
    <input id="uid" value="u_demo" placeholder="user_id" />
    <input id="query" placeholder="输入检索问题或问答..." style="flex:1;min-width:260px;" />
    <select id="mode"><option value="pipeline">Pipeline (Mem0)</option><option value="agentic">Agentic (Letta)</option></select>
    <button onclick="loadTimeline()">刷新时间线</button>
    <button onclick="runAsk()">问答溯源</button>
  </div>
  <div id="answerBox" class="card" style="margin-bottom:16px;display:none;"></div>
  <div class="grid">
    <div class="card"><h3>记忆演化时间线 (Active / Superseded)</h3><div id="timeline"></div></div>
    <div class="card"><h3>冲突消解审计日志 (Diff Events)</h3><div id="events"></div></div>
  </div>
</div>
<script>
async function loadTimeline() {
  const uid = document.getElementById('uid').value;
  const [tlRes, evRes] = await Promise.all([
    fetch(`/v1/memories/timeline/${encodeURIComponent(uid)}`).then(r => r.json()),
    fetch(`/v1/memories/events/${encodeURIComponent(uid)}`).then(r => r.json()),
  ]);
  document.getElementById('timeline').innerHTML = (tlRes.timeline || []).map(m => `
    <div class="item ${m.status}">
      <div class="meta">
        <span class="badge">${m.status}</span>
        <span class="badge">${m.tier}</span>
        ${m.topic_key ? `<span class="badge">${m.topic_key}</span>` : ''}
        <span>${m.event_time || m.valid_from.slice(0,10)}</span>
        ${m.superseded_by ? `<span> → 被 ${m.superseded_by} 覆盖</span>` : ''}
      </div>
      <div>${m.content}</div>
    </div>
  `).join('') || '<div class="meta">暂无记忆</div>';
  document.getElementById('events').innerHTML = (evRes.events || []).map(e => `
    <div class="item ${e.action === 'SUPERSEDE' ? 'superseded' : ''}">
      <div class="meta"><span class="badge">${e.action}</span> ${e.created_at} · ${e.reason || ''}</div>
      ${e.old_content ? `<div class="diff-old">- ${e.old_content}</div>` : ''}
      ${e.new_content ? `<div class="diff-new">+ ${e.new_content}</div>` : ''}
    </div>
  `).join('') || '<div class="meta">暂无审计日志</div>';
}
async function runAsk() {
  const uid = document.getElementById('uid').value;
  const q = document.getElementById('query').value;
  const mode = document.getElementById('mode').value;
  const res = await fetch('/v1/chat', {
    method: 'POST', headers: {'Content-Type':'application/json'},
    body: JSON.stringify({user_id: uid, question: q, mode, async_memorize: false})
  }).then(r => r.json());
  const box = document.getElementById('answerBox');
  box.style.display = 'block';
  box.innerHTML = `<div><b>[${res.mode}] 回答（检索 ${Math.round(res.retrieval_latency_ms)}ms / 总计 ${Math.round(res.total_latency_ms)}ms / 拒答=${res.abstained}）：</b><p>${res.answer}</p></div>
    <div class="meta">命中证据 (${(res.retrieved_hits||[]).length} 条)：${(res.retrieved_hits||[]).map(h => `[${h.record.id}|score=${h.score}|${h.channels.join('+')}] ${h.record.content}`).join('；')}</div>`;
}
loadTimeline();
</script>
</body>
</html>
"""

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(create_app(), host="0.0.0.0", port=8090)
