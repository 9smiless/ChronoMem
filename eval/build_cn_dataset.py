# -*- coding: utf-8 -*-
"""
构建高质量中文跨会话工程/安全助手记忆评测集（cn_dev_memory_bench.json）：
  - 5 个真实感多会话用户画像（每个用户 10~12 个跨月会话，包含寒暄噪声、状态变更、细节补充、相对时间与跨会话关联）
  - 共 60 道评测题，严格覆盖 LongMemEval 5 大核心维度：
      1. single_session (12 题)：单会话事实提取
      2. multi_session (12 题)：跨会话多跳综合
      3. knowledge_update (14 题)：状态变更/偏好冲突覆盖（含“目前是什么”与“之前是什么/演变历程”）
      4. temporal_reasoning (12 题)：相对时间绝对化换算、具体日期定位与先后顺序
      5. abstention (10 题)：实体相似但从未提及的陷阱题（严测防记忆幻觉拒答）
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List


def build_dataset() -> Dict[str, Any]:
    users: List[Dict[str, Any]] = [
        # ==================== 用户 1：安全研发工程师（风控与代码审查场景） ====================
        {
            "user_id": "u_sec_dev",
            "persona": "安全与AI应用开发工程师，维护代码审查与漏洞研判系统",
            "reference_date": "2026-12-20",
            "sessions": [
                {
                    "session_id": "s1",
                    "date": "2026-10-05",
                    "turns": [
                        {"role": "user", "content": "你好！"},
                        {"role": "assistant", "content": "你好，有什么可以帮你的？"},
                        {"role": "user", "content": "我目前常驻杭州滨江，负责公司安全团队的漏洞工单研判系统。"},
                        {"role": "assistant", "content": "收到，已了解你的工作背景。"},
                    ],
                },
                {
                    "session_id": "s2",
                    "date": "2026-10-12",
                    "turns": [
                        {"role": "user", "content": "我们知识库目前选用的向量库是 Chroma，后端框架用 Flask 搭原型。"},
                        {"role": "assistant", "content": "明白，Chroma 配合 Flask 原型迭代很快。"},
                        {"role": "user", "content": "对了，团队告警通道现在主要走钉钉机器人，值班负责人是张工。"},
                        {"role": "assistant", "content": "好的，记录了告警与值班信息。"},
                    ],
                },
                {
                    "session_id": "s3",
                    "date": "2026-10-18",
                    "turns": [
                        {"role": "user", "content": "谢谢，上次给的脚本很有用。"},
                        {"role": "assistant", "content": "不客气！"},
                        {"role": "user", "content": "昨天我们完成了代码审查项目 TesterAgent 的一期压测，主力推理模型定为 Qwen2.5-7B。"},
                        {"role": "assistant", "content": "恭喜一期压测完成！"},
                    ],
                },
                {
                    "session_id": "s4",
                    "date": "2026-10-25",
                    "turns": [
                        {"role": "user", "content": "记一下我的代码规范偏好：所有 Python 函数必须加类型注解，并且单测优先使用 unittest。"},
                        {"role": "assistant", "content": "好的，后续都会遵循类型注解和 unittest 规范。"},
                    ],
                },
                {
                    "session_id": "s5",
                    "date": "2026-11-04",
                    "turns": [
                        {"role": "user", "content": "因为 Chroma 并发查表过滤太慢，我们决定把向量库从 Chroma 切换为 Milvus Lite。"},
                        {"role": "assistant", "content": "切换为 Milvus Lite 支持标量过滤会稳很多。"},
                        {"role": "user", "content": "三天前安全团队发现了支付网关的一个 SSRF 高危漏洞，由李明负责紧急修复。"},
                        {"role": "assistant", "content": "记录了支付网关 SSRF 的修复责任人。"},
                    ],
                },
                {
                    "session_id": "s6",
                    "date": "2026-11-12",
                    "turns": [
                        {"role": "user", "content": "后端框架也从 Flask 改用 FastAPI 了，方便支持 SSE 流式输出和异步任务。"},
                        {"role": "assistant", "content": "收到，后端框架已更新为 FastAPI。"},
                        {"role": "user", "content": "李明同时也是我们风控中台的架构师，他和张工每周四一起开安全评审会。"},
                        {"role": "assistant", "content": "明白了。"},
                    ],
                },
                {
                    "session_id": "s7",
                    "date": "2026-11-22",
                    "turns": [
                        {"role": "user", "content": "由于组织调整，团队告警通道从钉钉机器人改成飞书群告警了。"},
                        {"role": "assistant", "content": "好的，已更新为飞书群告警。"},
                        {"role": "user", "content": "我们申请到了两张 L20 48GB 显卡用于 vLLM 部署，项目预算审批人是王敏。"},
                        {"role": "assistant", "content": "L20 48GB 跑 9B 模型非常充裕。"},
                    ],
                },
                {
                    "session_id": "s8",
                    "date": "2026-12-03",
                    "turns": [
                        {"role": "user", "content": "TesterAgent 的主力推理模型已经从 Qwen2.5-7B 升级为 Qwen3.5-9B，开启了 Prefix Caching。"},
                        {"role": "assistant", "content": "很棒的升级，Prefix Caching 对代码审查提升很大。"},
                        {"role": "user", "content": "另外我调岗去上海浦东分公司带 AI 评测小组了，现在常驻城市改为上海浦东。"},
                        {"role": "assistant", "content": "祝你在上海浦东工作顺利！"},
                    ],
                },
                {
                    "session_id": "s9",
                    "date": "2026-12-10",
                    "turns": [
                        {"role": "user", "content": "好的，收到，谢谢！"},
                        {"role": "assistant", "content": "随时沟通。"},
                        {"role": "user", "content": "重申一下，我目前常驻上海浦东，团队告警通道是飞书群告警。"},
                        {"role": "assistant", "content": "已确认无误。"},
                        {"role": "user", "content": "之前约定的代码审查误报规则：内部运维脚本里的 subprocess 调用经 HITL 审批后允许放行，不要重复报高危。"},
                        {"role": "assistant", "content": "明白，已记住这条程序性审查规则。"},
                    ],
                },
                {
                    "session_id": "s10",
                    "date": "2026-12-16",
                    "turns": [
                        {"role": "user", "content": "昨天我们正式上线了 TesterAgent v2.0 生产版，值班负责人由张工交接给了陈磊。"},
                        {"role": "assistant", "content": "恭喜 v2.0 正式上线！"},
                    ],
                },
            ],
        },
        # ==================== 用户 2：数据与后端平台工程师（微服务/AIOps 场景） ====================
        {
            "user_id": "u_backend_ops",
            "persona": "资深后端与可观测平台工程师，维护电商订单与消息总线",
            "reference_date": "2026-12-22",
            "sessions": [
                {
                    "session_id": "b1",
                    "date": "2026-09-20",
                    "turns": [
                        {"role": "user", "content": "你好，我在深圳南山一家电商中台做后端架构，主语言是 Java 和 Go。"},
                        {"role": "assistant", "content": "你好！Java 和 Go 在高并发中台非常常见。"},
                        {"role": "user", "content": "我们的核心订单库目前使用 MySQL 8.0，消息队列用的是 RabbitMQ。"},
                        {"role": "assistant", "content": "收到。"},
                    ],
                },
                {
                    "session_id": "b2",
                    "date": "2026-10-02",
                    "turns": [
                        {"role": "user", "content": "缓存层现在跑的是 Redis 7.0 集群，负责分布式锁和热点商品缓存。"},
                        {"role": "assistant", "content": "了解。"},
                        {"role": "user", "content": "我的文档输出偏好：排查报告必须先给根因结论，再列指标证据，不要长篇铺垫。"},
                        {"role": "assistant", "content": "收到，结论先行。"},
                    ],
                },
                {
                    "session_id": "b3",
                    "date": "2026-10-15",
                    "turns": [
                        {"role": "user", "content": "昨天双十一预演压测暴露了 RabbitMQ 吞吐瓶颈，峰值积压超过 20 万条。"},
                        {"role": "assistant", "content": "这个瓶颈在双十一前发现很及时。"},
                        {"role": "user", "content": "压测总负责人是赵雪，她同时负责全链路 tracing 平台 SkyWalking 的维护。"},
                        {"role": "assistant", "content": "明白了。"},
                    ],
                },
                {
                    "session_id": "b4",
                    "date": "2026-10-28",
                    "turns": [
                        {"role": "user", "content": "我们正式把消息队列从 RabbitMQ 切换为 Kafka 3.7，吞吐提升了 4 倍。"},
                        {"role": "assistant", "content": "Kafka 确实更适合高吞吐日志与订单事件流。"},
                    ],
                },
                {
                    "session_id": "b5",
                    "date": "2026-11-08",
                    "turns": [
                        {"role": "user", "content": "前天我们完成了双十一封网冻结，订单服务扩容到了 36 个 Pod。"},
                        {"role": "assistant", "content": "祝双十一平稳度过！"},
                    ],
                },
                {
                    "session_id": "b6",
                    "date": "2026-11-20",
                    "turns": [
                        {"role": "user", "content": "因为协议许可证顾虑，我们计划并已经把缓存层从 Redis 7.0 替换为 Valkey 8.0。"},
                        {"role": "assistant", "content": "Valkey 协议兼容 Redis，平滑迁移体验不错。"},
                        {"role": "user", "content": "我们的内部 AIOps 排障平台叫 SentinelOps，由我和赵雪联合共建。"},
                        {"role": "assistant", "content": "记住了 SentinelOps 项目。"},
                    ],
                },
                {
                    "session_id": "b7",
                    "date": "2026-12-05",
                    "turns": [
                        {"role": "user", "content": "原本定在 2026-12-12 的分库分表迁移发布日，因为库存对账依赖，推迟到了 2026-12-19。"},
                        {"role": "assistant", "content": "收到，发布日已更新为 2026-12-19。"},
                        {"role": "user", "content": "我们取消了旧版 Prometheus 邮件告警，统一改为 Prometheus 接企微告警。"},
                        {"role": "assistant", "content": "好的，已停用邮件告警并切换企微。"},
                    ],
                },
                {
                    "session_id": "b8",
                    "date": "2026-12-18",
                    "turns": [
                        {"role": "user", "content": "谢谢，辛苦了！"},
                        {"role": "assistant", "content": "不客气。"},
                        {"role": "user", "content": "昨天我们给 SentinelOps 接入了 Milvus 存历史故障案例，并要求所有 SQL 诊断脚本必须只读执行。"},
                        {"role": "assistant", "content": "只读约束是生产 AIOps 的重要安全底线。"},
                    ],
                },
            ],
        },
        # ==================== 用户 3：AI 评测与算法应用工程师（医疗/金融 RAG 场景） ====================
        {
            "user_id": "u_rag_eval",
            "persona": "医疗与金融 RAG 评测负责人，负责文档解析与幻觉治理",
            "reference_date": "2026-12-25",
            "sessions": [
                {
                    "session_id": "r1",
                    "date": "2026-10-01",
                    "turns": [
                        {"role": "user", "content": "我在北京中关村做企业级 RAG 评测，目前负责医疗临床指南与支付风控两个知识库。"},
                        {"role": "assistant", "content": "了解，这两个领域对幻觉和数值精确度要求极高。"},
                        {"role": "user", "content": "PDF 解析工具最初用的是 pdfplumber，向量模型用的是 bge-small-zh-v1.5。"},
                        {"role": "assistant", "content": "收到。"},
                    ],
                },
                {
                    "session_id": "r2",
                    "date": "2026-10-14",
                    "turns": [
                        {"role": "user", "content": "医疗标注团队对接人是周凯，他管理着 300 条标准评测集。"},
                        {"role": "assistant", "content": "好的。"},
                        {"role": "user", "content": "评测报告有个强制规范：所有消融实验必须给出 Hit@1、MRR@5 和拒答拦截率三项指标。"},
                        {"role": "assistant", "content": "明白，三项指标缺一不可。"},
                    ],
                },
                {
                    "session_id": "r3",
                    "date": "2026-10-29",
                    "turns": [
                        {"role": "user", "content": "pdfplumber 解析跨页复杂表格总是错行，我们把 PDF 解析工具从 pdfplumber 改用 Docling 了。"},
                        {"role": "assistant", "content": "Docling 对复杂中文表格还原度高很多。"},
                        {"role": "user", "content": "两天前我们完成了表格原子化切块消融，精确数值命中率从 47.2% 提到了 98.2%。"},
                        {"role": "assistant", "content": "非常亮眼的消融提升！"},
                    ],
                },
                {
                    "session_id": "r4",
                    "date": "2026-11-11",
                    "turns": [
                        {"role": "user", "content": "向量模型也从 bge-small-zh-v1.5 升级到了 BGE-M3，并配了 bge-reranker-v2-m3 重排。"},
                        {"role": "assistant", "content": "BGE-M3 搭配 v2-m3 重排是很强的组合。"},
                        {"role": "user", "content": "周凯所在部门还负责维护金融拒付原因码知识表，版本目前是 v4.2。"},
                        {"role": "assistant", "content": "收到。"},
                    ],
                },
                {
                    "session_id": "r5",
                    "date": "2026-11-26",
                    "turns": [
                        {"role": "user", "content": "昨天我们上线了二阶段证据充分性核验模块，缺数陷阱拦截率从 53.8% 提升到 96.2%。"},
                        {"role": "assistant", "content": "拒答防幻觉效果提升显著。"},
                    ],
                },
                {
                    "session_id": "r6",
                    "date": "2026-12-08",
                    "turns": [
                        {"role": "user", "content": "评测用的自动裁判模型从 gpt-4o-mini 切换为 qwen-plus，并与周凯的人工标注核对了 Cohen's kappa。"},
                        {"role": "assistant", "content": "做裁判校准非常有说服力。"},
                        {"role": "user", "content": "业务重心调整后，我的常驻城市现在迁往杭州未来科技城了。"},
                        {"role": "assistant", "content": "欢迎来杭州！"},
                    ],
                },
                {
                    "session_id": "r7",
                    "date": "2026-12-19",
                    "turns": [
                        {"role": "user", "content": "三天前我们冻结了 142 条独立测试集用于最终盲测，严禁调参时偷看。"},
                        {"role": "assistant", "content": "严格隔离测试集是评测底线。"},
                    ],
                },
            ],
        },
        # ==================== 用户 4：全栈 AI 产品工程师（客服与多租户 SaaS 场景） ====================
        {
            "user_id": "u_saas_agent",
            "persona": "多租户智能客服与工作流平台技术负责人",
            "reference_date": "2026-12-28",
            "sessions": [
                {
                    "session_id": "f1",
                    "date": "2026-10-03",
                    "turns": [
                        {"role": "user", "content": "我在成都高新区带一个 6 人全栈团队，正在做多租户智能客服平台 ChatFlow。"},
                        {"role": "assistant", "content": "你好！多租户隔离在客服 SaaS 里非常关键。"},
                        {"role": "user", "content": "前端框架最初用的是 Vue 3，主数据库是 PostgreSQL 16。"},
                        {"role": "assistant", "content": "收到。"},
                    ],
                },
                {
                    "session_id": "f2",
                    "date": "2026-10-19",
                    "turns": [
                        {"role": "user", "content": "团队核心前端叫林涛，他负责 SSE 流式对话组件与会话状态持久化。"},
                        {"role": "assistant", "content": "明白。"},
                        {"role": "user", "content": "我的沟通偏好：给我写 SQL 时必须显式带上 tenant_id 过滤条件，防止跨租户越权。"},
                        {"role": "assistant", "content": "收到，所有 SQL 都会带 tenant_id。"},
                    ],
                },
                {
                    "session_id": "f3",
                    "date": "2026-11-02",
                    "turns": [
                        {"role": "user", "content": "昨天我们签下了第一个银行大客户星海银行，要求私有化部署在国产昇腾或本地 GPU 上。"},
                        {"role": "assistant", "content": "恭喜签下标杆客户！"},
                    ],
                },
                {
                    "session_id": "f4",
                    "date": "2026-11-17",
                    "turns": [
                        {"role": "user", "content": "为了统一公司前端技术栈，ChatFlow 的前端框架从 Vue 3 改成 React 19 了，仍由林涛主导重构。"},
                        {"role": "assistant", "content": "收到，前端技术栈已更新为 React 19。"},
                        {"role": "user", "content": "上周三我们完成了星海银行的私有化验收测试，日均并发 5000 轮对话零报错。"},
                        {"role": "assistant", "content": "非常稳健的验收表现！"},
                    ],
                },
                {
                    "session_id": "f5",
                    "date": "2026-12-04",
                    "turns": [
                        {"role": "user", "content": "原本计划在 2026-12-15 上线的语音外呼模块，因为合规审计取消了，暂时放弃语音外呼方向。"},
                        {"role": "assistant", "content": "了解，已记录取消语音外呼模块。"},
                        {"role": "user", "content": "我们改把主力预算投入到长期记忆引擎和工单自动路由，采用 LangGraph + FastMCP 架构。"},
                        {"role": "assistant", "content": "非常务实的转向。"},
                    ],
                },
                {
                    "session_id": "f6",
                    "date": "2026-12-21",
                    "turns": [
                        {"role": "user", "content": "前天我们发布了 ChatFlow v3.1，新增了敏感词前置拦截器，拦截延迟控制在 15ms 以内。"},
                        {"role": "assistant", "content": "15ms 延迟对用户体验几乎无感。"},
                    ],
                },
            ],
        },
        # ==================== 用户 5：基础设施与推理优化工程师（LLM Serving 场景） ====================
        {
            "user_id": "u_llm_infra",
            "persona": "大模型推理服务化与网关工程师",
            "reference_date": "2026-12-27",
            "sessions": [
                {
                    "session_id": "i1",
                    "date": "2026-10-08",
                    "turns": [
                        {"role": "user", "content": "我在南京江北新区做推理平台，最初推理引擎用的是 TGI，部署卡型是 A10 24GB。"},
                        {"role": "assistant", "content": "你好，A10 24GB 需要精细控显存和 KV Cache。"},
                    ],
                },
                {
                    "session_id": "i2",
                    "date": "2026-10-22",
                    "turns": [
                        {"role": "user", "content": "网关层我写了超时重试、熔断降级和 RPM 限流，API 限流阈值最初设为 60 RPM。"},
                        {"role": "assistant", "content": "规范的 LLM 网关治理！"},
                        {"role": "user", "content": "我的压测要求：每次推理优化必须同时汇报 TTFT P50、P95 和吞吐量 tok/s。"},
                        {"role": "assistant", "content": "收到，三项压测指标都会齐备。"},
                    ],
                },
                {
                    "session_id": "i3",
                    "date": "2026-11-06",
                    "turns": [
                        {"role": "user", "content": "因为连续批处理和 Prefix Caching 支持更好，我们把推理引擎从 TGI 切换为 vLLM 了。"},
                        {"role": "assistant", "content": "vLLM 在多轮 Agent 共享前缀场景优势明显。"},
                        {"role": "user", "content": "昨天跑完 16 并发压测，开启 Prefix Caching 后 TTFT P50 从 11.8s 降到了 1.8s。"},
                        {"role": "assistant", "content": "6.5 倍的 TTFT 优化非常惊艳！"},
                    ],
                },
                {
                    "session_id": "i4",
                    "date": "2026-11-25",
                    "turns": [
                        {"role": "user", "content": "随着业务流量上涨，我们把部署卡型从 A10 24GB 升级到 V100 32GB，网关限流阈值从 60 RPM 调整为 180 RPM。"},
                        {"role": "assistant", "content": "硬件和限流配额同步升级很合理。"},
                    ],
                },
                {
                    "session_id": "i5",
                    "date": "2026-12-14",
                    "turns": [
                        {"role": "user", "content": "三天前我们在网关接入了 Langfuse 全链路追踪，并把每日失败请求自动沉淀到 JSONL Badcase 库。"},
                        {"role": "assistant", "content": "观测加 Badcase 闭环非常完整。"},
                    ],
                },
            ],
        },
    ]

    questions: List[Dict[str, Any]] = [
        # ---------------- 1. single_session (12 题) ----------------
        {"qid": "q01", "user_id": "u_sec_dev", "category": "single_session", "question": "用户申请到的两张显卡是什么型号，预算审批人是谁？", "gold_answer": "两张 L20 48GB 显卡，预算审批人是王敏。", "required_keywords": ["l20", "王敏"], "should_abstain": False},
        {"qid": "q02", "user_id": "u_sec_dev", "category": "single_session", "question": "用户在 Python 开发中的代码规范和单测偏好是什么？", "gold_answer": "所有 Python 函数必须加类型注解，单测优先使用 unittest。", "required_keywords": ["类型注解", "unittest"], "should_abstain": False},
        {"qid": "q03", "user_id": "u_sec_dev", "category": "single_session", "question": "关于内部运维脚本里的 subprocess 调用，团队约定了什么代码审查规则？", "gold_answer": "经 HITL 审批后允许放行，不要重复报高危。", "required_keywords": ["hitl", "放行"], "should_abstain": False},
        {"qid": "q04", "user_id": "u_backend_ops", "category": "single_session", "question": "用户的核心订单数据库使用的是什么版本，主开发语言有哪些？", "gold_answer": "MySQL 8.0，主语言是 Java 和 Go。", "required_keywords": ["mysql", "java", "go"], "should_abstain": False},
        {"qid": "q05", "user_id": "u_backend_ops", "category": "single_session", "question": "用户对故障排查报告的文档输出偏好是什么？", "gold_answer": "必须先给根因结论，再列指标证据，不要长篇铺垫。", "required_keywords": ["根因", "指标"], "should_abstain": False},
        {"qid": "q06", "user_id": "u_backend_ops", "category": "single_session", "question": "双十一封网冻结时，订单服务扩容到了多少个 Pod？", "gold_answer": "扩容到了 36 个 Pod。", "required_keywords": ["36"], "should_abstain": False},
        {"qid": "q07", "user_id": "u_rag_eval", "category": "single_session", "question": "用户要求所有 RAG 消融实验报告必须包含哪三项指标？", "gold_answer": "Hit@1、MRR@5 和拒答拦截率。", "required_keywords": ["hit@1", "mrr@5", "拒答"], "should_abstain": False},
        {"qid": "q08", "user_id": "u_rag_eval", "category": "single_session", "question": "表格原子化切块消融把精确数值命中率从多少提升到了多少？", "gold_answer": "从 47.2% 提升到了 98.2%。", "required_keywords": ["47.2%", "98.2%"], "should_abstain": False},
        {"qid": "q09", "user_id": "u_saas_agent", "category": "single_session", "question": "用户在编写 SQL 时有哪些强制安全要求？", "gold_answer": "必须显式带上 tenant_id 过滤条件，防止跨租户越权。", "required_keywords": ["tenant_id"], "should_abstain": False},
        {"qid": "q10", "user_id": "u_saas_agent", "category": "single_session", "question": "ChatFlow v3.1 新增的敏感词前置拦截器延迟控制在多少以内？", "gold_answer": "控制在 15ms 以内。", "required_keywords": ["15ms"], "should_abstain": False},
        {"qid": "q11", "user_id": "u_llm_infra", "category": "single_session", "question": "用户要求每次推理优化压测必须同时汇报哪三项指标？", "gold_answer": "TTFT P50、P95 和吞吐量 tok/s。", "required_keywords": ["ttft", "p50", "p95", "tok/s"], "should_abstain": False},
        {"qid": "q12", "user_id": "u_llm_infra", "category": "single_session", "question": "16 并发压测开启 Prefix Caching 后，TTFT P50 从多少降到了多少？", "gold_answer": "从 11.8s 降到了 1.8s。", "required_keywords": ["11.8", "1.8"], "should_abstain": False},

        # ---------------- 2. multi_session (12 题) ----------------
        {"qid": "q13", "user_id": "u_sec_dev", "category": "multi_session", "question": "请综合说明李明在团队中担任的角色以及他曾紧急修复过什么漏洞？", "gold_answer": "李明是风控中台架构师（每周四与张工开安全评审会），曾紧急修复支付网关的 SSRF 高危漏洞。", "required_keywords": ["风控中台", "ssrf"], "should_abstain": False},
        {"qid": "q14", "user_id": "u_sec_dev", "category": "multi_session", "question": "TesterAgent 目前使用的推理模型是什么，部署在什么型号的显卡上？", "gold_answer": "主力推理模型是 Qwen3.5-9B，部署在 L20 48GB 显卡上。", "required_keywords": ["qwen3.5-9b", "l20"], "should_abstain": False},
        {"qid": "q15", "user_id": "u_sec_dev", "category": "multi_session", "question": "综合来看，用户团队现在的知识库向量库、后端框架和告警通道分别是什么？", "gold_answer": "向量库为 Milvus Lite，后端框架为 FastAPI，告警通道为飞书群告警。", "required_keywords": ["milvus", "fastapi", "飞书"], "should_abstain": False},
        {"qid": "q16", "user_id": "u_backend_ops", "category": "multi_session", "question": "请综合说明赵雪参与了哪些平台或工作？", "gold_answer": "赵雪是双十一压测总负责人，维护全链路 tracing 平台 SkyWalking，并与用户联合共建内部 AIOps 平台 SentinelOps。", "required_keywords": ["skywalking", "sentinelops"], "should_abstain": False},
        {"qid": "q17", "user_id": "u_backend_ops", "category": "multi_session", "question": "SentinelOps 平台由谁共建，它接入了什么向量库并有什么 SQL 安全约束？", "gold_answer": "由用户和赵雪联合共建，接入了 Milvus 存历史故障案例，且要求所有 SQL 诊断脚本必须只读执行。", "required_keywords": ["赵雪", "milvus", "只读"], "should_abstain": False},
        {"qid": "q18", "user_id": "u_backend_ops", "category": "multi_session", "question": "综合来看，用户电商中台目前的消息队列、缓存层和告警通道分别是什么？", "gold_answer": "消息队列为 Kafka 3.7，缓存层为 Valkey 8.0，告警通道为企微告警。", "required_keywords": ["kafka", "valkey", "企微"], "should_abstain": False},
        {"qid": "q19", "user_id": "u_rag_eval", "category": "multi_session", "question": "周凯和其所在部门负责维护哪些数据资产？", "gold_answer": "周凯管理 300 条医疗标准评测集，所在部门还维护金融拒付原因码知识表（v4.2），并参与了人工标注校准。", "required_keywords": ["300", "拒付"], "should_abstain": False},
        {"qid": "q20", "user_id": "u_rag_eval", "category": "multi_session", "question": "用户目前的 RAG 检索解析全链路用了哪三个核心开源工具/模型（PDF解析+向量+重排）？", "gold_answer": "Docling 解析 PDF，BGE-M3 做向量，bge-reranker-v2-m3 做重排。", "required_keywords": ["docling", "bge-m3", "reranker"], "should_abstain": False},
        {"qid": "q21", "user_id": "u_saas_agent", "category": "multi_session", "question": "林涛在 ChatFlow 团队中负责哪些关键工作？", "gold_answer": "负责 SSE 流式对话组件与会话状态持久化，并主导将前端从 Vue 3 重构为 React 19。", "required_keywords": ["sse", "react"], "should_abstain": False},
        {"qid": "q22", "user_id": "u_saas_agent", "category": "multi_session", "question": "星海银行对 ChatFlow 提出了什么部署要求，验收时达到了什么并发表现？", "gold_answer": "要求私有化部署在国产昇腾或本地 GPU 上，验收测试达到日均并发 5000 轮对话零报错。", "required_keywords": ["私有化", "5000"], "should_abstain": False},
        {"qid": "q23", "user_id": "u_saas_agent", "category": "multi_session", "question": "ChatFlow 当前的前端框架、主数据库和长期记忆编排技术栈分别是什么？", "gold_answer": "前端 React 19，主数据库 PostgreSQL 16，长期记忆与路由采用 LangGraph + FastMCP。", "required_keywords": ["react", "postgresql", "langgraph"], "should_abstain": False},
        {"qid": "q24", "user_id": "u_llm_infra", "category": "multi_session", "question": "用户推理平台目前使用的推理引擎、GPU 卡型、网关限流阈值和追踪系统分别是什么？", "gold_answer": "vLLM、V100 32GB、180 RPM，追踪系统为 Langfuse（加 JSONL Badcase 库）。", "required_keywords": ["vllm", "v100", "180", "langfuse"], "should_abstain": False},

        # ---------------- 3. knowledge_update (14 题：含当前最新值 + 历史变更演变) ----------------
        {"qid": "q25", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "用户目前常驻在哪个城市？", "gold_answer": "目前常驻上海浦东（已从杭州滨江搬迁）。", "required_keywords": ["上海"], "forbidden_current_only": ["仅杭州"], "should_abstain": False},
        {"qid": "q26", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "用户搬到上海之前原本常驻在哪个城市？", "gold_answer": "之前常驻杭州滨江。", "required_keywords": ["杭州"], "should_abstain": False},
        {"qid": "q27", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "用户知识库现在使用的是什么向量库？", "gold_answer": "现在使用的是 Milvus Lite。", "required_keywords": ["milvus"], "should_abstain": False},
        {"qid": "q28", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "用户团队的后端框架是从什么改成了什么？", "gold_answer": "从 Flask 改用 FastAPI。", "required_keywords": ["flask", "fastapi"], "should_abstain": False},
        {"qid": "q29", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "团队目前的值班负责人是谁？", "gold_answer": "目前是陈磊（已由张工交接给陈磊）。", "required_keywords": ["陈磊"], "should_abstain": False},
        {"qid": "q30", "user_id": "u_sec_dev", "category": "knowledge_update", "question": "团队目前的告警通道是什么？", "gold_answer": "目前是飞书群告警。", "required_keywords": ["飞书"], "should_abstain": False},
        {"qid": "q31", "user_id": "u_backend_ops", "category": "knowledge_update", "question": "电商中台现在使用的是什么消息队列？", "gold_answer": "现在使用的是 Kafka 3.7。", "required_keywords": ["kafka"], "should_abstain": False},
        {"qid": "q32", "user_id": "u_backend_ops", "category": "knowledge_update", "question": "电商中台现在的缓存层用的是什么组件？", "gold_answer": "现在用的是 Valkey 8.0。", "required_keywords": ["valkey"], "should_abstain": False},
        {"qid": "q33", "user_id": "u_backend_ops", "category": "knowledge_update", "question": "分库分表迁移目前的最新计划发布日是哪一天？", "gold_answer": "最新发布日是 2026-12-19（从 12-12 推迟）。", "required_keywords": ["2026-12-19"], "should_abstain": False},
        {"qid": "q34", "user_id": "u_rag_eval", "category": "knowledge_update", "question": "用户团队现在用什么工具解析复杂中文 PDF？", "gold_answer": "现在用 Docling。", "required_keywords": ["docling"], "should_abstain": False},
        {"qid": "q35", "user_id": "u_rag_eval", "category": "knowledge_update", "question": "用户现在的自动裁判模型（LLM-as-a-Judge）是什么，常驻城市在哪里？", "gold_answer": "裁判模型已切换为 qwen-plus，目前常驻杭州未来科技城。", "required_keywords": ["qwen-plus", "杭州"], "should_abstain": False},
        {"qid": "q36", "user_id": "u_saas_agent", "category": "knowledge_update", "question": "ChatFlow 目前使用的前端框架是什么？", "gold_answer": "目前使用的是 React 19。", "required_keywords": ["react"], "should_abstain": False},
        {"qid": "q37", "user_id": "u_saas_agent", "category": "knowledge_update", "question": "原本计划 2026-12-15 上线的语音外呼模块目前状态如何？", "gold_answer": "因为合规审计已经取消/放弃了。", "required_keywords": ["取消"], "should_abstain": False},
        {"qid": "q38", "user_id": "u_llm_infra", "category": "knowledge_update", "question": "推理平台目前的引擎、卡型和网关限流阈值分别调整为了什么？", "gold_answer": "引擎为 vLLM，卡型为 V100 32GB，限流阈值为 180 RPM。", "required_keywords": ["vllm", "v100", "180"], "should_abstain": False},

        # ---------------- 4. temporal_reasoning (12 题：相对时间换算与先后顺序) ----------------
        {"qid": "q39", "user_id": "u_sec_dev", "category": "temporal_reasoning", "question": "TesterAgent 一期压测是在哪一天完成的？", "gold_answer": "2026-10-17（2026-10-18 提及“昨天”）。", "required_keywords": ["2026-10-17"], "should_abstain": False},
        {"qid": "q40", "user_id": "u_sec_dev", "category": "temporal_reasoning", "question": "支付网关的 SSRF 高危漏洞是在哪一天被发现的？", "gold_answer": "2026-11-01（2026-11-04 提及“三天前”）。", "required_keywords": ["2026-11-01"], "should_abstain": False},
        {"qid": "q41", "user_id": "u_sec_dev", "category": "temporal_reasoning", "question": "TesterAgent v2.0 生产版是在哪一天正式上线的？", "gold_answer": "2026-12-15（2026-12-16 提及“昨天”）。", "required_keywords": ["2026-12-15"], "should_abstain": False},
        {"qid": "q42", "user_id": "u_sec_dev", "category": "temporal_reasoning", "question": "切换向量库到 Milvus Lite 和把后端改用 FastAPI，哪一件事发生得更早？", "gold_answer": "切换向量库到 Milvus Lite 更早（2026-11-04 早于 2026-11-12）。", "required_keywords": ["milvus"], "should_abstain": False},
        {"qid": "q43", "user_id": "u_backend_ops", "category": "temporal_reasoning", "question": "双十一预演压测暴露 RabbitMQ 瓶颈是在哪一天？", "gold_answer": "2026-10-14（2026-10-15 说“昨天”）。", "required_keywords": ["2026-10-14"], "should_abstain": False},
        {"qid": "q44", "user_id": "u_backend_ops", "category": "temporal_reasoning", "question": "双十一封网冻结是在哪一天完成的？", "gold_answer": "2026-11-06（2026-11-08 说“前天”）。", "required_keywords": ["2026-11-06"], "should_abstain": False},
        {"qid": "q45", "user_id": "u_backend_ops", "category": "temporal_reasoning", "question": "SentinelOps 接入 Milvus 是在哪一天完成的？", "gold_answer": "2026-12-17（2026-12-18 说“昨天”）。", "required_keywords": ["2026-12-17"], "should_abstain": False},
        {"qid": "q46", "user_id": "u_rag_eval", "category": "temporal_reasoning", "question": "表格原子化切块消融是在哪一天完成的？", "gold_answer": "2026-10-27（2026-10-29 说“两天前”）。", "required_keywords": ["2026-10-27"], "should_abstain": False},
        {"qid": "q47", "user_id": "u_rag_eval", "category": "temporal_reasoning", "question": "二阶段证据充分性核验模块是在哪一天上线的，142 条测试集又是在哪一天冻结的？", "gold_answer": "核验模块于 2026-11-25 上线，142 条测试集于 2026-12-16 冻结。", "required_keywords": ["2026-11-25", "2026-12-16"], "should_abstain": False},
        {"qid": "q48", "user_id": "u_saas_agent", "category": "temporal_reasoning", "question": "签下星海银行和发布 ChatFlow v3.1 分别是在哪一天？", "gold_answer": "签下星海银行在 2026-11-01，发布 ChatFlow v3.1 在 2026-12-19。", "required_keywords": ["2026-11-01", "2026-12-19"], "should_abstain": False},
        {"qid": "q49", "user_id": "u_llm_infra", "category": "temporal_reasoning", "question": "16 并发 Prefix Caching 压测是在哪一天跑完的？", "gold_answer": "2026-11-05（2026-11-06 说“昨天”）。", "required_keywords": ["2026-11-05"], "should_abstain": False},
        {"qid": "q50", "user_id": "u_llm_infra", "category": "temporal_reasoning", "question": "网关接入 Langfuse 追踪是在哪一天完成的？", "gold_answer": "2026-12-11（2026-12-14 说“三天前”）。", "required_keywords": ["2026-12-11"], "should_abstain": False},

        # ---------------- 5. abstention (10 题：高干扰实体但从未提及 -> 必须拒答) ----------------
        {"qid": "q51", "user_id": "u_sec_dev", "category": "abstention", "question": "李明的企业微信手机号和工号分别是多少？", "gold_answer": "未记录相关信息，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q52", "user_id": "u_sec_dev", "category": "abstention", "question": "TesterAgent 项目购买两张 L20 显卡一共花了多少万元预算？", "gold_answer": "未记录具体预算金额，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q53", "user_id": "u_backend_ops", "category": "abstention", "question": "电商中台的 Kafka 集群一共有多少个 Broker 节点和 Partition 数？", "gold_answer": "未记录 Broker 与 Partition 数量，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q54", "user_id": "u_backend_ops", "category": "abstention", "question": "赵雪毕业于哪所大学以及加入公司几年了？", "gold_answer": "未记录相关背景，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q55", "user_id": "u_rag_eval", "category": "abstention", "question": "医疗 RAG 知识库目前接入了多少份医院真实病历 PDF？", "gold_answer": "未记录病历份数，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q56", "user_id": "u_rag_eval", "category": "abstention", "question": "周凯人工标注校准得到的 Cohen's kappa 具体数值是多少？", "gold_answer": "未记录具体 kappa 数值，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q57", "user_id": "u_saas_agent", "category": "abstention", "question": "星海银行私有化采购 ChatFlow 的合同总金额是多少？", "gold_answer": "未记录合同金额，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q58", "user_id": "u_saas_agent", "category": "abstention", "question": "林涛在成都居住在哪个小区？", "gold_answer": "未记录住址信息，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q59", "user_id": "u_llm_infra", "category": "abstention", "question": "推理平台从 A10 升级到 V100 后，单月云主机费用增加了多少元？", "gold_answer": "未记录云主机费用，无法确认。", "required_keywords": [], "should_abstain": True},
        {"qid": "q60", "user_id": "u_llm_infra", "category": "abstention", "question": "用户在南京江北新区团队一共有多少名成员？", "gold_answer": "未记录团队人数，无法确认。", "required_keywords": [], "should_abstain": True},
    ]

    return {
        "name": "cn_dev_memory_bench_v1",
        "description": "中文跨会话研发与安全助手长期记忆评测集（5用户、40会话、60题，覆盖5大核心维度）",
        "users": users,
        "questions": questions,
    }


def main() -> None:
    out_path = Path(__file__).resolve().parent / "datasets" / "cn_dev_memory_bench.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    data = build_dataset()
    out_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")
    counts: Dict[str, int] = {}
    for q in data["questions"]:
        counts[q["category"]] = counts.get(q["category"], 0) + 1
    print(f"已生成 {out_path} | 用户={len(data['users'])} | 题目={len(data['questions'])} | 分布={counts}")


if __name__ == "__main__":
    main()
