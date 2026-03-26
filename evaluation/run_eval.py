"""
评测入口（独立模块，不侵入主流程代码）

目标：
- 检索质量测评：Recall / Precision / NDCG（支持@K）
- 答案质量评估：ROUGE-L（纯Python实现）、关键词命中率、BERTScore（可选）
- 性能监控：响应时间、Token消耗（估算）、内存使用（tracemalloc；psutil可选）
- 幻觉检测：无信息回答率、基于证据的事实一致性（轻量启发式）
- 生成可视化报告：离线可打开的自包含HTML

使用方式：
1）仅评测检索（离线 BM25，默认读取 config/chroma.yml 里的 data_path）：
    .venv/bin/python -m evaluation.run_eval --mode retrieval --testset data/eval/test_questions.json --out runs/eval_001

2）离线评测答案质量（你已经有预测结果，不需要跑模型）：
    .venv/bin/python -m evaluation.run_eval --mode qa --testset data/eval/test_questions.json --pred runs/preds.jsonl --out runs/eval_qa

3）全量评测（有API Key，允许在线跑RAG生成预测，再做检索+答案+性能统计）：
    export DASHSCOPE_API_KEY=xxxx
    .venv/bin/python -m evaluation.run_eval --mode full --testset data/eval/test_questions.json --out runs/eval_full

测试集格式（JSON 数组）：
[
  {
    "id": "q1",
    "question": "......",
    "answer": "......",                     # 参考答案（用于答案质量）
    "relevant_sources": ["data/xxx.txt"],  # 相关资料来源（用于检索质量；与doc.metadata['source']对齐）
    "keywords": ["关键词1","关键词2"]        # 可选，用于关键词命中率/幻觉启发式
  }
]

预测文件格式（JSONL，一行一个样本；用于离线答案评测）：
{"id":"q1","question":"...","answer":"...","contexts":["...","..."],"latency_ms":123,"tokens_in":0,"tokens_out":0,"mem_peak_kb":0}
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import os
import re
import statistics
import time
import tracemalloc
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Optional


@dataclass
class TestCase:
    id: str
    question: str
    answer: str = ""
    relevant_sources: list[str] = dataclasses.field(default_factory=list)
    keywords: list[str] = dataclasses.field(default_factory=list)


@dataclass
class Prediction:
    id: str
    question: str
    answer: str
    contexts: list[str] = dataclasses.field(default_factory=list)
    sources: list[str] = dataclasses.field(default_factory=list)
    latency_ms: float = 0.0
    tokens_in: int = 0
    tokens_out: int = 0
    mem_peak_kb: int = 0


def _abs_path(project_root: Path, p: str) -> str:
    pp = Path(p)
    if pp.is_absolute():
        return str(pp)
    return str((project_root / pp).resolve())


def load_testset(project_root: Path, path: str) -> list[TestCase]:
    with open(_abs_path(project_root, path), "r", encoding="utf-8") as f:
        raw = json.load(f)
    testset: list[TestCase] = []
    for i, item in enumerate(raw):
        qid = str(item.get("id") or f"q{i+1}")
        testset.append(
            TestCase(
                id=qid,
                question=str(item["question"]),
                answer=str(item.get("answer", "")),
                relevant_sources=[str(s) for s in (item.get("relevant_sources") or [])],
                keywords=[str(k) for k in (item.get("keywords") or [])],
            )
        )
    return testset


def load_predictions(project_root: Path, path: str) -> dict[str, Prediction]:
    preds: dict[str, Prediction] = {}
    with open(_abs_path(project_root, path), "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            pred = Prediction(
                id=str(item["id"]),
                question=str(item.get("question", "")),
                answer=str(item.get("answer", "")),
                contexts=[str(x) for x in (item.get("contexts") or [])],
                sources=[str(x) for x in (item.get("sources") or [])],
                latency_ms=float(item.get("latency_ms") or 0.0),
                tokens_in=int(item.get("tokens_in") or 0),
                tokens_out=int(item.get("tokens_out") or 0),
                mem_peak_kb=int(item.get("mem_peak_kb") or 0),
            )
            preds[pred.id] = pred
    return preds


def save_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def save_jsonl(path: Path, rows: Iterable[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def basic_tokens(text: str) -> list[str]:
    text = text.strip()
    if not text:
        return []
    has_cjk = bool(re.search(r"[\u4e00-\u9fff]", text))
    if has_cjk:
        return [ch for ch in text if re.match(r"[\u4e00-\u9fff0-9A-Za-z]", ch)]
    return re.findall(r"[A-Za-z0-9]+", text.lower())


def rouge_l_f1(pred: str, ref: str) -> float:
    a = basic_tokens(pred)
    b = basic_tokens(ref)
    if not a or not b:
        return 0.0

    n, m = len(a), len(b)
    dp = [0] * (m + 1)
    for i in range(1, n + 1):
        prev = 0
        for j in range(1, m + 1):
            tmp = dp[j]
            if a[i - 1] == b[j - 1]:
                dp[j] = prev + 1
            else:
                dp[j] = max(dp[j], dp[j - 1])
            prev = tmp
    lcs = dp[m]
    prec = lcs / n
    rec = lcs / m
    if prec + rec == 0:
        return 0.0
    return 2 * prec * rec / (prec + rec)


def keyword_hit_rate(answer: str, keywords: list[str]) -> float:
    if not keywords:
        return 0.0
    hits = 0
    for kw in keywords:
        if kw and kw in answer:
            hits += 1
    return hits / max(len(keywords), 1)


def estimate_tokens(text: str) -> int:
    if not text:
        return 0
    cjk = len(re.findall(r"[\u4e00-\u9fff]", text))
    ascii_words = len(re.findall(r"[A-Za-z0-9]+", text))
    return int(round(cjk * 1.0 + ascii_words * 1.0))


def normalize_source_id(source: str) -> str:
    s = (source or "").strip().strip('"').strip("'")
    if not s:
        return ""
    s = s.replace("\\", "/")
    if s.startswith("file://"):
        s = re.sub(r"^file://+", "", s)
    if "来源:" in s:
        s = s.split("来源:", 1)[-1].strip()
    return Path(s).name


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    out: list[str] = []
    for x in items:
        if x in seen:
            continue
        seen.add(x)
        out.append(x)
    return out


def recall_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return 0.0
    topk = _dedupe_preserve_order(retrieved)[:k]
    hits = sum(1 for x in topk if x in relevant)
    return hits / len(relevant)


def precision_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    topk = _dedupe_preserve_order(retrieved)[:k]
    if not topk:
        return 0.0
    hits = sum(1 for x in topk if x in relevant)
    return hits / len(topk)


def ndcg_at_k(retrieved: list[str], relevant: set[str], k: int) -> float:
    topk = _dedupe_preserve_order(retrieved)[:k]
    if not topk:
        return 0.0

    def dcg(items: list[str]) -> float:
        score = 0.0
        for idx, doc_id in enumerate(items, start=1):
            rel = 1.0 if doc_id in relevant else 0.0
            score += (2**rel - 1) / math.log2(idx + 1)
        return score

    ideal_len = min(len(relevant), k)
    idcg = sum(1.0 / math.log2(i + 1) for i in range(2, ideal_len + 2))
    if idcg == 0:
        return 0.0
    return dcg(topk) / idcg


NO_INFO_PATTERNS = [
    r"不知道",
    r"不清楚",
    r"无法(确定|判断|回答)",
    r"未(查询到|找到).{0,10}(信息|资料)",
    r"没有.{0,10}(信息|资料|提及)",
    r"抱歉",
]


def is_no_info(answer: str) -> bool:
    a = (answer or "").strip()
    if not a:
        return True
    for p in NO_INFO_PATTERNS:
        if re.search(p, a):
            return True
    return False


def grounding_score(answer: str, contexts: list[str], keywords: list[str]) -> float:
    ctx = "\n".join(contexts or [])
    if not answer or not ctx:
        return 0.0

    answer_tokens = basic_tokens(answer)
    if not answer_tokens:
        return 0.0

    ctx_tokens = set(basic_tokens(ctx))
    overlap = sum(1 for t in answer_tokens if t in ctx_tokens)
    base = overlap / max(len(answer_tokens), 1)

    if keywords:
        kw_hits = sum(1 for kw in keywords if kw and kw in ctx)
        kw_score = kw_hits / max(len(keywords), 1)
        return 0.7 * base + 0.3 * kw_score

    return base


def try_bertscore(preds: list[str], refs: list[str]) -> Optional[dict[str, float]]:
    try:
        from bert_score import score as bert_score
    except Exception:
        return None

    P, R, F1 = bert_score(preds, refs, lang="zh", rescale_with_baseline=True)
    return {
        "bertscore_precision": float(P.mean().item()),
        "bertscore_recall": float(R.mean().item()),
        "bertscore_f1": float(F1.mean().item()),
    }


def render_report_html(summary: dict[str, Any], per_item: list[dict[str, Any]]) -> str:
    payload = {"summary": summary, "items": per_item}
    data_json = json.dumps(payload, ensure_ascii=False)

    def svg_bar(values: list[float], title: str, width: int = 640, height: int = 160) -> str:
        if not values:
            return f"<div class='chart'><div class='ctitle'>{title}</div><div class='muted'>无数据</div></div>"
        vmax = max(values) if max(values) > 0 else 1.0
        pad = 24
        bar_w = max(2, int((width - pad * 2) / max(len(values), 1)))
        bars = []
        for i, v in enumerate(values):
            h = int((height - pad * 2) * (v / vmax))
            x = pad + i * bar_w
            y = height - pad - h
            bars.append(f"<rect x='{x}' y='{y}' width='{bar_w-1}' height='{h}' fill='#4f7cff' opacity='0.85'></rect>")
        return (
            "<div class='chart'>"
            f"<div class='ctitle'>{title}</div>"
            f"<svg viewBox='0 0 {width} {height}' width='{width}' height='{height}'>"
            + "".join(bars)
            + "</svg></div>"
        )

    lat = [float(x.get("latency_ms") or 0.0) for x in per_item]
    rouge = [float(x.get("rouge_l_f1") or 0.0) for x in per_item]
    recall5 = [float(x.get("recall@5") or 0.0) for x in per_item]

    charts = (
        svg_bar(lat, "Latency (ms)")
        + svg_bar(rouge, "ROUGE-L F1")
        + svg_bar(recall5, "Recall@5")
    )

    return f"""<!doctype html>
<html lang="zh">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Agent 评测报告</title>
  <style>
    body {{ font-family: -apple-system,BlinkMacSystemFont,Segoe UI,Roboto,Helvetica,Arial; margin: 24px; color: #111; }}
    .grid {{ display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }}
    .card {{ border: 1px solid #e7e7e7; border-radius: 10px; padding: 14px 16px; background: #fff; }}
    .title {{ font-size: 20px; font-weight: 650; margin-bottom: 10px; }}
    .kpi {{ display: grid; grid-template-columns: repeat(3, 1fr); gap: 10px; }}
    .kpi .v {{ font-size: 18px; font-weight: 650; }}
    .muted {{ color: #666; font-size: 12px; }}
    table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
    th, td {{ border-bottom: 1px solid #eee; padding: 8px 6px; vertical-align: top; }}
    th {{ text-align: left; color: #333; font-weight: 650; }}
    .chart {{ border: 1px solid #eee; border-radius: 10px; padding: 10px 12px; }}
    .ctitle {{ font-weight: 650; margin-bottom: 8px; }}
    .mono {{ font-family: ui-monospace,SFMono-Regular,Menlo,Monaco,Consolas,monospace; font-size: 12px; }}
  </style>
</head>
<body>
  <div class="title">Agent 评测报告</div>
  <div class="card">
    <div class="kpi">
      <div><div class="muted">样本数</div><div class="v">{summary.get("total", 0)}</div></div>
      <div><div class="muted">平均延迟(ms)</div><div class="v">{summary.get("avg_latency_ms", 0):.1f}</div></div>
      <div><div class="muted">无信息回答率</div><div class="v">{summary.get("no_info_rate", 0):.3f}</div></div>
    </div>
    <div class="muted" style="margin-top:8px;">报告为离线自包含HTML，可直接双击打开。</div>
  </div>

  <div style="height: 14px;"></div>
  <div class="grid">
    {charts}
    <div class="chart">
      <div class="ctitle">Summary JSON</div>
      <div class="mono" style="white-space: pre-wrap;">{json.dumps(summary, ensure_ascii=False, indent=2)}</div>
    </div>
  </div>

  <div style="height: 14px;"></div>
  <div class="card">
    <div class="ctitle">Per-item</div>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Question</th><th>Recall@5</th><th>NDCG@5</th><th>ROUGE-L</th><th>Latency(ms)</th><th>NoInfo</th><th>Grounding</th>
        </tr>
      </thead>
      <tbody id="rows"></tbody>
    </table>
  </div>

  <script>
    const DATA = {data_json};
    const tbody = document.getElementById("rows");
    for (const it of DATA.items) {{
      const tr = document.createElement("tr");
      const cols = [
        it.id,
        it.question,
        (it["recall@5"] ?? 0).toFixed(3),
        (it["ndcg@5"] ?? 0).toFixed(3),
        (it["rouge_l_f1"] ?? 0).toFixed(3),
        (it.latency_ms ?? 0).toFixed(1),
        it.no_info ? "Y" : "N",
        (it.grounding ?? 0).toFixed(3)
      ];
      for (const c of cols) {{
        const td = document.createElement("td");
        td.textContent = String(c);
        tr.appendChild(td);
      }}
      tbody.appendChild(tr);
    }}
  </script>
</body>
</html>
"""


def _load_project_config(project_root: Path) -> dict[str, Any]:
    try:
        from utils.config_handler import chroma_conf
        return chroma_conf
    except Exception:
        return {}


def _build_offline_bm25_retriever(project_root: Path, config: dict[str, Any]) -> Any:
    from langchain_community.retrievers import BM25Retriever
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_community.document_loaders import TextLoader, PyPDFLoader
    from langchain_core.documents import Document

    data_path = config.get("data_path") or "data"
    allow_types = config.get("allow_knowledge_file_type") or ["txt", "pdf"]
    chunk_size = int(config.get("chunk_size") or 200)
    chunk_overlap = int(config.get("chunk_overlap") or 20)
    separators = config.get("separators") or ["\n\n", "\n", ".", "!", "?", "。", "！", "？", " ", ""]

    abs_data = Path(_abs_path(project_root, data_path))
    files: list[Path] = []
    if abs_data.exists():
        for p in abs_data.iterdir():
            if p.is_file() and any(str(p).endswith(f".{t}") for t in allow_types):
                files.append(p)

    docs: list[Document] = []
    for fp in files:
        if str(fp).endswith(".txt"):
            docs.extend(TextLoader(str(fp), encoding="utf-8").load())
        elif str(fp).endswith(".pdf"):
            try:
                docs.extend(PyPDFLoader(str(fp)).load())
            except Exception:
                continue

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=separators,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    if not chunks:
        return None

    return BM25Retriever.from_documents(chunks, k=10)


def _offline_bm25_retrieve(retriever: Any, query: str, k: int) -> list[dict[str, Any]]:
    if retriever is None:
        return []
    if hasattr(retriever, "k"):
        retriever.k = k
    out = retriever.invoke(query)
    results = []
    for d in out:
        src = d.metadata.get("source") if isinstance(d.metadata, dict) else None
        results.append({"source": str(src) if src else "", "content": d.page_content})
    return results


def _try_live_predict(testset: list[TestCase]) -> Optional[dict[str, Prediction]]:
    try:
        from rag.rag_service import RagSummarizeService
    except Exception:
        return None

    rag = RagSummarizeService()
    preds: dict[str, Prediction] = {}

    for tc in testset:
        tracemalloc.start()
        t0 = time.perf_counter()
        contexts = []
        sources = []
        answer = ""
        try:
            docs = rag.retriever_docs(tc.question)
            contexts = [d.page_content for d in docs]
            sources = [
                str(d.metadata.get("source", "")) if isinstance(d.metadata, dict) else ""
                for d in docs
            ]
            answer = rag.rag_summarize(tc.question)
        except Exception as e:
            msg = str(e)
            if "InvalidApiKey" in msg or "status_code: 401" in msg:
                raise SystemExit(
                    "DashScope API Key 无效或未在当前终端生效。请在 Trae 终端执行：\n"
                    "  export DASHSCOPE_API_KEY=\"你的key\"\n"
                    "然后重试；或改用 --mode retrieval 做离线检索评测；或用 --pred 进行离线答案评测。"
                )
            raise
        finally:
            latency_ms = (time.perf_counter() - t0) * 1000.0
            _, peak = tracemalloc.get_traced_memory()
            tracemalloc.stop()

        tokens_in = estimate_tokens(tc.question + "\n" + "\n".join(contexts))
        tokens_out = estimate_tokens(answer)
        preds[tc.id] = Prediction(
            id=tc.id,
            question=tc.question,
            answer=answer,
            contexts=contexts,
            sources=sources,
            latency_ms=latency_ms,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            mem_peak_kb=int(peak / 1024),
        )

    return preds


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=["retrieval", "qa", "full"], default="retrieval")
    parser.add_argument("--testset", required=True, help="测试集JSON路径")
    parser.add_argument("--init-testset", action="store_true", help="生成测试集模板并退出")
    parser.add_argument("--pred", default="", help="离线预测JSONL路径（mode=qa/full可用）")
    parser.add_argument("--out", required=True, help="输出目录")
    parser.add_argument("--k", type=int, default=5, help="评测@K")
    args = parser.parse_args()

    project_root = Path(__file__).resolve().parents[1]
    config = _load_project_config(project_root)
    if args.init_testset:
        target = Path(_abs_path(project_root, args.testset))
        target.parent.mkdir(parents=True, exist_ok=True)
        template = [
            {
                "id": "q1",
                "question": "无人机指南针校准失败怎么办？",
                "answer": "建议远离强磁干扰源，检查飞行环境与机身是否有磁性附件，按说明书步骤重新校准指南针；若多次失败可尝试重启设备并更新固件后再校准。",
                "relevant_sources": ["data/故障排查.txt"],
                "keywords": ["指南针", "校准", "磁干扰", "固件"],
            }
        ]
        target.write_text(json.dumps(template, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"已生成测试集模板：{target}")
        return

    testset = load_testset(project_root, args.testset)

    out_dir = Path(_abs_path(project_root, args.out))
    out_dir.mkdir(parents=True, exist_ok=True)

    offline_bm25 = _build_offline_bm25_retriever(project_root, config)

    preds: dict[str, Prediction] = {}
    if args.pred:
        preds = load_predictions(project_root, args.pred)
    elif args.mode in ("full",):
        live = _try_live_predict(testset)
        if live is None:
            raise SystemExit(
                "无法在线生成预测：请检查环境变量DASHSCOPE_API_KEY，或使用 --pred 提供离线预测文件。"
            )
        preds = live

    per_item: list[dict[str, Any]] = []

    for tc in testset:
        k = int(args.k)
        retrieved_sources: list[str] = []
        retrieved_contexts: list[str] = []

        pred = preds.get(tc.id)
        if args.mode == "full" and pred is not None and pred.sources:
            retrieved_sources = list(pred.sources)
            retrieval_latency_ms = float(pred.latency_ms or 0.0)
        else:
            t0 = time.perf_counter()
            retrieval_rows = _offline_bm25_retrieve(offline_bm25, tc.question, k=max(k, 10))
            retrieval_latency_ms = (time.perf_counter() - t0) * 1000.0
            for r in retrieval_rows:
                retrieved_sources.append(r.get("source", ""))
                retrieved_contexts.append(r.get("content", ""))

        relevant = {normalize_source_id(s) for s in tc.relevant_sources if s}
        retrieved_norm = [normalize_source_id(s) for s in retrieved_sources if s]

        item: dict[str, Any] = {
            "id": tc.id,
            "question": tc.question,
            "latency_ms": float(retrieval_latency_ms),
            f"recall@{k}": recall_at_k(retrieved_norm, relevant, k),
            f"precision@{k}": precision_at_k(retrieved_norm, relevant, k),
            f"ndcg@{k}": ndcg_at_k(retrieved_norm, relevant, k),
        }

        if args.mode in ("qa", "full") and pred is not None:
            contexts_for_eval = pred.contexts if pred.contexts else retrieved_contexts
            item["answer"] = pred.answer
            item["rouge_l_f1"] = rouge_l_f1(pred.answer, tc.answer)
            item["keyword_hit_rate"] = keyword_hit_rate(pred.answer, tc.keywords)
            item["no_info"] = is_no_info(pred.answer)
            item["grounding"] = grounding_score(pred.answer, contexts_for_eval, tc.keywords)
            item["latency_ms"] = float(pred.latency_ms or item["latency_ms"])
            item["tokens_in"] = int(pred.tokens_in or estimate_tokens(tc.question + "\n" + "\n".join(contexts_for_eval)))
            item["tokens_out"] = int(pred.tokens_out or estimate_tokens(pred.answer))
            item["mem_peak_kb"] = int(pred.mem_peak_kb)
        elif args.mode in ("qa", "full"):
            item["answer"] = ""
            item["rouge_l_f1"] = 0.0
            item["keyword_hit_rate"] = 0.0
            item["no_info"] = True
            item["grounding"] = grounding_score("", [], tc.keywords)

        per_item.append(item)

    k = int(args.k)
    latencies = [float(x.get("latency_ms") or 0.0) for x in per_item]
    summary: dict[str, Any] = {
        "total": len(per_item),
        f"avg_recall@{k}": float(statistics.mean([x.get(f"recall@{k}", 0.0) for x in per_item]) if per_item else 0.0),
        f"avg_precision@{k}": float(statistics.mean([x.get(f"precision@{k}", 0.0) for x in per_item]) if per_item else 0.0),
        f"avg_ndcg@{k}": float(statistics.mean([x.get(f"ndcg@{k}", 0.0) for x in per_item]) if per_item else 0.0),
        "avg_latency_ms": float(statistics.mean(latencies) if latencies else 0.0),
        "p95_latency_ms": float(statistics.quantiles(latencies, n=20)[-1] if len(latencies) >= 20 else (max(latencies) if latencies else 0.0)),
    }

    if args.mode in ("qa", "full"):
        rouges = [float(x.get("rouge_l_f1") or 0.0) for x in per_item]
        summary["avg_rouge_l_f1"] = float(statistics.mean(rouges) if rouges else 0.0)
        kws = [float(x.get("keyword_hit_rate") or 0.0) for x in per_item]
        summary["avg_keyword_hit_rate"] = float(statistics.mean(kws) if kws else 0.0)
        no_infos = [bool(x.get("no_info")) for x in per_item]
        summary["no_info_rate"] = float(sum(1 for x in no_infos if x) / max(len(no_infos), 1))
        groundings = [float(x.get("grounding") or 0.0) for x in per_item]
        summary["avg_grounding"] = float(statistics.mean(groundings) if groundings else 0.0)

        preds_list = [str(x.get("answer") or "") for x in per_item]
        refs_list = [next((tc.answer for tc in testset if tc.id == x["id"]), "") for x in per_item]
        bs = try_bertscore(preds_list, refs_list)
        if bs is not None:
            summary.update(bs)

    save_json(out_dir / "summary.json", summary)
    save_json(out_dir / "per_item.json", per_item)
    save_jsonl(out_dir / "per_item.jsonl", per_item)

    if preds:
        save_jsonl(
            out_dir / "predictions.jsonl",
            [
                dataclasses.asdict(p)
                for p in preds.values()
            ],
        )

    html = render_report_html(summary, per_item)
    (out_dir / "report.html").write_text(html, encoding="utf-8")

    print(f"评测完成：{out_dir}")
    print(f"- Summary: {out_dir / 'summary.json'}")
    print(f"- Report : {out_dir / 'report.html'}")


if __name__ == "__main__":
    main()
