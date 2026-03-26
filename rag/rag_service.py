"""
总结服务类：用户提问，搜索参考资料，将提问和参考资料提交给模型，让模型总结回复
支持多路召回+重排序的RAG增强检索
"""
from langchain_core.documents import Document
from langchain_core.output_parsers import StrOutputParser
from rag.vector_store import VectorStoreService
from utils.prompt_loader import load_rag_prompts
from langchain_core.prompts import PromptTemplate
from model.factory import chat_model
from utils.config_handler import chroma_conf
import os
import time
import re
from concurrent.futures import ThreadPoolExecutor


def print_prompt(prompt):
    print("=" * 20)
    print(prompt.to_string())
    print("=" * 20)
    return prompt


class RagSummarizeService(object):
    def __init__(self):
        self.vector_store = VectorStoreService()

        self.retrieval_config = chroma_conf.get("retrieval", {})
        self.rerank_config = chroma_conf.get("rerank", {"enabled": False})

        self.prompt_text = load_rag_prompts()
        self.prompt_template = PromptTemplate.from_template(self.prompt_text)
        self.model = chat_model
        self.chain = self._init_chain()

        self.test_set = None

        self.context_compress_config = chroma_conf.get("context_compress", {"enabled": False})
        self._last_vector_top_score: float | None = None
        self.fallback_prompt_template = PromptTemplate.from_template(
            "你是一个严谨的中文助手。\n用户问题：{input}\n在没有可用参考资料的情况下，请基于常识与通用知识给出尽量有帮助的回答。若存在不确定性，请使用“可能/建议/通常”措辞。仅输出纯文本。"
        )
        self.fallback_chain = self.fallback_prompt_template | self.model | StrOutputParser()
    def _init_chain(self):
        chain = self.prompt_template | print_prompt | self.model | StrOutputParser()
        return chain

    def _text_tokens(self, text: str) -> set[str]:
        if not text:
            return set()
        text = text.strip()
        cjk = re.findall(r"[\u4e00-\u9fff]", text)
        grams = set()
        if len(cjk) >= 2:
            grams |= {cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1)}
        grams |= set(re.findall(r"[A-Za-z0-9]+", text.lower()))
        return grams

    def _split_sentences(self, text: str) -> list[str]:
        if not text:
            return []
        text = re.sub(r"\s+", " ", text.replace("\r", " ").replace("\t", " ")).strip()
        if not text:
            return []
        parts = re.split(r"(?<=[。！？!?\.；;])\s+|\n+", text)
        out = []
        for p in parts:
            p = p.strip()
            if len(p) < 6:
                continue
            out.append(p)
        return out

    def _extract_relevant_snippets(self, query: str, docs: list[Document]) -> list[Document]:
        if not docs:
            return []

        cfg = self.context_compress_config or {}
        enabled = bool(cfg.get("enabled", False))
        if not enabled:
            return docs

        per_doc_sentences = int(cfg.get("per_doc_sentences", 2))
        max_total_chars = int(cfg.get("max_total_chars", 1200))
        max_sentence_chars = int(cfg.get("max_sentence_chars", 180))

        q_tokens = self._text_tokens(query)
        if not q_tokens:
            return docs

        selected_docs: list[Document] = []
        used_chars = 0

        for doc in docs:
            text = (doc.page_content or "").strip()
            if not text:
                continue

            if len(text) <= max_sentence_chars:
                snippet = text
            else:
                sentences = self._split_sentences(text)
                if not sentences:
                    snippet = text[:max_sentence_chars]
                else:
                    scored: list[tuple[float, str]] = []
                    for s in sentences:
                        s_tokens = self._text_tokens(s)
                        if not s_tokens:
                            continue
                        inter = len(q_tokens & s_tokens)
                        if inter == 0:
                            continue
                        score = inter / (len(s_tokens) + 8)
                        scored.append((score, s))

                    if not scored:
                        snippet = sentences[0][:max_sentence_chars]
                    else:
                        scored.sort(key=lambda x: x[0], reverse=True)
                        chosen = [s for _, s in scored[: max(1, per_doc_sentences)]]
                        snippet = " ".join(chosen)
                        if len(snippet) > max_total_chars:
                            snippet = snippet[:max_sentence_chars]

            remaining = max_total_chars - used_chars
            if remaining <= 0:
                break
            if len(snippet) > remaining:
                snippet = snippet[:remaining]
            used_chars += len(snippet)

            selected_docs.append(
                Document(page_content=snippet, metadata=dict(doc.metadata or {}))
            )

        return selected_docs

    def _multi_recall(self, query: str) -> tuple[list[Document], float | None]:
        """
        多路召回核心实现
        并行执行向量检索、BM25检索
        """
        strategy = self.retrieval_config.get("strategy", "hybrid")

        # 如果只是简单向量检索，直接返回
        if strategy == "vector":
            vector_k = self.retrieval_config.get("vector_k", 10)
            docs, top_score = self.vector_store.vector_search_with_scores(query, vector_k)
            return docs, top_score

        # 多路召回
        vector_top_score: float | None = None

        with ThreadPoolExecutor(max_workers=3) as executor:
            futures = {}

            # 1. 向量检索（语义相似）
            if self.retrieval_config.get("vector_k", 0) > 0:
                vector_k = self.retrieval_config.get("vector_k", 10)
                futures['vector'] = executor.submit(
                    self.vector_store.vector_search_with_scores,
                    query,
                    vector_k,
                )

            # 2. BM25检索（关键词匹配）
            if (hasattr(self.vector_store, 'bm25_retriever') and
                    self.vector_store.bm25_retriever and
                    self.retrieval_config.get("bm25_k", 0) > 0):
                bm25_k = self.retrieval_config.get("bm25_k", 8)
                futures['bm25'] = executor.submit(
                    self.vector_store.bm25_retriever.invoke,
                    query
                )

            # 收集所有结果
            results = {}
            for name, future in futures.items():
                try:
                    result = future.result()
                    if name == "vector":
                        docs, vector_top_score = result
                    else:
                        docs = result
                    results[name] = docs
                    print(f"【{name}检索】找到{len(docs)}个文档")
                except Exception as e:
                    print(f"{name}检索失败: {e}")
                    results[name] = []

        # 融合结果（RRF算法）
        fused_docs = self._reciprocal_rank_fusion(results)

        return fused_docs, vector_top_score

    def _reciprocal_rank_fusion(self, results: dict, k: int = 60) -> list[Document]:
        """
        RRF融合算法
        results: {"vector": [docs], "bm25": [docs]}
        """
        from collections import defaultdict

        scores = defaultdict(float)
        doc_map = {}
        weights = self.retrieval_config.get("weights", {
            "vector": 0.5,
            "bm25": 0.3,
        })

        for method, docs in results.items():
            weight = weights.get(method, 1.0)
            for rank, doc in enumerate(docs):
                # 用内容前50字符作为临时ID（实际应该用metadata中的唯一ID）
                doc_id = doc.page_content[:50]
                doc_map[doc_id] = doc
                # RRF公式：weight * 1/(k + rank + 1)
                scores[doc_id] += weight * (1.0 / (k + rank + 1))

        # 按分数排序
        sorted_docs = sorted(
            doc_map.items(),
            key=lambda x: scores[x[0]],
            reverse=True
        )

        return [doc for _, doc in sorted_docs]

    def _rerank(self, query: str, docs: list[Document]) -> list[Document]:
        """
        使用bge-reranker重排序
        """
        if not self.rerank_config.get("enabled", False) or not docs:
            return docs

        try:
            reranker = None
            if hasattr(self.vector_store, "_get_reranker"):
                reranker = self.vector_store._get_reranker()
            elif hasattr(self.vector_store, "reranker"):
                reranker = self.vector_store.reranker

            if reranker:
                reranked = reranker.rerank(query, docs)
                top_n = self.rerank_config.get("top_n", 5)
                try:
                    print(f"【Rerank】启用重排序，top_n={top_n}，输入候选={len(docs)}")
                except Exception:
                    pass
                return reranked[:top_n]
        except Exception as e:
            print(f"重排序失败: {e}")

        return docs[:self.retrieval_config.get("final_k", 5)]

    def retriever_docs(self, query: str) -> list[Document]:
        """
        增强的文档检索方法
        支持多路召回、重排序
        """
        print(f"【开始检索】问题: {query}")
        start_time = time.time()

        docs, vector_top_score = self._multi_recall(query)
        self._last_vector_top_score = vector_top_score

        print(f"【多路召回】找到{len(docs)}个文档，耗时{time.time() - start_time:.2f}秒")

        if docs:
            docs = self._rerank(query, docs)
            print(f"【重排序后】保留{len(docs)}个文档")

        return docs

    def rag_summarize(self, query: str) -> str:
        """
        完整的RAG总结流程
        1. 检索文档（多路召回+重排序）
        2. 生成回答
        """
        context_docs = self.retriever_docs(query)

        min_score = float(self.retrieval_config.get("min_vector_relevance", 0.0) or 0.0)
        if min_score > 0 and (
            self._last_vector_top_score is None or self._last_vector_top_score < min_score
        ):
            try:
                answer = self.fallback_chain.invoke({"input": query})
                return f"资料中没有相关内容，将由大模型自主生成，请注意辨别。\n{answer}"
            except Exception:
                return "资料中没有相关内容，且当前生成服务不可用，请稍后再试。"

        context_docs = self._extract_relevant_snippets(query, context_docs)
        context = ""
        counter = 0
        for doc in context_docs:
            counter += 1
            context += f"【参考资料{counter}】: {doc.page_content}\n"
            if doc.metadata:
                context += f"   来源: {doc.metadata.get('source', '未知')}\n"

        try:
            answer = self.chain.invoke({
                "input": query,
                "context": context,
            })
            return answer
        except Exception:
            if not context_docs:
                return "当前生成服务不可用，请稍后再试。"

            limit = int(os.getenv("RAG_FALLBACK_SNIPPETS", "3") or 3)
            out = ["当前生成服务不可用，以下为检索到的参考资料片段："]
            for i, doc in enumerate(context_docs[:limit], start=1):
                out.append(f"{i}. {doc.page_content}")
                if doc.metadata:
                    out.append(f"   来源: {doc.metadata.get('source', '未知')}")
            return "\n".join(out)

    def evaluate(self, test_set_path: str = None):
        """
        评测函数：用测试集评估系统性能
        """
        if not test_set_path:
            test_set_path = chroma_conf.get("evaluation", {}).get("test_set_path")

        if not test_set_path:
            print("未指定测试集路径")
            return

        import json
        with open(test_set_path, 'r', encoding='utf-8') as f:
            test_set = json.load(f)

        print(f"开始评测，测试集大小: {len(test_set)}")

        results = {
            "total": len(test_set),
            "recall_at_5": 0,
            "accuracy": 0,
            "avg_latency": 0
        }

        total_time = 0
        for item in test_set:
            query = item["question"]
            ground_truth = item["answer"]
            relevant_docs = item.get("relevant_docs", [])

            start = time.time()

            # 只检索不生成（评估检索效果）
            docs = self.retriever_docs(query)

            latency = time.time() - start
            total_time += latency

            # 计算召回率（前5个文档中有多少相关文档）
            if relevant_docs:
                retrieved_ids = [doc.metadata.get('id', '') for doc in docs[:5]]
                hits = sum(1 for doc_id in retrieved_ids if doc_id in relevant_docs)
                results["recall_at_5"] += hits / len(relevant_docs)

            # 这里可以添加更多评测指标

        results["recall_at_5"] /= len(test_set)
        results["avg_latency"] = total_time / len(test_set)

        print(f"评测结果: {results}")
        return results


if __name__ == '__main__':
    rag = RagSummarizeService()

    test_questions = [
        "指南针校准失败怎么办？",
        "返航点无法刷新可能是什么原因？",
        "避障传感器异常怎么处理？",
        "低电量自动返航的触发逻辑是什么？"
    ]

    for q in test_questions:
        print(f"\n【用户问题】: {q}")
        answer = rag.rag_summarize(q)
        print(f"【系统回答】: {answer}")
        print("-" * 50)

    # 可选：运行评测
    # rag.evaluate()
