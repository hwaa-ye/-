from typing import List, Optional
import os

try:
    from langchain_chroma import Chroma
except Exception:
    from langchain_community.vectorstores import Chroma

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

try:
    from langchain.retrievers import EnsembleRetriever
except Exception:
    try:
        from langchain_classic.retrievers.ensemble import EnsembleRetriever
    except Exception:
        EnsembleRetriever = None

from langchain_community.retrievers import BM25Retriever
from utils.config_handler import chroma_conf
from model.factory import embed_model
from utils.path_tool import get_abs_path
from utils.file_handler import pdf_loader, txt_loader, listdir_with_allowed_type, get_file_md5_hex
from utils.logger_handler import logger
try:
    from langchain_classic.retrievers.document_compressors import CrossEncoderReranker
except Exception:
    try:
        from langchain_community.retrievers.document_compressors import CrossEncoderReranker
    except Exception:
        CrossEncoderReranker = None

try:
    from langchain_community.cross_encoders import HuggingFaceCrossEncoder
except Exception:
    HuggingFaceCrossEncoder = None


class _RerankerAdapter:
    def __init__(self, compressor):
        self._compressor = compressor

    def rerank(self, query: str, docs: list[Document]) -> list[Document]:
        return self._compressor.compress_documents(documents=docs, query=query)


class VectorStoreService:
    def __init__(self):
        self.vector_store = Chroma(
            collection_name=chroma_conf["collection_name"],
            embedding_function=embed_model,
            persist_directory=chroma_conf["persist_directory"],
        )

        self.spliter = RecursiveCharacterTextSplitter(
            chunk_size=chroma_conf["chunk_size"],
            chunk_overlap=chroma_conf["chunk_overlap"],
            separators=chroma_conf["separators"],
            length_function=len,
        )

        self.reranker = None
        self._reranker_tried = False

        try:
            count = 0
            if hasattr(self.vector_store, "_collection") and hasattr(self.vector_store._collection, "count"):
                count = int(self.vector_store._collection.count() or 0)
            else:
                got = self.vector_store.get(include=[])
                count = len(got.get("ids") or [])
            if count == 0:
                self.load_document()
        except Exception:
            pass

        self._init_retrieval_components()
        self._bm25_cjk = False

    def vector_search_with_scores(self, query: str, k: int) -> tuple[list[Document], float | None]:
        try:
            rows = self.vector_store.similarity_search_with_relevance_scores(query, k=k)
            docs = [d for d, _ in rows]
            top = float(rows[0][1]) if rows else None
            return docs, top
        except Exception:
            try:
                rows2 = self.vector_store.similarity_search_with_score(query, k=k)
                docs = [d for d, _ in rows2]
                top = None
                if rows2:
                    dist = float(rows2[0][1])
                    top = 1.0 / (1.0 + max(dist, 0.0))
                return docs, top
            except Exception:
                return self.base_vector_retriever.invoke(query), None

    def _get_conf(self, section: str, key: str, default):
        section_dict = chroma_conf.get(section, {}) or {}
        if key in chroma_conf:
            return chroma_conf.get(key, default)
        return section_dict.get(key, default)

    def _init_retrieval_components(self):
        """初始化所有检索相关组件"""
        
        # 1. 基础的向量检索器
        vector_k = self._get_conf("retrieval", "vector_k", 10)
        self.base_vector_retriever = self.vector_store.as_retriever(
            search_kwargs={"k": vector_k}
        )
        self.vector_retriever = self.base_vector_retriever
        
        # 2. 如果有文档缓存，可以初始化BM25
        self.bm25_retriever = self._init_bm25_retriever()
        
        # 3. 创建集成检索器（Ensemble Retriever）
        retrievers = [self.base_vector_retriever]
        weights = [1.0]
        
        if self.bm25_retriever:
            retrievers.append(self.bm25_retriever)
            weights.append(0.5)
        
        if EnsembleRetriever is not None:
            self.ensemble_retriever = EnsembleRetriever(
                retrievers=retrievers,
                weights=weights,
            )
        else:
            self.ensemble_retriever = None

    def _get_reranker(self):
        if self.reranker is not None:
            return self.reranker
        if self._reranker_tried:
            return None
        self._reranker_tried = True
        self.reranker = self._init_reranker()
        return self.reranker
    
    def _init_bm25_retriever(self) -> Optional[BM25Retriever]:
        """从已加载的文档初始化BM25检索器"""
        try:
            # 获取所有文档（需要额外存储）
            all_docs = self._get_all_documents()
            if all_docs:
                def _cjk_space(text: str) -> str:
                    if not text:
                        return ""
                    out = []
                    for ch in text:
                        code = ord(ch)
                        if 0x4E00 <= code <= 0x9FFF:
                            out.append(ch)
                            out.append(" ")
                        else:
                            out.append(ch)
                    return "".join(out)

                spaced_docs: list[Document] = []
                for d in all_docs:
                    spaced_docs.append(
                        Document(
                            page_content=_cjk_space(d.page_content),
                            metadata=d.metadata,
                        )
                    )
                self._bm25_cjk = True
                return BM25Retriever.from_documents(
                    spaced_docs,
                    k=self._get_conf("retrieval", "bm25_k", 8),
                )
        except Exception as e:
            logger.warning(f"BM25初始化失败: {e}")
        return None

    def _get_all_documents(self) -> list[Document]:
        try:
            data = self.vector_store.get(include=["documents", "metadatas"])
            documents = data.get("documents") or []
            metadatas = data.get("metadatas") or []
            docs: list[Document] = []
            for i, text in enumerate(documents):
                metadata = metadatas[i] if i < len(metadatas) else {}
                if text:
                    docs.append(Document(page_content=text, metadata=metadata or {}))
            return docs
        except Exception:
            return []
    
    def _init_reranker(self):
        """初始化重排序器"""
        if not self._get_conf("rerank", "enabled", False):
            return None
        if CrossEncoderReranker is None or HuggingFaceCrossEncoder is None:
            logger.warning("Rerank已启用但依赖不可用，已跳过重排序初始化。")
            return None
        try:
            model = HuggingFaceCrossEncoder(
                model_name=self._get_conf("rerank", "model", "BAAI/bge-reranker-base")
            )
            compressor = CrossEncoderReranker(
                model=model,
                top_n=self._get_conf("rerank", "top_n", 5),
            )
            return _RerankerAdapter(compressor)
        except Exception as e:
            logger.warning(f"Reranker初始化失败: {e}")
        return None

    #分割器
    def get_retriever(self, mode: str = "hybrid"):
        """
        获取检索器
        mode: "vector" (纯向量), "bm25" (纯关键词), "hybrid" (混合), "ensemble" (集成)
        """
        if mode == "vector":
            return self.base_vector_retriever
        elif mode == "bm25" and self.bm25_retriever:
            return self.bm25_retriever
        elif mode == "ensemble" and self.ensemble_retriever:
            return self.ensemble_retriever
        else:
            # 默认使用自定义的多路召回
            return self
    
    def invoke(self, query: str) -> List[Document]:
        """实现检索器接口，支持多路召回"""
        return self.multi_retrieve(query)
    
    def multi_retrieve(self, query: str) -> List[Document]:
        """多路召回核心实现"""
        
        # 1. 并行执行多路检索
        results = []
        
        # 向量检索
        vector_docs = self.base_vector_retriever.invoke(query)
        results.append((vector_docs, 0.6))
        
        # BM25检索（如果有）
        if self.bm25_retriever:
            q = query
            if self._bm25_cjk:
                # 为中文查询添加空格，改善BM25匹配
                q = "".join(ch + (" " if 0x4E00 <= ord(ch) <= 0x9FFF else "") for ch in q)
            bm25_docs = self.bm25_retriever.invoke(q)
            results.append((bm25_docs, 0.4))
        
        # 2. 融合结果（RRF算法）
        fused_docs = self._reciprocal_rank_fusion([docs for docs, _ in results])
        
        # 3. 重排序（如果有）
        reranker = self._get_reranker()
        if reranker:
            reranked_docs = reranker.rerank(query, fused_docs)
            return reranked_docs[:self._get_conf("retrieval", "final_k", 5)]
        
        return fused_docs[:self._get_conf("retrieval", "final_k", 5)]
    
    def _reciprocal_rank_fusion(self, doc_lists: List[List[Document]], k=60) -> List[Document]:
        """RRF融合算法"""
        from collections import defaultdict
        
        scores = defaultdict(float)
        doc_map = {}
        
        for docs in doc_lists:
            for rank, doc in enumerate(docs):
                # 使用内容作为临时ID（实际应该用metadata中的唯一ID）
                doc_id = doc.page_content[:100]  # 简化处理
                doc_map[doc_id] = doc
                scores[doc_id] += 1.0 / (k + rank + 1)
        
        # 按分数排序
        sorted_docs = sorted(
            doc_map.items(),
            key=lambda x: scores[x[0]],
            reverse=True
        )
        
        return [doc for _, doc in sorted_docs]

    #加载文件
    def load_document(self):
        """
        从数据文件夹内读取数据文件，转为向量存入向量库
        要计算文件的MD5做去重
        :return: None
        """

        def check_md5_hex(md5_for_check: str):
            if not os.path.exists(get_abs_path(chroma_conf["md5_hex_store"])):
                # 创建文件
                open(get_abs_path(chroma_conf["md5_hex_store"]), "w", encoding="utf-8").close()
                return False            # md5 没处理过

            with open(get_abs_path(chroma_conf["md5_hex_store"]), "r", encoding="utf-8") as f:
                for line in f.readlines():
                    line = line.strip()
                    if line == md5_for_check:
                        return True     # md5 处理过

                return False            # md5 没处理过

        def save_md5_hex(md5_for_check: str):
            with open(get_abs_path(chroma_conf["md5_hex_store"]), "a", encoding="utf-8") as f:
                f.write(md5_for_check + "\n")

        def get_file_documents(read_path: str):
            if read_path.endswith("txt"):
                return txt_loader(read_path)

            if read_path.endswith("pdf"):
                return pdf_loader(read_path)

            return []

        allowed_files_path: list[str] = listdir_with_allowed_type(
            get_abs_path(chroma_conf["data_path"]),
            tuple(chroma_conf["allow_knowledge_file_type"]),
        )

        for path in allowed_files_path:
            # 获取文件的MD5
            md5_hex = get_file_md5_hex(path)

            if check_md5_hex(md5_hex):
                logger.info(f"[加载知识库]{path}内容已经存在知识库内，跳过")
                continue

            try:
                documents: list[Document] = get_file_documents(path)

                if not documents:
                    logger.warning(f"[加载知识库]{path}内没有有效文本内容，跳过")
                    continue

                split_document: list[Document] = self.spliter.split_documents(documents)

                if not split_document:
                    logger.warning(f"[加载知识库]{path}分片后没有有效文本内容，跳过")
                    continue

                # 将内容存入向量库
                self.vector_store.add_documents(split_document)

                # 记录这个已经处理好的文件的md5，避免下次重复加载
                save_md5_hex(md5_hex)

                logger.info(f"[加载知识库]{path} 内容加载成功")
            except Exception as e:
                # exc_info为True会记录详细的报错堆栈，如果为False仅记录报错信息本身
                logger.error(f"[加载知识库]{path}加载失败：{str(e)}", exc_info=True)
                continue


if __name__ == '__main__':
    vs = VectorStoreService()

    vs.load_document()

    retriever = vs.get_retriever()

    res = retriever.invoke("迷路")
    for r in res:
        print(r.page_content)
        print("-"*20)


