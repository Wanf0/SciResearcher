import os
import chromadb
from chromadb import __version__ as chroma_version
from chromadb.config import Settings
from packaging import version
from services.embedding_service import EmbeddingService


class VectorStore:
    """
    VectorStore
    -----------
    使用 ChromaDB 存储和搜索文本向量，兼容不同版本，并禁止 ONNX 自动加载。
    """

    def __init__(self, persist_dir="data/vector_index"):
        os.makedirs(persist_dir, exist_ok=True)
        self.persist_dir = persist_dir

        # 检查版本
        if version.parse(chroma_version) < version.parse("0.4.0"):
            raise RuntimeError(f"ChromaDB 版本过低: {chroma_version}, 建议 >=0.4.0")

        # 禁止默认 ONNX 模型加载，直接使用外部 embedding
        self.client = chromadb.Client(
            Settings(
                persist_directory=persist_dir,
                chroma_db_impl="duckdb+parquet",
                anonymized_telemetry=False,  # 禁止远程 telemetry
            )
        )

        self.collection = self.client.get_or_create_collection(
            name="documents",
            # 不指定 embedding_function，避免加载内置 ONNX
            # embedding_function=None
        )

        self.embedding_service = EmbeddingService()

    def add_texts(self, texts, metadatas=None, ids=None):
        if not texts:
            return

        vectors = self.embedding_service.embed_texts(texts)

        self.collection.add(
            documents=texts, embeddings=vectors, metadatas=metadatas, ids=ids
        )

    def search(self, query, top_k=5):
        if not query:
            return []

        query_vec = self.embedding_service.embed_text(query, is_query=True)

        results = self.collection.query(
            query_embeddings=[query_vec],
            n_results=top_k,
            include=["documents", "metadatas", "distances"],
        )

        hits = []
        for doc, meta, dist in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            hits.append({"text": doc, "metadata": meta, "score": 1 - dist})
        return hits

    def save(self):
        self.client.persist()
