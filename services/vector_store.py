"""向量存储服务 - 使用ChromaDB"""
import os
from typing import List, Dict
import chromadb
from chromadb.config import Settings
from .embedding_service import EmbeddingService

class VectorStore:
    """向量数据库封装"""
    
    def __init__(self, persist_dir: str = "./data/vector_index"):
        self.client = chromadb.PersistentClient(
            path=persist_dir,
            settings=Settings(anonymized_telemetry=False)
        )
        self.embedding_service = EmbeddingService()
        self.collection = self.client.get_or_create_collection("research_papers")
    
    def add_documents(self, texts: List[str], metadatas: List[Dict] = None):
        """添加文档到向量库 - 分批处理避免超过API限制"""
        if not texts:
            return
        
        batch_size = 20  # 设置为20，低于25的限制
        metadatas = metadatas or [{}] * len(texts)
        
        # 生成唯一ID
        import time
        base_id = int(time.time() * 1000)
        
        # 分批处理
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_metadatas = metadatas[i:i+batch_size]
            
            # 获取embeddings
            embeddings = self.embedding_service.embed_batch(batch_texts)
            
            # 生成ID
            ids = [f"doc_{base_id}_{i+j}" for j in range(len(batch_texts))]
            
            # 添加到collection
            self.collection.add(
                embeddings=embeddings,
                documents=batch_texts,
                metadatas=batch_metadatas,
                ids=ids
            )
            
            print(f"✓ 已添加 {len(batch_texts)} 条文档到向量库")
    
    def search(self, query: str, top_k: int = 5) -> List[Dict]:
        """搜索相关文档"""
        query_embedding = self.embedding_service.embed_text(query)
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )
        
        return [{
            "text": doc,
            "metadata": meta,
            "distance": dist
        } for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0]
        )]
