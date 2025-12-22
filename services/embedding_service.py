"""文本向量化服务"""
from typing import List
from .model_factory import model_factory

class EmbeddingService:
    """文本嵌入服务"""
    
    def __init__(self):
        self.client = model_factory.client
        self.model = model_factory.get_embed_model()
    
    def embed_text(self, text: str) -> List[float]:
        """单个文本向量化"""
        response = self.client.embeddings.create(
            model=self.model,
            input=text
        )
        return response.data[0].embedding
    
    def embed_batch(self, texts: List[str]) -> List[List[float]]:
        """批量文本向量化 - 确保不超过API限制"""
        if not texts:
            return []
        
        # 如果批量太大，递归分批处理
        max_batch = 20
        if len(texts) > max_batch:
            all_embeddings = []
            for i in range(0, len(texts), max_batch):
                batch = texts[i:i+max_batch]
                embeddings = self.embed_batch(batch)
                all_embeddings.extend(embeddings)
            return all_embeddings
        
        # 正常处理
        response = self.client.embeddings.create(
            model=self.model,
            input=texts
        )
        return [item.embedding for item in response.data]
