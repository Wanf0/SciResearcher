from services.model_factory import ModelFactory
import torch


class EmbeddingService:
    """
    EmbeddingService
    ----------------
    使用 Qwen3-Embedding-4B 将文本转换为向量。
    输入: 文本列表
    输出: 浮点向量列表
    """

    def __init__(self):
        # 获取模型实例
        self.model = ModelFactory.get_model("embedding")

    def embed_texts(self, texts, is_query=False):
        """
        将文本列表转换为向量
        texts: list[str]
        is_query: bool, 是否是查询文本，使用 query prompt
        return: list[list[float]]
        """
        if not texts:
            return []

        if is_query:
            embeddings = self.model.encode(texts, prompt_name="query")
        else:
            embeddings = self.model.encode(texts)

        # SentenceTransformer 默认返回 numpy.ndarray 或 tensor，统一转 list
        if hasattr(embeddings, "tolist"):
            embeddings = embeddings.tolist()
        return embeddings

    def embed_text(self, text, is_query=False):
        """
        单条文本向量化
        """
        return self.embed_texts([text], is_query=is_query)[0]
