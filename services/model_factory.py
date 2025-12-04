import os
from dotenv import load_dotenv

load_dotenv()

# 文本生成
from modelscope import AutoModelForCausalLM, AutoTokenizer

# 多模态 VL
from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor

# 文本向量化
from sentence_transformers import SentenceTransformer


class ModelFactory:
    """
    ModelFactory
    ------------
    统一管理模型实例:
    - text: Qwen2.5-1.5B-Instruct
    - vl: Qwen3-VL-2B-Instruct
    - embedding: Qwen3-Embedding-4B
    """

    _text_model = None
    _vl_model = None
    _embedding_model = None

    @classmethod
    def get_model(cls, model_type: str):
        """
        获取模型实例
        model_type: "text" / "vl" / "embedding"
        """
        if model_type == "text":
            if cls._text_model is None:
                model_name = "Qwen/Qwen2.5-1.5B-Instruct"
                cls._text_model = {
                    "model": AutoModelForCausalLM.from_pretrained(
                        model_name, torch_dtype="auto", device_map="auto"
                    ),
                    "tokenizer": AutoTokenizer.from_pretrained(model_name),
                }
            return cls._text_model

        elif model_type == "vl":
            if cls._vl_model is None:
                model_name = "Qwen/Qwen3-VL-2B-Instruct"
                cls._vl_model = {
                    "model": Qwen3VLForConditionalGeneration.from_pretrained(
                        model_name, dtype="auto", device_map="auto"
                    ),
                    "processor": AutoProcessor.from_pretrained(model_name),
                }
            return cls._vl_model

        elif model_type == "embedding":
            if cls._embedding_model is None:
                model_name = "Qwen/Qwen3-Embedding-4B"
                cls._embedding_model = SentenceTransformer(model_name)
            return cls._embedding_model

        else:
            raise ValueError(
                f"未知模型类型: {model_type}. 可选 'text', 'vl', 'embedding'."
            )
