"""API客户端管理工厂"""
import os
from openai import OpenAI
from dotenv import load_dotenv

# 加载.env文件（本地开发）
load_dotenv()

class ModelFactory:
    """统一的模型客户端工厂"""
    
    def __init__(self):
        # 优先从环境变量读取（支持ModelScope等云平台）
        self.api_key = os.environ.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")
        self.base_url = os.environ.get("OPENAI_BASE_URL") or os.getenv("OPENAI_BASE_URL", "https://dashscope.aliyuncs.com/compatible-mode/v1")
        
        # 清理API密钥（去除可能的空格、换行等）
        if self.api_key:
            self.api_key = self.api_key.strip()
        
        self._client = None
        
        # 调试信息
        if self.api_key:
            print(f"✓ API密钥已加载")
            print(f"  - 长度: {len(self.api_key)}")
            print(f"  - 前缀: {self.api_key[:10]}...")
            print(f"  - 后缀: ...{self.api_key[-4:]}")
        else:
            print("✗ 警告: 未找到API密钥！")
    
    def print_config(self):
        """打印当前配置"""
        print(f"📋 模型配置:")
        print(f"  - VL模型: {self.get_vl_model()}")
        print(f"  - Embed模型: {self.get_embed_model()}")
        print(f"  - Coder模型: {self.get_coder_model()}")
    
    @property
    def client(self) -> OpenAI:
        """获取OpenAI客户端"""
        if self._client is None:
            self._client = OpenAI(api_key=self.api_key, base_url=self.base_url)
        return self._client
    
    def get_vl_model(self) -> str:
        """获取视觉模型名称"""
        return os.environ.get("QWEN_VL_MODEL") or os.getenv("QWEN_VL_MODEL", "qwen-vl-max")
    
    def get_embed_model(self) -> str:
        """获取嵌入模型名称"""
        # 使用Qwen的embedding模型
        return os.environ.get("QWEN_EMBED_MODEL") or os.getenv("QWEN_EMBED_MODEL", "text-embedding-v2")
    
    def get_coder_model(self) -> str:
        """获取代码模型名称"""
        return os.environ.get("QWEN_CODER_MODEL") or os.getenv("QWEN_CODER_MODEL", "qwen-plus")

# 全局实例
model_factory = ModelFactory()
