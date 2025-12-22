"""配置测试脚本 - 用于诊断API密钥问题"""
import os
from dotenv import load_dotenv

load_dotenv()

print("\n" + "="*60)
print("🔍 环境变量诊断")
print("="*60)

# 检查所有可能的环境变量
env_vars = [
    "OPENAI_API_KEY",
    "DASHSCOPE_API_KEY", 
    "API_KEY",
    "OPENAI_BASE_URL"
]

for var in env_vars:
    value = os.environ.get(var) or os.getenv(var)
    if value:
        print(f"✓ {var}: {value[:15]}... (长度: {len(value)})")
    else:
        print(f"✗ {var}: 未设置")

print("\n所有环境变量:")
for key in sorted(os.environ.keys()):
    if any(keyword in key.upper() for keyword in ['KEY', 'TOKEN', 'SECRET', 'API', 'DASH']):
        value = os.environ[key]
        if len(value) > 20:
            print(f"  {key}: {value[:15]}...")
        else:
            print(f"  {key}: {value}")

print("="*60 + "\n")

# 测试API连接
try:
    from services.model_factory import model_factory
    print(f"ModelFactory API Key: {model_factory.api_key[:15] if model_factory.api_key else 'None'}...")
    print(f"ModelFactory Base URL: {model_factory.base_url}")
    
    # 尝试调用API
    from openai import OpenAI
    client = OpenAI(
        api_key=model_factory.api_key,
        base_url=model_factory.base_url
    )
    
    print("\n测试API连接...")
    models = client.models.list()
    print(f"✓ API连接成功！可用模型数: {len(models.data)}")
    
except Exception as e:
    print(f"\n✗ API连接失败: {e}")

print("\n" + "="*60)
