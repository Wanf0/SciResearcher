"""图像理解服务 - 使用Qwen-VL"""
from typing import List, Dict
import base64
from pathlib import Path
from .model_factory import model_factory

class VisionService:
    """图像理解服务"""
    
    def __init__(self):
        self.client = model_factory.client
        self.model = model_factory.get_vl_model()
    
    def _encode_image(self, image_path: str) -> str:
        """将图片编码为base64"""
        with open(image_path, "rb") as image_file:
            return base64.b64encode(image_file.read()).decode('utf-8')
    
    def caption_image(self, image_path: str, prompt: str = "描述这张图片的内容") -> str:
        """为图片生成描述 - 使用base64编码"""
        try:
            # 读取并编码图片
            base64_image = self._encode_image(image_path)
            
            # 获取图片格式
            suffix = Path(image_path).suffix.lower()
            mime_type = {
                '.png': 'image/png',
                '.jpg': 'image/jpeg',
                '.jpeg': 'image/jpeg',
                '.gif': 'image/gif',
                '.webp': 'image/webp'
            }.get(suffix, 'image/png')
            
            # 构建data URL
            image_url = f"data:{mime_type};base64,{base64_image}"
            
            response = self.client.chat.completions.create(
                model=self.model,
                messages=[{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image_url", "image_url": {"url": image_url}}
                    ]
                }]
            )
            return response.choices[0].message.content
        except Exception as e:
            return f"图片处理失败: {str(e)}"
    
    def batch_caption(self, image_paths: List[str]) -> List[Dict[str, str]]:
        """批量处理图片"""
        results = []
        for img_path in image_paths:
            caption = self.caption_image(img_path)
            results.append({"image": img_path, "caption": caption})
        return results
