import torch
from modelscope import Qwen3VLForConditionalGeneration, AutoProcessor
from services.model_factory import ModelFactory


class VisionService:
    """
    VisionService
    -------------
    使用 Qwen3-VL-2B-Instruct 对图像 + 文本进行分析。
    输入: image_path 或 image_url + 问题文本
    输出: 文本描述
    """

    def __init__(self):
        # 获取模型实例
        vl = ModelFactory.get_model("vl")
        self.model = vl["model"]
        self.processor = vl["processor"]

    def analyze(self, image, question: str, max_new_tokens: int = 128):
        """
        分析图像
        image: str, 图片路径或URL
        question: str, 对图片的文本提问
        max_new_tokens: int, 生成文本长度
        return: str, 文本描述
        """
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            }
        ]

        # 构建输入
        inputs = self.processor.apply_chat_template(
            messages,
            tokenize=True,
            add_generation_prompt=True,
            return_dict=True,
            return_tensors="pt",
        )
        inputs = inputs.to(self.model.device)

        # 生成文本
        with torch.no_grad():
            generated_ids = self.model.generate(**inputs, max_new_tokens=max_new_tokens)

        # 截取生成部分
        generated_ids_trimmed = [
            out_ids[len(in_ids) :]
            for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
        ]

        # 解码输出
        output_text = self.processor.batch_decode(
            generated_ids_trimmed,
            skip_special_tokens=True,
            clean_up_tokenization_spaces=False,
        )

        # 返回字符串
        return output_text[0] if isinstance(output_text, list) else output_text
