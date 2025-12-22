"""PDF解析服务 - 使用PyMuPDF"""
import os
from pathlib import Path
from typing import Dict, List
import fitz  # PyMuPDF
from PIL import Image
import io

class PDFService:
    """PDF解析服务"""
    
    def __init__(self, output_dir: str = "./data/processed"):
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
    
    def _is_valid_image(self, image_bytes: bytes, min_size: int = 100) -> bool:
        """检查图片是否有效（不是空白或太小）"""
        try:
            img = Image.open(io.BytesIO(image_bytes))
            # 检查尺寸
            if img.width < min_size or img.height < min_size:
                return False
            # 检查是否全黑或全白
            extrema = img.convert("L").getextrema()
            if extrema[0] == extrema[1]:  # 所有像素相同
                return False
            return True
        except:
            return False
    
    def parse_pdf(self, pdf_path: str) -> Dict:
        """解析PDF文件 - 改进的图片提取"""
        pdf_path = Path(pdf_path)
        
        # 打开PDF
        doc = fitz.open(pdf_path)
        
        # 提取文本
        text_content = []
        images = []
        tables = []
        
        for page_num, page in enumerate(doc):
            # 提取文本
            text = page.get_text()
            text_content.append(text)
            
            # 方法1: 提取嵌入的图像
            image_list = page.get_images()
            for img_index, img in enumerate(image_list):
                try:
                    xref = img[0]
                    base_image = doc.extract_image(xref)
                    image_bytes = base_image["image"]
                    
                    # 检查图片是否有效
                    if not self._is_valid_image(image_bytes):
                        print(f"跳过无效图片: 页{page_num} 图{img_index}")
                        continue
                    
                    # 保存图片
                    ext = base_image["ext"]
                    image_path = self.output_dir / f"{pdf_path.stem}_page{page_num}_img{img_index}.{ext}"
                    
                    with open(image_path, "wb") as img_file:
                        img_file.write(image_bytes)
                    
                    images.append(str(image_path))
                    print(f"✓ 提取图片: 页{page_num} 图{img_index} ({base_image['width']}x{base_image['height']})")
                except Exception as e:
                    print(f"提取图片失败: 页{page_num} 图{img_index} - {e}")
        
        # 方法2: 如果提取的图片太少，尝试渲染整页
        if len(images) < 5:
            print("提取的图片较少，尝试渲染页面...")
            for page_num, page in enumerate(doc):
                try:
                    # 渲染页面为图片 (150 DPI)
                    pix = page.get_pixmap(matrix=fitz.Matrix(150/72, 150/72))
                    image_path = self.output_dir / f"{pdf_path.stem}_page{page_num}_full.png"
                    pix.save(str(image_path))
                    images.append(str(image_path))
                    print(f"✓ 渲染页面: 页{page_num}")
                except Exception as e:
                    print(f"渲染页面失败: 页{page_num} - {e}")
        
        doc.close()
        
        # 返回结果
        result = {
            "text": "\n\n".join(text_content),
            "images": images,
            "tables": tables,
            "metadata": {"source": str(pdf_path), "pages": len(text_content)}
        }
        
        return result
