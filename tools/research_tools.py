"""研究工具函数"""
from langchain.tools import tool
from services.pdf_service import PDFService
from services.vision_service import VisionService
from services.vector_store import VectorStore

# 初始化服务
pdf_service = PDFService()
vision_service = VisionService()
vector_store = VectorStore()

@tool
def parse_pdf_tool(pdf_path: str) -> dict:
    """解析PDF文件"""
    return pdf_service.parse_pdf(pdf_path)

@tool
def search_papers_tool(query: str, top_k: int = 5) -> list:
    """搜索相关论文"""
    return vector_store.search(query, top_k)

@tool
def caption_image_tool(image_path: str) -> str:
    """为图片生成描述"""
    return vision_service.caption_image(image_path)

@tool
def add_to_vector_db_tool(texts: list, metadatas: list = None):
    """添加文档到向量库"""
    vector_store.add_documents(texts, metadatas)
    return {"status": "success", "count": len(texts)}

@tool
def batch_process_images_tool(image_paths: list) -> list:
    """批量处理图片"""
    return vision_service.batch_caption(image_paths)
