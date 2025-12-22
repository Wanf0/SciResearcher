"""后端服务 - FastAPI"""
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import os
from pathlib import Path

from services.pdf_service import PDFService
from services.vector_store import VectorStore
from main import create_research_graph

app = FastAPI(title="SciResearcher API")

# CORS配置
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# 初始化服务
pdf_service = PDFService()
vector_store = VectorStore()
research_graph = create_research_graph()

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    answer: str
    plan: str
    retrieved_docs: List[dict]
    reasoning: str

@app.get("/")
async def root():
    return {"message": "SciResearcher API is running"}

@app.post("/upload_pdf")
async def upload_pdf(file: UploadFile = File(...)):
    """上传并解析PDF"""
    try:
        # 保存文件
        pdf_dir = Path("data/pdfs")
        pdf_dir.mkdir(parents=True, exist_ok=True)
        pdf_path = pdf_dir / file.filename
        
        with open(pdf_path, "wb") as f:
            content = await file.read()
            f.write(content)
        
        # 解析PDF
        result = pdf_service.parse_pdf(str(pdf_path))
        
        # 添加到向量库
        if result["text"]:
            texts = [result["text"]]
            metadatas = [{"source": file.filename}]
            vector_store.add_documents(texts, metadatas)
        
        return {
            "status": "success",
            "filename": file.filename,
            "text_length": len(result["text"]),
            "images_count": len(result.get("images", [])),
            "tables_count": len(result.get("tables", []))
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.post("/query", response_model=QueryResponse)
async def query(request: QueryRequest):
    """查询研究问题"""
    try:
        result = research_graph.invoke({
            "query": request.query,
            "plan": "",
            "retrieved_docs": [],
            "captions": [],
            "reasoning": "",
            "review": "",
            "final_answer": ""
        })
        
        return QueryResponse(
            answer=result["final_answer"],
            plan=result["plan"],
            retrieved_docs=result["retrieved_docs"],
            reasoning=result["reasoning"]
        )
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/stats")
async def get_stats():
    """获取系统统计信息"""
    pdf_count = len(list(Path("data/pdfs").glob("*.pdf"))) if Path("data/pdfs").exists() else 0
    return {
        "pdf_count": pdf_count,
        "vector_store_status": "active"
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
