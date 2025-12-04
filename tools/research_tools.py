import os
import json
from services.pdf_service import PDFService
from services.embedding_service import EmbeddingService
from services.vector_store import VectorStore
from services.model_factory import ModelFactory
from agents.research_agents import (
    PlannerAgent,
    RetrieverAgent,
    ReasonerAgent,
    CaptionAgent,
    ReviewerAgent,
)

# 初始化全局服务实例
pdf_service = PDFService()  # 使用 MINERU_API_TOKEN
embedding_service = EmbeddingService()
vector_store = VectorStore()


def process_research_paper(pdf_url: str) -> str:
    """
    解析论文 PDF, 并将文本分块向量化存储
    返回 JSON 字符串
    """
    # 1️⃣ 解析 PDF
    result = pdf_service.parse_pdf(pdf_url)

    # 2️⃣ 向量化 Markdown 文件
    markdown_texts = []
    for md_file in result["markdown_files"]:
        with open(md_file, "r", encoding="utf-8") as f:
            markdown_texts.append(f.read())

    # 生成向量
    if markdown_texts:
        vectors = embedding_service.embed_documents(markdown_texts)
        vector_store.add_texts(markdown_texts, vectors=vectors)
        vector_store.save()
        print(f"📊 向量化 {len(markdown_texts)} 个文本块...")

    return json.dumps(result, ensure_ascii=False)


def search_documents(query: str, top_k: int = 3) -> str:
    """
    对向量数据库执行语义搜索
    返回 JSON 字符串
    """
    hits = vector_store.search(query, top_k=top_k)
    return json.dumps(hits, ensure_ascii=False)


def answer_research_question(question: str) -> str:
    """
    使用 Agent 完整流程回答研究问题
    """
    # 1️⃣ 任务分解
    planner = PlannerAgent()
    plan = planner.plan(question)

    # 2️⃣ 证据检索
    retriever = RetrieverAgent()
    evidence = retriever.retrieve(plan["sub_tasks"], top_k=5)

    # 3️⃣ 图像理解（可选）
    caption_agent = CaptionAgent()
    image_descriptions = []
    for ev in evidence:
        for item in ev.get("evidence", []):
            if "image" in item:
                desc = caption_agent.caption(item["image"])
                image_descriptions.append(desc)

    # 4️⃣ 推理生成
    # 使用 ModelFactory 获取 Qwen2.5-Instruct 模型
    client = ModelFactory.get_client(model_type="qwen_instruct")
    reasoner = ReasonerAgent(client)
    answer = reasoner.reason(question, evidence, require_citations=True)

    # 5️⃣ 质量检查
    reviewer = ReviewerAgent()
    review = reviewer.review(question, answer["answer"], evidence, answer["confidence"])

    # 整理输出
    output = {
        "question": question,
        "plan": plan,
        "evidence": evidence,
        "image_descriptions": image_descriptions,
        "answer": answer["answer"],
        "confidence": answer["confidence"],
        "final_confidence": review["final_confidence"],
        "need_iterate": review["need_iterate"],
        "issues": review["issues"],
    }

    return json.dumps(output, ensure_ascii=False)
