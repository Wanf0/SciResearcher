import os
from tools.research_tools import (
    process_research_paper,
    search_documents,
    answer_research_question,
)


def main():
    print("=== SciResearcher 测试 ===")

    # 1️⃣ 测试 PDF 解析
    pdf_url = "https://arxiv.org/pdf/1706.03762.pdf"
    print(f"\n📤 提交 PDF: {pdf_url}...")
    pdf_result = process_research_paper(pdf_url)
    print("✅ PDF 解析完成")

    import json

    pdf_data = json.loads(pdf_result)
    print(f"📝 文本长度: {pdf_data.get('text_length', 0)} 字符")
    print(f"📊 表格数量: {pdf_data.get('tables_count', 0)} 个")
    print(f"🖼️ 图片数量: {pdf_data.get('images_count', 0)} 个")

    # 2️⃣ 测试向量搜索
    query = "什么是self-attention机制?"
    print(f"\n🔍 搜索问题: {query}")
    search_result = search_documents(query, top_k=3)
    search_data = json.loads(search_result)
    for i, result in enumerate(search_data, 1):
        print(f"\n📌 结果 {i}:")
        print(f"相关度分数: {result.get('score', 0):.2f}")
        print(f"内容摘要: {result.get('text', '')[:150]}...")

    # 3️⃣ 测试 Agent 完整流程
    question = "Transformer模型的核心创新是什么?"
    print(f"\n🤔 研究问题: {question}")
    answer_result = answer_research_question(question)
    answer_data = json.loads(answer_result)
    print(f"💡 答案: {answer_data['answer']}")
    print(f"📊 置信度: {answer_data['confidence']:.2f}")
    print(f"✅ 最终置信度: {answer_data['final_confidence']:.2f}")
    print(f"🔄 需要迭代: {'是' if answer_data['need_iterate'] else '否'}")
    if answer_data["issues"]:
        print(f"⚠️ 发现问题: {', '.join(answer_data['issues'])}")


if __name__ == "__main__":
    main()
