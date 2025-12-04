from agents.research_agents import (
    PlannerAgent,
    RetrieverAgent,
    ReasonerAgent,
    CaptionAgent,
    ReviewerAgent,
)


def test_pipeline():
    question = "Transformer模型的核心创新是什么?"

    print("🤔 研究问题:", question)
    print("\n" + "=" * 50)

    # 1️⃣ 任务分解
    planner = PlannerAgent()
    plan = planner.plan(question)
    print("\n1️⃣ 任务分解中...")
    print(f"📋 分解为 {len(plan['sub_tasks'])} 个子任务:")
    for i, task in enumerate(plan["sub_tasks"], 1):
        print(f"   {i}. {task}")

    # 2️⃣ 证据检索
    retriever = RetrieverAgent()
    evidence = retriever.retrieve(plan["sub_tasks"], top_k=2)
    total_evidence = sum(e["evidence_count"] for e in evidence)
    print("\n2️⃣ 检索证据中...")
    print(f"🔍 找到 {total_evidence} 条证据")

    # 3️⃣ 图像理解（可选，这里用占位）
    caption_agent = CaptionAgent()
    image_desc = caption_agent.caption("https://via.placeholder.com/150")
    print("\n3️⃣ 图像理解中...")
    print(f"🖼️ 图像描述: {image_desc}")

    # 4️⃣ 推理生成
    reasoner = ReasonerAgent()
    answer = reasoner.reason(question, evidence, require_citations=True)
    print("\n4️⃣ 生成答案中...")
    print(f"💡 答案: {answer['answer']}")
    print(f"📊 置信度: {answer['confidence']:.2f}")

    # 5️⃣ 质量检查
    reviewer = ReviewerAgent()
    review = reviewer.review(question, answer["answer"], evidence, answer["confidence"])
    print("\n5️⃣ 质量检查中...")
    print(f"✅ 最终置信度: {review['final_confidence']:.2f}")
    print(f"🔄 需要迭代: {'是' if review['need_iterate'] else '否'}")
    if review["issues"]:
        print(f"⚠️ 发现问题: {', '.join(review['issues'])}")

    print("\n" + "=" * 50)
    print("🎉 分析完成!")


if __name__ == "__main__":
    test_pipeline()
