import os
import random
from services.embedding_service import EmbeddingService
from services.vector_store import VectorStore
from services.vision_service import VisionService
from services.model_factory import ModelFactory


class PlannerAgent:
    """
    任务分解 Agent
    输入：用户问题
    输出：子任务列表
    """

    def __init__(self):
        pass

    def plan(self, question: str) -> dict:
        # 简单示例: 按关键词拆分任务
        sub_tasks = []
        if "Transformer" in question:
            sub_tasks.append("理解Transformer的架构设计")
            sub_tasks.append("分析self-attention机制")
            sub_tasks.append("对比传统RNN/LSTM模型")
        else:
            sub_tasks.append(f"分析问题: {question}")

        return {"question": question, "sub_tasks": sub_tasks}


class RetrieverAgent:
    """
    证据检索 Agent
    输入：子任务列表
    输出：每个子任务对应的证据列表
    """

    def __init__(self):
        self.embedding_service = EmbeddingService()
        self.vector_store = VectorStore()

    def retrieve(self, sub_tasks, top_k=5):
        all_evidence = []
        for task in sub_tasks:
            hits = self.vector_store.search(task, top_k=top_k)
            all_evidence.append(
                {"task": task, "evidence": hits, "evidence_count": len(hits)}
            )
        return all_evidence


class CaptionAgent:
    """
    图像理解 Agent
    输入：图片 + 问题
    输出：图片描述
    """

    def __init__(self):
        self.vision_service = VisionService()

    def caption(self, image_path_or_url, question="Describe this image."):
        return self.vision_service.analyze(image_path_or_url, question)


class ReasonerAgent:
    """
    推理生成 Agent
    输入：用户问题 + 证据 + 图像描述
    输出：答案 + 置信度
    """

    def __init__(self):
        self.model = ModelFactory.get_client()  # 默认 Qwen3-Instruct

    def reason(self, question: str, evidence: list, require_citations=True):
        # 拼接证据文本
        evidence_text = ""
        for ev in evidence:
            for item in ev["evidence"]:
                evidence_text += item["text"] + "\n"

        prompt = f"问题: {question}\n证据:\n{evidence_text}\n请基于上述证据作答."
        if require_citations:
            prompt += " 并标注引用来源."

        # 调用模型
        answer_text = self.model.generate_text(prompt)

        # 简单置信度示例
        confidence = round(random.uniform(0.7, 0.95), 2)
        return {"answer": answer_text, "confidence": confidence}


class ReviewerAgent:
    """
    答案校验 Agent
    输入：问题 + 答案 + 证据 + 置信度
    输出：最终答案 + 最终置信度 + 是否需要迭代
    """

    def __init__(self):
        pass

    def review(self, question, answer, evidence, confidence):
        issues = []
        # 简单规则检查
        if len(answer.strip()) < 10:
            issues.append("答案过短")
        if len(evidence) < 1:
            issues.append("证据不足")

        # 最终置信度稍微降低
        final_confidence = max(confidence - 0.05, 0.0)
        need_iterate = len(issues) > 0

        return {
            "final_confidence": final_confidence,
            "need_iterate": need_iterate,
            "issues": issues,
        }
