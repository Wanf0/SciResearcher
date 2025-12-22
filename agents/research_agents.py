"""研究智能体定义"""
from typing import TypedDict, Annotated
from langgraph.graph import StateGraph, END
from langchain_openai import ChatOpenAI
import operator

class ResearchState(TypedDict):
    """研究状态"""
    query: str
    plan: str
    retrieved_docs: list
    captions: list
    reasoning: str
    review: str
    final_answer: str

class PlannerAgent:
    """规划Agent"""
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
    
    def plan(self, state: ResearchState) -> ResearchState:
        """制定研究计划"""
        prompt = f"为以下研究问题制定检索计划: {state['query']}"
        plan = self.llm.invoke(prompt).content
        return {"plan": plan}

class RetrieverAgent:
    """检索Agent"""
    def __init__(self, vector_store):
        self.vector_store = vector_store
    
    def retrieve(self, state: ResearchState) -> ResearchState:
        """检索相关文档"""
        try:
            docs = self.vector_store.search(state["query"])
        except Exception as e:
            print(f"检索失败 (向量库可能为空): {e}")
            docs = []
        return {"retrieved_docs": docs}

class CaptionAgent:
    """图像描述Agent"""
    def __init__(self, vision_service):
        self.vision_service = vision_service
    
    def caption(self, state: ResearchState) -> ResearchState:
        """生成图像描述"""
        # 从检索结果中提取图像路径
        image_paths = [doc.get("image_path") for doc in state["retrieved_docs"] if "image_path" in doc]
        captions = self.vision_service.batch_caption(image_paths) if image_paths else []
        return {"captions": captions}

class ReasonerAgent:
    """推理Agent"""
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
    
    def reason(self, state: ResearchState) -> ResearchState:
        """综合推理"""
        context = f"文档: {state['retrieved_docs']}\n图像: {state['captions']}"
        prompt = f"基于以下信息回答: {state['query']}\n\n{context}"
        reasoning = self.llm.invoke(prompt).content
        return {"reasoning": reasoning}

class ReviewerAgent:
    """审查Agent"""
    def __init__(self, llm: ChatOpenAI):
        self.llm = llm
    
    def review(self, state: ResearchState) -> ResearchState:
        """审查并生成最终答案"""
        prompt = f"审查以下推理结果并给出最终答案:\n{state['reasoning']}"
        final_answer = self.llm.invoke(prompt).content
        return {"final_answer": final_answer}
