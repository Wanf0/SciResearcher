"""主程序入口"""
import os
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import StateGraph, END

from agents.research_agents import (
    ResearchState, PlannerAgent, RetrieverAgent, 
    CaptionAgent, ReasonerAgent, ReviewerAgent
)
from services.vector_store import VectorStore
from services.vision_service import VisionService
from services.model_factory import model_factory

load_dotenv()

def create_research_graph():
    """创建研究工作流图"""
    # 初始化服务
    llm = ChatOpenAI(
        model=model_factory.get_coder_model(),
        api_key=model_factory.api_key,
        base_url=model_factory.base_url,
        temperature=0
    )
    vector_store = VectorStore()
    vision_service = VisionService()
    
    # 初始化Agents
    planner = PlannerAgent(llm)
    retriever = RetrieverAgent(vector_store)
    caption = CaptionAgent(vision_service)
    reasoner = ReasonerAgent(llm)
    reviewer = ReviewerAgent(llm)
    
    # 构建图
    workflow = StateGraph(ResearchState)
    
    workflow.add_node("planner", planner.plan)
    workflow.add_node("retriever", retriever.retrieve)
    workflow.add_node("caption", caption.caption)
    workflow.add_node("reasoner", reasoner.reason)
    workflow.add_node("reviewer", reviewer.review)
    
    workflow.set_entry_point("planner")
    workflow.add_edge("planner", "retriever")
    workflow.add_edge("retriever", "caption")
    workflow.add_edge("caption", "reasoner")
    workflow.add_edge("reasoner", "reviewer")
    workflow.add_edge("reviewer", END)
    
    return workflow.compile()

def main():
    """主函数"""
    graph = create_research_graph()
    
    # 示例查询
    result = graph.invoke({
        "query": "深度学习在计算机视觉中的应用有哪些?",
        "plan": "",
        "retrieved_docs": [],
        "captions": [],
        "reasoning": "",
        "review": "",
        "final_answer": ""
    })
    
    print("最终答案:", result["final_answer"])

if __name__ == "__main__":
    main()
