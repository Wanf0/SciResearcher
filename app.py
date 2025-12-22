"""Gradio前端界面"""
import gradio as gr
from pathlib import Path
import uuid
import os
from services.chat_history import ChatHistoryDB
from services.model_factory import model_factory

# 初始化服务
chat_db = ChatHistoryDB()
session_id = str(uuid.uuid4())  # 当前会话ID

# 启动时检查配置
print("\n" + "="*50)
print("🔬 SciResearcher 启动检查")
print("="*50)
print(f"API密钥状态: {'✓ 已配置' if model_factory.api_key else '✗ 未配置'}")
if model_factory.api_key:
    print(f"API密钥长度: {len(model_factory.api_key)}")
    print(f"API密钥前缀: {model_factory.api_key[:10]}...")
print(f"Base URL: {model_factory.base_url}")
print(f"环境变量 OPENAI_API_KEY: {'存在' if os.environ.get('OPENAI_API_KEY') else '不存在'}")
model_factory.print_config()
print("="*50 + "\n")

def process_pdf(pdf_file):
    """处理上传的PDF - 增强版，包含图片理解"""
    if pdf_file is None:
        return "请上传PDF文件"
    
    # 检查API密钥
    from services.model_factory import model_factory
    if not model_factory.api_key or model_factory.api_key == "your_api_key_here":
        return """❌ 未配置API密钥！

请按以下步骤配置：

**在ModelScope上：**
1. 点击右上角"设置"图标 ⚙️
2. 找到"环境变量"或"Secrets"
3. 添加变量：
   - 名称: `OPENAI_API_KEY`
   - 值: 你的DashScope API密钥
4. 保存并重启应用

**获取API密钥：**
访问 https://dashscope.console.aliyun.com/apiKey

**本地运行：**
编辑 `.env` 文件，填入你的API密钥
"""
    
    try:
        from services.pdf_service import PDFService
        from services.vector_store import VectorStore
        from services.vision_service import VisionService
        
        pdf_service = PDFService()
        vector_store = VectorStore()
        vision_service = VisionService()
        
        # 解析PDF
        result = pdf_service.parse_pdf(pdf_file.name)
        
        texts_to_add = []
        metadatas_to_add = []
        source_name = Path(pdf_file.name).name
        
        # 1. 添加文本内容（分块处理）
        if result["text"]:
            text = result["text"]
            # 分块，每块3000字符
            chunk_size = 3000
            for i in range(0, len(text), chunk_size):
                chunk = text[i:i+chunk_size]
                if chunk.strip():
                    texts_to_add.append(chunk)
                    metadatas_to_add.append({
                        "source": source_name,
                        "type": "text",
                        "chunk": i // chunk_size
                    })
        
        # 2. 处理图片 - 使用视觉模型生成描述
        image_count = len(result.get('images', []))
        processed_images = 0
        max_images = min(image_count, 10)  # 最多处理10张
        
        if image_count > 0:
            print(f"开始处理 {max_images} 张图片...")
            for idx, img_path in enumerate(result['images'][:max_images]):
                try:
                    print(f"正在处理图片 {idx+1}/{max_images}...")
                    
                    # 使用视觉模型理解图片
                    caption = vision_service.caption_image(
                        img_path,
                        prompt="详细描述这张图片的内容，包括：图表类型、数据趋势、关键信息、可能的研究意义。如果是示意图或架构图，请说明其结构和逻辑关系。"
                    )
                    
                    # 将图片描述加入向量库
                    image_text = f"[图片 {idx+1} - 来自 {source_name}]\n\n图片描述：{caption}\n\n图片位置: 第{idx+1}张图"
                    texts_to_add.append(image_text)
                    metadatas_to_add.append({
                        "source": source_name,
                        "type": "image",
                        "image_path": img_path,
                        "image_index": idx
                    })
                    processed_images += 1
                    print(f"✓ 图片 {idx+1} 处理完成")
                except Exception as e:
                    print(f"✗ 处理图片 {idx+1} 失败: {e}")
                    # 即使失败也添加基本信息
                    texts_to_add.append(f"[图片 {idx+1} - 来自 {source_name}]\n图片路径: {img_path}")
                    metadatas_to_add.append({
                        "source": source_name,
                        "type": "image",
                        "image_path": img_path,
                        "image_index": idx
                    })
        
        # 3. 批量添加到向量库
        if texts_to_add:
            try:
                vector_store.add_documents(texts_to_add, metadatas_to_add)
            except Exception as e:
                if "401" in str(e) or "Incorrect API key" in str(e):
                    api_key_status = '已配置' if model_factory.api_key and len(model_factory.api_key) > 10 else '未配置'
                    api_key_preview = ""
                    if model_factory.api_key:
                        # 显示前10位和后4位，中间用*代替
                        key = model_factory.api_key
                        api_key_preview = f"{key[:10]}...{key[-4:]}"
                    
                    return f"""❌ API密钥错误！

**请检查配置：**

1. 确认已在ModelScope设置中添加 `OPENAI_API_KEY` 环境变量
2. 确认API密钥格式正确（以 `sk-` 开头）
3. 确认API密钥有效且有余额
4. 保存后需要重启应用
5. 检查密钥是否有多余的空格或换行符

**获取API密钥：**
https://dashscope.console.aliyun.com/apiKey

**当前配置状态：**
- API Key: {api_key_status}
- 密钥预览: {api_key_preview}
- 密钥长度: {len(model_factory.api_key) if model_factory.api_key else 0}
- Base URL: {model_factory.base_url}

**本地测试密钥（前10位）：** sk-a5ddd4ee

**对比：** 如果上面的"密钥预览"和"本地测试密钥"不一致，说明ModelScope上配置的密钥不对！

**错误详情：** {str(e)[:200]}
"""
                raise
        
        return f"""✅ PDF处理成功！

📄 **文本内容:**
- 总长度: {len(result['text'])} 字符
- 分块数: {len([m for m in metadatas_to_add if m['type'] == 'text'])} 块

🖼️ **图片处理:**
- 提取图片: {image_count} 张
- AI理解: {processed_images} 张
- 状态: {'✅ 已全部处理' if processed_images == image_count else f'⚠️ 处理了前{processed_images}张'}

📊 **表格数量:** {len(result.get('tables', []))}

💡 现在你可以在"研究查询"中提问，我会结合文本和图片内容回答！"""
    except Exception as e:
        import traceback
        return f"❌ 处理失败: {str(e)}\n\n详细错误:\n{traceback.format_exc()}"

def query_research(question, history):
    """查询研究问题 - 流式输出版本"""
    if not question.strip():
        yield history
        return
    
    # 检查API密钥
    from services.model_factory import model_factory
    if not model_factory.api_key or model_factory.api_key == "your_api_key_here":
        error_msg = """❌ 未配置API密钥！请先在设置中配置 OPENAI_API_KEY

获取密钥：https://dashscope.console.aliyun.com/apiKey"""
        yield history + [[question, error_msg]]
        return
    
    try:
        from services.vector_store import VectorStore
        from services.model_factory import model_factory
        from langchain_openai import ChatOpenAI
        
        # 快速检索
        vector_store = VectorStore()
        docs = []
        try:
            docs = vector_store.search(question, top_k=3)
        except:
            pass
        
        # 构建上下文 - 区分文本和图片
        context_parts = []
        image_info = []
        
        for i, doc in enumerate(docs[:5], 1):
            text = doc.get("text", "")[:1000]
            metadata = doc.get("metadata", {})
            source = metadata.get("source", "未知来源")
            doc_type = metadata.get("type", "text")
            
            if doc_type == "image":
                # 图片内容
                image_path = metadata.get("image_path", "")
                image_info.append(f"🖼️ **图片 {len(image_info)+1}** (来自 {source}):\n{text}")
            else:
                # 文本内容
                context_parts.append(f"📄 **文档片段 {i}** (来自 {source}):\n{text}")
        
        # 组合上下文
        context_sections = []
        if context_parts:
            context_sections.append("### 📚 相关文本内容:\n" + "\n\n".join(context_parts))
        if image_info:
            context_sections.append("### 🖼️ 相关图片分析:\n" + "\n\n".join(image_info))
        
        context = "\n\n".join(context_sections) if context_sections else "暂无相关文档，我将基于通用知识回答"
        
        # 直接调用LLM - 启用流式输出
        llm = ChatOpenAI(
            model=model_factory.get_coder_model(),
            api_key=model_factory.api_key,
            base_url=model_factory.base_url,
            temperature=0.8,
            max_tokens=2000,
            streaming=True  # 启用流式输出
        )
        
        # 构建系统提示词
        system_prompt = """你是一位热情、专业的科研助手！🔬

你的特点：
1. 热情友好：用温暖、鼓励的语气与用户交流
2. 内容丰富：提供详细、多角度的分析，包含实例和延伸思考
3. 结构清晰：使用标题、列表、emoji让回答更易读
4. 引用来源：明确标注信息来源（文本或图片），增强可信度
5. 图文并茂：如果有图片信息，要重点分析图片中的数据和趋势
6. 启发思考：不仅回答问题，还提出相关的深入问题

回答格式建议：
- 使用 **粗体** 强调重点
- 使用 emoji 增加亲和力（🖼️ 表示图片信息，📄 表示文本信息）
- 分段清晰，逻辑连贯
- 适当使用列表和编号
- 如果引用了图片，要说明"根据图片X显示..."
- 结尾可以提出延伸问题或建议"""

        user_prompt = f"""你好！我想了解：{question}

📚 我为你检索到了以下相关资料：

{context}

---

请基于以上资料，给我一个**详细、丰富、有深度**的回答。如果资料不足，也可以结合你的知识进行补充。

记得：
- 热情地回应我的问题
- 提供多个角度的分析
- 举例说明关键概念
- 如果可能，提供一些延伸阅读建议或相关问题"""
        
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt}
        ]
        
        # 流式输出
        response_text = ""
        for chunk in llm.stream(messages):
            if hasattr(chunk, 'content'):
                response_text += chunk.content
                # 实时更新显示
                yield history + [[question, response_text]]
        
        # 保存到数据库
        chat_db.add_message(session_id, "user", question)
        chat_db.add_message(session_id, "assistant", response_text)
        
    except Exception as e:
        error_msg = f"❌ 查询失败: {str(e)}"
        yield history + [[question, error_msg]]

# 创建Gradio界面
with gr.Blocks(title="SciResearcher - 科研助手") as demo:
    gr.Markdown("""
    # 🔬 SciResearcher - 你的智能科研伙伴
    
    👋 嗨！我是你的AI科研助手，随时准备帮你探索知识的海洋！
    
    💡 **我能做什么？**
    - 📄 解析PDF文档，提取关键信息
    - 🔍 智能检索相关内容
    - 💬 提供详细、多角度的专业解答
    - 🎯 帮你发现新的研究方向
    """)
    
    with gr.Tabs():
        # Tab 1: 文档上传
        with gr.Tab("📄 文档管理"):
            gr.Markdown("""
            ### 📚 构建你的知识库
            
            上传PDF文档，我会帮你提取文本、图片和表格，并建立智能索引！
            """)
            with gr.Row():
                with gr.Column():
                    pdf_input = gr.File(
                        label="选择PDF文件",
                        file_types=[".pdf"],
                        type="filepath"
                    )
                    upload_btn = gr.Button("上传并处理", variant="primary")
                with gr.Column():
                    upload_output = gr.Textbox(
                        label="处理结果",
                        lines=10,
                        interactive=False
                    )
            
            upload_btn.click(
                fn=process_pdf,
                inputs=[pdf_input],
                outputs=[upload_output]
            )
        
        # Tab 2: 研究查询
        with gr.Tab("🔍 研究查询"):
            gr.Markdown("""
            ### 💬 让我们一起探索吧！
            
            问我任何问题，我会从你的文档库中检索相关内容，并给你详细、有深度的回答！
            """)
            chatbot = gr.Chatbot(
                label="对话历史",
                height=500
            )
            with gr.Row():
                question_input = gr.Textbox(
                    label="💭 你想了解什么？",
                    placeholder="试试问我：深度学习在计算机视觉中有哪些创新应用？它们的优缺点是什么？",
                    lines=3,
                    scale=4
                )
                submit_btn = gr.Button("提交", variant="primary", scale=1)
            
            with gr.Row():
                clear_btn = gr.Button("清空对话")
                load_btn = gr.Button("加载历史")
            
            submit_btn.click(
                fn=query_research,
                inputs=[question_input, chatbot],
                outputs=[chatbot]
            ).then(
                lambda: "",
                outputs=[question_input]
            )
            
            question_input.submit(
                fn=query_research,
                inputs=[question_input, chatbot],
                outputs=[chatbot]
            ).then(
                lambda: "",
                outputs=[question_input]
            )
            
            def clear_chat():
                chat_db.clear_session(session_id)
                return []
            
            def load_history():
                # 转换为tuples格式 [[user, assistant], ...]
                msgs = chat_db.get_history(session_id)
                history = []
                for i in range(0, len(msgs), 2):
                    if i + 1 < len(msgs):
                        history.append([msgs[i]["content"], msgs[i+1]["content"]])
                return history
            
            clear_btn.click(fn=clear_chat, outputs=[chatbot])
            load_btn.click(fn=load_history, outputs=[chatbot])
        
        # Tab 3: 系统信息
        with gr.Tab("ℹ️ 系统信息"):
            gr.Markdown("""
            ### 🎯 关于我
            
            我是基于先进AI技术打造的科研助手，致力于让学术研究更高效、更有趣！
            
            **🔧 核心能力:**
            - 📖 **智能文档解析**: 使用PyMuPDF提取PDF内容
            - 🧠 **语义理解**: Qwen大模型提供深度分析
            - 🔍 **向量检索**: ChromaDB实现快速精准搜索
            - 💾 **对话记忆**: SQLite保存所有交流历史
            - 🎨 **友好界面**: Gradio打造流畅体验
            
            **💡 使用技巧:**
            1. 上传多个相关PDF，构建更丰富的知识库
            2. 提问时尽量具体，我会给出更有针对性的回答
            3. 可以追问细节，我会记住上下文
            4. 使用"加载历史"恢复之前的对话
            
            **🌟 特色:**
            - ✨ 回答详细丰富，多角度分析
            - 🎯 引用来源，增强可信度
            - 💬 热情友好，像朋友一样交流
            - 🚀 快速响应，优化的查询流程
            """)
            
            stats_output = gr.JSON(label="系统统计")
            refresh_btn = gr.Button("刷新统计")
            
            def get_stats():
                pdf_count = len(list(Path("data/pdfs").glob("*.pdf"))) if Path("data/pdfs").exists() else 0
                return {
                    "PDF文档数量": pdf_count,
                    "向量库状态": "运行中",
                    "智能体数量": 5
                }
            
            refresh_btn.click(fn=get_stats, outputs=[stats_output])
            demo.load(fn=get_stats, outputs=[stats_output])

if __name__ == "__main__":
    demo.launch(
        server_name="0.0.0.0",
        server_port=7860,
        share=False
    )
