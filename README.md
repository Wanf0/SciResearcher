---
domain:
  - nlp
  - multi-modal
tags:
  - AI研究助手
  - PDF解析
  - 向量检索
  - 多智能体
license: Apache License 2.0
---

# 🔬 SciResearcher - 多智能体科研助手

智能科研助手系统，支持PDF解析、图像理解和向量检索，让学术研究更高效！

## ✨ 主要功能

- 📄 **智能PDF解析** - 提取文本、图片、表格
- 🖼️ **图像理解** - 使用Qwen-VL理解图表和示意图
- 🔍 **语义检索** - ChromaDB向量数据库快速检索
- 💬 **对话式交互** - Gradio友好界面
- 💾 **历史记忆** - SQLite保存所有对话

## 🚀 快速开始

### 在ModelScope上使用（推荐）

1. **访问应用**: https://www.modelscope.cn/studios/liuzhoutianbo/SciResearcher
2. **配置API密钥**:
   - 点击右上角 ⚙️ 设置
   - 添加环境变量 `OPENAI_API_KEY`
   - 填入你的DashScope API密钥（[获取密钥](https://dashscope.console.aliyun.com/apiKey)）
   - 保存并重启
3. **开始使用**: 上传PDF，提出问题！

### 本地部署

#### 1. 克隆项目
```bash
git clone https://www.modelscope.cn/studios/liuzhoutianbo/SciResearcher.git
cd SciResearcher
```

#### 2. 安装依赖
```bash
pip install -r requirements.txt
```

#### 3. 配置环境
```bash
cp .env.example .env
# 编辑 .env 填入你的DashScope API密钥
```

#### 4. 启动应用
```bash
# Gradio界面（推荐）
python app.py

# 或使用一键启动脚本
./start.sh

# FastAPI后端
python server.py
```

## 📁 项目结构

```
SciResearcher/
├── services/          # 核心服务
│   ├── pdf_service.py      # PDF解析（PyMuPDF）
│   ├── vision_service.py   # 图像理解（Qwen-VL）
│   ├── embedding_service.py # 文本向量化
│   ├── vector_store.py     # 向量存储（ChromaDB）
│   └── chat_history.py     # 对话历史（SQLite）
├── agents/            # AI智能体
│   └── research_agents.py  # 5个Agent类
├── tools/             # 工具函数
│   └── research_tools.py   # LangChain工具
├── app.py             # Gradio前端
├── server.py          # FastAPI后端
└── main.py            # 命令行版本
```

## 🎯 技术栈

- **前端**: Gradio 6.0
- **后端**: FastAPI + LangChain
- **PDF解析**: PyMuPDF
- **视觉理解**: Qwen-VL (DashScope)
- **文本嵌入**: Qwen-Embed
- **向量数据库**: ChromaDB
- **对话历史**: SQLite
- **工作流**: LangGraph

## 📝 使用说明

1. **上传PDF** - 在"文档管理"标签页上传PDF文档
2. **自动处理** - 系统自动提取文本和图片，并用AI理解图片内容
3. **提问** - 在"研究查询"标签页提出问题
4. **获得答案** - AI会结合文档内容给出详细回答

## 🤝 贡献

欢迎提交Issue和Pull Request！

## 📄 License

Apache License 2.0
