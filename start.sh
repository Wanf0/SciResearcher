#!/bin/bash
# 启动脚本

echo "🚀 启动 SciResearcher..."

# 检查虚拟环境
if [ ! -d "venv" ]; then
    echo "创建虚拟环境..."
    python -m venv venv
fi

# 激活虚拟环境
source venv/bin/activate

# 安装依赖
echo "检查依赖..."
pip install -q -r requirements.txt

# 创建数据目录
mkdir -p data/pdfs data/vector_index

# 启动Gradio界面
echo "启动Gradio界面 (http://localhost:7860)..."
python app.py
