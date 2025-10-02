
set -e
echo "安装依赖包..."
pip install -r requirements.txt

echo "启动Excel可视化服务..."
python app.py
