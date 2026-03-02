FROM python:3.10-slim
# 避免buffer延迟
ENV PYTHONUNBUFFERED=1
WORKDIR /app
# 安装依赖
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
# 拷贝代码和模型
COPY server.py .
COPY tf_kf_net.onnx .
# 创建共享内存目录
RUN mkdir -p /dev/shm
# 默认启动 worker0
CMD ["python", "server.py", "0"]
