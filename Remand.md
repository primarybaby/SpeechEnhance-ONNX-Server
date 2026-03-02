# 基于 ONNX Runtime 与共享内存的实时语音增强服务

本项目实现了一个运行在 Linux 环境下的 **实时语音增强推理服务**，基于 **ONNX Runtime + mmap共享内存 + 多进程Worker + Docker容器化部署** 架构，实现低延迟、高并发语音增强推理。

适用于：

* Linux AI 推理服务开发
* 边缘设备部署（RK3588 / x86）
* 实时音频处理系统
* ONNX Runtime 推理服务示例项目

---

# 项目特点

* 支持 ONNX Runtime 高性能推理
* 使用 mmap 实现共享内存通信（零拷贝）
* 多进程 Worker 并行推理
* 低延迟实时处理
* 支持 Docker 一键部署
* 支持 systemd / Docker 守护运行
* 工业级服务架构设计

---

# 系统架构

```
Audio Client
    │
    ▼
Shared Memory (/dev/shm)
    │
 ┌─────────────┐
 │ Worker 0    │
 │ ONNXRuntime │
 └─────────────┘
 ┌─────────────┐
 │ Worker 1    │
 │ ONNXRuntime │
 └─────────────┘
```

特点：

* 无 Socket 网络开销
* 零拷贝数据传输
* 支持多Worker并行推理
* 可扩展架构

---

# 项目结构

```
SpeechEnhance/
│
├── server.py                推理服务
├── tf_kf_net.onnx          ONNX模型
├── requirements.txt        Python依赖
│
├── Dockerfile              Docker构建文件
├── docker-compose.yml      多Worker启动配置
│
└── README.md
```

---

# 运行环境

系统：

Ubuntu 20.04 / 22.04

Docker：

Docker ≥ 20
Docker Compose ≥ 2

CPU：

x86 或 ARM

Python：

3.8+

---

# 使用 Docker 部署（推荐）

## 1 构建镜像

```
docker compose build
```

---

## 2 启动服务

```
docker compose up -d
```

启动后会创建共享内存：

```
/dev/shm/speech_enhance_0.shm
/dev/shm/speech_enhance_1.shm
```

每个 Worker 对应一个推理进程。

---

## 3 查看运行状态

```
docker ps
```

---

## 4 查看日志

```
docker compose logs -f
```

---

## 5 停止服务

```
docker compose down
```

---

# 不使用 Docker 运行

安装依赖：

```
pip install -r requirements.txt
```

启动 worker：

```
python server.py 0
python server.py 1
```

---

# 共享内存通信结构

内存布局：

```
status        4 byte
input length  4 byte
input audio   float32
output length 4 byte
output audio  float32
```

状态定义：

```
0 空闲
1 请求推理
2 推理完成
3 推理错误
```

---

# ONNX Runtime 优化

启用：

图优化（Graph Optimization）

内存复用

单线程低延迟模式

顺序执行模式

典型延迟：

10–30 ms（CPU）

---

# 多进程扩展

可通过 docker-compose 扩展 worker 数量：

```
docker compose up --scale worker=4
```

适用于多核 CPU 并行推理。

---

# 性能测试（参考）

CPU：

4核 x86

延迟：

约 15 ms / 3秒音频
