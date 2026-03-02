#import sounddevice as sd
#import socket
#import struct
#import numpy as np
#
#HOST = "127.0.0.1"
#PORT = 50009
#
## =========================
## socket connect
## =========================
#sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
#sock.connect((HOST, PORT))
#
## =========================
## speaker stream
## =========================
#out_stream = sd.OutputStream(
#    samplerate=16000,
#    channels=1,
#    dtype="float32",
#    blocksize=4096
#)
#
#out_stream.start()
#
#
## =========================
## recv exact bytes
## =========================
#def recv_all(sock, n):
#
#    data = b''
#
#    while len(data) < n:
#
#        packet = sock.recv(n - len(data))
#
#        if not packet:
#            return None
#
#        data += packet
#
#    return data
#
#
## =========================
## mic callback
## =========================
#def callback(indata, frames, time, status):
#
#    if status:
#        print(status)
#
#    # mic audio
#    audio = indata[:, 0].astype(np.float32)
#
#    data = audio.tobytes()
#
#    # send
#    sock.sendall(struct.pack("I", len(data)))
#    sock.sendall(data)
#
#    # recv length
#    length_bytes = recv_all(sock, 4)
#
#    if length_bytes is None:
#        return
#
#    length = struct.unpack("I", length_bytes)[0]
#
#    # recv enhanced audio
#    out = recv_all(sock, length)
#
#    enhanced = np.frombuffer(out, dtype=np.float32)
#
#    # 🔊 realtime play
#    out_stream.write(enhanced)
#
#
## =========================
## start mic
## =========================
#print("Realtime enhance started 🎤")
#
#with sd.InputStream(
#    samplerate=16000,
#    channels=1,
#    blocksize=4096,   # 推荐 2048–4096
#    dtype="float32",
#    callback=callback
#):
#    input("Press Enter to stop...\n")
#
#
## =========================
## cleanup
## =========================
#out_stream.stop()
#sock.close()
#!/usr/bin/env python3
#!/usr/bin/env python3
#!/usr/bin/env python3
#!/usr/bin/env python3
"""
流式语音增强客户端
功能：
- 实时从麦克风采集音频（低延迟回调模式）
- 将音频切分为小块（例如 100ms），通过共享内存发送给语音增强服务器
- 接收增强结果，并实时播放
- 使用多线程流水线，最大化并行度
"""

import os
import sys
import time
import struct
import mmap
import fcntl
import glob
import re
import threading
import queue
from typing import Optional, List

import numpy as np
import sounddevice as sd

# ==================== 配置 ====================
SAMPLE_RATE = 16000                     # 采样率（与服务器一致）
BLOCK_DURATION = 0.1                     # 每个音频块的长度（秒），越小延迟越低，但会增加服务器负载
BLOCK_SIZE = int(SAMPLE_RATE * BLOCK_DURATION)  # 块样本数
SHM_PREFIX = "/dev/shm/speech_enhance_"  # 共享内存文件路径前缀
SHM_SUFFIX = ".shm"                      # 文件后缀
REQUEST_TIMEOUT = 5.0                    # 等待服务器响应的超时时间（秒）
PLAYBACK_QUEUE_SIZE = 10                  # 播放队列最大长度，防止内存溢出

# 状态定义（必须与服务器一致）
STATUS_IDLE = 0
STATUS_REQUEST = 1
STATUS_DONE = 2
STATUS_ERROR = 3

# ==================== 共享内存操作（与之前相同）====================
def find_workers() -> List[str]:
    """扫描共享内存文件，返回所有worker的shm文件路径列表"""
    pattern = f"{SHM_PREFIX}*{SHM_SUFFIX}"
    files = glob.glob(pattern)
    def worker_num(filepath: str) -> int:
        basename = os.path.basename(filepath)
        match = re.search(r"speech_enhance_(\d+)\.shm$", basename)
        return int(match.group(1)) if match else -1
    valid = [f for f in files if worker_num(f) >= 0]
    valid.sort(key=worker_num)
    return valid

class WorkerHandle:
    def __init__(self, shm_path: str):
        self.shm_path = shm_path
        self.fd = None
        self.shm = None
        self.locked = False

    def try_lock(self) -> bool:
        try:
            self.fd = os.open(self.shm_path, os.O_RDWR)
            fcntl.flock(self.fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            self.locked = True
            size = os.path.getsize(self.shm_path)
            self.shm = mmap.mmap(self.fd, size, mmap.MAP_SHARED,
                                 mmap.PROT_READ | mmap.PROT_WRITE)
            return True
        except (BlockingIOError, OSError, FileNotFoundError):
            self.release()
            return False

    def release(self):
        if self.shm:
            self.shm.close()
            self.shm = None
        if self.fd:
            if self.locked:
                fcntl.flock(self.fd, fcntl.LOCK_UN)
            os.close(self.fd)
            self.fd = None
        self.locked = False

    def write_request(self, audio: np.ndarray) -> bool:
        if not self.shm:
            return False
        try:
            self.shm.seek(4)
            self.shm.write(struct.pack("i", len(audio)))
            self.shm.seek(8)
            self.shm.write(audio.astype(np.float32).tobytes())
            self.shm.seek(0)
            self.shm.write(struct.pack("i", STATUS_REQUEST))
            self.shm.flush()
            return True
        except Exception:
            return False

    def wait_result(self, timeout: float) -> Optional[np.ndarray]:
        start = time.time()
        while time.time() - start < timeout:
            self.shm.seek(0)
            status = struct.unpack("i", self.shm.read(4))[0]
            if status == STATUS_DONE:
                self.shm.seek(8)
                out_len = struct.unpack("i", self.shm.read(4))[0]
                self.shm.seek(12)
                data = self.shm.read(out_len * 4)
                return np.frombuffer(data, dtype=np.float32).copy()
            elif status == STATUS_ERROR:
                return None
            time.sleep(0.001)  # 1ms 轮询，降低CPU占用
        return None

    def clear_status(self):
        if self.shm:
            self.shm.seek(0)
            self.shm.write(struct.pack("i", STATUS_IDLE))
            self.shm.flush()

# ==================== 流式处理核心类 ====================
class StreamingEnhancer:
    """
    流式语音增强器
    管理音频采集、发送、接收和播放的流水线
    """
    def __init__(self, worker_shm_paths: List[str]):
        self.worker_paths = worker_shm_paths
        self.running = False
        # 音频数据队列：原始音频块（从麦克风来）
        self.audio_in_queue = queue.Queue(maxsize=20)
        # 增强结果队列：处理后待播放的音频块
        self.audio_out_queue = queue.Queue(maxsize=PLAYBACK_QUEUE_SIZE)

        # 采集相关
        self.input_stream = None
        # 播放相关
        self.output_stream = None

        # 工作线程
        self.recv_thread = None
        self.play_thread = None
        self.process_thread = None

        # 用于线程间同步的事件
        self.stop_event = threading.Event()

    def start(self):
        """启动所有线程和音频流"""
        self.running = True
        self.stop_event.clear()

        # 打开音频输入流（回调模式）
        self.input_stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',
            blocksize=BLOCK_SIZE,
            callback=self.audio_callback
        )
        self.input_stream.start()

        # 打开音频输出流（阻塞写入模式，因为我们将从队列取数据写入）
        self.output_stream = sd.OutputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype='float32',
            blocksize=BLOCK_SIZE
        )
        self.output_stream.start()

        # 启动处理线程（负责将音频块发送给服务器并接收结果）
        self.process_thread = threading.Thread(target=self.process_loop, daemon=True)
        self.process_thread.start()

        # 启动播放线程（负责将增强结果写入声卡）
        self.play_thread = threading.Thread(target=self.play_loop, daemon=True)
        self.play_thread.start()

        print("✅ 流式增强已启动，开始实时处理...")

    def stop(self):
        """停止所有线程和音频流"""
        self.running = False
        self.stop_event.set()
        if self.input_stream:
            self.input_stream.stop()
            self.input_stream.close()
        if self.output_stream:
            self.output_stream.stop()
            self.output_stream.close()
        if self.process_thread and self.process_thread.is_alive():
            self.process_thread.join(timeout=2)
        if self.play_thread and self.play_thread.is_alive():
            self.play_thread.join(timeout=2)
        print("🛑 流式增强已停止")

    def audio_callback(self, indata, frames, time_info, status):
        """
        音频采集回调（由sounddevice在独立线程中调用）
        将采集到的音频块放入输入队列
        """
        if status:
            print(f"⚠️ 采集状态: {status}")
        # indata 形状为 (frames, channels)，我们只取第一通道
        audio_block = indata[:, 0].copy()  # 复制，因为回调外数据可能被复用
        try:
            self.audio_in_queue.put_nowait(audio_block)
        except queue.Full:
            print("⚠️ 输入队列满，丢弃音频块")

    def process_loop(self):
        """
        处理线程主循环：
        1. 从输入队列获取原始音频块
        2. 选择一个空闲worker
        3. 发送请求并等待结果
        4. 将结果放入输出队列
        """
        while self.running and not self.stop_event.is_set():
            try:
                # 从输入队列取一个音频块，超时1秒以便检查退出标志
                audio = self.audio_in_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            # 自动负载均衡：尝试获取一个空闲worker
            handle = None
            for path in self.worker_paths:
                h = WorkerHandle(path)
                if h.try_lock():
                    handle = h
                    break
                else:
                    h.release()

            if handle is None:
                print("⚠️ 所有worker正忙，丢弃当前音频块")
                continue

            # 发送请求
            if not handle.write_request(audio):
                print("❌ 写入共享内存失败")
                handle.release()
                continue

            # 等待结果
            result = handle.wait_result(REQUEST_TIMEOUT)
            if result is None:
                print("❌ 处理失败或超时")
            else:
                # 将结果放入播放队列（非阻塞）
                try:
                    self.audio_out_queue.put_nowait(result)
                except queue.Full:
                    print("⚠️ 播放队列满，丢弃增强结果")

            # 清理并释放worker
            handle.clear_status()
            handle.release()

    def play_loop(self):
        """
        播放线程主循环：
        从输出队列获取增强后的音频块，写入声卡
        """
        # 累积缓冲区，用于处理可能的不连续（可选）
        while self.running and not self.stop_event.is_set():
            try:
                audio = self.audio_out_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            # 将音频块写入输出流（阻塞直到所有样本被播放）
            self.output_stream.write(audio)

# ==================== 主程序 ====================
def main():
    workers = find_workers()
    if not workers:
        print("❌ 错误：未找到任何worker共享内存文件。请确保服务器已启动。")
        sys.exit(1)

    print(f"✅ 发现 {len(workers)} 个worker: {[os.path.basename(w) for w in workers]}")
    print(f"🎤 使用块大小: {BLOCK_SIZE} 样本 ({BLOCK_DURATION*1000:.0f} ms)")

    enhancer = StreamingEnhancer(workers)
    try:
        enhancer.start()
        print("按 Ctrl+C 停止...")
        while True:
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n👋 用户中断")
    finally:
        enhancer.stop()

if __name__ == "__main__":
    main()
