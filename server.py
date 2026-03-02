#!/usr/bin/env python3
"""
语音增强共享内存服务器（多Worker版本）
支持:
• 多进程并行推理
• systemd守护
• 多共享内存
"""

import mmap
import os
import sys
import struct
import time
import atexit
import logging
import logging.handlers
import gc
import traceback
from typing import Optional, Tuple
from dataclasses import dataclass

import numpy as np
import onnxruntime as ort
from scipy.signal import stft, get_window


# =========================================================
# 配置
# =========================================================

@dataclass
class Config:

    worker_id: int = 0

    shm_prefix: str = "/dev/shm/speech_enhance"

    model_path: str = "tf_kf_net.onnx"

    frame_size: int = 512
    hop_size: int = 256

    max_audio_seconds: int = 10
    sample_rate: int = 16000

    sleep_interval_ms: int = 5

    log_prefix: str = "speech_enhance_server"

    log_level: str = "INFO"


    @property
    def shm_file(self):

        return f"{self.shm_prefix}_{self.worker_id}.shm"


    @property
    def log_file(self):

        return f"{self.log_prefix}_{self.worker_id}.log"


    @property
    def max_samples(self):

        return self.sample_rate * self.max_audio_seconds


    @property
    def buffer_size(self):

        return 12 + self.max_samples * 4 * 2


# =========================================================
# 状态
# =========================================================

class Status:

    IDLE = 0
    REQUEST = 1
    DONE = 2
    ERROR = 3
    TIMEOUT = 4


# =========================================================
# 日志
# =========================================================

def setup_logging(config: Config):

    logger = logging.getLogger(f"speech_enhance_worker_{config.worker_id}")

    logger.setLevel(getattr(logging, config.log_level))

    formatter = logging.Formatter(
        f'%(asctime)s - worker{config.worker_id} - %(levelname)s - %(message)s'
    )

    console = logging.StreamHandler(sys.stdout)
    console.setFormatter(formatter)

    file_handler = logging.handlers.RotatingFileHandler(
        config.log_file,
        maxBytes=10*1024*1024,
        backupCount=5
    )

    file_handler.setFormatter(formatter)

    logger.addHandler(console)
    logger.addHandler(file_handler)

    return logger


# =========================================================
# 性能监控
# =========================================================

class PerformanceMonitor:

    def __init__(self):

        self.times = []
        self.total = 0
        self.errors = 0

    def record(self, t):

        self.times.append(t)

        if len(self.times) > 100:

            self.times.pop(0)

        self.total += 1


    def error(self):

        self.errors += 1


    def report(self):

        if not self.times:

            return ""

        arr = np.array(self.times)

        return (
            f"avg {arr.mean():.1f}ms "
            f"p95 {np.percentile(arr,95):.1f}ms "
            f"err {self.errors}/{self.total}"
        )


# =========================================================
# 共享内存
# =========================================================

class SharedMemoryManager:

    def __init__(self, config: Config, logger):

        self.config = config
        self.logger = logger

        self.fd = None
        self.shm = None


    def initialize(self):

        try:

            if os.path.exists(self.config.shm_file):

                os.remove(self.config.shm_file)

                self.logger.info("删除旧shm")


            self.fd = os.open(
                self.config.shm_file,
                os.O_CREAT | os.O_RDWR,
                0o666
            )

            os.ftruncate(self.fd, self.config.buffer_size)

            self.shm = mmap.mmap(
                self.fd,
                self.config.buffer_size,
                mmap.MAP_SHARED,
                mmap.PROT_READ | mmap.PROT_WRITE
            )

            self.write_status(Status.IDLE)

            self.logger.info(
                f"shm ready: {self.config.shm_file}"
            )

            return True

        except Exception as e:

            self.logger.error(e)

            return False


    def cleanup(self):

        try:

            if self.shm:

                self.shm.close()

            if self.fd:

                os.close(self.fd)

            if os.path.exists(self.config.shm_file):

                os.remove(self.config.shm_file)

        except:

            pass


    def write_status(self, s):

        self.shm.seek(0)

        self.shm.write(struct.pack("i", s))

        self.shm.flush()


    def read_status(self):

        self.shm.seek(0)

        return struct.unpack("i", self.shm.read(4))[0]


    def read_audio(self, max_len):

        try:

            self.shm.seek(4)

            length = struct.unpack("i", self.shm.read(4))[0]

            if length <= 0 or length > max_len:

                return None

            data = self.shm.read(length*4)

            return np.frombuffer(data, dtype=np.float32)

        except:

            return None


    def write_output(self, audio, status):

        try:

            n = len(audio)

            self.shm.seek(8)

            self.shm.write(struct.pack("i", n))

            self.shm.write(audio.astype(np.float32).tobytes())

            self.write_status(status)

            return True

        except:

            return False


# =========================================================
# DSP
# =========================================================

class AudioProcessor:

    def __init__(self, config):

        self.config = config

        self.window = get_window("hamming", config.frame_size)

        self.eps = 1e-8


    def magphase(self, x):

        _,_,spec = stft(
            x,
            window=self.window,
            nperseg=self.config.frame_size,
            noverlap=self.config.frame_size-self.config.hop_size,
            boundary=None
        )

        mag = np.abs(spec)**0.3

        pha = np.angle(spec)

        return mag[np.newaxis].astype(np.float32), \
               pha[np.newaxis].astype(np.float32)


    def enhance(self, noisy, alpha,q,r):

        frame = self.config.frame_size
        hop = self.config.hop_size

        win = self.window

        N = len(noisy)

        num = 1+int(np.ceil((N-frame)/hop))

        total = (num-1)*hop+frame

        if total>N:

            noisy=np.pad(noisy,(0,total-N))

        frames=np.stack(
            [noisy[i*hop:i*hop+frame]*win for i in range(num)]
        )

        Y=np.fft.rfft(frames)

        mag=np.abs(Y)

        T,F=mag.shape

        S=np.zeros(F)

        P=np.mean(mag**2,0)

        out=np.zeros_like(mag)

        for t in range(T):

            a,qv,rv=alpha[t],q[t],r[t]

            pred=a*S

            Pp=a*a*P+qv

            K=Pp/(Pp+rv+self.eps)

            S=pred+K*(mag[t]-pred)

            P=(1-K)*Pp

            out[t]=S


        Y2=out*np.exp(1j*np.angle(Y))

        frames=np.fft.irfft(Y2)

        out_len=hop*(T-1)+frame

        sig=np.zeros(out_len)

        wsum=np.zeros(out_len)

        for i in range(T):

            s=i*hop

            sig[s:s+frame]+=frames[i]*win

            wsum[s:s+frame]+=win**2


        sig/=np.maximum(wsum,1e-10)

        return sig[:N]


# =========================================================
# ONNX
# =========================================================
#
#class ModelManager:
#
#    def __init__(self, config, logger):
#
#        self.config=config
#        self.logger=logger
#        self.session=None
#
#
#    def load(self):
#
#        self.session=ort.InferenceSession(
#            self.config.model_path,
#            providers=["CPUExecutionProvider"]
#        )
#
#        self.logger.info("model loaded")
#
#
#    def infer(self,mag,pha):
#
#        a,q,r=self.session.run(
#            None,
#            {"noisy_mag":mag,"noisy_pha":pha}
#        )
#
#        return (
#            a[0].transpose(1,0),
#            q[0].transpose(1,0),
#            r[0].transpose(1,0)
#        )
class ModelManager:

    def __init__(self, config, logger):

        self.config = config
        self.logger = logger
        self.session = None


    def load(self):

        # ================================
        # Session 优化配置
        # ================================
        sess_opt = ort.SessionOptions()

        # 开启最高级图优化
        sess_opt.graph_optimization_level = \
            ort.GraphOptimizationLevel.ORT_ENABLE_ALL

        # 减少线程切换（实时音频推荐 1）
        sess_opt.intra_op_num_threads = 1
        sess_opt.inter_op_num_threads = 1

        # 顺序执行（低延迟）
        sess_opt.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL

        # 启用内存复用
        sess_opt.enable_mem_pattern = True
        sess_opt.enable_cpu_mem_arena = True

        # 可选：禁用profiling减少开销
        sess_opt.enable_profiling = False

        # ================================
        # 创建 Session
        # ================================
        self.session = ort.InferenceSession(
            self.config.model_path,
            sess_options=sess_opt,
            providers=["CPUExecutionProvider"]
        )

        # 获取 input/output 名字（避免硬编码）
        self.input_names = [
            i.name for i in self.session.get_inputs()
        ]

        self.output_names = [
            o.name for o in self.session.get_outputs()
        ]

        self.logger.info(
            f"model loaded | inputs={self.input_names} "
            f"| outputs={self.output_names}"
        )


    def infer(self, mag, pha):

        outputs = self.session.run(
            self.output_names,
            {
                self.input_names[0]: mag,
                self.input_names[1]: pha
            }
        )

        alpha, q, r = outputs

        return (
            alpha[0].transpose(1, 0),
            q[0].transpose(1, 0),
            r[0].transpose(1, 0)
        )

# =========================================================
# SERVER
# =========================================================

class Server:

    def __init__(self, config):

        self.config=config

        self.logger=setup_logging(config)

        self.shm=SharedMemoryManager(config,self.logger)

        self.model=ModelManager(config,self.logger)

        self.proc=AudioProcessor(config)

        self.mon=PerformanceMonitor()

        self.running=True


    def init(self):

        self.logger.info(f"worker {self.config.worker_id} start")

        if not self.shm.initialize():

            return False

        self.model.load()

        atexit.register(self.cleanup)

        return True


    def cleanup(self):

        self.logger.info("cleanup")

        self.shm.cleanup()


    def run(self):

        if not self.init():

            return

        count=0

        while self.running:

            try:

                if self.shm.read_status()==Status.REQUEST:

                    audio=self.shm.read_audio(
                        self.config.max_samples
                    )

                    if audio is None:

                        self.shm.write_output(
                            np.array([],np.float32),
                            Status.ERROR
                        )

                        continue


                    t=time.time()

                    mag,pha=self.proc.magphase(audio)

                    a,q,r=self.model.infer(mag,pha)

                    out=self.proc.enhance(audio,a,q,r)

                    latency=(time.time()-t)*1000

                    self.mon.record(latency)

                    self.shm.write_output(
                        out,
                        Status.DONE
                    )

                    count+=1

                    if count%100==0:

                        self.logger.info(
                            self.mon.report()
                        )

                        gc.collect()

                else:

                    time.sleep(
                        self.config.sleep_interval_ms/1000
                    )

            except KeyboardInterrupt:

                break

            except Exception as e:

                self.logger.error(e)

                time.sleep(0.1)


# =========================================================
# main
# =========================================================

def main():

    worker=0

    if len(sys.argv)>1:

        worker=int(sys.argv[1])

    config=Config(worker_id=worker)

    server=Server(config)

    server.run()


if __name__=="__main__":

    main()