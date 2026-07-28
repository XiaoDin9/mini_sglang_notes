from __future__ import annotations

import logging
import multiprocessing as mp
import sys
from dataclasses import replace
from typing import TYPE_CHECKING

from minisgl.distributed import DistributedInfo
from minisgl.utils import init_logger

if TYPE_CHECKING:
    from .args import ServerArgs


def _run_scheduler(args: ServerArgs, ack_queue: mp.Queue[str]) -> None:
    import torch
    from minisgl.scheduler import Scheduler

    with torch.inference_mode():
        scheduler = Scheduler(args)
        # CPU 端再做一次 barrier，确保所有 rank 都走到同一个点。
        scheduler.sync_all_ranks()                  # ← gloo barrier，等所有 rank 都构造完

        if args.tp_info.is_primary():               # ← 只有 rank 0 报 ready
            ack_queue.put("Scheduler is ready")

        if args.silent_output:
            logging.disable(logging.INFO)

        try:
            scheduler.run_forever()
        except KeyboardInterrupt:
            logger = init_logger(__name__)
            if args.tp_info.is_primary():
                print()  # for a clean newline after
                logger.info("Scheduler exiting gracefully...")
            scheduler.shutdown()


def launch_server(run_shell: bool = False) -> None:
    from .api_server import run_api_server
    from .args import parse_args

    server_args, run_shell = parse_args(sys.argv[1:], run_shell)         # ① CLI 解析
    logger = init_logger(__name__, "initializer")

    # ② 定义启动后端的闭包
    def start_subprocess() -> None:
        import multiprocessing as mp

        from minisgl.tokenizer import tokenize_worker

        # ③ 强制 spawn 模式拉子进程（fork 不兼容 CUDA；force=True 压掉其他库已设的模式）
        mp.set_start_method("spawn", force=True)

        # ④ world_size = TP 并行度 = 拉几个 scheduler 子进程（每 rank 一个）
        world_size = server_args.tp_info.size

        # ⑤ ack_queue 是「跨进程阻塞队列」, 父进程等子进程 put 一条 "ready" 字符串
        # a multiprocessing queue to receive ack from subprocesses
        # so that we can guarantee all subprocesses are ready
        ack_queue: mp.Queue[str] = mp.Queue()

         # ⑥ 拉起 world_size 个 scheduler（每 TP rank 一个独立进程, 吃一张 GPU）
        for i in range(world_size):
            new_args = replace(
                server_args,
                tp_info=DistributedInfo(i, world_size),         # ← 每个进程拿自己的 rank 编号
            )
            mp.Process(
                target=_run_scheduler,
                args=(new_args, ack_queue),
                daemon=False,
                name=f"minisgl-TP{i}-scheduler",
            ).start()

        # ⑦ 永远 1 个 detokenizer（BPE decode 涉及 UTF-8 字节状态机, 必须单点保证顺序）
        num_tokenizers = server_args.num_tokenizer
        # DeTokenizer, only 1
        mp.Process(
            target=tokenize_worker,                                  # ← 函数复用, 角色由 addr 决定
            kwargs={
                "tokenizer_path": server_args.model_path,            # HuggingFace 模型路径, 加载 BPE 词表（encode + decode 共享）
                "addr":           server_args.zmq_detokenizer_addr,  # 【入口 PULL】从 Scheduler 收 token_ids
                "backend_addr":   server_args.zmq_backend_addr,      # 【出口 PUSH】→ Scheduler（detok 主线不用, abort 时会用）
                "frontend_addr":  server_args.zmq_frontend_addr,     # 【出口 PUSH】→ API Server（解码后的文字从这里回推）
                "local_bs":       1,                                 # 一次处理几条消息（=1 即逐条）
                "create":         server_args.tokenizer_create_addr, # 控制「谁 bind 谁 connect」的握手布尔
                "tokenizer_id":   num_tokenizers,                    # 身份编号（detok 用 N 号, 避开 N 个 tokenizer 的 0..N-1）
                "ack_queue":      ack_queue,                         # ready 后往里塞一条 "Tokenize server N is ready"
            },
            daemon=False,
            name="minisgl-detokenizer-0",
        ).start()

        # ⑧ 拉起 num_tokenizers 个 tokenizer worker（默认 0, 可多开分摊编码压力）
        for i in range(num_tokenizers):
            mp.Process(
                target=tokenize_worker,                              # ← 同一函数, 角色由 addr 决定
                kwargs={
                    "tokenizer_path": server_args.model_path,        # 同上, 共享同一套 BPE 词表
                    "addr":           server_args.zmq_tokenizer_addr,# 【入口 PULL】从 API Server 收原文
                    "backend_addr":   server_args.zmq_backend_addr,  # 【出口 PUSH】→ Scheduler（tokenize 完的 UserMsg 从这里发）
                    "frontend_addr":  server_args.zmq_frontend_addr, # 【出口 PUSH】→ API Server（tok 主线不用, abort ack 时用）
                    "local_bs":       1,
                    "create":         server_args.tokenizer_create_addr,
                    "tokenizer_id":   i,                             # 0..num_tokenizers-1 各自编号
                    "ack_queue":      ack_queue,
                },
                daemon=False,
                name=f"minisgl-tokenizer-{i}",
            ).start()

        # ⑨ 等所有子进程 ready
        # 预期 ack 数：1（只 rank 0 scheduler 发）+ num_tokenizers + 1（detokenizer）= num_tokenizers + 2
        # Wait for acknowledgments from all worker processes:
        # - world_size schedulers (but only primary rank sends ack)
        # - num_tokenizers tokenizers
        # - 1 detokenizer
        # Total acks expected: 1 + num_tokenizers + 1 = num_tokenizers + 2
        for _ in range(num_tokenizers + 2):
            logger.info(ack_queue.get())

    # ⑩ 在主进程起 FastAPI
    run_api_server(server_args, start_subprocess, run_shell=run_shell)


if __name__ == "__main__":
    launch_server()
