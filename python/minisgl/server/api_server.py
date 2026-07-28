from __future__ import annotations

import asyncio
import json
import time
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Literal, Tuple

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import StreamingResponse
from minisgl.core import SamplingParams
from minisgl.env import ENV
from minisgl.message import (
    AbortMsg,
    BaseFrontendMsg,
    BaseTokenizerMsg,
    BatchFrontendMsg,
    TokenizeMsg,
    UserReply,
)
from minisgl.utils import ZmqAsyncPullQueue, ZmqAsyncPushQueue, init_logger
from prompt_toolkit import PromptSession
from prompt_toolkit.completion import WordCompleter
from pydantic import BaseModel, Field
from starlette.background import BackgroundTask

from .args import ServerArgs

logger = init_logger(__name__, "FrontendAPI")

_GLOBAL_STATE = None


def get_global_state() -> FrontendManager:
    global _GLOBAL_STATE
    assert _GLOBAL_STATE is not None, "Global state is not initialized"
    return _GLOBAL_STATE


def _unwrap_msg(msg: BaseFrontendMsg) -> List[UserReply]:
    if isinstance(msg, BatchFrontendMsg):
        result = []
        for reply in msg.data:
            assert isinstance(reply, UserReply)
            result.append(reply)
        return result
    assert isinstance(msg, UserReply)
    return [msg]


class GenerateRequest(BaseModel):
    prompt: str
    max_tokens: int
    ignore_eos: bool = False


class Message(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str


class OpenAICompletionRequest(BaseModel):
    """Unified request model for OpenAI-style completions and chat-completions."""

    model: str

    prompt: str | None = None
    messages: List[Message] | None = None

    max_tokens: int = 16
    temperature: float = 1.0

    top_k: int = -1
    top_p: float = 1.0
    n: int = 1
    stream: bool = False
    stop: List[str] = []
    presence_penalty: float = 0.0
    frequency_penalty: float = 0.0

    ignore_eos: bool = False


class ModelCard(BaseModel):
    id: str
    object: str = "model"
    created: int = Field(default_factory=lambda: int(time.time()))
    owned_by: str = "mini-sglang"
    root: str


class ModelList(BaseModel):
    object: str = "list"
    data: List[ModelCard] = Field(default_factory=list)

'''
┌────────────────────────────┐
│       Client               │
└──────────────┬─────────────┘
               │
               ▼
      HTTP Streaming Request
               │
               ▼
┌──────────────────────────────┐
│ stream_with_cancellation()   │
└──────────────┬───────────────┘
               │
               ▼
       stream_generate(uid)
               │
               ▼
       wait_for_ack(uid)
               │
               ▼
       await event.wait()
               │
               │
               │  等待
               │
               ▼
         Listener 收到 ACK
               │
               ▼
    ack_map[uid].append(ack)
               │
               ▼
       event_map[uid].set()
               │
               ▼
       wait_for_ack() 唤醒
               │
               ▼
           yield ack
               │
               ▼
       stream_generate()
               │
               ▼
   "data: xxx\n".encode()
               │
               ▼
stream_with_cancellation()
               │
               ▼
    request.is_disconnected()
               │
               ├── False
               │      │
               │      ▼
               │   yield chunk
               │
               └── True
                      │
                      ▼
             CancelledError
                      │
                      ▼
           abort_user(uid)
                      │
                      ▼
            取消推理请求
'''
@dataclass
class FrontendManager:
    config: ServerArgs
    send_tokenizer: ZmqAsyncPushQueue[BaseTokenizerMsg]
    recv_tokenizer: ZmqAsyncPullQueue[BaseFrontendMsg]
    uid_counter: int = 0
    initialized: bool = False

    # key: uid, value: list user reply
    ack_map: Dict[int, List[UserReply]] = field(default_factory=dict)
    # key: uid, value: asyncio event object
    event_map: Dict[int, asyncio.Event] = field(default_factory=dict)

    # 每个 HTTP 请求有唯一 uid；new_user() 注册一个 asyncio.Event
    def new_user(self) -> int:
        uid = self.uid_counter
        self.uid_counter += 1
        self.ack_map[uid] = []
        self.event_map[uid] = asyncio.Event()
        return uid

    '''
    只有一个 listen() coroutine 在读 ZMQ。读到消息后，它按 uid 分发到对应的 Event。
    这样不会出现“多个 handler 抢同一个 socket”的死锁。
    '''
    async def listen(self):                         # ← 唯一的 PULL 消费者
        while True:
            msg = await self.recv_tokenizer.get()   # 从 ZmqAsyncPullQueue 队列中获取一个数据
            for msg in _unwrap_msg(msg):
                if msg.uid not in self.ack_map:     # ← 请求已 abort / 超时，丢弃
                    continue
                
                self.ack_map[msg.uid].append(msg)
                self.event_map[msg.uid].set()

    def _create_listener_once(self):
        if not self.initialized:
            # create_task() 的核心作用就是：把协程变成一个由 Event Loop 独立调度的 Task，
            # 使当前协程不用立刻等待它完成。
            asyncio.create_task(self.listen())
            self.initialized = True

    async def send_one(self, msg: BaseTokenizerMsg):
        self._create_listener_once()
        await self.send_tokenizer.put(msg)         # 把用户请求的 TokenizeMsg 添加到 ZmqAsyncPushQueue 队列

    '''
    async def
    │
    ├── await
    │     └── 异步等待
    │
    └── yield
            └── 异步地逐个产生数据
    异步等待数据到来，然后逐个异步产生数据
    '''
    # 包含 yield 的函数会变成 生成器（generator），调用时不会立即执行，而是返回一个生成器对象，需要通过 next() 或迭代来触发执行
    # http handler 用 wait_for_ack(uid) 消费自己那一份
    async def wait_for_ack(self, uid: int):
        event = self.event_map[uid]

        while True:
            await event.wait()      # ← 睡着等 listener 唤醒 (挂起、让出CPU，等待一个结果。)
            event.clear()

            pending = self.ack_map[uid]
            self.ack_map[uid] = []
            ack = None
            for ack in pending:
                yield ack           # 暂停函数，返回 ack，下次从这里继续

            if ack and ack.finished:
                break

        del self.ack_map[uid]
        del self.event_map[uid]

    async def stream_generate(self, uid: int):
        # async for: 异步遍历
        # 就可以不断获取 ACK。wait_for_ack(uid) 返回一个 "异步生成器对象"
        async for ack in self.wait_for_ack(uid):
            yield f"data: {ack.incremental_output}\n".encode()  # 暂停函数，返回编码后的数据，下次从这里继续
            if ack.finished:
                break

        yield "data: [DONE]\n".encode()
        logger.debug("Finished streaming response for user %s", uid)

    async def stream_chat_completions(self, uid: int):
        first_chunk = True
        # async for: 异步遍历
        # 就可以不断获取 ACK。wait_for_ack(uid) 返回一个 "异步生成器对象"
        async for ack in self.wait_for_ack(uid):
            delta = {}
            if first_chunk:
                delta["role"] = "assistant"
                first_chunk = False
            if ack.incremental_output:
                delta["content"] = ack.incremental_output

            chunk = {
                "id": f"cmpl-{uid}",
                "object": "text_completion.chunk",
                "choices": [{"delta": delta, "index": 0, "finish_reason": None}],
            }
            yield f"data: {json.dumps(chunk)}\n\n".encode() # 暂停函数，返回编码后的数据，下次从这里继续

            if ack.finished:
                break

        # send final finish_reason
        end_chunk = {
            "id": f"cmpl-{uid}",
            "object": "text_completion.chunk",
            "choices": [{"delta": {}, "index": 0, "finish_reason": "stop"}],
        }
        yield f"data: {json.dumps(end_chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"
        logger.debug("Finished streaming response for user %s", uid)

    async def stream_with_cancellation(self, generator, request: Request, uid: int):
        try:
            async for chunk in generator:
                # detect if the client has disconnected
                if await request.is_disconnected():
                    logger.info("Client disconnected for user %s", uid)
                    raise asyncio.CancelledError
                yield chunk
        except asyncio.CancelledError:
            asyncio.create_task(self.abort_user(uid))
            raise

    async def abort_user(self, uid: int):
        await asyncio.sleep(0.1)
        if uid in self.ack_map:
            del self.ack_map[uid]
        if uid in self.event_map:
            del self.event_map[uid]
        logger.warning("Aborting request for user %s", uid)
        await self.send_one(AbortMsg(uid=uid))

    def shutdown(self):
        self.send_tokenizer.stop()
        self.recv_tokenizer.stop()


@asynccontextmanager
async def lifespan(_: FastAPI):
    yield
    # shutdown code here
    global _GLOBAL_STATE
    if _GLOBAL_STATE is not None:
        _GLOBAL_STATE.shutdown()

'''
HTTP 请求
    │
    ▼
请求方法 + URL
    │
    ▼
FastAPI 路由表
    │
    ▼
找到对应 Python 函数
'''
# 创建一个 Web 应用对象
app = FastAPI(title="MiniSGL API Server", version="0.0.1", lifespan=lifespan)

# 当客户端发送 POST /generate 请求时，执行 generate() 函数 <--- POST http://localhost:30000/generate (客户端做)
@app.post("/generate")
async def generate(req: GenerateRequest, request: Request):
    logger.debug("Received generate request %s", req)
    state = get_global_state()
    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=req.prompt,
            sampling_params=SamplingParams(
                ignore_eos=req.ignore_eos,
                max_tokens=req.max_tokens,
            ),
        )
    )

    return StreamingResponse(
        state.stream_with_cancellation(state.stream_generate(uid), request, uid),
        media_type="text/event-stream",
    )

# /v1 这个路径支持多个 HTTP 方法。
# Get (获取数据), POST (提交数据), HEAD (和 GET 类似，只返回 HTTP Header, 不返回 Body)， OPTIONS (询问服务器支持哪些 HTTP 方法)
@app.api_route("/v1", methods=["GET", "POST", "HEAD", "OPTIONS"])
async def v1_root():
    return {"status": "ok"}

# 客服端按照 OpenAI API 格式开发，实现这个接口，兼容现有客户端
@app.post("/v1/chat/completions")
async def v1_completions(req: OpenAICompletionRequest, request: Request):
    state = get_global_state()
    if req.messages:
        prompt = [msg.model_dump() for msg in req.messages]
    else:
        assert req.prompt is not None, "Either 'messages' or 'prompt' must be provided"
        prompt = req.prompt

    # TODO: support more sampling parameters
    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=prompt,
            sampling_params=SamplingParams(
                ignore_eos=req.ignore_eos,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
            ),
        )
    )

    if req.stream:
        return StreamingResponse(
            state.stream_with_cancellation(state.stream_chat_completions(uid), request, uid),
            media_type="text/event-stream",
        )

    # Non-streaming: collect all chunks and return a single JSON response
    full_content = ""
    async for ack in state.wait_for_ack(uid):
        full_content += ack.incremental_output
        if ack.finished:
            break

    return {
        "id": f"chatcmpl-{uid}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": req.model,
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": full_content},
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }

# 查询当前服务加载了哪些模型。
@app.get("/v1/models")
async def available_models():
    state = get_global_state()
    return ModelList(data=[ModelCard(id=state.config.model_path, root=state.config.model_path)])


async def shell_completion(req: OpenAICompletionRequest):
    state = get_global_state()
    assert req.messages is not None, "Shell completion only supports chat-completions"
    prompt = [msg.model_dump() for msg in req.messages]

    # TODO: support more sampling parameters
    uid = state.new_user()
    await state.send_one(
        TokenizeMsg(
            uid=uid,
            text=prompt,
            sampling_params=SamplingParams(
                ignore_eos=req.ignore_eos,
                max_tokens=req.max_tokens,
                temperature=req.temperature,
                top_k=req.top_k,
                top_p=req.top_p,
            ),
        )
    )

    async def _abort():
        await state.abort_user(uid)

    return StreamingResponse(
        state.stream_generate(uid),
        media_type="text/event-stream",
        background=BackgroundTask(lambda: _abort),
    )



async def shell():
    commands = ["/exit", "/reset"]
    completer = WordCompleter(commands)
    session = PromptSession("$ ", completer=completer)

    try:
        history: List[Tuple[str, str]] = []
        while True:
            cmd = (await session.prompt_async()).strip()
            if cmd == "":
                continue
            if cmd.startswith("/"):
                if cmd == "/exit":
                    return
                if cmd == "/reset":
                    history = []
                    continue
                raise ValueError(f"Unknown command: {cmd}")
            history_messages: List[Message] = []
            for user_msg, assistant_msg in history:
                history_messages.append(Message(role="user", content=user_msg))
                history_messages.append(Message(role="assistant", content=assistant_msg))
            # send to server
            req = OpenAICompletionRequest(
                model="",
                messages=history_messages + [Message(role="user", content=cmd)],
                max_tokens=ENV.SHELL_MAX_TOKENS.value,
                top_k=ENV.SHELL_TOP_K.value,
                top_p=ENV.SHELL_TOP_P.value,
                temperature=ENV.SHELL_TEMPERATURE.value,
                stream=True,
            )
            cur_msg = ""
            async for chunk in (await shell_completion(req)).body_iterator:
                msg = chunk.decode()  # type: ignore
                assert msg.startswith("data: "), msg
                msg = msg[6:]
                assert msg.endswith("\n"), msg
                msg = msg[:-1]
                if msg == "[DONE]":
                    continue
                cur_msg += msg
                print(msg, end="", flush=True)
            print("", flush=True)
            history.append((cmd, cur_msg))
    except EOFError:
        # user pressed Ctrl-D
        pass
    finally:
        print("Exiting shell...")
        await asyncio.sleep(0.1)
        get_global_state().shutdown()
        # then kill all the subprocesses
        import psutil

        parent = psutil.Process()
        for child in parent.children(recursive=True):
            child.kill()


def run_api_server(config: ServerArgs, start_backend: Callable[[], None], run_shell: bool) -> None:
    """
    Run the frontend API server (FastAPI + uvicorn) and wire it to the tokenizer process via ZMQ.

    Args:
        config: Server configuration (host/port, ZMQ IPC addresses, etc).
        start_backend: Callback that launches the backend worker processes (TP schedulers +
            tokenizer/detokenizer).
        run_shell: If True, run an interactive terminal shell instead of starting uvicorn.
    """

    global _GLOBAL_STATE

    if run_shell:
        assert not config.use_dummy_weight, "Shell mode does not support dummy weights."

    host = config.server_host
    port = config.server_port

    assert _GLOBAL_STATE is None, "Global state is already initialized"
    _GLOBAL_STATE = FrontendManager(                # ① 先创建 manager & bind ZMQ
        config=config,
        recv_tokenizer=ZmqAsyncPullQueue(
            config.zmq_frontend_addr,
            create=True,                            # ← ipc_3 的 bind 方
            decoder=BaseFrontendMsg.decoder,
        ),
        send_tokenizer=ZmqAsyncPushQueue(
            config.zmq_tokenizer_addr,
            create=config.frontend_create_tokenizer_link,   # ← 只有 num_tokenizer > 0 时才 bind
            encoder=BaseTokenizerMsg.encoder,
        ),
    )

    # start the backend here
    start_backend()             # ② 再 spawn schedulers + tokenizers

    logger.info(f"API server is ready to serve on {host}:{port}")
    if not run_shell:
        # 启动一个 Web 服务器，把这个应用跑起来
        uvicorn.run(app, host=host, port=port)      # ③ 最后开 HTTP
    else:
        asyncio.run(shell())

'''
┌───────────────────────────────┐
│          Client               │
│ curl / Python / vLLM Client   │
└───────────────┬───────────────┘
                │ HTTP Request
                ▼
┌───────────────────────────────┐
│          Uvicorn              │
│      ASGI Web Server          │
│                               │
│  host: 0.0.0.0                │
│  port: 8000                   │
│                               │
│  监听 TCP、处理 HTTP           │
└───────────────┬───────────────┘
                │ ASGI Interface
                ▼
┌───────────────────────────────┐
│          FastAPI              │
│             app               │
│                               │
│  /v1/chat/completions         │
│  /health                      │
│  /generate                    │
└───────────────┬───────────────┘
                │
                ▼
          业务处理函数
'''