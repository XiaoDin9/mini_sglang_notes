先看一个 CPU 核心

假设只有 1 个 CPU 核心：

CPU Core
   │
   ├── 某一时刻只能真正执行一个 Python 协程的代码
   │
   └── 不可能：
          task_a 正在执行 Python 代码
          task_b 同时也正在执行 Python 代码

所以：

await asyncio.gather(task_a(), task_b())

不是：

CPU
├── task_a ──────────────┐
└── task_b ──────────────┘
     两个同时执行

而更像：

CPU
 │
 ├── 执行 task_a
 │       │
 │       └── 遇到 await
 │
 ├── 执行 task_b
 │       │
 │       └── 遇到 await
 │
 ├── task_b 的 IO 完成
 │       │
 │       └── 恢复 task_b
 │
 └── task_a 的 IO 完成
         │
         └── 恢复 task_a
具体到你的代码
async def task_a():
    print("A 开始")
    await asyncio.sleep(2)
    print("A 结束")

async def task_b():
    print("B 开始")
    await asyncio.sleep(1)
    print("B 结束")

事件循环：

时间 ────────────────────────────────────►

CPU / Event Loop
│
├─ 执行 task_a
│      │
│      ├─ print("A 开始")
│      │
│      └─ await sleep(2)
│             │
│             └──── task_a 暂停
│
├─ 执行 task_b
│      │
│      ├─ print("B 开始")
│      │
│      └─ await sleep(1)
│             │
│             └──── task_b 暂停
│
│  此时 CPU 不需要一直执行 task_a/task_b
│
├─ 1 秒后
│      │
│      └─ task_b 恢复
│             │
│             └─ print("B 结束")
│
└─ 2 秒后
       │
       └─ task_a 恢复
              │
              └─ print("A 结束")
await 的本质：主动让出执行权

比如：

await asyncio.sleep(2)

可以理解为：

task_a：

我需要等待 2 秒
        │
        ▼
我现在没事可做
        │
        ▼
先把 CPU 让给其他协程
        │
        ▼
2 秒后再叫我回来

所以：

task_a
   │
   ▼
await IO
   │
   ├── 挂起 task_a
   │
   └── Event Loop 可以调度 task_b
和线程的区别
多线程

假设两个 CPU 核心：

CPU Core 0              CPU Core 1
    │                       │
    ▼                       ▼
 Thread A                Thread B

这时两个线程可以真正同时执行 CPU 指令。

这叫：

并行（Parallelism）

asyncio 协程

即使有多个 CPU 核心，同一个 Event Loop 中的协程通常仍然是协作式切换：

一个 Event Loop
      │
      ▼
┌─────────────────┐
│ task_a          │
│ task_b          │
│ task_c          │
└─────────────────┘
      │
      ▼
同一时刻通常只有一个协程执行 Python 代码

运行方式：

task_a ──执行──> await ──暂停
                           │
task_b       ──执行───────> await ──暂停
                                      │
task_c                    ──执行─────> await
                                                   
task_a ───────────────────────────────> 恢复