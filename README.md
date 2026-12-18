# rare-chars-monitor

vLLM V1 即插即用（Plug-and-Play）在线流式生僻字与 UTF-8 乱码检测与拦截插件（Token-Only，算法与 `msprobe.response_anomaly` 纯 Token 模式逐条 0 差异等价）。

无需修改任何 vLLM 源码文件，也无需离线预构建模型词表或开启 `logprobs`；通过标准 `vllm.general_plugins` 入口在 `OutputProcessor` 同步挂接，直接复用进程内已加载的分词器，支持 GPU / Ascend NPU、V1 / V2 ModelRunner、TP / PP、MTP 投机解码以及在线 `vllm serve` 与离线 `LLM.generate`，并可与 `repetition_monitor` 在同一进程无冲突共存。

## 特性

- **零源码补丁**：基于 `vllm.general_plugins` + `PostImportPatcher` 运行时挂载，不修改 `site-packages` 中的 vLLM 文件；`RARE_MONITOR_MODE=off` 时零挂钩、零额外开销。
- **主流模型开箱即用**：自动解包 vLLM 内存分词器（ByteLevel BPE、SentencePiece/Unigram、WordPiece、Tiktoken），将内置通用 Unicode 字符先验与传统国家字符集稀有度层级（`tables/rare_chars_model.npz`）一次性映射至目标词表，并自动探测 `</think>` 边界与主流协议 `tool_call` 区间（支持 Qwen / GLM / DeepSeek / DSML V3.2–V4.1 / Kimi-K2 / Kimi-K3 / Mistral / Llama）。
- **亚微秒即时流式拦截**：纯 `numpy` 依赖，内置 QuickScorer 向量化 GBDT 与无分配单 token 热路径（实测单步流式耗时约 `0.61 μs/token`）；`bad_utf8` 零延迟当步拦截，`gb>3.85 & letter` 仅 1 token 右邻居前瞻，无需等待 64-token 块边界；每请求动态内存严格有界（**~1.1 KB / 请求**），对越界填充 token ID（`lm_head` padding）自动防护。
- **原生安全拦截与标准日志**：`intercept` 模式下完整复用 vLLM 原生 `stop_string` 终止路径（`finish_reason="stop"`、`stop_reason="rare_chars_monitor: <reason>"`），自动通过 `reqs_to_abort` 通知 EngineCore 释放 KV Cache；绝不覆盖用户自定义 `stop` 字符串或引擎的 `EOS`/`length` 结束原因。告警与异常统一通过 Python 标准 `logging`（`rare_chars_monitor` logger）输出，全链路 Fail-Open。
- **与 `repetition_monitor` 无缝共存**：使用独立的类包装守卫、上下文属性与代理类，可同时开启两个插件共同拦截重复死循环与生僻字/乱码故障。

## 快速开始

### 1. 安装

```bash
pip install -e /path/to/rare_chars_monitor
```

> 在 macOS exFAT 磁盘同步代码到 Linux 服务器时请排除 `._*` 文件：`rsync -a --exclude '._*' rare_chars_monitor/ <目标>/`。

### 2. 开启即插即用拦截

```bash
# 单独启用生僻字/乱码拦截
RARE_MONITOR_MODE=intercept vllm serve /path/to/your-model ...

# 与 repetition_monitor 同进程同时启用
REP_MONITOR_MODE=intercept RARE_MONITOR_MODE=intercept vllm serve /path/to/your-model ...
```

> 若部署环境显式设置了 `VLLM_PLUGINS` 白名单，请确保包含 `rare_chars_monitor`（例如 `VLLM_PLUGINS=rare_chars_monitor,repetition_monitor`）。

## 环境变量配置

| 变量 | 取值 | 默认值 | 说明 |
|---|---|---|---|
| `RARE_MONITOR_MODE` | `off` \| `intercept` | `off` | `off` 零挂钩零开销；`intercept` 命中生僻字或 UTF-8 乱码即终止请求 |
| `RARE_MONITOR_TOOL_CALL` | `exclude` \| `off` | `exclude` | 自动跳过 `tool_call` 区间（同时保护显式 `<think>...</think>`，并断开工具边界邻接与 UTF-8 状态） |
| `RARE_MONITOR_THINK_END` | `auto` \| `none` \| `<token_id>` | `auto` | 思考/回答段边界；`auto` 自动从分词器探测，`none` 为纯对话模式 |
| `RARE_MONITOR_GB_THRESHOLD` | 有限浮点数 | `3.85` | GBDT 字母异常打分拦截阈值（对齐 `msprobe` 默认 `3.85`） |
| `RARE_MONITOR_MODEL` | `default` \| `/path/to/model.npz` | 内置 `rare_chars_model.npz` | 通用 Unicode 先验 + GBDT 模型包路径 |
| `RARE_MONITOR_TOKENIZER` | 模型目录 / `tokenizer.json` / `.npz` | 空（自动读取 vLLM） | 仅在 `--skip-tokenizer-init` 或需手动覆盖分词器时设置 |
| `RARE_MONITOR_STOP_PREFIX` | 字符串 | `rare_chars_monitor: ` | 拦截触发时写入 `stop_reason` 的前缀 |

## 离线 / Python API 用法

```python
from rare_chars_monitor import RareDetector

# 支持传入内存 tokenizer、本地模型目录、tokenizer.json 或 .npz
det = RareDetector("/path/to/model_dir")

# 1) 流式检测（任意分块大小均与整条严格等价）
st = det.start()
for chunk in token_id_chunks:
    res = det.feed(st, chunk)
    if res is not None:
        print("Rare chars / bad UTF-8 detected:", res.fired_at, res.reason)
        break
res = res or det.finish(st)

# 2) 整条序列便捷检测
res = det.detect(full_token_ids)
```

## 运行测试与冒烟验证

```bash
# 单元测试 + 与 msprobe 逐位词表 / 黄金样例 / 数据集等价回归 + 双插件共存测试
python -m pytest -q

# 检查 vllm.general_plugins 入口是否注册成功
python scripts/smoke_vllm.py --check-plugin

# 对已开启 RARE_MONITOR_MODE=intercept 的 vLLM 服务做端到端拦截冒烟
python scripts/smoke_vllm.py --url http://127.0.0.1:8000 --model <served-model-name>
```
