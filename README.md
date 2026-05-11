# LLM Novel Translator

一个基于 **DeepSeek**（兼容 OpenAI 协议）的小说翻译命令行智能体。

核心特性：

- **章节/段落感知的分块**，自动按 token 预算切分长篇。
- **上下文压缩**：接近模型上下文窗口时，自动把老旧的原/译文对折叠成一份"剧情备忘录"。
- **术语表自动维护**：翻译完每个分块后让模型抽取人物/地名/招式等关键名词，全局保持一致。
- **风格延续**：每次翻译会把最近 N 对原/译文 + 历史摘要 + 术语表一并注入。
- **断点续译**：所有进度持久化到 `sessions/<id>/state.json`；崩了或主动停了都能接着翻。
- **文风卡**：默认/纯文学/轻小说/网文/电影感/带古韵 等 6 套现成风格，借鉴了 `参考预设.json` 里的"核心风格"模块。
- **流式输出**：实时看到模型在吐字，不再瞎等。

> 默认面向 DeepSeek 官方 **`deepseek-v4-pro`**（1M 上下文 / 单次输出最大 384K）调优：单块 ~20K 源 token，可一次性吃下 1-2 章日文。
> 如果要回退到 `deepseek-chat`（128K 窗 / 8K 输出），把 `config/default.yaml` 里 `llm.max_context_tokens=128000` / `llm.max_output_tokens=8000` / `translation.chunk_target_tokens=4000` / `translation.chunk_max_tokens=6000` 一起调小即可，无需改代码。

---

## 安装

```bash
# 1. 建议先建虚拟环境
python -m venv .venv
.\.venv\Scripts\Activate.ps1     # Windows PowerShell
# source .venv/bin/activate      # macOS / Linux

# 2. 装依赖
pip install -r requirements.txt

# 3. 配置 API Key
copy .env.example .env           # Windows
# cp .env.example .env           # *nix
# 然后编辑 .env，填上你的 DEEPSEEK_API_KEY
```

如果你不想用 `.env`，也可以直接在 `config/default.yaml` 的 `llm.api_key` 处填字符串（不推荐提交到 git）。

---

## 快速开始

```bash
# 列出可用文风卡
python -m novel_translator styles

# 不调 LLM，只看看分块结果是否合理
python -m novel_translator chunks examples/sample_jp.txt

# 翻译一篇日文小说为简体中文（默认文风）
python -m novel_translator translate examples/sample_jp.txt

# 改用"纯文学"文风、并指定会话 id
python -m novel_translator translate examples/sample_jp.txt --style literary --session-id mybook

# 中途中断后续译
python -m novel_translator resume examples/sample_jp.txt --session-id mybook

# 查看某次会话累计的术语表
python -m novel_translator glossary show mybook

# 导出术语表到外部文件 / 从外部文件合并进会话
python -m novel_translator glossary export mybook ./mybook_glossary.json
python -m novel_translator glossary import mybook ./mybook_glossary.json

# 列出所有会话
python -m novel_translator sessions
```

如果你的模型支持更大上下文/输出，可以临时覆盖：

```bash
python -m novel_translator translate examples/sample_jp.txt `
  --max-context 1000000 --max-output 384000 --model deepseek-v4-pro
```

---

## 输出结构

完成翻译后，目录结构大致如下：

```
output/
└── mybook/
    ├── mybook.zh.txt           # 纯中文译文（按分块顺序拼接）
    └── mybook.bilingual.txt    # 原文+译文对照（便于校对）

sessions/
└── mybook/
    ├── state.json              # 会话状态（断点续译用）
    ├── glossary.json           # 累积术语表
    ├── summary.txt             # 当前剧情备忘录
    └── trace.jsonl             # 每个分块的详细 trace
```

---

## 配置文件 `config/default.yaml`

最常用的几个旋钮：

| 字段 | 含义 |
| --- | --- |
| `llm.model` | 模型名（`deepseek-v4-pro` / `deepseek-chat` / `deepseek-reasoner` 等） |
| `llm.max_context_tokens` | 模型总窗口；V4 Pro 1M，deepseek-chat 128K |
| `llm.max_output_tokens` | 单次最大输出 token；V4 Pro 最高 384K，默认填 64K 留足余量 |
| `llm.stream` | 是否流式（推荐开） |
| `translation.style_card` | 文风卡名 |
| `translation.chunk_target_tokens` | 单块目标 token，越大每块翻译越连贯但越慢。V4 Pro 推荐 16K-24K，小模型推荐 4K-6K |
| `translation.compression_threshold` | 占用比超过它就触发上下文压缩（默认 0.6）|
| `translation.recent_window_pairs` | 风格延续窗口：保留多少对最近原/译文 |
| `translation.extract_glossary` | 是否每块都抽术语 |

---

## 上下文管理流程图

```
┌─────────────┐
│ 整本小说原文 │
└──────┬──────┘
       │ make_chunks（按章节+段落+token预算）
       ▼
   chunk[0], chunk[1], ... chunk[N]
       │
       │  for each chunk:
       ▼
 ┌────────────────────────────────────────────────────┐
 │ 组装提示词：                                       │
 │   system + 文风卡                                  │
 │   <术语表>      ← 累积                              │
 │   <历史摘要>    ← 折叠后的剧情备忘录                │
 │   <近文原文/译文> ← 最近 K 对                       │
 │   <本次原文>    ← chunk[i].text                    │
 └─────────────┬──────────────────────────────────────┘
               │  调 LLM（流式）
               ▼
           本块译文
               │
   ┌───────────┼─────────────────────────────┐
   ▼           ▼                             ▼
 写入 zh.txt   抽取新术语 → 合并到术语表    检查上下文占用比
               (extract_glossary)            若 > 阈值：
                                              将老对折叠为新摘要
                                              丢弃已折叠的对
               │
               ▼
        持久化 state.json
```

---

## 提示词设计借鉴

`prompts.py` 里所有提示词的灵感来自社区的酒馆预设 **「夏瑾 双鱼座 Beta 0.40」**（一份针对 DeepSeek 高度特化、用于文学化创作的预设），本项目把其中可迁移到"翻译"场景的工程化技巧抽取并改写为：

- 用稳定的 XML 标签（`<术语表>` / `<历史摘要>` / `<近文原文>` / `<近文译文>` / `<本次原文>`）把上下文分段包裹，让 DeepSeek 更容易索引并维持一致性；
- 摘要器复用了原预设「📙大总结助手」的客观条目化风格——只陈述事实、按时间线、不评判、不修饰；
- 文风卡复用了原预设"核心风格"系列的结构（默认/纯文学/轻小说/网文/电影感/古韵）。

> 致谢：上述工程化思路源自「夏瑾 双鱼座 Beta 0.40」预设。本仓库**不附带**该预设原文件——预设含有大量与翻译流水线无关的创作/破限内容；如需对照学习，请自行从社区获取。
>
> 想为某本书定制更激进的文风/破限提示词，复制 `style_cards.py` 中任意一项再改即可；
> 想用"伪对话破限"那种 `<｜User｜>` / `<｜Assistant｜>` 技巧，把它写进 `style_card` 字符串就会自动注入到 system 段中。

---

## 已知约束

- token 估算是 `tiktoken cl100k_base` + 对 CJK 字符做经验修正，与 DeepSeek 真正 tokenizer 存在 ~10% 误差；预算上我们额外预留了 5%。
- 单块原文超过 `max_output_tokens` 时，模型输出可能被截断（会有 `length` warning）；可以把 `chunk_target_tokens` 调小，或把 `max_output_tokens` 调大。
- 术语抽取依赖模型遵守 JSON 输出格式；偶发解析失败会跳过且不影响翻译主流程。
