# NBA 2K27 实时解说中文字幕（纯本地离线版）

参考 [Veyra-NRVideo](https://github.com/Likely7/Veyra-NRVideo) 的低延迟实时字幕架构与 HUD 呈现思路，专为 **PC 离线游玩 NBA 2K27（含 MyCareer）** 打造的纯本地低延迟解说中文字幕工具。

- **纯本地离线、零 API 费用、无需预装 Ollama / LM Studio**：内置自动下载与托管 `llama-server`（Vulkan GPU）+ `Qwen2.5-3B-Instruct Q4_K_M` + `Parakeet TDT 0.6B v2 (int8)` + `Silero VAD`（均内置国内镜像回退）。
- **RTX 5070 Ti 极速低延迟调优**：CPU 多核跑 Parakeet 英文语音识别（~150ms）+ GPU 跑 3B 量化翻译（~80~120ms，仅占约 2.1 GB 显存）+ 260ms 激进断句 + 高频解说金句零延迟直出 + 过期旧句自动丢弃（防止字幕越积越慢）。
- **NBA 专精词典与纠错**：内置 30 支球队、现役/历史球星、2K 解说员、常用篮球术语、ASR 音近纠错，以及 **MyCareer 自建球员自定义译名**；每句动态仅注入命中的 1~8 个专有名词，兼顾准确度与极低延迟。
- **仿 Veyra 透明悬浮 HUD**：默认**纯中文**显示（支持托盘一键切换中英双语），半透明圆角深色底板、左侧暖色提示条、点击穿透置顶覆盖、解锁鼠标拖动定位，并附带 `http://127.0.0.1:8765` OBS 浏览器字幕源。
- **双引擎扩展架构**：底层已内置 `SubtitleProvider` 与 `HybridArbiter` 仲裁器，第二阶段拿到 2K27 解包音频后可无缝接入 Veyra 同款 `audfprint` 声学指纹精翻查表引擎（指纹精翻优先 + 实时 ASR 兜底）。

---

## 快速开始（Windows 10 / 11）

### 1. 环境要求
- Windows 10 / 11（64 位）
- Python 3.10 ~ 3.12（安装时勾选 `Add Python to PATH`）
- 推荐 NVIDIA / AMD 独立显卡（支持 Vulkan，如 RTX 5070 Ti 16GB）

### 2. 一键启动
1. 双击运行 **`Launch-2K27-Subtitles.bat`**（会自动创建 `.venv` 虚拟环境并安装依赖）。
2. 首次启动会自动弹窗提示下载离线模型与内置 `llama-server`（总计约 2.4 GB，默认走国内镜像加速，支持断点续传）；也可提前双击 **`Download-Models.bat`** 在终端完成下载。
3. 下载完成后自动进入实时监听，右下角系统托盘会出现 **`2K`** 图标：
   - 右键托盘图标 → **「设置与预览...」**：可发送测试字幕、修改 MyCareer 球员译名、调节字号/透明度、切换纯中文或中英双语。
   - 右键托盘图标 → **「解锁拖动定位」**：直接用鼠标把字幕条拖到记分牌上方或底部顺眼的位置，再取消勾选即锁定并恢复点击穿透。

### 3. 游戏内最佳实践（强烈建议）
1. **显示模式**：将 NBA 2K27 设为 **「全屏无边框窗口（Fullscreen Windowed / Borderless）」**，悬浮 HUD 即可无遮挡叠在游戏画面上方。
2. **音频平衡（显著提升识别率）**：在游戏音频设置中将 **解说音量（Commentary）调至 100**，将 **观众/场馆音效/现场音乐适当降至 40~60**。如果使用 5.1/7.1 声道，程序会自动对中置人声声道加权（0.625）进一步压低观众欢呼干扰。

---

## 命令行与离线回放测速

装好依赖后也可以直接使用 CLI：

```bash
# 查看依赖、模型与配置状态
python -m nba2k_subtitles doctor

# 列出 Windows WASAPI 扬声器回环设备
python -m nba2k_subtitles devices

# 预先下载全部离线模型（可选 --model-preset qwen2.5-1.5b-q4 进一步省显存）
python -m nba2k_subtitles download

# 启动悬浮透明 HUD（默认命令）
python -m nba2k_subtitles hud

# 无界面命令行监听（同时提供 OBS 网页源 http://127.0.0.1:8765）
python -m nba2k_subtitles live

# 用一段录好的 2K 实况 WAV 音频模拟真实延迟并输出毫秒级拆解报告
python -m nba2k_subtitles replay path/to/nba2k_clip.wav
```

---

## 项目结构

```text
2k27Subtitles/
├── data/nba_glossary.json              # NBA 30 队、球星、解说员、术语、音近纠错与零延迟金句库
├── src/nba2k_subtitles/
│   ├── config.py                       # 配置管理（默认纯中文 + 5070 Ti Vulkan 3B 调优）
│   ├── types.py                        # SubtitleEvent、SubtitleProvider 与双引擎 HybridArbiter
│   ├── glossary.py                     # NBA 纠错、高频金句直出、动态极简提示词注入
│   ├── assets.py                       # 内置模型与 llama-server 自动下载器（国内镜像 + 断点续传）
│   ├── audio/
│   │   ├── capture.py                  # WASAPI 回环、5.1 中置人声加权混音、WAV 离线回放
│   │   └── vad_asr.py                  # Silero VAD 激进切句 + 3.6s 强切 + Parakeet TDT 0.6B ASR
│   ├── translate/
│   │   ├── llama_server.py             # 内置 llama-server 子进程托管
│   │   └── translator.py               # 金句直出 + LRU 缓存 + 过期丢弃队列 + 本地 LLM 翻译
│   ├── providers/
│   │   ├── asr_provider.py             # 第一阶段实时 ASR 字幕提供器
│   │   └── fingerprint_stub.py         # 第二阶段 Veyra 兼容声学指纹查表接口预留
│   ├── pipeline.py                     # 流水线协调器与延迟统计
│   └── ui/
│       ├── hud.py                      # 仿 Veyra 透明点击穿透 PySide6 HUD + 托盘与设置面板
│       └── web_overlay.py              # 本地 HTTP + SSE 字幕页（OBS 浏览器源）
└── tests/                              # 单元与端到端自动化测试
```
