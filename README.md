# NBA 2K27 实时解说中文字幕（v0.3.5 极速翻译修复 + DX12 零微卡顿 + RTX CUDA 语音加速版）

参考 [Veyra-NRVideo](https://github.com/Likely7/Veyra-NRVideo) 的低延迟实时字幕架构与 HUD 呈现思路，专为 **PC 离线游玩 NBA 2K27（含 MyCareer / 复古赛季）** 打造的纯本地低延迟解说 + 现场 DJ 中文字幕工具。

- **v0.3.5 翻译极速恢复 & DX12 零微卡顿 & RTX CUDA 加速**：移除导致翻译慢 4~6 倍的 `--poll 0` 睡眠限速与低优先级/绑核限制，恢复 `llama-server` 120–160 ms 秒翻速度；移除透明悬浮条的 60Hz 透明度渐变动画与 `QGraphicsDropShadowEffect`，无字幕时彻底隐藏避免阻塞 DX12 MPO / DWM 合成；高级设置开放翻译后端切换（`Vulkan` / `CUDA 12` / `CPU`）与语音识别设备切换（`auto` / `cuda` / `cpu`），并附带一键 **`Enable-GPU-ASR.bat`** 自动部署 CUDA 12 + cuDNN 9 与 `sherpa-onnx +cuda` 轮子（无需手动安装 CUDA Toolkit）。

- **独立无黑框 `NBA2K27-Subtitles.exe` + 比赛控制台**：双击自带金色 `2K` 图标的 **`NBA2K27-Subtitles.exe`** 即可直接打开深色「NBA 2K27 比赛控制台」，**彻底告别黑色终端窗口**（原终端启动/热词/连接日志全部收入控制台内的「系统状态」流）。支持**赛前手选主客队**或**全自动零操作识别对阵**：开打自动在 `logs/games/` 下为每一局单独生成 `日期_时间_客队_vs_主队.log`，连续打多局自动归档换新文件，并后台零停顿把 Parakeet BPE 球星热词精准聚焦到当前交战的两支球队名单！
- **Phase 2 纯净干声直连（零欢呼干扰 + 负延迟预缓冲）**：内置 48 KB 零依赖 XAudio2.9 只读桥接 DLL（`tools/xaudio2_bridge/xaudio2_9redist.dll`），直接从 NBA 2K27 内部混音管线分离 **`S8` 100% 纯净解说干声**与 **`S5` 100% 纯净现场 DJ / PA 干声**（彻底剥离球馆欢呼、音乐与球鞋摩擦声）；未安装桥接 DLL 时自动无缝回落到 WASAPI 回环监听。
- **解说 + 现场 DJ 独立双轨 HUD**：底部暖金条显示 **转播解说（S8）**，顶部青蓝 `[现场DJ]` 胶囊条独立显示 **球馆 PA / DJ 播报（S5）**，互不顶替、互不遮挡，支持独立拖动定位、独立开关，并同步支持 OBS 浏览器源（`http://127.0.0.1:8765`）双轨渲染。
- **本地干声 SQLite 秒出缓存 + 0 ms 确定性精译 + 智能自愈**：每段纯净干声自动计算静音裁剪后的双哈希并存入 `<models_dir>/commentary_cache.sqlite3`，重复出现的解说台词与 DJ 播报 **<1 ms ⚡秒出**；分差（`By 7` → `领先7分`）、报分（`72.` → `72分`）、持球/换人短句直出零幻觉，旧版本缓存坏译文也会在命中时自动纠错覆写。
- **纯本地离线、零 API 费用、无需预装 Ollama / LM Studio**：内置自动下载与托管 `llama-server`（Vulkan GPU）+ `Qwen2.5-3B / 7B Q4_K_M` + `Parakeet TDT 0.6B v2 (int8)` + `Silero VAD`（均内置国内镜像加速，模型默认存放于软件目录 `models/` 下，不占 C 盘）。
- **NBA 专精词典 + 复古赛季热词**：内置 30 支球队、现役/历史球星、**2003-04 赛季 29 队分队名单包**、2K 解说员、Parakeet BPE 双队热词偏置，以及 MyCareer 自建球员自定义译名。

---

## 快速开始（Windows 10 / 11）

### 1. 环境要求
- Windows 10 / 11（64 位）
- Python 3.10 ~ 3.12（安装时勾选 `Add Python to PATH`）
- 推荐 NVIDIA / AMD 独立显卡（支持 Vulkan，如 RTX 5070 Ti 16GB）

### 2. 启动字幕程序与比赛控制台
1. 直接双击 **`NBA2K27-Subtitles.exe`**（无黑色命令行窗口，首次解压运行会自动弹出一次安装窗口配置 `.venv` 依赖并自动关闭，之后每次双击直接静默弹出比赛控制台；如需终端调试仍可运行 `Launch-2K27-Subtitles.bat`）。
2. 首次启动会自动弹窗提示下载离线模型与内置 `llama-server`（默认保存在软件目录下的 `models/`，也可自定义选 D/E/F 盘）；也可提前双击 **`Download-Models.bat`** 在终端完成下载。
3. 启动后会直接打开 **「NBA 2K27 比赛控制台」**（关闭窗口仅最小化到右下角 `2K` 托盘图标，双击托盘随时重新打开）：
   - **手动赛前建局**：选择「客队」与「主队」→ 点击 **「开始新比赛（新建日志）」**，立刻生成本局专属 `logs/games/日期_客队_vs_主队.log` 并将热词聚焦到这两队。
   - **全自动零操作（默认开启）**：直接进游戏开打，程序会自动新建单局日志、从赛前开场白与现场 DJ 播报中自动识别主客队并重命名日志、自动切换双队聚焦热词；打完一局开下一局时自动归档上一局并创建新日志！
   - 控制台下方实时滚动显示本局解说、现场 DJ 与系统状态记录（支持筛选），可一键打开本局日志或日志文件夹。

### 3. 开启 Phase 2 纯净干声直连（强烈推荐，仅限离线无 EAC 模式）
1. 双击 **`tools\xaudio2_bridge\Install-XAudio2-Bridge.bat`**（或右键托盘图标 → **「XAudio2 纯净干声桥接 → 一键安装 / 升级干声桥接 DLL」**）。
2. 输入游戏目录（默认自动检测 `G:\SteamLibrary\steamapps\common\NBA 2K27`），脚本会自动备份官方原版为 `xaudio2_9redist_orig.dll` 并部署生产版桥接 DLL。
3. 先保持字幕程序运行，再启动离线 NBA 2K27，托盘状态会自动变为 **「XAudio2 纯净干声已连接」**，底部解说角标会显示 **`干声 0.2s`** / **`⚡秒出`**，顶部独立弹出 **`[现场DJ]`** 青蓝字幕条！
4. 如需游玩线上模式或恢复官方文件，运行 **`tools\xaudio2_bridge\Uninstall-XAudio2-Bridge.bat`** 即可一键还原。

### 4. 游戏内最佳实践
- 将 NBA 2K27 显示模式设为 **「全屏无边框窗口（Fullscreen Windowed / Borderless）」**，双轨悬浮 HUD 即可无遮挡叠在游戏画面上方。
- 安装 XAudio2 干声桥接后，**不再需要为了识别率把球馆观众音效调小**，可以放心享受 100% 原汁原味的球馆氛围！

---

## 命令行与离线回放测速

```bash
# 查看依赖、XAudio2 桥接、模型与配置状态
python -m nba2k_subtitles doctor

# 列出 Windows WASAPI 扬声器回环设备
python -m nba2k_subtitles devices

# 预先下载全部离线模型（可选 --model-preset qwen2.5-7b-q4 进一步提升翻译质量）
python -m nba2k_subtitles download

# 启动双轨透明悬浮 HUD（默认命令）
python -m nba2k_subtitles hud

# 无界面命令行监听（同时提供 OBS 双轨网页源 http://127.0.0.1:8765）
python -m nba2k_subtitles live

# 用一段录好的 2K 实况 WAV 音频模拟真实延迟并输出毫秒级拆解报告
python -m nba2k_subtitles replay path/to/nba2k_clip.wav
```

---

## 项目结构

```text
2k27Subtitles/
├── data/
│   ├── nba_glossary.json               # NBA 30 队、球星、解说员、术语、音近纠错与零延迟金句库
│   └── seasons/2003_04.json            # 2003-04 赛季 29 队完整球星与教练名单包
├── tools/xaudio2_bridge/               # Phase 2 XAudio2.9 纯净干声桥接 DLL (C++源码 + 预编译48KB DLL + 一键安装/卸载脚本)
├── src/nba2k_subtitles/
│   ├── config.py                       # 配置管理（自动优先 XAudio2 干声 + 独立 PA/DJ HUD 配置）
│   ├── types.py                        # SubtitleEvent、SubtitleChannel (COMMENTARY/PA_DJ) 与 HybridArbiter
│   ├── glossary.py                     # NBA 纠错、赛季包加载、BPE 热词导出、动态极简提示词注入
│   ├── assets.py                       # 内置模型与 llama-server 自动下载器（国内镜像 + 断点续传）
│   ├── cache/
│   │   └── dry_stem_cache.py           # 本地 SQLite 干声双哈希缓存（静音裁剪 + 音量归一化，重复 <1ms 秒出）
│   ├── audio/
│   │   ├── capture.py                  # WASAPI 回环（未连 XAudio2 时自动兜底）、WAV 离线回放
│   │   └── vad_asr.py                  # Silero VAD 切句 + Parakeet TDT 0.6B ASR (含 BPE 热词偏置)
│   ├── translate/
│   │   ├── llama_server.py             # 内置 llama-server 子进程托管
│   │   └── translator.py               # 金句直出 + LRU 缓存 + 过期丢弃队列 + 本地 LLM 翻译
│   ├── providers/
│   │   ├── xaudio2_provider.py         # Phase 2 命名管道服务端、48k→16k 重采样、长段能量波谷流式切分
│   │   ├── asr_provider.py             # 统一 Phase 1 + Phase 2 引擎（共享单实例 ASR 与 LLM，自动切换）
│   │   └── fingerprint_stub.py         # 兼容声学指纹查表接口预留
│   ├── pipeline.py                     # 流水线协调器与延迟统计
│   └── ui/
│       ├── hud.py                      # 双轨透明点击穿透 PySide6 HUD（底部解说 + 顶部现场DJ）+ 托盘设置
│       └── web_overlay.py              # 本地 HTTP + SSE 双轨字幕页（OBS 浏览器源）
└── tests/                              # 单元与端到端自动化测试
```
