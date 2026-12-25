# XAudio2.9 纯净干声桥接组件（Phase 2 / 离线单机专享）

本目录提供 NBA 2K27 第二阶段的核心组件：`xaudio2_9redist.dll`（48 KB，零外部依赖，仅导入 `KERNEL32.dll` 和 `msvcrt.dll`）。

## 工作原理

- 游戏进程启动时会加载 `<NBA 2K27>\data\xaudio2_9redist.dll`。
- 桥接 DLL 加载官方原版备份 `xaudio2_9redist_orig.dll` 并原样转发全部 7 个导出函数，**绝不修改任何游戏音频采样、声道或内存**。
- 只读挂载 XAudio2.9 的 `IXAudio2::CreateSubmixVoice` / `CreateSourceVoice` / `IXAudio2SourceVoice::SubmitSourceBuffer`：
  - 自动识别 **`S8`（唯一单声道直连 Mastering 的子混音）= 100% 纯净解说干声**
  - 自动识别 **`S5`（首条双声道连向 S2 的子混音）= 100% 纯净现场 DJ / PA 干声**
- 通过 4 MB 无锁环形缓冲区 + 异步后台线程将纯净 48kHz PCM16 干声推送到命名管道 `\\.\pipe\nba2k27_commentary_pcm`，由字幕端实时识别、翻译，并自动写入本地 SQLite 干声缓存（下次重复听到同一句解说/DJ <1ms 秒出）。
- 若字幕程序未启动，环形缓冲区直接静默丢弃数据，对游戏帧率与音效零影响。

## 一键安装 / 升级 / 卸载

- **安装或从探针版升级**：双击 `Install-XAudio2-Bridge.bat`
  - 若游戏目录已有官方备份 `xaudio2_9redist_orig.dll`（例如此前安装过 `v0.1.8/v0.1.9-probe`），脚本会自动**保留原版备份**并直接替换为生产版桥接 DLL。
  - 若是首次安装，脚本会自动将官方 `xaudio2_9redist.dll` 备份为 `xaudio2_9redist_orig.dll`。
- **一键卸载（恢复官方原版）**：双击 `Uninstall-XAudio2-Bridge.bat`
  - 恢复官方 `xaudio2_9redist.dll` 并清理桥接文件。

> **重要提示**：本桥接 DLL **仅限离线单机（无 EasyAntiCheat）模式使用**。如需进入在线模式或开启反作弊，请先运行 `Uninstall-XAudio2-Bridge.bat` 恢复官方原版。

## 高级环境变量（可选）

若未来游戏大版本更新导致子混音编号变动，可通过环境变量手动指定：
- `NBA2K_COMM_SUBMIX=8`（强制指定解说子混音 ID）
- `NBA2K_PA_SUBMIX=5`（强制指定现场 DJ 子混音 ID）
- `NBA2K_BRIDGE_LOG=1`（开启调试日志，写入游戏目录下 `xaudio2_bridge.log`）

## 从源码重新编译（Linux MinGW-w64）

```bash
./tools/xaudio2_bridge/build.sh
```
