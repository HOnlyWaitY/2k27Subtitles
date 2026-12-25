# NBA 2K27 XAudio2.9 Offline Voice Probe

仅用于 **单机离线（关闭 Easy Anti-Cheat）** 诊断测试，完全只读，不修改游戏声音、不修改游戏内存、不影响正常游玩。

## 测试目的

验证 `NBA2K27.exe` 在向微软 `data\xaudio2_9redist.dll` 提交音频时，是否将**解说（Commentary）**与**观众欢呼/球馆音效（Crowd/SFX）**分成了独立的 `SourceVoice` 或 `SubmixVoice`：

- **如果分轨**：后续可直接截获 **100% 零球馆噪音的纯净解说干声** + **精确句首句尾边界** + **干声指纹 0ms 查表缓存**。
- **如果引擎提前软混成一条总轨**：1 分钟即可证伪止损，转而专注优化实时降噪与流式 ASR。

## 使用步骤（3 分钟完成）

1. **确保 NBA 2K27 已完全关闭**。
2. 双击 **`Install-XAudio2-Probe.bat`**（会自动将原版微软 `data\xaudio2_9redist.dll` 安全备份为 `data\xaudio2_9redist_orig.dll`，再放入探针 DLL）。
3. 用你的 **无 EAC 离线方式** 启动 NBA 2K27，进入一场快速比赛 / MyCareer，打 **约 2 分钟**（让解说正常说几轮话）。
4. **关键一步**：暂停进游戏里的 **音频设置（Audio Settings）**，把 **解说音量（Commentary Volume）** 滑块动一下（例如 `100 -> 50 -> 100`），这样探针日志会立刻记录是哪一个 `SubmixVoice` 响应了解说音量！
5. 退出游戏，把游戏根目录生成的：
   - `xaudio2_probe.log`
   发回来分析；同时你可以直接双击试听 `xaudio2_probe_wavs\` 里的几段短 `.wav` 样本，听听是不是纯净解说干声！
6. 测完随时双击 **`Uninstall-XAudio2-Probe.bat`**，一键恢复 100% 原版 `xaudio2_9redist.dll`。
