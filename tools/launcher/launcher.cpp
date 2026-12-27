// Native windowless Windows GUI launcher for NBA 2K27 Subtitles.
//
// - Subsystem: Windows GUI (-mwindows), zero black cmd.exe window on normal launch.
// - Fast path (when .venv & core packages are ready):
//     Spawns `.venv\Scripts\pythonw.exe -m nba2k_subtitles hud` directly with
//     CREATE_NO_WINDOW | DETACHED_PROCESS and opens the PySide6 Match Console.
// - First-run path (freshly extracted release without .venv yet):
//     Runs `Launch-2K27-Subtitles.bat --setup-only` once so dependencies install
//     cleanly, then automatically launches the windowless Match Console.
// - Startup crash guard:
//     Watches the spawned pythonw.exe for 1.5s; if it exits early with non-zero
//     code, shows a friendly Chinese MessageBox pointing to logs\startup_error.log.

#ifndef UNICODE
#define UNICODE
#endif
#ifndef _UNICODE
#define _UNICODE
#endif

#include <windows.h>
#include <string>

static bool FileExistsW(const std::wstring& path) {
    DWORD attr = GetFileAttributesW(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) == 0);
}

static bool DirExistsW(const std::wstring& path) {
    DWORD attr = GetFileAttributesW(path.c_str());
    return (attr != INVALID_FILE_ATTRIBUTES) && ((attr & FILE_ATTRIBUTE_DIRECTORY) != 0);
}

static std::wstring GetAppDirW() {
    wchar_t buf[MAX_PATH * 4];
    DWORD len = GetModuleFileNameW(nullptr, buf, (DWORD)(sizeof(buf) / sizeof(buf[0])));
    if (len == 0 || len >= (sizeof(buf) / sizeof(buf[0]))) {
        return L".";
    }
    std::wstring full(buf, len);
    size_t pos = full.find_last_of(L"\\/");
    if (pos == std::wstring::npos) {
        return L".";
    }
    return full.substr(0, pos);
}

static bool IsVenvReadyW(const std::wstring& appDir) {
    const std::wstring pyw = appDir + L"\\.venv\\Scripts\\pythonw.exe";
    const std::wstring site = appDir + L"\\.venv\\Lib\\site-packages";
    return FileExistsW(pyw)
        && DirExistsW(site + L"\\PySide6")
        && DirExistsW(site + L"\\sherpa_onnx")
        && DirExistsW(site + L"\\httpx")
        && DirExistsW(site + L"\\psutil");
}

static void ShowErrorBox(const std::wstring& msg) {
    MessageBoxW(
        nullptr,
        msg.c_str(),
        L"NBA 2K27 实时解说中文字幕 — 启动提示",
        MB_OK | MB_ICONERROR
    );
}

static bool RunFirstTimeSetupW(const std::wstring& appDir) {
    const std::wstring batPath = appDir + L"\\Launch-2K27-Subtitles.bat";
    if (!FileExistsW(batPath)) {
        ShowErrorBox(
            L"未检测到运行环境 (.venv)，且缺少初始化脚本 Launch-2K27-Subtitles.bat。\n\n"
            L"请确认已完整解压压缩包后再双击 NBA2K27-Subtitles.exe。"
        );
        return false;
    }

    // Run cmd.exe /c ""batPath" --setup-only" with a visible setup console once.
    std::wstring cmdLine = L"cmd.exe /c \"\"" + batPath + L"\" --setup-only\"";
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi{};
    std::wstring mutableCmd = cmdLine;

    BOOL ok = CreateProcessW(
        nullptr,
        &mutableCmd[0],
        nullptr,
        nullptr,
        FALSE,
        0,
        nullptr,
        appDir.c_str(),
        &si,
        &pi
    );
    if (!ok) {
        ShowErrorBox(
            L"无法启动首次环境安装程序 (cmd.exe)。\n\n"
            L"请尝试手动双击一次 Launch-2K27-Subtitles.bat 完成依赖安装。"
        );
        return false;
    }

    WaitForSingleObject(pi.hProcess, INFINITE);
    DWORD exitCode = 1;
    GetExitCodeProcess(pi.hProcess, &exitCode);
    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return exitCode == 0;
}

static void ConfigurePythonEnvW(const std::wstring& appDir) {
    const std::wstring srcDir = appDir + L"\\src";
    wchar_t existing[32768];
    DWORD n = GetEnvironmentVariableW(L"PYTHONPATH", existing, (DWORD)(sizeof(existing) / sizeof(existing[0])));
    if (n > 0 && n < (sizeof(existing) / sizeof(existing[0]))) {
        std::wstring combined = srcDir + L";" + std::wstring(existing, n);
        SetEnvironmentVariableW(L"PYTHONPATH", combined.c_str());
    } else {
        SetEnvironmentVariableW(L"PYTHONPATH", srcDir.c_str());
    }
    SetEnvironmentVariableW(L"PYTHONUTF8", L"1");
    SetEnvironmentVariableW(L"QT_ENABLE_HIGHDPI_SCALING", L"1");
}

int WINAPI wWinMain(HINSTANCE, HINSTANCE, PWSTR, int) {
    const std::wstring appDir = GetAppDirW();

    if (!IsVenvReadyW(appDir)) {
        if (!RunFirstTimeSetupW(appDir)) {
            return 1;
        }
    }

    const std::wstring pyw = appDir + L"\\.venv\\Scripts\\pythonw.exe";
    if (!FileExistsW(pyw)) {
        ShowErrorBox(
            L"未找到虚拟环境解释器 (.venv\\Scripts\\pythonw.exe)。\n\n"
            L"请先安装 Python 3.10 ~ 3.12 (64-bit，勾选 Add Python to PATH)，\n"
            L"然后重新双击 NBA2K27-Subtitles.exe 或运行一次 Launch-2K27-Subtitles.bat。"
        );
        return 1;
    }

    ConfigurePythonEnvW(appDir);

    std::wstring cmdLine = L"\"" + pyw + L"\" -m nba2k_subtitles hud";
    std::wstring mutableCmd = cmdLine;

    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESHOWWINDOW;
    si.wShowWindow = SW_HIDE;

    PROCESS_INFORMATION pi{};
    const DWORD flags = CREATE_NO_WINDOW | DETACHED_PROCESS;

    BOOL ok = CreateProcessW(
        pyw.c_str(),
        &mutableCmd[0],
        nullptr,
        nullptr,
        FALSE,
        flags,
        nullptr,
        appDir.c_str(),
        &si,
        &pi
    );
    if (!ok) {
        ShowErrorBox(
            L"启动比赛控制台失败（无法运行 .venv\\Scripts\\pythonw.exe）。\n\n"
            L"如杀毒软件拦截了程序，请放行本目录后重试；也可双击 Launch-2K27-Subtitles.bat 查看详细日志。"
        );
        return 1;
    }

    // Wait briefly to catch immediate startup errors (e.g. broken .venv or missing DLL).
    DWORD waitRes = WaitForSingleObject(pi.hProcess, 1500);
    if (waitRes == WAIT_OBJECT_0) {
        DWORD exitCode = 0;
        GetExitCodeProcess(pi.hProcess, &exitCode);
        CloseHandle(pi.hThread);
        CloseHandle(pi.hProcess);
        if (exitCode != 0) {
            std::wstring msg =
                L"NBA 2K27 比赛控制台在启动时异常退出（退出码 " + std::to_wstring(exitCode) + L"）。\n\n"
                L"请查看目录中的 logs\\startup_error.log，或删除 .venv 文件夹后重新双击本程序修复环境。";
            ShowErrorBox(msg);
            return (int)exitCode;
        }
        return 0;
    }

    CloseHandle(pi.hThread);
    CloseHandle(pi.hProcess);
    return 0;
}
