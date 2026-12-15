# 安卓手机与模拟器环境

核对于 2026-12-01。当前可用设备为 Windows 上的 Android 模拟器，真机验收待安排。

## 真实安卓手机

待实测

## 模拟器

| 项目 | 配置 |
| --- | --- |
| AVD | `FrameMate_API36` |
| 设备配置 | Pixel 5 |
| 系统镜像 | Android 16（API 36），AOSP x86_64，修订版 2 |
| Windows 虚拟化 | `emulator -accel-check` 显示 WHPX 可用 |
| 摄像头 | AVD 默认启用后置模拟相机，前置未配置。CameraX 临时样例通过虚拟场景收到 `640 × 480` 帧。 |

可从 Android Studio 的 Device Manager 启动，或通过 PowerShell 操作。将 APK 路径替换为本次构建产物。若连接多台设备，先用 `adb devices -l` 确认序列号，再用 `adb -s <序列号> install -r <APK路径>` 指定目标。

```powershell
emulator -avd FrameMate_API36
# 模拟器启动后，在另一个 PowerShell 终端运行
adb devices -l
adb install -r "C:\path\to\app-debug.apk"
```

正式 App 的 Pixel 5 / API 36 验收覆盖虚拟后摄、横竖屏和方形画幅、系统选图与相册导出。命令见 [Windows 三层验证](windows-environment.md#三层验证)。
