# Windows 开发环境

更新于 2026-12-02。Windows PowerShell 是 Android 开发和构建的默认终端。

## 工位 PC Windows 环境

| 工具 | 初始化时已安装或已验证版本 | 工位 PC 位置 |
| --- | --- | --- |
| Android Studio | Rabbit 2 2026.2.2 Patch 3，构建号 `AI-262.10968.63.2622.17032966` | `%LOCALAPPDATA%\Programs\android-studio` |
| Eclipse Temurin JDK | 21.0.13.1+2 | 用户级 `JAVA_HOME` |
| Gradle | 8.13 | `%LOCALAPPDATA%\Programs\Gradle\gradle-8.13` |
| Android SDK Command-line Tools | 22.0 | `%ANDROID_HOME%\cmdline-tools\latest` |
| Android SDK Platform 与 Build Tools | API 36 rev 2，Build Tools 35.0.0 | 用户级 `ANDROID_HOME`，默认位置 `%LOCALAPPDATA%\Android\Sdk` |
| Platform Tools 与 Android Emulator | 37.0.3，37.3.10 | SDK 下的 `platform-tools` 与 `emulator` |
| Git 与 GitHub CLI | 已用于连接私有项目仓库 | PowerShell 中使用 `git`、`gh` |

工位 PC 的临时样例使用 AGP 8.13.2、Kotlin 2.2.21、Jetpack Compose 和 CameraX 1.5.3。样例通过构建、安装、启动和 CameraX 取帧验证。模拟器为 Pixel 5（`FrameMate_API36`），使用 API 36 AOSP x86_64 rev 2，WHPX 可用。

## 个人 PC Windows 环境

个人 PC 使用 Windows 11 家庭版 x64（内部版本 26200）。未安装的 Android 工具按工位 PC 的版本对齐，已有 Oracle JDK 21 用于 Gradle 构建。Android Studio 使用随 IDE 安装的运行时。导入正式工程时，在 IDE 中为 Gradle 选择个人 PC 的 JDK 21。

| 工具或设置 | 个人 PC 配置 |
| --- | --- |
| Android Studio | Rabbit 2 2026.2.2 Patch 3，已核对构建号 `AI-262.10968.63.2622.17032966`。使用官方 Windows ZIP 安装到 `%LOCALAPPDATA%\Programs\android-studio`。 |
| JDK | Oracle JDK 21.0.10+8，沿用系统级 `JAVA_HOME=C:\DevTools\jdk-21` |
| Gradle | 项目约定使用 Wrapper 8.13，临时 Wrapper 已在 Oracle JDK 21 上启动。已有的 9.1.0 是其他项目的本地缓存，可以与 8.13 共存。 |
| Android SDK 路径 | 用户级 `ANDROID_HOME=%LOCALAPPDATA%\Android\Sdk` |
| Android SDK Command-line Tools | 22.0，位于 `%ANDROID_HOME%\cmdline-tools\latest` |
| Android SDK Platform 与 Build Tools | API 36 rev 2，Build Tools 35.0.0 |
| Platform Tools 与 Android Emulator | 37.0.3，37.3.10，位于 SDK 下的 `platform-tools` 与 `emulator` |
| 系统镜像与 AVD | Android 16（API 36）AOSP x86_64 rev 2。已创建 Pixel 5（`FrameMate_API36`），后置 VirtualScene，前置关闭。 |
| Windows 虚拟化 | `emulator -accel-check` 返回 WHPX 可用。模拟器启动日志确认加速生效，ADB 读到 `sys.boot_completed=1` 和 API 36。 |
| 用户级 `Path` | 已追加 SDK 下的 `cmdline-tools\latest\bin`、`platform-tools`、`emulator` |
| Git 与 GitHub CLI | Git 2.54.0.windows.1，GitHub CLI 2.100.0 |
| WSL2（后端可选） | 已有 Ubuntu 24.04，Python 3.12.3 |

个人 PC 已用仓库外的临时样例验证 Oracle JDK 21、Wrapper 8.13、AGP 8.13.2、Kotlin 2.2.21、Compose UI 1.9.4 和 CameraX 1.5.3。运行 `.\gradlew.bat assembleDebug` 构建成功，APK 经 ADB 安装并启动，CameraX 从后置虚拟相机收到 `640 × 480` 帧。

正式 Android 工程已固定依赖版本并加入 Wrapper 8.13。两台电脑使用各自的 JDK 21 启动仓库中的 `gradlew.bat`。本次正式工程在个人 PC 完成构建与 API 36 模拟器验收。

## 新终端检查

```powershell
$env:JAVA_HOME
$env:ANDROID_HOME
java -version
sdkmanager --version
sdkmanager --list_installed
adb version
emulator -version
emulator -accel-check
emulator -list-avds
git status --short --branch
```

Codex 或其他长期运行的进程可能沿用安装前的环境。若检查时变量为空或命令未找到，可在当前 PowerShell 会话加载用户级设置。

```powershell
$jdk = [Environment]::GetEnvironmentVariable('JAVA_HOME', 'User')
if (-not $jdk) {
    $jdk = [Environment]::GetEnvironmentVariable('JAVA_HOME', 'Machine')
}
if ($jdk) {
    $env:JAVA_HOME = $jdk
}
$env:ANDROID_HOME = [Environment]::GetEnvironmentVariable('ANDROID_HOME', 'User')
$toolPaths = @(
    "$env:JAVA_HOME\bin"
    "$env:ANDROID_HOME\cmdline-tools\latest\bin"
    "$env:ANDROID_HOME\platform-tools"
    "$env:ANDROID_HOME\emulator"
)
$env:Path = ($toolPaths + $env:Path) -join ';'
```

正式工程使用仓库根目录的 Gradle Wrapper。

工位 PC 的样例曾在依赖下载时遇到握手失败，使用进程级代理后通过。个人 PC 首次通过代理下载 Maven Central 依赖时超时，改用直连后构建成功。两台电脑按实际网络选择本次构建的连接方式。

## 正式 Android 工程

应用支持 Android 10（API 29）及以上。使用 JDK 21、SDK 36 和仓库中的 Gradle 8.13。从仓库根目录构建、运行单元测试和安装到指定模拟器：

```powershell
.\gradlew.bat :app:assembleDebug :app:testDebugUnitTest
adb -s emulator-5554 install -r app/build/outputs/apk/debug/app-debug.apk
adb -s emulator-5554 shell am start -n cn.framemate/.MainActivity
```

调试包默认连接模拟器宿主机的 `http://10.0.2.2:8000`。手动验收时运行 `python tests/integration/framing_contract.py mock --case landscapeLeft`，同意协议和上传授权，再打开设置中的「云端推理」与相机中的「AI」。断开替身后仍可拍摄、编辑和保存。USB 真机开发时可用 `-PframeMateDebugEndpoint=http://127.0.0.1:8000` 构建配合 adb reverse。发布构建默认离线，可在部署后通过 `-PframeMateEndpoint=https://主机名` 指定 HTTPS 服务。

### 三层验证

| 层级 | 位置 | 内容 |
| --- | --- | --- |
| 单元 | `app/src/test/` | 协议解码、退避、授权队列、视场变换、参数与编辑历史。 |
| 设备集成 | `app/src/androidTest/` | 真实 Android 图像解码、分割与渲染、帧编码、草稿及 MediaStore 事务。 |
| 端到端 | `tests/e2e/android_phase_one.py` | 在模拟器操作真实权限弹窗、虚拟相机、照片选择器、编辑器与相册，测量替身接收当前帧的时序。 |

在专用 API 36 AOSP 模拟器运行下列命令。验收包使用独立包名 `cn.framemate.acceptance`。脚本在本机 8000 端口启动冻结契约替身，临时切换模拟器方向与飞行模式，结束时卸载本次测试包。请先退出占用 8000 端口的手动替身。

```powershell
$env:ANDROID_SERIAL = 'emulator-5554'
.\gradlew.bat -PacceptanceApp :app:assembleDebug :app:connectedDebugAndroidTest
python -m venv build/acceptance-python
.\build\acceptance-python\Scripts\python.exe -m pip install -r tests/e2e/requirements.txt
.\build\acceptance-python\Scripts\python.exe tests/e2e/android_phase_one.py --serial emulator-5554
```

### 真机前 A09–A11 对照验收

两版使用相同的 API 36 专用 AVD、后置相机图像和脚本。基线使用 A08 提交 `86097ae` 的验收 APK。新版使用当前源码的验收 APK。脚本每次全新安装独立包名，保留各自的截图和操作记录。

**构建两个验收包。** 从新版仓库根目录运行。以下示例将基线源码和产物放在忽略的 `build` 目录，当前工作树可以继续开发。已有对应版本的基线 APK 时可直接使用它。

```powershell
$comparison = New-Item -ItemType Directory -Force build/prephone
$baseArchive = Join-Path $comparison.FullName 'a08-source.zip'
$baseSrc = Join-Path $comparison.FullName 'a08-source'
$baseApk = Join-Path $comparison.FullName 'baseline.apk'
git archive --format=zip "--output=$baseArchive" 86097ae
Expand-Archive -LiteralPath $baseArchive -DestinationPath $baseSrc -Force
& "$baseSrc\gradlew.bat" -p $baseSrc -PacceptanceApp :app:assembleDebug
Copy-Item -LiteralPath "$baseSrc\app\build\outputs\apk\debug\app-debug.apk" -Destination $baseApk
.\gradlew.bat -PacceptanceApp :app:assembleDebug :app:testDebugUnitTest
```

**固定相机输入。** 在终端一从仓库根目录启动专用 AVD，确保该 AVD 和所选控制台端口已空闲。两版都使用示例作品中的火箭照片。启动参数仅覆盖本轮后置相机输入；`-no-snapshot` 避免载入或保存其他相机配置的快速启动快照。[Android Emulator 命令行参数](https://developer.android.com/studio/run/emulator-commandline#common)

```powershell
$photo = (Resolve-Path app/src/main/assets/examples/rocket.jpg).Path
& "$env:ANDROID_HOME\emulator\emulator.exe" -avd FrameMate_API36 -port 5554 -no-snapshot -camera-back "imagefile:$photo"
```

**回放并比较。** 在终端二从同一仓库根目录运行。确认 ADB 显示目标模拟器、`sys.boot_completed` 返回 `1`，并复用上一节安装的 Python 测试环境。测试设备需可联网至宿主机回环替身，8000 端口空闲，且没有预装的 `cn.framemate.acceptance`。

```powershell
$env:ANDROID_SERIAL = 'emulator-5554'
adb devices -l
adb -s $env:ANDROID_SERIAL shell getprop sys.boot_completed
$py = (Resolve-Path build/acceptance-python/Scripts/python.exe).Path
& $py tests/e2e/android_prephone.py --serial $env:ANDROID_SERIAL --baseline --apk build/prephone/baseline.apk
& $py tests/e2e/android_prephone.py --serial $env:ANDROID_SERIAL
.\gradlew.bat -PacceptanceApp :app:connectedDebugAndroidTest
```

- A09 的 JVM 测试用相同的横、纵序列回放逐帧基线和连续提示。可在 `app/build/test-results/testDebugUnitTest/` 的 `ContinuousGuidanceTest` 报告查看反向、错误可拍和响应滞后计数。
- A11 的 `build/prephone/{baseline,candidate}/capture.json` 和 `import.json` 记录从相机页开始的操作顺序。截图覆盖常规取景、调色及 720 × 1280、密度 320、字号 1.3 倍的竖横屏。新版另外复验取消导入、强停恢复、蒙版、强度撤销与保存返回；设备集成测试在真实天空和湖面素材上检查范围内外像素。
- A10 在新版流程中执行本机锁定、重选、取消和云端抑制，比较同一静态场景的帮拍与普通 PNG。结果保存在 `build/prephone/candidate/reference.json`，包括全图、标记附近和提示区的像素差异。已知平移与镜像方向由固定帧测试覆盖。
- 脚本退出时恢复模拟器先前的尺寸、密度、方向与字体设置，并清理本次安装记录的导出和验收包。失败截图和 UI 层级保存在对应版本的证据目录。第一阶段离线、权限及协议异常回归仍使用上一节的 `android_phase_one.py`。

第二轮沿用上述工具。方向冲突序列在 `ContinuousGuidanceTest`，新版 `android_prephone.py` 还会核对小屏横竖屏入口的可见宽度、实际点按和设置往返。要单独复查冷启动及反复切页，可指定同一模拟器和待测验收 APK，脚本会检查每次返回后的快门及进程标识。

```powershell
& $py tests/e2e/android_prephone.py --serial $env:ANDROID_SERIAL --apk app/build/outputs/apk/debug/app-debug.apk --settings-cycles 6
```

同一台 Windows 电脑上的 API 35、36 AOSP x86_64 rev 2 均出现过 App 原生崩溃。API 35 四核 Pixel 5 配置也跑通过两条完整操作脚本。A14 已用该配置完成系统相机和新旧 App 对照。异机复跑时使用相同 APK、镜像与操作序列，记录实际退出的进程及首次失败位置。两版 APK 的 SHA-256 和独立复验步骤见排查记录。[A12、A13 验收](../agents-log/12-02-03-取景提示与小屏复验.md) · [A14 排查记录](../agents-log/12-02-04-模拟器崩溃归因.md)
