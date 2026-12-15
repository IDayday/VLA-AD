# FrameMate 端云接口 v1

**冻结版本 v1.0.0，2026-12-01。** Android 和 PPU 服务均以本目录交付。HTTP 方法、字段类型、枚举、状态码及可复制的响应以 [OpenAPI 定义](openapi-v1.json) 为准。坐标、时序和数据生命周期以本文为准。两份文件在同一变更中维护。[功能需求](../requirements/framemate-functional-requirements.md) · [两端工作包](../WBS.md)

## 分工

| 能力 | Windows 开发的 Android App | PPU 上的服务 |
| --- | --- | --- |
| 相机与取景 | Kotlin、Jetpack Compose、CameraX。取帧、统一视场与方向、限频，绘制并平滑建议。使用 Camera2 能力查询与拍摄结果回读。 | Python 3.12、FastAPI/Uvicorn、镜像自带 PPU PyTorch。内存解码，常驻 UNIC 从候选框选出目标，另做场景与取景质量判断。 |
| 风格与拍摄目标 | 以场景在本地选择三套方案，分别给出快门时间（µs）、ISO、白平衡（K）和光圈（f 值）目标。预览应用滤镜，快门前按设备能力下发、回读。固定光圈显示等效景深参考，手动曝光不可用时采用自动曝光。 | 一次取景分析返回人像、风光、夜景或微距，供本地选取对应方案。 |
| 一句话调色 | 本机语音转文字，文字/快捷指令共用解析器。全图调整直接渲染，局部调整在缩小的图上求语义蒙版并按方向、尺寸映射回原片。相同素材可复用蒙版，按真机耗时选择工作分辨率。图层可回放、删除、撤销与重做。 | 线上接口只处理实时取景帧。 |
| 作品与设置 | 原片、导入照片、示例、语音、指令、蒙版、草稿、作品、导出文件和权限状态均留在本机。系统语音能力须可离线工作，缺失时提供文字和快捷指令。 | 返回当前帧的建议，完成后释放请求数据。 |

Android 使用 [两台 Windows 已验证的工具链](../windows-environment.md)。PPU 复用 [DSW 环境与现有 UNIC 单帧入口](../backend-environment.md)。首版走离线路径。Windows 开发构建可连接本机替身，后续联网版本切换服务基址时沿用同一客户端。

### 面向 GPT / Codex 的技术选择

| 位置 | 选择 | 单端如何发现问题 |
| --- | --- | --- |
| Android | 以 Kotlin、Compose 和 Gradle Kotlin DSL 编写，使用 CameraX 接入原生相机。OkHttp 发送 JPEG，`kotlinx.serialization` 将两个成功分支解码为不同的 Kotlin 类型。 | 坐标、权限队列和图层可做 JVM 单元测试。A01 在仓库根提供 `.\gradlew.bat :app:assembleDebug :app:testDebugUnitTest`，模拟器覆盖 UI 和真实 HTTP 客户端。[Kotlin 序列化](https://kotlinlang.org/docs/serialization.html) |
| PPU | 以 Python 3.12、PyTorch 复用既有模型代码。FastAPI 读原始请求流，Pydantic 定义响应，Uvicorn 提供 HTTP。服务收发与模型调用之间传递类型明确的结果。 | B01 在项目 Python 环境提供 `python -m pytest model-backend/tests`。用固定模型输出验证 HTTP 和错误，再在 DSW 上单独验真实推理。[FastAPI 原始请求](https://fastapi.tiangolo.com/advanced/using-request-directly/) |
| 两端之间 | 一次 HTTP 请求、一张 JPEG、一个 JSON 结果，使用 OpenAPI 3.1 描述。双方的传输类型均从同一份定义派生，测试工具直接读取其中的样例。 | 新会话可先运行下文的 `check`、`mock` 或 `probe`，从命令退出码、响应或界面状态复现偏差，再修改自己负责的模块。[OpenAPI 二进制数据约定](https://spec.openapis.org/oas/v3.1.1.html#working-with-binary-data) |

生产依赖的具体版本由 A01、B01 在各自已验证的环境中锁定。上表的 Gradle 和 pytest 命令是这两个包的交付入口。首包的独立契约工具现已可运行。

## 两个入口

| 调用方 | 方法与路径 | 输入 | 输出 |
| --- | --- | --- | --- |
| App 取景页 | `POST /v1/framing/analyze` | 必填 `X-Frame-Id`，`Content-Type: image/jpeg`，正文为一张 JPEG 的原始字节 | HTTP 200 为同一帧的成功建议或无建议结果。失败使用下表中的状态码。 |
| 部署探针、开发自检 | `GET /healthz` | 无正文 | 模型及场景分支可接单时为 200 `{"status":"ready"}`，尚未加载或不可用时为 503 `{"code":"unavailable"}`。 |

两个入口都在所列路径直接返回约定状态。验收以首个 HTTP 响应为准，307 等重定向视为路径不匹配。构图与场景分支完成模型加载及常用画幅预热后，服务才报告 `ready`。若预热期间 HTTP 入口已开放，就绪检查和合法取景请求均返回 503 及 `{"code":"unavailable"}`。

App 仅在联网版本、当前协议和上传同意均有效、云端推理与相机 AI 两个开关都开启、且取景页在前台时发帧。启动授权队列中的上传同意与设置中的主动开启是两个动作。App 恢复推理时直接发送新帧，就绪探针供服务侧和测试使用。

### 请求

- 每次发送生成一个小写 UUID v4 作为 `X-Frame-Id`。它只标识这一帧。服务端对 200 响应在 `frame_id` 原样回传，错误响应由同一 HTTP 调用关联。请求无查询参数。
- App 从相机取净预览画面，按当前可见视场、画幅、焦段裁剪，把像素转正，保持未镜像。横向 4:3、纵向 3:4 和方形 1:1 均用这套规则。按比例缩小并重新编码成 JPEG，去掉 EXIF、GPS、设备信息和叠加层。服务对携带 APP1（含 EXIF/XMP）、APP13 或 COM 段的 JPEG 返回 400。长边最多 **1280 px**，正文最多 **524288 字节（512 KiB）**，超限先降低质量或等比缩小。
- 服务端按实际解码宽高还原坐标。总字节数在接收期间计限，宽高在完整解码前检查。两端传输用 `image/jpeg`，将图像字节直接作为正文。响应一律为 `application/json`。真实远端连接使用 HTTPS，本机开发替身可使用 HTTP。

### 正常与无建议响应

| `status` | 必填字段 | App 行为 |
| --- | --- | --- |
| `ok` | `frame_id`、`status`、`box`、`direction`、`scene` | 当前帧有一个目标框。绘制框线和方向，`hold` 显示「可以拍摄」。按场景提供三套风格，保留用户主动选中的风格。 |
| `no_guidance` | `frame_id`、`status`、`reason` | 移除上一帧的建议框、方向和自动推荐。仅 `low_light` 与 `no_subject` 分别提示光线不足、未找到明确主体。`low_confidence` 静默退回基础取景线。 |

`scene` 的四个值为 `portrait`（人像）、`landscape`（风光）、`night`（夜景）、`macro`（微距）。能可靠取景的夜景正常返回 `night`。场景对应的三套风格为胶片低饱和、清透高对比、柔和氛围感。构图或场景任一结果不足以可靠推荐时，按原因返回 `no_guidance`。一张输入帧只走一次业务请求。

下面是共享样例 `landscapeLeft` 的响应。它的目标框越过左边界，未镜像的取景页提示向左移动。

```json
{
  "frame_id": "19d359b5-cbca-4d60-8e67-baf47821d318",
  "status": "ok",
  "box": {"left": -0.2, "top": 0.05, "right": 0.8, "bottom": 0.95},
  "direction": "left",
  "scene": "landscape"
}
```

### 坐标与方向

1. 唯一基准是**转正、未镜像且与可见取景同视场的上传 JPEG**。原点在左上，x 向右、y 向下。像素边界 `(0,0)`、`(宽,高)` 分别归一化为 `(0,0)`、`(1,1)`。四个坐标均为有限数，满足 `left < right`、`top < bottom`。负值或大于 1 均有效。PPU 撤销模型内部缩放、补边后再归一化，保留完整目标框。
2. `direction` 指向目标取景范围在该坐标系中的主移动方向，取 `left / right / up / down / hold`。服务端选择一个主方向或判定已经合适，手机使用返回值。越界部分由箭头和提示表达，绘制时才裁剪线条。框线平滑在同一视场内进行。
3. App 将坐标映射到预览内容矩形，考虑其平移和缩放。预览若水平镜像，框变换为 `(1-right, top, 1-left, bottom)`，同时互换左右提示，上下和 `hold` 保持原义。取景视场先在客户端对齐，镜像仅执行一次。[CameraX 输出坐标变换](https://developer.android.com/media/camera/camerax/transform-output)

上例镜像后的横向边界应为 `[0.2, 1.2]`，提示向右。把画面换成纵向或方形后，坐标分母始终是新 JPEG 的宽高。

### 错误、时限与恢复

错误正文统一为 `{"code":"…"}`。服务端将框架的参数校验、解码和模型错误映射到下表，客户端可直接复用失败分支。

| HTTP | `code` | 含义及动作 |
| --- | --- | --- |
| 400 | `invalid_frame_id`、`invalid_jpeg` | 标识缺失或非法、JPEG 为空、无法解码或含受限元数据。丢弃本帧。 |
| 413 | `frame_too_large` | 正文或解码尺寸超上限。后续帧缩小或降低编码质量。 |
| 415 | `unsupported_media_type` | 请求缺少或使用了错误的 Content-Type。客户端修正编码或请求头。 |
| 429 | `rate_limited` | 服务限流。响应带 `Retry-After` 正整数秒，App 等满后才发送新帧。 |
| 503 | `unavailable` | 模型尚未就绪或依赖暂不可用。退避后用新帧恢复。 |
| 504 | `inference_timeout` | 服务处理超时。丢弃当前结果，释放帧并退避。 |
| 500 | `internal_error` | 服务内部异常。与断连、非 JSON 网关错误一样进入暂时降级。 |

- **采样与过期。** 初始上限每秒 2 帧，同一时刻最多一个取景请求在途。忙时丢弃中间帧，下次发送最新帧。App 单次请求总时限 2500 ms，按本地单调时钟计时，采集至显示满 2500 ms 的结果同样丢弃。这些值是 v1 客户端预算，PPU 实测延迟由 B04 记录。
- **丢弃迟到结果。** 客户端保留取景轮次与在途 `frame_id`。变换镜头、画幅、显示方向、焦段或中止上传时，使旧轮次失效并清除建议。只接受当前轮次、当前请求、未超时且标识匹配的回包。关闭任一开关、同意失效或离开取景页时，立即停止采样发送并取消在途请求。
- **降级与恢复。** 断网通知到达即撤下 AI 建议。即使未及时收到系统通知，已显示建议也在对应帧的本地采集时刻起 3 秒内失效。收到格式错误的 200、非法框或未知必填枚举时丢弃结果。网络异常、限流、超时和低置信时保留取景线、手动风格、拍摄、编辑和保存能力。失败请求直接丢弃，暂时故障按 1、2、4、8 秒退避（上限 8 秒），同时遵守更长的 `Retry-After`。恢复联网且发送条件仍齐备时用新帧恢复，成功后重置退避。低光、无主体和低置信是有效的业务响应，可按正常采样节奏重新判断。

### 数据生命周期

帧只在客户端发送缓冲区、传输链路及服务的请求内存、解码缓冲区和推理张量中短暂存在。服务端在成功、异常、超时或客户端断开时停止接收和排队，结束或收尾已提交的计算后立即释放相关引用。HTTP 入口和反向代理均须关闭请求体落盘、缓存和正文日志。仅可记录不含图像的状态、耗时等运行指标。收到的取景帧禁止留样、用于训练或关联作品。后端开发和评测各自使用合成或另有使用权的样本。

## 两端如何独立开工

从仓库根目录运行[独立契约工具](../../tests/integration/framing_contract.py)，使用 Python 3.12 或更高版本。DSW 直接复用[已实测的预装依赖](../backend-environment.md#dsw-开工验证与复现条件)。复现 Windows 组合时，在独立测试虚拟环境运行 `python -m pip install -r tests/integration/requirements.txt`。以下三个命令共用冻结的输入和响应样例。

| 任务 | 命令 | 判断依据 |
| --- | --- | --- |
| 两端检查契约文件 | `python tests/integration/framing_contract.py check` | 离线核对 JPEG 和全部响应样例的类型、字段、帧标识与框边界次序。 |
| 1A 模拟 PPU | `python tests/integration/framing_contract.py mock --case landscapeLeft` | Windows 宿主机在回环端口 8000 检查真实 App 发来的 JPEG，并回传选定样例与请求中的 ID。模拟器连接 `http://10.0.2.2:8000`。每次调用显示一行状态，可核对关闭后无新请求。 |
| 1B 模拟手机 | `python tests/integration/framing_contract.py probe --base-url http://127.0.0.1:8000` | 在 DSW 对本机服务发合成帧，检查就绪、输出结构、ID 回传及非法输入。真实模型可对合成图返回任一合法业务结果。 |

Android 调试构建允许访问本机替身的 HTTP 地址，联网发布构建使用 HTTPS。C01 接入 USB 真机后，可用 `adb -s <序列号> reverse tcp:8000 tcp:8000` 将手机的回环端口转发至 Windows，再从调试 App 访问 `http://127.0.0.1:8000`。[模拟器宿主机地址](https://developer.android.com/studio/run/emulator-networking-address) · [Android 网络安全配置](https://developer.android.com/privacy-and-security/security-config)

1A 可换用 `--case lowConfidence`、`--case 429` 或 `--delay-ms 3000` 触发客户端降级与过期处理。1B 可在自己的测试环境注入指定模型输出，再用 `probe --expect landscapeLeft` 精确比对方向和框，或注入限流后用 `probe --expect 429` 验证响应头。选择情形只发生在测试进程中。A08、B04 各自以本地证据验收，任何一方都能在另一方尚未创建工程时完成验证。

手工复现单次请求时，在本机替身或 DSW 本机服务启动后运行下列命令。Windows PowerShell 使用 `curl.exe`，DSW 使用 `curl`。服务基址由构建或部署配置提供。

```powershell
curl.exe -H "Content-Type: image/jpeg" -H "X-Frame-Id: 19d359b5-cbca-4d60-8e67-baf47821d318" --data-binary "@doc/api/examples/frame.jpg" http://127.0.0.1:8000/v1/framing/analyze
```

| 验收输入 | Windows 客户端的可观察结果 | PPU 服务的可观察结果 |
| --- | --- | --- |
| [合成 JPEG](examples/frame.jpg) 与 OpenAPI 的正常响应样例 | 本机替身接收规范 JPEG 并回填本次 ID。依次回放四个场景、越界和 `hold`，核对提示、镜像和三套风格。 | 客户端可直接发送 JPEG，拿到相同 ID 的合法 200 响应。用注入结果逐个验证序列化和坐标。真实模型对合成图按自身判断，可返回无建议。 |
| 三个 `no_guidance` 样例、400/413/415/429/5xx | 清除旧建议，按原因提示或退避，普通拍照可用。 | 分别送坏帧、过大帧、错误类型和模拟限流/异常，核对状态码、错误体与 `Retry-After`。 |
| 延迟回包、切换镜头、断网、关闭云开关 | 旧响应不复活，断网 3 秒内清除辅助，关闭后无后续请求。 | 断开、超时路径释放帧，后续请求仍可接单。 |

同一示范请求对应多个可选响应。替身在测试配置中选择情形，将样例的 `frame_id` 替换为实际请求头。OpenAPI 的 `components.examples` 可直接读作测试数据。以下命令可在仓库根目录输出一个完整响应体。

```text
python -c "import json; s=json.load(open('doc/api/openapi-v1.json', encoding='utf-8')); print(json.dumps(s['components']['examples']['landscapeLeft']['value']))"
```

### 独立验收的边界

`284148b` 的 `probe` 使用 6 秒诊断超时，并会跟随重定向。DSW 已复现延迟 3000 ms 的响应通过、先返回 307 再返回合法响应也通过。`--expect 429` 可验证错误体和 `Retry-After`，单次调用仅覆盖该次报文。各端按以下可观察结果独立验收。

| 工作包 | 需要取得的证据 |
| --- | --- |
| A08 · 实际 App 对替身 | 用延迟响应验证 App 遵守 2500 ms 时限、迟到结果不再显示且普通拍摄可用。让替身先限流再恢复，按收到请求的时间和帧 ID 验证 App 在退避窗口内停发，条件仍满足时用新帧恢复。 |
| B04 · 模拟手机对实际服务 | 禁止测试客户端自动跟随重定向，直接断言首个响应状态。就绪后从客户端计时并与 2500 ms 预算对照，记录首请求和连续请求结果。用连续请求实际触发 429，检查响应头，再在等待期结束后发送新帧并验证恢复。手机采集到显示的实际总时延由 D02 联调验证。 |

## 冻结与变更

v1 的路径、必填字段、枚举、坐标/镜像语义、错误与上传边界均已冻结。双方读取响应时忽略未知可选字段。兼容扩展同步更新契约、版本号、样例及对应测试。改变必填字段、枚举取值集合、单位或既有含义时使用新主版本路径（如 `/v2`）并单独验收，v1 在迁移期间继续可用。涉及上传内容或用户授权的变更先确认产品和隐私规则。算法、模型权重和本地渲染可在符合本契约时独立更换。
