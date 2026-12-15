# 匿名审稿隔离与验收

审稿人可访问的项目资料仅限同一份冻结正文与附录。系统时间等不取项目资料的工具可以存在。无工具的独立请求是满足该约束的一种实现。已准备离线冻结、请求注册和两阶段验收，并实测本机 CLI 的静态模型目录、提示词预览、有效 feature 及隔离进程的文件访问。在正式使用前仍需用获授权的运行端证明 Astra/max 实际路由与同一资料边界。本阶段没有模型请求，没有读取真实认证文件，也没有发出稿件。[本机离线能力记录](../records/review-isolation-local-cli.json) · [合成回执自检](../records/review-isolation-selftest-v3.json)

## 两阶段

1. 作者侧逐页核对匿名正文和附录。审阅者每次首次接触该版，只看到本版页面和同一中性评审要求。作者在评审之外利用反馈修订。每次重新冻结修订版，保留 PDF、请求、原始回执和该次判断。某版达到 Weak Accept 或更高并覆盖全部可读页面后，登记该版为正式盲审输入。
2. 对该冻结版登记 `blind-a`、`blind-b` 两个槽位。两个新会话各只有同一份首次请求。两位不得收到第一阶段意见、对方意见、原先版本、作者回复或验收线。两位均须给出 Weak Accept 或更高，且全部页面均报告可读。若任何正式槽位未达标，冻结判定失败；修订稿按新版本重新走流程。注册表保留首个尝试，不能补问、同步上下文或覆盖回执。

旧任务 `1201-blind-review` 会保存每版 PDF 和 SHA，约束页面读取并记录独立会话。其首名评审可以延续自己的早期判断，最后引入另一名新评审，本任务则要求两个最终槽位均为全新首次评审。既有流程只用于追溯规范。 [上一任务的流程约定](/mnt/workspace/ICML2027-Research/1201-blind-review/PLAN.md)

## 技术边界

| 方案 | 可以核对的边界 | 当前证据 |
| --- | --- | --- |
| 独立无状态请求 | `tools: []`、`tool_choice: none`、`store: false`、禁止自动截断，一条用户消息内联页面数据，无会话、上一响应、文件 ID 或外链 | 已验证本地请求构造和对该传输方式原生回执的判定。实际可路由性待授权验证 |
| Codex 0.172.0 原生 CLI/app-server | 命名权限可在配置中声明文件系统路径与关闭网络。`thread/start` 可指定临时线程、权限 profile、动态工具和 capability roots。`turn/start` 支持 `effort` 与回执 schema。`thread/memoryMode/set` 接受 `disabled` | 本机已离线验证 schema、命名配置解析、内置模型目录和模型提示预览。原生嵌套沙箱未能执行 sentinel，仍无运行端资料边界证明 |
| 外层 Bubblewrap | 新文件系统只挂载最小运行件和只读页包，使用空工作目录、空配置目录、清理环境和独立网络 namespace | 合成允许文件可读但不能写，未挂载的对照文件和指向它的符号链接不可读。还需证实真实提交、认证选择和工具执行能保持该边界 |
| `spawn` 加 `fork_turns=none` | 记录不同会话可见轨迹中实际使用的页面和非资料工具 | 平台全局指令、记忆与可调用能力仍可能存在。仅能确认所记录的访问，缺少范围强制证据 |

**Astra/max 静态证据。** 在隔离目录运行真实 `codex debug models --bundled`，Codex 0.172.0 的内置目录列出 `gpt-6.2-astra`，支持 `max`、图像及文本，并标为 `supported_in_api=true`。这证明本机原生目录认识该组合。账户实际权益、现场路由、实际模型响应及推理档位仍未调用核实。较旧 Python SDK 的静态 effort 枚举不影响以上原生目录证据。[本机模型目录记录](../records/review-isolation-local-cli.json)

**有效开关和预览。** 在没有挂入真实项目、真实 home 或认证文件的空 `/desk` 环境中，实际 `features list` 确认 `shell_tool`、`view_image`、`apps`、`plugins`、`computer_use`、`multi_agent`、`multi_agent_v2`、`memories`、`browser_use`、`code_mode_host`、`hooks` 等均为 `false`，`mcp list --json` 为空。用 `--disable unified_exec` 和 `-c features.unified_exec=false` 后，`unified_exec` 仍读回 `true`。`debug prompt-input` 对 Astra/max 的本地预览仍列 `functions.exec`、`collaboration.spawn_agent` 等工具以及 `clock.sleep`，仍有内置 skills 指令和路径。合成项目资料标记未进入预览。预览不能证明生产请求的最终工具接入，也不能仅凭这些 flag 声称项目资料被隔离。`clock.sleep` 本身不影响资料范围。[本机 CLI 查询记录](../records/review-isolation-local-cli.json)

**实测的 OS 边界。** 使用同一安装包的 Bubblewrap、新用户与网络 namespace、`--clearenv`、只有隔离测试目录的 `/root` 和只读 `/desk`。允许文件读成功、尝试写得 `EROFS`，未映射的禁止文件与指向它的符号链接均得 `ENOENT`，网络仅 loopback。额外挂入禁止文件作正对照后，两条读取均成功。CLI 严格解析接受 `permissions.review.filesystem={ ":root" = "none", "/packet" = "read", "/bin/probe" = "read" }` 与 `permissions.review.network.enabled=false`。本次外层最小环境里的 `codex sandbox -P review` 在运行 sentinel 前报 `error building bubblewrap command: No such file or directory`。单独的新 procfs 挂载报 `Operation not permitted`。因此实证成立的是外层 OS 隔离，对原生权限 profile 只确认了解析。尚无通过本机测试且同时包含真实授权传输、资料隔离与工具范围回执的原生端到端通道。[本机隔离记录](../records/review-isolation-local-cli.json) · [可复核探针](../review/harness/local_probe.py)

在后续授权下，如果采用原生运行端，验收对象应是实际拥有资料读取能力的所有进程和连接器。让页面查看器只读取冻结页包，使用无项目历史、无外部资料连接器的新会话。连接认证与推理的可信宿主可以单独保管认证，审稿侧无需看到主环境的 home。加入时钟等非资料工具时，运行端证据应固定工具语义以及相同挂载、项目输入、无额外读取来源，再使用相同的双会话、评分和全页要求。[请求方案与 schema](../records/review-isolation-schema.json)

## 冻结与逐页检查

以下本地命令从 `1202-vla-action-head` 执行。实体页码必须从 1 连续覆盖整个 PDF。正文范围包括文献表等正式内容。PDF 要由作者提前编译为匿名、无附件和交互批注的静态版本。冻结会按原字节保存 PDF，按 200 DPI 产生逐页 PNG 并记录页序、尺寸及 SHA-256。渲染件作为内联数据，同一 reviewer payload 中无挂载路径。默认只附页面图像。需要文本辅助时在冻结阶段加 `--include-extracted-text`，人工逐页核查提取内容与肉眼可见内容一致，再加 `--text-checked`。 [冻结入口](../review/harness/freeze.py)

```bash
pdfpy=/mnt/workspace/latex-tools/pdf-venv/bin/python
packet=review/harness/final-packet
"$pdfpy" -B review/harness/freeze.py freeze \
  --pdf /absolute/path/inside/this/project/anonymous.pdf \
  --body 1-9 --appendix 10-16 --output "$packet"
```

实际逐页查看 PNG 的公式、图和小字、表格、匿名信息与页面顺序。确认后登记可读性。默认整页回执属于模型自报，不能单凭字段证明阅读质量。若回执报告某页不可读，该次不通过。 [结论验收](../review/harness/wire.py)

```bash
"$pdfpy" -B review/harness/freeze.py confirm-readability \
  --package "$packet" --checked-pages 1-16 \
  --operator local-operator --anonymous --legible
```

## 离线注册与验收

`register` 只写本地文件。输出目录中 `request.json` 是未来可信运行端唯一可提交的请求体，包含中性评审要求和冻结逐页内联内容。`plan.json` 是本地预注册清单，包含盲审槽位、门控身份、PDF、页面和请求哈希。运行端提交时用 `request.json` 原字节计算实际请求 SHA-256，保存原始响应及下面的 `capture.json`。运行端不得把注册表传入模型。保持原始回执和真实首试完整性，技术异常单独登记。 [请求构造与判定](../review/harness/wire.py) · [中性评审要求](../review/harness/rubric.txt)

```bash
python3 -B review/harness/wire.py register --package "$packet" \
  --phase iteration --output review/harness/iteration-attempt

python3 -B review/harness/wire.py judge --package "$packet" \
  --registration review/harness/iteration-attempt \
  --capture iteration review/harness/iteration-capture \
  --output records/review-isolation-iteration.json

python3 -B review/harness/wire.py register --package "$packet" \
  --phase blind --iteration records/review-isolation-iteration.json \
  --output review/harness/blind-registry

python3 -B review/harness/wire.py judge --package "$packet" \
  --registration review/harness/blind-registry \
  --iteration records/review-isolation-iteration.json \
  --capture blind-a review/harness/blind-a-capture \
  --capture blind-b review/harness/blind-b-capture \
  --output records/review-isolation-blind.json
```

每个 capture 目录保存能力和内容回执，`response.json` 是服务原样输出，`capture.json` 由可信运行端记录。该文件包含对应 `ticket_id`，独立的 `session_instance_id`，`attempt_number=1`，`fresh_context=true`，实际发送的 `actual_request_sha256`，`raw_response_sha256`，`model`，`effort`，`transport=direct_stateless_no_tools`，`tool_call_count=0`，`local_or_remote_file_refs=0`，`previous_turns=0`，`provider_response_id`，UTC Unix 秒 `request_time` 与 `response_time`，以及 `synthetic=false`。运行端应使用单独的新上下文从注册生成一次请求，随时保留传输异常。避免把认证标头写进回执。验收还查响应实体中实际模型和 effort、状态、工具列表和语言输出项。同一结果不能重入其他槽位或挪用先前阶段。该证据边界依赖运行端诚实记录真实发送的字节和原生回执，不能独立证明服务端内部状态。 [回执校验](../review/harness/wire.py)

若后续选择有工具 agent 的访问审计，记录官方会话身份、实际 model/effort、各次 `turn_context` 及完整工具事件源，以附页精确路径和返回图像哈希逐项核对。`scope_trace.py` 接受从完整事件导出的结构化证据。它认可直接 `view_image` 页面读取和 `clock.sleep`、`clock.curr_time` 的非资料调用。其他工具，包含一般命令或 shell 封装，不属于该审计模式。观察回执维持 `strict_acceptance_eligible=false`，原因是访问轨迹缺少能力强制证明。 [访问审计入口](../review/harness/scope_trace.py)

## 离线验收结果

本机生成的直接调用方法名称是 `thread/start`、`thread/memoryMode/set` 和 `turn/start`。三份参数和方法信封均用本机 schema 校验，保留版本与各 schema SHA。两页合成 PDF 已冻结、渲染和通过验收。合成回执验证了不同槽位、拒绝低评级和漏页、严格无工具传输拒绝工具调用、拒绝重复会话和一期回执重放、拒绝把合成结果用于真实判定。另验证了访问审计可记录时钟而拒绝 shell。复核本机探针只需指定两个新路径，命令不会启动模型。[Schema 检查记录](../records/review-isolation-schema.json) · [离线自检记录](../records/review-isolation-selftest-v3.json)

```bash
python3 -B review/harness/local_probe.py --work review/harness/local-probe-recheck \
  --output records/review-isolation-local-cli-recheck.json
```
