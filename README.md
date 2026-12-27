# SJC TRACE 300

加密的跨机迁移包，含 300 个编辑场景、所需插入对象和姿态资产、加载与仿真代码、训练名单。接收者需要单独取得 TRACE300.key。请将密钥放在仓库外。请使用原有 WorldEngine 和 NavSafe 安装。

在能运行 NavSafe 的 Python 环境中，下载本分支并恢复数据。下例假设密钥在执行命令的当前目录。

```bash
git clone --single-branch --depth 1 -b data/sjc-trace300-20261227 https://github.com/IDayday/VLA-AD.git sjc-transfer
python -m pip install cryptography
python sjc-transfer/restore.py TRACE300.key
cd TRACE300
export NS=/path/to/NavSafe
export WE=/path/to/WorldEngine
python -B trace300.py assets
python -B trace300.py smoke
```

恢复约需 830 MB。建议连同 Git 工作区和 Git 对象预留 3 GB。恢复后请查看 TRACE300/README.md。密钥绑定本版本的校验清单，恢复时逐片校验 SHA-256 和 AES-256-GCM 认证标签。请勿将密钥和解密后的数据提交到公开仓库。
