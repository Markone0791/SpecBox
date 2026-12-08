# SpecBox —— 频谱图矩形框标注工具

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

面向**时频图（spectrogram）**的 YOLO 目标检测标注工具。单个 Python 脚本、tkinter 界面，可在**完全离线**的 Windows 机器上运行。

> 典型场景：无人机射频信号的时频图，点一下信号块就自动生成贴合的外接矩形框，再导成 YOLO `txt` 直接训练。

- 依赖极少：标注只需要 `Python 3.8+`、`tkinter`（自带）、`Pillow`、`numpy`
- 不需要联网，不需要显卡
- 本机验证：Windows / Python 3.13 / Pillow 12.3 / numpy 2.5

---

## 功能

| 类别 | 能力 |
|---|---|
| 画框 | 拖框、魔术棒点选（连通域，可调容差）、SAM 点选（可选） |
| 微调 | 选中框后拖 8 个白点拉伸/收缩，`Shift` 加选/减选 |
| 类别 | 自定义类别表，按类别配色 |
| 导入 | ISAT（多边形/掩码 json → 外接框）、YOLO-HBB（`txt` 标签） |
| 导出 | 单文件夹导出、多文件夹合并导出（重名策略、类别顺序拼接） |
| 训练 | 内置 YOLO 训练：预训练微调、早停、逐轮 loss/mAP 实时日志、CPU/GPU 自动检测 |
| 预标 | 批量或单张预标，三种范围（只补空图 / 追加 / 替换）+ IoU 去重 |
| 数据集 | 打开已有的 YOLO 数据集目录可直接导入成可编辑工程 |

## 目录结构

```
.
├── SpecBox_最终版/            # 离线分发版（标注机用）
│   ├── specbox.py             # 主程序（单文件）
│   ├── iq_info.py             # IQ 采样点/时长/STFT 帧换算
│   ├── check_torch.py         # torch 环境自检
│   ├── install.bat            # 从本地 wheels 离线安装依赖
│   ├── start.bat              # 启动
│   ├── diagnose.bat           # 一键诊断
│   ├── requirements.txt
│   ├── 部署清单.md
│   ├── 示例数据/              # 6 张示例时频图 + 1 个标注样例
│   └── wheels/                # （不入库）离线依赖轮子，约 256 MB
├── SpecBox_GPU版/             # 联网 GPU 版（训练机用）
│   ├── specbox.py             # 与上面同一份代码
│   ├── install.bat            # 一键建 .venv 并装 CUDA 版 torch
│   ├── start.bat
│   └── 说明.txt
├── SpecBox_技术说明.md        # 技术说明
├── SpecBox_技术说明.docx
├── 07_fig3_1000.json          # ISAT 导入格式样例
└── isat.yaml
```

## 快速开始

### A. 只做标注（最轻量）

```bat
pip install -r SpecBox_最终版\requirements.txt
python SpecBox_最终版\specbox.py
```

也可以直接带目录启动：

```bat
python SpecBox_最终版\specbox.py D:\data\spectrograms
```

### B. 需要训练 / 预标（联网 GPU 机器）

```bat
cd SpecBox_GPU版
install.bat      :: 自动创建 .venv，可选 cu126 / cu128 / cpu
start.bat
```

`install.bat` 会询问 CUDA 版本：GTX 10xx~RTX 40xx 选 `cu126`，RTX 50xx 选 `cu128`，无 NVIDIA 显卡选 `cpu`。

### C. 完全离线部署

参考 [SpecBox_最终版/部署清单.md](SpecBox_最终版/部署清单.md)。离线机的依赖轮子（`wheels/`）体积约 256 MB，**不在本仓库内**，需要自行在有网机器上下载后拷过去：

```bat
pip download ultralytics -d wheels --python-version 3.13 --only-binary=:all: --platform win_amd64
```

## 模型权重

本仓库**不包含**模型权重（体积大且可重新获取）。首次使用「工具 → 下载模型」会自动下载到当前目录，也可以手动下载后放到程序同目录。

### YOLO 检测 / 分割（Ultralytics 官方 release）

基础地址：`https://github.com/ultralytics/assets/releases/download/v8.3.0/`

| 文件 | 体积 | 说明 |
|---|---|---|
| `yolo11n.pt` | 5.6 MB | 检测 nano，**默认训练基础模型** |
| `yolo11s.pt` | 18.8 MB | 检测 small |
| `yolo11m.pt` | 38.8 MB | 检测 medium |
| `yolo11n-seg.pt` | 6.2 MB | 分割 nano |
| `yolo11s-seg.pt` | 20.7 MB | 分割 small |

### SAM 点选（同一官方源，可选）

| 文件 | 体积 | 说明 |
|---|---|---|
| `sam2.1_t.pt` | 78.1 MB | tiny，CPU 约 1–3 秒/次 |
| `sam2.1_s.pt` | 92.3 MB | small |
| `sam2.1_b.pt` | 161.9 MB | base |
| `sam2.1_l.pt` | 449.2 MB | large，建议配 GPU |

> SAM 只是「点选更准」的补充，**不做也行**——魔术棒在时频图上通常更快。不装 SAM 就不需要 torch。

## 数据存在哪

标注数据**不写在脚本里**，而是跟着图片目录走：

```
你的图片目录\
  xxx.png
  _specbox\
    labels\*.json     # 标注原件（像素坐标矩形框）
    classes.json      # 类别表
    colors.json       # 类别配色
    models\best.pt    # 训练产物
    runs\             # 训练日志与 results.csv
```

- `json` 是**唯一原件**：删掉就等于标注丢失
- 导出的 YOLO `txt` 是**派生产物**：随时可以重新导出
- 换机器时拷整个 `_specbox` 即可继续工作

## 文档

- [完整使用说明与快捷键](SpecBox_最终版/README.md)
- [技术说明](SpecBox_技术说明.md)
- [离线部署清单](SpecBox_最终版/部署清单.md)
- 程序内菜单「帮助 → 操作说明与快捷键」也有完整说明

## 不包含的内容

为避免仓库臃肿，以下内容被 `.gitignore` 排除，需要时按上文自行获取：

- `wheels/`（离线依赖，256 MB，其中 torch 单文件 116 MB 超过 GitHub 100 MB 上限）
- `*.pt` 模型权重
- `python-3.13.*-amd64.exe`、`vc_redist.x64.exe` 等安装包
- 用户自己的标注数据集与备份

## 许可证

本项目采用 [MIT License](LICENSE) 开源，Copyright (c) 2026 Guyu Wan。

你可以自由使用、修改、分发、商用，只需保留版权声明与许可声明。

### 第三方依赖

本项目在运行时**可选**调用以下第三方组件，它们不属于本仓库内容，也未被本仓库打包分发：

| 组件 | 许可证 | 说明 |
|---|---|---|
| [Ultralytics](https://github.com/ultralytics/ultralytics) | **AGPL-3.0** | 训练、预标、SAM 点选依赖它；未安装时这些功能不可用，其余标注功能不受影响 |
| YOLO 权重（`yolo11*.pt`） | AGPL-3.0 | 需自行下载，使用即受其许可约束 |
| [SAM 2.1](https://github.com/facebookresearch/sam2) 权重 | Apache-2.0 | 需自行下载 |
| Pillow / numpy | HPND / BSD-3-Clause | 仅标注功能所需 |

> 注意：如果你把 `wheels/`（含 ultralytics 包）或 `yolo11*.pt` 与本项目一起打包分发，**整个分发包就需要遵守 AGPL-3.0**。仅使用本仓库代码、由用户自行安装依赖，则本项目按 MIT 授权即可。
