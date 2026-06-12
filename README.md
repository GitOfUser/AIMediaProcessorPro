# AI Media Processor Pro

> 智能媒体处理工具 — 支持图片 & 视频的 AI 命名、自动分类、去重

![平台](https://img.shields.io/badge/平台-Windows-blue)
![Python](https://img.shields.io/badge/Python-3.9%2B%2064bit-green)
![License](https://img.shields.io/badge/License-MIT-lightgrey)

---

## 功能一览

### 🖼️ 图片处理
| 功能 | 说明 |
|------|------|
| **AI 命名** | 使用 BLIP 模型分析图片内容，自动生成中文名称 |
| **自动分类** | 按视觉特征分类到：动漫 / 渐变 / 简约 / 插画 / 其他 |
| **去重** | MD5 哈希检测重复，移入 `Duplicates` 文件夹 |

### 🎬 视频处理
| 功能 | 说明 |
|------|------|
| **AI 命名** | 截取视频关键帧 → BLIP 描述 → 翻译中文 |
| **自动分类** | 按内容分类：动画 / 人物 / 风景 / 动物 / 游戏 / 美食 / 运动 / 其他 |
| **去重** | 读取首/中/尾各 8KB 哈希，大文件快速去重 |

### 🤖 双 AI 模式
| 模式 | 说明 |
|------|------|
| **本地模型** | 使用 BLIP（`Salesforce/blip-image-captioning-base`），离线可用，需 ~1GB 空间 |
| **在线 API** | 通过 HuggingFace Inference API，免费，无需下载模型 |

---

## 快速使用

### 方式一：直接运行 EXE（推荐）

从 [Releases](../../releases) 下载最新的 `AIMediaProcessorPro.exe`，双击运行即可。

**无需安装 Python 或任何依赖。**

### 方式二：从源码运行

```bash
# 1. 克隆仓库
git clone https://github.com/yourname/AIMediaProcessorPro.git
cd AIMediaProcessorPro

# 2. 安装依赖（需要 Python 3.9 64位）
pip install -r src/requirements.txt

# 如需本地 AI 模型，额外安装：
pip install torch transformers

# 3. 运行
python src/image_processor_gui.py
```

### 方式三：自行打包 EXE

双击 `build.bat`，自动完成打包（需要 `D:\Python39_64\python.exe` 64位 Python）。

---

## 系统要求

| 项目 | 要求 |
|------|------|
| 操作系统 | Windows 10 / 11 |
| Python（源码运行）| 3.9+ **64位**（32位无法加载 torch/transformers） |
| 本地模型磁盘空间 | ~1GB（`D:\Python39_64\model_cache\`） |
| 在线模式 | 需要能访问 huggingface.co（或镜像 hf-mirror.com） |

---

## 目录结构

```
AIMediaProcessorPro/
├── src/
│   ├── image_processor_gui.py   # 主程序（图片 + 视频处理 + GUI）
│   ├── requirements.txt         # Python 依赖
│   └── AIMediaProcessorPro.spec # PyInstaller 打包配置
│
├── skills/
│   └── avatar-classifier/       # WorkBuddy Skill 包
│       ├── SKILL.md             # Skill 定义文件
│       ├── scripts/
│       │   └── image_processor_gui.py
│       └── references/
│           └── 分类规则说明.md
│
├── release/                     # EXE 发布目录（通过 Git Releases 分发）
├── build.bat                    # 一键打包脚本
├── .gitignore
└── README.md
```

---

## AI 命名效果示例

| 原文件名 | AI 描述（英文）| 重命名后 |
|---------|-------------|---------|
| `IMG_001.mp4` | `red pagoda blue sky background` | `红塔蓝天背景_001.mp4` |
| `clip_002.mp4` | `cat sitting on grass` | `猫坐在草地上_002.mp4` |
| `photo_003.jpg` | `anime girl with blue hair` | `蓝发动漫女孩_003.jpg` |

---

## WorkBuddy Skill 说明

`skills/avatar-classifier/` 目录是一个完整的 WorkBuddy Skill 包，可以直接安装到 WorkBuddy AI 编程助手中使用。

安装方法：将 `skills/avatar-classifier/` 目录复制到 `~/.workbuddy/skills/` 即可。

---

## 版本历史

| 版本 | 日期 | 主要更新 |
|------|------|---------|
| v10 | 2026-05-12 | 修复视频 AI 命名（moviepy 缺失），改用 64 位 Python 打包 |
| v9 | 2026-05-12 | 新增视频处理模块，支持 HuggingFace 在线 API |
| v8 | 2026-04-19 | 简化翻译逻辑，窗口高度修复 |
| v7 | 2026-04-18 | 翻译 API 优化，多 email 参数 |

---

## License

MIT License — 自由使用、修改、分发。

---

> 如有问题请联系：2291595496@qq.com
