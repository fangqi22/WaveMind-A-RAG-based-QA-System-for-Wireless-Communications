# MiniMind RAG 项目完整工作流手册

> 目标：MiniMind 小模型 + RAG pipeline 对比实验
> 路线：本地编辑代码 → GitHub私有仓库管理 → AutoDL云端训练

---

## 目录

1. [前置准备](#1-前置准备)
2. [获取 MiniMind 代码](#2-获取-minimind-代码)
3. [创建 GitHub 私有仓库](#3-创建-github-私有仓库)
4. [推送到私有仓库](#4-推送到私有仓库)
5. [克隆到本地（日常开发用）](#5-克隆到本地日常开发用)
6. [创建 AutoDL 实例](#6-创建-autodl-实例)
7. [AutoDL 配置 SSH 免密拉取 GitHub](#7-autodl-配置-ssh-免密拉取-github)
8. [克隆到 AutoDL 云端](#8-克隆到-autodl-云端)
9. [上传 PDF 文档到 AutoDL](#9-上传-pdf-文档到-autodl)
10. [日常工作流（改代码 → 同步）](#10-日常工作流改代码--同步)
11. [项目目录结构规划](#11-项目目录结构规划)

---

## 1. 前置准备

### 需要的账号和工具

| 工具 | 说明 | 链接 |
|------|------|------|
| GitHub 账号 | 管理代码 | https://github.com |
| AutoDL 账号 | 租 GPU 训练 | https://www.autodl.com |
| Git | 本地安装 | https://git-scm.com |
| VS Code（推荐） | 本地代码编辑 | https://code.visualstudio.com |

### 确认 Git 已安装

```bash
git --version
# 应输出类似：git version 2.x.x
```

### 配置 Git 基本信息（只需做一次）

```bash
git config --global user.name "你的名字"
git config --global user.email "你的GitHub邮箱"
```

---

## 2. 获取 MiniMind 代码

MiniMind 原始仓库地址：https://github.com/jingyaogong/minimind

**不要直接 fork**（因为 fork 的仓库默认是公开的，且和原仓库关联）。
我们改用"下载 + 新建私有仓库"的方式。

### 方法：Clone 到本地，准备改造

```bash
# 在本地找一个工作目录，比如桌面或 D:\projects
cd D:\projects

# 克隆 MiniMind 原始仓库
git clone https://github.com/jingyaogong/minimind.git

# 进入目录
cd minimind

# 删除原来的 git 历史（我们要重新建仓库）
# Windows 用户：
rmdir /s /q .git

# Mac/Linux 用户：
# rm -rf .git
```

现在 `minimind` 文件夹里只有代码，没有 git 历史，准备推到你自己的私有仓库。

---

## 3. 创建 GitHub 私有仓库

1. 打开 https://github.com/new
2. 填写信息：
   - **Repository name**：`minimind-rag-experiment`（或你喜欢的名字）
   - **Description**：`MiniMind小模型 + RAG pipeline 对比实验`
   - **Visibility**：选 **Private**（私有）
   - **不要勾选** "Add a README file"（我们自己有代码）
3. 点击 **Create repository**

创建完成后，GitHub 会显示仓库地址，类似：
```
https://github.com/你的用户名/minimind-rag-experiment.git
```
**记下这个地址，后面要用。**

---

## 4. 推送到私有仓库

回到本地的 `minimind` 文件夹（已删除 .git 的那个）：

```bash
cd D:\projects\minimind

# 初始化新的 git 仓库
git init

# 添加 .gitignore（重要！避免把大文件和模型权重上传）
# 先创建 .gitignore 文件（内容见下方）

# 添加所有文件
git add .

# 第一次提交
git commit -m "init: add minimind base code"

# 关联到你的 GitHub 私有仓库（替换成你的仓库地址）
git remote add origin https://github.com/你的用户名/minimind-rag-experiment.git

# 推送到 GitHub
git branch -M main
git push -u origin main
```

### .gitignore 内容

在 `minimind` 目录下新建 `.gitignore` 文件，内容如下：

```gitignore
# 模型权重（太大，不上传）
*.pth
*.bin
*.safetensors
*.ckpt
out/

# 训练数据（太大，不上传）
dataset/
data/

# Python 缓存
__pycache__/
*.pyc
*.pyo
.env

# Jupyter
.ipynb_checkpoints/

# 日志
logs/
*.log
wandb/

# PDF 文档（敏感或太大）
docs/pdf/
*.pdf

# 系统文件
.DS_Store
Thumbs.db
```

---

## 5. 克隆到本地（日常开发用）

如果你换了电脑，或者想在新地方开发：

```bash
# 克隆你的私有仓库到本地
git clone https://github.com/你的用户名/minimind-rag-experiment.git

cd minimind-rag-experiment
```

**日常提交代码的流程：**

```bash
# 查看改了哪些文件
git status

# 添加改动
git add .

# 提交（写清楚改了什么）
git commit -m "feat: add domain continue pretraining script"

# 推送到 GitHub
git push
```

---

## 6. 创建 AutoDL 实例

1. 登录 https://www.autodl.com
2. 点击 **租用实例** → **GPU 云服务器**
3. 配置选择：

| 配置项 | 推荐选择 |
|--------|----------|
| GPU | RTX 5090（24G）× 1 |
| 镜像 | PyTorch 2.1 / CUDA 12.1 / Python 3.10 |
| 数据盘 | 挂载 50GB+（存 PDF 和数据集） |

4. 点击 **立即租用**，等待实例启动（约1-2分钟）
5. 启动后，点击 **JupyterLab** 或复制 **SSH 登录命令**

### SSH 登录命令格式（AutoDL 会给你）

```bash
ssh -p 端口号 root@连接地址
```

---

## 7. AutoDL 配置 SSH 免密拉取 GitHub

> 目的：让 AutoDL 能直接 `git clone` 你的 GitHub 私有仓库，不用每次输密码。

### 方法一：使用 GitHub Personal Access Token（最简单）

1. 打开 GitHub → Settings → Developer settings → Personal access tokens → Tokens (classic)
2. 点击 **Generate new token**
3. 权限勾选：`repo`（完整仓库访问）
4. 生成并**复制 token**（只显示一次！）

在 AutoDL 的终端里：

```bash
# 配置 Git 用户信息
git config --global user.name "你的名字"
git config --global user.email "你的GitHub邮箱"

# 存储凭证（这样只需输入一次）
git config --global credential.helper store
```

之后第一次 `git clone` 或 `git pull` 时，用户名填 GitHub 用户名，密码填刚才的 token，之后就自动记住了。

### 方法二：SSH Key（更安全，可选）

```bash
# 在 AutoDL 终端生成 SSH Key
ssh-keygen -t ed25519 -C "你的邮箱" -f ~/.ssh/id_ed25519 -N ""

# 查看公钥
cat ~/.ssh/id_ed25519.pub
```

复制输出的内容，粘贴到 GitHub → Settings → SSH and GPG keys → New SSH key。

之后 clone 时用 SSH 地址：
```bash
git clone git@github.com:你的用户名/minimind-rag-experiment.git
```

---

## 8. 克隆到 AutoDL 云端

在 AutoDL 终端里：

```bash
# 进入数据盘（持久化存储，实例重启不丢失）
cd /root/autodl-tmp

# 克隆你的私有仓库
git clone https://github.com/你的用户名/minimind-rag-experiment.git

cd minimind-rag-experiment

# 安装依赖
pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple
```

> **重要**：AutoDL 的 `/root/autodl-tmp` 是数据盘，重启实例不会丢失。
> `/root/` 系统盘空间小，代码和数据都放数据盘。

---

## 9. 上传 PDF 文档到 AutoDL

### 方法一：JupyterLab 拖拽上传（少量文件，最简单）

1. 打开 AutoDL 控制台 → 点击 **JupyterLab**
2. 左侧文件栏导航到 `/root/autodl-tmp/`
3. 直接把 PDF 文件**拖进去**即可

### 方法二：scp 命令批量上传（推荐，多文件）

在你**本地电脑**的终端（不是 AutoDL）：

```bash
# 上传单个文件
scp -P 端口号 本地文件.pdf root@连接地址:/root/autodl-tmp/docs/

# 上传整个文件夹
scp -P 端口号 -r 本地pdf文件夹/ root@连接地址:/root/autodl-tmp/docs/

# 示例（替换成你的 AutoDL SSH 信息）
scp -P 12345 -r D:\ai\RAG\pdfs\ root@123.456.78.9:/root/autodl-tmp/docs/
```

### 方法三：AutoDL 数据盘（持久化，最稳）

AutoDL 控制台 → **数据存储** → **数据盘管理** → 上传文件。
上传后挂载到实例，路径为 `/root/autodl-tmp/`。

---

## 10. 日常工作流（改代码 → 同步）

```
你在本地（VS Code）改代码
        ↓
git add . && git commit -m "说明" && git push
        ↓
AutoDL 终端执行 git pull
        ↓
AutoDL 运行训练脚本
```

### 本地（你的电脑）：

```bash
# 改完代码后推送
git add .
git commit -m "fix: modify continue pretraining config"
git push
```

### AutoDL（云端）：

```bash
cd /root/autodl-tmp/minimind-rag-experiment

# 拉取最新代码
git pull

# 然后运行训练
python train_pretrain.py
```

---

## 11. 项目目录结构规划

推荐按照以下结构组织你的项目（在原 MiniMind 基础上扩展）：

```
minimind-rag-experiment/
│
├── minimind/                  # MiniMind 原始代码（保持相对完整）
│   ├── model/                 # 模型定义
│   ├── train_pretrain.py      # 预训练脚本
│   ├── train_sft.py           # SFT 微调脚本
│   └── ...
│
├── domain_pretrain/           # 【新增】领域 continue pretrain
│   ├── prepare_corpus.py      # 处理你的中文通信语料
│   ├── train_domain.py        # continue pretrain 脚本
│   └── configs/
│
├── rag_pipeline/              # 【新增】RAG 系统（你已有的代码）
│   ├── retriever.py           # 检索模块
│   ├── llm_interface.py       # LLM 接口（支持 Qwen 和 MiniMind）
│   ├── pipeline.py            # 主 pipeline
│   └── eval/                  # 评测脚本
│
├── experiments/               # 【新增】对比实验
│   ├── compare_qwen_vs_minimind.py
│   ├── results/               # 实验结果（json/csv）
│   └── notebooks/             # 分析 notebook
│
├── scripts/                   # 工具脚本
│   ├── upload_docs.sh         # 上传 PDF 的 scp 脚本
│   └── start_training.sh      # 一键启动训练
│
├── requirements.txt
├── .gitignore
└── README.md
```

---

## 快速参考卡

| 操作 | 命令 |
|------|------|
| 本地推代码 | `git add . && git commit -m "msg" && git push` |
| 云端拉代码 | `git pull` |
| 上传 PDF（scp） | `scp -P 端口 -r 本地文件夹/ root@IP:/root/autodl-tmp/docs/` |
| 安装依赖 | `pip install -r requirements.txt -i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 查看 GPU 状态 | `watch -n 1 nvidia-smi` |
| 后台运行训练 | `nohup python train_pretrain.py > train.log 2>&1 &` |
| 查看训练日志 | `tail -f train.log` |

---

*文档生成时间：2026-04-21*
