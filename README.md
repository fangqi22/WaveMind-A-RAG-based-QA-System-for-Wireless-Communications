# WaveMind｜A-RAG-based-QA-System-for-Wireless-Communications

> 基于 **Spring Boot 3 + LangChain4j** 实现的企业 / 团队级 RAG 问答系统：支持文档批量入库、语义分块、**BM25 + 向量混合检索（RRF 融合）**、查询重写、对话短期记忆、SSE 流式问答，并内置 RAGAS 评测管线。

[![Java](https://img.shields.io/badge/Java-17+-orange.svg)](https://www.oracle.com/java/)
[![Spring Boot](https://img.shields.io/badge/Spring%20Boot-3.2.6-brightgreen.svg)](https://spring.io/projects/spring-boot)
[![LangChain4j](https://img.shields.io/badge/LangChain4j-0.35.0-blue.svg)](https://docs.langchain4j.dev/)
[![License](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

---

## ✨ 功能

![WaveMind RAG系统使用界面](images/使用界面.png)

**WaveMind** 是一套面向**无线通信**领域的检索增强问答系统（RAG QA System）。它解决的是这样一类痛点：3GPP 协议、IEEE 802.11/802.15 标准、设备手册、内部技术规范、教学讲义……动辄上千页 PDF，工程师 / 学生 / 技术支持人员要在里面找到一个具体的参数定义、流程描述或公式来源，往往要翻半小时；通用大模型直接回答又会胡编乱造、张冠李戴。WaveMind 把这些"散落在 PDF / Word / Markdown 里的领域知识"系统化地接管，用"先精确检索，再让大模型基于真实片段作答"的方式，把回答牢牢约束在你自己的知识库范围内。

整个系统的使用流程很简洁，分两步：

**① 建库 —— 一次性把你的资料喂进去。** 通过 Web 界面或 `/api/document/upload[-batch]` 接口，可以一次性上传一组 PDF / Word / Markdown / TXT 文档，并打上业务标签（如 `5G NR 协议`、`Wi-Fi 7 白皮书`、`实验室内部文档`）。系统会自动完成「文档解析 → 语义分块 → 向量化 → 双写入库」：分块结果同时写进 **MySQL**（供 BM25 关键词检索）和 **Pinecone**（供向量语义检索），并且分块策略基于**句向量余弦相似度动态切分**，避免把一个公式、一段协议流程从中间硬截开。批量上传走串行调度，单个文件失败不会拖垮整批。

**② 问答 —— 像和同事聊天一样提问。** 用户在前端输入自然语言问题（如"NR 帧结构里 SCS 30 kHz 对应的 slot 长度是多少？"、"PUSCH 的 DMRS 配置类型 1 和类型 2 区别"），系统先做一次**查询重写**把口语化提问改写成更利于检索的形式，然后并行跑 **BM25 + 向量检索** 两路召回，用 **RRF（Reciprocal Rank Fusion）** 融合排序，挑出最相关的若干段原文喂给大模型，最后通过 **SSE 流式输出**把答案逐字推送到前端。多轮对话由短期记忆模块（In-Memory 或 Redis）维持上下文，支持"上一个问题里说的那个参数……"这类指代式追问。如果知识库里压根没相关内容，系统会直接回答"不知道"而不是编造 —— 这是无线通信这种**对正确性极度敏感**的场景必须坚守的底线。

为了量化效果，仓库内置了一条 **RAGAS 评测管线**（`eval/` 目录）：从知识库自动生成 golden set → 调用问答接口采集答案 → 用 `faithfulness / answer_relevancy / context_precision / context_recall` 四项指标打分 → 输出可读报告。任何一次检索/分块/prompt 的改动，都可以跑一遍评测看回归，避免"调一个参数，肉眼觉得变好了，其实整体退化"的常见陷阱。

**典型适用场景**：通信协议技术答疑、设备故障知识库、运营商网优手册查询、高校无线通信课程助教、研发团队内部技术 wiki 智能问答。

---

## ✨ 核心特性

- **语义分块（SemanticSplitter）**：基于句向量余弦相似度做动态切分，避免在语义上下文中间硬切，块大小可配上限与重叠。
- **混合检索（Hybrid Retrieval）**：同时跑 BM25 关键词召回 + Pinecone 向量召回，使用 **RRF（Reciprocal Rank Fusion，k=60）** 融合两路结果，兼顾术语精准与语义泛化。
- **中文 BM25**：用 `jieba-analysis` 做中文分词，BM25 参数 `k1 / b` 可配；语料从 MySQL 实时拉取，无需额外搜索引擎。
- **查询重写（QueryRewriter）**：可选 v1 纯文本约束 / v2 JSON 强约束 prompt，兼容推理型模型（DeepSeek-R1 / QwQ / Qwen-Plus），把口语问题改写成更利于检索的查询。
- **流式问答**：基于 `WebFlux + SSE`，首 token 超时单独配置（默认 60s，避开推理型模型冷启动）。
- **会话短期记忆**：可切换 In-Memory / Redis 后端，支持窗口 + 摘要双策略，多轮对话不丢上下文。
- **批量上传**：单接口最多一次扔几十个 PDF，后端串行处理，单文件失败不影响其他文件。
- **RAGAS 评测管线**：`eval/` 目录提供从 golden set 生成 → 答案采集 → RAGAS 打分 → 报告生成的完整脚本。
- **低幻觉 prompt**：强制模型基于检索片段作答，未命中知识库时直接返回"不知道"。

---

## 🏗️ 架构概览

```
                ┌────────────────────────────────────────────────────┐
                │                  用户 / 前端 (SSE)                  │
                └───────────────────────┬────────────────────────────┘
                                        │ POST /api/rag/qa
                                        ▼
        ┌───────────────────────────────────────────────────────────┐
        │              RagQAService（编排）                          │
        │  ┌──────────────┐   ┌──────────────────┐   ┌────────────┐  │
        │  │ QueryRewriter│ → │ Hybrid Retrieval │ → │  ChatModel │  │
        │  └──────────────┘   │  BM25 ⊕ Vector   │   │  (Stream)  │  │
        │                     │      RRF Fuse    │   └────────────┘  │
        │                     └──────────────────┘                   │
        └───────────────────┬─────────────────┬─────────────────────┘
                            │                 │
                            ▼                 ▼
                ┌───────────────────┐  ┌──────────────────────┐
                │  MySQL (BM25 源)   │  │ Pinecone (Vector DB) │
                │ knowledge_segment │  │  team-rag-namespace  │
                └───────────────────┘  └──────────────────────┘
                            ▲                 ▲
                            │                 │
                ┌───────────┴─────────────────┴────────────┐
                │           DocumentService                 │
                │ Parse → SemanticSplit → Embed → Persist   │
                └──────────────────────────────────────────┘
                            ▲
                            │ POST /api/document/upload[-batch]
                            │
                ┌───────────┴───────────┐
                │  PDF / Word / MD/ TXT │
                └───────────────────────┘
```

---

## 🧰 技术栈

| 分类 | 选型 |
|------|------|
| 框架 | Spring Boot 3.2.6 / Spring WebFlux |
| RAG 框架 | LangChain4j 0.35.0 |
| 大模型（默认） | 阿里云百炼 **Qwen**（`qwen3.6-plus`，OpenAI 兼容协议） |
| Embedding（默认） | 阿里云百炼 **text-embedding-v4** |
| 向量库 | **Pinecone**（Serverless，cosine） |
| 关系库 | **MySQL 8** + MyBatis-Plus 3.5（保存分块原文，BM25 实时召回） |
| 缓存 / 记忆 | Redis（可选，Lettuce 懒连接） |
| 中文分词 | `jieba-analysis` 1.0.2 |
| 文档解析 | Apache PDFBox / Apache POI |
| API 文档 | Knife4j 4.3.0 |
| 评测 | RAGAS（Python） |

> ⚠️ 默认接入的是 DashScope（阿里百炼）的 OpenAI 兼容端点，把 `langchain4j.openai.base-url` / `model-name` 切到 OpenAI、MiniMax、DeepSeek、本地 vLLM 等任意 OpenAI 兼容服务都可以正常工作；只要保证 **Pinecone 索引维度与 embedding 维度一致** 即可（`text-embedding-v4` = 1024，`text-embedding-3-small` = 1536，按你选用的模型在 Pinecone 创建对应维度的索引）。

---

## 📁 项目结构

```
team-rag-knowledge
├── eval/                                # RAGAS 评测管线
│   ├── generate_golden_set.py          #   1. 生成黄金问答集
│   ├── collect_rag_answers.py          #   2. 调本服务采集答案
│   ├── run_ragas.py                    #   3. 跑 RAGAS 指标
│   ├── make_report.py                  #   4. 出报告
│   └── ragas_report.txt                #   评测报告输出
├── src/main/java/com/team/rag
│   ├── TeamRagApplication.java         # 启动类
│   ├── bean/                           # DTO / 持久化对象
│   │   ├── DocumentForm.java
│   │   ├── RagQo.java
│   │   ├── KnowledgeSegment.java       # MyBatis-Plus 实体（分块）
│   │   └── EvalResultResponse.java     # RAGAS 评测响应
│   ├── config/
│   │   ├── EmbeddingConfig.java        # Embedding Bean
│   │   ├── BatchingEmbeddingModel.java # 自动按 max-batch-size 拆批
│   │   ├── MiniMaxEmbeddingModel.java  # MiniMax 适配（备用）
│   │   ├── PineconeConfig.java         # Pinecone 客户端
│   │   └── RAGConfig.java              # ChatModel / Streaming 装配
│   ├── controller/
│   │   ├── DocumentController.java     # 上传 / 批量上传
│   │   ├── RagQAController.java        # 流式问答 / 评测
│   │   └── IndexController.java        # 静态首页
│   ├── service/
│   │   ├── DocumentService.java        # 解析 → 分块 → 入库
│   │   └── RagQAService.java           # 检索 → 重写 → 流式回答
│   ├── memory/                         # 会话短期记忆
│   │   ├── ChatMemoryContext.java
│   │   ├── ChatMemoryService.java
│   │   ├── ChatMemoryStore.java
│   │   ├── InMemoryChatMemoryStore.java
│   │   └── RedisChatMemoryStore.java
│   ├── mapper/
│   │   └── KnowledgeSegmentMapper.java
│   └── util/
│       ├── SemanticSplitter.java       # 语义分块（核心）
│       ├── BM25Retriever.java          # BM25 召回
│       ├── RrfFuser.java               # RRF 融合
│       └── QueryRewriter.java          # 查询重写
├── src/main/resources
│   ├── application.properties          # 全部可调参数
│   ├── init.sql                        # MySQL 建表
│   └── static/index.html               # 内置极简前端
└── pom.xml
```

---

## 🚀 快速开始

### 1. 环境要求

- JDK **17+**
- Maven **3.9+**
- MySQL **8.x**
- Pinecone 账号（Serverless 即可）
- 任一 OpenAI 兼容 LLM 与 Embedding 服务（默认接的是阿里百炼 DashScope）
- Redis（可选，仅在 `rag.memory.backend=redis` 时需要）

### 2. 准备 MySQL

```bash
mysql -uroot -p < src/main/resources/init.sql
```

### 3. 准备 Pinecone

在 [Pinecone Console](https://app.pinecone.io/) 创建 Serverless Index：

| 配置项 | 值 |
|--------|----|
| Dimension | **与 embedding 模型一致**（`text-embedding-v4` = 1024，自行核对） |
| Metric | `cosine` |
| Namespace | `team-rag-namespace`（或自定义后改 `pinecone.namespace`） |

### 4. 配置环境变量

> **不要把 API Key 提交到 git！** 强烈建议在本地用 `.env` / IDE Run Configuration 注入下面的变量，并把 `application.properties` 中已经填好的示例 Key 视为占位符，部署前替换。

```bash
# 大模型 / Embedding（DashScope，默认）
export DASHSCOPE_API_KEY=sk-xxx

# Pinecone
export PINECONE_API_KEY=pcsk_xxx
export PINECONE_INDEX=rag-index
export PINECONE_REGION=us-east-1

# MySQL
export DB_USERNAME=root
export DB_PASSWORD=your_password

# Redis（可选）
export REDIS_HOST=localhost
export REDIS_PORT=6379
```

Windows PowerShell 用 `$env:DASHSCOPE_API_KEY="sk-xxx"`，CMD 用 `set DASHSCOPE_API_KEY=sk-xxx`。

### 5. 启动

```bash
mvn spring-boot:run
```

启动成功后：

- 极简前端：<http://localhost:8080/>
- Knife4j API 文档：<http://localhost:8080/doc.html>

---

## 🔌 API 速查

### 单文件上传

```http
POST /api/document/upload
Content-Type: multipart/form-data

file:    <PDF/Word/MD/TXT>
docType: 项目资料 | 开发规范 | 新人培训 | ...
```

### 批量上传

```bash
curl -X POST http://localhost:8080/api/document/upload-batch \
     -F "files=@a.pdf" \
     -F "files=@b.pdf" \
     -F "files=@c.docx" \
     -F "docType=技术文档"
```

返回示例：

```json
{
  "total": 3,
  "success": 3,
  "failed": 0,
  "results": [
    { "name": "a.pdf",  "success": true, "message": "..." },
    { "name": "b.pdf",  "success": true, "message": "..." },
    { "name": "c.docx", "success": true, "message": "..." }
  ]
}
```

### RAG 问答（流式 SSE）

```http
POST /api/rag/qa
Content-Type: application/json
Accept: text/event-stream

{
  "query": "项目里 RRF 融合用的 k 值是多少？为什么？",
  "memoryId": 1
}
```

返回 `text/event-stream`，前端用 `EventSource` 或 fetch + ReadableStream 接收即可。

### RAG 评测（一次性返回完整答案 + 命中片段）

```http
POST /api/rag/qa-eval
Content-Type: application/json

{ "query": "..." }
```

响应包含 `answer` 与 `contexts`，可直接喂给 `eval/run_ragas.py`。

---

## ⚙️ 关键配置项

全部位于 `src/main/resources/application.properties`，下面列常调的几组：

```properties
# ────── 语义分块 ──────
rag.semantic-splitter.similarity-threshold=0.8
rag.semantic-splitter.max-tokens=1024
rag.semantic-splitter.overlap-tokens=50

# ────── 混合检索 ──────
rag.hybrid-retrieval.bm25-top-k=15
rag.hybrid-retrieval.vector-top-k=15
rag.hybrid-retrieval.final-top-k=5
rag.vector-retrieval.min-score=0.35      # 短查询/跨语言场景适当放宽
rag.hybrid-retrieval.rrf-k=60            # RRF 经验值（Cormack et al. 2009）

# ────── BM25 ──────
rag.bm25.k1=1.5
rag.bm25.b=0.75

# ────── 查询重写 ──────
rag.query-rewrite.prompt-version=v2      # v2 = JSON 强约束，兼容 R1/QwQ
rag.query-rewrite.log-raw=true

# ────── 流式输出 ──────
rag.stream.first-token-timeout-sec=60    # 推理型模型首 token 留余量

# ────── 会话记忆 ──────
rag.memory.backend=memory                # memory | redis
rag.memory.window-size=6
rag.memory.summary-threshold=10

# ────── Embedding 批量 ──────
rag.embedding.max-batch-size=10          # DashScope 上限 10；OpenAI 可调到 2048
```

---

## 📊 RAGAS 评测

`eval/` 目录提供完整的离线评测管线：

```bash
cd eval
pip install ragas datasets pandas requests

# 1) 基于知识库内容生成黄金问答集
python generate_golden_set.py

# 2) 调用本服务的 /api/rag/qa-eval 采集答案
python collect_rag_answers.py

# 3) 跑 RAGAS（faithfulness / answer_relevancy / context_precision / context_recall）
python run_ragas.py

# 4) 出可读报告
python make_report.py
```

最终结果会写入 `ragas_results.csv` 与 `ragas_report.txt`。

---

## 🛣️ Roadmap

- [ ] 接入 IK 分词器作为 jieba 的备选
- [ ] 文档级权限控制（doc_type → role）
- [ ] 检索结果二次重排（Cross-Encoder Re-rank）
- [ ] 多租户 namespace 隔离
- [ ] 基于 MongoDB 的长记忆 + 知识反馈闭环
- [ ] Docker Compose 一键起栈（App + MySQL + Redis）

---

## 🤝 贡献

欢迎 Issue / PR。提 PR 前请：

1. 跑通 `mvn -q -DskipTests=false test`；
2. 涉及检索 / 分块的改动，请在 `eval/` 下补一组对照样本并附 RAGAS 前后对比；
3. 不要提交任何 API Key、数据库密码或包含真实业务文档的 PDF。

---

## 📄 License

[MIT](LICENSE)

---

## 🙏 致谢

- [LangChain4j](https://github.com/langchain4j/langchain4j) — Java 侧最完整的 LLM 编排框架
- [Pinecone](https://www.pinecone.io/) — Serverless 向量库
- [jieba-analysis](https://github.com/huaban/jieba-analysis) — 中文分词
- [RAGAS](https://github.com/explodinggradients/ragas) — RAG 系统评测
- [Knife4j](https://doc.xiaominfo.com/) — Swagger 增强
