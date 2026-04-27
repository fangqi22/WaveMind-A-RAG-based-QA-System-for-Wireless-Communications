"""
RAGAS 评测脚本（第三步）
读取 ragas_dataset.jsonl，用 MiniMax 作为 judge LLM，输出四项核心指标。

依赖安装：
  pip install ragas langchain-openai

说明：
  - Faithfulness      答案是否有幻觉（能否从 contexts 中找到依据）
  - Answer Relevancy  答案是否切题
  - Context Precision 检索到的 contexts 里有多少是真正相关的
  - Context Recall    相关内容有没有被召回（依赖 ground_truth）
"""

import json
import os
import pandas as pd
from datasets import Dataset
from ragas import evaluate
from ragas.metrics import faithfulness, answer_relevancy, context_precision, context_recall
from ragas.llms import LangchainLLMWrapper
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

# ────────────────────────────────────────────
# 配置区
# ────────────────────────────────────────────
# Judge LLM + Embedding 模型：均使用 DashScope（Qwen）
DASHSCOPE_API_KEY  = "sk-d6e38ceee1644d8c8e09ac6cdf2dd680"   # ← 替换，与 application.properties 里的 DASHSCOPE_API_KEY 一致
DASHSCOPE_BASE_URL = "https://dashscope.aliyuncs.com/compatible-mode/v1"
JUDGE_MODEL        = "qwen3.6-plus"    # 与项目配置保持一致，也可换 qwen-max 等
EMBED_MODEL        = "text-embedding-v4"

INPUT_JSONL  = "ragas_dataset.jsonl"
OUTPUT_CSV   = "ragas_results.csv"
OUTPUT_REPORT = "ragas_report.txt"

script_dir   = os.path.dirname(os.path.abspath(__file__))
input_path   = os.path.join(script_dir, INPUT_JSONL)
output_csv   = os.path.join(script_dir, OUTPUT_CSV)
output_report = os.path.join(script_dir, OUTPUT_REPORT)

# ────────────────────────────────────────────
# 读取数据集
# ────────────────────────────────────────────
print(f"读取数据集：{input_path}")
rows = []
with open(input_path, encoding="utf-8") as f:
    for line in f:
        if line.strip():
            rows.append(json.loads(line))

# 过滤掉 answer 为空或 ERROR 的条目
valid_rows = [r for r in rows if r.get("answer") and not r["answer"].startswith("ERROR")]
print(f"共 {len(rows)} 条，有效 {len(valid_rows)} 条（过滤掉空答案/报错）\n")

# RAGAS 要求的字段：question / answer / contexts / ground_truth
dataset = Dataset.from_list([
    {
        "question":     r["question"],
        "answer":       r["answer"],
        "contexts":     r["contexts"],       # List[str]
        "ground_truth": r["ground_truth"],
    }
    for r in valid_rows
])

# ────────────────────────────────────────────
# 初始化 Judge LLM 和 Embedding 模型
# ────────────────────────────────────────────
print("初始化 Judge LLM 和 Embedding 模型（均使用 DashScope / Qwen）...")

judge_llm = LangchainLLMWrapper(ChatOpenAI(
    model=JUDGE_MODEL,
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL,
    temperature=0,
    # Qwen3 系列默认开启思考模式，RAGAS 并发 n>1 时会报错，必须关掉
    extra_body={"enable_thinking": False},
))

embed_model = LangchainEmbeddingsWrapper(OpenAIEmbeddings(
    model=EMBED_MODEL,
    api_key=DASHSCOPE_API_KEY,
    base_url=DASHSCOPE_BASE_URL,
    # DashScope embedding 接口要求字段名为 input 而非 inputs，check_embedding_ctx_length 关掉避免额外调用
    check_embedding_ctx_length=False,
))

# 把自定义模型注入到每个 metric
metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
for m in metrics:
    m.llm = judge_llm
answer_relevancy.embeddings = embed_model

# ────────────────────────────────────────────
# 运行 RAGAS 评测
# ────────────────────────────────────────────
print(f"开始评测 {len(valid_rows)} 条样本，预计需要几分钟...\n")

results = evaluate(
    dataset=dataset,
    metrics=metrics,
)

# ────────────────────────────────────────────
# 输出结果
# ────────────────────────────────────────────
df = results.to_pandas()

# 合并元数据，方便按维度分析
meta_cols = ["source_chunk_id", "doc_name", "question_type", "difficulty"]
meta_df = pd.DataFrame([{k: r.get(k, "") for k in meta_cols} for r in valid_rows])
df = pd.concat([meta_df.reset_index(drop=True), df], axis=1)

df.to_csv(output_csv, index=False, encoding="utf-8-sig")
print(f"\n逐题结果已保存：{output_csv}")

# 生成汇总报告
scores = {
    "faithfulness":      df["faithfulness"].mean(),
    "answer_relevancy":  df["answer_relevancy"].mean(),
    "context_precision": df["context_precision"].mean(),
    "context_recall":    df["context_recall"].mean(),
}

report_lines = [
    "=" * 50,
    "RAGAS 评测报告",
    "=" * 50,
    f"样本数：{len(df)}",
    "",
    "【整体指标】",
    f"  Faithfulness      （忠实度）：{scores['faithfulness']:.4f}",
    f"  Answer Relevancy  （答案相关性）：{scores['answer_relevancy']:.4f}",
    f"  Context Precision （检索精确率）：{scores['context_precision']:.4f}",
    f"  Context Recall    （检索召回率）：{scores['context_recall']:.4f}",
    "",
    "【按题型分组】",
]
for qtype, grp in df.groupby("question_type"):
    report_lines.append(f"  {qtype}:")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in grp.columns:
            report_lines.append(f"    {metric}: {grp[metric].mean():.4f} (n={len(grp)})")

report_lines += [
    "",
    "【按难度分组】",
]
for diff, grp in df.groupby("difficulty"):
    report_lines.append(f"  {diff}:")
    for metric in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]:
        if metric in grp.columns:
            report_lines.append(f"    {metric}: {grp[metric].mean():.4f} (n={len(grp)})")

report_lines += [
    "",
    "【得分最低的 5 道题（faithfulness 最差）】",
]
show_cols = [c for c in ["question", "faithfulness", "context_recall", "doc_name"] if c in df.columns]
worst = df.nsmallest(5, "faithfulness")[show_cols]
for _, row in worst.iterrows():
    q   = str(row.get("question", "N/A"))[:60]
    doc = str(row.get("doc_name",  "N/A"))[:50]
    report_lines.append(f"  [{row['faithfulness']:.2f}] {q}")
    report_lines.append(f"       doc: {doc}")

report_lines.append("=" * 50)

report_text = "\n".join(report_lines)
print("\n" + report_text)

with open(output_report, "w", encoding="utf-8") as f:
    f.write(report_text)
print(f"\n报告已保存：{output_report}")
