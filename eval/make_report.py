"""
从已生成的 ragas_results.csv 单独生成汇总报告，无需重跑评测。
"""
import os
import pandas as pd

script_dir    = os.path.dirname(os.path.abspath(__file__))
csv_path      = os.path.join(script_dir, "ragas_results.csv")
report_path   = os.path.join(script_dir, "ragas_report.txt")

df = pd.read_csv(csv_path)
print(f"加载 {len(df)} 条记录，列名：{list(df.columns)}\n")

metrics = [c for c in ["faithfulness", "answer_relevancy", "context_precision", "context_recall"] if c in df.columns]

lines = [
    "=" * 52,
    "RAGAS 评测报告",
    "=" * 52,
    f"样本数：{len(df)}",
    "",
    "【整体指标】",
]
for m in metrics:
    lines.append(f"  {m:<25} {df[m].mean():.4f}  (有效值 {df[m].notna().sum()} 条)")

if "question_type" in df.columns:
    lines += ["", "【按题型分组】"]
    for qtype, grp in df.groupby("question_type"):
        lines.append(f"  {qtype}  (n={len(grp)})")
        for m in metrics:
            lines.append(f"    {m}: {grp[m].mean():.4f}")

if "difficulty" in df.columns:
    lines += ["", "【按难度分组】"]
    for diff, grp in df.groupby("difficulty"):
        lines.append(f"  {diff}  (n={len(grp)})")
        for m in metrics:
            lines.append(f"    {m}: {grp[m].mean():.4f}")

if "faithfulness" in df.columns:
    lines += ["", "【Faithfulness 最低的 5 道题】"]
    show_cols = [c for c in ["faithfulness", "answer_relevancy", "question", "doc_name"] if c in df.columns]
    for _, row in df.nsmallest(5, "faithfulness")[show_cols].iterrows():
        q   = str(row.get("question",  "N/A"))[:70]
        doc = str(row.get("doc_name",  "N/A"))[:50]
        lines.append(f"  [{row['faithfulness']:.2f}] {q}")
        lines.append(f"       {doc}")

lines.append("=" * 52)
report = "\n".join(lines)
print(report)

with open(report_path, "w", encoding="utf-8") as f:
    f.write(report)
print(f"\n报告已保存：{report_path}")
