"""
RAG 答案收集脚本（第二步）
读取 golden_set.jsonl，逐题调用 /api/rag/qa-eval，
收集 answer + contexts，输出 ragas_dataset.jsonl 供第三步 RAGAS 评测使用。

前提：Spring Boot 服务已在本地启动（默认 http://localhost:8080）
"""

import json
import time
import os
import sys
import requests

# ────────────────────────────────────────────
# 配置区
# ────────────────────────────────────────────
RAG_BASE_URL    = "http://localhost:8080"   # Spring Boot 地址，按需修改
EVAL_ENDPOINT   = f"{RAG_BASE_URL}/api/rag/qa-eval"
TIMEOUT_SEC     = 120                       # 单题超时（秒），大模型生成可能较慢
SLEEP_BETWEEN   = 1.0                       # 两题之间间隔（秒），避免压垮服务

INPUT_JSONL     = "golden_set.jsonl"
OUTPUT_JSONL    = "ragas_dataset.jsonl"
PROGRESS_FILE   = "collect_progress.txt"

script_dir    = os.path.dirname(os.path.abspath(__file__))
input_path    = os.path.join(script_dir, INPUT_JSONL)
output_path   = os.path.join(script_dir, OUTPUT_JSONL)
progress_path = os.path.join(script_dir, PROGRESS_FILE)


def load_progress():
    if not os.path.exists(progress_path):
        return set()
    with open(progress_path, encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def save_progress(key):
    with open(progress_path, "a", encoding="utf-8") as f:
        f.write(key + "\n")


def check_server():
    """启动前确认服务可访问"""
    print(f"检查服务连通性：{RAG_BASE_URL} ...", end=" ", flush=True)
    try:
        r = requests.get(RAG_BASE_URL, timeout=5)
        print(f"✅ 服务在线（HTTP {r.status_code}）\n")
    except Exception as e:
        # 404/405 也说明服务在线，只是根路径没有路由
        if "404" in str(e) or "405" in str(e):
            print("✅ 服务在线\n")
        else:
            print(f"\n❌ 无法连接服务：{e}")
            print(f"请先启动 Spring Boot 应用，再运行本脚本。")
            sys.exit(1)


def call_eval(question: str) -> dict:
    """调用评测接口，返回 {answer, contexts}"""
    resp = requests.post(
        EVAL_ENDPOINT,
        json={"query": question},
        timeout=TIMEOUT_SEC,
        headers={"Content-Type": "application/json"}
    )
    resp.raise_for_status()
    return resp.json()   # {"answer": "...", "contexts": ["...", "..."]}


def main():
    check_server()

    # 读取测试集
    with open(input_path, encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]

    done = load_progress()
    # 用 source_chunk_id + question 拼成唯一 key，防止同 chunk 多题漏处理
    def row_key(r):
        return f"{r['source_chunk_id']}::{r['question']}"

    remaining = [r for r in rows if row_key(r) not in done]

    print(f"测试集共 {len(rows)} 题，已完成 {len(done)} 题，本次处理 {len(remaining)} 题")
    print(f"输出文件：{output_path}\n")

    if not remaining:
        print("全部已完成！")
        return

    failed = []

    with open(output_path, "a", encoding="utf-8") as out_f:
        for i, row in enumerate(remaining, 1):
            question = row["question"]
            short_q  = question[:50] + "…" if len(question) > 50 else question
            print(f"[{i}/{len(remaining)}] {short_q}", end="  ", flush=True)

            try:
                result = call_eval(question)

                record = {
                    # RAGAS 四元组
                    "question":     question,
                    "answer":       result.get("answer", ""),
                    "contexts":     result.get("contexts", []),
                    "ground_truth": row.get("ground_truth", ""),
                    # 保留元数据，方便后续按维度分析
                    "source_chunk_id": row.get("source_chunk_id", ""),
                    "doc_name":        row.get("doc_name", ""),
                    "doc_type":        row.get("doc_type", ""),
                    "question_type":   row.get("question_type", ""),
                    "difficulty":      row.get("difficulty", ""),
                }
                out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                out_f.flush()
                save_progress(row_key(row))

                ctx_count = len(result.get("contexts", []))
                ans_len   = len(result.get("answer", ""))
                print(f"✅ contexts={ctx_count}，answer={ans_len}字")

            except Exception as e:
                print(f"❌ 失败: {e}")
                failed.append(question[:40])

            time.sleep(SLEEP_BETWEEN)

    print(f"\n{'='*50}")
    print(f"完成！成功 {len(remaining) - len(failed)} 题，失败 {len(failed)} 题")
    if failed:
        print(f"失败题目（前几条）：{failed[:5]}")
    print(f"结果已保存至 {output_path}")
    print(f"\n下一步：运行 run_ragas.py 计算评测指标")


if __name__ == "__main__":
    main()
