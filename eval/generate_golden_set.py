"""
RAG 评测集自动生成脚本
使用 通义千问（阿里云百炼 DashScope） API，读取 knowledge_export.csv，
逐块生成问答对，输出 golden_set.jsonl

使用前：
  pip install openai
  将下方 DASHSCOPE_API_KEY 替换为你的真实 Key
  （获取地址：https://bailian.console.aliyun.com → 右上角头像 → API-KEY）
"""

import csv
import json
import time
import os
import sys

from openai import OpenAI

# ────────────────────────────────────────────
# 配置区（按需修改）
# ────────────────────────────────────────────
# 也支持从环境变量 DASHSCOPE_API_KEY 读取（优先级高于下方写死的 Key）
DASHSCOPE_API_KEY = os.environ.get("DASHSCOPE_API_KEY") or "sk-d6e38ceee1644d8c8e09ac6cdf2dd680"   # ← 替换这里
MODEL           = "qwen3.6-plus"              # 可选：qwen-plus / qwen-plus-latest / qwen-max / qwen-turbo / qwen3-max 等
QUESTIONS_PER_CHUNK = 2                    # 每个chunk生成几道题
SLEEP_BETWEEN  = 0.6                       # 两次请求之间的间隔（秒），避免触发限速

INPUT_CSV      = "knowledge_export.csv"    # 与本脚本放在同一目录
OUTPUT_JSONL   = "golden_set.jsonl"        # 输出文件
PROGRESS_FILE  = "progress.txt"            # 记录已完成的chunk id，支持断点续跑

# ────────────────────────────────────────────
# Prompt 模板
# ────────────────────────────────────────────
PROMPT = """\
你是一个RAG评测数据集构建专家。根据下方文本块，生成 {n} 道测试题。

规则：
1. 问题必须能从原文中直接找到答案，不引入原文以外的知识
2. ground_truth 要忠实于原文，直接引用或简洁改写，不要添加推断内容
3. 原文是中文就出中文题，原文是英文就出英文题
4. question_type 从以下三选一：factual（事实查找）/ comparative（概念对比）/ application（概念应用）
5. difficulty 从以下三选一：easy / medium / hard
6. 只输出 JSON 数组，不要有任何解释、标题或代码块标记

输出格式：
[
  {{
    "question": "问题内容",
    "ground_truth": "标准答案",
    "question_type": "factual",
    "difficulty": "medium"
  }}
]

文本块内容：
{content}
"""

# ────────────────────────────────────────────
# 初始化
# ────────────────────────────────────────────
client = OpenAI(
    api_key=DASHSCOPE_API_KEY,
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)

script_dir = os.path.dirname(os.path.abspath(__file__))
input_path    = os.path.join(script_dir, INPUT_CSV)
output_path   = os.path.join(script_dir, OUTPUT_JSONL)
progress_path = os.path.join(script_dir, PROGRESS_FILE)


def load_progress():
    """读取已完成的 chunk id 集合，支持断点续跑"""
    if not os.path.exists(progress_path):
        return set()
    with open(progress_path, encoding="utf-8") as f:
        return set(line.strip() for line in f if line.strip())


def save_progress(chunk_id):
    with open(progress_path, "a", encoding="utf-8") as f:
        f.write(str(chunk_id) + "\n")


def call_llm(content, retries=3):
    """调用 通义千问 API，超时自动重试，失败抛出异常"""
    prompt = PROMPT.format(n=QUESTIONS_PER_CHUNK, content=content)
    last_err = None
    for attempt in range(1, retries + 1):
        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.3,
                timeout=60,
            )
            raw = response.choices[0].message.content.strip()
            # 清理可能带有的 markdown 代码块包裹
            if raw.startswith("```"):
                parts = raw.split("```")
                raw = parts[1] if len(parts) >= 2 else raw
                if raw.startswith("json"):
                    raw = raw[4:]
                raw = raw.strip()
            return json.loads(raw)
        except Exception as e:
            last_err = e
            err_str = str(e)
            # 认证错误不重试，直接上抛
            if "401" in err_str or "invalid api key" in err_str.lower() or "authorized_error" in err_str:
                raise
            if attempt < retries:
                print(f"(超时，{attempt}/{retries}，5秒后重试)", end=" ", flush=True)
                time.sleep(5)
    raise last_err


def verify_connection():
    """启动前快速验证 API Key 和模型是否可用"""
    print("正在验证 API Key 和模型连通性...", end=" ", flush=True)
    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": "回复数字1"}],
            temperature=0,
            timeout=30,
        )
        print(f"✅ 连通！模型：{MODEL}，回复：{response.choices[0].message.content.strip()[:20]}\n")
    except Exception as e:
        err_str = str(e)
        print(f"\n❌ 验证失败: {e}")
        if "401" in err_str or "InvalidApiKey" in err_str or "Invalid API-key" in err_str:
            print("\n⛔ API Key 无效。请到 https://bailian.console.aliyun.com")
            print("   右上角头像 → API-KEY → 创建/查看，确保 Key 是 sk- 开头。")
            print("   并确认已开通通义千问模型调用权限。")
        elif "Model not exist" in err_str or "model_not_found" in err_str.lower() or "InvalidParameter" in err_str:
            print(f"\n⚠️  模型名 {MODEL} 不存在或当前账号未开通。")
            print("   可在百炼「模型广场」确认可用模型名，常用：qwen-plus / qwen-max / qwen-turbo。")
        elif "timed out" in err_str.lower() or "Connection" in err_str:
            print("\n⚠️  网络超时或连接错误。请：")
            print("   1. 关闭系统代理/VPN（DashScope 在国内直连更快）")
            print("   2. 检查 base_url 是否正确：https://dashscope.aliyuncs.com/compatible-mode/v1")
        sys.exit(1)


def main():
    verify_connection()

    # 读取所有 chunk
    with open(input_path, encoding="utf-8-sig") as f:  # utf-8-sig 自动去除 BOM
        rows = list(csv.DictReader(f))

    total = len(rows)
    done  = load_progress()
    remaining = [r for r in rows if r["id"] not in done]

    print(f"共 {total} 个chunk，已完成 {len(done)} 个，本次处理 {len(remaining)} 个")
    print(f"预计生成题目数：{len(remaining) * QUESTIONS_PER_CHUNK}")
    print(f"输出文件：{output_path}\n")

    if not remaining:
        print("全部已完成！")
        return

    failed = []

    with open(output_path, "a", encoding="utf-8") as out_f:
        for i, row in enumerate(remaining, 1):
            chunk_id = row["id"]
            doc_name = row["doc_name"]
            content  = row["content"]

            # 进度显示
            short_name = doc_name[:45] + "…" if len(doc_name) > 45 else doc_name
            print(f"[{i}/{len(remaining)}] chunk {chunk_id} | {short_name}", end="  ", flush=True)

            try:
                questions = call_llm(content)

                for q in questions:
                    record = {
                        "source_chunk_id": chunk_id,
                        "doc_name":        doc_name,
                        "doc_type":        row["doc_type"],
                        "question":        q.get("question", ""),
                        "ground_truth":    q.get("ground_truth", ""),
                        "question_type":   q.get("question_type", "factual"),
                        "difficulty":      q.get("difficulty", "medium"),
                    }
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")

                out_f.flush()
                save_progress(chunk_id)
                print(f"✅ {len(questions)} 道题")

            except Exception as e:
                print(f"❌ 失败: {e}")
                failed.append(chunk_id)

            time.sleep(SLEEP_BETWEEN)

    print(f"\n{'='*50}")
    print(f"完成！成功处理 {len(remaining) - len(failed)} 个chunk")
    if failed:
        print(f"失败的chunk id（可重跑）: {failed}")
    print(f"结果已保存到 {output_path}")


if __name__ == "__main__":
    main()
