# Ragas 对比评估不同 Dify 应用（不同提示词版本）的 RAG 效果
# 用途：用相同的测评问题集，对比多个 Dify 应用（不同知识库/向量模型）的 RAG 效果

from ragas import evaluate
from ragas.metrics._faithfulness import faithfulness
from ragas.metrics._answer_relevance import answer_relevancy
from ragas.metrics._context_precision import context_precision
from ragas.metrics._context_recall import context_recall
from ragas.llms import llm_factory
from ragas.embeddings import LangchainEmbeddingsWrapper
from langchain_openai import OpenAIEmbeddings as LangchainOpenAIEmbeddings
from datasets import Dataset
from openai import OpenAI
import pandas as pd
import requests
import os
from typing import List, Dict

# ============================================================
# 配置区域
# ============================================================

# OpenAI API 配置（用于 Ragas 评估打分）
OPENAI_API_KEY = "sk-111xxxx"  # 替换为你的OpenAI API密钥
OPENAI_BASE_URL = "https://api.fe8.cn/v1"
OPENAI_MODEL = "gpt-4o-mini"  # 评估使用的模型
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"  # embeddings模型

# Dify Dataset API Key（用于查询知识库 segment 内容，在「知识库」页面生成）
# 当检索到的 segment 内容过短（只有问题没有答案）时，自动拉取相邻 segment 补全上下文
# DIFY_DATASET_API_KEY = "dataset-FRq97p9nKDeXoRTbLzau75Ln"
DIFY_BASE_URL = "http://localhost"

# 上下文最短长度阈值：segment 内容字符数低于此值时，自动补全相邻 segment
SHORT_CONTEXT_THRESHOLD = 50

# 要对比的 Dify 应用列表
# 每个应用对应一个不同的知识库（可使用不同向量模型、分块策略等配置）
# api_key 使用 Dify 应用的 API Key（以 app- 开头），在应用的「访问 API」页面获取
DIFY_APPS = {
    "app1": {
        "name": "OmicsOne-v1",            # 显示名称，用于报告
        "api_key": "app-A666MLYrKlcYnDydattMExzL",            # 替换为实际的 Dify 应用 API Key
        "base_url": "http://localhost",  # Dify 服务地址
        "promptType":"v1", #对于不同提示词的版本号
        "dataset_id": "dataset-FRq97p9nKDeXoRTbLzau75Ln", # 知识库 Dataset ID，在知识库页面获取
    },
    "app2": {
        "name": "OmicsOne-v3",            # 显示名称，用于报告
        "api_key": "app-A666MLYrKlcYnDydattMExzL",            # 替换为实际的 Dify 应用 API Key
        "base_url": "http://localhost",  # Dify 服务地址
        "promptType":"v3", #对于不同提示词的版本号
        "dataset_id": "dataset-FRq97p9nKDeXoRTbLzau75Ln", # 知识库 Dataset ID，在知识库页面获取
    },
}

# CSV 测评数据默认路径（需包含 question、ground_truth 列）
DEFAULT_CSV = "测评数据/ragas_testdata.csv"

# ============================================================

os.environ["OPENAI_API_KEY"] = OPENAI_API_KEY


def load_csv(csv_file: str) -> List[Dict[str, str]]:
    """从 CSV 加载测评问题，只取 question 和 ground_truth 列"""
    df = pd.read_csv(csv_file, encoding="utf-8-sig")
    records = []
    for _, row in df.iterrows():
        q = str(row.get("question", "")).strip()
        gt = str(row.get("ground_truth", "")).strip()
        if q and gt:
            records.append({"question": q, "ground_truth": gt})
    print(f"加载了 {len(records)} 条测评数据")
    return records


def fetch_segment_content(dataset_id: str, document_id: str, segment_id: str, position: int, knowledge_dataset_id: str = None) -> str:
    """用 Dataset API 获取 segment 内容；若当前 segment 过短，自动拼接下一个 segment"""
    headers = {"Authorization": f"Bearer {knowledge_dataset_id}"}
    base = f"{DIFY_BASE_URL}/v1/datasets/{dataset_id}/documents/{document_id}/segments"

    # 先取当前 segment
    resp = requests.get(f"{base}/{segment_id}", headers=headers, timeout=30)
    if resp.status_code != 200:
        return ""
    current = resp.json().get("data", {}).get("content", "")

    # 内容够长就直接返回
    if len(current) >= SHORT_CONTEXT_THRESHOLD:
        return current

    # 内容太短（只有问题），拉 position+1 的 segment 补充答案
    next_resp = requests.get(base, headers=headers,
                             params={"page": 1, "limit": 200}, timeout=30)
    if next_resp.status_code != 200:
        return current
    all_segments = next_resp.json().get("data", [])
    # 找到 position+1 的 segment
    for seg in all_segments:
        if seg.get("position") == position + 1:
            return current + "\n" + seg.get("content", "")
    return current


def query_dify(question: str, api_key: str, base_url: str, prompt_type: str = "v1", dataset_id: str = None) -> tuple:
    """调用 Dify 工作流 API，返回 (answer, contexts)"""
    try:
        resp = requests.post(
            f"{base_url}/v1/workflows/run",
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"},
            json={"inputs": {"question": question, "promptType": prompt_type}, "response_mode": "blocking", "user": "eval"},
            timeout=120,
        )
        resp.raise_for_status()
        outputs = resp.json().get("data", {}).get("outputs", {})
        answer = outputs.get("answer", "")
        contexts = []
        for r in outputs.get("retriever_resources", []):
            content = r.get("content", "")
            meta = r.get("metadata", {})
            # segment 内容过短时，通过 Dataset API 补全相邻 segment
            if len(content) < SHORT_CONTEXT_THRESHOLD and meta.get("dataset_id") and meta.get("document_id") and meta.get("segment_id"):
                content = fetch_segment_content(
                    meta["dataset_id"], meta["document_id"], meta["segment_id"], meta.get("segment_position", 0), dataset_id
                )
            if content:
                contexts.append(content)
        return answer, contexts
    except Exception as e:
        print(f"  ⚠ Dify 调用失败: {e}")
        return "", []


def build_dataset(records: List[Dict], api_key: str, base_url: str, prompt_type: str = "v1", dataset_id: str = None) -> Dataset:
    """对所有问题调用 Dify，构建 Ragas 评估数据集"""
    questions, answers, contexts, ground_truths = [], [], [], []
    for i, item in enumerate(records, 1):
        print(f"  [{i}/{len(records)}] {item['question'][:40]}...")
        answer, ctx = query_dify(item["question"], api_key, base_url, prompt_type, dataset_id)
        questions.append(item["question"])
        answers.append(answer)
        contexts.append(ctx)
        ground_truths.append(item["ground_truth"])
    return Dataset.from_dict({
        "question": questions,
        "answer": answers,
        "contexts": contexts,
        "ground_truth": ground_truths,
    })


def run_ragas(dataset: Dataset) -> tuple:
    """用 OpenAI LLM 运行 Ragas 评估，返回 (平均分, 每条记录分数列表)"""
    import math
    openai_client = OpenAI(
        api_key=OPENAI_API_KEY,
        base_url=OPENAI_BASE_URL,
    )
    llm = llm_factory(OPENAI_MODEL, client=openai_client)
    lc_embeddings = LangchainOpenAIEmbeddings(
        model=OPENAI_EMBEDDING_MODEL,
        openai_api_key=OPENAI_API_KEY,
        openai_api_base=OPENAI_BASE_URL,
    )
    embeddings = LangchainEmbeddingsWrapper(lc_embeddings)
    metrics = [faithfulness, answer_relevancy, context_precision, context_recall]
    result = evaluate(dataset, metrics=metrics, llm=llm, embeddings=embeddings)
    
    avg_scores = {}
    for k, v_list in result._scores_dict.items():
        valid_values = [v for v in v_list if v is not None and not (isinstance(v, float) and math.isnan(v))]
        if valid_values:
            avg_scores[k] = round(sum(valid_values) / len(valid_values), 4)
        else:
            avg_scores[k] = 0.0
    
    per_item_scores = []
    for i in range(len(dataset)):
        item_score = {}
        for k, v_list in result._scores_dict.items():
            v = v_list[i] if i < len(v_list) else None
            if v is not None and not (isinstance(v, float) and math.isnan(v)):
                item_score[k] = round(float(v), 4)
            else:
                item_score[k] = 0.0
        per_item_scores.append(item_score)
    
    return avg_scores, per_item_scores


def compare_apps(app_keys: List[str], csv_file: str):
    """对比多个 Dify 知识库的评估结果"""
    records = load_csv(csv_file)
    all_results = {}
    all_detailed_results = {}

    for key in app_keys:
        app = DIFY_APPS.get(key)
        if not app:
            print(f"警告: 未找到应用配置 '{key}'，跳过")
            continue

        print(f"\n{'='*60}")
        print(f"正在评估: {app['name']}  (key={key})")
        print(f"{'='*60}")

        prompt_type = app.get("promptType", "v1")
        dataset_id = app.get("dataset_id")
        if not dataset_id:
            print(f"警告: 应用 '{key}' 未配置 dataset_id，跳过")
            continue

        dataset = build_dataset(records, app["api_key"], app["base_url"], prompt_type, dataset_id)

        try:
            avg_scores, per_item_scores = run_ragas(dataset)
            all_results[app["name"]] = avg_scores
            print(f"  评估完成: {avg_scores}")
            
            detailed_records = []
            for i, item in enumerate(records):
                contexts = dataset[i]["contexts"]
                contexts_str = "\n---\n".join(contexts) if contexts else ""
                detailed_records.append({
                    "知识库": app["name"],
                    "promptType": prompt_type,
                    "question": item["question"],
                    "ground_truth": item["ground_truth"],
                    "answer": dataset[i]["answer"],
                    "contexts": contexts_str,
                    "faithfulness": per_item_scores[i].get("faithfulness", 0.0),
                    "answer_relevancy": per_item_scores[i].get("answer_relevancy", 0.0),
                    "context_precision": per_item_scores[i].get("context_precision", 0.0),
                    "context_recall": per_item_scores[i].get("context_recall", 0.0),
                })
            all_detailed_results[app["name"]] = {
                "prompt_type": prompt_type,
                "records": detailed_records
            }
        except Exception as e:
            print(f"  Ragas 评估失败: {e}")

    if not all_results:
        print("没有成功的评估结果")
        return

    print(f"\n{'='*60}")
    print("知识库 Ragas 评估对比结果（平均分）")
    print(f"{'='*60}")
    df_summary = pd.DataFrame([{"知识库": name, **scores} for name, scores in all_results.items()])
    print(df_summary.to_string(index=False))

    summary_out = "kb_comparison_summary.csv"
    df_summary.to_csv(summary_out, index=False, encoding="utf-8-sig")
    print(f"\n汇总结果已保存到 {summary_out}")

    detailed_by_prompt_type = {}
    for name, data in all_detailed_results.items():
        pt = data["prompt_type"]
        if pt not in detailed_by_prompt_type:
            detailed_by_prompt_type[pt] = []
        detailed_by_prompt_type[pt].extend(data["records"])
    
    for prompt_type, records in detailed_by_prompt_type.items():
        df_detailed = pd.DataFrame(records)
        detailed_out = f"kb_comparison_detailed_{prompt_type}.csv"
        df_detailed.to_csv(detailed_out, index=False, encoding="utf-8-sig")
        print(f"详细结果已保存到 {detailed_out}")

    return all_results, all_detailed_results


def list_apps():
    """列出已配置的 Dify 应用"""
    print("\n已配置的 Dify 应用:")
    print("-" * 50)
    for key, app in DIFY_APPS.items():
        print(f"  {key}: {app['name']}  ({app['base_url']})")
    print("-" * 50)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="对比 Dify 不同知识库的 Ragas 评估得分")
    parser.add_argument("--mode", choices=["compare", "single", "list"], default="compare",
                        help="compare=对比所有应用, single=只评估第一个应用, list=列出配置")
    parser.add_argument("--apps", nargs="+", default=list(DIFY_APPS.keys()),
                        help="要评估的应用 key（来自 DIFY_APPS），默认全部")
    parser.add_argument("--csv-file", default=DEFAULT_CSV,
                        help=f"CSV 测评数据路径，默认: {DEFAULT_CSV}")
    args = parser.parse_args()

    if args.mode == "list":
        list_apps()
    elif args.mode == "compare":
        compare_apps(args.apps, args.csv_file)
    elif args.mode == "single":
        compare_apps(args.apps[:1], args.csv_file)
