# Ragas 测评 Dify 应用

使用 Ragas 评估框架，对比多个 Dify 应用（不同提示词版本/知识库配置）的 RAG 效果。通过相同的测评问题集，量化评估各应用在忠实度、答案相关性、上下文精确性和召回率上的表现差异。

## 工作流程

1. 从 CSV 加载测评问题和标准答案
2. 依次调用各 Dify 应用的工作流 API 获取回答和检索上下文
3. 若检索到的上下文过短（低于阈值），自动通过 Dataset API 拉取相邻 segment 补全
4. 使用 Ragas + OpenAI 对每个应用的回答进行四维度评分
5. 输出汇总对比和逐题详细评分 CSV

## Dify 测评工作流

![Dify 测评工作流流程图](dify测评工作流流程图.png)

### 工作流参数说明

**输入节点（开始节点）**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `question` | string | 是 | 测评问题，由脚本从 CSV 中读取后传入 |
| `promptType` | string | 是 | 提示词版本标识（如 `v1`、`v3`），用于区分不同提示词策略 |

**输出节点（结束节点）**

| 参数 | 类型 | 必填 | 说明 |
|------|------|------|------|
| `answer` | string | **必须** | 模型的最终回答文本，用于 Ragas 评估 |
| `retriever_resources` | array | **必须** | 知识库检索到的上下文列表，每项包含 `content`、`metadata`（含 `dataset_id`、`document_id`、`segment_id`、`segment_position`），用于 Ragas 上下文评估 |

> **注意**：输出节点必须同时包含 `answer` 和 `retriever_resources` 两个字段，缺少任一字段将导致评估数据不完整。`retriever_resources` 需要在工作流中通过变量赋值节点将知识检索节点的原始检索结果传递到结束节点。

## 评估指标

| 指标 | 说明 |
|------|------|
| Faithfulness | 回答是否忠实于检索到的上下文 |
| Answer Relevancy | 回答与问题的相关程度 |
| Context Precision | 检索到的上下文与问题的相关程度 |
| Context Recall | 检索到的上下文是否覆盖了回答所需的全部信息 |

## 环境要求

- Python 3.10+
- Dify 服务已部署并可访问
- OpenAI 兼容 API（用于 Ragas 评估打分和 Embeddings）

## 安装

```bash
python -m venv venv

# Windows
.\venv\Scripts\activate
# Linux/macOS
source venv/bin/activate

pip install ragas langchain-openai openai datasets pandas requests
```

## 配置

编辑 `ragas_dify_eval.py` 顶部的配置区域：

```python
# OpenAI API 配置（用于 Ragas 评估打分）
OPENAI_API_KEY = "your-api-key"
OPENAI_BASE_URL = "https://api.example.com/v1"
OPENAI_MODEL = "gpt-4o-mini"
OPENAI_EMBEDDING_MODEL = "text-embedding-3-small"

DIFY_BASE_URL = "http://localhost"

# 上下文最短长度阈值（字符数），低于此值自动补全相邻 segment
SHORT_CONTEXT_THRESHOLD = 50

# 要对比的 Dify 应用
# dataset_id 为该应用对应的知识库 Dataset API Key（以 dataset- 开头），用于补全过短的上下文 segment
DIFY_APPS = {
    "app1": {
        "name": "OmicsOne-v1",
        "api_key": "app-xxx",
        "base_url": "http://localhost",
        "promptType": "v1",
        "dataset_id": "dataset-xxx",
    },
    "app2": {
        "name": "OmicsOne-v3",
        "api_key": "app-xxx",
        "base_url": "http://localhost",
        "promptType": "v3",
        "dataset_id": "dataset-xxx",
    },
}
```

## 测评数据格式

CSV 文件需包含 `question` 和 `ground_truth` 两列，默认路径为 `测评数据/ragas_testdata.csv`。

## 使用方法

```bash
# 列出已配置的应用
python ragas_dify_eval.py --mode list

# 对比所有已配置应用（默认）
python ragas_dify_eval.py --mode compare

# 只评估第一个应用
python ragas_dify_eval.py --mode single

# 指定要评估的应用
python ragas_dify_eval.py --mode compare --apps app1 app2

# 使用自定义测评数据
python ragas_dify_eval.py --mode compare --csv-file path/to/data.csv
```

### 命令行参数

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--mode` | `compare` 对比所有应用 / `single` 只评估第一个 / `list` 列出配置 | `compare` |
| `--apps` | 要评估的应用 key 列表（空格分隔） | 全部应用 |
| `--csv-file` | CSV 测评数据路径 | `测评数据/ragas_testdata.csv` |

## 输出文件

- `kb_comparison_summary.csv` — 各应用四项指标的平均分汇总
- `kb_comparison_detailed_{promptType}.csv` — 按提示词版本分组的逐题详细评分，包含问题、标准答案、模型回答、检索上下文及各项得分

## 注意事项

- API 密钥请勿提交到版本控制系统
- Dify 应用需配置为工作流模式，输入输出参数要求见上方「Dify 测评工作流」章节
- 评估过程会对每个问题调用 Dify API 和 OpenAI API，注意 API 调用量和费用
