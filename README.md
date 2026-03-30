# Insurance Policy Agent

一个面向保险文档问答的轻量级 RAG 项目。  
当前项目以 Bupa 保险文档为例，完成了从文本切块、向量索引、检索、基于证据生成答案，到答案引用校验的一整套 baseline 流程。

## Features

- 基于保险 PDF 文档构建 RAG 检索问答流程
- 使用 `sentence-transformers/all-MiniLM-L6-v2` 生成向量
- 使用 FAISS 构建向量索引
- 支持多索引检索
- 支持基于 query keyword 的简单路由
- 支持 retrieval 评测（Hit@K / MRR@K）
- 支持答案引用校验，减少幻觉输出

## Project Structure

## Project Structure

```text
insurance-policy-agent/
├─ README.md
│  └─ 项目说明文档，介绍整体目标、流程、运行方式和评测方法
├─ requirements.txt
│  └─ Python 依赖列表

├─ configs/
│  ├─ chunking/
│  │  └─ bupa_baseline_800_150.yaml
│  │     └─ chunk 配置文件，定义 chunk_size、overlap，以及要处理哪些 pages 文件
│  └─ router/
│     └─ bupa_router_v1.yaml
│        └─ 查询路由配置，根据 query 关键词决定检索 gold、retail 或 both 索引

├─ data/
│  ├─ raw/
│  │  └─ 原始 PDF 文档目录
│  ├─ registry/
│  │  └─ docs_registry.csv
│  │     └─ 文档注册表，记录 doc_id、来源、产品名、文档类型、下载时间等元信息
│  └─ processed/
│     ├─ pages_bupa_gold_brochure_v1.jsonl
│     │  └─ Gold brochure 的页级文本数据，每页一条记录
│     ├─ pages_bupa_retail_info_guide_v1.jsonl
│     │  └─ Retail info guide 的页级文本数据，每页一条记录
│     ├─ chunks_bupa_gold_brochure_v1.jsonl
│     │  └─ Gold brochure 切块后的 chunk 数据
│     ├─ chunks_bupa_retail_info_guide_v1.jsonl
│     │  └─ Retail info guide 切块后的 chunk 数据
│     ├─ q.txt / q1.txt / q_fee.txt
│     │  └─ 示例查询文本文件，供 run_query.py 读取
│     └─ index/
│        ├─ bupa_gold_brochure_v1/
│        │  ├─ faiss.index
│        │  │  └─ Gold brochure 的 FAISS 向量索引
│        │  ├─ chunk_meta.jsonl
│        │  │  └─ 与索引向量一一对应的 chunk 元数据
│        │  └─ index_config.json
│        │     └─ 记录建索引时使用的 chunks 文件、模型名、向量维度等
│        └─ bupa_retail_info_guide_v1/
│           ├─ faiss.index
│           │  └─ Retail info guide 的 FAISS 向量索引
│           ├─ chunk_meta.jsonl
│           │  └─ Retail index 对应的 chunk 元数据
│           └─ index_config.json
│              └─ Retail index 的构建配置摘要

├─ src/
│  └─ pipeline/
│     ├─ chunk_pages.py
│     │  └─ 将 pages_*.jsonl 按滑窗方式切分为 chunks_*.jsonl
│     ├─ build_faiss_index.py
│     │  └─ 对 chunk 文本生成 embedding，并构建 FAISS 索引
│     ├─ query_faiss.py
│     │  └─ 单独测试某个 index 的检索结果，便于调试 retrieval
│     ├─ answer_rag.py
│     │  └─ RAG 检索主逻辑：召回候选、anchor 过滤、garbage 过滤、生成 citations 和 context
│     ├─ answer_llm.py
│     │  └─ 基于 retrieval 输出的 evidence 调用 LLM 生成最终答案
│     ├─ validate_answer.py
│     │  └─ 校验答案格式和引用是否合法
│     └─ run_query.py
│        └─ 端到端编排入口，串联 router、retrieval、LLM answer 和 validation

├─ eval/
│  ├─ eval_retrieval_faiss.py
│  │  └─ 离线评测 retrieval 效果，计算 Hit@K 和 MRR@K
│  ├─ analyze_retrieval_results.py
│  │  └─ 分析 retrieval 失败案例，帮助排查 bad case
│  ├─ questions_bupa_gold_small.jsonl
│  │  └─ 小规模检索评测问题集
│  └─ questions_bupa_gold_blind10.jsonl
│     └─ blind 测试问题集，用于更客观地评测 retrieval

└─ reports/
   ├─ retrieval/
   │  └─ 单次 retrieval 结果样例输出
   ├─ answers/
   │  └─ LLM 生成答案样例
   ├─ runs/
   │  └─ 端到端运行结果目录，包含 query、retrieval、answer、validate、run_report
   └─ eval/
      └─ retrieval 评测输出目录，包含 retrieval_results.jsonl 和 report.json


## pineline
RAG Pipeline
当前项目的主流程如下：

原始保险文档先被处理为页级文本 pages_*.jsonl
chunk_pages.py 按配置将页文本切成多个 chunk
build_faiss_index.py 对 chunk 文本生成 embedding，并构建 FAISS 索引
run_query.py 根据 router 配置选择检索哪些索引
answer_rag.py 执行 retrieval，返回 top-k 证据片段和 citations
answer_llm.py 基于 evidence 调用 LLM 生成答案
validate_answer.py 检查答案格式与引用是否合规


## 调用关系图
data/raw/*.pdf
   |
   |  (仓库里未看到 PDF -> pages 的抽取脚本，当前只看得到产物)
   v
data/processed/pages_*.jsonl
   |
   |  chunk config
   |  configs/chunking/bupa_baseline_800_150.yaml
   v
src/pipeline/chunk_pages.py
   |
   v
data/processed/chunks_*.jsonl
   |
   |  embedding model:
   |  sentence-transformers/all-MiniLM-L6-v2
   v
src/pipeline/build_faiss_index.py
   |
   +--> data/processed/index/<index_name>/faiss.index
   +--> data/processed/index/<index_name>/chunk_meta.jsonl
   +--> data/processed/index/<index_name>/index_config.json

==================================================
在线问答主链路
==================================================

query.txt / 用户问题
   |
   v
src/pipeline/run_query.py
   |
   |-- 读取 configs/router/bupa_router_v1.yaml
   |-- 选择 index_set: gold / retail / both
   |-- 可从 query 提取 anchor
   |
   v
src/pipeline/answer_rag.py
   |
   |-- 加载 1个或多个 index_dir
   |-- query embedding
   |-- FAISS search: prefilter_k
   |-- merge 多索引候选
   |-- anchor filter
   |-- garbage text filter
   |-- final topk
   |
   v
reports/runs/<run_name>/retrieval.json
   |
   |  包含:
   |  - citations
   |  - context
   |  - query / topk / anchor 等
   v
src/pipeline/answer_llm.py
   |
   |-- 读取 retrieval.json
   |-- 拼接 evidence
   |-- 调用 Qwen
   |
   v
reports/runs/<run_name>/answer.json
   |
   v
src/pipeline/validate_answer.py
   |
   |-- 校验 bullet 是否带 citation
   |-- 校验 used_citations 是否为 provided 子集
   |
   v
reports/runs/<run_name>/validate.json
reports/runs/<run_name>/run_report.json



Key Retrieval Files
与 retrieval pipeline 直接相关的核心文件包括：

src/pipeline/chunk_pages.py
src/pipeline/build_faiss_index.py
src/pipeline/query_faiss.py
src/pipeline/answer_rag.py
src/pipeline/run_query.py
eval/eval_retrieval_faiss.py
eval/analyze_retrieval_results.py
configs/chunking/bupa_baseline_800_150.yaml
configs/router/bupa_router_v1.yaml
Installation
建议使用虚拟环境：

python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
如果需要调用 Qwen，还需要设置环境变量：

$env:DASHSCOPE_API_KEY="your_api_key"
$env:DASHSCOPE_BASE_URL="https://dashscope-intl.aliyuncs.com/compatible-mode/v1"
Data Preparation
1. Chunk pages
根据配置文件将页级文本切块：

python src/pipeline/chunk_pages.py --config configs/chunking/bupa_baseline_800_150.yaml
输出示例：

data/processed/chunks_bupa_gold_brochure_v1.jsonl
data/processed/chunks_bupa_retail_info_guide_v1.jsonl
2. Build FAISS index
分别为每个 chunk 文件建立索引：

python src/pipeline/build_faiss_index.py --chunks data/processed/chunks_bupa_gold_brochure_v1.jsonl --out_dir data/processed/index/bupa_gold_brochure_v1
python src/pipeline/build_faiss_index.py --chunks data/processed/chunks_bupa_retail_info_guide_v1.jsonl --out_dir data/processed/index/bupa_retail_info_guide_v1
输出目录包含：

faiss.index
chunk_meta.jsonl
index_config.json
Run a Query
先准备一个 query 文本文件，例如：

Set-Content -Path .\data\processed\q.txt -Value 'What are the excess and co-payment details?' -Encoding utf8
然后运行端到端流程：

python src/pipeline/run_query.py ^
  --query_file data/processed/q.txt ^
  --router_config configs/router/bupa_router_v1.yaml ^
  --out_dir reports/runs ^
  --run_name fee_v1
运行后会生成：

reports/runs/fee_v1/query.txt
reports/runs/fee_v1/retrieval.json
reports/runs/fee_v1/answer.json
reports/runs/fee_v1/validate.json
reports/runs/fee_v1/run_report.json
Retrieval Evaluation
使用标注好的问题集评测 retrieval 效果：

python eval/eval_retrieval_faiss.py ^
  --questions eval/questions_bupa_gold_small.jsonl ^
  --index_dir data/processed/index/bupa_gold_brochure_v1 ^
  --out_dir reports/eval/bupa_gold_baseline_800_150 ^
  --topk 10 ^
  --k_eval 3
评测输出：

retrieval_results.jsonl
report.json
其中包括：

Hit@K
MRR@K
如果要分析失败案例，可使用：

python eval/analyze_retrieval_results.py
Output Description
retrieval.json
包含检索阶段输出：

query
index_dirs
citations
context
answer.json
包含 LLM 最终回答及其使用的 citations。

validate.json
用于检查：

每条 bullet 是否带 citation
used_citations 是否为 provided_citation_keys 的子集
回答文本中是否引用了未提供的 citation
Current Limitations
仓库中暂未包含从原始 PDF 提取页级文本 pages_*.jsonl 的脚本
router 目前是基于关键词的简单规则匹配
retrieval 目前以 FAISS dense retrieval baseline 为主，未加入 reranker
answer generation 依赖外部 LLM API
Future Work
增加 PDF 到页级文本的标准化抽取流程
增加 reranker 提升 retrieval 精度
支持更多保险产品和文档类型
引入更完整的端到端 answer evaluation