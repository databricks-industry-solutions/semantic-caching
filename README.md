<img src=https://raw.githubusercontent.com/databricks-industry-solutions/.github/main/profile/solacc_logo.png width="600px">

[![Databricks](https://img.shields.io/badge/Databricks-Solution_Accelerator-FF3621?style=for-the-badge&logo=databricks)](https://databricks.com)
[![Serverless](https://img.shields.io/badge/Compute-Serverless-00A1C9?style=for-the-badge)](https://docs.databricks.com/aws/en/compute/serverless/)
[![Databricks Apps](https://img.shields.io/badge/Databricks-Apps-00A1C9?style=for-the-badge)](https://docs.databricks.com/aws/en/dev-tools/databricks-apps/)

## Business Problem
Generative AI systems are transforming industries, with methods like Retrieval Augmented Generation (RAG) and Compound AI systems at the forefront. These systems enhance tasks like information retrieval, decision-making, and content generation but can come with high computational costs.

Semantic caching is a technique widely used to reduce the computational demands of AI systems by storing previously processed queries and responses. This prevents redundant computations for similar queries, improving efficiency by reducing latency and server load. It is especially valuable for scaling agentic applications, where query variations are less common.

Databricks offers an ideal platform for building AI agents with semantic caching through its Mosaic AI solution. It provides integrated components like a vector database, agent framework / evaluation, all governed centrally. This solution accelerator implements semantic caching, optimizing response times and reducing computational overhead for similar queries.

## Reference Architecture
<img src='image/architecture.png' width=800>

## Getting Started

Clone this repository into a Databricks [Git folder](https://docs.databricks.com/aws/en/repos/), attach the notebooks to **serverless compute**, and run them in order:

| Notebook | What it does |
|----------|--------------|
| `00_introduction` | How semantic caching works, and how to choose the similarity threshold |
| `01_data_preparation` | Loads Databricks documentation and creates the Vector Search index for RAG |
| `02_rag_chatbot` | Builds the standard RAG chatbot (LangChain in an MLflow `ResponsesAgent`) |
| `03_rag_chatbot_with_cache` | Creates and warms the semantic cache, and builds the chatbot with caching |
| `04_evaluate` | Compares quality (MLflow LLM judges), latency and cache hit rate of both chatbots |
| `05_cache_eviction` | FIFO and LRU eviction to keep the cache at a bounded size |
| `06_deploy_app` | Deploys both chatbots side by side as a Databricks App |

See [RUNME.md](./RUNME.md) for details, including how to run everything as one job.

## [Vector Lab](https://www.youtube.com/@VectorLab) - Optimise RAG applications with semantic caching on Databricks

[![IMAGE ALT TEXT HERE](https://img.youtube.com/vi/suwphPToYlk/0.jpg)](https://www.youtube.com/watch?v=suwphPToYlk)


## Authors
<ryuta.yoshimatsu@databricks.com>, <nehme.tohme@databricks.com>, <ellen.hirt@databricks.com>

## Project support 

Please note the code in this project is provided for your exploration only, and are not formally supported by Databricks with Service Level Agreements (SLAs). They are provided AS-IS and we do not make any guarantees of any kind. Please do not submit a support ticket relating to any issues arising from the use of these projects. The source in this project is provided subject to the Databricks [License](./LICENSE.md). All included or referenced third party libraries are subject to the licenses set forth below.

Any issues discovered through the use of this project should be filed as GitHub Issues on the Repo. They will be reviewed as time permits, but there are no formal SLAs for support. 

## License

&copy; 2024 Databricks, Inc. All rights reserved. The source in this notebook is provided subject to the Databricks License [https://databricks.com/db-license-source].  All included or referenced third party libraries are subject to the licenses set forth below.

| library | description | license | source |
|---------|-------------|---------|--------|
| databricks-langchain | LangChain integrations for Databricks | Apache 2.0 | https://github.com/databricks/databricks-ai-bridge |
| langchain | Framework for building LLM applications | MIT | https://github.com/langchain-ai/langchain |
| mlflow | Platform for the ML and GenAI lifecycle | Apache 2.0 | https://github.com/mlflow/mlflow |
| streamlit | Framework for data apps | Apache 2.0 | https://github.com/streamlit/streamlit |
