# 飞答无人机助手（RAG + Agent）

## 启动

1. 准备环境变量（推荐复制一份本地 `.env`）

```bash
cp .env.example .env
```

在 `.env` 中填写：

- `DASHSCOPE_API_KEY`：DashScope/Qwen API Key
- `APP_PASSWORD`：可选，Streamlit 访问口令（不填则不启用）

2. 安装依赖

```bash
.venv/bin/python -m pip install -U streamlit
```

3. 启动 Web UI

```bash
.venv/bin/python -m streamlit run app.py
```

## 评测

评测入口在 `evaluation/run_eval.py`。

```bash
.venv/bin/python -m evaluation.run_eval --mode full --testset data/eval/test_questions.json --out runs/eval_full
```

如果不想依赖 API Key，可先跑离线检索评测：

```bash
.venv/bin/python -m evaluation.run_eval --mode retrieval --testset data/eval/test_questions.json --out runs/eval_retrieval --k 5
```

## Rerank（可选）

项目默认关闭重排序，避免首次运行触发模型下载影响体验。如需开启：

1. 修改 `config/chroma.yml`：

- `rerank.enabled: true`

2. 安装依赖（首次会下载重排序模型）：

```bash
pip install "sentence-transformers>=2.6.0" "transformers>=4.40" "torch>=2.1" "huggingface-hub"
```

## MCP（工具扩展）

项目内置一个最小可跑的 MCP stdio 工具服务端，Agent 通过 MCP Client 调用外部工具能力，实现“RAG 查知识 + MCP 连工具 + ReAct 决策编排”的结构化扩展。

- MCP Server：`agent/tools/mcp_drone_server.py`
- MCP Client：`agent/tools/mcp_stdio_client.py`

当前提供的 MCP 工具：

- `weather_get`：查询指定城市天气（离线 mock 数据）
- `flight_log_analyze`：飞行日志分析（离线规则）
- `no_fly_zone_check`：禁飞/限飞风险提示（离线规则）

你可以在 Web UI 中直接提问触发工具调用，例如：

- “查询杭州今天适合起飞吗？风大不大？”
- “我有一段飞行日志：GPS signal weak, low battery，帮我分析原因并给建议”
- “我想在机场附近航拍，是否存在禁飞风险？”

## 运行说明

- `APP_PASSWORD` 不为空时，会启用一个最小的访问口令保护。
- 若生成服务不可用，会返回检索到的参考资料片段作为兜底输出。
