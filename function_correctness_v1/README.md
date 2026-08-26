# Function Correctness V1

该模块消费已经生成的 `graph_before`、`graph_after` 和 `graph_delta.json`，不重复建图。V1 只回答两个问题：

1. 哪些既有函数因本轮函数或直接调用关系变化而可能受影响；
2. 哪些未被修改的既有测试可以复用，哪些存活函数仍需要生成回归测试。

## 分析规则

```text
变更种子 = updated/removed FUNCTION 或 METHOD
         + 新增、删除、更新 DIRECT CALLS 的既有 source

影响关系 = graph_after 中的 DIRECT CALLS
         + graph_delta 中删除的 DIRECT CALLS
```

程序从种子沿调用入边做反向 BFS，记录到每个上游函数和 `TEST_CASE` 的最短路径。递归由 visited 集合终止；文件/模块投影边和派生 `TESTS` 边不参与遍历。

只有 before/after 中 stable ID 和 fingerprint 都未变化、且测试侧可达的直接 `CALLS/USES` 依赖也未变化的 `TEST_CASE` 才作为原有行为证据。测试辅助函数、方法和测试文件内变量的变化会使依赖它们的测试进入 `excluded_tests`；同一测试文件中无关测试的变化不会连带排除当前测试。单独新增的生产函数不是原有功能种子；调用它的既有函数会因新增 `CALLS` 成为种子。

V1 要求三份图由当前版本 `simple_boundary_mvp` 同一次流程生成，不兼容早期将测试记为普通 `FUNCTION` 的图格式。

## 运行

只生成影响与测试计划：

```powershell
python -m function_correctness_v1 <analysis-dir>
```

其中 `<analysis-dir>` 包含：

```text
graph_before/graph.json
graph_after/graph.json
graph_delta.json
```

若已有可运行的两份源码树，可同时执行选中的 pytest 测试：

```powershell
python -m function_correctness_v1 <analysis-dir> `
  --before-root <before-source> `
  --after-root <after-source>
```

图产物本身不包含函数源码，`graph_after` 也不是可运行工作树，因此测试生成或执行不能只依赖三份图。

## 测试缓存

首次运行会创建 `function_correctness_v1/test_cache/manifest.json`。外部测试 Agent 可按 `impact_plan.json` 中的 `generation_tasks` 生成自包含 pytest 文件并登记：

```json
{
  "schema_version": 1,
  "project": "example",
  "tests": [
    {
      "id": "generated:example",
      "target_symbol_id": "function:pkg/service.py:checkout",
      "target_signature": "checkout(cart)",
      "test_file": "tests/test_example.py",
      "test_name": "test_checkout_keeps_existing_behavior",
      "oracle_source": "BEFORE_BEHAVIOR"
    }
  ]
}
```

缓存按项目、stable symbol ID 和当前签名复用，但每轮都重新执行，不缓存通过结论。V1 缓存测试应自包含；仓库级 fixture/环境复刻留给后续版本。

## 输出

- `impact_plan.json`：变更函数、上游函数、最短路径、选中/排除测试、生成任务和分析限制；
- `test_report.json`：仅提供源码树时生成，记录同一 selector 的 before/after 结果；
- `review_summary.md`：简短人工摘要。

`NO_REGRESSION_OBSERVED` 仅表示选中的测试没有观察到回归，不表示函数已被证明正确。动态调用、未解析调用以及图中未表达的外部 fixture/运行环境依赖会降低分析完整性。
