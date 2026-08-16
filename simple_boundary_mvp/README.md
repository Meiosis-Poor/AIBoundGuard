# Simple Boundary MVP

这个科研原型验证一件事：LLM 能否在看到 patch 之前，按需查询基线项目图并冻结任务边界；程序能否在 patch 产生后，根据图差分确定性判断既有实体的删改是否越界。

```text
基线项目 + 任务
  -> 构建程序事实图 G_before
  -> LLM 查询图并生成边界计划
  -> 编译为边界覆盖图 G_boundary
  -> 在内存中应用 unified diff
  -> 增量构建 G_after 和 DeltaG
  -> 区域/关系规则判断
  -> 人工复核
```

新增文件、函数和变量暂不参与边界裁决，统一进入 `ignored_additions`，后续由功能验证负责。本项目不包含静态扫描、功能测试、数据流、guard、API 合同和自动放行。

## 文件

- `graph.py`：节点、边、邻接索引、LLM 查询和紧凑 JSON 存储。
- `build_graph.py`：提取程序事实，解析横向关系并向文件/模块投影。
- `update_graph.py`：解析并在内存中应用 diff，只重建变更文件。
- `graph_diff.py`：按 stable ID 做 `O(V+E)` 集合差分。
- `boundary.py`：生成、编译和判断边界覆盖层。
- `main.py`：完整流程入口。
- `../llm_client.py`：公共 LLM 客户端。
- `../config.py`：样本名、模型和运行开关。

## 论文与公开源码带来的改进

本轮核对了两篇论文及其公开实现，借鉴的是可在轻量原型中复现的图事实和检索方式，而不是直接搬用其存储或模型框架。

| 工作 | 可借鉴设计 | 公开源码的实际边界 |
|---|---|---|
| [CodexGraph](https://arxiv.org/abs/2408.03910) | `MODULE/CLASS/FUNCTION/METHOD/FIELD/GLOBAL_VARIABLE`、`USES`变量依赖、符号签名、两阶段补边、LLM按需查询图 | [ModelScope Agent v0.7.0历史源码](https://github.com/modelscope/modelscope-agent/tree/v0.7.0/apps/codexgraph_agent)的正式入口仍做全量索引；实验性`AstUpdateEdge`只有定义而没有调用点，论文也未评价diff增量更新 |
| [CodeFuse-CGM](https://github.com/codefuse-ai/CodeFuse-CGM) | `REPO/PACKAGE/FILE/CLASS/FUNCTION/ATTRIBUTE`层级、`calls/imports/extends/implements`横向关系、局部一至二跳Graph RAG、父节点不重复保存子节点正文 | 公开仓库消费预生成图JSON，没有公开论文中的AST建图器；dense adjacency、embedding和模型训练不适合当前MVP |

落实到本原型的改进包括：

- 增加`VARIABLE(GLOBAL/FIELD)`和确定性`USES`，但不把它夸大为完整数据流。
- callable保存`signature`和源码行范围；图中不保存完整代码正文。
- `FILE/CLASS` fingerprint排除已由子节点表示的函数、变量和字段，避免一次修改在父子层重复报告。
- LLM先看图概览，再用受控JSON查询局部节点和邻边；不输入完整图，不让LLM直接生成Cypher。
- 文件和模块投影边保留底层`origin_edge_ids`，高层关系始终可追溯。
- 不引入Neo4j、FAISS、dense adjacency、第二个查询翻译模型或完整CPG。

两篇工作都没有提供可以直接复用并经过实验验证的diff增量算法。因此，本项目采用自己的“内存blob overlay + changed-file重解析 + 语义边刷新”流程；当前先保证正确性，再根据主实验的性能数据决定是否增加反向引用索引。

## 程序事实图

### 层级节点

层级由每个节点唯一的 `owner` 指针表示；它等价于一棵有向包含树，不再重复保存 `CONTAINS/DECLARES` 边。

```text
PROJECT
  -> MODULE（逐级相对目录，根目录为 module:.）
    -> FILE
      -> CLASS / FUNCTION / TEST_CASE / VARIABLE(GLOBAL)
        -> METHOD / VARIABLE(FIELD)
```

| 节点 | 提取方式 | 关键属性 |
|---|---|---|
| `PROJECT` | 每个仓库一个固定根 | `name` |
| `MODULE` | 相对目录逐级建立 | `path/file_count/roles` |
| `FILE` | Python源码、测试、配置、构建和文档文件 | `path/module/role/fingerprint` |
| `CLASS` | Python AST 类声明 | `qualified_name/path/line/fingerprint` |
| `FUNCTION/METHOD/TEST_CASE` | Python AST 函数声明 | 上述属性及 `signature` |
| `VARIABLE` | Python 模块全局变量和类体字段 | `scope/is_constant/qualified_name/fingerprint` |

原型只支持Python源码。局部变量不建节点；Python解析失败时仍保留`FILE`并记录`parse_error`。配置、构建和文档作为边界相关仓库制品保留，但不进行语言级解析；其他语言源码不进入图。

### 横向有向边

| 边 | 权威低层事实 | 高层关系 |
|---|---|---|
| `IMPORTS` | Python 文件导入唯一解析到仓库文件 | 文件到文件 |
| `CALLS` | 函数调用唯一解析到仓库符号 | 投影为文件和模块 `CALLS` |
| `USES` | callable 读取唯一解析的全局变量/字段 | 投影为文件和模块 `USES` |
| `INHERITS` | 类基类唯一解析到仓库类 | 投影为文件和模块 `INHERITS` |
| `TESTS` | 测试用例调用非测试 callable | 投影为文件和模块 `TESTS` |
| `DEPENDS_ON` | 跨模块 `IMPORTS` | 模块到模块 |
| `CONFIGURES` | 配置/构建文件关联其模块或项目 | 文件到模块/项目 |

直接事实使用 `DIRECT/DECLARED`，派生关系使用 `DERIVED`，向上汇总使用 `PROJECTED`。每条投影边保存 `origin_edge_ids`、`support_count`以及调用点或引用次数，因而可以回溯到底层事实；不会把传递调用伪装成直接调用。

动态调用、歧义同名和外部目标不建立确定性边，只在图 metadata 中记录未解析数量。当前调用解析支持同文件、显式导入、`self/cls` 和简单的 `x = Class(); x.method()`。

### 存储与查询

`graph.json`按 stable ID 排序保存紧凑节点数组和边数组。每条边仍显式包含 source/target 的节点下标、类型、来源和属性，因此是完整的有向多重图；运行时使用字典和按需构建的入边、出边、子节点索引。

stable ID 由实体类型、相对路径和 qualified name 构成；边 ID 由 `(source, type, target, origin, key)` 的 SHA-256 截断值生成。哈希是稳定标识，不是内存指针，保存后仍能跨进程、跨机器复现。

LLM 首轮只看到节点/边计数，随后可分页调用：

- `query_nodes`：按类型、名称、owner 和递归范围浏览节点。
- `query_relations`：查看一个节点的入边或出边。
- `submit_boundary`：提交固定 schema 的区域与关系规则。

## 边界覆盖层

边界不是程序节点本身，也不是某一条程序边；它是施加在 `G_before` 和 `DeltaG` 上的约束。边界单独保存为 `graph_boundary`，避免污染程序图差分。

```text
TASK --DEFINES_BOUNDARY--> BOUNDARY_SPEC
BOUNDARY_SPEC --HAS_RULE--> BOUNDARY_RULE

区域规则：BOUNDARY_RULE --APPLIES_TO--> SCOPE_SET --SCOPE_ROOT--> 程序锚点
关系规则：BOUNDARY_RULE --SOURCE_SCOPE/TARGET_SCOPE--> SCOPE_SET
```

`SCOPE_SET`只保存一个或多个根节点。成员在冻结时沿 `owner`确定性展开并保存数量与成员哈希，不为每个后代建立重复边。区域可从模块、文件或符号开始，删改节点沿 `owner` 链收集所有祖先区域规则，并按最高风险合并；细粒度 `CORE` 不能静默覆盖父文件或模块的 `REVIEW_REQUIRED/PROTECTED`。

| 区域 | 既有实体删改结论 |
|---|---|
| `CORE` | `ALLOW` |
| `ADJACENT` | `ALLOW` |
| `REVIEW_REQUIRED` | `REVIEW` |
| `PROTECTED` | `VIOLATION` |
| 未覆盖 | `VIOLATION` |

关系规则约束 `action + edge_type + origin + level + source_scope + target_scope`。直接 `CALLS/IMPORTS/INHERITS/USES` 发生变化且没有匹配规则时默认越界；投影、测试和配置关系默认只作解释证据，避免同一底层变化重复裁决。

边界计划保存任务哈希和基线图哈希。非法节点、非法枚举、哈希不匹配或置信度低于 0.6 时返回 `UNKNOWN`；LLM 不能创造图事实或直接裁决可达性。

## Diff 增量更新

运行流程不再复制整个仓库，也不调用 `git apply`：

```text
顺序解析 unified diff 和 hunk
  -> 对基线文件在内存中严格重放上下文/删除/新增行
  -> 得到 path -> after blob/None 覆盖表
  -> 删除 changed file 拥有的旧节点
  -> 只解析 changed after blob
  -> 清理空模块
  -> 根据已缓存 raw imports/calls/uses/bases 刷新语义边及投影
```

支持文本文件 add/delete/modify/rename、多 hunk、CRLF 和无尾换行标记；拒绝 binary、combined diff、目录逃逸、非 UTF-8 文本以及与基线不匹配的 hunk，不做模糊应用。

当前复杂度为：

```text
diff解析与内存重放：O(|diff| + changed-old-file-bytes)
变更文件AST：O(DeltaS)
关系刷新：O(V + I + C + U + E*h)
图差分：O(V + E)
```

关系仍全局刷新，因为新增/删除符号会改变未修改调用者的解析结果。若实验表明它成为瓶颈，再增加反向引用索引；MVP 不提前引入该复杂度。`BOUNDARY_VERIFY_FULL_REBUILD`使用同一 blob overlay 全量重建并比较内容哈希。

## 运行

入口不接受命令行参数，也不在配置中逐项填写路径。`config.py`只指定样本目录名、模型和运行开关：

```python
BOUNDARY_MODEL = "gpt-5.4-mini"
BOUNDARY_SAMPLE = "abc"
BOUNDARY_REUSE_PLAN = True
BOUNDARY_VERIFY_FULL_REBUILD = True
```

程序固定将`BOUNDARY_SAMPLE = "abc"`解析为：

```text
simple_boundary_mvp/results/abc/
  base/                     # 必需：patch前项目
  task.md                   # 必需：任务描述
  change.diff               # 必需：待审核unified diff
  boundary_plan.json        # 复用时是输入；重新生成时由程序创建

                             # 以下均由程序生成
  graph_before/
  graph_boundary/
  graph_after/
  graph_delta.json
  boundary_report.json
  review_summary.md
```

`BOUNDARY_REUSE_PLAN=True`时读取已有`boundary_plan.json`；设为`False`时调用`BOUNDARY_MODEL`重新生成并覆盖它。现有`legal`、`violation`和`config_violation`目录都已整理成该格式。

在`最小闭环`目录运行：

```powershell
python simple_boundary_mvp\main.py
```

输出包括`graph_before`、`graph_boundary`、`graph_after`、`boundary_plan.json`、`graph_delta.json`、`boundary_report.json`和人工复核摘要。仓库已保存的合法、代码越界和配置越界样例结果分别为`WITHIN_BOUNDARY / VIOLATION / VIOLATION`。

## 能力边界

- `MODULE`来自目录结构，不等于人工声明的业务组件或目标架构层。
- 原型只解析Python；其他语言源码不会进入图，相关diff会被标记为分析缺口。
- `USES`是变量依赖，不是完整 def-use、污点流或数据流图。
- Python re-export、反射、复杂类型传播和动态派发仍可能产生缺边。
- 新增实体不参加当前边界裁决。
- `WITHIN_BOUNDARY`只表示未违反当前规则，不表示功能正确或代码安全。
