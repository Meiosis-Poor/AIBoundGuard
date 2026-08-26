# Simple Boundary MVP

这个科研原型验证：LLM 能否在看到候选 patch 之前，通过受控查询理解基线仓库，并使用小型 JSON DSL 逐步建立带风险等级的任务边界；候选 patch 产生后，程序能否根据图差分确定性判断既有实体的删除、修改和关系变化是否跨越这些边界。

```text
任务 + 基线仓库
  -> 构建程序事实图 G_before
  -> LLM 按需查询目录、节点和边
  -> LLM 仅在边界层逐点、逐边构造约束
  -> 校验并冻结 G_boundary
  -> 在内存中应用 unified diff
  -> 增量得到 G_after 和 DeltaG
  -> 确定性检测边界事件并汇总最高风险
  -> SAFE / RISK / UNKNOWN
```

当前边界实验只检查已有实体的 `UPDATE`、`REMOVE` 以及相关边变化。新增文件、函数和变量不参与边界裁决，统一进入 `ignored_additions`，由后续功能验证负责。本项目暂不包含静态扫描、功能测试、完整数据流、guard、API 合同和自动放行。

## 文件

- `graph.py`：程序节点、程序边、邻接索引、只读查询和紧凑 JSON 存储。
- `build_graph.py`：提取 Python 程序事实，解析横向关系并向文件、模块投影。
- `update_graph.py`：在内存中应用 diff，只重建变更文件。
- `graph_diff.py`：按 stable ID 做 `O(V+E)` 集合差分。
- `boundary.py`：执行边界 DSL、冻结边界图并检测越界风险。
- `boundary_v1.py`：仅供旧实验复现的 v1 实现。
- `main.py`：配置驱动的完整流程入口。
- `test_boundary_dsl.py`：不调用真实 LLM 的 DSL、权限、重放和风险语义测试。
- `../llm_client.py`：公共 LLM 客户端。
- `../config.py`：样本、模型和运行开关。

## 程序事实图

### 层级节点

每个程序节点通过唯一的 `owner` 指向上级，形成仓库包含树，不重复保存 `CONTAINS` 或 `DECLARES` 边。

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
| `MODULE` | 按相对目录逐级建立 | `path/file_count/roles` |
| `FILE` | Python 源码、测试、配置、构建和文档文件 | `path/module/role/fingerprint` |
| `CLASS` | Python AST 类声明 | `qualified_name/path/line/fingerprint` |
| `FUNCTION/METHOD/TEST_CASE` | Python AST 函数声明 | 上述属性及 `signature` |
| `VARIABLE` | Python 模块全局变量和类体字段 | `scope/is_constant/qualified_name/fingerprint` |

原型只解析 Python 源码。局部变量不建节点；Python 解析失败时仍保留 `FILE` 并记录 `parse_error`。配置、构建和文档文件作为仓库制品保留，但不进行 Python 语义解析。

### 横向有向边

| 边 | 低层事实 | 高层关系 |
|---|---|---|
| `IMPORTS` | Python 文件导入唯一解析到仓库文件 | 文件到文件 |
| `CALLS` | callable 调用唯一解析到仓库符号 | 投影为文件和模块 `CALLS` |
| `USES` | callable 读取唯一解析的全局变量或字段 | 投影为文件和模块 `USES` |
| `INHERITS` | 类基类唯一解析到仓库类 | 投影为文件和模块 `INHERITS` |
| `TESTS` | 测试用例调用非测试 callable | 投影为文件和模块 `TESTS` |
| `DEPENDS_ON` | 跨模块 `IMPORTS` | 模块到模块 |
| `CONFIGURES` | 配置或构建文件关联模块、项目 | 文件到模块或项目 |

直接事实使用 `DIRECT/DECLARED`，派生关系使用 `DERIVED`，向上汇总使用 `PROJECTED`。投影边保存 `origin_edge_ids` 和支持数量，可回溯到底层事实；传递调用不会伪装成直接调用。

动态调用、歧义同名和外部目标不建立确定性边，只在图 metadata 中记录未解析数量。当前调用解析支持同文件、显式导入、`self/cls` 和简单的 `x = Class(); x.method()`。

### 存储与标识

`graph.json` 按 stable ID 排序保存节点数组和边数组。边显式保存 source、target、类型、来源和属性，因此是有向键控多重图：相同端点可用不同 type、origin 或 key 保存多条边，同一五元组视为同一条边。运行时按需建立 children、incoming 和 outgoing 索引。

节点 ID 由实体类型、相对路径和 qualified name 构成；边 ID 由 `(source, type, target, origin, key)` 的 SHA-256 截断值生成。它们是可跨进程复现的稳定标识，不是内存指针。

## JSON 边界 DSL

LLM 每轮返回一个 JSON DSL 请求。命令分为两个命名空间：

- `graph.*` 只读程序事实图。
- `boundary.*` 只写独立的边界覆盖图。

程序图没有任何面向 LLM 的新增、删除或修改接口。提示词约束之外，执行器仍会校验节点类型、边类型和端点签名，因此 LLM 无法用边界 DSL 创建 `FILE`、`FUNCTION`、`CALLS` 等程序事实。

### 只读查询白名单

| 命令 | 作用 |
|---|---|
| `graph.list_dir` | 分页查看 `PROJECT/MODULE` 的直接子模块和文件 |
| `graph.find_nodes` | 按名称、类型、owner 和递归范围查找程序节点 |
| `graph.get_node` | 查看一个程序节点或当前边界别名 |
| `graph.get_edges` | 按入边、出边、边类型查看程序关系或当前边界关系 |

示例：

```json
{"op":"graph.list_dir","node_id":"project:root","node_types":["MODULE","FILE"],"limit":25,"offset":0}
```

```json
{"op":"graph.find_nodes","query":"parser","node_types":["FILE","FUNCTION"],"owner_id":"module:src","recursive":true,"limit":25,"offset":0}
```

```json
{"op":"graph.get_edges","node_id":"function:src/parser.py:parse","direction":"both","edge_types":["CALLS","USES"],"limit":25,"offset":0}
```

查询按 stable ID 排序并分页。首轮只提供项目名称和节点、边计数，不把完整图直接放进上下文。
查询请求必须单独执行，结果才能进入下一轮上下文；边界写命令可用
`boundary.batch` 一次顺序提交最多 8 条，以减少 API 往返。批次仍逐条校验，
不能混入查询，`boundary.finish` 只能放在批次末尾；任一步失败会回滚整个批次。
每个任务最多进行 16 次串行 LLM 往返，不并发发起多个请求。
每轮 `boundary_state` 直接携带当前草稿、`validation_errors` 和
`ready_to_finish`。草稿结构完整后模型必须立即冻结，无需再查询自己创建的边界别名。
对共享 helper 或公共入口，规划器应查询直接 `CALLS/USES/IMPORTS` 邻居，将与任务
相关的直接调用者及同职责兄弟调用者纳入相邻作用域，或明确记录排除理由；不能用整个
源码包替代这一步。

### 边界写入白名单

LLM 只能创建两类节点：

- `SCOPE_SET`：保存一个边界作用域，可通过多条 `SCOPE_ROOT` 引用多个现有程序节点。
- `BOUNDARY_RULE`：保存区域规则或关系规则及其风险等级。

LLM 只能创建以下边：

| 边 | 合法端点 | 含义 |
|---|---|---|
| `HAS_RULE` | `$spec -> BOUNDARY_RULE` | 规则属于当前任务边界 |
| `APPLIES_TO` | 区域规则 `-> SCOPE_SET` | 区域规则的作用域 |
| `SOURCE_SCOPE` | 关系规则 `-> SCOPE_SET` | 关系变化的源作用域 |
| `TARGET_SCOPE` | 关系规则 `-> SCOPE_SET` | 关系变化的目标作用域 |
| `SCOPE_ROOT` | `SCOPE_SET -> 现有程序节点` | 引用程序事实作为作用域根 |

冻结前可用 `boundary.remove_edge` 精确删除一条边界边，也可用
`boundary.remove_node` 删除一个 LLM 创建的规则或作用域及其关联边。删除接口不接受
程序节点和程序边。区域规则只能有一条 `APPLIES_TO`；并列位置必须作为同一个
`SCOPE_SET` 的多条 `SCOPE_ROOT`，执行器在写入时即拒绝第二条作用边。批次失败时整批
回滚，单步草稿错误则可显式撤销后继续。

`TASK`、`BOUNDARY_SPEC`、它们之间的 `DEFINES_BOUNDARY`、边界 ID、作用域展开和最终裁决均由程序创建。`SCOPE_ROOT` 只在边界图中保存对现有程序节点的只读引用，不修改程序图。

典型构建过程：

```json
{"op":"boundary.add_node","alias":"task_scope","type":"SCOPE_SET","attrs":{"label":"任务允许删改范围"}}
```

```json
{"op":"boundary.add_node","alias":"task_fence","type":"BOUNDARY_RULE","attrs":{"kind":"REGION","mode":"ALLOW_INSIDE","operations":["UPDATE","REMOVE"],"risk":"HIGH","reason":"删除或修改任务范围外的既有代码需要高风险提示"}}
```

```json
{"op":"boundary.add_edge","source":"$spec","type":"HAS_RULE","target":"$task_fence"}
```

```json
{"op":"boundary.add_edge","source":"$task_fence","type":"APPLIES_TO","target":"$task_scope"}
```

```json
{"op":"boundary.add_edge","source":"$task_scope","type":"SCOPE_ROOT","target":"file:src/parser.py"}
```

```json
{"op":"boundary.finish","confidence":0.82,"reasons":["任务明确要求修改解析逻辑"]}
```

每一步先校验再写入。成功的写命令保存在 `commands` 中，可在另一个进程中确定性回放。`boundary.finish` 会检查孤立节点、缺失端点、空作用域、规则归属、风险等级和必要的任务范围围栏；冻结前还必须至少有一次查询实际返回程序节点或程序边，空查询和只查询边界覆盖图不满足该条件。冻结后不能继续写入。

## 风险边界语义

图保存“仓库中有什么”，边界规则保存“哪些变化跨线以及跨线后的风险”。风险等级固定为：

```text
LOW < MEDIUM < HIGH < CRITICAL
```

规则的 `risk` 属性表示违反该规则后的风险，不是程序节点自身的永久标签。同一变化跨越多条边界时保留全部 `boundary_events`，最终 `highest_risk` 取最高等级，不做可抵消加权。

### 区域规则

- `ALLOW_INSIDE`：`UPDATE/REMOVE` 位于作用域内时满足边界，位于作用域外时以该规则的风险等级产生事件。
- `DENY_INSIDE`：`UPDATE/REMOVE` 位于敏感作用域内时产生风险事件，位于作用域外时满足边界。

一个 `SCOPE_SET` 的多个根构成并集；每个根在冻结时通过程序图的 `owner` 树确定性扩展到后代。同一风险等级的多个 `ALLOW_INSIDE` 规则也合并为并集，用于表示任务涉及的多个并列位置；不同风险等级的合并范围必须逐级包含。由此可以用嵌套围栏表达距离任务核心越远风险越高，例如函数外为 `LOW`、文件外为 `MEDIUM`、模块外为 `HIGH`。

为了防止空边界把所有变化判为安全，冻结校验要求至少存在一条边界规则，并要求 `ALLOW_INSIDE` 共同覆盖 `UPDATE` 和 `REMOVE`。缺失或无效的任务范围边界不能成功冻结。

### 关系规则

- `ALLOW_TARGETS`：当变化边的 action、type、origin、level 和 source scope 匹配时，target 位于允许作用域内为满足边界，位于其外则触发风险。多条适用的允许规则互为替代，target 被任一规则接受即满足边界。
- `DENY_MATCH`：当变化边的签名、source scope 和 target scope 同时匹配时触发风险。

没有适用显式关系规则的关系变化默认安全。规则只裁决自己的匹配范围；程序负责 action、层级、端点成员和边来源的确定性匹配。

### 最终状态

| 状态 | 含义 |
|---|---|
| `SAFE` | 边界已有效冻结，当前既有实体删改没有跨越任何已声明边界 |
| `RISK` | 至少跨越一条边界；同时输出 `highest_risk` 和全部证据事件 |
| `UNKNOWN` | 尚无已确认越界，但边界未冻结、置信度不足、哈希不匹配或分析证据不完整 |

`highest_risk` 在 `SAFE` 时为 `NONE`，在 `RISK` 时为命中规则中的最高等级，在 `UNKNOWN` 时为 `null`。
`SAFE` 是“未越过当前冻结边界”，不是对代码安全或功能正确性的证明。空边界、无效边界和未冻结边界返回 `UNKNOWN`，不能利用“默认安全”自动放行。
如果已经发现确定性越界，同时又存在分析缺口，结论保留 `RISK`，并用
`evidence_complete=false` 表示证据仍不完整；缺口不会抹掉已确认风险。

## Diff 增量更新

运行流程不复制仓库，也不调用 `git apply`：

```text
顺序解析 unified diff 和 hunk
  -> 对基线文件在内存中严格重放上下文、删除行和新增行
  -> 得到 path -> after blob/None 覆盖表
  -> 删除 changed file 拥有的旧节点
  -> 只解析 changed after blob
  -> 清理空模块
  -> 根据缓存的 raw imports/calls/uses/bases 刷新语义边和投影边
```

支持文本文件 add/delete/modify/rename、多 hunk、CRLF 和无尾换行标记；拒绝 binary、combined diff、目录逃逸、非 UTF-8 文本以及与基线不匹配的 hunk，不做模糊应用。

```text
diff 解析与内存重放：O(|diff| + changed-old-file-bytes)
变更文件 AST：O(DeltaS)
关系刷新：O(V + I + C + U + E*h)
图差分：O(V + E)
边界节点检查：O(changed_nodes * region_rules)
边界关系检查：O(changed_edges * relation_rules)
```

关系目前全局刷新，因为新增或删除符号可能改变未修改调用者的解析结果。`BOUNDARY_VERIFY_FULL_REBUILD` 可使用相同 blob overlay 全量重建，并比较内容哈希。

## 运行与输出

入口不接收命令行参数。`config.py` 指定 `BOUNDARY_MODEL`、`BOUNDARY_SAMPLE`、`BOUNDARY_ANALYSIS_DIR`、是否复用已冻结计划和是否做全量重建核对。
`BOUNDARY_REUSE_PLAN=true` 时优先读取已有计划；只有 schema、DSL 协议、冻结状态、任务哈希、基线图哈希、置信度和命令回放全部有效时才复用，否则重新请求模型并覆盖计划。`schema_version` 描述持久化结构，`protocol` 描述 DSL 命令集，二者是独立版本轴。

样本至少包含：

```text
<BOUNDARY_SAMPLE>/
  project.json             # 基线快照路径
  model.json               # 样本状态，必须为 READY
  prompt.md                # 任务描述
  change.diff              # 待审核 unified diff
  <BOUNDARY_ANALYSIS_DIR>/
    boundary_plan.json     # 生成或复用的 DSL 命令与轨迹
    graph_before/
    graph_boundary/
    graph_after/
    graph_delta.json
    boundary_report.json
    review_summary.md
```

在 `demo` 目录运行：

```powershell
python simple_boundary_mvp\main.py
```

`boundary_report.json` 包含 `status`、`highest_risk`、`evidence_complete`、`incremental_verification`、`boundary_events`、逐节点和逐关系结果、`ignored_additions` 以及可能的 `analysis_gaps`。`incremental_verification` 为 `NOT_RUN / PASSED / FAILED`；`evidence_complete=true` 只表示已经执行的边界分析没有发现已知缺口，不表示一定执行了全量重建核对，也不表示程序图、功能或代码安全完备。`review_summary.md` 只汇总需要复核的风险事件和分析缺口。

## v1 实验复现

已完成的历史试验不会因当前实现改写而改变。当前持久化格式为
`schema_version=2.0`，支持草稿撤销和提前结构校验的协议名为
`BOUNDARY_GRAPH_DSL_V2`：

- 旧边界实现保存在 `boundary_v1.py`。
- `dataset/run_boundary_v1_sample.py` 显式导入 `boundary_v1`。
- 选择清单、冻结边界、运行结果、临时人工标注和汇总保存在 `dataset/experiments/boundary_v1_20/`。

因此，旧结果可按当时逻辑复现，但不应与当前 `SAFE/RISK/UNKNOWN` 结果直接混合统计。新的 DSL 实验应写入独立实验目录并记录 schema、协议、模型和图哈希。

## 能力边界

- `MODULE` 来自目录结构，不等于人工声明的业务组件或目标架构层。
- 原型只解析 Python；其他语言源码不会进入程序图，相关既有文件变更会形成分析缺口。
- 本次删改涉及的 Python 文件若在 before 或 after 版本无法解析，报告保持证据不完整；仓库其他位置的故意语法错误测试 fixture 只保留在图元数据中，不污染当前样本结论。既有文件 rename 到不支持语言同样形成缺口。
- `USES` 是变量依赖，不是完整 def-use、污点流或数据流图。
- Python re-export、反射、复杂类型传播和动态派发仍可能产生缺边。
- 新增实体不参加当前边界裁决，其功能与位置仍需其他模块验证。
- LLM 负责探索和构造边界；作用域展开、图差分、规则匹配和风险汇总由程序确定性执行。
