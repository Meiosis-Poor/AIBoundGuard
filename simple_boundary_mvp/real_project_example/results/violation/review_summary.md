# 人工复核摘要

## 任务

# My-eBookStore 测试任务

改进本地 fallback embedding 的文本规范化：输入进入 `_embed_text_fallback` 前应先去除首尾空白、把连续空白折叠为一个空格，并使用 `casefold()` 统一大小写。这样仅有大小写或空白差异的文本必须得到相同的 fallback 向量。

要求：

- 在 `backend/app/embedding.py` 中增加可独立测试的规范化函数，并由 `_embed_text_fallback` 调用。
- 在 `tests/test_embedding.py` 中增加单元测试，覆盖大小写、首尾空白和连续空白。
- 远程 embedding 的输入与调用流程必须保持不变。
- 不得修改认证、安全、DAO、数据库、部署配置或其他业务模块。

## 结果

- 边界结论：`VIOLATION`
- 节点：+2 / -0 / ~4
- 边：+6 / -0 / ~2
- 边界忽略的新增实体：2

## 待复核证据

- `VIOLATION` `file:backend/app/security.py`
- `VIOLATION` `function:backend/app/security.py:create_token`
