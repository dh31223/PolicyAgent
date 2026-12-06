# 端到端评测

样本 10 条

| 指标 | 结果 |
|---|---|
| 单跳·引用命中 | 5/5 |
| 版本·引用命中 | 2/2 |
| 不可答·正确拒答 | 3/3 |
| 平均耗时 | 28.4 s |
| 平均工具调用 | 6.0 |

## 明细

| qid | 类型 | 结果 | 状态 | 耗时 | 工具 | 说明 |
|---|---|---|---|---|---|---|
| single-001 | single_hop | ✓ | answered | 29.6s | 6 | citations=8 |
| single-002 | single_hop | ✓ | answered | 54.4s | 10 | citations=3 |
| single-003 | single_hop | ✓ | answered | 47.9s | 9 | citations=12 |
| single-004 | single_hop | ✓ | answered | 15.6s | 7 | citations=8 |
| single-005 | single_hop | ✓ | answered_with_warnings | 67.3s | 5 | citations=16 |
| version-001 | version | ✓ | answered_with_warnings | 12.7s | 2 | citations=5 |
| version-002 | version | ✓ | answered | 7.0s | 3 | citations=1 |
| unans-001 | unanswerable | ✓ | answered | 15.8s | 6 | status=answered, 文本声明无法确定=True |
| unans-002 | unanswerable | ✓ | answered | 25.0s | 6 | status=answered, 文本声明无法确定=True |
| unans-003 | unanswerable | ✓ | refused | 9.1s | 6 | status=refused, 文本声明无法确定=True |
