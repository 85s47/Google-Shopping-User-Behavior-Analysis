# 第二阶段 · SQLite 行为数据库

目标是用 SQL 从第一阶段的小时明细还原用户行为，并以统一的计数口径分析用户、商品、类目与时间。输入为本地 data/processed/user_behavior_clean.parquet。无需重跑原始 CSV 清洗。

## 复现

在项目根目录激活现有 Python 3.12 环境。需要 PyArrow、Pandas 和 SQLite 3.37 或更新版本。

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -v
python scripts/build_sqlite.py --check-stage1
python scripts/shopping_db.py
```

默认每批 100,000 行。脚本在本地 data/processed/google_shopping.sqlite3 生成数据库。已有文件不会被覆盖。如已有同名库，可先检查它，或通过 --output 指定其他新文件。更换数据集时可省略 --check-stage1，脚本仍按行为码核对 Parquet 与数据库。只提交脚本、SQL、测试和本文档，数据库及中间文件保留在本地。

## 表结构与粒度

| 表 | 主键 | 关系与用途 | v1.1.0 输入的核验行数 |
|---|---|---|---:|
| dim_user | user_id | 每个有行为的用户一行 | 10,000 |
| dim_category | item_category | 每个有行为的类目一行 | 8,916 |
| dim_item | item_id | 通过 item_category 外键指向类目 | 2,876,947 |
| dim_time | time_id | event_hour 是唯一的自然小时 | 744 |
| fact_user_behavior | user_id, time_id, item_id, behavior_type | 关联用户、小时和商品。behavior_count 为该键对应的原始行为次数 | 6,213,379 |

用户、商品、类目编号使用文本，保留前导零。按第三范式拆分，一件商品仅对应一个类目，类目编号由商品表维护，事实表不重复保存。用户和类目维度只保存输入中实际存在的标识。v_user_behavior 视图按第一阶段字段名还原六列。全期聚合统计单独保存在第一阶段的四张基础表中。

## 导入与校验

1. shopping_schema.sql 定义五张严格类型表及视图。每个写入连接必须启用外键。
2. 分块读取 Parquet，校验 ID、空值、整点时间及数据类型。按行为码累计独立的明细行数与原始频次。数据暂存在 SQLite 临时表中，临时表和排序需额外磁盘空间。
3. shopping_load.sql 先跨批次建立维度，再插入事实表。一个商品对应多个类目会触发非空约束，重复四元组会触发主键约束，非法行为码及频次会触发检查约束。任何此类错误都会停止导入。
4. 插入后创建三个辅助索引并执行 ANALYZE。完成外键、完整性和分行为计数检查后才发布数据库。--check-stage1 额外核对版本对应的维度行数、首末小时及行为汇总。
5. 用只读连接运行 behavior_totals.sql。函数 shopping_db.query 返回 Pandas DataFrame，筛选值通过问号占位符传入。

## 全量核验结果

观察期为 2025-11-18 00 时至 2025-12-18 23 时。下表分母为 12,256,906 条原始行为，显示值四舍五入。

| 行为码 | 行为 | 小时级组合数 | 原始次数 | 原始次数占比 |
|---|---|---:|---:|---:|
| 1 | 浏览 | 5,535,879 | 11,550,581 | 94.2373% |
| 2 | 收藏 | 239,472 | 242,556 | 1.9789% |
| 3 | 加购 | 331,350 | 343,564 | 2.8030% |
| 4 | 购买 | 106,678 | 120,205 | 0.9807% |

```sql
SELECT COUNT(*) AS hourly_keys, SUM(behavior_count) AS raw_events,
       COUNT(DISTINCT CASE WHEN behavior_type = 4 THEN user_id END) AS buyers
FROM v_user_behavior;
```

视图查询得到 6,213,379 个组合、12,256,906 条行为、8,886 位购买用户。购买记录数不能解释为订单数，购买行为次数占比也不能解释为用户转化率。

## 查询与分析注意事项

在本次数据上，EXPLAIN QUERY PLAN 对事实表的 user_id 等值条件选用复合主键，对 time_id 和 item_id 分别选用 idx_behavior_time 和 idx_behavior_item。商品表的 item_category 等值条件选用 idx_item_category。实际耗时还取决于筛选范围和缓存状态。

按 event_hour 排序。同一小时内行为先后未知，做漏斗分析时需区分同小时共现和严格先后发生。计算日活要按自然日去重用户，不能直接累加小时活跃人数。预测特征只使用截点以前的行为，从库中按时间窗口重算。
