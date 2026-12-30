# Google Shopping 用户行为分析

第一阶段将小时级用户行为日志整理为可复核的 Parquet 明细和四张基础表，为 SQL 分析与购买预测准备数据。当前结果覆盖 2025-11-18 至 2025-12-18，共 31 天、10,000 位用户、2,876,947 件商品和 8,916 个类目。

**计数约定**　清洗表每行对应一个「用户、商品、行为类型、小时」组合。对清洗表执行 `COUNT(*)` 得到 6,213,379 个组合，执行 `SUM(behavior_count)` 还原 12,256,906 条原始行为。购买记录数与订单数不能等同。

## 阅读顺序

| 文档 | 可以查到什么 |
|---|---|
| [第一阶段数据处理报告](docs/stage1_report.md) | 清洗决策、字段类型、中间表设计、SQL 计数口径 |
| [特征拆分表](docs/feature_dictionary.xlsx) | 四张基础表的 68 个非主键字段，以及单独列出的第二阶段候选特征 |
| [全量质量报告](results/data_quality_report.md) | 文件指纹、缺失、重复、异常用户和总量核对 |
| [Pandas 与 Dask 对比](docs/pandas_vs_dask.md) | 同一计数任务的时间、内存与测试条件 |
| [文献调研笔记](docs/recommendation_papers.md) | Wide & Deep、DIN、BST 与七天购买预测的关系 |

## 运行环境

从项目根目录执行。已验证环境为 macOS arm64、Python 3.12.10。已有项目虚拟环境时，直接激活即可。首次配置可运行以下命令。

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

本地验证使用合成数据，无需下载原始日志。

```bash
PYTHONPATH=scripts python -m unittest discover -s tests -v
```

第一阶段包含 28 项测试，覆盖类目增量补表、跨商品买家去重、跨批次合并、异常阈值、非法输入、去重人数、输出保护、报告对账和两种读取方式的计数一致性。

## 从三张表补充类目表

已有用户、商品和时间三张基础表时，从项目根目录执行以下命令。第一条仅新增 `data/interim/base_tables/category_base.parquet`。如果类目文件已经存在，脚本会停止以防覆盖，复核时只需执行第二条。

```bash
python scripts/build_base_tables.py --category-only
python scripts/generate_quality_report.py
```

## 首次处理数据

将获准使用的带表头 CSV 放在 `data/raw/user_behavior.csv`。样本表头为 `time,user_id,item_id,item_category,behavior_type`。时间格式为 `YYYY-MM-DD HH`。处理前确认 `data/processed/user_behavior_clean.parquet` 和 `data/interim/base_tables` 尚未生成。已有成果时可直接复核，无需重跑清洗。

```bash
python scripts/inspect_data.py
python scripts/data_quality_check.py
python scripts/check_duplicates.py
python scripts/check_outliers.py --save-users
python scripts/preprocess_data.py
python scripts/build_base_tables.py
python scripts/generate_quality_report.py
```

`--save-users` 会生成后续核对所需的用户活跃度表。清洗和建表脚本会拒绝覆盖已有输出。需要完整重建时，请在独立项目副本中使用相同输入，保留上一次结果用于比较。

## 已有数据时复核

在原始 CSV、清洗明细、用户标记和基础表齐备的情况下，可单独更新质量报告。性能测试还会更新基准文档和逐轮 CSV，机器负载可能影响耗时。

```bash
python scripts/generate_quality_report.py
python scripts/benchmark_readers.py
```

## 项目目录与维护

| 路径 | 用途 |
|---|---|
| `scripts/` | 数据检查、处理、建表、报告与读取基准的可执行入口 |
| `tests/unit/`、`tests/integration/` | 单元测试和集成测试 |
| `data/raw/`、`data/interim/`、`data/processed/` | 原始日志、中间表、标准化明细，实际数据保留在本地 |
| `docs/`、`results/` | 设计说明、质量报告和汇总结果 |
| `src/google_shopping/`、`configs/`、`notebooks/` | 后续可复用模块、配置和探索性分析 |

从 `dev` 创建 `feature/任务名` 分支，验证并审查变更后合回 `dev`，稳定版本在 `main` 发布。提交信息采用 `类型(范围): 简述`，例如 `docs(stage1): document preprocessing and validation`。只提交代码、文档和汇总结果，避免提交原始日志、明细、用户级表和虚拟环境。
