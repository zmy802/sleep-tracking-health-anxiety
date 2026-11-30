# 睡眠追踪与睡眠健康

- `questionnaire/` 保存问卷全文和字段对照。
- `data/问卷答卷_公开版.xlsx` 保存 258 份逐条作答的分析字段。公开版重新编号，保留分析用的年龄数值和题项答案。
- `result/` 保存论文表 1–7、附表 S2–S3 和图 1–2。
- `scripts/` 保存生成图表的 Python 程序。每个程序对应 `result/` 中的一个同名结果文件。

使用 Python 3.12 或 3.13。首次运行可执行 `python -m pip install -r requirements.txt` 安装依赖。可在 PyCharm 直接运行任意表或图的脚本，控制台会显示表格预览或图的保存位置。

运行 `preprocess.py` 可从 258 份答卷筛出 180 份主分析样本，运行 `run_all.py` 可重跑全部论文图表。程序优先读取本地包中的原始问卷 `data/private/问卷终.xlsx`，GitHub 包则直接读取公开版。含 IP 等采集字段的原始 Excel 留在本地包。
