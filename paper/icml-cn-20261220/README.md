# KECRL 中文论文材料　2026-12-20

先读 [晨报](morning.md)，再看 [八页初稿](manuscript.pdf)、[Word 稿](manuscript.docx)、[审稿风险](review.md)。Markdown 是编辑源，PDF 为排版基准。Word 通过 Pandoc 导出，换电脑后字体、表格及分页可能变化。内部工作包含本机路径与历史标识，未做匿名发布处理。

## 来源与复算

- 图 1 用 `data/tables.json` 中的 historical.v5 与 A，图 2 用 gate 与 transfer，图 3 用 B 与 slot，图 4 用 clock。图中成功数均含所有科学失败。图 2 右侧和图 4 是事后诊断。
- `data/A6.csv` 和 `data/B4.csv` 是原配对表的副本。A 的两列 registered 是固定与更新先验时新 SPI 能否调用。训练总成本与物理去重口径见正文。B 的成本列是按臂全额计费。逐根交互与成功率差用 pp，JSON 的 mean 和 ci95 使用比例。
- `data/clock.json` 含事后时钟诊断的 48 根计数。相同场景在两个时钟以及两臂下配对。每个单元三种几何各 8 局，按根聚合。 `data/overlap.json` 记录 D 的采木特征重合。neural 是传入网络的向量，with_turn 再附上还原动作时的旋转信息。matching_steps 不要求时序位置一致。
- `supplement-plan.md` 与 `clock-plan.md` 是正式结果开放后、相应新评分前写入的诊断约定。两个实验继续沿用原权重，不能加入正式推断样本。合批重建、特征重合与统计敏感性是额外事后核查。
- 数据源摘要与工作区证据索引见 `data/provenance.json`。可移植包不含原生轨迹、游戏、原权重、环境或全部历史依赖。单靠这个包可以重算配对主区间并重绘图，不能从零重训。

在仓库根或解压根运行以下命令。图表脚本只需要汇总数据。若要避免覆盖图表导出，请先复制材料目录。图表使用 Python 3.13、NumPy、SciPy、Matplotlib 3.10、DejaVu Sans 和 Droid Sans Fallback。渲染使用 Pandoc 2.12、XeLaTeX、Noto Serif/Sans CJK SC、TeX Gyre Pagella 和 Heros。

```bash
python -B experiments/icml_review_figures_v1.py paper/icml-cn-20261220
bash paper/icml-cn-20261220/build.sh
```

在原机的本次 SSD 检出根目录可单独对照原始输入。下列命令仅比较已有证据，不启动环境训练或新评分。依赖储存在 /data 的原始回执。前两条命令的校验范围与最后一条不同。

```bash
set -eo pipefail
source scripts/storage_env.sh
export PYTHONHASHSEED=0 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
H=/data/zl202621/KECRL/results/icml-review-20261220
RUN=scripts/crafter_knowledge_skill_bridge_v2_formal_dev4_storage_v1.sh
/opt/anaconda3/bin/python -B -m experiments.icml_review_evidence_v1 | cmp - "$H/review-v1.json"
bash "$RUN" python -B -m experiments.icml_review_overlap_v1 | cmp - "$H/overlap.json"
bash "$RUN" python -B -m experiments.icml_review_clock_v1 analyze cfa08d8be8b8998420e7b6e68bfa6ebb7086d7a5c740fa788bd60071f1eee622 | cmp - "$H/clock-analysis.json"
```

## 原机文献与实验入口

|项目|仓库相对路径或摘要字段|
|---|---|
|理论边界|PROJECT_BIBLE.md|
|ALFWorld 历史矩阵与 S1|docs/alfworld-v5-formal-results-2026-12-17.md|
|A6|docs/icml-alf-protocol-v6-2026-12-19.md，docs/icml-stage6-2026-12-20.md|
|知识 v2|docs/crafter-knowledge-formal-final-results-2026-12-05.md|
|桥接 v1|docs/crafter-knowledge-skill-bridge-v1-formal-results-2026-12-08.md|
|桥接 v2|logs/crafter-knowledge-skill-bridge-v2/formal-dev4-native-v2/independent-audits-v3/000001/audit.json|
|B4|docs/icml-bridge-protocol-v4-2026-12-19.md，docs/icml-stage5-2026-12-19.md|
|LIBERO|docs/libero-v3-cprime-matched-results-2026-12-06.md|
|RoboCasa365|provenance.json 的 public-stop-readback.json|

仓库早期英文稿、开发关单说明和旧科学计划继续保留当时语境。写论文时以每条线最后一次正式审计为依据。
