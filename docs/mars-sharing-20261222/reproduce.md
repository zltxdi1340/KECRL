# Mars v12 复核和逐根结果

[报告](report.md) · [协议](protocol.md) · 2026-12-22

数据盘基线 d49d13d，用户工作区基线 e53247b。Mars d705e19f299a2303ff962121bf927949a58776c6，world_terr_npc_ach。Python 3.10.22、Torch 2.14.1+cu130、NumPy 2.2.6，单线程 CPU。保留 Gym 兼容和 pygame 依赖弃用警告。六项新增测试与包含它们的 202 项回归通过。未跑全仓、GPU 或正式评估。

## 文件和复算

- [统计共享](../../src/algorithms/spi_sharing.py) 对可能的组求积分似然，用含最小编号成员的块递归计算所有分组的总权重。各块的边际概率由块本身的权重乘补集分组总权重再归一化得到。上限 10 个 SPI，不用于大规模技能库。
- [运行器](../../experiments/mars_sharing_v12.py) 校验 v11 决策输入，读取其合格旧策略、绑定及已经过审计的问题菜单，不读 v11 未来分支。两阶段共用 v11 的旋转定位和训练反馈接口，v12 以操作范围及四步练习预算生成新规格身份。
- [独立审计](../../experiments/mars_sharing_audit_v12.py) 逐轨迹重建执行顺序、目标、资格、费用和配对，另用逐项预测概率相乘并显式枚举全部 21,147 种分组复算。沿用 v11 在已审计的独立局部图内每个新响应降低约 0.9183 bit 熵的结果。第一次审计对第五、第六个探针的方向编号漏做四向循环，断言拦截。修正复算器的种子公式后全量通过。保留两份日志，冻结的决策、执行器和原生轨迹未改。
- [事后参照](../../experiments/mars_sharing_reference_v12.py) 验证动作初始排列下的机会概率和固定决策的期望得分。另附[主测试](../../tests/test_mars_sharing_v12.py)及[参照测试](../../tests/test_mars_sharing_reference_v12.py)。
- 事前文件见 before.sha256，选择锁见 locked.sha256。历史和全部选择记录 SHA256 为 `8fcb2d1f4489d09bd11628439002ae1f44810a3a3f88474b6d4301abe7ab6d38`。future.sha256 和 receipts.sha256 覆盖后续记录、代码及报告。v11 既有归档未修改。

## 种子与成本

历史和未来基数分别为 996000000、997200000。加根号 × 24000、规格序号 × 1920、试次 × 480 得到策略初始化和场景基数。规格按站位数再按工作台、熔炉、树排序。旧技能使用序号 9 和试次 k−1。前测、练习、资格和制作各自的偏移 o 为 0、12、16、28。第 j 个布局相对基数再加 12 × (o + j) + 4 × (j mod k) + (floor(j / k) mod 4)。编号均从零开始。配对两端用同种子重置，资格与练习使用不同种子。旋转和物体排列允许重复。

历史 432 × 28 = 12,096 步，约 28.37 秒。预留分支 432 × 28 + (244 + 36) × 18 = 17,136 步，约 36.83 秒。共 29,232 步和 3,456 次表格反馈，无梯度更新。244 为新过门轨迹数，36 为旧技能按根和范围各重测一次。前测诊断和未选分支含在物理运行中，决策窗口只计选中练习、资格和实际取证。复跑另耗相同环境步，结果保存在 results/mars-sharing-replay-LDzUWK60。两个阶段的 records.json 和 analysis.json 与原运行逐字节一致。

## 逐根配对差

均为自适应减对照。Brier 负值较好，净价值正值较好。每根 36 条预留练习、24 个选择、96 个评分情境。

| 根 | Brier 对独立 | 净价值对独立 | Brier 对全量 | 净价值对全量 |
|---:|---:|---:|---:|---:|
| 0 | +0.0289 | +0.0000 | -0.0494 | +0.0445 |
| 1 | -0.0066 | +0.0000 | -0.0953 | +0.1884 |
| 2 | +0.0063 | +0.0119 | -0.0628 | +0.0093 |
| 3 | -0.0244 | +0.0952 | -0.0495 | +0.0006 |
| 4 | -0.0226 | +0.0000 | -0.1275 | +0.2521 |
| 5 | +0.0171 | +0.0545 | -0.0813 | +0.1711 |
| 6 | +0.0083 | +0.0053 | -0.0714 | +0.0810 |
| 7 | +0.0138 | +0.1225 | -0.0652 | +0.1912 |
| 8 | +0.0177 | +0.0000 | -0.0687 | +0.2150 |
| 9 | +0.0140 | -0.0952 | -0.0811 | +0.1617 |
| 10 | +0.0182 | +0.0000 | -0.1005 | +0.2169 |
| 11 | +0.0193 | -0.0217 | -0.0212 | -0.0510 |

## 数据盘只读复核

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export G="$PWD/results/mars-sharing-20261222" L="$PWD/logs/mars-sharing-20261222"
export V="$PWD/results/mars-decision-20261222"
sha256sum --quiet -c logs/mars-schema-20261222/{before,receipts}.sha256 logs/mars-decision-20261222/{before,choices,execution,receipts}.sha256 "$L"/{before,locked,future,receipts}.sha256
"$MP" -m experiments.mars_sharing_audit_v12 "$G" "$V/choice/records.json"
"$MP" -m experiments.mars_sharing_reference_v12 "$G" "$V/choice/records.json"
"$MP" -m pytest -q tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py tests/test_skill_evolution.py
```

## 新目录隔离复跑

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-sharing-replay-XXXXXXXX")"
"$MP" -m experiments.mars_sharing_v12 "$N/history" "$V/choice/records.json"
cmp "$G/history/records.json" "$N/history/records.json"
"$MP" -m experiments.mars_sharing_v12 "$N/future" "$V/choice/records.json" "$N/history/records.json" "$(head -1 "$L/locked.sha256" | cut -d' ' -f1)"
cmp "$G/future/records.json" "$N/future/records.json"
"$MP" -m experiments.mars_sharing_audit_v12 "$N" "$V/choice/records.json"
cmp "$G/analysis.json" "$N/analysis.json"
```
