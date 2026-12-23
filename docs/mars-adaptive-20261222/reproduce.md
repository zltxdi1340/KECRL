# Mars v9 复核记录

主机 /data/zl202621/KECRL，基线 d49d13d，用户工作区 e53247b。CPU 单线程，Python 3.10.22、Torch 2.14.1+cu130、NumPy 2.2.6。沿用 v8 的 Mars 安装，保留 Gym 警告。没有新增训练、资格、封存数据使用或外部发送。旧配置、代码与已归档数据未改。新增代码和 Markdown 同步至用户工作区，实验记录仅保存在数据盘。

- src/knowledge/adaptive_intervention.py 是局部图、干预生成、取证费用检查与证据更新。当前主程序每个动作独立构建一个临时图，调用 InMemoryKnowledgeBank 的 confirmed 检索。二值事实以命名 capability 表示，完整父集单步合取解释按父边概率 1/3、已有同范围确认记录时 2/3 建立规划先验。没有直接修改自动确认逻辑。
- src/environments/mars_interventions_v9.py 是受控场景适配器。物品类别是公共 schema，设施及树从 RGB 相邻纹理解码。适配器检查场景和操作后才返回记录。近邻非目标格不变，设施撤除以草地替代。未观测的草地效应不属于本假设族。
- experiments/mars_adaptive_v9.py 先产生 decisions.json，记录每步图权重、可选项、所选项与两端证据，再按 SHA 绑定生成 responses.json。每条流都从相同历史独立开始。主动执行 4,226 步，包括 360 个共享历史步骤和 1,933 对操作，约 11.12 秒。开发评分 1,152 步，约 3.15 秒。累计 5,378 步，另有三次接口预检动作不计入分析。直接布置物料、复位和推理时间未折为环境步。
- experiments/mars_adaptive_audit_v9.py 独立枚举并复算后验、优先级、操作数与预测误差。experiments/mars_adaptive_ties_v9.py 读取全扫轨迹做事后敏感性分析，未新增原生交互。8 项新增测试，含 Mars 和知识核心、统计共 173 项通过。未跑全仓或 GPU。

## 只读复算

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221"
export MP="$T/mpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export G="$PWD/results/mars-adaptive-20261222" L="$PWD/logs/mars-adaptive-20261222"
sha256sum --quiet -c "$L"/{learn,before-score,receipts}.sha256
"$MP" -m experiments.mars_adaptive_audit_v9 "$G/dev" "$G/summary.json"
"$MP" -m experiments.mars_adaptive_ties_v9 "$G/dev" "$G/ties.json"
"$MP" -m pytest -q tests/test_mars*.py tests/test_knowledge_core_v2.py tests/test_knowledge_statistics_v2.py
```

## 可选原生重放至新目录

沿用前面的变量，保持 Python 断言开启。

```bash
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-adaptive-replay-XXXXXXXX")"
"$MP" -m experiments.mars_adaptive_v9 learn "$N/dev"
digest="$(sha256sum "$N/dev/decisions.json" | cut -d ' ' -f 1)"
"$MP" -m experiments.mars_adaptive_v9 score "$N/dev" "$digest"
"$MP" -m experiments.mars_adaptive_audit_v9 "$N/dev" "$N/summary.json"
cmp "$N/summary.json" "$G/summary.json"
```
