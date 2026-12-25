# v29 复核入口

在规范目录 `/data/zl202621/KECRL` 中执行。复核已有结果无需重建环境或写入轨迹。

```bash
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars_recheck_v29.py
"$MP" -m experiments.report_mars_recheck_v29
```

- [策略实现](../../src/algorithms/mars_recheck_v29.py) 继承 v26 Transfer。risk 与 full 使用同一 Recheck 类，分别传入 verify=False、True。普通动作使用原走路接口，按 purpose 区分补证。受阻补证使用原有 G，主动操作使用原有 U。
- [采集与复跑](../../experiments/mars_recheck_v29.py) 在项目数据盘的独立 v29 目录保存证据。运行顺序为 smoke、freeze、donor、target、panel，随后运行[配对分析](../../experiments/stats_mars_recheck_v29.py)。当次驱动记录见 `logs/mars-recheck-v29-20261224/run.sh` 与 `driver.log`。原输出采用排他写入，不能在历史目录重跑采集。
- [报告与独立核账](../../experiments/report_mars_recheck_v29.py) 重建每个决策点的当前位置访问数、去重到达证据、历史损失和最后通行记录。用两个可能观察结果分别计算后验均值变化的加权平方，交叉核对补证候选及分数。检查全部受体的普通移动菜单与选中动作。
- `results/mars-recheck-v29-20261224/lock.json` 记录环境、代码和协议摘要。donor、target、panel 各自的 JSON 为放行与地图核对记录。单元 .gz 是轨迹，.json 绑定初始库、种子角色和摘要，.repeat 保存完整复跑一致后生成的元数据摘要。roots.json 为逐根指标，summary.json 为均值与配对差，receipt.json 保存文件清单与交互步数。报告生成器和测试另行记录，均不参与策略选择。
- 供体与受体只共享机制。每个根的供体独立生成一次，供体传来的风险摘要源自全部可归属目标材料的实际移动，与受体自己的暴露分别核对。该额外摘要是 K、KS 修复版与旧版的信息差异。cold 和 S 不继承移动历史。v26 导出的库本身没有此摘要，必须从原始移动事件重建后才能给修复版使用。
