# v14 运行与复核

[双 SPT 开发报告](report.md) · [执行前协议](protocol.md)

主机 /data/zl202621/KECRL，运行名 mars-v14-20261223。脚本加载 scripts/storage_env.sh，使用隔离 Mars 安装及 6 个 CPU 工作进程，每进程单线程。脚本、模板、测试和报告同步至用户工作区，执行产物仅在数据盘。

## 只读校验

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
G=$PWD/results/mars-v14-20261223
L=$PWD/logs/mars-v14-20261223
sha256sum --quiet -c "$L/receipts.sha256"
sha256sum --quiet -c "$L"/{before,split,learn,analysis,replay,precheck,labels}.sha256
export T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
"$T/mpy/bin/python" - "$G" <<'PY'
from pathlib import Path
import sys,json
from experiments.mars_growth_audit_v14 import summarize
g=Path(sys.argv[1])
d=json.loads((g/'audit.json').read_bytes())
assert summarize(d['roots'])==d['summary']
assert d['steps']==49491 and len(d['roots'])==24
print({k:round(v['loss'],6) for k,v in d['summary'].items()})
PY
```

## 归档与限制

1. 接口预检 27 步覆盖九种布局和三种放置动作。独立根 99 的三臂 pilot 共 636 步，只验证接口。合成测试 3 项通过，扩展 Mars、知识核心、统计和技能演化测试 208 项通过。未跑仓库全套测试或 GPU 训练。
2. scripts/mars_growth_v14.sh 的 learn 阶段按根独立启动实验，先锁定协议、程序、公开观测分区和评分分区。learn 进程仅读取 public.json，原生执行全部臂，24 根合计 49,491 步。learn 下每根的 records.json 逐批保存报价、控制器练习、资格、配对行为和预测。所有方法各自承担交互成本。分区由流程隔离，没有操作系统级密封。
3. 预测锁定后，experiments/mars_growth_audit_v14.py 重放时发现归档 JSON 键的字典序与实际题目时间顺序不同。最大分数差 6.66×10⁻¹⁶，选择无差异。原日志 precheck.log 和原分析文件均保留。采用 experiments/mars_replay_v14.py 入口，按事前公开的 order 在内存恢复加法顺序，调用原 audit_arm，保留报价逐值相等要求。复核日志 recheck.log。未更改学习数据、选择、预算、评分规则或任何历史 SHA。
4. 审计复用原排序函数和控制器实现，独立枚举 512 个假设和全部 512 个预测状态，重放行为和资格，检查配对、费用与身份。precheck.json 通过并锁定后再开 labels 阶段，共 2,304 步，519 条正标签。正式比较之外的开发执行共 51,795 步，另计上述两个接口预检。所有生成的 world.yaml 摘要一致。复算入口使用 precheck 和 audit 两种模式，均独占写入，勿在已封存目录直接重跑。
5. audit.json 包含逐根结果和汇总。extra.log 记录直接从库存与预测重新核对 55,296 个误差项、能力改善项离线消融及预算核对。同一根和题目被多臂多批共享，不作独立样本。无正式评分数据读取。Gym 维护警告不影响本轮检查。
