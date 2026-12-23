# Mars v13 复核入口

[验收报告](report.md) · [协议](protocol.md)

主目录为 /data/zl202621/KECRL。开发 run 为 mars-v13-20261223。原始结果与日志只保存在数据盘，兼容工作区只同步本次新建的实验、测试、脚本、适配器和 Markdown。

## 只读复核

```bash
cd /data/zl202621/KECRL
set -eo pipefail
source scripts/storage_env.sh
G=$PWD/results/mars-v13-20261223
L=$PWD/logs/mars-v13-20261223
sha256sum --quiet -c "$L/receipts.sha256"
sha256sum --quiet -c "$L"/{before,split,choose,predict,analysis,precheck,labels}.sha256
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
third_party/kecrl-env-20261221/mpy/bin/python - "$G" <<'PY'
from pathlib import Path
import sys,json
from experiments.mars_audit_v13 import inspect_root,summary
def read(path):
    return json.loads((Path(sys.argv[1])/path).read_bytes())
data=[read('split/public.json'),read('split/exam.json')]
data.extend(read(k+'/records.json')['roots'] for k in ('choose','predict','labels'))
roots=[inspect_root(i,*row) for i,row in enumerate(zip(*data,strict=True))]
assert len(roots)==12 and dict(roots=roots,summary=summary(roots))==read('audit.json')
for h,v in summary(roots).items():
    print(h, {a:round(z['loss'],6) for a,z in v['arms'].items()})
PY
```

## 文件与执行顺序

- scripts/mars_matrix_v13.sh 以新目录名和 predict 参数启动分区、选择、预测三段。每段在独立进程中执行。仅在新实验需要重跑时使用，原目录禁止覆盖。实验入口为 experiments/mars_matrix_v13.py，布置接口为 src/environments/mars_fixtures_v13.py。
- split/public.json 公开初始条件与无标签参考。split/exam.json 为独立评分身份。choose/records.json 包括历史、训练记录、估计、菜单、报价、破平和已选方案。predict/records.json 存放潜在轨迹、实际费用和各臂预测。labels/records.json 只在预测锁定并通过预检后生成。阶段间隔离通过进程输入和摘要实现，未做操作系统级访问隔离。
- experiments/mars_audit_v13.py 单独实现枚举和重算。先绑定该脚本与前两份 world.yaml 为 analysis.sha256，执行 precheck，锁定 precheck.json 和日志，再用同一 shell 的 labels 参数运行独立评分。最后执行 audit。审计代码在选择和预测锁定后、标签采集前完成。主方法、准则、预算、评分算法和报告口径按执行前协议。audit.json 含逐根明细及汇总，配对差按 12 根计算。
- tests/test_mars_matrix_v13.py 为合成测试。先前的测试把脚本程序名误从 adaptation_spec 读取，改为 program_spec 后 3 项通过。首次启动前的文件核对发现 v9 使用 before-score.sha256，改正新脚本的文件名后再启动，首次尝试未执行模拟器。历史校验保持通过。现有 Gym 的维护状态提示仍会出现，本次 CPU 运行和 205 项相关测试均通过。未执行整个仓库测试、GPU 训练或其他环境的正式评分。
- receipts.sha256 覆盖最终证据和本轮源文件，分阶段清单保留初始绑定。交叉测试日志 crosscheck.log 记录内存中篡改四类字段被拒、逐项重新评分及学习记录重放。所有判断限于开发数据。
