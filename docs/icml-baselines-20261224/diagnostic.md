# 同一历史下，估价不同会改变多少选择

2026-12-24 · 只读开发诊断 · [审查结论](review.md) · [程序](../../experiments/audit_mars_baselines_v24.py) · [测试](../../tests/test_audit_mars_baselines_v24.py)

仅访问 v24 已公开开发批的 joint 和 information 在线轨迹。逐根验证压缩记录摘要、阶段、根、臂、生号、种子、步数、记录动作、资格结果和证据账本。每个决策复制实际随机数状态，改变一个评分输入，随后所有副本都喂入真实执行的动作和结果。没有执行替代动作，没有读评分样本，也没有估计替代策略的终局表现。

|来自哪条轨迹|临时改变的量|轨迹决策数|改选决策数|练习次数，原→替代|调用次数，原→替代|探针次数，原→替代|
|---|---|---:|---:|---:|---:|---:|
|joint|剩余问题只看观测数|63,807|392|326→428|142→426|885→813|
|joint|剩余问题改用局部预测互信息|63,807|308|326→395|142→376|885→829|
|information|只将计数探针换为公共探针|60,295|1,793|79→114|2,248→2,270|2,238→449|

改选指决策类别、程序族、方位或待提交的动作序列变化。步数、调用次数和评分事件不能互换。每种替换均在 16/16 根改变过行动。以 joint 的 12,897 个可调用时点为分母，计数替换发生 284 次是否调用的变化，局部互信息替换发生 234 次。information 的替换中有 1,789 次改变了是否探针。方向和幅度都提示应在相同探针下比较练习与调用准则，再单独比较整套策略。

## 三种替换

- 对一个输出通道，n 是证据数，h 是正例数，p=(1+h)/(2+n)。原局部值为 36p(1−p)/(n+3)²，计数替换只删除 4p(1−p)，保留 9/(n+3)²。因此它保留同样的衰减尺度、去重、几何、跨生经验和费用。它与旧 information 的探针公式不同。
- 令 H 为二元熵。共享同一 Beta 参数的两个新标签在给定参数后条件独立，边际互信息为 H(p)−pH((h+2)/(n+3))−(1−p)H((h+1)/(n+3))。除以 n=h=0 时的值，未见得 1。测试用 2×2 联合概率表独立求和。仅替换局部值，沿用多通道平均、邻格最大值等近似，没有按独立目标分布积分，不能写成完整 EPIG 实验。
- 在 information 历史上，仅把探针对已观测通道的 2/(n+3) 改成公共规则 4p(1−p)/(n+1)，其他评分和历史不变。计数探针既会改变调查，也会挤出部分练习和调用。

## 逐根改选次数

|根|联合换计数|联合换局部互信息|旧 information 换公共探针|
|---:|---:|---:|---:|
|0|16|12|115|
|1|7|5|116|
|2|30|28|123|
|3|19|9|93|
|4|15|11|124|
|5|61|60|66|
|6|16|11|136|
|7|23|16|99|
|8|40|37|152|
|9|26|15|140|
|10|26|18|110|
|11|13|9|115|
|12|23|17|63|
|13|15|11|126|
|14|22|13|88|
|15|40|36|127|

运行使用项目已有的 Mars CPU 环境，Python 3.10.22、单线程数学库、PYTHONHASHSEED=0，未更新网络或改写旧结果。归档在规范目录的 `results/icml-baselines-20261224`，摘要与测试日志在同名 `logs` 目录。复算命令如下。

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
export PYTHONPATH=$T/Mars:$T/warp:$PWD PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 CUDA_VISIBLE_DEVICES=""
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy
L=$PWD/logs/mars-value-v24-20261224
sha256sum -c "$L"/{before,secondary,delivery}.sha256 "$L"/driver-*/batch.sha256 --quiet || exit 1
seq 0 15 | xargs -n1 -P10 "$T/mpy/bin/python" -m experiments.audit_mars_baselines_v24 "$PWD/results/mars-value-v24-20261224/batch" "$PWD/results/icml-baselines-20261224"
```
