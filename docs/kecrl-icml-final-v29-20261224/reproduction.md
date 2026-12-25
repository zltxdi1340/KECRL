# v29 正式验证的复算说明

使用规范目录 `/data/zl202621/KECRL`。研究证据只存此处，用户工作区保留脚本、测试和 Markdown 镜像。所有时间均为北京时间。冻结采用本机内容哈希及独占发布，未作第三方时间戳认证。

|记录|位置或 SHA-256|
|---|---|
|实验根目录|下文 R 指 `results/kecrl-icml-final-v29-20261224/`，日志在同名 `logs/` 子目录|
|算法清单 R/algorithm.json，16:00:57|5768350c759394f8c25ed6f54aeb9ff147100113dcada3e6d4c7b79a1cbc5171|
|源归档 R/algorithm.tar.gz，65 项|ea10dbb63737a1d5909c6a3583ed127afd642e966f8cbcef562c11b3064a5964|
|执行、分析、协议等 R/lock.json，16:07:47|350ad4b75990050f9084b82dea94bbded9b5aedda6f22df3e6735225595a5563|
|训练身份、资格、独立核账、面板|R 下 donor.json、target.json、online-audit.json、panel.json 和各阶段的 .gz、.json、.repeat|
|逐根值、预设结论、哈希回执|R 下 roots.json、summary.json、receipt.json|
|执行入口和测试|[控制器](../../scripts/icml_final_v29.sh) · [执行器](../../experiments/icml_final_v29.py) · [在线核账](../../experiments/check_icml_final_v29.py) · [冻结分析](../../experiments/stats_icml_final_v29.py) · [测试](../../tests/test_icml_final_v29.py)|

## 仅复算已放行的数据

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
T=$PWD/third_party/kecrl-env-20261221
MP=$T/mpy/bin/python
export PYTHONPATH=$T/Mars:$T/warp:$PWD OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1 PYTHONHASHSEED=0
"$MP" -m experiments.verify_icml_final_v29
"$MP" -m experiments.report_icml_final_v29 | diff -u docs/kecrl-icml-final-v29-20261224/matrix.md -
```

[独立复算](../../experiments/verify_icml_final_v29.py) 和 [制表](../../experiments/report_icml_final_v29.py) 在正式锁定后编写，只读核对，无权发布、选根或改变判定。前者只依赖标准库和 NumPy，从供体与受体的去重证据事件、原始动作、面板前后状态重建指标，以五点权重 1、2、2、2、1 和解析二次损失积分。由另一路差值运算、负号位置子集求和、重采样和 Holm 校正复查 24 项。它和原分析共享轨迹及去重记录，不是另一次独立取样。后者校验绑定、分阶段校验和、均值、实付步数和锁定检验，输出全表。脚本依赖断言，勿用优化模式。历史内容保持原位，校验失败应追查文件来源。

## 执行条件

- 主机 RD-4240，Python 3.10.22，NumPy 2.2.6，CPU，采集最多 26 个工作进程，每进程数值库单线程。训练是程序尝试、冻结与资格验证，没有神经优化器。GPU 未启用。启动命令为 `bash scripts/icml_final_v29.sh`，完整日志见 driver.log。正式目录只发布一次，已有回执时不重启该命令。
- 世界种子为 2110000000 加角色序号乘 1000000，加根号乘 10000，再加生命序号或面板题号。角色依次为预检供体、预检受体、供体、受体、面板，从 0 起。控制器和动作随机流按执行器 seeds 函数分开。预检 22 × 840 = 18480 步，排除在正式预算和推断以外。正式复跑重新生成同一身份并逐字节核对轨迹及元数据，保留一套轨迹和复跑凭据。
- 面板为受控实验。在独立地图将正前方材料设为目标、清除该格物体、饮水设为 6，重置观测，执行一次向前移动或操作。移动判定为移位且存活，操作判定为指定物品或状态字段增加。题目由评估者定义，与自然游玩中的材料频率不同。主终点测量局部一步预测，不能推及任意世界知识。
- 环境检查和测试日志为 environment.log、algorithm-tests.log、focused.log、broad.log、workspace.log。依次含环境信息、36 项算法回归、39 项含正式编排测试、规范目录 379 项及工作区 258 项相关回归。测试集有重叠，未跑整个仓库。旧版 Gym 提示停止维护，pygame 有 pkg_resources 弃用警告。
