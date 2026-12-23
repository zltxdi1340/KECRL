# 本机复现和记录索引

2026-12-21，北京时间。执行根目录为 `/data/zl202621/KECRL`，基线 d49d13d。用户工作区为另一份检出 e53247b，仅同步这次新增的源文件、测试和文档。未提交 Git，未访问历史封存评估，未改动既有论文或正式实验。使用本机 CPU，在隔离环境执行。

## 记录

- `third_party/kecrl-env-20261221/` 下为浅克隆及虚拟环境。Mars 使用 d705e19f299a2303ff962121bf927949a58776c6，Python 3.10.22 环境继承 kecrl 的包，Torch 2.14.1+cu130，Gym 0.25.2，NumPy 2.2.6。Gym 有维护和 NumPy 兼容性警告，验证只覆盖本次路径。WarpCraft 使用 937ecce89471b609add769e39248817f6cabab80，Python 3.13.5 独立环境，Torch 2.13.0+cpu，warp-lang 1.13.0。补齐 setuptools 后重复测试。上游工作树均未修改。依赖清单见下列日志目录的包清单。
- `logs/mars-warp-20261221/` 保存安装、测试、初次失败、重跑和审计记录。dev-bindings.sha256 记录开发运行前绑定，未冻结为投稿正式实验。3 项定向回归通过。WarpCraft 三个上游测试文件共 34 通过、1 个 CUDA 用例跳过。没有运行整个 KECRL 测试集。
- `results/mars-warp-20261221/` 保存 preflight/records.json、warp.json、warp-final.json、dev1/、boundary/ 和 boundary2/。原生技术预检 Mars 16 次重置及 352 步，另有安装器调试。WarpCraft 每份完整移动实验 256 步，两份一致。测试框架内部交互不加入 Mars 开发分母。
- dev1 中为 448 个互不重复的布局、标定、示教、资格与评估记录、8 份小策略权重、世界配置副本、运行秒数及 summary.json。每根两种控制器，公开首帧与已选动作推算位置。用公开纹理最近邻识别中央 7×7 格。四个方向共享 9→16→1 的动作打分网络，掩掉不可走方向，面向目标时自动操作。公开最短路同时作为示教者和免训练强对照。Adam 参数见 train.json。可达率用其余三根过资格的有效接触比例估计，未过门按零算。
- 主开发实际示教 2,158 步、资格 922 步、所有候选轨迹 17,100 步、历史及直接探针和评分 1,536 步、标定 128 步、额外世界 128 步，共 21,972 步，1,280 次全批量更新。训练、评估、外推的程序内部用时各约 3.69、16.50、0.50 秒。未将安装、编译、预检、程序启动、分析、结果后检查算进这三个时间。
- 汇总中的一条流是单根和单世界下的 24 个布局。算法逐例独立预测，不在例间累积掉落证据，只保留资格。流内只为首次需要的练习付费。该口径用于诊断选路，不是持续在线更新的效益估计。资格和示教均来自独立默认世界。即使已在该世界学过，也没有把默认世界名称或结果直接送入预测器。
- boundary/ 保存结果后检查的首次中断现场。旧脚本副本与异常堆栈在日志中。boundary2/ 是修订异常记录后的完整重跑，96 次沙地尝试里 4 次无效。触发原因为 world_terr_ach 的沙地配置将对象写成了字符串，Mars 的 objects.py 读取映射键失败。没有把异常当无掉落。没有将首次中断片段计入重跑样本。

## 只读复核

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
export T="$PWD/third_party/kecrl-env-20261221" R="$PWD/results/mars-warp-20261221"
export L="$PWD/logs/mars-warp-20261221" D="$PWD/docs/mars-warp-20261221"
export MP="$T/mpy/bin/python" WP="$T/wpy/bin/python" PYTHONPATH="$T/Mars:$T/warp:$PWD"
export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export SDL_VIDEODRIVER=dummy SDL_AUDIODRIVER=dummy PYGAME_HIDE_SUPPORT_PROMPT=1
export PYTHONDONTWRITEBYTECODE=1 WARP_KERNEL_CACHE_DIR="$PWD/cache/warp" NUMBA_CACHE_DIR="$PWD/cache/numba"
sha256sum -c "$L/dev-bindings.sha256"
sha256sum -c "$L/receipts.sha256"
"$MP" -m experiments.mars_choice_verify_v1 "$R"
"$MP" -m experiments.mars_choice_analysis_v1 "$R/dev1" | cmp - "$R/dev1/summary.json"
"$MP" -m pytest -q -p no:cacheprovider tests/test_mars_choice_v1.py
```

## 如需按同一设计从头复现

下列命令承接上面的环境变量，每次创建全新目录。不要覆盖已存证据，不用 Python 的优化模式。验证器针对本次记录结构，检查角色、步数、哈希、接触与预测复算，不代替外部独立复现。

```bash
set -e
N="$(mktemp -d "$KECRL_RESULTS_ROOT/mars-warp-replay-XXXXXXXX")"
"$WP" -m experiments.warpcraft_preflight_v1 "$N/warp.json"
"$WP" -m experiments.warpcraft_preflight_v1 "$N/warp-final.json"
"$WP" -m pytest -q -rs -p no:cacheprovider "$T"/warp/tests/{test_diamond_crafting,test_authored_reset_state,test_reset_pose_spawn}.py
"$MP" -m experiments.mars_preflight_v1 "$N/preflight"
"$MP" -m experiments.mars_choice_v1 "$N/dev1" train
"$MP" -m experiments.mars_choice_v1 "$N/dev1" evaluate
"$MP" -m experiments.mars_choice_v1 "$N/dev1" stress
"$MP" -m experiments.mars_choice_analysis_v1 "$N/dev1" > "$N/dev1/summary.json"
"$MP" -m experiments.mars_choice_boundary_v1 "$N/dev1" "$N/boundary2"
"$MP" -m experiments.mars_choice_verify_v1 "$N"
"$MP" -m experiments.mars_choice_plot_v1 "$N/dev1/summary.json" "$N/choice.png"
```
