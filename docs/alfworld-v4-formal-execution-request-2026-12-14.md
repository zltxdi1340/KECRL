# ALFWorld v4 纯 CPU 正式执行申请

**唯一候选冻结 SHA-256** `63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924`

冻结文件 `configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json`。原生验收凭证 SHA-256 为 `1803b672f58878882b15c445492bdf1046ac3ed731bdba3ed51ec6131a8334bd`。五种子准备屏障 SHA-256 为 `4a965c6a628a295cf95b51dd6f31be4a6515bbf450dff509d458a27b0c7df929`。

候选沿用 Round 2 的公开接地特征、低层学习器和适应配置。K=0 持续更新只在 S-only 和 Full 启用，关闭 Round 3B 零样本直通。八臂共用同一低层动作候选、资格与执行守卫。STRIPS-RL、MTSGI、Causal HRL 和 Unverified-Rule-Update 使用接口对等的 ALFWorld 实现。

## 单种子 development 验收

种子 2026121101 的 11 格原生并行验收耗时 423.02 秒，含串行复算和只读评分计时共 1085.13 秒。训练、资格和 24 局验收楼层严格互斥，全部位于 train 树。知识获取使用冻结的独立 train 探针与热、冷、固定表面各自作用域。表中训练与资格含准备缓存逐格全额计费。冻结直接校验五种子的公共准备内容 SHA。

| 方法 | 顺序 | FP / 视图 | 原生成功 | 错误先验子集 | unavailable / failure | 三楼层 SSS | 探针 / 训练 / 资格 / 复用 | 总步数 | 在线假阳性数 | 单格秒 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Static | default | 0% / trivalent | 20/24 | 7/11 | 3 / 1 | 13 | 0 / 1605 / 925 / 310 | 2840 | 0 | 86.59 |
| K-only | default | 0% / trivalent | 22/24 | 9/11 | 2 / 0 | 13 | 766 / 1612 / 925 / 248 | 3551 | 0 | 152.90 |
| S-only | default | 0% / trivalent | 20/24 | 7/11 | 3 / 1 | 13 | 0 / 1605 / 925 / 310 | 2840 | 0 | 86.42 |
| Full | default | 0% / trivalent | 22/24 | 9/11 | 2 / 0 | 13 | 766 / 1612 / 925 / 248 | 3551 | 0 | 154.60 |
| STRIPS-RL | default | 0% / trivalent | 20/24 | 7/11 | 3 / 1 | 13 | 0 / 1605 / 925 / 353 | 2883 | 0 | 87.22 |
| MTSGI | default | 0% / trivalent | 20/24 | 7/11 | 3 / 1 | 13 | 0 / 1605 / 925 / 321 | 2851 | 0 | 86.94 |
| Causal HRL | default | 0% / trivalent | 22/24 | 9/11 | 2 / 0 | 13 | 766 / 1620 / 925 / 307 | 3618 | 0 | 156.74 |
| Unverified-Rule-Update | default | 0% / trivalent | 20/24 | 7/11 | 3 / 1 | 13 | 0 / 1605 / 925 / 368 | 2898 | 0 | 90.72 |
| Full | reverse | 0% / trivalent | 23/24 | 10/11 | 0 / 1 | 13 | 766 / 1609 / 925 / 280 | 3580 | 0 | 154.45 |
| Full | default | 10% / trivalent | 21/24 | 8/11 | 2 / 1 | 13 | 766 / 1612 / 925 / 287 | 3590 | 10,066 | 154.16 |
| Full | default | 10% / closed_world | 21/24 | 8/11 | 2 / 1 | 13 | 766 / 1612 / 925 / 287 | 3590 | 10,066 | 152.36 |

Full 通过 13 项三楼层资格，22/24 达到原生成功门槛，2/24 unavailable 低于上限。Full 与 K-only 在先验子集各领先 Static 与 S-only 2 局。Full 与 K-only、S-only 与 Static 持平，通过零负迁移门。两种 10% FP 视图均成功 21/24，本次验收未观测到三值的成功率优势。

4 路静态分片中每路取 1 格串行复算。比对覆盖 MTSGI、Full 逆序和 Full 的两种 10% FP 视图。四份科学 JSON 逐字节一致，包括权重、资格、知识和交互回执。计时与进程元数据单独封存。

95 项 ALFWorld CPU 回归通过。合成评分在独立 CPU 子进程的 Landlock 沙箱内验证了已封存权重只读加载、Stage 1 与 Stage 2 的 SHA 绑定、篡改拒止和单次启动标记。CPU 专用 PyTorch 2.6.0+cpu 替代了初筛时发现会尝试 CUDA 初始化的旧构建。正式验收通过 CPU 专用构建复跑。

CPU wheel SHA-256 为 `59e78aa0c690f70734e42670036d6b541930b8eabbaa18d94e090abf14cc4d91`。运行时从 SSD 仓库的 `cache/alfworld-v4-torch/runtime/` 加载。

## 115 格并行墙钟估算

原生只读评分在 development 上计时 48 局、476 步，共 117.68 秒。按每格 120 局扩展，Stage 2 单格估计 294.19 秒。Stage 1 按原生单格实测与矩阵索引取模计算最长分片，未抽测噪声档使用同视图的 10% 实测。估算以 4 路验证和当前开发场景为依据，正式场景难度及高并发 CPU 争用会改变实耗。

| CPU 分片数 | 五种子准备 | Stage 1 逐格运行 | Stage 2 只读评分 | 两阶段计算合计 |
|---:|---:|---:|---:|---:|
| 16 | 2.4 分钟 | 18.3 分钟 | 39.2 分钟 | 59.9 分钟 |
| 20 | 2.4 分钟 | 13.2 分钟 | 29.4 分钟 | 45.0 分钟 |

总交互上限 48,000 步，含 7,200 步终局预留。单格两阶段合计最多 4,800 秒。全矩阵按单格墙钟求和，最多 576,000 秒。每份阶段封存另记分片数和阶段最早启动到最晚完成的并发墙钟。上表不计两阶段之间的独立审计和签发间隔。

## 签发与终端执行

请主对话核验候选 SHA 与依赖后，独立签发 v4 Stage 1 115 格绑定。Stage 1 完成并审计总封存后，再独立签发绑定 Stage 1 SHA 与新释放清单 SHA 的 Stage 2 评分许可。本轮未启动正式矩阵，未访问终局场景。

Stage 1 授权绑定须逐项复制候选的有序 cells，并绑定候选与前序准备授权 SHA。Stage 2 许可须绑定同一候选、Stage 1 授权和完整训练总封存 SHA，并给出新释放清单及其 SHA。

在获得对应阶段许可后，从 SSD 仓库运行以下 Bash 模板。每一阶段内固定分片数，完成全部分片后汇总封存。

```bash
set -euo pipefail
cd /home/zl202621/kecrl_ssd/KECRL
N=${N:-20}
: "${BIND_PATH:?请填写已签发的 Stage 1 授权绑定路径}"
: "${BIND_SHA:?请填写 Stage 1 授权绑定 SHA-256}"
FREEZE_SHA=63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924
logs=logs/alfworld-kecrl-v1/v4-cpu
mkdir -p "$logs"
run=(scripts/with_storage.sh env CUDA_VISIBLE_DEVICES="" PYTHONHASHSEED=0
     PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
     PYTHONPATH="$PWD/cache/alfworld-v4-torch/runtime"
     third_party/alfworld-20261211/.venv/bin/python -m experiments.alfworld_kecrl_v4_supervisor)
opts=(--workers 1 --num-shards "$N" --freeze-sha "$FREEZE_SHA"
      --binding "$BIND_PATH" --binding-sha "$BIND_SHA")

fanout() {
  local stage=$1 k pid failed=0
  shift
  local -a pids=()
  for (( k=0; k<N; k++ )); do
    "${run[@]}" --stage "$stage" "${opts[@]}" --shard-index "$k" "$@" \
      >"$logs/$stage-N$N-$k.log" 2>&1 &
    pids+=("$!")
  done
  for pid in "${pids[@]}"; do
    wait "$pid" || failed=1
  done
  (( failed == 0 )) || return 1
  "${run[@]}" --stage "$stage" "${opts[@]}" "$@" --aggregate-seal
}

case "${RUN_STAGE:?请选择已获许可的 train 或 score}" in
  train)
    "${run[@]}" --stage train "${opts[@]}" --prepare-only
    fanout train
    ;;
  score)
    : "${STAGE1_SEAL_SHA:?请填写已审计的 Stage 1 总封存 SHA-256}"
    : "${STAGE2_PERMIT_PATH:?请填写独立签发的 Stage 2 许可路径}"
    : "${STAGE2_PERMIT_SHA:?请填写 Stage 2 许可 SHA-256}"
    fanout score --stage1-seal-sha "$STAGE1_SEAL_SHA" \
      --permit "$STAGE2_PERMIT_PATH" --permit-sha "$STAGE2_PERMIT_SHA"
    ;;
  *) exit 2 ;;
esac
```

权重与逐步回执随格封存，Stage 2 只读并保留单次启动标记。已完成格可验签复用。启动后中断的格保留原始标记，由独立审计处理。运行根目录为 `checkpoints/alfworld-kecrl-v1/v4-cpu/`。两个阶段的总封存分别落盘为 `stage1-seal.json` 与 `stage2-seal.json`。
