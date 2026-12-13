# ALFWorld v3.8 设备修订签发申请（2026-12-13）

**唯一候选冻结 SHA-256** `a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084`。[v3.8 冻结](../configs/alfworld_kecrl_v1_formal_freeze_v38_2026-12-13.json)

**待独立复核签发。** 候选复用 v3.7 已签发的 115 格绑定及准备包，科学协议、种子、资格门和评分核心保持原样。冻结核验通过 61 项依赖，CPU 回归 **73 项全过**。[Stage 1 授权绑定](../configs/alfworld_kecrl_v1_stage1_binding_v37.json) · [CPU 回归](../logs/alfworld-kecrl-v1/v38-cpu-regression.log)

## 设备准入与续跑

以目标卡剩余显存 **≥4,096 MiB** 为显存准入条件。每次启动将该卡的 UUID、显存、驱动和进程快照写入日志。物理 GPU0 UUID 为 `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，现场查询映射到 `/dev/nvidia1`，空闲显存为 48,493 MiB。GPU1 UUID 为 `GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`。每卡使用对应锁文件，GPU0 运行期间同时持有 v3.7 的共享目录租约，防止旧入口并发写入。Landlock 按查询到的实际设备节点放行，语料仍限定在 `train` 树。

33 份 v3.7 封存已通过原审计，逐份 SHA-256 已写入新冻结。监督器校验后直接跳过这些格。Stage A 从第 34 格 `Causal HRL:2026121104:default:0:trivalent` 继续，完成剩余 7 格后接续 Stage B 的 75 格。两版共用 `checkpoints/alfworld-kecrl-v1/v37-runs/`。v3.8 累计墙钟继承 v3.7 已计入的 9,684.48 秒，仍实行单格 4,800 秒、全矩阵 576,000 秒及 32 个 CPU worker 上限。从完整槽恢复时沿用同一物理卡 UUID。

115 格齐备后，`v38-supervision/stage1-seal.json` 记录 33 格 v3.7 与 82 格 v3.8 的封存 SHA-256、版本和 GPU UUID。混合封存以及后续许可验签已用合成新格走通。正式评分须另签 `alfworld-v38-stage2-permit`，绑定该混合封存的 SHA-256，再调用原 CPU 只读评分核心。本轮验证限公开训练侧及设备预检。

## 签发后启动

先用 `phase=A`；Stage A 封存后以 `phase=B` 执行同一段命令。监督器启动训练子进程时只暴露指定 UUID。

```bash
cd /home/zl202621/kecrl_ssd/KECRL || exit
phase=A
mkdir -p tmp logs/alfworld-kecrl-v1/v38-stage1
tmux -S "$PWD/tmp/alfworld-v38-stage1.tmux" -f /dev/null new-session -d -s "alfworld-v38-$phase" -c "$PWD" \
  scripts/with_storage.sh env CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 bash --noprofile --norc -c '
    phase=$1
    shift
    exec third_party/alfworld-20261211/.venv/bin/python -m experiments.alfworld_kecrl_v38_supervisor \
      --stage train --phase "$phase" "$@" >>"logs/alfworld-kecrl-v1/v38-stage1/stage-$phase.log" 2>&1
  ' bash "$phase" \
  --gpu-uuid GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe --workers 8 \
  --freeze-sha a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084 \
  --binding configs/alfworld_kecrl_v1_stage1_binding_v37.json \
  --binding-sha 77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4
```
