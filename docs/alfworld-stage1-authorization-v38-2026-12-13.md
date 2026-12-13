# ALFWorld v3.8 Stage 1 GPU0 续跑授权（2026-12-13）

批准按 v3.8 唯一冻结 `a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084` 续跑 Stage 1。新路径下的绑定为 v3.7 原 115 格授权的逐字节副本，SHA256 为 `77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4`。保留科学协议、已冻结准备包、33 格旧封存和原累计墙钟 9,684.48 秒。33 格已逐格独立复审。CPU 回归覆盖要求的 73 项及 6 项共享技能测试，共 79 项通过。 [冻结配置](../configs/alfworld_kecrl_v1_formal_freeze_v38_2026-12-13.json) · [续跑绑定](../configs/alfworld_kecrl_v1_stage1_binding_v38.json)

物理 GPU0 UUID 为 `GPU-beb93e4f-e8b8-8589-1e45-06ad2b320bbe`，预检时驱动节点为 `/dev/nvidia1`，剩余显存 48,493 MiB。每格按 UUID 查询驱动节点，显存准入为剩余至少 4,096 MiB，进程只记录快照。固定 8 个 CPU worker，上限 32。单格 4,800 秒、全矩阵 576,000 秒，Landlock 仅开放训练语料树。完整槽才可用同一绑定和 GPU 恢复，残缺槽进入隔离并停止批次。

Stage A 跳过 33 格后从第 34 格 `Causal HRL:2026121104:default:0:trivalent` 继续。Stage B 入口验齐 Stage A 的 40 格才执行余下 75 格。满 115 格发布 `checkpoints/alfworld-kecrl-v1/v38-supervision/stage1-seal.json`。Stage 2 仍需独立许可，本次终局清单保持未生成。

```bash
cd /home/zl202621/kecrl_ssd/KECRL || exit
tmux -S "$PWD/tmp/alfworld-v38-stage1.tmux" -f /dev/null new-session -d -s alfworld_s1_gpu0 -c "$PWD" \
  scripts/with_storage.sh env -u PYTHONPATH CUDA_VISIBLE_DEVICES= PYTHONDONTWRITEBYTECODE=1 \
  bash --noprofile --norc scripts/alfworld_stage1_gpu0_v38.sh
```

全过程日志为 `logs/alfworld-kecrl-v1/v38-stage1-gpu0/run.log`。干净检出保留全部 Git 冻结依赖。重现完整冻结校验时另需在原 SSD 相对路径保留已锁定的准备包、路径名册、历史墙钟账本及已有运行档案。
