# ALFWorld v3.8 Stage 2 只读评分授权（2026-12-14）

批准以纯 CPU 按冻结矩阵逐格评分。Stage 1 独立终审核对了 115/115 格只读训练封存、1,380 份槽快照和 2,941 条 Module 引用。设备溯源为 v3.7 GPU1 的 33 格及 v3.8 GPU0 的 82 格，残缺槽与隔离标记均为 0。终审时终局清单和评分标记均未释放。Stage 1 实耗 591,248 步及 32,780.60 秒。 [独立审计回执](evidence/alfworld-v38-stage1-audit-2026-12-14.json)

| 绑定项 | SHA256 |
| --- | --- |
| v3.8 冻结 | `a884d992de049e97a7ba4440e94f3b0f2d0fe1b49e571e0e9ff3b6187ea16084` |
| Stage 1 绑定 | `77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4` |
| Stage 1 全局封存 | `97b4265a7c054d8999f5fa14d54d84de658db86db759672aee6ba106e236d979` |
| 终局清单 | `cdcc9cdf79bdfc2f9b99629f246f83d73af5ec3137ed391bf125af01b19148c4` |
| Stage 2 许可 | `02d37af98007df71cc74d89ed956cb04bf5ef386d385309c1c152ecd7225201a` |

终局清单放在 SSD 的 `results/alfworld-kecrl-v1/v37-custody/final-manifest.json`，模式为 `0444`。保管人先按冻结角色与楼层过滤，再按 `SHA256(seed + ":" + game)` 及路径排序，每个种子和任务槽选前 5 条，随后才读选中的文件并核验 SHA。300 条种子槽位记录涉及 123 个独立游戏文件，角色楼层无交集。清单和逐格结果留在 SSD。 [评分许可](../configs/alfworld_kecrl_v1_stage2_permit_v38.json)

## 全矩阵单次启动

入口严格隐藏 CUDA，串行评分 115 格。每格评估在线与终局快照共 120 局，最多 7,200 步终局 reuse，训练加评分每格共用 48,000 步和 4,800 秒，全矩阵共用 576,000 秒。子进程在 Landlock 下只读取已封存的训练产物和终局语料。监督器把一次性评分标记写入各格目录，评分结果另写 SSD 日志树。任一格失败即停止整批，无自动重试。以下命令仅运行一次。 [启动脚本](../scripts/alfworld_stage2_cpu_v38.sh)

```bash
cd /home/zl202621/kecrl_ssd/KECRL || exit
tmux -S "$PWD/tmp/alfworld-v38-stage2.tmux" -f /dev/null new-session -d -s alfworld_s2_cpu -c "$PWD" \
  scripts/with_storage.sh env -u PYTHONPATH CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  bash --noprofile --norc scripts/alfworld_stage2_cpu_v38.sh \
  02d37af98007df71cc74d89ed956cb04bf5ef386d385309c1c152ecd7225201a
```

汇总日志与逐格只读结果位于 `logs/alfworld-kecrl-v1/v38-stage2-cpu/`。本次签发包含静态和不执行 rollout 的预检，未启动评分。
