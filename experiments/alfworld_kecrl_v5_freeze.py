"""Publish the single v5 candidate only after the calibrated gates pass."""

from hashlib import sha256

import torch

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_execution import CANDIDATE, EXEC, TERMINAL_PER_SLOT, WALL_CELL, WALL_MATRIX
from experiments.alfworld_kecrl_v5_recheck2 import OUT
from experiments.alfworld_kecrl_v5_env import NATIVE_RUNTIME
from experiments.alfworld_kecrl_v5_trajectories import PREP
from experiments.alfworld_kecrl_v5_recheck2_report import DOC, markdown_table, preserved
from experiments.alfworld_kecrl_v5_seals import digest, write_seal

REQUEST=v5.ROOT/"docs/alfworld-v5-formal-execution-request-2026-12-17.md"


def files():
    names=(v5.CONFIG,v5.FREEZE,v5.SOURCE,DOC,
           OUT/"binding.json",OUT/"gate.json",OUT/"summary.json",OUT/"validation-final.json",
           NATIVE_RUNTIME/"libdownward.so",PREP/"records.json",
           v5.ROOT/"logs/alfworld-kecrl-v5/recheck-public-acquisition/inputs.json",
           v5.ROOT/"logs/alfworld-kecrl-v1/v4-skill-probe/native/s1-scenes.json",
           v5.ROOT/"configs/alfworld_kecrl_v5_requirements.lock",
           v5.ROOT/"scripts/with_alfworld_v5_storage.sh",
           v5.ROOT/"scripts/alfworld_v5_formal_fanout.sh")
    return sorted(set(names)|set((v5.ROOT/"experiments").glob("alfworld_kecrl_v5*.py"))
        |set((v5.ROOT/"experiments").glob("alfworld_kecrl_v[134]*.py"))
        |set((v5.ROOT/"experiments").glob("alfworld_kecrl_*_v1.py"))
        |set((v5.ROOT/"src/environments").glob("alfworld_kecrl_adapter*.py"))
        |set((v5.ROOT/"src/knowledge").glob("*.py"))
        |set((v5.ROOT/"src/skills").glob("*.py"))
        |set((v5.ROOT/"tests").glob("test_alfworld_kecrl_v5*.py"))
        |set(v5.PREP/f"{seed}.json" for seed in range(v5.SEED0,v5.SEED0+5)))


def main():
    v5.cpu()
    if CANDIDATE.exists() or REQUEST.exists():
        raise FileExistsError("the unique candidate can only be published once")
    result=v5.read(OUT/"gate.json")
    if not all(result["gates"].values()) or not preserved():
        raise PermissionError("calibrated development gates have not passed")
    cfg=v5.read(v5.CONFIG)
    from experiments.alfworld_kecrl_v5_execution import physical
    bindings={str(p.relative_to(v5.ROOT)):sha256(physical(p,v5.ROOT).read_bytes()).hexdigest() for p in files()}
    prepared={str(seed):digest(v5.input_bundle(seed)) for seed in cfg["seeds"]}
    execution=dict(stage1_schema="alfworld-v5-stage1-costs-v1",stage2_schema="alfworld-v5-stage2-paired-v1",
                   central_permit_schema="alfworld-v5-central-permit-v1",central_terminal_roster="alfworld-v5-terminal-roster-v1",
                   shards=20,assignment="matrix ordinal modulo 20",budget=cfg["budget"],
                   cell_wall_seconds=WALL_CELL,matrix_wall_seconds=WALL_MATRIX,terminal_episodes_per_slot=TERMINAL_PER_SLOT)
    freeze=dict(schema="alfworld-v5-formal-freeze-v1",dependencies=bindings,development_gates=result["gates"],
                matrix_keys=[list(k) for k in v5.matrix(cfg)], development_input_identities=prepared,
                stage2_scoring_requires_central_release=True,execution=execution,cpu_torch_version=torch.__version__,
                s1=cfg["s1"],seeds=cfg["seeds"],runtime_estimate_seconds=result["wallclock_estimate_seconds"])
    sha=digest(freeze)
    rows=v5.read(OUT/"summary.json")["cells"]
    table=markdown_table(["臂","视图","FP","缺失","成功/24","开发复用步","总计费步","单格秒"],[
        [r["key"][1],r["key"][3],f"{r['key'][4]:.0%}",f"{r['key'][5]:.0%}",r["successes"],r["steps"]["reuse"],
         sum(r["steps"].values()),f"{r['duration']:.2f}"] for r in rows])
    timing=result["wallclock_estimate_seconds"]
    briefing=f"""唯一候选冻结 SHA-256：{sha}

# ALFWorld v5 正式执行签发申请

本候选通过全部校准开发门。请求主对话在 CPU Stage 1 与独立 Stage 2 分别签发绑定。使用中央生成的只读规范 JSON 及其 SHA-256。签发前执行入口拒绝启动，Stage 1 期间无需任何终局清单。

- Stage 1 许可采用 schema alfworld-v5-central-permit-v1，phase=train，包含 freeze_sha256。
- Stage 2 许可采用同一 schema，phase=score，另绑定 stage1_seal_sha256、roster_path、roster_sha256。独立托管方提供 alfworld-v5-terminal-roster-v1 只读清单。它按 10 种子逐槽绑定各 5 局，包含游戏 SHA、楼层及局 ID。终局语料树存放在独立 v5 根目录的 sealed-scoring 子树。
- 输出目录为 {EXEC.relative_to(v5.ROOT)}/{sha}。每阶段 20 路静态分片，单进程单线程。Stage 1 聚合封存通过后，Stage 2 用同一只读权重与按局对齐的在线和终局快照评分。

## 启动模板

运行目录为 SSD 项目根。将许可路径和 SHA 从各自的中央签发文件填入环境变量。

```bash
freeze_sha='{sha}'
bash scripts/alfworld_v5_formal_fanout.sh stage1 "$freeze_sha" "$train_permit" "$train_permit_sha"
bash scripts/alfworld_v5_formal_fanout.sh s1 "$freeze_sha" "$train_permit" "$train_permit_sha"
bash scripts/alfworld_v5_formal_fanout.sh stage2 "$freeze_sha" "$score_permit" "$score_permit_sha"
run_dir='logs/alfworld-kecrl-v5/formal-2026-12-17/{sha}'
bash scripts/with_alfworld_v5_storage.sh -m experiments.alfworld_kecrl_v5_report \\
  --index "$run_dir/stage2-seal.json" --s1 "$run_dir/s1/summary.json" --output "$run_dir/read-only-export"
```

20 路计算点估计为 Stage 1 {timing['stage1']/3600:.2f} 小时、Stage 2 {timing['stage2']/3600:.2f} 小时、S1 {timing['s1']/60:.1f} 分钟，合计 {timing['total']/3600:.2f} 小时。Stage 2 为历史耗时代理，封存和签发间隔另计。

## 本轮开发复验全表

{table}

[唯一候选配置](../configs/alfworld_kecrl_v5_formal_freeze_2026-12-17.json) · [完整开发复验](alfworld-v5-dev-recheck2-2026-12-17.md)
"""
    written=write_seal(CANDIDATE,freeze)
    if written!=sha:
        raise RuntimeError("candidate hash changed during publication")
    with REQUEST.open("x") as f:
        f.write(briefing)
    REQUEST.chmod(0o444)
    print(sha)


if __name__=="__main__":
    main()
