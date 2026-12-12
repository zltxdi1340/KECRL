# ALFWorld v3.7 Stage 1 授权回执（2026-12-12）

**已签发 Stage 1，共 115 个运行键。** [授权绑定](../configs/alfworld_kecrl_v1_stage1_binding_v37.json)的独立 SHA-256 为 `77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4`。

| 核验件 | SHA-256 |
|---|---|
| 唯一冻结 | `eec2637408f15672d85da3c5053ae4eec788c66b378ea98932c7d268f06a22b9` |
| Stage 1 准备包（SSD） | `188dff21010229c21fb62285eb7cf57f419c00ab8aaf45b99df21e665ee7afbc` |
| 签发申请 | `69167f2cb8025f9537a14b6a4b3d96f8f83ac3e8414184780b98c6a697e1a0f2` |

55 项冻结依赖及 5 项开发凭证通过验签，CPU 回归重跑 68 项通过。绑定经过生产入口完整复验，训练、复用、探针和资格仅使用授权的 `train` 语料。Stage 1 期间终局清单保持未释放，终局评分另行签发。[冻结](../configs/alfworld_kecrl_v1_formal_freeze_v37_2026-12-12.json) · [签发申请](alfworld-formal-execution-request-v37-2026-12-12.md)

两批串行使用物理 GPU1（`GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`），每格固定 8 个 CPU worker（硬上限 32）。监督器执行 GPU 独占、单格 4,800 秒及全矩阵 576,000 秒的限制。重新执行同一批可跳过已复核封存的格，未完成格仅可从验签的完整槽边界恢复。残缺槽进入隔离并停止该批。

Git 保存 53 项冻结依赖。原路径名册与准备包是其余两项，按仓库规则保留在 SSD 的 `results/alfworld-kecrl-v1/`，干净检出后须在原相对路径提供与冻结 SHA 一致的 `0444` 副本。原生环境沿用 SSD 安装。启动日志写入 `logs/alfworld-kecrl-v1/v37-stage1/`。

## Stage A · 默认顺序、三值、0% FP · 40 格

```bash
cd /home/zl202621/kecrl_ssd/KECRL || exit
mkdir -p tmp
cat > tmp/alfworld-v37-stage1.sh <<'BASH'
set -euo pipefail
phase=${1:?需要 A 或 B}
py=third_party/alfworld-20261211/.venv/bin/python
freeze_sha=eec2637408f15672d85da3c5053ae4eec788c66b378ea98932c7d268f06a22b9
binding=configs/alfworld_kecrl_v1_stage1_binding_v37.json
binding_sha=77890626e3530ec1f4202af333d9fcedcde3a1fc75ac82cebd0fd47246a2a1f4
workers=8
mkdir -p logs/alfworld-kecrl-v1/v37-stage1
exec > >(tee -a "logs/alfworld-kecrl-v1/v37-stage1/stage-${phase}.log") 2>&1

plan=$("$py" - "$phase" "$binding" "$binding_sha" "$freeze_sha" <<'PY'
import json
import sys
from experiments.alfworld_kecrl_v3_production import cell_key
from experiments.alfworld_kecrl_v37_custody import run_directory, stage1_binding
from experiments.alfworld_kecrl_v37_scorer import inspect_run

phase, binding, binding_sha, freeze_sha = sys.argv[1:]
freeze, authorization = stage1_binding(binding, binding_sha, freeze_sha)
groups = {"A": [], "reverse": [], "noise": []}
for row in freeze["matrix"]:
    order, rate, detector = row["order"], row["fp_rate"], row["detector"]
    group = ("reverse" if order == "reverse" else
             "A" if order == "default" and rate == 0 and detector == "trivalent" else "noise")
    groups[group].extend(cell_key(row["method"], seed, order, rate, detector) for seed in freeze["protocol"]["seeds"])
assert {group: len(keys) for group, keys in groups.items()} == {"A": 40, "reverse": 40, "noise": 35}
assert {key for keys in groups.values() for key in keys} == authorization["runs"].keys()

def sealed(cell):
    root = run_directory(cell)
    receipt = root / "training-seal.json"
    if not receipt.is_file():
        return False
    if receipt.stat().st_mode & 0o222 or any((root / name).exists() for name in ("inflight.json", "quarantined.json")):
        raise PermissionError(f"格封存不可复用 {cell}")
    inspect_run(freeze, authorization, cell, json.loads(receipt.read_bytes()), freeze_sha, binding_sha)
    return True

if phase == "B" and not all(sealed(cell) for cell in groups["A"]):
    raise SystemExit("Stage B 需要 Stage A 的 40 格全部封存并通过审核")
selected = {"A": groups["A"], "B": groups["reverse"] + groups["noise"]}[phase]
for cell in selected:
    print(cell, "skip" if sealed(cell) else "run", sep="\t")
PY
)

run_cell() {
  "$py" -m experiments.alfworld_kecrl_v37_supervisor --stage train \
    --binding "$binding" --binding-sha "$binding_sha" --freeze-sha "$freeze_sha" \
    --cell "$1" --workers "$workers"
}
while IFS=$'\t' read -r cell action; do
  printf '%s %s\n' "$action" "$cell"
  if [[ $action == run ]]; then run_cell "$cell"; fi
  last_cell=$cell
done <<< "$plan"

if [[ $phase == B ]]; then
  seal=checkpoints/alfworld-kecrl-v1/v37-supervision/stage1-seal.json
  if [[ ! -f $seal ]]; then run_cell "$last_cell"; fi
  sha256sum -- "$seal"
fi
BASH
tmux -S "$PWD/tmp/alfworld-v37-stage1.tmux" -f /dev/null new-session -d -s alfworld-v37-A -c "$PWD" \
  scripts/with_storage.sh env CUDA_VISIBLE_DEVICES=GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff \
  PYTHONDONTWRITEBYTECODE=1 bash --noprofile --norc tmp/alfworld-v37-stage1.sh A
```

## Stage B · 逆序主对照 40 格，再跑 Full 噪声对照 35 格

Stage A 完成后执行下列命令。噪声对照覆盖 5%／10%／20% 三值及二值检测器，另含 0% 二值锚点，0% 三值锚点已在 Stage A 完成。Stage B 完成后日志打印矩阵 `stage1-seal.json` SHA-256，供独立复核。

```bash
cd /home/zl202621/kecrl_ssd/KECRL || exit
tmux -S "$PWD/tmp/alfworld-v37-stage1.tmux" -f /dev/null new-session -d -s alfworld-v37-B -c "$PWD" \
  scripts/with_storage.sh env CUDA_VISIBLE_DEVICES=GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff \
  PYTHONDONTWRITEBYTECODE=1 bash --noprofile --norc tmp/alfworld-v37-stage1.sh B
```
