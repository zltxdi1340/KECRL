#!/usr/bin/env bash
# Preserve with_storage.sh and the historical cache/tmp links. Map its mkdir
# arguments and exported path values before it can dereference either link.
set -euo pipefail
bridge_root="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)"
[[ "$bridge_root" == /home/zl202621/kecrl_ssd/KECRL ]] || exit 2
bridge_store="$bridge_root/logs/crafter-knowledge-skill-bridge-v2/formal-dev4-storage-v1"
for bridge_path in "$bridge_root/logs" "$bridge_root/logs/crafter-knowledge-skill-bridge-v2" "$bridge_store"; do
    [[ ! -L "$bridge_path" ]] || exit 2
done
command mkdir -p -- "$bridge_store"
export BRIDGE_SSD_STORE="$bridge_store"

mkdir() {
    [[ "${BASH_SOURCE[1]}" == "$KECRL_ROOT/scripts/storage_env.sh" ]] ||
        { builtin printf 'Unexpected storage wrapper caller\n' >&2; return 2; }
    local var val arg
    local -a mapped=()
    for var in KECRL_CACHE_ROOT KECRL_TMP_ROOT XDG_CACHE_HOME PIP_CACHE_DIR CONDA_PKGS_DIRS HF_HOME HF_HUB_CACHE \
        HF_DATASETS_CACHE TORCH_HOME UV_CACHE_DIR MPLCONFIGDIR NUMBA_CACHE_DIR TRITON_CACHE_DIR WANDB_CACHE_DIR TMPDIR TEMP TMP; do
        val="${!var}"
        case "$val" in
            "$KECRL_ROOT"/cache|"$KECRL_ROOT"/cache/*) export "$var=$BRIDGE_SSD_STORE/cache${val#"$KECRL_ROOT/cache"}" ;;
            "$KECRL_ROOT"/tmp|"$KECRL_ROOT"/tmp/*) export "$var=$BRIDGE_SSD_STORE/tmp${val#"$KECRL_ROOT/tmp"}" ;;
            *) return 2 ;;
        esac
    done
    for arg in "$@"; do
        case "$arg" in
            -p) mapped+=("$arg") ;;
            "$KECRL_ROOT"/cache|"$KECRL_ROOT"/cache/*) mapped+=("$BRIDGE_SSD_STORE/cache${arg#"$KECRL_ROOT/cache"}") ;;
            "$KECRL_ROOT"/tmp|"$KECRL_ROOT"/tmp/*) mapped+=("$BRIDGE_SSD_STORE/tmp${arg#"$KECRL_ROOT/tmp"}") ;;
            "$KECRL_ROOT"/datasets|"$KECRL_ROOT"/results|"$KECRL_ROOT"/checkpoints|"$KECRL_ROOT"/logs/wandb)
                [[ ! -L "$arg" ]] || return 2
                mapped+=("$arg")
                ;;
            *) return 2 ;;
        esac
    done
    unset -f mkdir
    command mkdir "${mapped[@]}"
}
export -f mkdir
exec "$bridge_root/scripts/with_storage.sh" "$@"
