"""One-shot knowledge-only shards. No bridge, score or terminal file readers."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
import shutil
import subprocess
import sys
import time

from experiments.icml_knowledge_v3 import (
    BASE, B_ROOTS, CHECK, FREEZE, LOCAL, admit, index_files, k, p, r,
)

DEST = BASE/"knowledge"
JOBS = 16


def invoke(mode, root, binding, *args):
    result = subprocess.run([sys.executable, "-B", "-m", "experiments.icml_knowledge_v3",
                             mode, str(root), binding, *args], check=True, stdout=subprocess.PIPE, text=True)
    data = json.loads(result.stdout)
    CHECK(data["root"] == root, "root mismatch")
    return data


def acquire(root, binding):
    result = invoke("collect", root, binding)
    dest = DEST/str(root)
    shutil.copytree(LOCAL/str(root), dest)
    CHECK(p.read(dest/"index.json", result["sha256"]) == index_files(dest), "archive copy")
    return result


def audit_all(binding, expected):
    seal = p.read(DEST/"seal.json", expected)
    CHECK(seal["phase"] == "knowledge" and seal["freeze"] == binding
          and [row["root"] for row in seal["rows"]] == list(B_ROOTS), "seal")
    with ThreadPoolExecutor(JOBS) as workers:
        results = list(workers.map(lambda row: invoke("audit", row["root"], binding, row["sha256"]), seal["rows"]))
    CHECK(len({row["snapshot"] for row in results}) == len(B_ROOTS), "repeated knowledge snapshot")
    return dict(seal=expected, rows=results, ready=sum(row["ready"] for row in results),
                steps=sum(row["steps"] for row in results), bridge_released=False)


def main():
    r.check_runtime()
    os.umask(0o077)
    mode, binding, *args = sys.argv[1:]
    CHECK(k.file_sha256(FREEZE) == binding, "external freeze")
    if mode == "audit" and len(args) == 1:
        print(json.dumps(audit_all(binding, args[0]), sort_keys=True))
        return
    CHECK(mode == "collect" and not args and DEST.resolve() == DEST, "mode or path")
    for root in B_ROOTS:
        admit(root, binding)
    CHECK(not LOCAL.exists() and not DEST.exists(), "single launch only")
    LOCAL.mkdir()
    DEST.mkdir()
    rows = []
    started = time.perf_counter()
    with ThreadPoolExecutor(JOBS) as workers:
        for i in range(0, len(B_ROOTS), JOBS):
            batch = B_ROOTS[i:i+JOBS]
            current = list(workers.map(lambda root: acquire(root, binding), batch))
            k.write_json(DEST/f"shard-{i//JOBS}.json", current)
            rows.extend(current)
            print(json.dumps(dict(archived=len(rows), elapsed=time.perf_counter()-started)), flush=True)
    k.write_json(DEST/"seal.json", dict(rows=rows, phase="knowledge", freeze=binding,
                                      seconds=time.perf_counter()-started))
    print(json.dumps(dict(sha256=k.file_sha256(DEST/"seal.json"))))


if __name__ == "__main__":
    main()
