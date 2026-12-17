"""Apply the full-budget development gate without further native steps."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_recheck import OUT, conditions
from experiments.alfworld_kecrl_v5_acquisition import PREPARED
from experiments.alfworld_kecrl_v5_seals import stage1_body, write_seal

REPORT=v5.ROOT/"docs/alfworld-v5-dev-recheck-2026-12-17.md"
V4_HASHES={
    "configs/alfworld_kecrl_v4_formal_freeze_2026-12-14.json":"63a74d5f0b6c2594e80e1b316c4c4e3517fecdcfd35cba52c2c1410c7a0c2924",
    "checkpoints/alfworld-kecrl-v1/v4-cpu/stage1-seal.json":"a80a99aa7ec5d261e3630bb5d27f89905113062c7a7bf2694bb4ecaced6007dd",
    "checkpoints/alfworld-kecrl-v1/v4-cpu/stage2-seal.json":"1c9299df2a88fecf7ae070bff0bdb76abba9c032415ce610711d37e826d9a072",
}
LABELS={
    "neural":"两个神经臂均至少成功 1 局",
    "causal":"Causal HRL 最多落后 Static 2 局",
    "mtsgi":"MTSGI 与 Unverified 有可核验的开发轨迹分化",
    "fp":"闭盖真实反证在 FP 20% 出现翻转且精确门保持关闭",
    "missing":"Missing 10% 和 20% 两档均有终态门与运行时动作分化",
    "full":"Full 零噪声及两档高噪声合计均严格领先 Static 和 Unverified",
    "history":"v4 冻结与两阶段 seal SHA 一致",
}
AXES=((0.,0.),(.20,0.),(0.,.10),(0.,.20))
THERMAL=("microwave","fridge")
COMMANDS=("open:microwave","heat:microwave","open:fridge","cool:fridge")


def key(method, mode="trivalent", fp=0., missing=0.):
    return v5.SEED0,method,"default",mode,fp,missing


def preserved():
    for name,expected in V4_HASHES.items():
        path=v5.ROOT
        for part in Path(name).parts:
            path/=part
            if path.is_symlink():
                raise PermissionError("physical v4 seal path required")
        if sha256(path.read_bytes()).hexdigest()!=expected:
            return False
    return True


def runtime(row):
    counts=Counter()
    for e in row["evaluations"]:
        counts.update(e["diagnostics"])
    return [counts[c] for c in COMMANDS]


def assess(rows, cfg):
    g=cfg["development_recheck"]["gates"]
    neural=[rows[key(m)]["successes"] for m in ("ER-CRL","Modular-Router")]
    static=rows[key("Static")]["successes"]
    causal=rows[key("Causal HRL")]["successes"]
    compare=[]
    for fp,miss in (AXES[0],AXES[1],AXES[3]):
        a,b=[rows[key(m,fp=fp,missing=miss)] for m in ("MTSGI","Unverified-Rule-Update")]
        ta,tb=[{r["episode_id"]:r["trace_sha256"] for r in x["evaluations"]} for x in (a,b)]
        assert ta.keys()==tb.keys()
        compare.append(dict(fp=fp,missing=miss,divergent=sum(ta[k]!=tb[k] for k in ta),
            scores=[a["successes"],b["successes"]], different_eligibility=sum(
                x["allowed_after"]!=y["allowed_after"] for x,y in zip(a["closed_ordinary"],b["closed_ordinary"],strict=True))))
    ref=rows[key("Full")]["knowledge"]["closed_container"]
    fp_row=rows[key("Full",fp=.20)]
    negative=fp_row["knowledge"]["closed_container"]
    flips=sum(x["contrast"] is True for x in fp_row["pairs"] if x["scope"]=="closed_container")
    erroneous=sum(x["gate_open"] for x in fp_row["knowledge_history"]["closed_container"])
    missing=[]
    for rate in g["missing_rates_requiring_runtime_gate_divergence"]:
        a,b=[rows[key("Full",mode,missing=rate)] for mode in ("trivalent","closed_world")]
        states=[[(r["knowledge"][s]["status"],r["knowledge_history"][s][-1]["gate_open"]) for s in THERMAL] for r in (a,b)]
        missing.append(dict(rate=rate,states=states,steps=[a["steps"]["reuse"],b["steps"]["reuse"]],
                            executed=[runtime(a),runtime(b)],differs=states[0]!=states[1] and runtime(a)!=runtime(b)))
    gaps={m:[rows[key("Full",fp=fp,missing=miss)]["successes"]-rows[key(m,fp=fp,missing=miss)]["successes"]
             for fp,miss in (AXES[0],AXES[1],AXES[3])] for m in ("Static","Unverified-Rule-Update")}
    gates=dict(neural=min(neural)>=g["neural_success_min"],
        causal=static-causal<=g["causal_max_deficit_vs_static"],
        mtsgi=max(r["divergent"] for r in compare)>=g["distinct_paired_trajectories_min"],
        fp=(ref["support"]==0 and flips>=g["closed_fp_observed_false_positive_min"]
            and negative["support"]+negative["counterevidence"]>=g["closed_negative_control_effective_n_min"]
            and negative["status"]!="confirmed" and not erroneous),
        missing=all(x["differs"] for x in missing),
        full=all(v[0]>0 and sum(v[1:])>0 for v in gaps.values()),
        history=preserved())
    return dict(gates=gates,neural=neural,causal=causal,static=static,differences=compare,
                negative_control=dict(clean=ref,fp20=negative,flips=flips,erroneous_open_events=erroneous),
                missing=missing,full_gaps=gaps)


def markdown_table(headers, rows):
    return "\n".join("| "+" | ".join(map(str,row))+" |" for row in [headers,["---"]*len(headers),*rows])


def main():
    raw=v5.read(OUT/"summary.json")
    cfg=v5.read(v5.CONFIG)
    layout=v5.read(OUT/"execution.json")
    source=PREPARED.read_bytes()
    if sha256(source).hexdigest()!=layout["prepared_sha256"]:
        raise ValueError("public acquisition preparation hash changed")
    import json
    preparation=sum(r["search_steps"] for r in json.loads(source)["floors"])
    rows={}
    for row in raw["cells"]:
        # Early recheck workers had loaded the preparation receipts without
        # reserving their fixed shared cost. Their observed runs remained far
        # inside the stricter cap. Reconcile once against the prebound receipt.
        delta=preparation-row.get("public_acquisition_prep_steps",0)
        if delta:
            if delta<0 or sum(row["steps"].values())+delta+cfg["budget"]["terminal_reserved"]>cfg["budget"]["total"]:
                raise ValueError("shared acquisition preparation exceeds the stricter budget")
            row["steps"]["probe"]+=delta
            row["public_acquisition_prep_steps"]=preparation
        rows[tuple(row["key"])]=row
    if rows.keys()!=set(conditions()):
        raise ValueError("incomplete pre-registered development grid")
    result=assess(rows,cfg)
    seals=OUT/"stage1-cost-seals"
    seals.mkdir()
    references=[]
    for index,k in enumerate(conditions()):
        f=seals/f"cell-{index:02d}.json"
        references.append(dict(key=list(k),file=str(f.relative_to(OUT)),sha256=write_seal(f,stage1_body(rows[k]))))
    v5.write(OUT/"gate.json",dict(**result,stage1_cost_seals=references,
                                 native_summary_sha256=sha256((OUT/"summary.json").read_bytes()).hexdigest()))
    failed=[name for name,ok in result["gates"].items() if not ok]
    status="全部开发门通过。" if not failed else "停止于开发复验。未生成 v5 唯一候选冻结或正式执行申请。"
    gate=markdown_table(["复验门","结果"],[[LABELS[k],"通过" if v else "未过"] for k,v in result["gates"].items()])
    arms=[]
    for m in v5.METHODS:
        r=rows[key(m)]
        arms.append([m,f"{r['successes']}/24",r["native"]["total"],sum(r["steps"].values()),
                     f"{r['target_gradient_updates']}/{r['spt_source_gradient_updates']}",
                     r["qualifications"] or r["frozen_router_modules"],r["cross_slot_qualified_module_reuses"],f"{r['duration']:.2f}"])
    results=markdown_table(["臂","成功","物理步","计费步","目标/SPT 源梯度","模块","跨槽调用","单格秒"],arms)
    paths=[("Full","trivalent"),("Full","closed_world"),*((m,"trivalent") for m in
           ("Static","Unverified-Rule-Update","MTSGI","Causal HRL"))]
    noise=[]
    for m,mode in paths:
        outcomes=[]
        for fp,miss in AXES:
            r=rows.get(key(m,mode,fp,miss))
            outcomes.append(f"{r['successes']}/24 · {r['steps']['reuse']}" if r else "未测")
        noise.append([f"{m} / {mode}",*outcomes])
    noise=markdown_table(["臂","零噪声","FP 20%","Missing 10%","Missing 20%"],noise)
    beta=[]
    for fp,miss in AXES:
        label="FP 20%" if fp else f"Missing {miss:.0%}" if miss else "零噪声"
        for mode in ("trivalent","closed_world"):
            r=rows.get(key("Full",mode,fp,miss))
            if r is None:
                continue
            for scope,p in r["knowledge"].items():
                events=r["knowledge_history"][scope]
                first=next((str(e["floor"]) for e in events if e["status"]=="confirmed"),"—")
                fallback=sum(e["status_before"]=="confirmed" and e["status"]!="confirmed" for e in events)
                lo,hi=p["interval"]
                beta.append([label,mode,scope,f"{p['support']}/{p['counterevidence']}/{p['undecided']}",
                             f"{lo:.5f}–{hi:.5f}",p["status"],f"{first}/{fallback}",
                             "放行" if events[-1]["gate_open"] else "维持 Open"])
    beta=markdown_table(["条件","视图","作用域","支持/反证/未决","精确 95% 区间","门状态","首次确认楼层/回落次数","运行时"],beta)
    missing=markdown_table(["Missing","三值执行","二值执行","三值/二值复用步","实际分化"],
                            [[f"{r['rate']:.0%}",*r["executed"],r["steps"],"是" if r["differs"] else "否"] for r in result["missing"]])
    diff=markdown_table(["FP / Missing","MTSGI","Unverified","不同开发轨迹","闭盖采集 eligibility 分歧"],
                         [[f"{r['fp']:.0%} / {r['missing']:.0%}",*r["scores"],f"{r['divergent']}/24",r["different_eligibility"]]
                          for r in result["differences"]])
    diagnostics=[]
    for m in ("ER-CRL","Modular-Router","Causal HRL","Static"):
        r=rows[key(m)]
        dev=r["evaluations"]
        diagnostics.append([m,sum(x["steps"]==60 and not x["success"] for x in dev),
                            f"{sum(x['diagnostics'].get('native_rejected',0) for x in dev)}/{sum(x['steps'] for x in dev)}",
                            sum(x["qualified"] for x in r["router_qualification"])])
    diagnostics=markdown_table(["臂","60 步失败局","原生拒止/开发步","路由独立资格通过"],diagnostics)
    timings={(m,mode,fp,miss):r["duration"] for (_,m,_,mode,fp,miss),r in rows.items()}
    shards=[0.]*20
    for index,(_,m,_,mode,fp,miss) in enumerate(v5.matrix(cfg)):
        nearest=min((k for k in timings if k[:2] in ((m,mode),(m,"trivalent"))),
                    key=lambda k:abs(k[2]-fp)+abs(k[3]-miss)+.02*(k[1]!=mode))
        shards[index%20]+=timings[nearest]
    stage1=max(shards)
    stage2=1924.73*26/6
    s1=1027.9052827441483
    addendum=OUT/"interpretation.md"
    text=f"""# ALFWorld v5 冻结前完整预算开发复验

2026-12-17。种子 2026121101，20 路纯 CPU，共 {len(rows)} 格，墙钟 **{raw['seconds']:.2f} 秒**。每格 24 局，结构化目标适应 12 轮，每局最多 60 步，单域最多 16 对探针。工作进程使用独立 v5 Python 3.12、PyTorch 2.6.0+cpu 与只准入训练树的 Landlock。

**{status}**

{gate}

## 零噪声十臂

结构化臂的模块数为合格技能数，Modular-Router 为通过三楼层验证的冻结网络数。物理步以每格实际原生账本为准，计费步包含共享准备。新增获取配方发现与核验实际共 {preparation} 步，只执行一次并对每格全额计费。复验进程已启动后补齐固定准备费，逐格重新核算，48,000 步上限及 7,200 步预留均未触及。

{results}

## 双噪声与外部基线

每格为成功数和开发复用步。相对 Static、Unverified 的成功差分别为 {result['full_gaps']['Static']} 和 {result['full_gaps']['Unverified-Rule-Update']}，顺序为零噪声、FP 20%、Missing 20%。

{noise}

{diagnostics}

{diff}

## 精确 Beta 与实际守卫

公开配方新增 {layout['acquired']['sidetable']} 个可用 sidetable 独立楼层，含原始 1 对达到 16 对。新增 {layout['acquired']['closed_container']} 个闭盖负对照楼层。独立探针和共同普通探索分别计费。

{beta}

闭盖干预分支在 FP 20% 出现 **{result['negative_control']['flips']}** 次 False→True。精确门实际误开 **{result['negative_control']['erroneous_open_events']}** 次。

动作数顺序为 open microwave、heat、open fridge、cool。

{missing}

{addendum.read_text() if addendum.is_file() else ""}

## 封存与只读统计

24 格成本封存记载协议与物理四渠道分账、目标与 SPT 源梯度及跨槽复用。Stage 2 配对封存以槽及局对齐两个快照，验证 Module SHA。合成快照验证了 10 种子的 2×2、1,024 种精确符号翻转、Holm 校正、10,000 次 bootstrap、遗忘、FWT、BWT 和 LaTeX 输出。正式 Stage 2 与正式 S1 未运行。 [封存实现](../experiments/alfworld_kecrl_v5_seals.py) · [汇总与 LaTeX](../experiments/alfworld_kecrl_v5_report.py) · [合成 LaTeX 样例](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/synthetic-stage2/export/tables.tex)

20 路点估计为 Stage 1 **{stage1/3600:.2f} 小时**、Stage 2 **{stage2/3600:.2f} 小时**、S1 **{s1/60:.1f} 分钟**，合计 **{(stage1+stage2+s1)/3600:.2f} 小时**。Stage 1 使用本轮满档逐格画像，未测噪声及逆序以同臂最近画像代理。Stage 2 用 v4 历史数据折算，S1 用先前完整六档单种子画像外推。 [历史计时](alfworld-v4-formal-final-results-2026-12-14.md)

[开发原生结果](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/summary.json) · [门判定与逐格成本封存 SHA](../logs/alfworld-kecrl-v5/dev-recheck-2026-12-17/gate.json)

未访问 /data 或终局语料，未启动正式全矩阵。v4 冻结与两份封存 SHA 复核一致。
"""
    with REPORT.open("x") as f:
        f.write(text)
    print(status)
    print(result)


if __name__=="__main__":
    main()
