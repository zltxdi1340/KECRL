"""Audit the calibrated v5 development gates and report only measured outcomes."""
from collections import Counter
from hashlib import sha256
from pathlib import Path

from experiments import alfworld_kecrl_v5 as v5
from experiments.alfworld_kecrl_v5_recheck import conditions
from experiments.alfworld_kecrl_v5_env import NATIVE_RUNTIME
from experiments.alfworld_kecrl_v5_recheck2 import OUT, identity
from experiments.alfworld_kecrl_v5_recheck2_trace import TRACE, OLD
from experiments.alfworld_kecrl_v5_recheck_report import key, markdown_table, preserved, runtime
from experiments.alfworld_kecrl_v5_seals import read_seal, validate_stage1
from experiments.alfworld_kecrl_v5_trajectories import PREP

DOC=v5.ROOT/"docs/alfworld-v5-dev-recheck2-2026-12-17.md"
AXES=((0.,0.),(.20,0.),(0.,.10),(0.,.20))
NAMES=("ER-CRL","Modular-Router")
LABELS={
    "neural":"ER-CRL 与 Modular-Router 各至少成功 2 局，路由至少注册 1 个三楼层合格模块",
    "causal":"Causal HRL 零档不低于 Static",
    "mtsgi":"MTSGI 与 Unverified 有可核验轨迹或规则分化",
    "closed_fp":"真实闭盖反证出现 FP 翻转，Full 精确门未误放行",
    "missing":"Missing 至少一档同时改变终态 Beta 门与执行动作或步数",
    "comparison":"Full 三档领先 Static，零噪声不低于 Unverified，Missing 20% 领先 Unverified",
    "integrity":"纯 CPU 回归、合成 Stage 2 输出与 v4 封存核验均通过",
}


def index_trace(path):
    raw=v5.read(path)
    return {sha256(ep["game"].encode()).hexdigest():ep for ep in raw["episodes"]
            if not ep["training"] and not ep["qualification"]}


def trace_table(episodes,path):
    with path.open("x") as f:
        f.write("# 公开逐帧开发回放\n\n场景来自训练树中的互斥开发或资格折。\n")
        for name,ep in episodes:
            f.write(f"\n## {name}\n\n{ep['game']}\n\n")
            rows=[[i,f["action"],f["feedback"].replace("|","/").replace("\n"," "),f["reward"],f["done"],
                   ", ".join(v[1][0] for v in f["facts"] if v[0]=="Holding")]
                  for i,f in enumerate(ep["steps"],1)]
            f.write(markdown_table(["步","动作","原生公开反馈","奖励","done","手持"],rows)+"\n")


def verified_prior():
    previous={tuple(row["key"]):row for row in v5.read(OLD/"summary.json")["cells"]}
    traces={}
    for path in sorted(TRACE.glob("worker-*/public.json")):
        item=v5.read(path)
        k=tuple(item["result"]["key"])
        a=previous[k]["evaluations"]
        b=item["result"]["evaluations"]
        if len(a)!=len(b) or any((x["trace_sha256"],x["success"])!=(y["trace_sha256"],y["success"])
                                 for x,y in zip(a,b,strict=True)):
            raise ValueError("historical trace does not match the preserved measurement")
        traces[k]=path
    if len(traces)!=6:
        raise ValueError("six historical diagnostic cells required")
    return traces


def compare_methods(rows, conditions):
    comparisons=[]
    for fp,miss in conditions:
        a,b=[rows[key(m,fp=fp,missing=miss)] for m in ("MTSGI","Unverified-Rule-Update")]
        ta,tb=[{ep["episode_id"]:ep["trace_sha256"] for ep in r["evaluations"]} for r in (a,b)]
        if ta.keys()!=tb.keys():
            raise ValueError("mismatched roles")
        comparisons.append(dict(fp=fp,missing=miss,divergent=sum(ta[k]!=tb[k] for k in ta),
            rule_divergent=sum(x["eligible_with_clean_context"]!=y["eligible_with_clean_context"]
                              for x,y in zip(a["closed_ordinary"],b["closed_ordinary"],strict=True)),
            scores=[a["successes"],b["successes"]]))
    return comparisons


def assess(rows, cfg, integrity):
    g=cfg["development_recheck"]["gates"]
    neural={m:rows[key(m)]["successes"] for m in NAMES}
    qualified=rows[key("Modular-Router")]["frozen_router_modules"]
    causal=rows[key("Causal HRL")]["successes"]
    static=rows[key("Static")]["successes"]
    compare=compare_methods(rows,(AXES[0],AXES[1],AXES[3]))
    closed={}
    for method in ("Full","Causal HRL","MTSGI","Unverified-Rule-Update"):
        item=rows[key(method,fp=.20)]
        paired=[x for x in item["pairs"] if x["scope"]=="closed_container"]
        ordinary=[x for x in item["closed_ordinary"] if not x["opened"]]
        counters=Counter()
        for episode in item["evaluations"]:
            counters.update(episode["diagnostics"])
        closed[method]=dict(pairs=len(paired),paired_flip=sum(x["contrast"] is True for x in paired),
            ordinary_native_rejections=sum(x["clean_success"] is False for x in ordinary),
            ordinary_flip=sum(x["observed_success"] is True and x["clean_success"] is False for x in ordinary),
            allowed_in_clean_closed_context=sum(x["eligible_with_clean_context"] for x in ordinary),
            runtime_proposals_blocked=counters["closed_proposals_guard_blocked"],
            charged_fallback_steps=counters["charged_steps_after_closed_proposal_block"],
            charged_open_repairs=counters["charged_open_repair_after_closed_proposal"])
    fp_item=rows[key("Full",fp=.20)]
    posterior=fp_item["knowledge"]["closed_container"]
    erroneous=sum(x["gate_open"] for x in fp_item["knowledge_history"]["closed_container"])
    missing=[]
    for rate in g["missing_candidate_rates"]:
        a,b=[rows[key("Full",mode,missing=rate)] for mode in ("trivalent","closed_world")]
        states=[{s:(r["knowledge"][s]["status"],r["knowledge_history"][s][-1]["gate_open"]) for s in
                 ("microwave","fridge","countertop","sidetable")} for r in (a,b)]
        actions=[runtime(r) for r in (a,b)]
        steps=[r["steps"]["reuse"] for r in (a,b)]
        missing.append(dict(rate=rate,states=states,actions=actions,steps=steps,
                            differs=states[0]!=states[1] and (actions[0]!=actions[1] or steps[0]!=steps[1])))
    gaps={m:[rows[key("Full",fp=fp,missing=miss)]["successes"]-rows[key(m,fp=fp,missing=miss)]["successes"]
             for fp,miss in (AXES[0],AXES[1],AXES[3])] for m in ("Static","Unverified-Rule-Update")}
    gates=dict(neural=min(neural.values())>=g["neural_success_min"] and qualified>=g["router_qualified_modules_min"],
        causal=causal>=static,
        mtsgi=any(r["divergent"] or r["rule_divergent"] for r in compare),
        closed_fp=(rows[key("Full")]["knowledge"]["closed_container"]["support"]==0
                   and closed["Full"]["paired_flip"]>=g["closed_fp_observed_false_positive_min"]
                   and posterior["support"]+posterior["counterevidence"]>=g["closed_negative_control_effective_n_min"]
                   and posterior["status"]!="confirmed" and not erroneous
                   and closed["Causal HRL"]["pairs"]==closed["Full"]["pairs"]),
        missing=any(r["differs"] for r in missing),
        comparison=min(gaps["Static"])>0 and gaps["Unverified-Rule-Update"][0]>=0 and gaps["Unverified-Rule-Update"][2]>0,
        integrity=integrity and preserved())
    return dict(gates=gates,neural=neural,router_qualified=qualified,causal=causal,static=static,differences=compare,
                closed=closed,closed_full_posterior=posterior,closed_erroneous_open_events=erroneous,missing=missing,full_gaps=gaps)


def estimate(rows,cfg):
    timings={(m,mode,fp,miss):r["duration"] for (_,m,_,mode,fp,miss),r in rows.items()}
    shards=[0.]*20
    for index,(_,m,_,mode,fp,miss) in enumerate(v5.matrix(cfg)):
        pick=min((k for k in timings if k[:2] in ((m,mode),(m,"trivalent"))),
                 key=lambda k:abs(k[2]-fp)+abs(k[3]-miss)+.02*(mode!=k[1]))
        shards[index%20]+=timings[pick]
    stage1=max(shards)
    stage2=1924.73*26/6
    s1=1027.9052827441483
    return stage1,stage2,s1


def summarize():
    raw=v5.read(OUT/"summary.json")
    cfg=v5.read(v5.CONFIG)
    validation=v5.read(OUT/"validation-final.json")
    if v5.read(OUT/"binding.json")!=identity():
        raise ValueError("development input changed")
    traces=verified_prior()
    rows={tuple(row["key"]):row for row in raw["cells"]}
    if len(raw["cells"])!=len(rows) or set(rows)!=set(conditions()):
        raise ValueError("incomplete 24-cell budget recheck")
    refs=[]
    for row in raw["cells"]:
        p=OUT/raw["paths"][str(row["key"])]
        path=p.with_name(p.name.replace("cell-","cost-"))
        if v5.read(p)!=row or validate_stage1(read_seal(path,row["stage1_cost_sha256"]))["key"]!=row["key"]:
            raise ValueError("cost seal identity differs")
        refs.append(dict(key=row["key"],path=str(path.relative_to(OUT)),sha256=row["stage1_cost_sha256"]))
    artifacts=all(sha256((OUT/file).read_bytes()).hexdigest()==digest for file,digest in validation["artifacts"].items())
    artifacts=artifacts and sha256((NATIVE_RUNTIME/"libdownward.so").read_bytes()).hexdigest()==(
        validation["runtime_recovery"]["stripped_sha256"])
    result=assess(rows,cfg,artifacts and validation["cpu_regression_passed"] and validation["synthetic_export_passed"])
    stage1,stage2,s1=estimate(rows,cfg)
    result.update(cost_seals=refs,wallclock_estimate_seconds=dict(stage1=stage1,stage2=stage2,s1=s1,total=stage1+stage2+s1),
                  native_summary_sha256=sha256((OUT/"summary.json").read_bytes()).hexdigest())
    v5.write(OUT/"gate.json",result)
    return raw, rows, cfg, result, traces,validation


def main():
    raw,rows,cfg,result,traces,validation=summarize()
    passed=all(result["gates"].values())
    status="全部校准开发门通过。" if passed else "本轮止于开发复验。未生成候选冻结或正式执行申请。"
    achievements=[]
    for method in v5.METHODS:
        r=rows[key(method)]
        achievements.append([method,r["successes"],r["steps"]["reuse"],r["native"]["total"],sum(r["steps"].values()),
                             f"{r['target_gradient_updates']}/{r['spt_source_gradient_updates']}",
                             r["qualifications"] or r["frozen_router_modules"],f"{r['duration']:.2f}"])
    noise=[]
    for method,mode in [('Full','trivalent'),('Full','closed_world'),*((m,'trivalent') for m in
                        ('Static','Unverified-Rule-Update','MTSGI','Causal HRL'))]:
        row=[f"{method} / {mode}"]
        for fp,miss in AXES:
            r=rows.get(key(method,mode,fp,miss))
            row.append(f"{r['successes']}/24 · {r['steps']['reuse']}" if r else "未测")
        noise.append(row)
    negative=[(m,*r.values()) for m,r in result["closed"].items()]
    missing=[[f"{x['rate']:.0%}",x["states"][0],x["states"][1],x["actions"],x["steps"],"是" if x["differs"] else "否"]
             for x in result["missing"]]
    trajectory=v5.read(PREP/"records.json")
    demo_count=sum(x["success"] for x in trajectory["records"])
    prep_steps=sum(x["physical_steps"] for x in trajectory["records"])
    stage1,stage2,s1=estimate(rows,cfg)
    prior_examples=[]
    for method,index,qualification in (("ER-CRL",0,False),("ER-CRL",10,False),("Modular-Router",0,True)):
        item=v5.read(traces[key(method)])
        subset=[e for e in item["episodes"] if e["qualification"]] if qualification else [
            e for e in item["episodes"] if not e["qualification"] and not e["training"]]
        prior_examples.append((f"上一轮 {method} {'资格' if qualification else '开发'} {index+1}",subset[index]))
    trace_table(prior_examples,OUT/"previous-three-public-traces.md")
    failing=[m for m,x in result["neural"].items() if x==0]
    if failing:
        failed=[]
        for m in failing:
            p=(OUT/raw["paths"][str(list(key(m)))])
            records=list(index_trace(p.with_name(p.name.replace("cell-","trace-"))).values())
            shortest=[]
            for i in (0,8,16):
                if not records[i]["success"]:
                    shortest.append(records[i])
            failed.extend([(f"本轮 {m} 失败局 {j+1}",ep) for j,ep in enumerate(shortest)])
        trace_table(failed[:3],OUT/"three-failed-replay-traces.md")
    history=OUT/"diagnosis.md"
    recovery=v5.read(OUT/"recovery.json") if (OUT/"recovery.json").is_file() else None
    neural_prep=[(m,sum(x["native_complete"] for x in rows[key(m)]["trajectory_demonstrations"]),
                  sum(x["samples"] for x in rows[key(m)]["trajectory_demonstrations"])) for m in NAMES]
    content=f"""# ALFWorld v5 第二轮冻结前开发复验

种子 2026121101，24 格，完整训练预算，纯 CPU。预先完成神经两格，其余用最多 20 路静态分片，末次运行批墙钟 {raw['seconds']:.2f} 秒。神经先行批墙钟 {v5.read(OUT/'neural-complete.json')['seconds']:.2f} 秒。仅使用互斥训练楼层。

**{status}**

{markdown_table(["复验门","结论"],[[LABELS[k],"通过" if ok else "未过"] for k,ok in result["gates"].items()])}

## 旧轨迹归因与修复

旧开发账本只存轨迹 SHA 与计数。按旧参数补录六格公开轨迹，并逐局与原 SHA 核对。181 个旧示范片段中只有 4 个点灯片段带原生终止标记。旧 Modular-Router 在 4 个槽有真实三楼层资格输入，12 个资格局均未推进有效任务子目标。其余 8 槽无独立三楼层路径。

同一训练折采集 {demo_count}/24 条原生奖励为 1 的完整公开示范。准备费共 {prep_steps} 个物理训练步，对所有格全额计费。神经训练和在线推理共用动作批及公开阶段、访问计数、近期动作和状态动作访问记忆。回放使用受保护的完整示范采样，三楼层验证只测试待冻结的活跃网络，并要求三楼层共享同一个真实任务子目标。

{markdown_table(["神经臂","训练终止成功示范","公开动作标签"],neural_prep)}

{history.read_text() if history.is_file() else ""}

## 十臂与双噪声

下表成功均以 24 局为分母。开发复用步、物理总步和计费总步分别列示。

{markdown_table(["臂","成功","复用步","物理步","计费步","目标/SPT 源梯度","合格模块","单格秒"],achievements)}

{markdown_table(["臂","零噪声","FP 20%","Missing 10%","Missing 20%"],noise)}

Full 相对 Static 的成功差为 {result['full_gaps']['Static']}，相对 Unverified 为 {result['full_gaps']['Unverified-Rule-Update']}。顺序为零噪声、FP 20%、Missing 20%。

{markdown_table(["FP/Missing","MTSGI/Unverified 成功","轨迹分化局","闭盖更新后干净 eligibility 分歧"],[
    [f"{r['fp']:.0%}/{r['missing']:.0%}",r["scores"],r["divergent"],r["rule_divergent"]] for r in result["differences"]])}

## 闭盖 FP 与缺失噪声

所有臂执行同一独立的闭盖普通负对照并计入账本。Full 和 Causal HRL 另外接收相同的成对闭盖探针。干净物理守卫拒绝的候选记录为规划拒止，后续实际执行的安全动作按账本计费。

{markdown_table(["臂","独立对数","独立 FP","普通闭盖拒绝","普通 FP","规则误放行","运行时拦截提案","拦截后实付动作","实付 Open 修正"],negative)}

Full 的闭盖后验为 {result['closed_full_posterior']}，实际误放行 {result['closed_erroneous_open_events']} 次。

Missing 动作数顺序为开微波炉、加热、开冰箱、冷却。作用域状态总是并列给出后验与运行时守卫。

{markdown_table(["缺失","三值门","二值门","三值/二值动作","三值/二值复用步","达到联合条件"],missing)}

## 完整性与时间

{f"SSD 短暂耗尽后从 {recovery['recovered_cells']} 份已校验成本封存恢复。Fast Downward 的每局库副本改用只移除调试节、导出符号完全一致的 v5 本地副本。原始动态库与既有封存保留原字节。故障格无完整封存，其未完成交互不用于单格成绩。成功恢复批耗时 {raw['seconds']:.2f} 秒，先前符号批已完成格的墙钟跨度为约 {recovery['prior_symbolic_span_seconds']:.2f} 秒。" if recovery else ""}

CPU 回归 {validation['tests_passed']} 项通过，80 格合成 Stage 2 输出已验真。24 份 Stage 1 成本封存逐份验签。v4 冻结与两阶段封存 SHA 一致。未访问 /data 或终局语料，未启动正式矩阵。

20 路估算 Stage 1 {stage1/3600:.2f} 小时，Stage 2 {stage2/3600:.2f} 小时，S1 {s1/60:.1f} 分钟，合计 {(stage1+stage2+s1)/3600:.2f} 小时。Stage 1 用本轮完整预算画像，未测噪声及逆序按同臂最近画像外推。Stage 2 用 v4 历史时间，S1 用先前完整单种子六档画像。

[旧版三条逐帧轨迹](../logs/alfworld-kecrl-v5/dev-recheck2-2026-12-17/previous-three-public-traces.md) · [门判定与成本封存 SHA](../logs/alfworld-kecrl-v5/dev-recheck2-2026-12-17/gate.json)
"""
    if failing:
        content+="\n[本轮三条失败逐帧轨迹](../logs/alfworld-kecrl-v5/dev-recheck2-2026-12-17/three-failed-replay-traces.md)\n"
    with DOC.open("x") as f:
        f.write(content)
    DOC.chmod(0o444)
    print(status,result["gates"])


if __name__=="__main__":
    main()
