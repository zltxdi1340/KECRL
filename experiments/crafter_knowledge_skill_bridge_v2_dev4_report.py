"""Write the dev4 handoff only after complete independent CPU audit."""
from hashlib import sha256
from pathlib import Path
import json
import os
import sys

from experiments.crafter_knowledge_skill_bridge_v2_dev4_recovery_v2 import (
    v1, p, CPU, BASE_CAPS,
)
from experiments.crafter_knowledge_skill_bridge_v2_dev4_cpu_native_recovery_v4 import LOG, BINDING, FIRST_KEYS, retained_paths, attempt_paths


def read(path,sha=None):
    path=v1.safe_path(path)
    data=path.read_bytes()
    p.require(sha is None or sha256(data).hexdigest()==sha,'report SHA mismatch')
    return json.loads(data)


def ref(ref):
    p.require(not Path(ref['path']).is_absolute() and '..' not in Path(ref['path']).parts,'SSD ref')
    return read(p.ROOT/ref['path'],ref['sha256'])


def link(path):
    relative=path.relative_to(p.ROOT)
    return f'[{path.name}](../{relative})'


def report():
    p.require(os.environ.get('CUDA_VISIBLE_DEVICES')=='','CPU report only')
    completion=read(LOG/'completion.json')
    audit,seal=ref(completion['audit']),ref(completion['seal'])
    syn=read(CPU/'completion.json')
    synthetic_audit=ref(syn['audit'])
    synthetic_cost={}
    for unit_pin in ref(synthetic_audit['seal'])['units']:
        for row in ref(unit_pin)['costs']:
            kind=row['kind']
            synthetic_cost[kind]=synthetic_cost.get(kind,0)+row['count']
    p.require(audit['units']==16 and audit['episodes']==384 and len(seal['units'])==16
              and completion['audit_process']['exit_code']==0
              and audit['gate']==completion['gate']
              and audit['seal_sha256']==completion['seal']['sha256']
              and seal['cost']==audit['cost']==completion['cost'],'sealed independent matrix')
    launch_times = [read((retained_paths if r['key'] in FIRST_KEYS else attempt_paths)(r['key'])[2]
                         /'worker-exit.json')['seconds'] for r in seal['units']]
    gate=audit['gate']
    rows=gate['per_unit']
    s=['# Crafter 桥接 v2 · dev4 原生开发结果','',
       f"原生 16 单元和 384 局已封存并通过独立 CPU 完整性重放。**dev4 科学开发门{'通过' if gate['passed'] else '未通过'}。** "
       '全量矩阵使用四条单线程 FP32 CPU 根流，CUDA 全隐藏。这四根均为开发根，正式 12 根及托管载荷继续隔离，未开始正式执行。','',
       'D 与 C 使用相同的知识、支持数据规则、48 次全批量 Adam 冷启（0.018）和任务时钟。D 唯一的实验干预是补木槽先独立资格认证冻结的旧木模块；扩域失败后只从本槽支持样本训练再验证，资格轨迹不进入训练。'
       '补木差异可能通过后续实际交接传播。四臂共用冻结的开发场景与公开当前观测；木模块支持期增加近树且已朝向的动作标签，资格与终局布局不变。','',
       '| 开发根/臂 | 见证 /12 | 跨材质 /12 | 总胜 /24 | 物理步 | 总更新 | 实际复用 /24 | 复用成功 | 回退次数 | 保持前、后 /8 |',
       '| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |']
    for key,row in sorted(rows.items()):
        strata=row['strata']
        before,after=(row['retention'][phase] for phase in ('before','after'))
        s.append(f"| {key} | {strata[p.STRATA[0]]} | {strata[p.STRATA[1]]} | {row['wins']} | {row['physical_steps']:,} | "
                 f"{row['optimizer_updates']} | {row['freezes_without_update']} | {row['frozen_call_successes']} | "
                 f"{row['fallback']} | {before[0]}/{before[1]}, {after[0]}/{after[1]} |")
    s.extend(['','| 臂 | 见证 /48 | 跨材质 /48 | 合计 /96 | 梯度更新总数 | 平均每根更新 |',
              '| --- | ---: | ---: | ---: | ---: | ---: |'])
    for arm in p.ARMS:
        counts=gate['counts'][arm]
        s.append(f"| {arm} | {counts[p.STRATA[0]]} | {counts[p.STRATA[1]]} | {gate['totals'][arm]} | "
                 f"{gate['all_updates'][arm]} | {gate['all_updates'][arm]/4:.1f} |")
    s.extend(['', '按开发根配对，以 96 局为每臂分母：'])
    for label,diffs in gate['paired'].items():
        s.append(f"- **{label}：{sum(diffs):+d}/96**；逐根 {diffs}。")
    roots=gate['reuse_and_saved_roots']
    s.extend(['',f'实际执行零更新复用且省去 48 次训练的根：{len(roots)}/4（{roots}）。'
              '−2/96 是预先规定的开发准入差值，不是基于置信区间的正式非劣效结论。','',
              '| 准入项 | 判定 |','| --- | --- |'])
    translations=dict(independent_integrity='独立完整性和接手覆盖',six_slots='四根六槽资格',
        layer_floor='C/D 两层均 ≥39/48',knowledge_gain='C−B ≥ +24/96',
        reuse_noninferiority_margin_met='D−C ≥ −2/96',reused_and_saved_at_least_3_roots='至少三根实际跨 SPI 复用且省 48 次更新',
        fewer_updates='D 平均更新低于 C',retention_100='B/C/D 旧木技能前后 100%')
    s.extend(f"| {translations[key]} | {'通过' if okay else '未通过'} |" for key,okay in gate['checks'].items())
    s.extend(['','| 根/臂 | wood_open | wood_second | forge_wood | stone_far | wood_refill | forge_stone |',
              '| --- | --- | --- | --- | --- | --- | --- |'])
    for key,detail in sorted(gate['slots'].items()):
        if key.endswith('/A'):
            continue
        values=[f"{detail[x]['successes']}/{detail[x]['valid']} ({detail[x]['status']})" if detail[x] else '未生成'
                for x in p.SLOTS]
        s.append(f"| {key} | "+' | '.join(values)+' |')
    s.extend(['','扩域首次资格与回退：'])
    for key,row in sorted(rows.items()):
        if not key.endswith('/D'):
            continue
        q=row['reuse_probe']
        counter={x['kind']:x['count'] for x in row['reuse_probe_cost']}
        s.append(f"- {key}：首次扩域 " + (f"{q['successes']}/{q['valid']}，Wilson 下界 {q['wilson_lower']:.4f}" if
            q and q['wilson_lower'] is not None else '无有效 Wilson 下界')+
            f"；首次资格 {counter.get('trial',0)} 局、{counter.get('step',0)} 步；回退训练 {row['fallback']} 次。")
    s.extend(['','终局失败原因（来自冻结回执）：'])
    s.extend(f"- {key}：{row['reasons']}" for key,row in sorted(rows.items()) if 'A'!=key[-1] and row['wins']<24)
    s.extend(['','| 成本口径 | 试验 | 梯度更新 | 环境步 |','| --- | ---: | ---: | ---: |'])
    cost=seal['cost']
    def costrow(label,d):
        return f"| {label} | {d['trial']:,} | {d['total_updates']:,} | {d['step']:,} |"
    success={k:sum(x['counts'][k] for x in seal['units']) for k in BASE_CAPS}
    s.extend([costrow('本轮 16 封存单元',success),costrow('首轮 A 中断尝试',cost['first_attempt']),
              costrow('dev4 累计上界（含所有中断）',cost['upper']),costrow('dev4 累计预留上限',cost['caps']),
              '| dev3 原生旧账（单列） | 5,283 | 4,288 | 31,356 |',
              '| dev2 + recovery01 原生旧账上界（单列） | 5,680 | 4,672 | 35,738 |'])
    s.extend(['',f"首轮 GPU0 的 A 因漏导入中断，全部已开始操作均完成留证；修订绑定原样引用并计费，原结果未纳入 CPU 四臂对照。GPU0 复检仅余 2,342 MiB，第二份 GPU 绑定没有启动。CPU 首轮监督器在读到四份完整回执后误查 GPU 字段；版本化恢复保留并独立核验这四单元，只执行其余十二单元。"
              f"16 个单元的进程耗时相加 {sum(launch_times):.2f} 秒（四根并行，不是总墙钟）。独立 CPU 审计用时 {completion['audit_process']['seconds']:.2f} 秒，0 新增原生构造、物理步和更新。"
              f"正式载荷读取与哈希均为 0。全量纯 CPU 合成演练胜数为 {synthetic_audit['gate']['totals']}，"
              f"耗时 {syn['seconds']:.2f} 秒，{synthetic_cost['trial']:,} 虚拟试验、"
              f"{synthetic_cost.get('update',0)+synthetic_cost.get('prior_update',0):,} CPU 更新、"
              f"{synthetic_cost['step']:,} 虚拟步，不与原生账相加。",'',
              '| 索引 | SHA256 |','| --- | --- |'])
    refs=[v1.safe_pin(BINDING),v1.safe_pin(LOG/'completion.json'),completion['seal'],completion['audit'],
          syn['audit'],v1.safe_pin(v1.LOG/'attempt-000001-interruption.json'),v1.safe_pin(v1.REGRESSION)]
    s.extend(f"| {link(p.ROOT/x['path'])} | `{x['sha256']}` |" for x in refs)
    s.extend(['',('开发结果满足申请门槛；正式 12 根需中央另签绑定，同时完成知识视图验签。' if gate['passed']
                 else '当前不申请启动正式 12 根；保留失败证据和原门槛，待中央复核。'),''])
    path=p.ROOT/'docs/crafter-knowledge-skill-bridge-v2-dev4-results-2026-12-16.md'
    with path.open('x') as handle:
        handle.write('\n'.join(s))
        handle.flush()
        os.fsync(handle.fileno())
    print(v1.safe_pin(path))


if __name__=='__main__':
    sys.addaudithook(v1.block_old_disk)
    report()
