"""Paired LIBERO summaries from SHA-bound JSON metadata only."""
from __future__ import annotations

import argparse
from collections import defaultdict
import hashlib
import json
from math import comb
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
INDEX = ROOT / 'docs/evidence/libero-v3-formal-archive-index-2026-12-06.json'
INDEX_SHA = '4786a6a87f62135f9774d30d2105b7274792c903dd2b5b40aaa465da8104f439'
OUT = ROOT / 'results/libero-v3-final-statistics-20261206/summary.json'
REPORT = ROOT / 'docs/libero-v3-final-statistical-summary-2026-12-06.md'
A = 'A_original'
C = 'C_pooled_bc_context_free'
R = 'R_adam_reptile_context_free'
W = 'W_warm_adam_reptile_context_free'
M = 'C_matched_pooled_bc_context_free'
ARMS = {A:'A', C:'C′', R:'R', W:'W', M:'C′-Matched'}
BOOTSTRAPS = 10000
RNG_SEED = 20261206
STAGES = {'source': ((0, 1), (2026120301, 2026120302, 2026120303), range(20), (A, C, R, W)),
          'validation': ((2, 6), (2026120401, 2026120402, 2026120403), range(20), (A, C, R, W)),
          'held_out': ((5, 8, 9), (2026120401, 2026120402, 2026120403), range(20, 40), (A, C, R))}


def require(condition, detail):
    if not condition:
        raise ValueError(detail)


class Metadata:
    def __init__(self, root=ROOT):
        self.root = root
        self.inputs = {}

    def load(self, ref, *, lines=False):
        path = (self.root / ref['path']).resolve()
        allowed = ('.jsonl',) if lines else ('.json',)
        require(path.is_relative_to(self.root) and path.suffix in allowed, 'local JSON metadata only')
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        require(digest == ref['sha256'], f'metadata SHA differs: {path.name}')
        self.inputs[str(path.relative_to(self.root))] = digest
        if lines:
            require(raw.endswith(b'\n'), 'incomplete JSONL ledger')
            return [json.loads(line) for line in raw.splitlines()]
        return json.loads(raw)


def pair_key(row):
    return tuple(row[k] for k in ('probe_task', 'seed', 'initial_state_index'))


def matrix(rows, expected_keys, arms):
    cells = defaultdict(dict)
    for row in rows:
        key = pair_key(row)
        arm = row['arm']
        require(all(type(k) is int for k in key) and key in expected_keys and arm in arms
                and arm not in cells[key], 'missing, duplicate or unadmitted pair')
        require(row['episode_id'] == f'{key[0]}-{key[1]}-{arm}-{key[2]:02d}'
                and type(row['success']) is bool and type(row['terminal_step']) is int
                and 1 <= row['terminal_step'] <= 300 and row['reset_zero_steps'] == 5
                and (row['success'] or row['terminal_step'] == 300), 'invalid episode metadata')
        cells[key][arm] = row
    require(set(cells) == expected_keys and all(set(cell) == set(arms) for cell in cells.values()),
            'incomplete exact paired matrix')
    for cell in cells.values():
        require(all(row['reset'] == cell[arms[0]]['reset'] for row in cell.values()), 'paired reset differs')
    return dict(cells)


def standard_cells(metadata):
    index = metadata.load(dict(path=str(INDEX), sha256=INDEX_SHA))
    cells = {}
    for stage, (tasks, seeds, indices, arms) in STAGES.items():
        pins = index['stages'][stage]['artifact_pins']
        completion = metadata.load(pins['evaluation_completion'])
        audit_ref = pins['evaluation_independent_audit']
        expected_audit = (metadata.root / audit_ref['path']).resolve()
        require(Path(completion['audit']['path']) == expected_audit
                and completion['audit']['sha256'] == audit_ref['sha256'], 'completion/audit lineage differs')
        audit = metadata.load(audit_ref)
        require(audit['status'].startswith('passed_independent_')
                and completion['decision'] == audit['decision'], 'independent outcome mismatch')
        archive = metadata.load(audit['evaluation'] if stage == 'source' else audit['raw'])
        rows = archive['rows']
        if stage == 'held_out':
            recovery = metadata.load(audit['binding'])
            partial = metadata.load(recovery['partial_integrity'])
            old = metadata.load(partial['journal'], lines=True)
            require(len(old) == audit['historical_episodes'] == 405 and len(rows) == audit['recovered_episodes'] == 135
                    and recovery['historical_archives'] == [row['archive'] for row in old],
                    'held-out original/recovery lineage differs')
            rows = old + rows
        keys = {(task, seed, i) for task in tasks for seed in seeds for i in indices}
        require(len(rows) == audit['episodes'] == len(keys)*len(arms), 'wrong stage envelope')
        cells[stage] = matrix(rows, keys, arms)
        require({arm:sum(cell[arm]['success'] for cell in cells[stage].values()) for arm in arms}
                == audit['decision']['successes'], 'archive totals differ')
    return cells


def add_matched(metadata, matrices, path):
    path = path.resolve()
    if path.is_dir():
        path = path / 'evaluation.json'
    require(path.name in ('evaluation.json', 'independent-audit.json', 'completion.json'),
            'expected matched evaluation directory, JSON or audit receipt')
    require(path.is_relative_to(metadata.root / 'results'), 'matched outputs must be local results')
    receipt_path = path.with_name('completion.json')
    receipt = metadata.load(dict(path=str(receipt_path), sha256=hashlib.sha256(receipt_path.read_bytes()).hexdigest()))
    require(receipt['status'] == 'complete_independently_audited_cprime_matched_300'
            and Path(receipt['audit']['path']) == path.with_name('independent-audit.json'), 'matched independent receipt required')
    audit = metadata.load(receipt['audit'])
    require(audit['status'] == 'passed_independent_cprime_matched_eval' and audit['episodes'] == 300
            and Path(audit['raw']['path']) == path.with_name('evaluation.json'), 'matched independent audit required')
    rows = metadata.load(audit['raw'])['rows']
    keys = set(matrices['validation']) | set(matrices['held_out'])
    new = matrix(rows, keys, (M,))
    for stage in ('validation','held_out'):
        for key, cell in matrices[stage].items():
            row = new[key][M]
            require(cell[C]['reset'] == row['reset'], 'matched/original reset differs')
            cell[M] = row


def mcnemar(only_left, only_right):
    n = only_left + only_right
    return min(1.0, 2 * sum(comb(n,i) for i in range(min(only_left,only_right)+1)) / 2**n)


def bootstrap(differences, strata=None, *, repeats=BOOTSTRAPS, seed=RNG_SEED):
    values = np.asarray(differences, dtype=np.int8)
    require(values.size > 0 and repeats > 0, 'nonempty bootstrap')
    rng = np.random.default_rng(seed)
    if strata is None:
        groups = [values]
    else:
        require(len(strata) == len(values), 'stratum coverage')
        grouped = defaultdict(list)
        for value, key in zip(values, strata):
            grouped[key].append(value)
        groups = [np.asarray(group, dtype=np.int8) for group in grouped.values()]
    sums = np.zeros(repeats, dtype=np.int32)
    for group in groups:
        draw = rng.integers(0,len(group), size=(repeats,len(group)),dtype=np.int32)
        sums += group[draw].sum(axis=1)
    return np.percentile(sums/len(values), [2.5,97.5]).tolist()


def paired(cells, left, right):
    keys = sorted(cells)
    left_rows, right_rows = zip(*[(cells[key][left],cells[key][right]) for key in keys])
    outcomes = [(a['success'],b['success']) for a,b in zip(left_rows,right_rows)]
    differences = [int(a)-int(b) for a,b in outcomes]
    pairs = [(a['terminal_step'],b['terminal_step']) for a,b in zip(left_rows,right_rows) if a['success'] and b['success']]
    table = {name:outcomes.count(cell) for name,cell in
             zip(('both_pass','only_left','only_right','both_fail'), ((True,True),(True,False),(False,True),(False,False)))}
    by_task, by_seed = defaultdict(int), defaultdict(int)
    for (task,seed,_), diff in zip(keys,differences):
        by_task[task] += diff
        by_seed[seed] += diff
    efficiency = dict(n=len(pairs), left=None, right=None, paired_left_minus_right=None)
    if pairs:
        left_steps, right_steps = zip(*pairs)
        for label, steps in [('left',left_steps),('right',right_steps),
                             ('paired_left_minus_right',[a-b for a,b in pairs])]:
            efficiency[label] = dict(mean=mean(steps), median=median(steps))
    return dict(left=left,right=right,n=len(keys),**table,net=sum(differences),difference=mean(differences),
                ci95=bootstrap(differences), stratified_ci95=bootstrap(differences,[key[:2] for key in keys]),
                mcnemar_p=mcnemar(table['only_left'],table['only_right']), by_task=dict(by_task),by_seed=dict(by_seed),
                common_success_policy_steps=efficiency)


def arm_summaries(cells):
    result = {}
    for arm in next(iter(cells.values())):
        by_seed, by_task = defaultdict(list), defaultdict(list)
        for key, row in cells.items():
            by_seed[key[1]].append(row[arm]['success'])
            by_task[key[0]].append(row[arm]['success'])
        rates = {s:mean(y) for s,y in sorted(by_seed.items())}
        values = list(rates.values())
        result[arm] = dict(successes=sum(sum(y) for y in by_seed.values()),n=len(cells),
            seed_rates=rates, seed_mean=mean(values), seed_sd=stdev(values) if len(values)>1 else None,
            seed_range=[min(values),max(values)], tasks={t:dict(successes=sum(y),n=len(y)) for t,y in sorted(by_task.items())})
    return result


def summarize(matrices, inputs):
    scope = {**matrices, 'all_420':{k:v for c in matrices.values() for k,v in c.items()}}
    matched = M in next(iter(matrices['held_out'].values()))
    if matched:
        scope['validation_held_out_300'] = {**matrices['validation'],**matrices['held_out']}
    comparisons = {}
    for name, cells in scope.items():
        contrasts = [(R,A),(R,C)] if name != 'validation_held_out_300' else []
        if name in ('source','validation'):
            contrasts.append((W,C))
        if matched and name in ('validation','held_out','validation_held_out_300'):
            contrasts.extend([(R,M),(M,C)])
        comparisons[name] = [paired(cells,*contrast) for contrast in contrasts]
    return dict(bootstrap=dict(repeats=BOOTSTRAPS,seed=RNG_SEED,method='percentile pairs',
                               strata=['probe_task','seed']),
                unit=['probe_task','seed','initial_state_index'], inputs=dict(sorted(inputs.items())),
                arm_summaries={name:arm_summaries(cells) for name,cells in matrices.items()},
                comparisons=comparisons,original_validation_passed=False,post_hoc_compute_matched=matched)


def report(result):
    def pp(x):
        return f'{100*x:+.2f}'
    def ci(bounds):
        return f'[{pp(bounds[0])}, {pp(bounds[1])}]'
    lines = ['# LIBERO v3 配对统计总表（2026-12-06）','',
             '按任务、种子和初态逐条配对。两种区间均为 10,000 次配对 bootstrap 的 95% 百分位区间，固定随机种子 20261206。分层区间在每个任务与种子内等额重采样。McNemar 为双侧精确检验，p 值未作多重比较校正。区间与检验描述冻结矩阵内的配对差异，跨种子稳定性见分组表。原 validation 继续门未通过。','',
             '| 分区 | 对照 | 对数 | 双成／左成／右成／双败 | 净差（百分点） | 95% CI | 分层 95% CI | McNemar p |',
             '| --- | --- | ---: | --- | ---: | --- | --- | ---: |']
    latex = [r'\begin{tabular}{llrrrrr}',r'\hline',
             r'Split & Contrast & Pairs & Net (pp) & 95\% CI & Strat. 95\% CI & Exact $p$ \\',r'\hline']
    all_comparisons = []
    for stage, items in result['comparisons'].items():
        for item in items:
            label = ARMS[item['left']]+' vs '+ARMS[item['right']]
            table = '/'.join(str(item[k]) for k in ('both_pass','only_left','only_right','both_fail'))
            lines.append(f"| {stage} | {label} | {item['n']} | {table} | {pp(item['difference'])} | {ci(item['ci95'])} | {ci(item['stratified_ci95'])} | {item['mcnemar_p']:.4g} |")
            latex_label = label.replace('′',r"$'$")
            latex.append(f"{stage.replace('_','-')} & {latex_label} & {item['n']} & {pp(item['difference'])}"
                         f" & {ci(item['ci95'])} & {ci(item['stratified_ci95'])} & {item['mcnemar_p']:.4g} " + r'\\')
            all_comparisons.append((stage,label,item))
    lines.extend(['','## 种子和任务','',
                  '| 分区 | 臂 | 成功 | 三种子均值 ± 样本标准差（%） | 范围（%） | 各任务成功 |',
                  '| --- | --- | ---: | ---: | --- | --- |'])
    for stage, arms in result['arm_summaries'].items():
        for arm, values in arms.items():
            lo, hi = values['seed_range']
            tasks = ', '.join(f"task{t} {cell['successes']}/{cell['n']}" for t,cell in values['tasks'].items())
            lines.append(f"| {stage} | {ARMS[arm]} | {values['successes']}/{values['n']} | {100*values['seed_mean']:.2f} ± {100*values['seed_sd']:.2f} | {100*lo:.2f}–{100*hi:.2f} | {tasks} |")
    lines.extend(['','| 分区 | 对照 | 逐任务净差 | 逐种子净差 |','| --- | --- | --- | --- |'])
    for stage,label,item in all_comparisons:
        tasks = ', '.join(f'task{task} {diff:+d}' for task,diff in sorted(item['by_task'].items()))
        seeds = ', '.join(f'{seed} {diff:+d}' for seed,diff in sorted(item['by_seed'].items()))
        lines.append(f'| {stage} | {label} | {tasks} | {seeds} |')
    lines.extend(['','## 共同成功的策略步数','',
                  '仅纳入两个控制器都成功的配对。每格为均值 / 中位数，差值按左臂减右臂，单位为策略步。',
                  '', '| 分区 | 对照 | 共同成功数 | 左臂 | 右臂 | 配对步差 |',
                  '| --- | --- | ---: | ---: | ---: | ---: |'])
    for stage,label,item in all_comparisons:
        step=item['common_success_policy_steps']
        vals=[f"{step[k]['mean']:.2f} / {step[k]['median']:.1f}" if step[k] else '—'
              for k in ('left','right','paired_left_minus_right')]
        lines.append('| ' + ' | '.join([stage,label,str(step['n']),*vals]) + ' |')
    caption = 'C′-Matched 是在取得原三阶段结果后新增的等源数据梯度算力对照。' if result['post_hoc_compute_matched'] else 'C′-Matched 列待独立审计通过后并入。'
    lines.extend(['',caption,'','## LaTeX 表格片段','','```latex',*latex,r'\hline',r'\end{tabular}','```','',
                  '[原三阶段归档](evidence/libero-v3-formal-archive-index-2026-12-06.json) '
                  '[机器摘要](../results/libero-v3-final-statistics-20261206/summary.json)',''])
    return '\n'.join(lines)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--cprime-matched-eval',type=Path)
    args=parser.parse_args()
    metadata=Metadata()
    matrices=standard_cells(metadata)
    if args.cprime_matched_eval:
        add_matched(metadata,matrices,args.cprime_matched_eval)
    result=summarize(matrices,metadata.inputs)
    OUT.parent.mkdir(parents=True,exist_ok=True)
    for path,data in ((OUT,json.dumps(result,ensure_ascii=False,indent=2,allow_nan=False)+'\n'),(REPORT,report(result))):
        temporary=path.with_suffix(path.suffix+'.pending')
        with temporary.open('x',encoding='utf-8') as handle:
            handle.write(data)
        temporary.replace(path)
    print(f'{OUT}\n{REPORT}')


if __name__ == '__main__':
    main()
