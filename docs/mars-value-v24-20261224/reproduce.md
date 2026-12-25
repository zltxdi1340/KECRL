# Mars v24｜复核入口

开发批存于 `/data/zl202621/KECRL`。主目录与工作区 Git 基线不同，新增源码、测试和文档单独同步。以文件摘要确认实际运行的版本。旧版训练、资格和评分数据均不参与本批选择。

- [决策器](../../src/algorithms/mars_value_v24.py) 复用 v23 的证据、程序、学习成本、资格和生存规则。fixed 指 v23.1 原策略，其自身已有自适应探针和练习估计。`reuse` 只用基础库。`use` 是只修改合格技能调用的消融臂。
- [运行与计分](../../experiments/mars_value_v24.py) 写入每生事件、所有可用 Module 估价和最佳其他动作分数。运行记录中的 `offset` 是进入这一生前已付的环境步数。投票以根为单位，题目、材料、复用机会和生命均嵌套于根。
- [批处理](../../scripts/mars_value_v24.sh) 固定 CPU、单线程数学库、Python 哈希种子 0，最多 24 个工作进程。先做 smoke，随后运行 batch，均先在线再评分。原始文件只新增，已有成功标记的单元跳过。对相同产物重复运行会进行汇总核对，不能作为独立重复实验。
- [补充复核](../../experiments/audit_mars_value_v24.py) 从逐生证据重算五个时点的分数，复现联合臂每条决策，单独检查发展价值对证据的敏感性及恢复后的直接取证。发展反事实保持随机状态、位置、技能、其他评分和可用步数，仅在无可用 Module、附近有阻挡且至少剩 9 步时重算。只读反事实不产生环境交互。
- [决策测试](../../tests/test_mars_value_v24.py)和[审计测试](../../tests/test_audit_mars_value_v24.py)包含合成对照、边界条件和损坏记录拒绝。

## 仅核对归档

以下命令在原服务器校验归档和源文件，不启动训练或环境。主实验脚本依赖 `logs` 内的输入摘要，单独复制代码无法还原历史证据。

```bash
cd /data/zl202621/KECRL
source scripts/storage_env.sh
id=mars-value-v24-20261224
L=$PWD/logs/$id
G=$PWD/results/$id
sha256sum --quiet -c "$L"/{before,secondary,readout}.sha256
sha256sum --quiet -c "$L"/driver-*/{smoke,batch}.sha256
sha256sum --quiet -c "$L/delivery.sha256"
cat "$G/batch/summary.json"
```

`$G/batch/audit-<根号>.json` 含分臂成本、误差曲线、逐题结果和首次成功复用时点。`secondary-<根号>.json` 含补充复核。每个单元的 `run.json` 指向压缩轨迹并记录解压后 SHA-256，`repeat.json` 对应独立进程重放。原始追踪的逐文件比对由运行器和补充复核执行。终端汇总脚本保存在 `$L/readout.py`，生成逐根表时独占创建，不能覆盖交付文件。
