# 自然流复算与证据

[结果](results.md) · [方案](protocol.md) · [原始差分复核](trace.md)

在规范目录复算，工作区镜像只同步新增源文件与文档。使用原有 Mars 环境、Python 3.10.22、CPU 24 进程、每进程单线程，无梯度优化。保留冻结的历史代码与环境绑定。

```bash
cd /data/zl202621/KECRL
scripts/mars_feedback_v34.sh check
```

[入口](../../scripts/mars_feedback_v34.sh)默认只读。参数 `replay` 还会重跑模拟器，逐份比较未压缩轨迹。参数 `run` 用于在相同依赖与历史身份清单下生成原批次，已有记录必须与本次输出吻合。版本绑定检查拒绝替换历史结果。

- [执行器](../../experiments/mars_feedback_v34.py)从空库运行公共段。分叉复制同一实例，使用原始环境循环。分支内部生命序号从 0 开始，智能体的地点、探查对齐与独立资格使用公共段结束后的连续编号。试验条件只在选动作时屏蔽，环境条件核对只记录选定动作的反馈。原生前置条件与成就增量逐次比对。
- [决策与统计审计](../../experiments/check_mars_feedback_v34.py)按根复算公共段和四组所有动作、备选、资格、调用、分支身份、预算和统计量。抽样种子 250311。audit.json 的 diffs 为完整组减其他组；primary.earlier 单独使用屏蔽减完整以表达提前量。
- [独立复算](../../experiments/trace_mars_feedback_v34.py)只读原始记录，从两个不同生命的同一候选版本资格和公开库存差分独立重建主要结果，无须运行智能体。SHA-256 绑定到这次结果。
- [新增回归](../../tests/test_mars_feedback_v34.py)覆盖条件次数屏蔽、分支隔离、原语保留、未完成目标、矿物证据和种子域。5 项新增测试通过，与原有相关测试共 141 项通过，未运行全仓库测试。

归档位于 `results/mars-feedback-v34-20261225/`，日志位于 `logs/mars-feedback-v34-20261225/`。首轮预检 pilot 暴露分叉后探查对齐的编号不连续，第二轮 pilot2 在排重时误引了旧版本目录名。两个失败批次和日志保留，未进入结果。修正后的 preflight 通过 2 根、9 个地图身份、4,200 步接口验证。主要批次 open 在独立身份上运行，使用 24 个公共段与 96 个分支，计入 30,240 + 322,560 步。主要批次额外重跑一次 352,800 步，全部轨迹逐字节相同，不作为额外样本。审计日志为 open.log、replay.log、check.log、verify.log、trace.log、extended.log。

| open 文件 | SHA-256 |
|---|---|
| design.json | `446c8a5e0b22593c6548e55eeb8507f819954554a216d663aa60cb7e423b5d18` |
| gate.json | `2a8ba1cc7767497a3ee7e91d7fd9b78b2d0c0e9d05dc46a31e285f5e63811099` |
| audit.json | `712adae735536f109e10597ebabd4b4a43e30bef76e824cb852c5497a89e9fc7` |
