# LIBERO K1/K5 四臂480条评估：准备与绑定结果

**评估入口、人造包络、独立CPU审计与执行绑定完成；没有启动真实闭环。** 本轮建立全新四臂配置，未改动历史三臂360条协议、训练绑定、科学冻结或已审计权重。

## 交付与固定范围

[评估绑定](../configs/libero-v3-inner-horizon-eval-binding_v1.json)封存 **158项显式文件依赖**，保留训练142项闭包；并行新增文件不自动加入。锁定24份已审计last500的声明SHA、两份source初态银行声明、两探针×三seed×四臂×20初态的480个唯一身份。

种子2026120101/02/03；四臂A、B1-K1、Ours-K5、C′；稳定化5步、策略动作≤300步，总环境step上限146,400，墙钟4,800秒，CPU审计另计最多1,800秒。固定v3、1,499,144参数、零XYZ、原MSE和继续门保持。详细访问、账本与停止规则见[评估契约](libero-v3-inner-horizon-evaluation-contract-2026-12-02.md)。

## 验证证据

- **110项定向与相关回归通过**，包括新评估59项、初态读取/监督器/设备门51项；未运行全仓pytest。
- 完整人造流程实际完成480条最大时长轨迹，模拟环境step **146,400**，其中策略动作144,000、稳定化2,400；归档480份，24份人造检查点全部复核。
- 新CPU进程完成 **11,329项核对**，复算 **144,480帧**公开观察摘要；独立重算继续门与K5−K1描述统计，最大包络的未达门拒止通过。
- 初态使用自造50×92容器，后30行置为非有限值；实际选择性读取器只数值解码0..19，未执行整个pickle/torch反序列化。人造模型仅7参数、图像2×2；这些是工程包络证据，不是研究技能成绩或GPU吞吐结果。
- 另验证严格reset差异在候选首动作前停止、超额调用在工作前拒止、旧seed/额外银行/错误检查点拒止、归档不能覆盖、伪造或不相关验证指针不能准入。K1比较不改变K5对A/C′的门值。

## 零研究载荷边界

本阶段只使用代码/配置与既有训练审计元数据。认证的训练JSON只投影身份和哈希字段，不数值解释loss、梯度或batch索引。真实last500内容及SHA、初态容器内容及SHA、HDF5、真实RGB/轨迹读取均0；真实前向、训练更新和物理步均0。整个绑定准备在原始二进制载荷拒止guard中完成；CUDA隐藏，未做真实GPU准入或运行环境。

继续门固定为Ours/K5同时相对本轮A和C′净增≥6/120，三seed均不退化且至少2个严格胜出，每probe净差≥−3/60。K5−K1单列四格统计及逐seed/probe净差，不参与门控或事后选择。无自动解封、自动更新SPT/Knowledge或Module注册。

## 下一阶段

按明确的真实运行指令，先核对绑定GPU0空闲和UUID，再执行一次480条评估及独立CPU审计。每条先预留305步，按归档、journal、完成账本顺序fsync；异常保留现场、无自动重试。validation(task2/6)、held-out(task5/8/9)、qualification/reserved/final继续封存。

新入口：[主评估](../experiments/run_libero_v3_inner_horizon_eval.py)、[独立审计](../experiments/audit_libero_v3_inner_horizon_eval.py)、[监督与绑定](../experiments/execute_libero_v3_inner_horizon_eval.py)。[机器证据](evidence/libero-v3-inner-horizon-evaluation-preparation-2026-12-02.json)与`logs/libero-v3-inner-horizon-evaluation-preparation-20261202-v1/`保留全部测试和人造归档。
