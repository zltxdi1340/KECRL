# v3固定配置新seed source复核：训练执行契约（2026-11-26）

落实[已冻结科学方案](libero-v3-context-free-replication-plan-2026-11-26.md)，本阶段仅适配、合成验证并建立训练绑定，不执行研究训练、闭环、研究数据/权重/初态读取或SHA。旧协议、入口、全局SEEDS、绑定及研究产物原字节保留。

## 固定计算与显式新seed路由

新增四个版本化入口。训练及审计主体沿用原去上下文计算流程；学习算法、缓存构建、采样公式、张量签名、冻结检查、恒等拉回、预算监测、排他写入和fsync实现复用已绑定代码。新FoldAccess使用已冻结的分折规则，仅在元数据层复用旧seed槽位；生成器、缓存编码器初始化、采样、更新事件和文件名实际使用2026112601/02/03。

模型构造、计算scope及检查点路径均拒止旧seed/额外seed；不修改历史模块全局变量。每折其他四个source的全部六个B′/C′先完成各50次Adam，才准入probe support SHA/open并完成九个目标Policy各500次适应。probe query整折拒止，另一折可按原许可作为非probe source训练反馈；初态、物理环境及validation/held-out/资格全程不准入训练。

三臂同seed跨source前完整参数/冻结buffer一致且独立存储；B′/C′source批次一致，A/B′/C′target批次一致。固定v3共享3A/1408宽、1,499,144参数、内部零XYZ、现七维masked MSE和500更新；只保存12个source last50与18个target last500，不复用旧研究检查点或结果。

## 实际计算账本与持久化

合计600次source Adam、4,800数据梯度、1,200临时SGD、2,400恒等拉回，额外VJP0；18个目标共9,000次Adam。监控实际autograd、临时参数写入、优化器step、冻结权重及坐标数，先准入后执行，超额拒止。source缓存≤18角色、每角色≤1,024窗口，HDF5 open≤36/slice≤92,160；源SHA≤10、公共权重SHA/load各≤1，均在实际访问Guard内计账。

每次source或target Adam前后更新持久化准入/完成账本；最终检查点用xb创建，文件及目录fsync后记引用SHA。新训练输出和检查点目录只允许创建一次。异常保留stopped/进度/检查点，不自动重试、不追加seed；重启后必须另立版本化恢复绑定。预留/尝试计数不冒充已完成工作。

真实CLI固定GPU0/cuda:0、FP32、禁TF32/AMP、确定性算法、CUBLAS工作区和单线程，保留原GPU空闲、3,600秒、RSS/CUDA各8GiB等门；没有tiny/human/reuse标志。当前仅做CPU合成验证，不检查或占用GPU0，不启动真实训练。

## 新CPU独立训练审计

后续真实训练结束后由新CPU进程核对18个目标及12个源最终检查点：独立重建新seed采样索引、初始schema/完整权重、CPU恒等初始化与源last50逐字节一致、冻结ResNet18签名、Adam状态、完整9600次更新/4800梯度/2400拉回账本与持久化进度。无context参数或生成器VJP；probe query无读取/前向。审计不重新求数值元梯度，不将计数和权重核对冒充重训。

审计仅打开已准入的30个新检查点及公共权重；HDF5/初态/环境/Policy前向/梯度/优化器更新为0。通过后生成训练completion，评估仍须另绑18个新last500和source初态，训练绑定本身不授权360条闭环或解封后续分区。

## 合成验证及绑定证据

测试专用worker使用新目录下人造HDF5、空白小网络和人造公共权重，所有原研究载荷及其SHA均由外层Guard拒止。实际运行18个目标×500更新与600次source学习，保存30份人造检查点，由另一CPU进程完整审计；验证新seed、批次、折间屏障、probe query拒止、冻结隔离、超预算及篡改拒止。另用360条完整人造布尔条目检查身份、原继续门与后续分区拒止；这些不是360条物理环境运行，也不代表已验证未来真实评估入口。

完整人造训练和审计证据放在本轮`logs/libero-v3-context-free-replication-execution-20261126-v1/human/`，不依赖会被pytest清除的临时目录。绑定读取proof前先核对路径白名单，拒止外部或原研究结果路径；绑定后持续校验全部科学依赖、执行代码/测试/本契约、验证日志及durable人造证据。人造结果、计数及容量绝不登记成研究结果。

准备完成后建立`configs/libero-v3-context-free-replication-train-binding_v1.json`及本版本契约/授权元数据；它们是后续显式训练命令的准入声明，本轮不执行run-stage。原继续门、历史失败结果、v3/500/5/现MSE及所有封存分区保持，无活动SPT/Knowledge/Module变更。
