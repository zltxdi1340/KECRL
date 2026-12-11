# ALFWorld v3.6 Stage 1 签发审核（2026-12-12）

**Stage 1 暂缓签发。** SSD 候选 SHA256 为 `2d372ec027b8c48a72461d2485c50dc6ccfc096257ceb582a65b79f49284c4b2`。43 项依赖和两份开发凭证都匹配，65 项相关回归在隐藏 CUDA 的环境重新通过。已有 GPU1 两格凭证显示 Full 从冻结 Module 执行 1 步并通过公开保持条件，Static 空库为 unavailable、0 步。两格均为开发验证。 [v3.6 申请](alfworld-formal-execution-request-v36-2026-12-12.md)

v3.6 合格 Module 执行器在缺少兼容 Module 时停止；该请求零动作。每次实际动作后用干净公开探测器复核 p_hold，False 或 Unknown 拒绝成功。Stage 1 递归拒收终局引用，Landlock 限制原生场景读取至 train 树并由 CPU worker 继承。Stage 2 入口要求全矩阵 Stage 1 seal 的独立 SHA 与单独评分许可。

## 已密封的路径级名册

独立保管人在 train 树使用冻结的 seed 排序、任务族、分片和楼层角色。每个 seed 的 12 个任务槽各选前三个不同楼层的资格路径，共 180 条种子槽位记录。为热／冷槽列出同样排序的每楼层首个 acquisition 候选，共 260 条记录。选中路径的 game 文件仅作字节哈希。SSD 只读名册在 `results/alfworld-kecrl-v1/v36-stage1-custodian-path-roster.json`，SHA256 为 `b24233b2fb4826f0ee8f9711fea8c3489a4c70400d787a22fd62babc9eebd01c`。

## 运行绑定还缺的输入

生产加载器要求逐槽提交 `training`、`reuse`、`qualification`、`probe`。资格条目需要实际游戏的公开前缀、start／hold、目标、变量绑定、scope 和命令，三场景配方须对应同一契约。探针条目需要逐场景公开前缀、物体、电器及动作。按路径排序无法得出这些公开状态。当前交付只含开发配方，且冻结指定将冒烟场景排除。冻结方案还要求对固定表面跨类别错误先验预注册独立见证；现生产探针的分派仅覆盖微波炉和冰箱。用空资格或探针数组可以构造形状合法的文件，无法执行所申请的资格与纠错比较。

请专线在同一固定路径名册上交付独立公开准备配方、配对训练／复用行和固定表面见证的预注册处置，再据此构造 115 个运行键的授权文件。可执行入口须维持物理 GPU1 UUID `GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff` 独占、最多 32 个 CPU worker、单格 4,800 秒及全矩阵 576,000 秒，并仅在已提交完整槽恢复。Stage A 为默认顺序三值 0% FP 的 40 个运行。Stage B 为逆序主对照 40 个运行和默认顺序 Full 噪声对照 35 个运行，含 0% 二值锚点。

此次未生成终局路径清单，未启动正式训练或评分，未访问故障盘。Stage 1 封存并独立审核通过后，才可另签 Stage 2。
