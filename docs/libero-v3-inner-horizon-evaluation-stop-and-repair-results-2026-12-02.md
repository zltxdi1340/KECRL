# LIBERO 四臂480条评估中止与设备映射修复

**GPU1-v2真实启动在首个环境构造时技术中止，完成0/480条；继续门未计算。** 模型前向、reset、物理步、训练更新均0。已按绑定读取两个source初态银行的40行，以及首个A臂last500；没有读取HDF5或封存分区。停止现场和旧绑定均保留，未自动重试。

## 启动配置与准确停止点

用户指定物理GPU1。原v1准备绑定固定GPU0，因此另建[GPU1-v2绑定](../configs/libero-v3-inner-horizon-gpu1-eval-binding_v2.json)，169项显式文件依赖，保持24个已审计last500、两个source银行、480条顺序及原继续门。GPU1当时显存1MiB、利用率0%、无活跃计算进程；逻辑CUDA0经NVML映射到物理1，EGL设备0的UUID实测同样为`GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff`。

运行以`CUDA_VISIBLE_DEVICES=1`、`MUJOCO_EGL_DEVICE_ID=0`启动。robosuite 1.4在导入`binding_utils`时要求EGL编号字符串出现在CUDA可见值中，因而在首个adapter构造时拒止。前置30项人造设备测试未覆盖已安装环境模块的真实导入，这是本次工程覆盖缺口。

停止账本实际计数：初态银行读取2次、数值解码40行；检查点SHA/load各1次；模型构造1次；adapter尝试1次、完成0次。reset、公开观察、Policy前向、物理step、归档、训练更新均0，成功数未知。主流程停止账本计时1.029秒，不是480条耗时。独立480条CPU审计尚未启动。

凭证位置：`results/libero-v3-inner-horizon-gpu1-eval-20261202-v2/eval/stopped.json`及`logs/libero-v3-inner-horizon-gpu1-evaluation-20261202-v2/run/primary.log`。运行异常前未写出完整process/GPU回执；后续兼容性预检的回执单列，不冒充该次运行的process证据。

## 已验证的修复与新绑定

独立进程仅执行零研究载荷、零模型前向、零环境step的导入预检。使用CUDA公开支持的UUID选择方式：

```text
CUDA_VISIBLE_DEVICES=GPU-d90bd7b2-16f6-c0fe-fbc1-7ed4060e95ff
MUJOCO_EGL_DEVICE_ID=0
MUJOCO_GL=egl
```

逻辑CUDA0仍对应物理GPU1，EGL0 UUID相同，robosuite 1.4导入成功。原安装包和字面检查均未修改；字面包含不作为设备身份依据，另由NVML和EGL UUID严格核对。预检以guard禁止真实二进制载荷、模型前向和`mj_step`，计数全部0，记录在`compatibility-probe.json`。

已封存[UUID-v3评估绑定](../configs/libero-v3-inner-horizon-gpu-uuid-eval-binding_v3.json)，178项显式依赖；较v2只改变CUDA可见值、配置版本及独占输出路径。新增真实模块导入检查放在输出认领和载荷读取之前。复用原480条评估与独立审计核心，CPU审计额外核对导入准入凭证。42项设备/适配测试、编译及差异检查通过；未运行全仓pytest。该修复准备阶段没有新增研究载荷读取或物理步。

全部矩阵、24份权重声明、5步稳定化/300动作、146400步/4800秒、1800秒CPU审计与原门值保持。门为K5相对A/C′均净增≥6/120、逐seed均不退化且至少2个严格胜出、每probe净差≥−3/60；K5−K1仅描述。validation、held-out、qualification继续封存。

## 后续执行边界

用户明确要求“无自动重试”，因此v3输出目录尚未创建，未启动第二次真实评估。收到明确重新启动指令后，先重查GPU1空闲与两种UUID及真实模块导入，再按新绑定完整运行480条；此次0条现场不作为已完成轨迹复用。

```bash
scripts/with_storage.sh /home/zl202621/.conda/envs/libero-kecrl/bin/python \
  -m experiments.execute_libero_v3_inner_horizon_gpu_uuid_eval_v3 --run-stage \
  --binding configs/libero-v3-inner-horizon-gpu-uuid-eval-binding_v3.json \
  --log logs/libero-v3-inner-horizon-gpu-uuid-preparation-20261202-v3/run
```

以上命令本轮未执行。机器证据见[中止与修复记录](evidence/libero-v3-inner-horizon-evaluation-stop-and-repair-2026-12-02.json)。
