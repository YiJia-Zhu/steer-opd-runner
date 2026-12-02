# Steering-assisted OPD Runner

项目使用 Python 3.12。激活提取和教师评分使用 EasySteer，OPD 训练使用独立的 veRL 环境。按本机 NVIDIA 驱动选择兼容的 PyTorch、vLLM 和 CUDA 工具链。EasySteer 的固定版本见[源码清单](ref/easysteer_runtime/manifest.json)。

在[配置模板](configs/ablation.json)中设置 EasySteer 解释器及本地模型、数据路径。CPU 编排和训练解释器可用 `STEER_OPD_PYTHON` 指定。

准备好环境和所需数据后，运行 `bash scripts/run_ablation.sh --check` 预览配置。
