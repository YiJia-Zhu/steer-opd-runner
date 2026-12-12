# OPD Runner

提供教师推理、训练和评测入口。准备 Python 3.12、EasySteer 和 veRL 环境，GPU 依赖按节点的 CUDA 驱动安装。

将任务配置、训练题池及参考轨迹放在结点本地的 `local/`，模型和 tokenizer 路径按节点实际位置填写。用对应方法的 JSON 模板生成任务配置，然后预览或启动训练。

```sh
bash scripts/run_opd.sh local/job.json --check
bash scripts/run_opd.sh local/job.json --run
```

教师批量推理使用 `scripts/run_dapo_teacher.slurm`，参数为本地任务目录。数据回传使用任务目录和 `outputs/` 的文件。两处目录均由 Git 忽略。

EasySteer 依赖版本见[运行时清单](ref/easysteer_runtime/manifest.json)。
