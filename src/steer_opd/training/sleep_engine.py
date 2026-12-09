"""Sleep-enabled EasySteer factory for shared-GPU training."""
import os
from pathlib import Path
import sys


def frozen_idle_state(plan, role):
    from steer_opd.training.verl_plan import DEDICATED_GPU_MODES

    if (role == 'teacher' and plan['resource_mode'] in DEDICATED_GPU_MODES
            and plan['settings'].get('keep_teacher_resident')):
        return 'idle'
    return 'asleep'


def create_sleep_engine(model_path,support_size,*,max_model_len,tensor_parallel_size,memory,batch_invariant=False,
                        multi_vector=False,enforce_eager=False,disable_autotune=False,startup_seconds=600):
    import torch
    from steer_opd.easysteer_static import require_easysteer_gpu,engine_options
    from steer_opd.experiment_runtime import compute_required,engine_startup_guard,cuda_toolkit
    from steer_opd.resumable_core import read_json
    compute_required();require_easysteer_gpu(max_gpus=tensor_parallel_size)
    if torch.cuda.device_count()!=tensor_parallel_size:raise ValueError('Scorer visibility must match admitted TP')
    cuda=cuda_toolkit(sys.prefix)
    os.environ['CUDA_HOME']=str(cuda)
    os.environ['PATH']=os.pathsep.join([str(Path(sys.prefix)/'bin'),str(cuda/'bin'),os.environ.get('PATH','')])
    os.environ['STEER_OPD_STATIC_SUPPORT']=str(support_size)
    options=engine_options(batch_invariant=batch_invariant,multi_vector=multi_vector)
    options['enable_prefix_caching']=False
    if startup_seconds>600:options['safetensors_load_strategy']='eager'
    if tensor_parallel_size>1 or disable_autotune:options['enable_flashinfer_autotune']=False
    if 'vision_config' in read_json(Path(model_path)/'config.json'):
        options['limit_mm_per_prompt']={'image':0,'video':0}
    from vllm import LLM
    with engine_startup_guard(startup_seconds):
        engine=LLM(model=str(model_path),dtype='bfloat16',tensor_parallel_size=tensor_parallel_size,
            seed=42,hf_overrides={'head_dtype':'float32'},max_model_len=max_model_len,
            gpu_memory_utilization=memory,enable_sleep_mode=True,enforce_eager=enforce_eager,logprobs_mode='raw_logprobs',
            max_logprobs=16,generation_config='vllm',worker_cls='steer_opd.easysteer_worker.StaticWorker',**options)
    return engine


class FrozenEngineResidency:
    """Keep an exclusive scorer idle on its GPU or sleep a shared scorer."""
    def __init__(self, engine, *, idle_state='asleep'):
        self.engine = engine
        self.idle_state = idle_state
        self.state = 'awake'

    def sleep(self):
        if self.state == self.idle_state:return
        if self.idle_state == 'idle':
            self.state = 'idle'
            return
        self.state='transitioning'
        self.engine.sleep(level=1,mode='wait')
        if not self.engine.llm_engine.is_sleeping():raise RuntimeError('Frozen engine did not acknowledge sleep')
        self.state='asleep'

    def wake(self):
        if self.state=='awake':return
        if self.state != self.idle_state:raise RuntimeError('Frozen engine has no confirmed idle or sleeping state')
        if self.idle_state == 'idle':
            self.state = 'awake'
            return
        self.state='transitioning'
        self.engine.wake_up()
        if self.engine.llm_engine.is_sleeping():raise RuntimeError('Frozen engine did not acknowledge wake')
        self.state='awake'
