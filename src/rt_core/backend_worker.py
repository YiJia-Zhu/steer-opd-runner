""

import os

from rt_core.plugin_hooks import register

if not register():
    raise ImportError("StaticWorker requires the supported EasySteer model_hooks fork")

from vllm.v1.worker.gpu_worker import Worker


class StaticWorker(Worker):
    def load_model(self, *, load_dummy_weights=False):
        super().load_model(load_dummy_weights=load_dummy_weights)
        support = int(os.environ["RT_CORE_VOCAB_SUP"])
        from rt_core.score_backend import crop_native_support
        crop_native_support(self.model_runner.get_model(), support)
