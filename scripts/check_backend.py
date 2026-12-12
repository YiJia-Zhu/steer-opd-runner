#!/usr/bin/env python3
""
import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''

import hashlib
import importlib.metadata as metadata
import inspect
import json
from pathlib import Path
import sysconfig
import sys

import torch
from rt_core.runtime_util import cuda_toolkit
cuda=cuda_toolkit(sys.prefix)
os.environ['CUDA_HOME']=str(cuda)
import easysteer.capture as hs
from rt_core.score_backend import build_spec, require_backend,engine_options
from rt_core.plugin_hooks import ALGORITHM
from vllm.capture import SelectSpec
from vllm.model_hooks.steering.algorithms.registry import ALGORITHM_REGISTRY

ROOT = Path(__file__).resolve().parents[1]


def main():
    require_backend()
    assert engine_options()['enable_steer_vector'] is True
    assert os.environ['VLLM_WORKER_MULTIPROC_METHOD']=='spawn'
    site = Path(sysconfig.get_path('purelib'))
    checked = 0
    for entry in json.loads((ROOT/'ref/backend_manifest.json').read_text())['files']:
        rel = Path(entry['path']).relative_to('ref')
        if rel.parts[0] == 'vllm':
            assert hashlib.sha256((site/rel).read_bytes()).hexdigest() == entry['sha256'], rel
            checked += 1
    assert callable(hs.capture)
    capture_parameters=inspect.signature(hs.capture).parameters
    assert {'per_prompt_selects','layers','dtype','budget_bytes'} <= set(capture_parameters)

    assert capture_parameters['generate_kwargs'].kind is inspect.Parameter.VAR_KEYWORD
    from vllm import LLM
    from vllm.entrypoints.llm import _resolve_steering
    assert {'st' + 'eering','use_tqdm'} <= set(inspect.signature(LLM.generate).parameters)
    assert _resolve_steering(False) is False
    assert SelectSpec(prompt_positions=[2,4]).to_wire()['prompt_positions'] == [2,4]
    row = {'id':'q','prompt_token_ids':[1,2,3],'token_ids':[4,5,6]}
    vector = {26:torch.ones(2560)}
    assert build_spec(row,[True,False,True],vector) is not False
    assert build_spec(row,[False]*3,vector) is False
    assert build_spec(row,[True]*3,vector,alpha=0) is False
    algorithm = ALGORITHM_REGISTRY[ALGORITHM]()
    algorithm.set_payload(torch.ones(4),scale_factor=.1)
    hidden = torch.tensor([[1.,2.,3.,4.]])
    changed = algorithm._transform(hidden,torch.ones(4))
    assert torch.isfinite(changed).all() and not torch.equal(changed,hidden)
    assert torch.allclose(changed.norm(dim=-1),hidden.norm(dim=-1),atol=1e-5)
    checks = {'pinned_fork_files_match':True, 'pinned_files_checked':checked, 'capture_api':True,
        'selector':True,'static_op_a_authoring':True,'empty_and_alpha0_disable':True,'public_generate_api':True,
        'cal_engine_enabled':True,'worker_start_method':'spawn',
        'op_a_registry_and_norm':True,'gpu_started':False,'cuda_home':str(cuda),
        'versions':{p:metadata.version(p) for p in ['vllm','easysteer','torch','transformers']}}
    output = ROOT/'.runtime/rt_cpu_check.json'
    output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(checks,indent=2)+'\n')
    print(checks)


if __name__ == '__main__':
    main()
