""






import os
from pathlib import Path
import sys
from contextlib import nullcontext

import torch

from rt_core.plugin_hooks import (
    ALGORITHM,
    ALGO_OP_06,
    ALGO_OP_05,
    ALGO_OP_03,
    ALGO_OP_02,
    ALGO_OP_11,
    ALGO_OP_08,
    ALGO_OP_10,
    ALGO_OP_12,
    ALGO_OP_13,
    ALGO_OP_07,
    ALGO_OP_09,
    ALGO_OP_04,
    register,
)
from rt_core.vec_ops import validate_operator
from rt_core.pos_masks import selector_for_predictions

_CONCEPT_PAIR_ALGOS = {
    "op_e": ALGO_OP_03,
    "op_f": ALGO_OP_04,
    "op_g": ALGO_OP_05,
    "op_h": ALGO_OP_06,
    "op_i": ALGO_OP_07,
    "op_m": ALGO_OP_11,
    "op_j": ALGO_OP_08,
    "op_k": ALGO_OP_09,
    "op_l": ALGO_OP_10,
    "op_n": ALGO_OP_12,
    "op_o": ALGO_OP_13,
}


def require_backend():
    if not register():
        raise RuntimeError("This environment lacks the supported EasySteer model_hooks API; upstream vLLM0.32 is not EasySteer. Install the fork and the project general plugin in an isolated environment.")


def require_backend_gpu(max_gpus=1):
    ""
    require_backend()
    if not os.environ.get("RT_CORE_GPU_LEASE"):
        raise RuntimeError("Fresh idle-GPU admission is required for EasySteer")
    if not 1 <= torch.cuda.device_count() <= max_gpus:
        raise RuntimeError("The static EasySteer backend requires exactly one admitted GPU unless two-GPU teacher scoring is explicitly selected")


def build_spec(row, gates, vectors, *, operator="op_a", alpha=0.1, mode="fixed_prefix"):
    if operator == "op_c":
        validate_operator("op_b", alpha)
    elif operator in _CONCEPT_PAIR_ALGOS:
        validate_operator("op_a", alpha)
    else:
        validate_operator(operator, alpha if operator == "op_a" else 1.0)

    if (operator in ("op_a", "op_c") or operator in _CONCEPT_PAIR_ALGOS) and alpha == 0:
        return False
    clause = selector_for_predictions(row, gates, mode=mode)
    if clause is None:
        return False
    require_backend()
    from vllm.model_hooks.steering.api import ApplySpec, SteeringSpec, VectorSpec
    from vllm.model_hooks.steering.payloads import ConceptPair, DirectionVector
    if operator in _CONCEPT_PAIR_ALGOS:
        h1 = {layer: pair[0] for layer, pair in vectors.items()}
        h2 = {layer: pair[1] for layer, pair in vectors.items()}
        active = {layer for layer in vectors if bool(torch.count_nonzero(h2[layer] - h1[layer]))}
        if not active:
            return False
        payload = ConceptPair(h1={l: h1[l] for l in active}, h2={l: h2[l] for l in active})
        return SteeringSpec(vectors=[VectorSpec(
            data=payload, layers=sorted(active),
            algorithm=_CONCEPT_PAIR_ALGOS[operator],
            scale=alpha, normalize=False,
            apply=ApplySpec(**clause), name=f"static-{row.get('key', row['id'])}")])
    vectors = {layer: value for layer, value in vectors.items() if bool(torch.count_nonzero(value))}
    if not vectors:
        return False
    algo = ALGORITHM if operator == "op_a" else (ALGO_OP_02 if operator == "op_c" else "direct")
    scale = alpha if operator in ("op_a", "op_c") else 1.0
    return SteeringSpec(vectors=[VectorSpec(
        data=DirectionVector(vectors), layers=list(vectors),
        algorithm=algo,
        scale=scale, normalize=False,
        apply=ApplySpec(**clause), name=f"static-{row.get('key', row['id'])}")])


def build_multi_spec(row, components, *, mode="fixed_prefix"):
    ""
    if not components:
        return False
    require_backend()
    from vllm.model_hooks.steering.api import ApplySpec, SteeringSpec, VectorSpec
    from vllm.model_hooks.steering.payloads import ConceptPair, DirectionVector

    built = []
    for tag, gates, vectors, operator, alpha in components:
        if operator == "op_c":
            validate_operator("op_b", alpha)
        elif operator in _CONCEPT_PAIR_ALGOS:
            validate_operator("op_a", alpha)
        else:
            validate_operator(operator, alpha if operator == "op_a" else 1.0)
        if (operator in ("op_a", "op_c") or operator in _CONCEPT_PAIR_ALGOS) and alpha == 0:
            continue
        clause = selector_for_predictions(row, gates, mode=mode)
        if clause is None:
            continue
        if operator in _CONCEPT_PAIR_ALGOS:
            h1 = {layer: pair[0] for layer, pair in vectors.items()}
            h2 = {layer: pair[1] for layer, pair in vectors.items()}
            active = {layer for layer in vectors if bool(torch.count_nonzero(h2[layer] - h1[layer]))}
            if not active:
                continue
            payload = ConceptPair(h1={l: h1[l] for l in active}, h2={l: h2[l] for l in active})
            built.append(VectorSpec(
                data=payload, layers=sorted(active),
                algorithm=_CONCEPT_PAIR_ALGOS[operator],
                scale=alpha, normalize=False,
                apply=ApplySpec(**clause), name=f"{tag}-{row.get('key', row['id'])}"))
        else:
            vecs = {layer: value for layer, value in vectors.items() if bool(torch.count_nonzero(value))}
            if not vecs:
                continue
            algo = ALGORITHM if operator == "op_a" else (ALGO_OP_02 if operator == "op_c" else "direct")
            scale = alpha if operator in ("op_a", "op_c") else 1.0
            built.append(VectorSpec(
                data=DirectionVector(vecs), layers=list(vecs),
                algorithm=algo,
                scale=scale, normalize=False,
                apply=ApplySpec(**clause), name=f"{tag}-{row.get('key', row['id'])}"))
    return SteeringSpec(vectors=built) if built else False


def engine_options(*,batch_invariant=False,multi_vector=False):
    require_backend()
    site = Path(__file__).resolve().parents[2] / ".runtime/rt-plugin"
    if not list(site.glob("rt_core_plugin-*.dist-info/entry_points.txt")):
        raise RuntimeError("Install the project worker plugin metadata into .runtime/rt-plugin before launching EasySteer")


    if str(site) not in sys.path:
        sys.path.insert(0, str(site))
    existing = os.environ.get("PYTHONPATH", "").split(os.pathsep)
    if str(site) not in existing:
        os.environ["PYTHONPATH"] = os.pathsep.join([str(site), *filter(None, existing)])
    os.environ["VLLM_USE_V2_MODEL_RUNNER"] = "1"


    os.environ['VLLM_WORKER_MULTIPROC_METHOD']='spawn'
    os.environ['VLLM_BATCH_INVARIANT']='1' if batch_invariant else '0'
    opts = {"enable_steer_vector":True,"steer_algorithms": [
        "direct", ALGORITHM, ALGO_OP_02, ALGO_OP_03,
        ALGO_OP_04, ALGO_OP_05, ALGO_OP_06,
        ALGO_OP_11, ALGO_OP_07, ALGO_OP_08, ALGO_OP_09,
        ALGO_OP_10, ALGO_OP_12, ALGO_OP_13,
    ], "steer_graph_mode": "split",
            "enable_prefix_caching": False}
    if multi_vector:
        opts["steer_multi_vector"] = True
    return opts


def create_engine(model_path, support_size, *, max_model_len,
                  tensor_parallel_size=1, gpu_memory_utilization=.75,
                  prefix_caching=False, seed=42, progress=None,batch_invariant=False):
    ""
    from rt_core.runtime_util import compute_required, engine_startup_guard, cuda_toolkit
    compute_required()
    cuda = cuda_toolkit(sys.prefix)
    os.environ["CUDA_HOME"] = str(cuda)
    os.environ["PATH"] = os.pathsep.join([str(Path(sys.prefix)/"bin"), str(cuda/"bin"), os.environ.get("PATH", "")])
    require_backend_gpu(max_gpus=tensor_parallel_size)
    if torch.cuda.device_count() != tensor_parallel_size:
        raise ValueError("Engine tensor parallelism differs from admitted GPUs")
    os.environ["RT_CORE_VOCAB_SUP"] = str(support_size)
    options = engine_options(batch_invariant=batch_invariant)
    options["enable_prefix_caching"] = prefix_caching
    if tensor_parallel_size>1:


        options['enable_flashinfer_autotune']=False
    from rt_core.core_io import read_json
    if 'vision_config' in read_json(Path(model_path)/'config.json'):

        options['limit_mm_per_prompt']={'image':0,'video':0}
    from vllm import LLM
    with (progress.phase_scope('engine_initialization') if progress else nullcontext()), engine_startup_guard():
        engine = LLM(model=str(model_path), dtype="bfloat16", tensor_parallel_size=tensor_parallel_size, seed=seed,
        hf_overrides={"head_dtype": "float32"},
        max_model_len=max_model_len, gpu_memory_utilization=gpu_memory_utilization,
        logprobs_mode="raw_logprobs", max_logprobs=16, generation_config="vllm",
        worker_cls="rt_core.backend_worker.StaticWorker", **options)
    if progress:
        from rt_core.core_io import atomic_json
        config=engine.llm_engine.vllm_config
        atomic_json(progress.attempt/'engine_config.json', {
            'seed':seed,'tensor_parallel_size':tensor_parallel_size,'max_model_len':max_model_len,
            'dtype':'bfloat16','head_dtype':'float32','native_support_size':support_size,
            'cuda_home':str(cuda),'worker_multiproc_method':'spawn',
            'batch_invariant':batch_invariant,
            'prefix_caching':prefix_caching,'gpu_memory_utilization':gpu_memory_utilization,
            'resolved_max_num_seqs':config.scheduler_config.max_num_seqs,
            'resolved_max_num_batched_tokens':config.scheduler_config.max_num_batched_tokens})
    return engine


def fixed_prefix_inputs(rows, *, include_sampled=False):
    return [{"prompt_token_ids": row["prompt_token_ids"]+(row["token_ids"] if include_sampled else row["token_ids"][:-1])} for row in rows]


def fixed_prefix_scores(llm, rows, specs, *, k=16, include_sampled=False, progress=None):
    ""







    if len(rows) != len(specs) or not rows:
        raise ValueError("Need one explicit cal choice per source prefix")
    config = llm.llm_engine.vllm_config
    if config.model_config.logprobs_mode != "raw_logprobs":
        raise ValueError("Static scoring requires raw, unwarped model logprobs")
    if config.cache_config.enable_prefix_caching:
        raise ValueError("Disable prefix caching until per-request cal cache identity is accepted")
    from vllm import SamplingParams
    from rt_core.gen_policy import vllm_repetition_detection
    params = SamplingParams(max_tokens=1, temperature=0, prompt_logprobs=k, logprobs=k,
                            repetition_detection=vllm_repetition_detection(),
                            ignore_eos=True, detokenize=False, seed=42)
    results = {}
    def accept(request_index, output):
        row=rows[request_index]
        expected = row["prompt_token_ids"]+(row["token_ids"] if include_sampled else row["token_ids"][:-1])
        if list(output.prompt_token_ids) != expected:
            raise ValueError("Engine changed fixed-prefix tokens or output order")
        n, p = len(row["token_ids"]), len(row["prompt_token_ids"])
        if output.prompt_logprobs is None or len(output.prompt_logprobs) != len(expected):
            raise ValueError("Missing fixed-prefix prompt logprobs")
        steps = list(output.prompt_logprobs[p:p+n] if include_sampled else output.prompt_logprobs[p:p+n-1])
        if len(output.outputs) != 1 or not output.outputs[0].logprobs or len(output.outputs[0].logprobs) != 1:
            raise ValueError("Missing final prediction distribution")
        if not include_sampled:
            steps.append(output.outputs[0].logprobs[0])
        ids, logps = [], []
        for index, entries in enumerate(steps):
            if entries is None:
                raise ValueError("Incomplete source prediction distribution")
            observed = row["token_ids"][index] if include_sampled or index < n-1 else None
            if observed is None and getattr(output.outputs[0], "token_ids", None):
                observed = output.outputs[0].token_ids[0]


            extra_observed = len(entries) == k+1
            if len(entries) not in (k, k+1) or (extra_observed and observed is None):
                raise ValueError("Ambiguous Top-K/observed-token cache")
            ranked = sorted(((value.rank, token, float(value.logprob)) for token, value in entries.items()
                             if not (extra_observed and token == observed)
                             if value.rank is not None and value.rank <= k), key=lambda x: x[0])
            if [rank for rank, _, _ in ranked] != list(range(1, k+1)):
                raise ValueError("Missing or ambiguous raw Top-K ranks")
            ids.append([token for _, token, _ in ranked])
            logps.append([lp for _, _, lp in ranked])
        record = {"ids": torch.tensor(ids, dtype=torch.int32),
                        "logps": torch.tensor(logps, dtype=torch.float32),
                        "backend": "easysteer_static_fixed_prefix", "current_step_probe": False,
                        "parameter_updates": 0}
        if include_sampled:
            if any(token not in entries for token, entries in zip(row["token_ids"], steps)):
                raise ValueError("Missing observed-token raw logprob in prompt scoring")
            record["sampled_logps"] = torch.tensor([float(entries[token].logprob) for token, entries in zip(row["token_ids"], steps)])
        results[request_index]=record
    inputs=fixed_prefix_inputs(rows, include_sampled=include_sampled)

    outputs=llm.generate(inputs, params, steering=specs,
                         use_tqdm=progress.engine_tqdm if progress else True)
    if len(outputs)!=len(rows): raise RuntimeError("Engine returned an incomplete fixed-prefix batch")
    for index, output in enumerate(outputs): accept(index, output)
    return [results[i] for i in range(len(rows))]


def crop_native_support(model, support):
    ""
    owner = model
    while not hasattr(owner, "logits_processor") and hasattr(owner, "language_model"):
        owner = owner.language_model
    processor = getattr(owner, "logits_processor", None)
    if processor is None or not 16 <= support <= processor.org_vocab_size:
        raise ValueError("Invalid native output support or unsupported model head layout")
    processor.org_vocab_size = support
