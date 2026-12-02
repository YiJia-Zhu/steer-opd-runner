"""Summarize one failed training attempt from its existing logs."""

from collections import deque
from importlib.metadata import PackageNotFoundError, version
import json
from pathlib import Path
import re

from steer_opd.resumable_core import atomic_json


TRACE_DIR_ENV = 'STEER_OPD_ROLLOUT_TOKEN_TRACE_DIR'
TRACE_DIR = 'rollout_token_trace'
ANSI = re.compile(r'\x1b\[[0-?]*[ -/]*[@-~]')
CONSOLE_PREFIX = re.compile(r'^(?:\([^)]* pid=(\d+)\) |\[rank(\d+)\]: )')
RAY_TASK = re.compile(r'ray::([^()]+)\(\) \(pid=(\d+),')
TRACE_FRAME = re.compile(r'^\s*File "([^"]+)", line (\d+), in (.+)$')
VLLM_REPLICA = re.compile(r'vLLMHttpServer, replica_rank: (\d+), node_rank: (\d+), CUDA_VISIBLE_DEVICES: ([^\s]+)')
ERRORS = (
    ('invalid_rollout_token', 'Invalid rollout token ID'),
    ('cuda_index_assert', 'Assertion `index out of bounds:'),
    ('cuda_index_assert', 'scatter gather kernel index out of bounds'),
    ('cuda_device_assert', 'CUDA error: device-side assert triggered'),
    ('cuda_illegal_address', 'CUDA error: an illegal memory access was encountered'),
    ('cuda_invalid_resource_handle', 'CUDA error: invalid resource handle'),
    ('flash_attention_cuda_runtime_mismatch', 'FlashAttention CUDA runtime mismatch'),
    ('cuda_out_of_memory', 'CUDA out of memory'),
    ('ray_host_oom', 'Workers (tasks / actors) killed due to memory pressure (OOM)'),
    ('vllm_scheduler_dump', 'Dumping scheduler output for model execution'),
    ('vllm_engine_dead', 'EngineDeadError'),
    ('sampler_topk_validation', 'ValueError: sampler top-k'),
    ('sampler_topk_validation', 'ValueError: the sampled token and at least one head token'),
    ('sampler_logprobs_warning', 'is smaller than the effective sampling top_k='),
)


def configure_token_trace(config, admission_file):
    from omegaconf import OmegaConf

    OmegaConf.update(config, 'actor_rollout_ref.rollout.engine_kwargs.vllm.worker_cls',
                     'steer_opd.training.rollout_token_trace.TokenTraceWorker', force_add=True)
    OmegaConf.update(config, 'ray_kwargs.ray_init.runtime_env.env_vars.' + TRACE_DIR_ENV,
                     str(Path(admission_file).parent / TRACE_DIR), force_add=True)


def log_lines(path, start, end=None):
    with path.open('rb') as stream:
        stream.seek(start)
        while end is None or stream.tell() < end:
            offset = stream.tell()
            line = stream.readline() if end is None else stream.readline(end - offset)
            if not line:
                break
            yield offset, line.decode('utf-8', errors='replace')


def scheduler_snapshot(line):
    tokens = re.search(r'\btotal_num_scheduled_tokens=(\d+)', line)
    lists = {}
    for name in ('num_output_tokens', 'num_computed_tokens'):
        match = re.search(r'\b' + name + r'=\[([0-9, ]*)\]', line)
        lists[name] = [int(value) for value in match[1].split(',') if value.strip()] if match else []
    outputs = lists['num_output_tokens']
    result = {
        'no_new_requests': 'scheduled_new_reqs=[]' in line,
        'scheduled_tokens': int(tokens[1]) if tokens else None,
        'cached_requests': len(outputs) if outputs else None,
        'cached_output_tokens_range': [min(outputs), max(outputs)] if outputs else None,
    }
    ids = re.search(r'\bCachedRequestData\(req_ids=\[([^\]]*)\]', line)
    if ids:
        # vLLM renders the internal request IDs as a Python list of strings.
        request_ids = re.findall(r"'([^']*)'", ids[1])
        if request_ids and len(request_ids) == len(outputs) == len(lists['num_computed_tokens']):
            result['cached_request_sample'] = [
                {'request_id': request_id, 'num_computed_tokens': computed, 'num_output_tokens': output}
                for request_id, computed, output in zip(request_ids[:32], lists['num_computed_tokens'], outputs)
            ]
    return result


def build_failure_report(logs, record, exit_code):
    offsets = record['log_offsets']
    end_offsets = {name: (logs / name).stat().st_size for name in offsets}
    evidence = {}
    replicas = {}
    physical_by_uuid = {gpu['uuid']: gpu['index'] for gpu in record['gpus'] if 'uuid' in gpu}
    scheduler = None
    trace_frames = deque(maxlen=12)
    trace_task = None
    trace_prefix = None
    console = logs / 'console.log'
    for offset, line in log_lines(console, offsets['console.log'], end_offsets['console.log']):
        message = ANSI.sub('', line.strip())
        prefix = CONSOLE_PREFIX.match(message)
        detail = message[prefix.end():] if prefix else message
        source = prefix.groups() if prefix else None
        replica = VLLM_REPLICA.search(detail)
        if replica and prefix and prefix[1]:
            devices = replica[3].rstrip(',').split(',')
            replicas[int(prefix[1])] = {
                'replica_rank': int(replica[1]), 'node_rank': int(replica[2]), 'cuda_visible_devices': devices,
                'physical_gpu_ids': [physical_by_uuid[device] for device in devices if device in physical_by_uuid],
            }
        task = RAY_TASK.search(detail)
        frame = TRACE_FRAME.match(detail)
        if task or detail == 'Traceback (most recent call last):':
            trace_frames.clear()
            trace_task = {'name': task[1], 'pid': int(task[2])} if task else None
            trace_prefix = source
        if frame:
            if source != trace_prefix:
                trace_frames.clear()
                trace_task = None
                trace_prefix = source
            trace_frames.append({'path': frame[1], 'line': int(frame[2]), 'function': frame[3],
                                 'byte_offset': offset})
        for key, marker in ERRORS:
            if key not in evidence and marker in line:
                item = evidence[key] = {'byte_offset': offset, 'message': message[:4096]}
                if prefix and prefix[1]:
                    item['console_pid'] = int(prefix[1])
                if key in ('cuda_device_assert', 'cuda_illegal_address', 'cuda_invalid_resource_handle',
                           'sampler_topk_validation') and trace_frames and source == trace_prefix:
                    item['reported_trace_frames'] = list(trace_frames)
                    if trace_task:
                        item['ray_task'] = trace_task
                    if prefix and prefix[2]:
                        item['rank'] = int(prefix[2])
                if key == 'vllm_scheduler_dump':
                    scheduler = scheduler_snapshot(detail)
    for item in evidence.values():
        task = item.get('ray_task', {})
        pid = task.get('pid') if task.get('name', '').startswith('vLLMHttpServer.') else item.get('console_pid')
        if pid in replicas:
            item['vllm_replica'] = {'pid': pid, **replicas[pid]}

    phases = deque(maxlen=16)
    updates = 0
    last_step = None
    last_evaluation = None
    resources = None
    first_failed_phase = None
    resources_before_failure = None
    lowest_host_memory_sample = None
    error = None
    events = logs / 'training_events.jsonl'
    for _, line in log_lines(events, offsets['training_events.jsonl'], end_offsets['training_events.jsonl']):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if row['event'] in ('phase_start', 'phase_end'):
            phase = {key: row[key] for key in ('time', 'event', 'phase', 'status', 'step',
                                               'seconds', 'valid_tokens', 'trajectories') if key in row}
            phases.append(phase)
            if row['event'] == 'phase_end' and row['status'] == 'failed' and first_failed_phase is None:
                first_failed_phase = phase
                resources_before_failure = resources
            if (row['event'] == 'phase_end' and row['status'] == 'completed'
                    and row['phase'] == 'bare_student_benchmark_evaluation'):
                last_evaluation = row['step']
        elif row['event'] == 'optimizer_update_committed':
            updates += 1
            last_step = row['step']
        elif row['event'] == 'resources':
            resources = {key: row[key] for key in ('time', 'gpus', 'host_memory') if key in row}
            host_memory = row.get('host_memory')
            if host_memory and (lowest_host_memory_sample is None
                                or host_memory['available_bytes'] < lowest_host_memory_sample['available_bytes']):
                lowest_host_memory_sample = {'time': row['time'], **host_memory}
        elif row['event'] == 'job_finished':
            error = row.get('error')

    packages = {}
    for name in ('vllm', 'torch', 'triton', 'transformers', 'ray', 'flash-attn'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None

    plan_path = logs.parent / 'metadata/plan.json'
    plan = json.loads(plan_path.read_text()) if plan_path.is_file() else {}
    return {
        'schema': 'steer_opd_training_failure_v1', 'exit_code': exit_code, 'driver_pid': record['pid'],
        'gpu_admission': record['gpus'], 'packages': packages, 'last_resources': resources,
        'rollout_token_trace_enabled': record.get('rollout_token_trace_enabled', False),
        'committed_updates_this_attempt': updates, 'last_committed_step_this_attempt': last_step,
        'last_completed_evaluation_this_attempt': last_evaluation, 'recent_phases': list(phases),
        'first_failed_phase': first_failed_phase, 'last_resources_before_failure': resources_before_failure,
        'lowest_host_memory_sample': lowest_host_memory_sample,
        'driver_error': error, 'console_evidence': evidence, 'vllm_scheduler': scheduler,
        'plan': {key: plan[key] for key in ('binding', 'student', 'sampling_policy', 'resource_mode') if key in plan},
        'logs': {name: {'path': str(logs / name), 'attempt_start_byte': start,
                        'read_through_byte': end_offsets[name]} for name, start in offsets.items()},
    }


def save_failure_report(folder, logs, record, exit_code):
    report = build_failure_report(logs, record, exit_code)
    report['rollout_token_trace_files'] = sorted(str(path.relative_to(folder))
                                                 for path in (folder / TRACE_DIR).glob('worker_*.json'))
    atomic_json(folder / 'failure.json', report)
