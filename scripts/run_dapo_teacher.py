"""Resumable two-GPU vLLM teacher sampling on a frozen DAPO question pool."""
import argparse
import asyncio
from collections import Counter
import fcntl
from importlib.metadata import version
import json
import os
from pathlib import Path
import signal
from tempfile import NamedTemporaryFile
from time import monotonic

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.direction_bank import file_sha256
from steer_opd.generation_policy import DEFAULT_MAX_GENERATION_LENGTH, REPETITION_DETECTION, vllm_repetition_detection
from steer_opd.math_data import prompt_ids
from steer_opd.resumable_core import atomic_json, digest, read_json
from vllm.v1.worker.gpu.sample.logits_processor import LogitsProcessor


SEED = 42
TP = 2
SAMPLING = {'temperature': 1.0, 'top_p': 1.0, 'top_k': -1, 'presence_penalty': 2.0,
            'max_tokens': DEFAULT_MAX_GENERATION_LENGTH, 'seed': SEED}
LOGITS_PROCESSORS = ['run_dapo_teacher:TeacherVocabulary']


class TeacherVocabulary(LogitsProcessor):
    """Match the EasySteer reference runner's contiguous tokenizer support."""

    def __init__(self, vllm_config, req_states):
        self.limit = int(os.environ['STEER_OPD_DAPO_VOCAB_SUPPORT'])

    def apply(self, logits, ctx):
        logits[..., self.limit:] = float('-inf')
        return logits


def prepare(args):
    from transformers import AutoTokenizer

    manifest = read_json(args.data / 'manifest.json')
    questions = args.data / 'questions_source.json'
    question_hash = file_sha256(questions)
    if question_hash != manifest['question_file_sha256']:
        raise ValueError('The decontaminated DAPO question list changed')
    rows = read_json(questions)
    if len(rows) != manifest['kept_questions'] or len({r['id'] for r in rows}) != len(rows) or not rows:
        raise ValueError('Expected one record per frozen DAPO question')
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
    codec = ByteLevelCodec(tokenizer)
    if len(codec.valid_ids) != codec.support_size:
        raise ValueError('The teacher vocabulary must occupy contiguous token IDs')
    prompts = {row['id']: prompt_ids(tokenizer, row['question'], enable_thinking=False) for row in rows}
    max_prompt_tokens = max(map(len, prompts.values()))
    model_id = checkpoint_content_id(args.model, cache_dir=args.output / 'model_fingerprints')
    max_model_len = max_prompt_tokens + SAMPLING['max_tokens']
    config = {'schema': 'dapo_teacher_references_v1', 'data': question_hash, 'questions': len(rows),
              'model': str(args.model.resolve()), 'model_content_id': model_id, 'tokenizer': str(args.tokenizer.resolve()),
              'tokenizer_sha256': file_sha256(args.tokenizer / 'tokenizer.json'), 'codec': codec.mapping_sha256,
              'tokenizer_support': codec.support_size,
              'seed': SEED, 'sampling': SAMPLING, 'repetition_detection': REPETITION_DETECTION,
              'tensor_parallel_size': TP, 'enable_thinking': False, 'enable_prefix_caching': True,
              'dtype': 'bfloat16', 'head_dtype': 'float32', 'gpu_memory_utilization': args.gpu_memory_utilization,
              'stop_token_ids': sorted(codec.eos), 'max_prompt_tokens': max_prompt_tokens,
              'max_model_len': max_model_len, 'vllm': version('vllm')}
    print(json.dumps(config), flush=True)
    return rows, prompts, codec, config


def existing_rows(stream, expected_ids, binding):
    offsets, counts, tokens = {}, Counter(), 0
    stream.seek(0)
    while True:
        offset = stream.tell()
        line = stream.readline()
        if not line:
            break
        if not line.endswith(b'\n'):
            stream.seek(offset)
            stream.truncate()
            break
        row = json.loads(line)
        ident = row['id']
        if ident not in expected_ids or ident in offsets or row['job_hash'] != binding:
            raise ValueError('Saved responses do not match the frozen run')
        offsets[ident] = offset
        counts[row['finish_reason']] += 1
        tokens += len(row['token_ids'])
    return offsets, counts, tokens


def aggregate(stream, output, rows, offsets):
    target = output / 'teacher_rollouts.json'
    temporary = None
    try:
        with NamedTemporaryFile(dir=output, prefix='.teacher_rollouts-', delete=False, mode='wb') as out:
            temporary = Path(out.name)
            out.write(b'[\n')
            for index, row in enumerate(rows):
                if index:
                    out.write(b',\n')
                stream.seek(offsets[row['id']])
                out.write(stream.readline().rstrip(b'\n'))
            out.write(b'\n]\n')
            out.flush()
            os.fsync(out.fileno())
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


async def generate(args, rows, prompts, codec, config, stream, offsets, counts, tokens):
    from vllm import SamplingParams
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.sampling_params import RequestOutputKind
    from vllm.v1.engine.async_llm import AsyncLLM

    pending = iter(row for row in rows if row['id'] not in offsets)
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()
    for sig in (signal.SIGTERM, signal.SIGUSR1, signal.SIGINT):
        loop.add_signal_handler(sig, stop.set)
    engine = None
    tasks = set()
    binding = digest(config)
    clock = monotonic()
    initial = len(offsets)
    initial_tokens = tokens
    progress_path = args.output / 'progress.json'

    def progress(status):
        elapsed = monotonic() - clock
        report = {'status': status, 'completed': len(offsets), 'total': len(rows), 'finish_reasons': dict(counts),
                  'generated_tokens': tokens, 'generated_this_process': len(offsets) - initial,
                  'output_tokens_per_second': (tokens - initial_tokens) / max(elapsed, 1), 'elapsed_seconds': elapsed}
        stream.flush()
        os.fsync(stream.fileno())
        atomic_json(progress_path, report)
        print(json.dumps(report), flush=True)

    async def run_row(row):
        ident = row['id']
        latest = None
        async for latest in engine.generate({'prompt_token_ids': prompts[ident]}, params, ident):
            pass
        if latest is None or not latest.finished or len(latest.outputs) != 1:
            raise RuntimeError(f'vLLM did not return one finished response for {ident}')
        if list(latest.prompt_token_ids) != prompts[ident]:
            raise RuntimeError(f'vLLM changed the prompt for {ident}')
        answer = latest.outputs[0]
        return {**row, 'key': ident, 'seed': SEED, 'prompt_token_ids': prompts[ident],
                'token_ids': list(answer.token_ids), 'text': answer.text,
                'finish_reason': answer.finish_reason, 'stop_reason': answer.stop_reason, 'model': config['model'],
                'model_content_id': config['model_content_id'], 'steering': False, 'job_hash': binding}

    progress('initializing')
    try:
        os.environ['STEER_OPD_DAPO_VOCAB_SUPPORT'] = str(codec.support_size)
        engine = AsyncLLM.from_engine_args(AsyncEngineArgs(
            model=str(args.model), tokenizer=str(args.tokenizer), dtype=config['dtype'], tensor_parallel_size=TP,
            max_model_len=config['max_model_len'], gpu_memory_utilization=config['gpu_memory_utilization'],
            enable_prefix_caching=True, generation_config='vllm', seed=SEED,
            hf_overrides={'head_dtype': config['head_dtype']}, limit_mm_per_prompt={'image': 0, 'video': 0},
            logits_processors=LOGITS_PROCESSORS,
        ))
        params = SamplingParams(n=1, **SAMPLING, output_kind=RequestOutputKind.FINAL_ONLY,
                                repetition_detection=vllm_repetition_detection(), stop_token_ids=sorted(codec.eos))
        progress('running')
        for _ in range(args.inflight):
            if stop.is_set() or (row := next(pending, None)) is None:
                break
            tasks.add(asyncio.create_task(run_row(row)))
        last_flush = monotonic()
        while tasks and not stop.is_set():
            done, tasks = await asyncio.wait(tasks, timeout=5, return_when=asyncio.FIRST_COMPLETED)
            for future in done:
                row = future.result()
                offsets[row['id']] = stream.tell()
                stream.write((json.dumps(row, ensure_ascii=False, separators=(',', ':')) + '\n').encode())
                counts[row['finish_reason']] += 1
                tokens += len(row['token_ids'])
                if not stop.is_set() and (next_row := next(pending, None)) is not None:
                    tasks.add(asyncio.create_task(run_row(next_row)))
            if monotonic() - last_flush >= 15:
                progress('running')
                last_flush = monotonic()
        progress('generated' if len(offsets) == len(rows) else 'interrupted')
    except BaseException:
        progress('error')
        raise
    finally:
        for task in tasks:
            task.cancel()
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        if engine is not None:
            engine.shutdown()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--tokenizer', type=Path, required=True)
    parser.add_argument('--gpu-memory-utilization', type=float, default=.75)
    parser.add_argument('--inflight', type=int, default=512)
    parser.add_argument('--check', action='store_true', help='Verify dataset, tokens and model identity on CPU')
    args = parser.parse_args()
    if not 0 < args.gpu_memory_utilization < 1 or args.inflight < 1:
        parser.error('Invalid vLLM memory fraction or request buffer')
    os.environ['VLLM_WORKER_MULTIPROC_METHOD'] = 'spawn'
    os.environ['VLLM_USE_V2_MODEL_RUNNER'] = '1'
    args.output.mkdir(parents=True, exist_ok=True)
    with (args.output / 'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        rows, prompts, codec, config = prepare(args)
        if args.check:
            from vllm import SamplingParams
            from vllm.v1.worker.gpu.sample.logits_processor.loader import (
                build_custom_logits_processors_params_validator,
            )

            sampling_params = SamplingParams(**SAMPLING, repetition_detection=vllm_repetition_detection())
            validate_params = build_custom_logits_processors_params_validator(LOGITS_PROCESSORS)
            validate_params(sampling_params)
            return
        from torch.cuda import device_count

        if device_count() != TP:
            raise RuntimeError('Run this campaign inside a two-GPU Slurm allocation')
        path = args.output / 'parameters.json'
        if path.exists() and read_json(path) != config:
            raise ValueError('Existing run parameters differ from this launch')
        atomic_json(path, config)
        with (args.output / 'teacher_rollouts.jsonl').open('a+b') as stream:
            offsets, counts, tokens = existing_rows(stream, prompts.keys(), digest(config))
            if len(offsets) < len(rows):
                asyncio.run(generate(args, rows, prompts, codec, config, stream, offsets, counts, tokens))
            if len(offsets) == len(rows):
                aggregate(stream, args.output, rows, offsets)
                atomic_json(args.output / 'complete.json', {'questions': len(rows), 'finish_reasons': dict(counts),
                            'job_hash': digest(config), 'responses_sha256': file_sha256(args.output / 'teacher_rollouts.json')})
                print(f'Complete: {len(rows)} teacher responses', flush=True)


if __name__ == '__main__':
    main()
