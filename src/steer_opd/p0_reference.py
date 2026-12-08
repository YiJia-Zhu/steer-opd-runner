"""Resumable P0 generation, complete-answer activation capture and grading."""
import argparse
import fcntl
import importlib.metadata
from pathlib import Path

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.generation_policy import REPETITION_DETECTION, student_sampling
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.training.p0_protocol import LAYERS, SEED, gold_answers, graded_correct, rollout_health
from steer_opd.training.verl_plan import PACKAGED_DATA


TEACHER = 'assets/models/Qwen3.5-35B-A3B'
TOKENIZER = 'assets/metadata/Qwen3.5-35B-A3B'
GOLD = 'ref/sources/sft_math_reference_answers.json'
QUESTIONS = f'{PACKAGED_DATA}/questions_source.json'
OUTPUT = 'outputs/step_1_rollout/p0_v2/teacher_reference'
CONTEXT = 24576
MAX_NEW_TOKENS = 16384
BATCH_SIZE = 32


def generate(engine, codec, questions, *, max_new_tokens, seeds=(SEED,), observed_logps=False):
    from vllm import SamplingParams
    from steer_opd.generation_policy import vllm_repetition_detection
    from steer_opd.math_data import prompt_ids

    inputs = [prompt_ids(codec.tokenizer, item['question'], enable_thinking=False) for item in questions]
    allowed = codec.valid_ids if len(codec.valid_ids) != codec.support_size else None
    prompts = [{'prompt_token_ids': tokens} for tokens in inputs for _ in seeds]
    parameters = [SamplingParams(**student_sampling(), n=1, seed=seed, max_tokens=max_new_tokens,
                                 stop_token_ids=sorted(codec.eos), allowed_token_ids=allowed,
                                 repetition_detection=vllm_repetition_detection(),
                                 logprobs=0 if observed_logps else None)
                  for _ in inputs for seed in seeds]
    outputs = engine.generate(prompts, parameters, steering=False, use_tqdm=True)
    rows = []
    owners = [(question, seed) for question in questions for seed in seeds]
    for (question, seed), prompt, output in zip(owners, prompts, outputs, strict=True):
        if list(output.prompt_token_ids) != prompt['prompt_token_ids'] or len(output.outputs) != 1:
            raise ValueError(f'Unexpected rollout response for {question["id"]}, seed {seed}')
        result = output.outputs[0]
        tokens = list(result.token_ids)
        sampled_stop = tokens[-1] if tokens and result.finish_reason == 'stop' else None
        row = {'id': question['id'], 'seed': seed, 'prompt_token_ids': prompt['prompt_token_ids'],
               'text': result.text, 'token_ids': tokens, 'finish_reason': result.finish_reason,
               'stop_reason': result.stop_reason, **rollout_health(tokens, codec.eos,
                   sampled_stop_id=sampled_stop, stop_reason=result.stop_reason)}
        if observed_logps:
            row['observed_logps'] = [float(values[token].logprob)
                                     for token, values in zip(tokens, result.logprobs or (), strict=True)]
        rows.append(row)
    return rows


def pool_answers(engine, codec, questions, rows, *, hidden_size, layers=LAYERS):
    """Return CPU FP32 means of all answer-body tokens, with no context truncation."""
    import torch
    from easysteer.capture import capture
    from vllm.capture import SelectSpec
    from steer_opd.easysteer_extraction import capture_budgets
    from steer_opd.extraction import encode_answer
    from steer_opd.math_data import prompt_text

    work = []
    pooled = [None] * len(rows)
    for i, row in enumerate(rows):
        prefix = prompt_text(codec.tokenizer, questions[row['id']], enable_thinking=False)
        encoded = encode_answer(codec.tokenizer, prefix, row['text'], CONTEXT - 1)
        if encoded['context_truncated']:
            raise ValueError(f'Full answer body exceeds the frozen P0 context: {row["id"]}')
        if encoded['response_ids']:
            tokens = encoded['input_ids']
            work.append((i, tokens, list(range(len(encoded['prompt_ids']), len(tokens)))))
    if not work:
        return pooled
    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions in work), hidden_size,
                              len(layers), scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _ in work], max_tokens=1,
                     layers=list(layers), dtype='bfloat16', steering=False, seed=SEED,
                     per_prompt_selects=[SelectSpec(prompt_positions=p) for _, _, p in work], **budgets)
    if list(result.layer_ids) != list(layers) or len(result.outputs) != len(work):
        raise ValueError('P0 capture returned the wrong layers or an incomplete answer batch')
    for call, (i, tokens, positions) in enumerate(work):
        if (list(result.outputs[call].prompt_token_ids) != tokens or result.sample_positions(call) != positions
                or result.sample_token_ids(call) != [tokens[p] for p in positions]):
            raise ValueError(f'P0 capture returned different answer tokens: {rows[i]["id"]}')
        sample = result.sample(call)
        if any(states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all()
               for states in sample.values()):
            raise ValueError(f'P0 capture returned invalid activations: {rows[i]["id"]}')
        pooled[i] = {str(layer): sample[layer].detach().float().mean(0).cpu() for layer in layers}
    return pooled


def reference_identity():
    return {'schema': 'p0_teacher_reference_v1', 'questions_sha256': file_sha256(ROOT / QUESTIONS),
            'gold_sha256': file_sha256(ROOT / GOLD), 'teacher': TEACHER, 'tokenizer': TOKENIZER,
            'layers': list(LAYERS), 'seed': SEED, 'steering': False, 'enable_thinking': False,
            'capture': 'full_answer_body_fp32_mean', 'context': CONTEXT, 'max_new_tokens': MAX_NEW_TOKENS,
            'batch_size': BATCH_SIZE, 'sampling': student_sampling(), 'repetition_detection': REPETITION_DETECTION}


def batches(output, questions, binding):
    for start in range(0, len(questions), BATCH_SIZE):
        group = questions[start:start + BATCH_SIZE]
        key = digest({'reference': binding, 'ids': [row['id'] for row in group]})
        folder = output / 'batches' / f'{start:04d}'
        yield group, StageCheckpoint(folder / 'rollout', key), StageCheckpoint(folder / 'pool', key)


def cache_references(output, questions):
    from transformers import AutoTokenizer
    from steer_opd.compass_alignment import ByteLevelCodec
    from steer_opd.training.sleep_engine import create_sleep_engine

    configure_seed(SEED)
    identity = {**reference_identity(), 'teacher_content_id': checkpoint_content_id(ROOT / TEACHER),
                'vllm_version': importlib.metadata.version('vllm'),
                'implementation_sha256': file_sha256(Path(__file__))}
    tokenizer = AutoTokenizer.from_pretrained(ROOT / TOKENIZER, local_files_only=True)
    codec = ByteLevelCodec(tokenizer)
    from steer_opd.stage_contracts import codec_key
    identity['codec'] = codec_key(codec)
    manifest = output / 'identity.json'
    binding = digest(identity)
    if manifest.is_file() and read_json(manifest) != identity:
        raise ValueError('Teacher reference request changed. Use a new cache directory.')
    atomic_json(manifest, identity)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']
    engine = None
    complete = 0
    for group, rollout, pool in batches(output, questions, binding):
        finished_rollout, finished_pool = rollout.load(), pool.load()
        if finished_pool and not finished_rollout:
            raise ValueError('Teacher pool exists without its committed source rollout')
        if not finished_pool:
            if engine is None:
                engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                    tensor_parallel_size=1, memory=.90, enforce_eager=True, disable_autotune=True)
            rollouts = rollout.output / 'responses.json'
            if not finished_rollout:
                rows = generate(engine, codec, group, max_new_tokens=MAX_NEW_TOKENS)
                atomic_json(rollouts, rows)
                rollout.commit([rollouts], questions=len(rows))
            rows = read_json(rollouts)
            pooled = pool_answers(engine, codec, {q['id']: q['question'] for q in group}, rows,
                                  hidden_size=hidden_size)
            pool_path = pool.output / 'mean_activations.pt'
            atomic_torch(pool_path, dict(zip([row['id'] for row in rows], pooled, strict=True)))
            pool.commit([pool_path], questions=len(rows), response_sha256=file_sha256(rollouts),
                        populated=sum(value is not None for value in pooled))
        complete += len(group)
        print(f'Teacher reference cache: {complete}/{len(questions)}', flush=True)


def grade_references(output, questions):
    from steer_opd.training.verl_entry import activate_verl

    identity = read_json(output / 'identity.json')
    if {key: identity[key] for key in reference_identity()} != reference_identity():
        raise ValueError('Teacher reference cache does not match the P0 protocol')
    inputs = []
    with_pooled_activations = 0
    for group, rollout, pool in batches(output, questions, digest(identity)):
        pool_receipt = pool.load()
        response_path = rollout.output / 'responses.json'
        if not rollout.load() or not pool_receipt or file_sha256(response_path) != pool_receipt['response_sha256']:
            raise ValueError('Teacher generation and full-answer capture must be complete before grading')
        with_pooled_activations += pool_receipt['populated']
        inputs.append((group, response_path, pool.output / 'mean_activations.pt'))
    activate_verl()
    stage = StageCheckpoint(output / 'graded', digest({'identity': identity,
        'math_verify': importlib.metadata.version('math-verify'),
        'inputs': [(file_sha256(responses), file_sha256(means)) for _, responses, means in inputs]}))
    if stage.load():
        return
    rows = []
    for group, response_path, pool_path in inputs:
        for question, row in zip(group, read_json(response_path), strict=True):
            if question['id'] != row['id']:
                raise ValueError('Teacher responses changed their frozen question IDs')
            rows.append({**row, 'correct': graded_correct(row['text'], question['gold']),
                         'mean_activations': str(pool_path.relative_to(output))})
    path = stage.output / 'references.json'
    atomic_json(path, rows)
    stage.commit([path], questions=len(rows), with_pooled_activations=with_pooled_activations,
                 length_limited=sum(row['finish_reason'] == 'length' for row in rows),
                 repeated_without_eos=sum(row['repeated_without_eos'] for row in rows),
                 correct=sum(row['correct'] for row in rows),
                 correct_without_eos=sum(row['correct'] and not row['normal_eos'] for row in rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('check', 'cache', 'grade'))
    parser.add_argument('--output', default=OUTPUT)
    args = parser.parse_args()
    output = ROOT / args.output
    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    if args.mode == 'check':
        print({**reference_identity(), 'questions_with_gold': len(questions), 'output': str(output)})
        return
    output.mkdir(parents=True, exist_ok=True)
    with (output / 'reference.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.mode == 'cache':
            cache_references(output, questions)
        else:
            grade_references(output, questions)


if __name__ == '__main__':
    main()
