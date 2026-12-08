"""Fixed-prompt S0 rollout, cross-tokenizer alignment and candidate fitting."""
import argparse
from collections import defaultdict
from pathlib import Path

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.compass_alignment import ByteLevelCodec
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.math_data import prompt_ids
from steer_opd.p0_diagnostics import fit_layer_directions
from steer_opd.p0_reference import CONTEXT, GOLD, OUTPUT as REFERENCE_CACHE, QUESTIONS, TEACHER, TOKENIZER, generate, pool_answers
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.training.config import TrainingLossConfig
from steer_opd.training.losses import training_alignment
from steer_opd.training.p0_protocol import LAYERS, SEED, gold_answers, graded_correct, strict_positions, teacher_only_alignment


STUDENT = 'assets/models/Qwen3-4B'
REFERENCE = 'assets/models/Qwen3.5-0.8B'
OUTPUT = 'outputs/step_6_summary/p0_v2/s0'
FIT_COUNT = 128
AUDIT_COUNT = 128
SEEDS = (42, 43, 44, 45)
STUDENT_MAX_NEW = 4096
FIT_BATCH_SIZE = 16


def load_codec(path):
    from transformers import AutoTokenizer

    return ByteLevelCodec(AutoTokenizer.from_pretrained(ROOT / path, local_files_only=True))


def question_split():
    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    return questions[:FIT_COUNT], questions[FIT_COUNT:FIT_COUNT + AUDIT_COUNT]


def stage_identity(**values):
    return digest({'implementation': file_sha256(Path(__file__)), 'questions': file_sha256(ROOT / QUESTIONS),
                   'gold': file_sha256(ROOT / GOLD), 'fit_questions': FIT_COUNT, 'audit_questions': AUDIT_COUNT,
                   'seeds': SEEDS, **values})


def sample(output, questions):
    from steer_opd.training.sleep_engine import create_sleep_engine

    identity = stage_identity(stage='student_rollout', student=checkpoint_content_id(ROOT / STUDENT),
                              student_max_new=STUDENT_MAX_NEW)
    engine = None
    codec = load_codec(STUDENT)
    for start in range(0, len(questions), FIT_BATCH_SIZE):
        group = questions[start:start + FIT_BATCH_SIZE]
        stage = StageCheckpoint(output / 'student' / f'{start:04d}', digest({'sampling': identity,
                                                                           'ids': [q['id'] for q in group]}))
        if stage.load():
            continue
        if engine is None:
            engine = create_sleep_engine(ROOT / STUDENT, codec.support_size, max_model_len=1024 + STUDENT_MAX_NEW,
                                         tensor_parallel_size=1, memory=.8, batch_invariant=True)
        rows = generate(engine, codec, group, max_new_tokens=STUDENT_MAX_NEW, seeds=SEEDS, observed_logps=True)
        path = stage.output / 'rollouts.json'
        atomic_json(path, rows)
        stage.commit([path], question_count=len(group), rollout_count=len(rows))
        print(f'S0 student sampling: {start + len(group)}/{len(questions)}', flush=True)


def committed_file(folder, name):
    receipt = read_json(folder / 'complete.json')
    stage = StageCheckpoint(folder, receipt['binding'])
    if name not in stage.load()['files']:
        raise ValueError(f'S0 input is missing its committed artifact: {folder / name}')
    return folder / name


def grade(output, questions):
    from steer_opd.training.verl_entry import activate_verl

    files = [committed_file(output / 'student' / f'{start:04d}', 'rollouts.json')
             for start in range(0, len(questions), FIT_BATCH_SIZE)]
    stage = StageCheckpoint(output / 'graded', stage_identity(stage='student_grade',
                            rollouts=[file_sha256(path) for path in files]))
    if stage.load():
        return
    activate_verl()
    gold = {row['id']: row['gold'] for row in questions}
    expected = [(question['id'], seed) for question in questions for seed in SEEDS]
    rows = [row for path in files for row in read_json(path)]
    if [(row['id'], row['seed']) for row in rows] != expected:
        raise ValueError('S0 student trajectories differ from the fixed question/seed slots')
    for row in rows:
        row['correct'] = graded_correct(row['text'], gold[row['id']])
    path = stage.output / 'rollouts.json'
    atomic_json(path, rows)
    stage.commit([path], questions=len(questions), rollouts=len(rows))


def fit(output, teacher_cache, questions):
    from steer_opd.training.sleep_engine import create_sleep_engine
    from steer_opd.stage_contracts import codec_key

    student_path = committed_file(output / 'graded', 'rollouts.json')
    teacher_path = committed_file(teacher_cache / 'graded', 'references.json')
    teacher_model_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    cached_teacher = read_json(teacher_cache / 'identity.json')
    if cached_teacher['teacher_content_id'] != teacher_model_id or cached_teacher['codec'] != codec_key(codec):
        raise ValueError('Direction fitting and the reference cache must use the same frozen teacher and tokenizer')
    binding = stage_identity(stage='fit', student=file_sha256(student_path), references=file_sha256(teacher_path),
                             teacher=teacher_model_id, codec=codec_key(codec))
    stage = StageCheckpoint(output / 'directions', binding)
    if stage.load():
        return
    question_texts = {row['id']: row['question'] for row in questions}
    student, teacher = defaultdict(list), {}
    for row in read_json(student_path):
        if row['id'] in question_texts:
            student[row['id']].append(row)
    for row in read_json(teacher_path):
        if row['id'] in question_texts:
            teacher[row['id']] = row
    if student.keys() != question_texts.keys() or teacher.keys() != question_texts.keys():
        raise ValueError('Student and teacher grade caches must cover all fitting questions')

    activation_files = {}
    for row in teacher.values():
        path = teacher_cache / row['mean_activations']
        if path not in activation_files:
            committed_file(path.parent, path.name)
            activation_files[path] = torch.load(path, map_location='cpu', weights_only=True)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']
    engine = None
    offsets, references, correctness = defaultdict(list), defaultdict(list), defaultdict(list)
    ids = list(question_texts)
    for start in range(0, len(ids), FIT_BATCH_SIZE):
        group = ids[start:start + FIT_BATCH_SIZE]
        rows = [row for qid in group for row in student[qid]]
        batch = StageCheckpoint(stage.output / f'{start:04d}', digest({'fit': binding, 'ids': group}))
        path = batch.output / 'student_pools.pt'
        if not batch.load():
            if engine is None:
                engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                    tensor_parallel_size=1, memory=.90, enforce_eager=True, disable_autotune=True)
            pools = pool_answers(engine, codec, question_texts, rows, hidden_size=hidden_size)
            atomic_torch(path, pools)
            batch.commit([path], rows=len(rows))
        pools = torch.load(path, map_location='cpu', weights_only=True)
        by_question = defaultdict(list)
        for row, pool in zip(rows, pools, strict=True):
            if pool is not None and not row['repeated_without_eos']:
                by_question[row['id']].append((row['correct'], row['normal_eos'], pool))
        for qid in group:
            reference = teacher[qid]
            means = activation_files[teacher_cache / reference['mean_activations']][qid]
            matched = [pool for correct, eos, pool in by_question[qid] if correct and eos]
            paired = reference['correct'] and not reference['repeated_without_eos'] and means is not None and matched
            for layer in map(str, LAYERS):
                correctness[layer].extend((correct, pool[layer]) for correct, _, pool in by_question[qid])
                if paired:
                    offsets[layer].append(torch.stack([pool[layer] for pool in matched]).mean(0))
                    references[layer].append(means[layer])
        print(f'S0 direction fitting: {start + len(group)}/{len(ids)}', flush=True)

    directions, geometry = {}, {}
    for layer in map(str, LAYERS):
        directions[layer], geometry[layer] = fit_layer_directions(offsets[layer], references[layer], correctness[layer])
    bank, report = stage.output / 'directions.pt', stage.output / 'geometry.json'
    atomic_torch(bank, directions)
    atomic_json(report, geometry)
    stage.commit([bank, report], fitting_questions=len(questions), layers=list(LAYERS),
                 teacher_content_id=teacher_model_id, teacher_codec=codec_key(codec))


def align(output, held_out, reference=REFERENCE):
    path = committed_file(output / 'graded', 'rollouts.json')
    ids = {row['id']: row['question'] for row in held_out}
    student, teacher, weak = load_codec(STUDENT), load_codec(TOKENIZER), load_codec(reference)
    from steer_opd.stage_contracts import codec_key

    stage = StageCheckpoint(output / 'alignment', stage_identity(stage='alignment', rollouts=file_sha256(path),
                            codecs=[codec_key(codec) for codec in (student, teacher, weak)]))
    if stage.load():
        return
    counts = {'student_tokens': 0, 'valid_student_tokens': 0, 'strict_student_tokens': 0, 'valid_spans': 0,
              'strict_spans': 0, 'eos_mask_disagreements': 0, 'eos_teacher_valid': 0, 'eos_compass_valid': 0,
              'span_mask_disagreements': 0, 'strict_mask_disagreements': 0, 'repeated_without_eos': 0,
              'legacy_span_mask_disagreements': 0, 'legacy_strict_mask_disagreements': 0,
              'legacy_eos_mask_disagreements': 0, 'correct_without_eos': 0, 'correct': 0, 'rollouts': 0}
    rows = []
    for row in read_json(path):
        qid = row['id']
        if qid not in ids:
            continue
        counts['rollouts'] += 1
        counts['correct'] += row['correct']
        counts['correct_without_eos'] += row['correct'] and not row['normal_eos']
        counts['repeated_without_eos'] += row['repeated_without_eos']
        tokens = row['token_ids']
        if not tokens:
            continue
        kwargs = {'sampled_stop_id': tokens[-1] if row['normal_eos'] else None}
        legacy_vanilla = training_alignment(tokens, student, teacher, **kwargs)
        compass = training_alignment(tokens, student, teacher, reference_codec=weak,
                    settings=TrainingLossConfig(loss_type='compass_opd', reference_model=reference), **kwargs)
        pair = teacher_only_alignment(compass)
        strict = strict_positions(compass)
        counts['student_tokens'] += len(tokens)
        counts['valid_student_tokens'] += sum(compass['alignment_mask'])
        counts['strict_student_tokens'] += sum(strict)
        counts['valid_spans'] += sum(u['valid'] for u in compass['units'])
        counts['strict_spans'] += sum(strict)
        counts['span_mask_disagreements'] += sum(a != b for a, b in zip(pair['alignment_mask'], compass['alignment_mask'], strict=True))
        counts['strict_mask_disagreements'] += sum(a != b for a, b in zip(pair['p0_strict_positions'], strict, strict=True))
        counts['legacy_span_mask_disagreements'] += sum(a != b for a, b in zip(
            legacy_vanilla['alignment_mask'], compass['alignment_mask'], strict=True))
        counts['legacy_strict_mask_disagreements'] += sum(a != b for a, b in zip(
            strict_positions(legacy_vanilla), strict, strict=True))
        if row['normal_eos']:
            counts['eos_mask_disagreements'] += pair['alignment_mask'][-1] != compass['alignment_mask'][-1]
            counts['legacy_eos_mask_disagreements'] += legacy_vanilla['alignment_mask'][-1] != compass['alignment_mask'][-1]
            counts['eos_teacher_valid'] += pair['alignment_mask'][-1]
            counts['eos_compass_valid'] += compass['alignment_mask'][-1]
        if row['repeated_without_eos'] or not any(compass['alignment_mask']):
            continue
        native = {role: {'id': f'{qid}:{row["seed"]}', 'prompt_token_ids': prompt_ids(codec.tokenizer,
                         ids[qid], enable_thinking=False), 'token_ids': compass['native_response_ids'][role]}
                  for role, codec in (('teacher', teacher), ('reference', weak))}
        rows.append({'question_id': qid, 'student_raw': row['observed_logps'], 'student_prompt': row['prompt_token_ids'],
                     'alignment': compass, 'native': native, 'strict': strict, 'correct': row['correct']})
    counts['valid_multi_token_spans'] = counts['valid_spans'] - counts['strict_spans']
    counts['valid_multi_token_student_tokens'] = counts['valid_student_tokens'] - counts['strict_student_tokens']
    counts['strict_fraction_of_valid_student_tokens'] = counts['strict_student_tokens'] / max(1, counts['valid_student_tokens'])
    counts['correct_without_eos_fraction_of_correct_rollouts'] = counts['correct_without_eos'] / max(1, counts['correct'])
    report, aligned = stage.output / 'coverage.json', stage.output / 'trajectories.pt'
    atomic_json(report, counts)
    atomic_torch(aligned, rows)
    stage.commit([report, aligned], source_questions=len(ids), aligned_rollouts=len(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('sample', 'grade', 'fit', 'align'))
    parser.add_argument('--output', type=Path, default=Path(OUTPUT))
    parser.add_argument('--teacher-cache', type=Path, default=Path(REFERENCE_CACHE))
    parser.add_argument('--reference', default=REFERENCE)
    args = parser.parse_args()
    output = ROOT / args.output
    configure_seed(SEED)
    fitting, held_out = question_split()
    if args.stage == 'sample':
        sample(output, fitting + held_out)
    elif args.stage == 'grade':
        grade(output, fitting + held_out)
    elif args.stage == 'fit':
        fit(output, ROOT / args.teacher_cache, fitting)
    else:
        align(output, held_out, args.reference)


if __name__ == '__main__':
    main()
