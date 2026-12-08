"""V2 S0 offline completion (100% EasySteer vLLM, zero HF): pp=2.0 prefill, 64-probe set, paired 2B, A/B/C/D ablation."""
import argparse
from collections import defaultdict
import importlib.metadata
import json
from pathlib import Path

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.p0_diagnostics import (
    UnavailableDirection,
    auc,
    correctness_direction,
    metric_inputs,
    native_activation_means,
    native_logprob_means,
    paired_correctness_direction,
    same_question_auc,
    style_geometry,
    style_weights,
    summarize_advantages,
)
from steer_opd.p0_reference import CONTEXT, GOLD, QUESTIONS, TEACHER, TOKENIZER, generate, pool_answers
from steer_opd.p0_report import GAMMAS, LAMBDAS, MIN_ESC, advantage_rows, gate
from steer_opd.p0_scoring import OPERATORS, STRENGTHS, load_scores
from steer_opd.p0_screen import (
    AUDIT_COUNT,
    FIT_BATCH_SIZE,
    FIT_COUNT,
    OUTPUT as BASE_S0_OUTPUT,
    STUDENT,
    STUDENT_MAX_NEW,
    committed_file,
    load_codec,
)
from steer_opd.resumable_core import ROOT, atomic_json, atomic_torch, digest, read_json
from steer_opd.training.p0_protocol import LAYERS, REPETITION_STOP, SEED, gold_answers, graded_correct


OUTPUT = 'outputs/step_6_summary/p0_v2/s0_v2'
TEACHER_PP2_ROLLOUTS = 'outputs/step_1_rollout/teacher/teacher_rollouts.json'
PROBE_SIZE = 64
PROBE_STUDENT_MAX_NEW = 16384
PROBE_CANDIDATE_LIMIT = 384
PROBE_SAMPLE_BATCH = 128
POOL_BATCH_SIZE = 32
CAPTURE_CHUNK = 64
STYLE_VARIANTS = ('A_unfiltered', 'B_health_only', 'C_fit_paired', 'D_probe64_paired')
ABLATION_VARIANTS = ('A_unfiltered', 'B_health_only', 'C_fit_paired')
ABLATION_LAYERS = ('35', '39')
ABLATION_ALPHA = 0.03


def _code_hash():
    return file_sha256(Path(__file__))


def _stage_key(**values):
    return digest({'schema': 'p0_s0_v2_easysteer', 'code': _code_hash(),
                   'questions': file_sha256(ROOT / QUESTIONS),
                   'gold': file_sha256(ROOT / GOLD), **values})


def _cond_name(variant, layer, operator, alpha):
    return f'{variant}_l{layer}_{operator}_{alpha:g}'


def _h16_entropy(top16_logps):
    """Conditional Top-16 entropy (nats) per position from raw Top-16 logprobs."""
    probs = torch.softmax(top16_logps.float(), dim=-1)
    return -(probs * probs.clamp_min(1e-12).log()).sum(-1)


def _load_sharded_projections(folder):
    receipt = read_json(folder / 'complete.json')
    stage = StageCheckpoint(folder, receipt['binding'])
    loaded = stage.load()
    if not loaded:
        raise ValueError(f'Incomplete sharded projections at {folder}')
    rows = [row for path in sorted(loaded['files'])
            for row in torch.load(folder / path, weights_only=True, map_location='cpu')]
    if len(rows) != loaded['trajectories']:
        raise ValueError(f'Projection count mismatch in {folder}: {len(rows)} vs {loaded["trajectories"]}')
    return rows


def _load_condition_scores(folder):
    receipt = read_json(folder / 'complete.json')
    stage = StageCheckpoint(folder, receipt['binding'])
    loaded = stage.load()
    if not loaded:
        raise ValueError(f'Incomplete EasySteer scores at {folder}')
    rows = torch.load(folder / 'scores.pt', weights_only=True, map_location='cpu')
    if len(rows) != loaded['trajectories']:
        raise ValueError(f'Score count mismatch in {folder}: {len(rows)} vs {loaded["trajectories"]}')
    return rows


def grade_teacher(output, teacher_rollouts_path):
    from steer_opd.training.verl_entry import activate_verl

    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    raw = read_json(teacher_rollouts_path)
    if len(raw) != len(questions) or [r['id'] for r in raw] != [q['id'] for q in questions]:
        raise ValueError('pp=2.0 teacher_rollouts.json IDs do not match frozen 1024-question pool')
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    if any(r.get('model_content_id') != teacher_id for r in raw):
        raise ValueError('pp=2.0 teacher_rollouts.json model_content_id differs from current frozen teacher')
    activate_verl()
    stage = StageCheckpoint(output / 'teacher_graded', _stage_key(
        stage='grade_teacher', source=file_sha256(teacher_rollouts_path), teacher=teacher_id,
        math_verify=importlib.metadata.version('math-verify')))
    if stage.load():
        return
    rows = []
    for q, row in zip(questions, raw, strict=True):
        normal_stop = row['finish_reason'] == 'stop' and row.get('stop_reason') != REPETITION_STOP
        repeated = row['finish_reason'] == 'repetition' or row.get('stop_reason') == REPETITION_STOP
        rows.append({
            'id': q['id'],
            'seed': row.get('seed', SEED),
            'text': row['text'],
            'finish_reason': row['finish_reason'],
            'stop_reason': row.get('stop_reason'),
            'normal_stop': normal_stop,
            'repeated': repeated,
            'correct': graded_correct(row['text'], q['gold']),
        })
    path = stage.output / 'references.json'
    atomic_json(path, rows)

    def _stats(subset):
        return {
            'total': len(subset),
            'normal_stop': sum(r['normal_stop'] for r in subset),
            'correct': sum(r['correct'] for r in subset),
            'correct_and_stop': sum(r['correct'] and r['normal_stop'] for r in subset),
            'repeated': sum(r['repeated'] for r in subset),
            'length': sum(r['finish_reason'] == 'length' for r in subset),
        }

    summary = {
        'all': _stats(rows),
        'fit_0_127': _stats(rows[:FIT_COUNT]),
        'audit_128_255': _stats(rows[FIT_COUNT:FIT_COUNT + AUDIT_COUNT]),
        'pool_256_1023': _stats(rows[FIT_COUNT + AUDIT_COUNT:]),
    }
    stage.commit([path], teacher_content_id=teacher_id, summary=summary)
    print(json.dumps({'stage': 'grade_teacher', **summary}, indent=2), flush=True)


def sample_probe(output, *, candidate_limit=PROBE_CANDIDATE_LIMIT):
    from steer_opd.training.sleep_engine import create_sleep_engine

    teacher_path = committed_file(output / 'teacher_graded', 'references.json')
    teacher_rows = read_json(teacher_path)
    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    pool_questions = [q for q, t in zip(questions[FIT_COUNT + AUDIT_COUNT:],
                                        teacher_rows[FIT_COUNT + AUDIT_COUNT:], strict=True)
                      if t['correct'] and t['normal_stop']]
    if candidate_limit is not None:
        pool_questions = pool_questions[:candidate_limit]
    student_id = checkpoint_content_id(ROOT / STUDENT)
    identity = _stage_key(stage='sample_probe', teacher_graded=file_sha256(teacher_path),
                          student=student_id, student_max_new=PROBE_STUDENT_MAX_NEW,
                          candidates=[q['id'] for q in pool_questions])
    codec = load_codec(STUDENT)
    engine = None
    manifest_shards = []
    for start in range(0, len(pool_questions), PROBE_SAMPLE_BATCH):
        group = pool_questions[start:start + PROBE_SAMPLE_BATCH]
        stage = StageCheckpoint(output / 'probe_student' / f'{start:04d}',
                                digest({'sampling': identity, 'ids': [q['id'] for q in group]}))
        path = stage.output / 'rollouts.json'
        if not stage.load():
            if engine is None:
                engine = create_sleep_engine(ROOT / STUDENT, codec.support_size,
                                             max_model_len=1024 + PROBE_STUDENT_MAX_NEW,
                                             tensor_parallel_size=1, memory=0.8, batch_invariant=True)
            rows = generate(engine, codec, group, max_new_tokens=PROBE_STUDENT_MAX_NEW,
                            seeds=(SEED,), observed_logps=False)
            atomic_json(path, rows)
            stage.commit([path], question_count=len(group), rollout_count=len(rows))
            print(f'S0-v2 probe student sampling (16K): {start + len(group)}/{len(pool_questions)}', flush=True)
        manifest_shards.append(path)
    parent = StageCheckpoint(output / 'probe_student', identity)
    if not parent.load():
        parent.commit(manifest_shards, total_candidates=len(pool_questions), student_content_id=student_id)


def select_probe(output):
    from steer_opd.training.verl_entry import activate_verl

    teacher_path = committed_file(output / 'teacher_graded', 'references.json')
    probe_receipt = read_json(output / 'probe_student' / 'complete.json')
    probe_parent = StageCheckpoint(output / 'probe_student', probe_receipt['binding'])
    if not probe_parent.load():
        raise ValueError('Probe student sampling is incomplete')
    shard_paths = [output / 'probe_student' / rel for rel in sorted(probe_receipt['files'])]
    activate_verl()
    stage = StageCheckpoint(output / 'probe64', _stage_key(
        stage='select_probe', teacher_graded=file_sha256(teacher_path),
        shards=[file_sha256(p) for p in shard_paths], probe_size=PROBE_SIZE,
        max_student_tokens=PROBE_STUDENT_MAX_NEW, math_verify=importlib.metadata.version('math-verify')))
    if stage.load():
        return
    questions = {q['id']: q for q in gold_answers(ROOT / QUESTIONS, ROOT / GOLD)}
    teacher_by_id = {r['id']: r for r in read_json(teacher_path)}
    qualifying = []
    total_sampled = 0
    for shard in shard_paths:
        for row in read_json(shard):
            total_sampled += 1
            qid = row['id']
            t = teacher_by_id[qid]
            n_tokens = len(row['token_ids'])
            if row['normal_eos'] and t['correct'] and t['normal_stop']:
                if graded_correct(row['text'], questions[qid]['gold']):
                    qualifying.append({
                        'id': qid,
                        'question': questions[qid]['question'],
                        'gold': questions[qid]['gold'],
                        'student_token_count': n_tokens,
                        'student_text': row['text'],
                        'student_finish_reason': row['finish_reason'],
                        'teacher_text': t['text'],
                        'teacher_finish_reason': t['finish_reason'],
                    })
    if len(qualifying) < PROBE_SIZE:
        raise ValueError(f'Only {len(qualifying)} qualifying 16K paired probe questions found; need {PROBE_SIZE}')
    selected = qualifying[:PROBE_SIZE]
    payload = {
        'probe_size': len(selected),
        'total_candidates_sampled': total_sampled,
        'total_qualifying': len(qualifying),
        'max_student_tokens': PROBE_STUDENT_MAX_NEW,
        'disjoint_from_fit_and_audit': True,
        'probe_ids': [item['id'] for item in selected],
        'items': selected,
    }
    path = stage.output / 'probe_set.json'
    atomic_json(path, payload)
    stage.commit([path], probe_size=len(selected), total_qualifying=len(qualifying),
                 total_candidates_sampled=total_sampled)
    print(json.dumps({'stage': 'select_probe', 'probe_size': len(selected),
                      'total_qualifying': len(qualifying), 'total_candidates_sampled': total_sampled}), flush=True)


def pool_activations(output):
    from steer_opd.stage_contracts import codec_key
    from steer_opd.training.sleep_engine import create_sleep_engine

    teacher_path = committed_file(output / 'teacher_graded', 'references.json')
    probe_path = committed_file(output / 'probe64', 'probe_set.json')
    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']

    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    question_map = {q['id']: q['question'] for q in questions}
    teacher_rows = read_json(teacher_path)
    fit_teacher_rows = [{'id': r['id'], 'text': r['text']} for r in teacher_rows[:FIT_COUNT]]
    probe_items = read_json(probe_path)['items']
    probe_teacher_rows = [{'id': item['id'], 'text': item['teacher_text']} for item in probe_items]
    probe_student_rows = [{'id': item['id'], 'text': item['student_text']} for item in probe_items]

    tasks = [
        ('teacher_fit', fit_teacher_rows, file_sha256(teacher_path)),
        ('teacher_probe', probe_teacher_rows, file_sha256(probe_path)),
        ('student_probe', probe_student_rows, file_sha256(probe_path)),
    ]
    engine = None
    for name, rows, source_hash in tasks:
        stage = StageCheckpoint(output / 'pools' / name, _stage_key(
            stage=f'pool_{name}', source=source_hash, teacher=teacher_id, codec=codec_id,
            layers=list(LAYERS), context=CONTEXT))
        if stage.load():
            continue
        if engine is None:
            engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                         tensor_parallel_size=1, memory=0.90, enforce_eager=True,
                                         disable_autotune=True)
        pooled_by_id = {}
        for start in range(0, len(rows), POOL_BATCH_SIZE):
            chunk = rows[start:start + POOL_BATCH_SIZE]
            pooled = pool_answers(engine, codec, question_map, chunk, hidden_size=hidden_size, layers=LAYERS)
            for row, vecs in zip(chunk, pooled, strict=True):
                pooled_by_id[row['id']] = vecs
            print(f'S0-v2 pool {name}: {start + len(chunk)}/{len(rows)}', flush=True)
        path = stage.output / 'pools.pt'
        atomic_torch(path, pooled_by_id)
        stage.commit([path], count=len(pooled_by_id),
                     populated=sum(v is not None for v in pooled_by_id.values()),
                     teacher_content_id=teacher_id, teacher_codec=codec_id)


def fit_directions(output, base_s0):
    from steer_opd.stage_contracts import codec_key

    teacher_path = committed_file(output / 'teacher_graded', 'references.json')
    probe_path = committed_file(output / 'probe64', 'probe_set.json')
    student_graded_path = committed_file(base_s0 / 'graded', 'rollouts.json')
    teacher_fit_path = committed_file(output / 'pools' / 'teacher_fit', 'pools.pt')
    teacher_probe_path = committed_file(output / 'pools' / 'teacher_probe', 'pools.pt')
    student_probe_path = committed_file(output / 'pools' / 'student_probe', 'pools.pt')

    questions = gold_answers(ROOT / QUESTIONS, ROOT / GOLD)
    fit_ids = [q['id'] for q in questions[:FIT_COUNT]]
    student_pool_paths = [committed_file(base_s0 / 'directions' / f'{start:04d}', 'student_pools.pt')
                          for start in range(0, FIT_COUNT, FIT_BATCH_SIZE)]

    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    stage = StageCheckpoint(output / 'directions', _stage_key(
        stage='fit_directions',
        teacher_graded=file_sha256(teacher_path),
        probe=file_sha256(probe_path),
        student_graded=file_sha256(student_graded_path),
        teacher_fit=file_sha256(teacher_fit_path),
        teacher_probe=file_sha256(teacher_probe_path),
        student_probe=file_sha256(student_probe_path),
        student_fit_pools=[file_sha256(p) for p in student_pool_paths],
        teacher=teacher_id, codec=codec_id, layers=list(LAYERS)))
    if stage.load():
        return

    fit_id_set = set(fit_ids)
    student_rows_by_q = defaultdict(list)
    for row in read_json(student_graded_path):
        if row['id'] in fit_id_set:
            student_rows_by_q[row['id']].append(row)

    student_fit_entries = defaultdict(list)
    for start, pool_path in zip(range(0, FIT_COUNT, FIT_BATCH_SIZE), student_pool_paths, strict=True):
        group = fit_ids[start:start + FIT_BATCH_SIZE]
        rows = [row for qid in group for row in student_rows_by_q[qid]]
        pools = torch.load(pool_path, map_location='cpu', weights_only=True)
        for row, pool in zip(rows, pools, strict=True):
            student_fit_entries[row['id']].append((row, pool))

    teacher_by_id = {r['id']: r for r in read_json(teacher_path)}
    teacher_fit_pools = torch.load(teacher_fit_path, map_location='cpu', weights_only=True)
    teacher_probe_pools = torch.load(teacher_probe_path, map_location='cpu', weights_only=True)
    student_probe_pools = torch.load(student_probe_path, map_location='cpu', weights_only=True)
    probe_ids = read_json(probe_path)['probe_ids']

    directions = {}
    geometry = {}
    for layer in map(str, LAYERS):
        layer_dirs = {'style': {}, 'reference_centroid': {}}
        layer_geom = {'style': {}, 'correctness': {}, 'pairwise_cosines': {}}

        s_a, t_a = [], []
        s_b, t_b = [], []
        s_c, t_c = [], []
        mixed_groups = []
        global_pools, global_labels = [], []

        for qid in fit_ids:
            t_row = teacher_by_id[qid]
            t_pool = teacher_fit_pools[qid]
            entries = student_fit_entries[qid]

            valid_all = [p[layer] for _, p in entries if p is not None]
            if t_pool is not None and valid_all:
                s_a.append(torch.stack(valid_all).mean(0))
                t_a.append(t_pool[layer])

            valid_eos = [p[layer] for r, p in entries if p is not None and r['normal_eos']]
            if t_pool is not None and t_row['normal_stop'] and valid_eos:
                s_b.append(torch.stack(valid_eos).mean(0))
                t_b.append(t_pool[layer])

            valid_paired = [p[layer] for r, p in entries if p is not None and r['correct'] and r['normal_eos']]
            if t_pool is not None and t_row['correct'] and t_row['normal_stop'] and valid_paired:
                s_c.append(torch.stack(valid_paired).mean(0))
                t_c.append(t_pool[layer])

            pos = [p[layer] for r, p in entries if p is not None and not r['repeated_without_eos'] and r['correct']]
            neg = [p[layer] for r, p in entries if p is not None and not r['repeated_without_eos'] and not r['correct']]
            if pos and neg:
                mixed_groups.append((pos, neg))
            for r, p in entries:
                if p is not None and not r['repeated_without_eos']:
                    global_pools.append(p[layer])
                    global_labels.append(bool(r['correct']))

        s_d = [student_probe_pools[qid][layer] for qid in probe_ids
               if student_probe_pools[qid] is not None and teacher_probe_pools[qid] is not None]
        t_d = [teacher_probe_pools[qid][layer] for qid in probe_ids
               if student_probe_pools[qid] is not None and teacher_probe_pools[qid] is not None]

        for variant_name, s_list, t_list in (
            ('A_unfiltered', s_a, t_a),
            ('B_health_only', s_b, t_b),
            ('C_fit_paired', s_c, t_c),
            ('D_probe64_paired', s_d, t_d),
        ):
            try:
                vec, geom = style_geometry(s_list, t_list)
            except UnavailableDirection as err:
                layer_geom['style'][variant_name] = {'matched_questions': len(s_list), 'unavailable': str(err)}
            else:
                layer_dirs['style'][variant_name] = vec
                layer_dirs['reference_centroid'][variant_name] = torch.stack(t_list).float().mean(0)
                layer_geom['style'][variant_name] = geom

        try:
            vec_paired, geom_paired = paired_correctness_direction(mixed_groups)
        except UnavailableDirection as err:
            layer_geom['correctness']['paired'] = {'mixed_questions': len(mixed_groups), 'unavailable': str(err)}
        else:
            layer_dirs['correctness_paired'] = vec_paired
            layer_geom['correctness']['paired'] = geom_paired

        try:
            vec_global = correctness_direction(global_pools, global_labels)
        except UnavailableDirection as err:
            layer_geom['correctness']['global'] = {'unavailable': str(err)}
        else:
            layer_dirs['correctness_global'] = vec_global
            layer_geom['correctness']['global'] = {
                'correct_pools': sum(global_labels),
                'wrong_pools': len(global_labels) - sum(global_labels),
            }

        named_vecs = {**layer_dirs['style']}
        if 'correctness_paired' in layer_dirs:
            named_vecs['correctness_paired'] = layer_dirs['correctness_paired']
        if 'correctness_global' in layer_dirs:
            named_vecs['correctness_global'] = layer_dirs['correctness_global']
        names = list(named_vecs)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                layer_geom['pairwise_cosines'][f'{a}__vs__{b}'] = float(torch.dot(named_vecs[a], named_vecs[b]))

        directions[layer] = layer_dirs
        geometry[layer] = layer_geom

    bank_path = stage.output / 'directions.pt'
    geom_path = stage.output / 'geometry.json'
    atomic_torch(bank_path, directions)
    atomic_json(geom_path, geometry)
    stage.commit([bank_path, geom_path], teacher_content_id=teacher_id, teacher_codec=codec_id,
                 layers=list(LAYERS), probe_size=len(probe_ids))
    print(json.dumps({'stage': 'fit_directions', 'geometry': geometry}, indent=2), flush=True)


def _route1_conditions(bank, *, include_ablation=True):
    specs = []
    # 1. Full 18-grid for primary D_probe64_paired (L29/L35/L39 x slerp/norm_add x 0.02/0.03/0.05)
    for layer in map(str, LAYERS):
        if 'D_probe64_paired' in bank[layer]['style']:
            for op in OPERATORS:
                for alpha in STRENGTHS:
                    specs.append((_cond_name('D_probe64_paired', layer, op, alpha),
                                  'D_probe64_paired', layer, op, alpha))
    # 2. Filtering ablation (A/B/C) on L35 and L39 at alpha=0.03 (12 conditions)
    if include_ablation:
        for layer in ABLATION_LAYERS:
            for variant in ABLATION_VARIANTS:
                if variant in bank[layer]['style']:
                    for op in OPERATORS:
                        specs.append((_cond_name(variant, layer, op, ABLATION_ALPHA),
                                      variant, layer, op, ABLATION_ALPHA))
    return specs


def score_easysteer(output, base_s0, *, include_ablation=True):
    """Single EasySteer vLLM session: Route 2 projections + Vanilla + all Route 1 conditions."""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    from steer_opd.easysteer_extraction import capture_budgets
    from steer_opd.easysteer_static import build_spec, fixed_prefix_scores
    from steer_opd.stage_contracts import codec_key
    from steer_opd.training.sleep_engine import create_sleep_engine

    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    bank = torch.load(bank_path, weights_only=True, map_location='cpu')
    native_rows = [row['native']['teacher'] for row in trajectories]
    if any(not r['token_ids'] or len(r['prompt_token_ids']) + len(r['token_ids']) > CONTEXT for r in native_rows):
        raise ValueError('A held-out trajectory is empty or exceeds the frozen EasySteer context limit')

    teacher_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    codec_id = codec_key(codec)
    fit_receipt = read_json(bank_path.parent / 'complete.json')
    if fit_receipt['teacher_content_id'] != teacher_id or fit_receipt['teacher_codec'] != codec_id:
        raise ValueError('Scoring checkpoint/tokenizer differs from direction fitting')
    hidden_size = read_json(ROOT / TEACHER / 'config.json')['text_config']['hidden_size']

    base_binding = _stage_key(stage='score_easysteer', trajectories=file_sha256(trajectory_path),
                              bank=file_sha256(bank_path), teacher=teacher_id, codec=codec_id,
                              context=CONTEXT)
    proj_stage = StageCheckpoint(output / 'scores' / 'projections', digest({'base': base_binding, 'kind': 'projections'}))
    vanilla_stage = StageCheckpoint(output / 'scores' / 'vanilla_easysteer',
                                    digest({'base': base_binding, 'kind': 'vanilla_easysteer'}))
    cond_specs = _route1_conditions(bank, include_ablation=include_ablation)
    cond_stages = {name: StageCheckpoint(output / 'scores' / name, digest({'base': base_binding, 'cond': name}))
                   for name, _, _, _, _ in cond_specs}

    if proj_stage.load() and vanilla_stage.load() and all(st.load() for st in cond_stages.values()):
        print('S0-v2 EasySteer projections, vanilla and all Route 1 conditions already complete.', flush=True)
        return

    engine = create_sleep_engine(ROOT / TEACHER, codec.support_size, max_model_len=CONTEXT,
                                 tensor_parallel_size=1, memory=0.90, enforce_eager=True,
                                 disable_autotune=True)
    scheduler = engine.llm_engine.vllm_config.scheduler_config

    # Part A: Route 2 projections (unsteered capture in chunks of CAPTURE_CHUNK to bound host RAM)
    if not proj_stage.load():
        proj_shards = []
        for start in range(0, len(native_rows), CAPTURE_CHUNK):
            chunk = native_rows[start:start + CAPTURE_CHUNK]
            batch = StageCheckpoint(proj_stage.output / f'{start:04d}',
                                    digest({'stage': proj_stage.binding, 'start': start}))
            path = batch.output / 'projections.pt'
            if not batch.load():
                work = []
                for r in chunk:
                    tokens = r['prompt_token_ids'] + r['token_ids'][:-1]
                    positions = list(range(len(r['prompt_token_ids']) - 1, len(tokens)))
                    work.append((tokens, positions))
                budgets = capture_budgets(sum(len(p) for _, p in work), hidden_size,
                                          len(LAYERS), scheduler.max_num_batched_tokens)
                captured = capture(engine, [{'prompt_token_ids': t} for t, _ in work], max_tokens=1,
                                   layers=list(LAYERS), dtype='bfloat16', steering=False, seed=SEED,
                                   per_prompt_selects=[SelectSpec(prompt_positions=p) for _, p in work],
                                   **budgets)
                if list(captured.layer_ids) != list(LAYERS) or len(captured.outputs) != len(work):
                    raise ValueError('EasySteer Route 2 capture returned wrong layers or batch count')
                chunk_projs = []
                for idx, (tokens, positions) in enumerate(work):
                    if (list(captured.outputs[idx].prompt_token_ids) != tokens
                            or captured.sample_positions(idx) != positions):
                        raise ValueError(f'EasySteer Route 2 capture token/position mismatch at {start + idx}')
                    sample = captured.sample(idx)
                    item_proj = {}
                    for layer_int in LAYERS:
                        layer_str = str(layer_int)
                        states = sample[layer_int].detach().float()
                        layer_bank = bank[layer_str]
                        pdict = {'style': {}}
                        for variant, vec in layer_bank['style'].items():
                            centroid = layer_bank['reference_centroid'][variant]
                            pdict['style'][variant] = ((states - centroid) @ vec).cpu()
                        if 'correctness_paired' in layer_bank:
                            v = layer_bank['correctness_paired']
                            pdict['correctness_paired'] = float((states[len(states) // 2:] @ v).mean())
                            pdict['correctness_paired_full'] = float((states @ v).mean())
                        if 'correctness_global' in layer_bank:
                            v = layer_bank['correctness_global']
                            pdict['correctness_global'] = float((states[len(states) // 2:] @ v).mean())
                        item_proj[layer_str] = pdict
                    chunk_projs.append(item_proj)
                atomic_torch(path, chunk_projs)
                batch.commit([path], trajectories=len(chunk_projs))
                print(f'S0-v2 Route 2 capture: {start + len(chunk)}/{len(native_rows)}', flush=True)
            proj_shards.append(path)
        proj_stage.commit(proj_shards, trajectories=len(native_rows), model_content_id=teacher_id)

    # Part B: Vanilla baseline (EasySteer fixed_prefix_scores for exact same-backend logps & H16 ESC)
    if not vanilla_stage.load():
        scored = fixed_prefix_scores(engine, native_rows, [False] * len(native_rows),
                                     k=16, include_sampled=True)
        packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
        path = vanilla_stage.output / 'scores.pt'
        atomic_torch(path, packed)
        vanilla_stage.commit([path], trajectories=len(packed), model_content_id=teacher_id)
        print(f'S0-v2 EasySteer vanilla baseline done ({len(packed)} trajectories)', flush=True)

    # Part C: All Route 1 conditions via EasySteer fixed_prefix_scores (default vLLM max_num_seqs)
    for idx, (name, variant, layer_str, op, alpha) in enumerate(cond_specs, 1):
        stage = cond_stages[name]
        if stage.load():
            continue
        vec = {int(layer_str): bank[layer_str]['style'][variant]}
        specs = [build_spec(r, [True] * len(r['token_ids']), vec, operator=op, alpha=alpha, mode='fixed_prefix')
                 for r in native_rows]
        scored = fixed_prefix_scores(engine, native_rows, specs, k=16, include_sampled=True)
        packed = [{'logps': item['sampled_logps'], 'h16': _h16_entropy(item['logps'])} for item in scored]
        path = stage.output / 'scores.pt'
        atomic_torch(path, packed)
        stage.commit([path], trajectories=len(packed), model_content_id=teacher_id)
        print(f'S0-v2 EasySteer Route 1 [{idx}/{len(cond_specs)}] {name} done', flush=True)


def _eval_2b(rows, scores_list, cuts):
    groups = defaultdict(list)
    for index, row in enumerate(rows):
        groups[row['question_id']].append(index)
    scores = torch.tensor(scores_list, dtype=torch.float32)
    standardized = torch.zeros_like(scores)
    for indices in groups.values():
        values = scores[indices]
        centered = values - values.mean()
        standardized[indices] = centered / centered.square().mean().sqrt().clamp_min(1e-6)
    labels = [row['correct'] for row in rows]

    def compare(candidates):
        matched = [{**row, 'candidate': value} for row, value in zip(rows, candidates, strict=True)]
        return summarize_advantages(matched, cuts)

    result = {
        'raw_auc': auc(labels, scores) if len(set(labels)) == 2 else None,
        'within_question': same_question_auc(labels, standardized, groups.values()),
    }
    for strength in LAMBDAS:
        result[str(strength)] = {
            'all': compare([row['vanilla'] + strength * score for row, score in zip(rows, standardized, strict=True)]),
            'wrong': compare([row['vanilla'] + (0. if row['correct'] else strength * score)
                              for row, score in zip(rows, standardized, strict=True)]),
        }
    return result, standardized


def build_report(output, base_s0):
    trajectory_path = committed_file(base_s0 / 'alignment', 'trajectories.pt')
    gradient_path = committed_file(base_s0 / 'gradients', 'cosine.json')
    geometry_path = committed_file(output / 'directions', 'geometry.json')

    gradients = read_json(gradient_path)
    geometry = read_json(geometry_path)
    mode = gradients['alignment']

    trajectories = torch.load(trajectory_path, weights_only=True, map_location='cpu')
    vanilla_es = _load_condition_scores(output / 'scores' / 'vanilla_easysteer')
    vanilla_hf = load_scores(base_s0, 'vanilla')
    reference = load_scores(base_s0, 'reference')
    projections = _load_sharded_projections(output / 'scores' / 'projections')

    # Sanity check EasySteer vs HF vanilla logprobs
    diffs = [(a['logps'].float() - b['logps'].float()).abs() for a, b in zip(vanilla_es, vanilla_hf, strict=True)]
    all_diffs = torch.cat(diffs)
    backend_check = {
        'mean_abs_logp_diff_vs_hf': float(all_diffs.mean()),
        'p99_abs_logp_diff_vs_hf': float(torch.quantile(all_diffs, 0.99)),
        'max_abs_logp_diff_vs_hf': float(all_diffs.max()),
    }

    rows = advantage_rows(trajectories, vanilla_es, reference, mode)
    cuts = metric_inputs(rows)

    def compare(candidates):
        matched = [{**row, 'candidate': value} for row, value in zip(rows, candidates, strict=True)]
        return summarize_advantages(matched, cuts)

    # 1. Route 2 (2A across all 4 variants A/B/C/D, 2B paired vs global, 2A+2B paired)
    route_two = {}
    for layer in map(str, LAYERS):
        layer_proj = [projections[row['index']][layer] for row in rows]
        layer_res = {'2B_paired': {}, '2B_paired_full': {}, '2B_global': {}, '2A': {}, '2A+2B_paired': {}}
        std_paired = None
        if 'correctness_paired' in layer_proj[0]:
            layer_res['2B_paired'], std_paired = _eval_2b(rows, [p['correctness_paired'] for p in layer_proj], cuts)
            layer_res['2B_paired_full'], _ = _eval_2b(rows, [p['correctness_paired_full'] for p in layer_proj], cuts)
        if 'correctness_global' in layer_proj[0]:
            layer_res['2B_global'], _ = _eval_2b(rows, [p['correctness_global'] for p in layer_proj], cuts)

        for variant in STYLE_VARIANTS:
            if variant not in layer_proj[0].get('style', {}):
                continue
            style_scores = [native_activation_means(trajectories[row['index']]['alignment'],
                                                    p['style'][variant])[row['mask']]
                            for row, p in zip(rows, layer_proj, strict=True)]
            layer_res['2A'][variant] = {}
            layer_res['2A+2B_paired'][variant] = {}
            for gamma in GAMMAS:
                weights = [style_weights(values, gamma) for values in style_scores]
                weights_all = torch.cat(weights)
                adjusted = [row['vanilla'] * weight for row, weight in zip(rows, weights, strict=True)]
                metrics_2a = compare(adjusted)
                layer_res['2A'][variant][str(gamma)] = {
                    'weights_mean': float(weights_all.mean()),
                    'weights_q10_q50_q90': torch.quantile(weights_all, torch.tensor([0.10, 0.50, 0.90])).tolist(),
                    **metrics_2a,
                    'offline_checks': gate(metrics_2a),
                }
                if std_paired is not None:
                    combined = [val + 0.25 * score for val, score in zip(adjusted, std_paired, strict=True)]
                    metrics_comb = compare(combined)
                    layer_res['2A+2B_paired'][variant][str(gamma)] = {
                        **metrics_comb,
                        'offline_checks': gate(metrics_comb),
                    }
        route_two[layer] = layer_res

    # 2. Route 1 (all scored EasySteer conditions in output / 'scores')
    route_one = {}
    scores_root = output / 'scores'
    for variant in STYLE_VARIANTS:
        for layer in map(str, LAYERS):
            for op in OPERATORS:
                for alpha in STRENGTHS:
                    name = _cond_name(variant, layer, op, alpha)
                    cond_dir = scores_root / name
                    if not (cond_dir / 'complete.json').is_file():
                        continue
                    controlled = _load_condition_scores(cond_dir)
                    comparisons = []
                    for row in rows:
                        idx = row['index']
                        teacher_lp = native_logprob_means(trajectories[idx]['alignment'], 'teacher',
                                                          controlled[idx]['logps'])
                        comparisons.append({
                            **row,
                            'candidate': teacher_lp[row['mask']] - row['student'],
                            'entropy': vanilla_es[idx]['h16'],
                            'controlled_entropy': controlled[idx]['h16'],
                        })
                    metrics = summarize_advantages(comparisons, cuts)
                    shape = geometry[layer]['style'].get(variant, {})
                    verdict = {
                        **gate(metrics),
                        'esc': metrics.get('esc_median', 0.) >= MIN_ESC,
                        'geometry': (shape.get('d_prime') or 0.) > 0. and shape.get('fraction_positive_cosine', 0.) > 0.5,
                    }
                    verdict['all_pass'] = all(verdict.values())
                    route_one[name] = {
                        'variant': variant,
                        'layer': int(layer),
                        'operator': op,
                        'alpha': alpha,
                        'held_out_metrics': metrics,
                        'offline_checks': verdict,
                    }

    report = {
        'schema': 'p0_s0_v2_easysteer_offline_v1',
        'scoring_backend': 'easysteer_vllm_fixed_prefix',
        'esc_entropy_basis': 'conditional_top16_h16',
        'backend_sanity_vs_hf': backend_check,
        'alignment': mode,
        'retained_questions': len({row['question_id'] for row in rows}),
        'retained_trajectories': len(rows),
        'style_ability_quantiles': cuts,
        'min_median_teacher_esc': MIN_ESC,
        'geometry': geometry,
        'route_one': route_one,
        'route_two': route_two,
    }
    report_dir = output / 'offline_report'
    report_dir.mkdir(parents=True, exist_ok=True)
    path = report_dir / 'metrics.json'
    atomic_json(path, report)

    def _fmt(v, spec='.4f'):
        return 'None' if v is None else format(v, spec)

    print(f'\n=== EasySteer vs HF Vanilla Sanity Check ===\n{json.dumps(backend_check, indent=2)}')

    print('\n=== S0-v2 Geometry Summary ===')
    for layer in map(str, LAYERS):
        print(f'Layer {layer}:')
        for v in STYLE_VARIANTS:
            g = geometry[layer]['style'].get(v, {})
            if 'unavailable' in g:
                print(f'  {v:18s}: UNAVAILABLE ({g["unavailable"]})')
            else:
                print(f'  {v:18s}: n={g["matched_questions"]:3d} d\'={_fmt(g["d_prime"], ".3f")} '
                      f'loo_cos={_fmt(g["leave_one_out_cosine_mean"], ".3f")} '
                      f'pos%={_fmt(g["fraction_positive_cosine"] * 100, ".1f")}% '
                      f'norm={_fmt(g["mean_displacement_norm"], ".3f")}')
        cos = geometry[layer]['pairwise_cosines']
        print('  cosines:', {k: round(val, 4) for k, val in cos.items() if 'D_probe64_paired' in k or 'correctness_paired' in k})

    print('\n=== S0-v2 Route 2: 2B Paired vs Global ===')
    for layer in map(str, LAYERS):
        p2 = route_two[layer]['2B_paired']
        pf = route_two[layer]['2B_paired_full']
        g2 = route_two[layer]['2B_global']
        if p2 and pf and g2:
            print(f'L{layer}: paired_half raw_auc={_fmt(p2["raw_auc"])} within_auc={_fmt(p2["within_question"]["auc"])} '
                  f'| paired_full raw_auc={_fmt(pf["raw_auc"])} within_auc={_fmt(pf["within_question"]["auc"])} '
                  f'| global_half raw_auc={_fmt(g2["raw_auc"])} within_auc={_fmt(g2["within_question"]["auc"])}')
            for lam in ('0.1', '0.25', '0.5'):
                m = p2[lam]['all']
                print(f'    2B_paired(all, lam={lam}): style_red={_fmt(m["style_abs_advantage_reduction"], "+.4f")} '
                      f'compass_dR={_fmt(m["compass_pearson_increase"], "+.4f")} '
                      f'ra_margin={_fmt(m["vanilla_ra_margin"], "+.4f")}->{_fmt(m["candidate_ra_margin"], "+.4f")} '
                      f'({_fmt(m["ra_margin_increase"], "+.4f")})')

    print('\n=== S0-v2 Route 2: 2A (gamma=1.0) & 2A+2B_paired (gamma=1.0) ===')
    for layer in map(str, LAYERS):
        for v in STYLE_VARIANTS:
            if v in route_two[layer]['2A']:
                m = route_two[layer]['2A'][v]['1.0']
                mc = route_two[layer]['2A+2B_paired'].get(v, {}).get('1.0')
                comb_str = (f'ra={_fmt(mc["candidate_ra_margin"], "+.4f")} ({_fmt(mc["ra_margin_increase"], "+.4f")})'
                            if mc else 'N/A')
                print(f'L{layer} {v:18s} 2A(g=1): style_red={_fmt(m["style_abs_advantage_reduction"], "+.4f")} '
                      f'compass_dR={_fmt(m["compass_pearson_increase"], "+.4f")} '
                      f'ra={_fmt(m["candidate_ra_margin"], "+.4f")} ({_fmt(m["ra_margin_increase"], "+.4f")}) '
                      f'| 2A+2B: {comb_str}')

    print(f'\n=== S0-v2 Route 1 ({len(route_one)} scored conditions, EasySteer vLLM) ===')
    for name, item in route_one.items():
        m = item['held_out_metrics']
        chk = item['offline_checks']
        tag = 'PASS' if chk['all_pass'] else 'FAIL'
        print(f'[{tag}] {name:38s}: style_red={_fmt(m["style_abs_advantage_reduction"], "+.4f")} '
              f'compass_dR={_fmt(m["compass_pearson_increase"], "+.4f")} '
              f'ra={_fmt(m["vanilla_ra_margin"], "+.4f")}->{_fmt(m["candidate_ra_margin"], "+.4f")} '
              f'esc_med={_fmt(m.get("esc_median"))} esc_p10={_fmt(m.get("esc_p10"))} '
              f'checks={ {k: v for k, v in chk.items() if k != "all_pass"} }')
    print(f'\nSaved full report to {path}', flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('grade-teacher', 'sample-probe', 'select-probe',
                                          'pool-activations', 'fit-directions',
                                          'score-easysteer', 'report'))
    parser.add_argument('--output', type=Path, default=Path(OUTPUT))
    parser.add_argument('--base-s0', type=Path, default=Path(BASE_S0_OUTPUT))
    parser.add_argument('--teacher-rollouts', type=Path, default=Path(TEACHER_PP2_ROLLOUTS))
    parser.add_argument('--probe-candidates', type=int, default=PROBE_CANDIDATE_LIMIT)
    parser.add_argument('--skip-ablation', action='store_true')
    args = parser.parse_args()
    configure_seed(SEED)
    output = ROOT / args.output
    base_s0 = ROOT / args.base_s0
    if args.stage == 'grade-teacher':
        grade_teacher(output, ROOT / args.teacher_rollouts)
    elif args.stage == 'sample-probe':
        sample_probe(output, candidate_limit=args.probe_candidates)
    elif args.stage == 'select-probe':
        select_probe(output)
    elif args.stage == 'pool-activations':
        pool_activations(output)
    elif args.stage == 'fit-directions':
        fit_directions(output, base_s0)
    elif args.stage == 'score-easysteer':
        score_easysteer(output, base_s0, include_ablation=not args.skip_ablation)
    else:
        build_report(output, base_s0)


if __name__ == '__main__':
    main()
