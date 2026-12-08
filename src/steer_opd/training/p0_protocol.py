"""Shared scoring and evaluation rules for the V2 P0 experiments."""
from hashlib import sha256

from steer_opd.direction_bank import file_sha256
from steer_opd.generation_policy import REPETITION_DETECTION
from steer_opd.resumable_core import digest, read_json


LAYERS = (29, 35, 39)
SEED = 42
AIME_SAMPLES = 16
REPETITION_STOP = 'repetition_detected'


def gold_answers(question_path, gold_path, *, expected_count=1024):
    """Bind independent gold answers to the exact frozen questions by text hash."""
    questions = read_json(question_path)
    source = read_json(gold_path)
    if (source['schema'] != 'sft_math_reference_answers_v1'
            or source['frozen_questions_sha256'] != file_sha256(question_path)
            or len(questions) != expected_count or len({q['id'] for q in questions}) != expected_count):
        raise ValueError('P0 requires the frozen question pool and its matching independent gold answers')
    records = []
    for question in questions:
        key = sha256(question['question'].encode()).hexdigest()
        answer = source['answers'].get(key)
        if key != question['question_hash'] or not isinstance(answer, str) or not answer.strip():
            raise ValueError(f'Missing independent gold answer for {question["id"]}')
        records.append({'id': question['id'], 'question': question['question'], 'gold': answer})
    return records


def graded_correct(text, gold):
    from steer_opd.sft_baseline import final_boxed_answer
    from verl.utils.reward_score.math_verify import compute_score

    answer = final_boxed_answer(text)
    return bool(answer is not None and compute_score(answer, gold, timeout=10.) == 1.)


def repeated_tail(tokens):
    """Mirror the vLLM suffix test when veRL only provides a combined stop category."""
    repeats = REPETITION_DETECTION['min_count']
    max_width = min(REPETITION_DETECTION['max_pattern_size'], len(tokens) // repeats)
    return any(tokens[-width * repeats:] == tokens[-width:] * repeats
               for width in range(REPETITION_DETECTION['min_pattern_size'], max_width + 1))


def rollout_health(tokens, eos_ids, *, sampled_stop_id=None, stop_reason=None):
    eos = bool(tokens and sampled_stop_id == tokens[-1] and sampled_stop_id in eos_ids)
    repeated = not eos and (stop_reason == REPETITION_STOP or repeated_tail(tokens))
    return {'normal_eos': eos, 'repeated_without_eos': repeated}


def strict_positions(alignment):
    """Mask positions in valid 1:1 spans across every role, including verified EOS."""
    mask = [False] * len(alignment['source_token_ids'])
    for unit in alignment['units']:
        ranges = unit['ranges']
        if unit['valid'] and all(end - start == 1 for start, end in ranges.values()):
            mask[ranges['student'][0]] = True
    return mask


def teacher_only_alignment(compass):
    """Keep the common three-tokenizer units and pass only S/T values to Vanilla."""
    roles = ('student', 'teacher')
    result = {**compass, 'alignment_roles': list(roles), 'common_alignment_id': compass['alignment_id'],
              'p0_strict_positions': strict_positions(compass),
              'units': [{**unit, 'ranges': {role: unit['ranges'][role] for role in roles}} for unit in compass['units']]}
    for field in ('native_response_ids', 'tokenizer_mapping_sha256'):
        result[field] = {role: compass[field][role] for role in roles}
    if encoding := result.get('verbatim_response_encoding'):
        result['verbatim_response_encoding'] = {**encoding, 'roles': [role for role in encoding['roles'] if role in roles]}
    result.pop('alignment_id')
    result['alignment_id'] = digest(result)
    return result


def training_masks(batch, rows, scored, student_codec, gold, alignment_mode):
    """Apply the same EOS, repetition and alignment policy to both E0 losses."""
    import torch

    masks = torch.ones_like(batch.batch['response_mask'], dtype=torch.bool)
    counts = {'rollouts': len(rows), 'correct': 0, 'without_eos': 0,
              'correct_without_eos': 0, 'repeated_without_eos': 0, 'eos_supervised': 0}
    for i, (row, score) in enumerate(zip(rows, scored, strict=True)):
        tokens = row['token_ids']
        health = rollout_health(tokens, student_codec.eos, sampled_stop_id=row.get('sampled_stop_id'))
        text = student_codec.tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        correct = graded_correct(text, gold[row['question_id']])
        counts['correct'] += correct
        counts['without_eos'] += not health['normal_eos']
        counts['correct_without_eos'] += correct and not health['normal_eos']
        counts['repeated_without_eos'] += health['repeated_without_eos']
        alignment = score['alignment']
        if health['repeated_without_eos']:
            masks[i].fill_(False)
        elif alignment_mode == 'strict_1to1':
            strict = alignment['p0_strict_positions'] if 'p0_strict_positions' in alignment else strict_positions(alignment)
            masks[i, :len(tokens)] = torch.as_tensor(strict, device=masks.device)
        if health['normal_eos'] and alignment['alignment_mask'][-1] and masks[i, len(tokens) - 1]:
            counts['eos_supervised'] += 1
    counts['correct_without_eos_fraction_of_all_rollouts'] = counts['correct_without_eos'] / len(rows)
    counts['correct_without_eos_fraction_of_correct_rollouts'] = (
        counts['correct_without_eos'] / counts['correct'] if counts['correct'] else None)
    return masks, counts


def evaluation_rows(records, metadata):
    """Expand AIME into explicit unique slots so veRL can keep n=1 for MATH-500."""
    if metadata['counts'] != {'MATH-500': 500, 'AIME2025': 30}:
        raise ValueError('P0 requires full MATH-500 and AIME2025 evaluation sets')
    rows = []
    for record in records:
        info = record['extra_info']
        n = AIME_SAMPLES if info['benchmark'] == 'AIME2025' else 1
        for slot in range(n):
            qid = f'{info["question_id"]}/sample-{slot:02d}' if n > 1 else info['question_id']
            rows.append({**record, 'extra_info': {**info, 'question_id': qid,
                         'eval_sample_index': slot, 'eval_original_question_id': info['question_id']}})
    return rows, {**metadata, 'samples_per_question': {'MATH-500': 1, 'AIME2025': AIME_SAMPLES},
                  'metric': {'MATH-500': 'accuracy', 'AIME2025': 'avg@16'},
                  'sample_counts': {'MATH-500': 500, 'AIME2025': 30 * AIME_SAMPLES},
                  'seed_policy': 'seed_42_plus_sample_index'}
