""
from collections import defaultdict
import hashlib
import json
import math

import numpy as np
import torch

from rt_core.act_capture import capture_budgets
from rt_core.seq_encode import encode_answer
from rt_core.gen_policy import REPETITION_DETECTION, presence_penalty, vllm_repetition_detection
from rt_core.task_data import prompt_text
from rt_core.core_io import ROOT


PROTOCOL = 'proto_step_v1'
AUX_PROTO_ID = 'proto_aux_v3'
DEFAULT_REF_RECORDS = 'local/gen_records.json'
DEFAULT_EXT_REF_RECORDS = 'local/gen_records_ext.json'


def ref_records_path(experiment, max_tokens):
    path = experiment.get('ref_records')
    online = 'ref_sampling' in experiment or max_tokens is not None
    if 'ref_records' in experiment:
        if not isinstance(path, str) or not path.strip():
            raise ValueError('ref_records must be a nonempty path')
        if online:
            raise ValueError('Choose ref_records or online reference sampling, not both')
    if online:
        return None
    if path:
        return path
    data_dir = str(experiment.get('input_data_dir') or experiment.get('training_input_data_dir') or '')
    if 'dapo' in data_dir.lower() and (ROOT / DEFAULT_EXT_REF_RECORDS).is_file():
        return DEFAULT_EXT_REF_RECORDS
    return DEFAULT_REF_RECORDS


def _parse_reference_records(payload, path):
    text = payload.decode('utf-8').strip()
    if not text:
        raise ValueError(f'Expected a nonempty teacher rollout list: {path}')
    if text[0] == '[':
        records = json.loads(text)
    else:
        records = [json.loads(line) for line in text.splitlines() if line.strip()]
    if not isinstance(records, list) or not records:
        raise ValueError(f'Expected a nonempty teacher rollout list: {path}')
    return records


def load_ref_records(path, *, expected_sha256=None, return_health=False):
    payload = (ROOT / path).read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen teacher reference rollouts changed: {path}')
    records = _parse_reference_records(payload, path)

    rows = {}
    health = {}
    model_ids = set()
    for record in records:
        if not isinstance(record, dict):
            raise ValueError(f'Invalid teacher rollout record: {path}')
        qid, question, answer, model_id = (record.get(key) for key in ('id', 'question', 'text', 'model_content_id'))
        if (not all(isinstance(value, str) for value in (qid, question, answer, model_id))
                or not qid or not question or not model_id or (record.get('cal') is not False and record.get('st' + 'eering') is not False)):
            raise ValueError(f'Invalid unsteered teacher rollout identity: {qid}')
        if qid in rows:
            raise ValueError(f'Duplicate teacher rollout question ID: {qid}')
        rows[qid] = (question, answer)
        fin = record.get('finish_reason')
        sr = record.get('stop_reason')
        health[qid] = (fin in (None, 'stop')) and (sr != 'repetition_detected')
        model_ids.add(model_id)
    if len(model_ids) != 1:
        raise ValueError(f'Teacher rollouts must come from a single checkpoint: {path}')
    model_id = model_ids.pop()
    if return_health:
        return rows, sha256, model_id, health
    return rows, sha256, model_id


def filter_valid_refs(rollouts, questions, *, reference_health=None):
    ""
    from rt_core.engine.eval_proto import graded_correct

    passing = []
    graded_any = False
    for row in questions:
        qid = row['id']
        if reference_health is not None and not reference_health.get(qid, True):
            continue
        gold = str(row.get('answer', row.get('gold', '')) or '').strip()
        if not gold or qid not in rollouts:
            continue
        graded_any = True
        _, answer_text = rollouts[qid]
        if graded_correct(answer_text, gold):
            passing.append(qid)
    if not graded_any or not passing:
        return None
    return sorted(passing)


def check_batch_outputs(rows, student_tokenizer, student_eos_ids, gold_by_qid, *,
                                   teacher_passing_qids=None):
    ""
    from rt_core.engine.eval_proto import graded_correct, rollout_health

    t_pass = set(teacher_passing_qids) if teacher_passing_qids is not None else None
    n_eos = n_correct = n_pos = n_rep = 0
    pos_qids = set()
    paired_pos_qids = set()
    all_qids = set()
    for row in rows:
        qid = row['question_id']
        all_qids.add(qid)
        tokens = list(row['token_ids'])
        health = rollout_health(tokens, student_eos_ids, sampled_stop_id=row.get('sampled_stop_id'))
        is_eos = bool(health['normal_eos'])
        n_eos += int(is_eos)
        n_rep += int(health['repeated_without_eos'])
        gold = gold_by_qid.get(qid, '')
        if gold and tokens:
            text = student_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            is_correct = bool(graded_correct(text, gold))
        else:
            is_correct = False
        n_correct += int(is_correct)
        is_pos = bool(is_eos and is_correct)
        t_ok = True if t_pass is None else (qid in t_pass)
        n_pos += int(is_pos)
        if is_pos:
            pos_qids.add(qid)
            if t_ok:
                paired_pos_qids.add(qid)
        row['cal_local_positive'] = is_pos
        row['cal_local_normal_eos'] = is_eos
        row['sv_teacher_positive'] = t_ok
    return {
        'total': len(rows),
        'normal_eos': n_eos,
        'correct': n_correct,
        'positive': n_pos,
        'positive_questions': len(pos_qids),
        'paired_positive_questions': len(paired_pos_qids),
        'total_questions': len(all_qids),
        'repeated_without_eos': n_rep,
    }


def reference_text(rollouts, qid, question):
    try:
        cached_question, answer = rollouts[qid]
    except KeyError as exc:
        raise ValueError(f'Missing teacher rollout for question {qid}') from exc
    if cached_question != question:
        raise ValueError(f'Teacher rollout question text differs for {qid}')
    return answer


def reference_sampling(experiment, max_tokens):
    config = experiment.get('ref_sampling')
    if config is None:
        config = {'temperature': 1., 'top_p': 1., 'top_k': -1,
                  'presence_penalty': presence_penalty(experiment)}
    temperature, top_p, top_k = (config[key] for key in ('temperature', 'top_p', 'top_k'))
    if type(temperature) not in (int, float) or not 0 <= temperature <= 2:
        raise ValueError('Teacher reference temperature must be in [0, 2]')
    if type(top_p) not in (int, float) or not 0 < top_p <= 1:
        raise ValueError('Teacher reference top_p must be in (0, 1]')
    if type(top_k) is not int or top_k < -1:
        raise ValueError('Teacher reference top_k must be -1, 0, or a positive integer')
    return {
        'n': 1, 'temperature': float(temperature), 'top_p': float(top_p), 'top_k': top_k,
        'presence_penalty': presence_penalty(config, require_explicit=True),
        'seed': 42, 'max_tokens': max_tokens, 'repetition_detection': dict(REPETITION_DETECTION),
    }


def group_rollouts(rows, *, batch_size, rollout_n):
    groups = defaultdict(list)
    for row in rows:
        groups[row['question_id']].append(row)
    if len(groups) != batch_size or any(len(group) != rollout_n for group in groups.values()):
        raise ValueError('Mode-B requires the expected number of rollouts for every current question')
    for group in groups.values():
        first = group[0]
        if any((r['question'], r['prompt_token_ids']) != (first['question'], first['prompt_token_ids'])
               for r in group):
            raise ValueError('Mode-B rollouts for one question have different prompts')
    return list(groups.values())


def generate_references(engine, codec, groups, sampling, *, max_model_len):
    ""
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    prompts = [group[0]['prompt_token_ids'] for group in groups]
    if any(not ids or len(ids) + sampling['max_tokens'] > max_model_len for ids in prompts):
        raise ValueError('Mode-B teacher reference exceeds the teacher context')
    allowed = codec.valid_ids if codec.valid_ids != list(range(codec.support_size)) else None
    params = SamplingParams(**{**sampling, 'repetition_detection': vllm_repetition_detection()},
                            stop_token_ids=sorted(codec.eos),
                            output_kind=RequestOutputKind.FINAL_ONLY, allowed_token_ids=allowed)
    outputs = engine.generate([{'prompt_token_ids': ids} for ids in prompts], params,
                              steering=False, use_tqdm=True)
    references = []
    for ids, output in zip(prompts, outputs, strict=True):
        if list(output.prompt_token_ids) != ids or len(output.outputs) != 1:
            raise ValueError('Mode-B reference generation changed the prompt or sample count')
        references.append(output.outputs[0].text)
    return references


def collect_pair_states(engine, tokenizer, student_tokenizer, groups, references, *,
                         layer, hidden_size, max_context_len, prefix_tokens=None,
                         positive_only=False, teacher_passing_qids=None,
                         teacher_mean_cache=None, strict_positive=False,
                         return_token_units=False, teacher_unit_cache=None):
    ""








    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    has_pos_tags = positive_only and any(
        'cal_local_positive' in row for group in groups for row in group
    )
    if strict_positive and (not has_pos_tags or any(
            "cal_local_positive" not in row for group in groups for row in group)):
        raise ValueError("OpM needs verified student outcomes")
    t_pass_set = set(teacher_passing_qids) if teacher_passing_qids is not None else None
    prefix_key = int(prefix_tokens) if prefix_tokens else None

    def _select_groups(flag_key):
        selected = []
        for group, reference in zip(groups, references, strict=True):
            qid = group[0].get('question_id')
            if has_pos_tags:
                if t_pass_set is not None and qid not in t_pass_set:
                    selected.append(None)
                    continue
                if not group[0].get('sv_teacher_positive', True):
                    selected.append(None)
                    continue
                chosen = [row for row in group if row.get(flag_key)]
                selected.append(chosen if chosen else None)
            else:
                selected.append(list(group))
        return selected

    selected_groups = _select_groups('cal_local_positive')
    if has_pos_tags and not strict_positive and not any(g is not None for g in selected_groups):
        if any('cal_local_normal_eos' in row for group in groups for row in group):
            selected_groups = _select_groups('cal_local_normal_eos')

    work = []
    paired_means = []
    paired_units = [] if return_token_units else None
    cached_teacher_for_group = {}
    cached_teacher_units_for_group = {}
    for group_index, (chosen, reference) in enumerate(zip(selected_groups, references, strict=True)):
        if not chosen:
            paired_means.append(None)
            if return_token_units:
                paired_units.append(None)
            continue
        qid = chosen[0].get('question_id')
        prompt = prompt_text(tokenizer, chosen[0]['question'], enable_thinking=False)
        student_texts = student_tokenizer.batch_decode(
            [row['source_token_ids'] for row in chosen],
            skip_special_tokens=True, clean_up_tokenization_spaces=False,
        )
        cache_key = (qid, int(layer), prefix_key) if (teacher_mean_cache is not None and qid is not None) else None
        cached_t = teacher_mean_cache.get(cache_key) if cache_key is not None else None
        cached_tu = (teacher_unit_cache.get(cache_key)
                     if (return_token_units and teacher_unit_cache is not None and cache_key is not None)
                     else None)
        use_cached_t = cached_t is not None and (not return_token_units or cached_tu is not None)
        if use_cached_t:
            encodings = [encode_answer(tokenizer, prompt, answer, max_context_len) for answer in student_texts]
            usable = all(item['response_ids'] for item in encodings)
            paired_means.append([] if usable else None)
            if return_token_units:
                paired_units.append([] if usable else None)
            if usable:
                cached_teacher_for_group[group_index] = cached_t
                if return_token_units:
                    cached_teacher_units_for_group[group_index] = cached_tu
                for item in encodings:
                    resp_start = len(item['prompt_ids'])
                    resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                                if prefix_key else len(item['input_ids']))
                    tokens = item['input_ids'][:resp_end]
                    positions = list(range(resp_start, resp_end))
                    work.append((group_index, tokens, positions, None))
        else:
            encodings = [encode_answer(tokenizer, prompt, answer, max_context_len)
                         for answer in [*student_texts, reference]]
            usable = all(item['response_ids'] for item in encodings)
            paired_means.append([] if usable else None)
            if return_token_units:
                paired_units.append([] if usable else None)
            if usable:
                for idx_e, item in enumerate(encodings):
                    resp_start = len(item['prompt_ids'])
                    resp_end = (min(len(item['input_ids']), resp_start + prefix_key)
                                if prefix_key else len(item['input_ids']))
                    tokens = item['input_ids'][:resp_end]
                    positions = list(range(resp_start, resp_end))
                    store_key = cache_key if idx_e == len(encodings) - 1 else None
                    work.append((group_index, tokens, positions, store_key))
    if not work:
        return (paired_means, paired_units) if return_token_units else paired_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _ in work),
                              hidden_size, 1, scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _ in work],
                     max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _ in work],
                     **budgets)
    if list(result.layer_ids) != [layer] or len(result.outputs) != len(work):
        raise ValueError('Mode-B capture returned the wrong layer or request count')
    for i, (group_index, tokens, positions, store_key) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Mode-B capture returned a different prefix or token position')
        states = result.sample(i)[layer]
        if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
            raise ValueError('Mode-B capture returned invalid teacher activations')
        states_f = states.detach().cpu().float()
        mean_vec = states_f.mean(0)
        paired_means[group_index].append(mean_vec)
        if store_key is not None and teacher_mean_cache is not None:
            teacher_mean_cache[store_key] = mean_vec
        if return_token_units:
            norms = states_f.norm(dim=-1, keepdim=True)
            unit_vecs = (states_f / norms.clamp_min(1e-8)).to(torch.bfloat16)
            paired_units[group_index].append(unit_vecs)
            if store_key is not None and teacher_unit_cache is not None:
                teacher_unit_cache[store_key] = unit_vecs
    for group_index, cached_t in cached_teacher_for_group.items():
        paired_means[group_index].append(cached_t)
    if return_token_units:
        for group_index, cached_tu in cached_teacher_units_for_group.items():
            paired_units[group_index].append(cached_tu)
        return paired_means, paired_units
    return paired_means


def compute_op_m_scale(plan, step, vectors, summary):
    ""
    from rt_core.core_io import atomic_json, read_json

    settings = plan['settings']
    gap = 0.0
    if vectors:
        t, s = vectors[settings['layer_id']]
        if min(t.norm().item(), s.norm().item()) > 1e-8:
            gap = (s / s.norm() - t / t.norm()).norm().item()
    path = ROOT / plan['output'] / 'metadata' / 'op_m_initial.json'
    if not path.exists():
        if step != 1:
            raise ValueError('Missing initial op_m_target calibration')
        atomic_json(path, dict(binding=plan['binding'], step=step, gap=gap))
    initial = read_json(path)
    d0 = initial['gap']
    if (initial['binding'] != plan['binding'] or initial['step'] != 1 or
            not 0 <= d0 <= 2.000001 or not 0 <= gap <= 2.000001):
        raise ValueError('Invalid op_m_target calibration')
    beta = gap ** 2 / (gap ** 2 + d0 ** 2) if min(gap, d0) > 1e-7 else 0.0
    summary.update(initial_gap=d0, current_gap=gap, op_m_coeff=beta, injected=beta > 0)
    return beta


def estimate_op_l_gain(mu_t, mu_s, paired_units):
    ""




    t = mu_t.detach().cpu().to(torch.float64)
    s = mu_s.detach().cpu().to(torch.float64)
    tn, sn = float(t.norm().item()), float(s.norm().item())
    stats = {'op_l_gain': 0.0, 'op_l_delta': 0.0, 'op_l_std_act': 0.0, 'op_l_std_ref': 0.0, 'op_l_sep': 0.0}
    if not (math.isfinite(tn) and math.isfinite(sn)) or tn <= 1e-8 or sn <= 1e-8:
        return 0.0, stats
    chord = t / tn - s / sn
    if float(chord.norm().item()) < 1e-8:
        return 0.0, stats
    valid = [u for u in paired_units if u is not None and len(u) >= 2]
    if not valid:
        return 0.0, stats

    t_m1, t_m2 = [], []
    s_m1, s_m2 = [], []
    for group_units in valid:
        tu = group_units[-1].detach().cpu().to(torch.float64)
        if tu.ndim != 2 or tu.shape[0] == 0:
            continue
        tm = tu @ chord
        s_roll_m1, s_roll_m2 = [], []
        for su in group_units[:-1]:
            su_d = su.detach().cpu().to(torch.float64)
            if su_d.ndim != 2 or su_d.shape[0] == 0:
                continue
            sm = su_d @ chord
            s_roll_m1.append(float(sm.mean().item()))
            s_roll_m2.append(float((sm * sm).mean().item()))
        if not s_roll_m1:
            continue
        t_m1.append(float(tm.mean().item()))
        t_m2.append(float((tm * tm).mean().item()))
        s_m1.append(sum(s_roll_m1) / len(s_roll_m1))
        s_m2.append(sum(s_roll_m2) / len(s_roll_m2))

    if not t_m1:
        return 0.0, stats
    mean_t = sum(t_m1) / len(t_m1)
    mean_s = sum(s_m1) / len(s_m1)
    var_t = max(0.0, sum(t_m2) / len(t_m2) - mean_t * mean_t)
    var_s = max(0.0, sum(s_m2) / len(s_m2) - mean_s * mean_s)
    var_pool = 0.5 * (var_t + var_s)
    delta_m = mean_t - mean_s
    stats.update(
        op_l_delta=round(delta_m, 6),
        op_l_std_act=round(math.sqrt(var_s), 6),
        op_l_std_ref=round(math.sqrt(var_t), 6),
    )
    if not (math.isfinite(delta_m) and math.isfinite(var_pool)) or delta_m <= 1e-8 or var_pool <= 1e-12:
        return 0.0, stats
    kappa = delta_m / var_pool
    if not math.isfinite(kappa) or kappa <= 0.0:
        return 0.0, stats
    stats['op_l_gain'] = round(kappa, 4)
    stats['op_l_sep'] = round(delta_m / math.sqrt(var_pool), 4)
    return float(kappa), stats


_PAIR_OPERATORS = (
    'op_m',
    'op_e',
    'op_i',
    'op_j',
    'op_k',
    'op_l',
)


def compute_batch_state(paired_means, *, layer, operator, alpha, prev_direction=None, paired_units=None):
    valid = [means for means in paired_means if means is not None]
    differences = [torch.stack(means[:-1]).mean(0) - means[-1] for means in valid]
    summary = {'usable_questions': len(differences), 'raw_direction_norm': 0., 'injected': False}
    is_pair_op = operator in _PAIR_OPERATORS
    if not differences:
        if prev_direction is not None and operator != "op_m":
            if is_pair_op and isinstance(prev_direction, tuple) and len(prev_direction) == 2:
                mu_t, mu_s = prev_direction[0].float(), prev_direction[1].float()
                if operator == 'op_l':
                    tn, sn = mu_t.norm().item(), mu_s.norm().item()
                    if math.isfinite(tn) and math.isfinite(sn) and tn > 1e-8 and sn > 1e-8 and alpha:
                        ut, us = mu_t / tn, mu_s / sn
                        chord_n = (us - ut).norm().item()
                        if math.isfinite(chord_n) and chord_n >= 1e-8:
                            cos_ts = max(-1.0, min(1.0, float(torch.dot(ut, us).item())))
                            summary.update(
                                raw_direction_norm=chord_n,
                                prototype_angle_deg=round(math.degrees(math.acos(cos_ts)), 3),
                                op_l_gain=round(tn, 4),
                                injected=True,
                                fallback_prev_direction=True,
                            )
                            return {layer: (mu_t, mu_s)}, summary
                    return {}, summary
                direction = mu_s - mu_t
                norm = direction.norm().item()
                if math.isfinite(norm) and norm >= 1e-8 and alpha:
                    summary.update(raw_direction_norm=norm, injected=True, fallback_prev_direction=True)
                    return {layer: (mu_t, mu_s)}, summary
            elif not is_pair_op and isinstance(prev_direction, torch.Tensor):
                direction = prev_direction.float()
                norm = direction.norm().item()
                if math.isfinite(norm) and norm >= 1e-8 and alpha:
                    summary.update(raw_direction_norm=norm, injected=True, fallback_prev_direction=True)
                    return {layer: direction / norm if operator == 'op_a' else direction * alpha}, summary
        return {}, summary
    direction = torch.stack(differences).mean(0)
    norm = direction.norm().item()
    if not math.isfinite(norm):
        raise ValueError('Nonfinite dynamic SV direction')
    summary.update(raw_direction_norm=norm, injected=bool(norm >= 1e-8 and alpha))
    if not summary['injected']:
        return {}, summary
    if is_pair_op:
        mu_t = torch.stack([means[-1] for means in valid]).mean(0)
        mu_s = mu_t + direction
        ut = mu_t / mu_t.norm().clamp_min(1e-8)
        us = mu_s / mu_s.norm().clamp_min(1e-8)
        cos_ts = max(-1.0, min(1.0, float(torch.dot(ut, us).item())))
        summary['prototype_angle_deg'] = round(math.degrees(math.acos(cos_ts)), 3)
        if operator == 'op_l':
            if paired_units is None:
                raise ValueError('op_l requires paired_units from collect_pair_states(..., return_token_units=True)')
            kappa, op_l_stats = estimate_op_l_gain(mu_t, mu_s, paired_units)
            summary.update(op_l_stats)
            if kappa <= 0.0:
                summary['injected'] = False
                return {}, summary
            return {layer: (ut * kappa, us)}, summary
        return {layer: (mu_t, mu_s)}, summary
    return {layer: direction / norm if operator == 'op_a' else direction * alpha}, summary


def compute_item_states(groups, paired_means, *, layer, operator, alpha, shrinkage=0.5):
    ""
    global_vecs, summary = compute_batch_state(paired_means, layer=layer, operator=operator, alpha=alpha)
    summary['per_question'] = True
    summary['shrinkage'] = float(shrinkage)
    if not summary['injected']:
        return {}, {}, summary
    valid_pairs = [(group[0]['question_id'], torch.stack(means[:-1]).mean(0) - means[-1])
                   for group, means in zip(groups, paired_means, strict=True) if means is not None]
    global_dir = torch.stack([d for _, d in valid_pairs]).mean(0)
    g_norm = float(global_dir.norm().item())
    g_unit = global_dir / g_norm
    vectors_by_qid = {}
    cos_list = []
    w = float(shrinkage)
    for qid, dq in valid_pairs:
        dq_norm = float(dq.norm().item())
        if not math.isfinite(dq_norm) or dq_norm < 1e-8:
            vectors_by_qid[qid] = global_vecs
            continue
        dq_unit = dq / dq_norm
        cos_list.append(float(torch.dot(dq_unit, g_unit).item()))
        if operator == 'op_a':
            blended = (1.0 - w) * dq_unit + w * g_unit
            b_norm = float(blended.norm().item())
            vectors_by_qid[qid] = {layer: blended / b_norm if b_norm >= 1e-8 else g_unit}
        else:
            blended = (1.0 - w) * dq + w * global_dir
            vectors_by_qid[qid] = {layer: blended * alpha}
    summary['mean_cos_question_vs_global'] = float(sum(cos_list) / len(cos_list)) if cos_list else None
    return vectors_by_qid, global_vecs, summary


def load_aux_items(path, *, expected_sha256=None):
    payload = (ROOT / path).read_bytes()
    sha256 = hashlib.sha256(payload).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV probe set changed: {path}')
    data = json.loads(payload)
    items = data['items'] if isinstance(data, dict) and 'items' in data else data
    if not isinstance(items, list) or not items:
        raise ValueError(f'Expected a nonempty SV probe item list: {path}')
    seen = set()
    cleaned = []
    for item in items:
        if not isinstance(item, dict):
            raise ValueError(f'Invalid SV probe record: {path}')
        qid, question, gold = (item.get(k) for k in ('id', 'question', 'gold'))
        if not all(isinstance(v, str) and v.strip() for v in (qid, question, gold)):
            raise ValueError(f'SV probe record missing id, question, or gold: {qid}')
        if qid in seen:
            raise ValueError(f'Duplicate SV probe question ID: {qid}')
        seen.add(qid)
        cleaned.append({'id': qid, 'question': question, 'gold': gold})
    return cleaned, sha256


def load_aux_ref_pools(path, *, layer, expected_sha256=None):
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV probe teacher pools changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'teacher' in obj and isinstance(obj['teacher'], dict):
        obj = obj['teacher']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected a nonempty probe teacher pool dict: {path}')
    pools = {}
    expected_ndim = None
    for qid, entry in obj.items():
        if entry is None:
            continue
        if isinstance(entry, torch.Tensor):
            vec = entry
        elif isinstance(entry, dict):
            key = layer if layer in entry else str(layer)
            if key not in entry:
                raise ValueError(f'Probe teacher pools missing layer {layer} for {qid}')
            vec = entry[key]
        else:
            raise ValueError(f'Unsupported probe teacher pool entry for {qid}')
        vec = vec.detach().cpu()
        if vec.ndim == 1:
            vec = vec.float()
            if vec.shape[0] < 1 or not torch.isfinite(vec).all():
                raise ValueError(f'Invalid 1D probe teacher vector for {qid}')
        elif vec.ndim == 2:
            if vec.dtype != torch.bfloat16:
                vec = vec.float()
            if vec.shape[0] < 1 or vec.shape[1] < 1 or not torch.isfinite(vec.float()).all():
                raise ValueError(f'Invalid 2D per-token probe teacher sequence for {qid}')
        else:
            raise ValueError(f'Invalid probe teacher tensor rank {vec.ndim} for {qid}')
        if expected_ndim is None:
            expected_ndim = vec.ndim
        elif vec.ndim != expected_ndim:
            raise ValueError(f'Mixed 1D and 2D probe teacher pool entries in {path}')
        pools[str(qid)] = vec
    if not pools:
        raise ValueError(f'No usable teacher pools found at layer {layer}: {path}')
    return pools, sha256


def build_aux_batch(train_batch, probe_items, *, step, base_seed, presence_penalty_val,
                      max_new_tokens=None, split_group=False):
    ""
    import numpy as np
    from rt_core.gen_policy import PRESENCE_FIELD
    from rt_core.engine.sample_seeds import MAX_NEW_TOKENS_FIELD, ROLLOUT_GROUP_FIELD, SEED_FIELD

    n = len(probe_items)
    non_tensors = {}
    template_keys = list(train_batch.non_tensor_batch.keys())
    for key in template_keys:
        sample = train_batch.non_tensor_batch[key]
        if key == 'raw_prompt':
            if sample.ndim == 2 and sample.shape[1] == 1:
                arr = np.empty((n, 1), dtype=object)
                for i, item in enumerate(probe_items):
                    arr[i, 0] = {'role': 'user', 'content': item['question']}
            else:
                arr = np.empty(n, dtype=object)
                for i, item in enumerate(probe_items):
                    arr[i] = [{'role': 'user', 'content': item['question']}]
            non_tensors[key] = arr
        elif key == 'data_source':
            non_tensors[key] = np.array(['rt_core'] * n, dtype=object)
        elif key == 'ability':
            non_tensors[key] = np.array(['math'] * n, dtype=object)
        elif key == 'reward_model':
            arr = np.empty(n, dtype=object)
            for i in range(n):
                arr[i] = {'style': 'rule', 'ground_truth': ''}
            non_tensors[key] = arr
        elif key == 'extra_info':
            arr = np.empty(n, dtype=object)
            for i, item in enumerate(probe_items):
                arr[i] = {'question_id': item['id'], 'question': item['question'], 'split': 'cal_aux'}
            non_tensors[key] = arr
        elif key == 'uid':
            non_tensors[key] = np.array([f'cal_aux_s{step}_{i:03d}' for i in range(n)], dtype=object)
        elif key == SEED_FIELD:
            non_tensors[key] = np.full(n, int(base_seed), dtype=np.int64)
        elif key == PRESENCE_FIELD:
            non_tensors[key] = np.full(n, float(presence_penalty_val), dtype=np.float64)
        elif key == MAX_NEW_TOKENS_FIELD:
            non_tensors[key] = np.full(n, int(max_new_tokens), dtype=np.int64)
        elif key == ROLLOUT_GROUP_FIELD:
            non_tensors[key] = np.zeros(n, dtype=np.int64) if split_group else np.zeros(n, dtype=sample.dtype)
        else:
            if sample.dtype == object:
                arr = np.empty(n, dtype=object)
                for i in range(n):
                    arr[i] = sample[0]
                non_tensors[key] = arr
            else:
                non_tensors[key] = np.repeat(sample[:1], n, axis=0)
    probe_batch = type(train_batch).from_dict(non_tensors=non_tensors, meta_info=dict(train_batch.meta_info))
    return probe_batch


def score_aux_outputs(probe_items, probe_result, student_tokenizer, student_eos_ids):
    ""
    from rt_core.engine.eval_proto import graded_correct, rollout_health
    from rt_core.engine.sample_lp import STOPPED_LENGTH_FIELD

    response = probe_result.batch['responses']
    width = response.shape[1]
    attention = probe_result.batch['attention_mask']
    generated = probe_result.batch['response_mask']
    stopped_lengths = probe_result.non_tensor_batch.get(STOPPED_LENGTH_FIELD)
    if len(response) != len(probe_items):
        raise ValueError(f'Probe rollout count {len(response)} != expected {len(probe_items)}')

    passing, fallback_eos = [], []
    n_eos = n_correct = n_rep = 0
    all_lens = []
    for i, item in enumerate(probe_items):
        length = int(attention[i, -width:].sum())
        tokens = response[i, :length].tolist()
        all_lens.append(length)
        stop_id = (tokens[-1] if (length and stopped_lengths is not None
                                  and stopped_lengths[i] == length and generated[i, length - 1])
                   else None)
        health = rollout_health(tokens, student_eos_ids, sampled_stop_id=stop_id)
        text = student_tokenizer.decode(tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False)
        correct = graded_correct(text, item['gold'])
        n_eos += int(health['normal_eos'])
        n_correct += int(correct)
        n_rep += int(health['repeated_without_eos'])
        rec = {'question_id': item['id'], 'question': item['question'], 'text': text, 'token_count': length}
        if health['normal_eos'] and correct:
            passing.append(rec)
        elif health['normal_eos']:
            fallback_eos.append(rec)

    stats = {
        'total': len(probe_items),
        'normal_eos': n_eos,
        'correct': n_correct,
        'passing': len(passing),
        'repeated_without_eos': n_rep,
        'mean_tokens_all': float(sum(all_lens) / len(all_lens)) if all_lens else 0.0,
        'mean_tokens_passing': float(sum(r['token_count'] for r in passing) / len(passing)) if passing else 0.0,
    }
    return {'passing': passing, 'fallback_eos': fallback_eos, 'stats': stats}


def collect_aux_states(engine, teacher_tokenizer, records, *, layer, hidden_size, max_context_len,
                                prefix_tokens=None):
    ""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    work = []
    for rec in records:
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        if item['response_ids']:
            resp_start = len(item['prompt_ids'])
            resp_end = min(len(item['input_ids']), resp_start + int(prefix_tokens)) if prefix_tokens else len(item['input_ids'])
            tokens = item['input_ids'][:resp_end]
            positions = list(range(resp_start, resp_end))
            work.append((rec['question_id'], tokens, positions))
    if not work:
        return {}

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions in work),
                              hidden_size, 1, scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _ in work],
                     max_tokens=1, layers=[layer], dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions in work],
                     **budgets)
    if list(result.layer_ids) != [layer] or len(result.outputs) != len(work):
        raise ValueError('Mode-B probe capture returned the wrong layer or request count')
    means = {}
    for i, (qid, tokens, positions) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Mode-B probe capture returned a different prefix or token position')
        states = result.sample(i)[layer]
        if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
            raise ValueError('Mode-B probe capture returned invalid teacher activations')
        means[qid] = states.detach().cpu().float().mean(0)
    return means


def compute_aux_state(student_means, teacher_pools, *, layer, operator, alpha,
                         prev_direction=None, ema_beta=0.85, orth_axis=None):
    ""
    paired_qids = [qid for qid in student_means if qid in teacher_pools]
    summary = {
        'usable_questions': len(paired_qids),
        'raw_direction_norm': 0.0,
        'pre_orth_direction_norm': 0.0,
        'cos_raw_vs_orth_axis': None,
        'ema_direction_norm': 0.0,
        'cos_raw_vs_prev': None,
        'ema_beta': float(ema_beta),
        'injected': False,
    }
    if paired_qids:
        diffs = [student_means[qid].float() - teacher_pools[qid].float() for qid in paired_qids]
        raw_dir = torch.stack(diffs).mean(0)
        pre_norm = float(raw_dir.norm().item())
        if not math.isfinite(pre_norm):
            raise ValueError('Nonfinite probe dynamic SV direction')
        summary['pre_orth_direction_norm'] = pre_norm
        if orth_axis is not None:
            u = orth_axis.detach().cpu().float()
            u_norm = float(u.norm().item())
            if not math.isfinite(u_norm) or u_norm < 1e-8 or u.shape != raw_dir.shape:
                raise ValueError('Invalid orthogonalization axis for dynamic SV')
            u = u / u_norm
            if pre_norm >= 1e-8:
                summary['cos_raw_vs_orth_axis'] = float(
                    torch.nn.functional.cosine_similarity(raw_dir.unsqueeze(0), u.unsqueeze(0)).item()
                )
            raw_dir = raw_dir - torch.dot(raw_dir, u) * u
        raw_norm = float(raw_dir.norm().item())
        if not math.isfinite(raw_norm):
            raise ValueError('Nonfinite orthogonalized probe dynamic SV direction')
        summary['raw_direction_norm'] = raw_norm
        if prev_direction is not None and ema_beta > 0.0:
            prev_f = prev_direction.float()
            prev_norm = float(prev_f.norm().item())
            if raw_norm >= 1e-8 and prev_norm >= 1e-8:
                summary['cos_raw_vs_prev'] = float(
                    torch.nn.functional.cosine_similarity(raw_dir.unsqueeze(0), prev_f.unsqueeze(0)).item()
                )
            direction = float(ema_beta) * prev_f + (1.0 - float(ema_beta)) * raw_dir
        else:
            direction = raw_dir
    elif prev_direction is not None:
        direction = prev_direction.float()
    else:
        return {}, None, summary

    norm = float(direction.norm().item())
    if not math.isfinite(norm):
        raise ValueError('Nonfinite EMA dynamic SV direction')
    summary['ema_direction_norm'] = norm
    summary['injected'] = bool(norm >= 1e-8 and alpha)
    if not summary['injected']:
        return {}, direction, summary
    if operator == 'op_e':
        src_keys = paired_qids or list(teacher_pools.keys())
        t_vecs = [(teacher_pools[qid].float().mean(0) if teacher_pools[qid].ndim == 2 else teacher_pools[qid].float())
                  for qid in src_keys]
        mu_t = torch.stack(t_vecs).mean(0)
        return {layer: (mu_t, mu_t + direction)}, direction, summary
    vec = direction / norm if operator == 'op_a' else direction * alpha
    return {layer: vec}, direction, summary


def load_aux_ref_pools_multi(path, *, layers, expected_sha256=None):
    ""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty probe layers, got {layers}')
    pools_by_layer = {}
    sha256 = None
    for layer in layers:
        pools_by_layer[layer], sha256 = load_aux_ref_pools(
            path, layer=layer, expected_sha256=expected_sha256,
        )
    return pools_by_layer, sha256


def is_seq_aux_pools(teacher_pools_by_layer):
    ""
    if not teacher_pools_by_layer:
        return False
    for layer_pools in teacher_pools_by_layer.values():
        for vec in layer_pools.values():
            return int(vec.ndim) == 2
    return False


def collect_aux_states_multi(engine, teacher_tokenizer, records, *, layers, hidden_size,
                                      max_context_len, prefix_tokens=None,
                                      teacher_pools_by_layer=None, close_tokens=256,
                                      return_teacher_means=False):
    ""








    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    layers = [int(l) for l in layers]
    seq_mode = is_seq_aux_pools(teacher_pools_by_layer)
    matched_teacher = ({layer: {} for layer in layers}
                       if seq_mode else teacher_pools_by_layer)
    work = []
    for rec in records:
        qid = str(rec['question_id'])
        if seq_mode and any(qid not in teacher_pools_by_layer[l] for l in layers):
            continue
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        if not item['response_ids']:
            continue
        resp_start = len(item['prompt_ids'])
        if seq_mode:
            t_lens = {int(teacher_pools_by_layer[l][qid].shape[0]) for l in layers}
            t_dims = {int(teacher_pools_by_layer[l][qid].shape[1]) for l in layers}
            if len(t_lens) != 1 or t_dims != {int(hidden_size)}:
                raise ValueError(f'Inconsistent 2D probe teacher pool shape for {qid}')
            t_len = t_lens.pop()
            k_eq = min(len(item['response_ids']), t_len)
            if k_eq < 1:
                continue
            tokens = item['input_ids'][: resp_start + k_eq]
            if prefix_tokens:
                open_len = min(int(prefix_tokens), k_eq)
                c_len = min(int(close_tokens), k_eq) if (close_tokens and int(close_tokens) > 0) else 0
            else:
                open_len = k_eq
                c_len = 0
            if c_len > 0:
                selected_offsets = sorted(set(range(open_len)) | set(range(k_eq - c_len, k_eq)))
                positions = [resp_start + off for off in selected_offsets]
                for layer in layers:
                    t_seq = teacher_pools_by_layer[layer][qid]
                    matched_teacher[layer][qid] = (
                        0.5 * t_seq[:open_len].float().mean(0)
                        + 0.5 * t_seq[k_eq - c_len : k_eq].float().mean(0)
                    )
            else:
                positions = list(range(resp_start, resp_start + open_len))
                for layer in layers:
                    t_seq = teacher_pools_by_layer[layer][qid]
                    matched_teacher[layer][qid] = t_seq[:open_len].float().mean(0)
            work.append((qid, tokens, positions, open_len, c_len))
        else:
            resp_end = min(len(item['input_ids']), resp_start + int(prefix_tokens)) if prefix_tokens else len(item['input_ids'])
            tokens = item['input_ids'][:resp_end]
            positions = list(range(resp_start, resp_end))
            work.append((qid, tokens, positions, len(positions), 0))
    if not work:
        empty_means = {layer: {} for layer in layers}
        return (empty_means, matched_teacher) if return_teacher_means else empty_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _, _ in work),
                              hidden_size, len(layers), scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _, _ in work],
                     max_tokens=1, layers=layers, dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _, _ in work],
                     **budgets)
    if list(result.layer_ids) != layers or len(result.outputs) != len(work):
        raise ValueError('Mode-B multi-layer probe capture returned wrong layers or request count')
    means = {layer: {} for layer in layers}
    for i, (qid, tokens, positions, open_len, c_len) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Mode-B multi-layer probe capture returned a different prefix or token position')
        sample = result.sample(i)
        for layer in layers:
            states = sample[layer]
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError(f'Mode-B probe capture returned invalid activations at layer {layer}')
            s_f = states.detach().cpu().float()
            if c_len > 0:
                means[layer][qid] = 0.5 * s_f[:open_len].mean(0) + 0.5 * s_f[-c_len:].mean(0)
            else:
                means[layer][qid] = s_f.mean(0)
    return (means, matched_teacher) if return_teacher_means else means


def collect_aux_states_dual(engine, teacher_tokenizer, records, *, layers, hidden_size,
                                          max_context_len, prefix_tokens=512, closing_tokens=48,
                                          eos_ids=()):
    ""
    from easysteer.capture import capture
    from vllm.capture import SelectSpec

    layers = [int(l) for l in layers]
    eos_set = set(eos_ids)
    work = []
    for rec in records:
        qid = str(rec['question_id'])
        prompt = prompt_text(teacher_tokenizer, rec['question'], enable_thinking=False)
        item = encode_answer(teacher_tokenizer, prompt, rec['text'], max_context_len)
        resp_clean = [tid for tid in item['response_ids'] if tid not in eos_set]
        rlen = len(resp_clean)
        if rlen < 1:
            continue
        resp_start = len(item['prompt_ids'])
        tokens = item['input_ids'][: resp_start + rlen]
        open_k = min(rlen, int(prefix_tokens)) if prefix_tokens else rlen
        term_k = min(rlen, int(closing_tokens)) if closing_tokens else rlen
        open_pos = list(range(resp_start, resp_start + open_k))
        term_pos = list(range(resp_start + rlen - term_k, resp_start + rlen))
        positions = sorted(set(open_pos) | set(term_pos))
        pos_to_idx = {p: idx for idx, p in enumerate(positions)}
        open_idx = [pos_to_idx[p] for p in open_pos]
        term_idx = [pos_to_idx[p] for p in term_pos]
        work.append((qid, tokens, positions, open_idx, term_idx))
    open_means = {layer: {} for layer in layers}
    term_means = {layer: {} for layer in layers}
    if not work:
        return open_means, term_means

    scheduler = engine.llm_engine.vllm_config.scheduler_config
    budgets = capture_budgets(sum(len(positions) for _, _, positions, _, _ in work),
                              hidden_size, len(layers), scheduler.max_num_batched_tokens)
    result = capture(engine, [{'prompt_token_ids': tokens} for _, tokens, _, _, _ in work],
                     max_tokens=1, layers=layers, dtype='bfloat16', steering=False, seed=42,
                     repetition_detection=vllm_repetition_detection(),
                     per_prompt_selects=[SelectSpec(prompt_positions=positions) for _, _, positions, _, _ in work],
                     **budgets)
    if list(result.layer_ids) != layers or len(result.outputs) != len(work):
        raise ValueError('Mode-B open+term probe capture returned wrong layers or request count')
    for i, (qid, tokens, positions, open_idx, term_idx) in enumerate(work):
        if (list(result.outputs[i].prompt_token_ids) != tokens or result.sample_positions(i) != positions
                or result.sample_token_ids(i) != [tokens[p] for p in positions]):
            raise ValueError('Mode-B open+term probe capture returned a different prefix or token position')
        sample = result.sample(i)
        for layer in layers:
            states = sample[layer]
            if states.shape != (len(positions), hidden_size) or not torch.isfinite(states).all():
                raise ValueError(f'Mode-B open+term probe capture returned invalid activations at layer {layer}')
            s_f = states.detach().cpu().float()
            open_means[layer][qid] = s_f[open_idx].mean(0)
            term_means[layer][qid] = s_f[term_idx].mean(0)
    return open_means, term_means


def build_tail_mask(token_ids, eos_ids, *, tail_tokens=64):
    ""

    n = len(token_ids)
    if type(tail_tokens) is not int or tail_tokens < 1:
        raise ValueError('tail_tokens must be a positive integer')
    eos_set = set(eos_ids)
    is_normal_eos = bool(n > 0 and token_ids[-1] in eos_set)
    if not is_normal_eos:
        return False, [False] * n
    t_start = max(0, n - tail_tokens)
    return True, [pos >= t_start for pos in range(n)]


def load_proj_axes_multi(path, *, layers, key='all', expected_sha256=None):
    ""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for cal_axes_val, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen SV orthogonalization axes changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and key in obj and isinstance(obj[key], dict):
        obj = obj[key]
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected a nonempty cal_axes_val dict: {path}')
    axes = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], torch.Tensor):
            raise ValueError(f'Orthogonalization axes missing tensor at layer {layer}: {path}')
        vec = obj[k].detach().cpu().float()
        norm = float(vec.norm().item())
        if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
            raise ValueError(f'Invalid orthogonalization axis at layer {layer}: {path}')
        axes[layer] = vec / norm
    return axes, sha256


def load_segment_vectors(path, *, layers, expected_sha256=None):
    ""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for cal_seg_bank_val, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Equal-depth discourse SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'layers' in obj and isinstance(obj['layers'], dict):
        obj = obj['layers']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty cal_seg_bank_val dict: {path}')
    out = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], dict) or 'v_disc_eq' not in obj[k]:
            raise ValueError(f'Equal-depth discourse SV bank missing v_disc_eq at layer {layer}: {path}')
        vec = obj[k]['v_disc_eq'].detach().cpu().float()
        norm = float(vec.norm().item())
        if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
            raise ValueError(f'Invalid v_disc_eq tensor at layer {layer}: {path}')
        out[layer] = vec / norm
    return out, sha256


def separate_segment_vectors(disc_by_layer, open_vecs_by_layer):
    ""
    out = {}
    for layer, v_disc in disc_by_layer.items():
        if layer not in open_vecs_by_layer:
            out[layer] = v_disc
            continue
        v_open = open_vecs_by_layer[layer].detach().cpu().float()
        o_norm = float(v_open.norm().item())
        if o_norm < 1e-8:
            out[layer] = v_disc
            continue
        u_open = v_open / o_norm
        u_orth = v_disc - float(torch.dot(v_disc, u_open).item()) * u_open
        u_norm = float(u_orth.norm().item())
        if not math.isfinite(u_norm) or u_norm < 1e-8:
            raise ValueError(f'Degenerate orthogonalized v_disc_eq against online v_open at layer {layer}')
        out[layer] = u_orth / u_norm
    return out


def load_local_vec(path, *, layer, operator, alpha, expected_sha256=None):
    ""
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen student SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'directions' in obj and isinstance(obj['directions'], dict):
        obj = obj['directions']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty student SV directions dict: {path}')
    key = int(layer) if int(layer) in obj else str(int(layer))
    if key not in obj or not isinstance(obj[key], torch.Tensor):
        raise ValueError(f'Student SV missing tensor at layer {layer}: {path}')
    vec = obj[key].detach().cpu().float()
    norm = float(vec.norm().item())
    if vec.ndim != 1 or not torch.isfinite(vec).all() or norm < 1e-8:
        raise ValueError(f'Invalid student SV tensor at layer {layer}: {path}')
    if not alpha:
        return {}, sha256
    out_vec = vec / norm if operator == 'op_a' else vec * float(alpha)
    return {int(layer): out_vec}, sha256


def compute_aux_state_multi(student_means_by_layer, teacher_pools_by_layer, *, layers, operator, alpha,
                               prev_directions=None, ema_beta=0.85, orth_axes_by_layer=None):
    ""
    layers = [int(l) for l in layers]
    prev_directions = prev_directions or {}
    orth_axes_by_layer = orth_axes_by_layer or {}
    vectors = {}
    new_ema = {}
    per_layer = {}
    for layer in layers:
        vecs_l, ema_l, sum_l = compute_aux_state(
            student_means_by_layer.get(layer, {}), teacher_pools_by_layer[layer],
            layer=layer, operator=operator, alpha=alpha,
            prev_direction=prev_directions.get(layer), ema_beta=ema_beta,
            orth_axis=orth_axes_by_layer.get(layer),
        )
        vectors.update(vecs_l)
        if ema_l is not None:
            new_ema[layer] = ema_l
        per_layer[str(layer)] = sum_l
    first = per_layer[str(layers[0])]
    summary = {
        'layers': layers,
        'usable_questions': first['usable_questions'],
        'ema_beta': float(ema_beta),
        'injected': bool(vectors),
        'per_layer': per_layer,
    }
    return vectors, new_ema, summary


def pack_bool_gates(gates):
    ""
    arr = np.asarray(gates, dtype=np.uint8)
    if arr.ndim != 1 or ((arr != 0) & (arr != 1)).any():
        raise ValueError('pack_bool_gates expects a 1D boolean sequence')
    return np.packbits(arr).tobytes().hex()


def unpack_bool_gates(hex_str, length):
    ""
    if not isinstance(hex_str, str) or type(length) is not int or length < 0:
        raise ValueError('Invalid packed boolean gate arguments')
    expected_bytes = (length + 7) // 8
    raw = bytes.fromhex(hex_str)
    if len(raw) != expected_bytes:
        raise ValueError(f'Packed gate byte length mismatch: {len(raw)} vs {expected_bytes}')
    if length == 0:
        return []
    bits = np.unpackbits(np.frombuffer(raw, dtype=np.uint8))[:length]
    return [bool(x) for x in bits.tolist()]


def top_entropy_from_lp(top_logps):
    ""
    lp = torch.as_tensor(top_logps, dtype=torch.float32)
    if lp.ndim != 2 or lp.shape[1] != 16:
        raise ValueError(f'Expected [N, 16] student Top-16 logprobs, got {tuple(lp.shape)}')
    if lp.shape[0] == 0:
        return np.empty((0,), dtype=np.float64)
    probs = torch.softmax(lp, dim=-1)
    h16 = -(probs * probs.clamp_min(1e-12).log()).sum(-1)
    return h16.detach().cpu().numpy().astype(np.float64)


PROT_BYTE_SET = frozenset(b'0123456789=+-/^\\')


def is_protected_bytes(raw_bytes):
    ""
    return any(b in PROT_BYTE_SET for b in raw_bytes)


def build_ref_sel_mask(alignment, student_h16, teacher_eos_ids, *, quantile,
                                    teacher_raw_bytes=None, protect_math_tokens=False,
                                    max_student_pos=None):
    ""




    if type(quantile) not in (int, float) or not 0.0 < float(quantile) < 1.0:
        raise ValueError('low_entropy_quantile must lie strictly in (0, 1)')
    if protect_math_tokens and teacher_raw_bytes is None:
        raise ValueError('protect_math_tokens=True requires teacher_raw_bytes lookup table')
    teacher_ids = alignment['native_response_ids']['teacher']
    n_teacher = len(teacher_ids)
    h_arr = np.asarray(student_h16, dtype=np.float64)
    if h_arr.shape != (len(alignment['source_token_ids']),):
        raise ValueError('student_h16 length does not match source_token_ids')
    if n_teacher == 0:
        return []

    max_s = None if max_student_pos is None else int(max_student_pos)
    eos_set = set(teacher_eos_ids)
    valid_units = []
    for u in alignment['units']:
        if not u.get('valid'):
            continue
        s_lo, s_hi = u['ranges']['student']
        t_lo, t_hi = u['ranges']['teacher']
        if s_hi <= s_lo or t_hi <= t_lo:
            continue
        if max_s is not None and s_lo >= max_s:
            continue
        if any(teacher_ids[t] in eos_set for t in range(t_lo, t_hi)):
            continue
        h_span = float(h_arr[s_lo:s_hi].max())
        if not math.isfinite(h_span):
            continue
        is_math = False
        if protect_math_tokens:
            span_bytes = b''.join(teacher_raw_bytes[int(teacher_ids[t])] for t in range(t_lo, t_hi))
            is_math = is_protected_bytes(span_bytes)
        valid_units.append((t_lo, t_hi, h_span, is_math))

    gates = [False] * n_teacher
    if len(valid_units) < 2:
        return gates

    span_entropies = np.array([h for _, _, h, _ in valid_units], dtype=np.float64)
    threshold = float(np.quantile(span_entropies, float(quantile)))
    for t_lo, t_hi, h_span, is_math in valid_units:
        if h_span <= threshold and not is_math:
            for t in range(t_lo, t_hi):
                gates[t] = True

    for idx, tid in enumerate(teacher_ids):
        if tid in eos_set:
            gates[idx] = False
    return gates


def build_act_sel_mask(student_token_ids, student_h16, student_eos_ids, *, quantile,
                                    student_raw_bytes=None, protect_math_tokens=False,
                                    max_student_pos=None):
    ""



    if type(quantile) not in (int, float) or not 0.0 < float(quantile) < 1.0:
        raise ValueError('low_entropy_quantile must lie strictly in (0, 1)')
    if protect_math_tokens and student_raw_bytes is None:
        raise ValueError('protect_math_tokens=True requires student_raw_bytes lookup table')
    n = len(student_token_ids)
    h_arr = np.asarray(student_h16, dtype=np.float64)
    if h_arr.shape != (n,):
        raise ValueError('student_h16 length does not match student_token_ids')
    if n == 0:
        return []
    max_s = None if max_student_pos is None else int(max_student_pos)
    eos_set = set(student_eos_ids)
    valid = []
    for idx, tid in enumerate(student_token_ids):
        if max_s is not None and idx >= max_s:
            continue
        if tid in eos_set:
            continue
        hv = float(h_arr[idx])
        if not math.isfinite(hv):
            continue
        is_math = is_protected_bytes(student_raw_bytes[int(tid)]) if protect_math_tokens else False
        valid.append((idx, hv, is_math))
    gates = [False] * n
    if len(valid) < 2:
        return gates
    threshold = float(np.quantile(np.array([hv for _, hv, _ in valid], dtype=np.float64), float(quantile)))
    for idx, hv, is_math in valid:
        if hv <= threshold and not is_math:
            gates[idx] = True
    return gates


def build_span_mask(token_ids, eos_ids, *, apply_prefix_tokens=None, precomputed_gates=None):
    ""





    n = len(token_ids)
    if precomputed_gates is not None:
        if len(precomputed_gates) != n or any(type(x) is not bool for x in precomputed_gates):
            raise ValueError('precomputed_gates must be a list[bool] matching len(token_ids)')
        gates = list(precomputed_gates)
    else:
        gates = [True] * n
    if apply_prefix_tokens is not None:
        if type(apply_prefix_tokens) is not int or apply_prefix_tokens < 1:
            raise ValueError('apply_prefix_tokens must be a positive integer or None')
        for i in range(min(apply_prefix_tokens, n), n):
            gates[i] = False
    if precomputed_gates is not None or apply_prefix_tokens is not None:
        eos_set = set(eos_ids)
        for i, tid in enumerate(token_ids):
            if tid in eos_set:
                gates[i] = False
    return gates


def build_act_group_mask(alignment, teacher_style_gates):
    ""
    n_student = len(alignment['source_token_ids'])
    n_teacher = len(alignment['native_response_ids']['teacher'])
    if len(teacher_style_gates) != n_teacher:
        raise ValueError('teacher_style_gates length does not match native teacher response length')
    mask = [False] * n_student
    for u in alignment['units']:
        if not u.get('valid'):
            continue
        s_lo, s_hi = u['ranges']['student']
        t_lo, t_hi = u['ranges']['teacher']
        if s_hi <= s_lo or t_hi <= t_lo:
            continue
        if all(teacher_style_gates[t] for t in range(t_lo, t_hi)):
            for s_idx in range(s_lo, s_hi):
                mask[s_idx] = True
    return mask


def adjust_token_scores(teacher_signal, steered_mean, teacher_mean, valid_mask, style_mask, *, gamma):
    ""






    if gamma is None or float(gamma) <= 0.0:
        return teacher_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=teacher_signal.device)
    if not smask.any():
        return teacher_signal
    out = teacher_signal.clone()
    dsv = (steered_mean - teacher_mean)[smask]
    a0 = out[smask]
    sgn = torch.sign(a0)
    relief = torch.clamp(-sgn * dsv, min=0.0)
    out[smask] = sgn * torch.clamp(a0.abs() - float(gamma) * relief, min=0.0)
    return out


def calibrate_token_scores(
    steered_signal, raw_teacher_mean, student_mean, valid_mask, style_mask, *, gamma, err_floor=2.0
):
    ""













    if gamma is None or float(gamma) <= 0.0:
        return steered_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=steered_signal.device)
    if not smask.any():
        return steered_signal
    out = steered_signal.clone()
    a_steered = out[smask]
    a_raw = (raw_teacher_mean - student_mean)[smask]
    dsv = a_steered - a_raw
    sgn_raw = torch.sign(a_raw)
    relief = -sgn_raw * dsv
    severe_err = a_steered < -float(err_floor)
    aligned_relief = relief > 0.0
    extrapolated = sgn_raw * torch.clamp(
        a_raw.abs() - (1.0 + float(gamma)) * torch.clamp(relief, min=0.0), min=0.0
    )
    out[smask] = torch.where(severe_err, a_steered, torch.where(aligned_relief, extrapolated, a_raw))
    return out


BANK_PROTO_ID = 'proto_bank_v5'
VALID_VARIANTS = ('v1_01', 'v1_02', 'v1_03', 'v1_04', 'v2_01', 'v2_02', 'v2_03', 'v2_04')
SEG_MIN_POS = 2560


def load_reference_vectors(path, *, layers, expected_sha256=None):
    ""
    layers = [int(l) for l in layers]
    if not layers or len(set(layers)) != len(layers):
        raise ValueError(f'Expected unique nonempty layers for frozen crossfamily bank, got {layers}')
    raw_path = ROOT / path
    sha256 = hashlib.sha256(raw_path.read_bytes()).hexdigest()
    if expected_sha256 is not None and sha256 != expected_sha256:
        raise ValueError(f'Frozen cross-family SV bank changed: {path}')
    obj = torch.load(raw_path, map_location='cpu', weights_only=True)
    if isinstance(obj, dict) and 'layers' in obj and isinstance(obj['layers'], dict):
        obj = obj['layers']
    if not isinstance(obj, dict) or not obj:
        raise ValueError(f'Expected nonempty frozen cross-family bank dict: {path}')
    req_keys = ('v_open', 'mu_t_open', 'mu_s_open', 'v_close', 'v_close_orth', 'mu_t_close', 'mu_s_close',
                'v_spta', 'mu_t_spta', 'mu_s_spta', 'v_disc', 'v_disc_orth', 'mu_t_disc', 'mu_s_disc')
    out = {}
    for layer in layers:
        k = layer if layer in obj else str(layer)
        if k not in obj or not isinstance(obj[k], dict):
            raise ValueError(f'Frozen cross-family bank missing layer {layer}: {path}')
        entry = obj[k]
        layer_dict = {}
        for rk in req_keys:
            if rk not in entry or not isinstance(entry[rk], torch.Tensor):
                raise ValueError(f'Frozen cross-family bank missing {rk} at layer {layer}: {path}')
            vec = entry[rk].detach().cpu().float()
            if vec.ndim != 1 or not torch.isfinite(vec).all() or float(vec.norm().item()) < 1e-8:
                raise ValueError(f'Invalid tensor {rk} at layer {layer}: {path}')
            layer_dict[rk] = vec / float(vec.norm().item()) if rk.startswith('v_') else vec
        out[layer] = layer_dict
    return out, sha256


def build_seg_boundary_mask(teacher_token_ids, teacher_eos_ids, teacher_raw_bytes, *,
                                           min_position=0, newline_only=False):
    ""





    n = len(teacher_token_ids)
    if n == 0:
        return []
    eos_set = set(teacher_eos_ids)
    gates = [False] * n
    start_idx = max(0, int(min_position))
    for idx in range(start_idx, n):
        tid = int(teacher_token_ids[idx])
        if tid in eos_set:
            continue
        prev1 = teacher_raw_bytes[int(teacher_token_ids[idx - 1])] if idx > 0 else b'\n'
        if newline_only:
            if b'\n' in prev1:
                gates[idx] = True
        else:
            prev2 = teacher_raw_bytes[int(teacher_token_ids[idx - 2])] if idx > 1 else b''
            if b'\n' in prev1 or b'.' in prev1 or b'\n' in prev2:
                gates[idx] = True
    return gates


def apply_anchor_term(teacher_signal, student_tok_logps, anchor_tok_logps, valid_mask, style_mask, *, coef):
    ""



    if coef is None or float(coef) <= 0.0:
        return teacher_signal
    smask = valid_mask.bool() & torch.as_tensor(style_mask, dtype=torch.bool, device=teacher_signal.device)
    if not smask.any():
        return teacher_signal
    out = teacher_signal.clone()
    drift = student_tok_logps.detach().to(out.dtype)[smask] - anchor_tok_logps.detach().to(out.dtype)[smask]
    out[smask] = out[smask] - float(coef) * drift
    return out


def select_reference_vectors(bank_by_layer, *, variant, operator, alpha, cal_w2_val=None):
    ""
    if variant not in VALID_VARIANTS:
        raise ValueError(f'Unknown frozen cross-family SV variant: {variant}')
    layers = sorted(int(l) for l in bank_by_layer)
    if not alpha:
        return {}, None, {'protocol': BANK_PROTO_ID, 'variant': variant, 'layers': layers, 'injected': False}

    def _single_component(tag, op, strength):
        v_key = f'v_{tag}'
        mt_key = 'mu_t_disc' if tag == 'disc_orth' else f'mu_t_{tag}'
        ms_key = 'mu_s_disc' if tag == 'disc_orth' else f'mu_s_{tag}'
        out = {}
        for layer in layers:
            d = bank_by_layer[layer]
            if op == 'op_e':
                raw_diff = d[ms_key] - d[mt_key]
                if tag == 'disc_orth':
                    proj_len = float(torch.dot(raw_diff, d['v_disc_orth']).item())
                    raw_diff = max(proj_len, 1e-6) * d['v_disc_orth']
                out[layer] = (d[mt_key], d[mt_key] + raw_diff)
            elif op == 'op_a':
                out[layer] = d[v_key]
            else:
                raw_diff = d[ms_key] - d[mt_key]
                if tag == 'disc_orth':
                    proj_len = float(torch.dot(raw_diff, d['v_disc_orth']).item())
                    raw_diff = max(proj_len, 1e-6) * d['v_disc_orth']
                out[layer] = raw_diff * float(strength)
        return out

    if not variant.startswith('v2_'):
        vecs = _single_component(variant, operator, alpha)
        return vecs, None, {
            'protocol': BANK_PROTO_ID, 'variant': variant, 'layers': layers,
            'operator': operator, 'alpha': float(alpha), 'injected': bool(vecs),
        }

    if cal_w2_val is None or not float(cal_w2_val) > 0.0:
        raise ValueError('Bi-component frozen cross-family SV requires positive cal_w2_val')
    eff_op = 'op_e' if variant == 'v2_03' else operator
    if variant == 'v2_04':
        comp1_vecs = _single_component('v1_03', eff_op, alpha)
        comp2_vecs = {}
        for layer in layers:
            d = bank_by_layer[layer]
            v_base = d['v_spta']
            u_orth = d['v_disc'] - float(torch.dot(d['v_disc'], v_base).item()) * v_base
            u_norm = float(u_orth.norm().item())
            if not math.isfinite(u_norm) or u_norm < 1e-8:
                raise ValueError(f'Degenerate orthogonalized v_disc against v_spta at layer {layer}')
            v_orth = u_orth / u_norm
            if eff_op == 'op_a':
                comp2_vecs[layer] = v_orth
            else:
                raw_diff = d['mu_s_disc'] - d['mu_t_disc']
                proj_len = max(float(torch.dot(raw_diff, v_orth).item()), 1e-6)
                comp2_vecs[layer] = (proj_len * v_orth) * float(cal_w2_val)
    else:
        comp1_vecs = _single_component('v1_01', eff_op, alpha)
        comp2_vecs = _single_component('disc_orth', eff_op, cal_w2_val)
    second = (eff_op, comp2_vecs, eff_op, float(cal_w2_val))
    return comp1_vecs, second, {
        'protocol': BANK_PROTO_ID, 'variant': variant, 'layers': layers,
        'operator': eff_op, 'alpha': float(alpha), 'cal_w2_val': float(cal_w2_val),
        'injected': bool(comp1_vecs and comp2_vecs),
    }


def tail_keep_len(tokens, eos_ids, *, sampled_stop_id=None):
    ""


    n = len(tokens)
    if n == 0:
        return 0
    if sampled_stop_id is not None and sampled_stop_id == tokens[-1] and sampled_stop_id in eos_ids:
        return n
    repeats = REPETITION_DETECTION['min_count']
    min_w = REPETITION_DETECTION['min_pattern_size']
    max_w = min(REPETITION_DETECTION['max_pattern_size'], n // repeats)
    matched_w = None
    for width in range(min_w, max_w + 1):
        if tokens[-width * repeats:] == tokens[-width:] * repeats:
            matched_w = width
            break
    if matched_w is None:
        return n
    start = n - matched_w * repeats
    while start > 0 and tokens[start - 1] == tokens[start - 1 + matched_w]:
        start -= 1
    return start


def build_tail_masks(response_mask_tensor, rows, student_eos_ids):
    ""
    masks = torch.ones_like(response_mask_tensor, dtype=torch.bool)
    eos_set = set(student_eos_ids)
    masked_trajs = 0
    fully_masked_trajs = 0
    total_toks = 0
    masked_toks = 0
    for i, row in enumerate(rows):
        tokens = row['token_ids']
        n = len(tokens)
        total_toks += n
        keep = tail_keep_len(tokens, eos_set, sampled_stop_id=row.get('sampled_stop_id'))
        if keep < n:
            masks[i, keep:n] = False
            masked_trajs += 1
            if keep == 0:
                fully_masked_trajs += 1
            masked_toks += (n - keep)
    stats = {
        'trajectories': len(rows),
        'masked_trajectories': masked_trajs,
        'fully_masked_trajectories': fully_masked_trajs,
        'total_tokens': total_toks,
        'masked_tokens': masked_toks,
        'masked_token_fraction': round(masked_toks / total_toks, 6) if total_toks else 0.0,
    }
    return masks, stats




