#!/usr/bin/env python3
""

import argparse
from contextlib import ExitStack
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys

from prep_runtime import prepare
from rt_core.gen_policy import student_sampling
from rt_core.engine.plan_builder import DEDICATED_GPU_PROFILES, PACKAGED_DATA, SINGLE_GPU_PROFILE


ROOT = Path(__file__).resolve().parents[1]
TRAINER = (sys.executable, '-m', 'rt_core.engine.train_entry')


def validate_config(config):
    method, schedule = config['method'], config['schedule']
    if method not in ('mode_a', 'mode_b', 'mode_c') or schedule not in ('fast', 'full'):
        raise ValueError('Expected method vanilla, dynamic, or static and schedule quick or formal')
    if 'filtered_training' in config and (
        type(config['filtered_training']) is not bool or schedule != 'fast' or method == 'mode_c'
    ):
        raise ValueError('filtered_training is a boolean option for dynamic and vanilla quick RT')
    training, evaluation = config['training'], config['evaluation']
    if 'actor_rope_fp32' in training and (type(training['actor_rope_fp32']) is not bool or method == 'mode_c'):
        raise ValueError('actor_rope_fp32 requires a boolean and a vanilla or dynamic run')
    aux_rules = ('aux_a', 'aux_b', 'aux_c', 'aux_d',
                 'aux_e', 'aux_f', 'aux_g', 'aux_h')
    if 'batch_rule' in training and type(training['batch_rule']) is not bool and training['batch_rule'] not in (
            'smooth', 'odds', 'ties', *aux_rules):
        raise ValueError('Unsupported training.batch_rule')
    solution = training.get('batch_rule') in aux_rules
    if solution and (not training.get('actor_rope_fp32') or training['rollouts_per_question'] != 4
                     or config['gpu'].get('profile') != SINGLE_GPU_PROFILE or not training.get('aux_index')):
        raise ValueError('Solution scoring requires a pinned cache, one GPU, four rollouts and FP32 RoPE')
    if not solution and 'aux_index' in training:
        raise ValueError('Unexpected solution cache')
    if training.get('batch_rule'):
        if (method != 'mode_b' or training['loss'] != 'loss_a'
                or not isinstance(config['cal'], dict)
                or config['cal'].get('w') != 0
                or set(config['cal']) - {'w', 'op', 'layer_id', 'max_ctx',
                                               'p_ib_pos', 'p_pref', 'p_ap_pref'}
                or 'ref_records' in config or 'ref_sampling' in config):
            raise ValueError('Rule-D uses the dynamic grader with raw RT, alpha=0 and no reference generation')
    sampling = config['sampling'] if method == 'mode_c' else config['act_sampling']
    if method != 'mode_c':
        paths = (config['student'], config['teacher'], config['data_dir'],
                 *(config['tokenizer_paths'][role] for role in ('student', 'teacher')))
        if any(not isinstance(path, str) or not path.strip() for path in paths):
            raise ValueError('RT requires paths for both model weights, both tokenizers, and the training question pool')
        context = config['ref_scoring']['max_context_tokens']
        if type(context) is not int or context < 1:
            raise ValueError('teacher_scoring.max_context_tokens must be a positive integer')
    expected_sampling = student_sampling({'presence_penalty': sampling['presence_penalty']})
    if any(sampling[key] != expected for key, expected in expected_sampling.items()):
        raise ValueError('Sampling must match the RT rollout protocol (temperature 0.7, top_p 0.8, top_k 20)')
    if training['loss'] not in ('loss_a', 'loss_b', 'loss_c') or (training['rollouts_per_question'], training['seed']) != (4, 42):
        raise ValueError('This RT protocol uses loss_a, loss_b, or loss_c, four rollouts per question, and base seed 42')
    if 'lr_scheduler' in training:
        if training['lr_scheduler'] not in ('constant', 'cosine') or method == 'mode_c':
            raise ValueError('training.lr_scheduler must be constant or cosine (for dynamic or vanilla RT)')
    if 'min_lr_ratio' in training and training['min_lr_ratio'] is not None:
        mlr = training['min_lr_ratio']
        if training.get('lr_scheduler') != 'cosine' or type(mlr) not in (int, float) or not 0.0 <= float(mlr) <= 1.0:
            raise ValueError('training.min_lr_ratio requires training.lr_scheduler == "cosine" and a value in [0, 1]')
    if 'mask_tail_rep' in training:
        if type(training['mask_tail_rep']) is not bool or method == 'mode_c':
            raise ValueError('training.mask_tail_rep is a boolean option for dynamic and vanilla RT')
    if 'repetition_max_pattern_size' in training and training['repetition_max_pattern_size'] is not None:
        if type(training['repetition_max_pattern_size']) is not int or training['repetition_max_pattern_size'] < 1:
            raise ValueError('training.repetition_max_pattern_size must be a positive integer')
    expected_benchmarks = {'MATH-500': 100} if schedule == 'fast' else {'MATH-500': 500, 'AIME2025': 30}
    extend = 'extend_from' in training
    if extend and (schedule != 'full' or method == 'mode_c' or not training['extend_from']
                   or training.get('lr_scheduler') != 'constant'):
        raise ValueError('Extensions require a source checkpoint and constant LR formal RT')
    external = evaluation.get('external', extend)
    if (type(external) is not bool or (extend and not external)
            or (external and (schedule != 'full' or method == 'mode_c'))):
        raise ValueError('External evaluation requires formal vanilla or dynamic RT and is mandatory for extensions')
    samples = {'MATH-500': 1, 'AIME2025': 4} if external else 1
    if (evaluation['benchmarks'] != expected_benchmarks or evaluation['samples_per_question'] != samples
            or evaluation['before_training'] is not (schedule == 'full' and not external)):
        raise ValueError(f'Evaluation must match the {schedule} benchmark protocol')
    evaluation_tokens = evaluation.get('max_response_tokens', sampling['max_response_tokens'])
    if type(evaluation_tokens) is not int or evaluation_tokens < 1:
        raise ValueError('evaluation.max_response_tokens must be a positive integer')
    if type(config['diag_metrics']) is not bool:
        raise ValueError('diag_metrics must be a JSON boolean')
    ids = config['gpu']['ids']
    if not isinstance(ids, list) or not ids or any(type(gpu) is not int for gpu in ids):
        raise ValueError('gpu.ids must be a list of physical GPU indices')
    if type(config['gpu'].get('split_a100_rollout', False)) is not bool:
        raise ValueError('gpu.split_a100_rollout must be a JSON boolean')
    if 'teacher_memory' in config['gpu'] and config['gpu']['teacher_memory'] is not None:
        tm = config['gpu']['teacher_memory']
        if type(tm) not in (int, float) or not 0.0 < float(tm) < 1.0:
            raise ValueError('gpu.teacher_memory must lie strictly in (0, 1)')
    cal_cfg = config['cal']
    if method == 'mode_a' and cal_cfg != {'w': 0}:
        raise ValueError('Vanilla uses an unsteered teacher (alpha=0)')
    if method == 'mode_b':
        if not isinstance(cal_cfg, dict):
            raise ValueError('Dynamic cal_cfg must be a JSON object')
        cal_cfg.setdefault('op', 'op_a')
        cal_cfg.setdefault('w', 0.1)
        cal_cfg.setdefault('layer_id', 35)
        cal_cfg.setdefault('max_ctx', 24575)
        cal_cfg.setdefault('p_ib_pos', True)
        cal_cfg.setdefault('p_pref', 512)
        cal_cfg.setdefault('p_ap_pref', 512)
        required = {'op', 'w', 'layer_id', 'max_ctx'}
        optional = {'p_ib_pos', 'p_ap_pos', 'p_aux_set', 'p_aux_pool', 'p_ema', 'p_pref', 'layer_ids', 'layer_ws',
                    'p_ap_pref', 'p_q', 'p_prot', 'p_axes',
                    'p_g1', 'p_g2', 'p_ef', 'p_per_item',
                    'p_loc_vec', 'p_loc_layer', 'p_loc_w',
                    'p_bank', 'p_var', 'p_w2', 'p_seg_bank', 'p_seg_pos',
                    'p_anc',
                    'p_t_pool', 'p_t_cls', 'p_t_ap', 'p_t_w', 'p_t_op',
                    'p_tau',
                    'p_hset', 'p_sel', 'p_grp',
                    'p_filt', 'p_cut',
                    'p_bwt', 'p_den', 'p_qsz',
                    'p_min', 'p_off', 'p_age', 'p_max'}
        if not required <= cal_cfg.keys() <= required | optional:
            raise ValueError('Dynamic cal_cfg requires the operator, alpha, layer and capture context')
        if type(cal_cfg['p_ib_pos']) is not bool:
            raise ValueError('cal_cfg.inbatch_positive_only must be a JSON boolean')
        if 'p_ap_pos' in cal_cfg and type(cal_cfg['p_ap_pos']) is not bool:
            raise ValueError('cal_cfg.apply_positive_only must be a JSON boolean')
        if ('p_aux_set' in cal_cfg) != ('p_aux_pool' in cal_cfg):
            raise ValueError('Dynamic probe mode requires both cal_cfg.probe_set and cal_cfg.probe_teacher_pools')
        if 'p_aux_set' in cal_cfg:
            for key in ('p_aux_set', 'p_aux_pool'):
                if not isinstance(cal_cfg[key], str) or not cal_cfg[key].strip():
                    raise ValueError(f'cal_cfg.{key} must be a nonempty path')
        if 'p_ema' in cal_cfg:
            beta = cal_cfg['p_ema']
            if type(beta) not in (int, float) or not 0.0 <= float(beta) < 1.0:
                raise ValueError('cal_cfg.ema_beta must lie in [0, 1)')
        if 'p_pref' in cal_cfg and cal_cfg['p_pref'] is not None:
            pt = cal_cfg['p_pref']
            if type(pt) is not int or pt < 1:
                raise ValueError('cal_cfg.prefix_tokens must be a positive integer')
        if 'layer_ids' in cal_cfg and cal_cfg['layer_ids'] is not None:
            tl = cal_cfg['layer_ids']
            if not isinstance(tl, list) or not tl or any(type(x) is not int or not 0 <= x < 40 for x in tl) or len(set(tl)) != len(tl):
                raise ValueError('cal_cfg.layer_ids must be a nonempty list of unique layer indices in [0, 40)')
        if 'layer_ws' in cal_cfg and cal_cfg['layer_ws'] is not None:
            la = cal_cfg['layer_ws']
            tl = cal_cfg.get('layer_ids')
            if (not isinstance(la, list) or not isinstance(tl, list) or len(la) != len(tl)
                    or any(type(x) not in (int, float) or not 0.0 < float(x) <= 1.0 for x in la)):
                raise ValueError('cal_cfg.layer_alphas must be a list of floats in (0, 1] matching cal_cfg.layer_ids')
            if cal_cfg['op'] not in ('op_a', 'op_e'):
                raise ValueError('cal_cfg.layer_alphas requires op_a or op_e operator')
        if 'p_ap_pref' in cal_cfg and cal_cfg['p_ap_pref'] is not None:
            apt = cal_cfg['p_ap_pref']
            if type(apt) is not int or apt < 1:
                raise ValueError('cal_cfg.apply_prefix_tokens must be a positive integer')
        if 'p_q' in cal_cfg and cal_cfg['p_q'] is not None:
            alq = cal_cfg['p_q']
            if type(alq) not in (int, float) or not 0.0 < float(alq) < 1.0:
                raise ValueError('cal_cfg.apply_low_entropy_quantile must lie strictly in (0, 1)')
        if 'p_prot' in cal_cfg:
            if type(cal_cfg['p_prot']) is not bool:
                raise ValueError('cal_cfg.protect_math_tokens must be a JSON boolean')
            if cal_cfg['p_prot'] and cal_cfg.get('p_q') is None:
                raise ValueError('cal_cfg.protect_math_tokens requires cal_cfg.apply_low_entropy_quantile')
        if 'p_axes' in cal_cfg and cal_cfg['p_axes'] is not None:
            if 'p_aux_set' not in cal_cfg:
                raise ValueError('cal_cfg.cal_axes_val requires probe mode (cal_cfg.probe_set)')
            if not isinstance(cal_cfg['p_axes'], str) or not cal_cfg['p_axes'].strip():
                raise ValueError('cal_cfg.cal_axes_val must be a nonempty path')
        if 'p_g1' in cal_cfg and cal_cfg['p_g1'] is not None:
            zlg = cal_cfg['p_g1']
            if type(zlg) not in (int, float) or not float(zlg) > 0.0:
                raise ValueError('cal_cfg.cal_g1_val must be a positive number')
            if cal_cfg.get('p_q') is None:
                raise ValueError('cal_cfg.cal_g1_val requires cal_cfg.apply_low_entropy_quantile')
        if 'p_g2' in cal_cfg and cal_cfg['p_g2'] is not None:
            tgg = cal_cfg['p_g2']
            if type(tgg) not in (int, float) or not float(tgg) > 0.0:
                raise ValueError('cal_cfg.cal_g2_val must be a positive number')
            if cal_cfg.get('p_q') is None:
                raise ValueError('cal_cfg.cal_g2_val requires cal_cfg.apply_low_entropy_quantile')
            if cal_cfg.get('p_g1') is not None:
                raise ValueError('Choose either cal_cfg.cal_g2_val or cal_cfg.cal_g1_val, not both')
        if 'p_ef' in cal_cfg and cal_cfg['p_ef'] is not None:
            tef = cal_cfg['p_ef']
            if type(tef) not in (int, float) or not float(tef) > 0.0:
                raise ValueError('cal_cfg.cal_ef_val must be a positive number')
        if 'p_per_item' in cal_cfg:
            if type(cal_cfg['p_per_item']) is not bool:
                raise ValueError('cal_cfg.per_question must be a JSON boolean')
            if cal_cfg['p_per_item'] and 'p_aux_set' in cal_cfg:
                raise ValueError('cal_cfg.per_question uses batch teacher references, not probe_set')
        if any(k in cal_cfg for k in ('p_loc_vec', 'p_loc_layer', 'p_loc_w')):
            if not all(k in cal_cfg and cal_cfg[k] is not None for k in ('p_loc_vec', 'p_loc_layer', 'p_loc_w')):
                raise ValueError('Student-side SV requires student_sv_path, student_layer, and student_alpha together')
            if not isinstance(cal_cfg['p_loc_vec'], str) or not cal_cfg['p_loc_vec'].strip():
                raise ValueError('cal_cfg.student_sv_path must be a nonempty path')
            if type(cal_cfg['p_loc_layer']) is not int or not 0 <= cal_cfg['p_loc_layer'] < 36:
                raise ValueError('cal_cfg.student_layer must be an integer in [0, 36)')
            sa = cal_cfg['p_loc_w']
            if type(sa) not in (int, float) or not 0.0 < float(sa) <= 1.0:
                raise ValueError('cal_cfg.student_alpha must lie in (0, 1]')
        if 'p_bank' in cal_cfg and cal_cfg['p_bank'] is not None:
            if not isinstance(cal_cfg['p_bank'], str) or not cal_cfg['p_bank'].strip():
                raise ValueError('cal_cfg.frozen_bank must be a nonempty path')
            if 'p_aux_set' in cal_cfg or cal_cfg.get('p_per_item') or cal_cfg.get('p_seg_bank') is not None:
                raise ValueError('cal_cfg.frozen_bank cannot be combined with probe_set, per_question, or cal_seg_bank_val')
        elif cal_cfg.get('p_var', 'v1_01') != 'v1_01' or (cal_cfg.get('p_w2') is not None and cal_cfg.get('p_seg_bank') is None):
            raise ValueError('Non-default cal_cfg.variant requires frozen_bank, and cal_w2_val requires v2_* or cal_seg_bank_val')
        if 'p_var' in cal_cfg:
            if cal_cfg['p_var'] not in ('v1_01', 'v1_02', 'v1_03', 'v1_04', 'v2_01', 'v2_02', 'v2_03', 'v2_04'):
                raise ValueError('Unknown cal_cfg.variant')
        if cal_cfg.get('p_seg_bank') is not None:
            eqb = cal_cfg['p_seg_bank']
            if not isinstance(eqb, str) or not eqb.strip() or 'p_aux_set' not in cal_cfg or cal_cfg['op'] != 'op_a':
                raise ValueError('cal_cfg.cal_seg_bank_val requires probe_set, op_a operator, and a nonempty bank path')
            da = cal_cfg.get('p_w2')
            if type(da) not in (int, float) or not 0.0 < float(da) <= 1.0:
                raise ValueError('cal_cfg.cal_seg_bank_val requires cal_cfg.cal_w2_val in (0, 1]')
            if 'p_seg_pos' in cal_cfg and (type(cal_cfg['p_seg_pos']) is not int or cal_cfg['p_seg_pos'] < 0):
                raise ValueError('cal_cfg.cal_seg_pos_val must be a nonnegative integer')
        elif cal_cfg.get('p_var', 'v1_01').startswith('v2_'):
            da = cal_cfg.get('p_w2')
            if type(da) not in (int, float) or not 0.0 < float(da) <= 1.0:
                raise ValueError('Bi-component cal_cfg.variant requires cal_cfg.cal_w2_val in (0, 1]')
        elif cal_cfg.get('p_w2') is not None:
            raise ValueError('cal_cfg.cal_w2_val is only valid with v2_* cal_cfg.variant or cal_seg_bank_val')
        if 'p_anc' in cal_cfg and cal_cfg['p_anc'] is not None:
            sac = cal_cfg['p_anc']
            if type(sac) not in (int, float) or not float(sac) > 0.0:
                raise ValueError('cal_cfg.cal_anc_val must be a positive number')
        if any(k in cal_cfg and cal_cfg[k] is not None for k in ('p_t_pool', 'p_t_w', 'p_t_cls', 'p_t_ap', 'p_t_op')):
            if 'p_aux_set' not in cal_cfg:
                raise ValueError('Dual-Cal termination cal_cfg requires probe mode (cal_cfg.probe_set)')
            if not isinstance(cal_cfg.get('p_t_pool'), str) or not cal_cfg['p_t_pool'].strip():
                raise ValueError('cal_cfg.term_teacher_pools must be a nonempty path')
            ta = cal_cfg.get('p_t_w')
            if type(ta) not in (int, float) or not 0.0 < float(ta) <= 1.0:
                raise ValueError('cal_cfg.term_alpha must lie in (0, 1]')
            for k_int in ('p_t_cls', 'p_t_ap'):
                if k_int in cal_cfg and cal_cfg[k_int] is not None:
                    v_int = cal_cfg[k_int]
                    if type(v_int) is not int or v_int < 1:
                        raise ValueError(f'cal_cfg.{k_int} must be a positive integer')
            if cal_cfg.get('p_t_op') is not None and cal_cfg['p_t_op'] not in ('op_a', 'op_e'):
                raise ValueError('cal_cfg.term_operator must be op_a or op_e')
        if 'p_tau' in cal_cfg and cal_cfg['p_tau'] is not None:
            ht = cal_cfg['p_tau']
            if type(ht) not in (int, float) or not float(ht) > 0.0:
                raise ValueError('cal_cfg.p_tau must be a positive number')
            if any(cal_cfg.get(k) is not None for k in ('p_q', 'p_g1', 'p_g2', 'p_t_w')):
                raise ValueError('cal_cfg.p_tau cannot be combined with entropy gates, g1/tangent, or term cal_cfg')
        if 'p_hset' in cal_cfg and cal_cfg['p_hset'] is not None:
            if not isinstance(cal_cfg['p_hset'], str) or not cal_cfg['p_hset'].strip():
                raise ValueError('cal_cfg.history_probe_set must be a nonempty path')
        if 'p_sel' in cal_cfg and type(cal_cfg['p_sel']) is not bool:
            raise ValueError('cal_cfg.select_rows_update must be a JSON boolean')
        if 'p_grp' in cal_cfg and cal_cfg['p_grp'] is not None:
            if cal_cfg['p_grp'] not in ('measure_only', 'grp_01', 'grp_02', 'grp_03'):
                raise ValueError('Invalid cal_cfg.item_group')
        if 'p_bwt' in cal_cfg and cal_cfg['p_bwt'] is not None:
            if type(cal_cfg['p_bwt']) not in (int, float) or float(cal_cfg['p_bwt']) < 0.0:
                raise ValueError('cal_cfg.cal_bwt must be a nonnegative number')
        for k_int in ('p_den', 'p_qsz', 'p_min', 'p_max'):
            if k_int in cal_cfg and cal_cfg[k_int] is not None:
                if type(cal_cfg[k_int]) is not int or cal_cfg[k_int] < (0 if k_int in ('p_den', 'p_max') else 1):
                    raise ValueError(f'Invalid cal_cfg.{k_int}')
        if 'p_off' in cal_cfg and cal_cfg['p_off'] is not None:
            if type(cal_cfg['p_off']) not in (int, float) or float(cal_cfg['p_off']) < 0.0:
                raise ValueError('cal_cfg.cal_off must be a nonnegative number')
        if 'p_age' in cal_cfg and cal_cfg['p_age'] is not None:
            if type(cal_cfg['p_age']) not in (int, float) or not 0.0 < float(cal_cfg['p_age']) <= 1.0:
                raise ValueError('cal_cfg.cal_age must lie in (0, 1]')
        if 'p_filt' in cal_cfg and type(cal_cfg['p_filt']) is not bool:
            raise ValueError('cal_cfg.filter_on must be a JSON boolean')
        if 'p_cut' in cal_cfg and cal_cfg['p_cut'] is not None:
            if type(cal_cfg['p_cut']) not in (int, float) or float(cal_cfg['p_cut']) < 0.0:
                raise ValueError('cal_cfg.filter_cut must be a nonnegative number')
        if 'ref_records' in config:
            path = config['ref_records']
            if not isinstance(path, str) or not path.strip():
                raise ValueError('ref_records must be a nonempty path')
            if 'ref_sampling' in config:
                raise ValueError('Choose ref_records or online reference sampling, not both')
        if 'ref_sampling' in config:
            reference = config['ref_sampling']
            fields = {'temperature', 'top_p', 'top_k', 'presence_penalty'}
            if not fields <= reference.keys() <= fields | {'max_response_tokens'}:
                raise ValueError('ref_sampling requires temperature, top_p, top_k and presence_penalty, with optional max_response_tokens')
            if 'max_response_tokens' in reference:
                length = reference['max_response_tokens']
                if type(length) is not int or length < 1:
                    raise ValueError('ref_sampling.max_response_tokens must be a positive integer')
    if method == 'mode_c':
        if not {'op', 'w', 'layer_id', 'vec_file'} <= cal_cfg.keys():
            raise ValueError('Static cal_cfg requires operator, alpha, layer_id, and bank')
        if cal_cfg['vec_file'] is not None and not (isinstance(cal_cfg['vec_file'], str) and cal_cfg['vec_file'].strip()):
            raise ValueError('cal_cfg.bank must be a non-empty path or null')
        if schedule == 'full' and cal_cfg['vec_file'] is None:
            profile = config['gpu'].get('profile')
            if profile not in (*DEDICATED_GPU_PROFILES, SINGLE_GPU_PROFILE) and len(ids) != 2:
                raise ValueError('Automatic static bank preparation requires a dedicated teacher profile or a shared pool of one or two GPUs')
            if 'preparation' not in cal_cfg:
                raise ValueError('Automatic static bank preparation requires cal_cfg.preparation')


def training_arguments(config, mode, *, experiment, bank=None):
    training, evaluation, checkpoint, gpu, cal_cfg = (
        config[key] for key in ('training', 'evaluation', 'checkpoint', 'gpu', 'cal'))
    method = config['method']
    if method == 'mode_c':
        sampling = config['sampling']
        score_context = sampling['score_context_tokens']
    else:
        sampling = config['act_sampling']
        score_context = config['ref_scoring']['max_context_tokens']
    flags = {
        'config': experiment, 'run-name': config['run_name'], 'out-root': config['out_root'],
        'resume-from': training.get('extend_from'),
        'loss': training['loss'], 'anchor-coef': training.get('anchor_coef'),
        'reference-model': training.get('reference_model'),
        'learning-rate': training['learning_rate'],
        'batch-size': training['batch_size'], 'total-steps': training['total_steps'],
        'max-response-length': sampling['max_response_tokens'], 'score-max-model-len': score_context,
        'evaluation-max-response-length': evaluation.get('max_response_tokens', sampling['max_response_tokens']),
        'presence-penalty': sampling['presence_penalty'],
        'evaluation-freq': (training['total_steps'] + 1 if config['schedule'] == 'fast' and evaluation['every'] in (0, -1, None) else evaluation['every']),
        'save-freq': checkpoint['archive_every'], 'checkpoint-retention': checkpoint['retention'],
        'gpu-ids': ','.join(map(str, gpu['ids'])), 'wait-seconds': gpu['wait_seconds'],
        'gpu-profile': gpu.get('profile'), 'student-vllm-runner': gpu.get('student_vllm_runner'),
        'rollout-memory': gpu.get('rollout_memory'),
        'alpha': cal_cfg['w'], 'operator': cal_cfg.get('op'),
        'layer-id': cal_cfg.get('layer_id'), 'vec-file': bank,
    }
    if gpu.get('rollout_exclude_ids'):
        flags['student-rollout-exclude-gpus'] = ','.join(map(str, gpu['rollout_exclude_ids']))
    if training.get('lr_scheduler') is not None and method in ('mode_b', 'mode_a'):
        flags['lr-scheduler'] = training['lr_scheduler']
    if training.get('min_lr_ratio') is not None and method in ('mode_b', 'mode_a'):
        flags['min-lr-ratio'] = training['min_lr_ratio']
    if method == 'mode_b':
        flags['cal-max-ctx'] = cal_cfg['max_ctx']
        flags['reference-max-tokens'] = config.get('ref_sampling', {}).get('max_response_tokens')
        if 'p_aux_set' in cal_cfg:
            flags['cal-aux-set'] = cal_cfg['p_aux_set']
            flags['cal-aux-pool'] = cal_cfg['p_aux_pool']
        if 'p_ema' in cal_cfg:
            flags['cal-ema'] = cal_cfg['p_ema']
        if cal_cfg.get('p_pref') is not None:
            flags['cal-pref'] = cal_cfg['p_pref']
        if cal_cfg.get('layer_ids') is not None:
            flags['cal-layers'] = ','.join(map(str, cal_cfg['layer_ids']))
        if cal_cfg.get('layer_ws') is not None:
            flags['cal-layer-ws'] = ','.join(map(str, cal_cfg['layer_ws']))
        if cal_cfg.get('p_ap_pref') is not None:
            flags['cal-ap-pref'] = cal_cfg['p_ap_pref']
        if cal_cfg.get('p_q') is not None:
            flags['cal-q'] = cal_cfg['p_q']
        if cal_cfg.get('p_axes') is not None:
            flags['cal-axes'] = cal_cfg['p_axes']
        if cal_cfg.get('p_g1') is not None:
            flags['cal-g1'] = cal_cfg['p_g1']
        if cal_cfg.get('p_g2') is not None:
            flags['cal-g2'] = cal_cfg['p_g2']
        if cal_cfg.get('p_ef') is not None:
            flags['cal-ef'] = cal_cfg['p_ef']
        if cal_cfg.get('p_loc_vec') is not None:
            flags['cal-loc-vec'] = cal_cfg['p_loc_vec']
            flags['cal-loc-layer'] = cal_cfg['p_loc_layer']
            flags['cal-loc-w'] = cal_cfg['p_loc_w']
        if cal_cfg.get('p_bank') is not None:
            flags['cal-bank'] = cal_cfg['p_bank']
        if cal_cfg.get('p_var') is not None:
            flags['cal-var'] = cal_cfg['p_var']
        if cal_cfg.get('p_w2') is not None:
            flags['cal-w2'] = cal_cfg['p_w2']
        if cal_cfg.get('p_seg_bank') is not None:
            flags['cal-seg-bank'] = cal_cfg['p_seg_bank']
        if cal_cfg.get('p_seg_pos') is not None:
            flags['cal-seg-pos'] = cal_cfg['p_seg_pos']
        if cal_cfg.get('p_anc') is not None:
            flags['cal-anc'] = cal_cfg['p_anc']
        if cal_cfg.get('p_t_pool') is not None:
            flags['cal-t-pool'] = cal_cfg['p_t_pool']
            flags['cal-t-w'] = cal_cfg['p_t_w']
            if cal_cfg.get('p_t_cls') is not None:
                flags['cal-t-cls'] = cal_cfg['p_t_cls']
            if cal_cfg.get('p_t_ap') is not None:
                flags['cal-t-ap'] = cal_cfg['p_t_ap']
            if cal_cfg.get('p_t_op') is not None:
                flags['cal-t-op'] = cal_cfg['p_t_op']
        if cal_cfg.get('p_tau') is not None:
            flags['cal-tau'] = cal_cfg['p_tau']
        if cal_cfg.get('p_hset') is not None:
            flags['cal-hset'] = cal_cfg['p_hset']
        if cal_cfg.get('p_grp') is not None:
            flags['cal-grp'] = cal_cfg['p_grp']
        if cal_cfg.get('p_cut') is not None:
            flags['cal-cut'] = cal_cfg['p_cut']
        if cal_cfg.get('p_bwt') is not None:
            flags['cal-bwt'] = cal_cfg['p_bwt']
        if cal_cfg.get('p_den') is not None:
            flags['cal-den'] = cal_cfg['p_den']
        if cal_cfg.get('p_qsz') is not None:
            flags['cal-qsz'] = cal_cfg['p_qsz']
        if cal_cfg.get('p_min') is not None:
            flags['cal-min'] = cal_cfg['p_min']
        if cal_cfg.get('p_off') is not None:
            flags['cal-off'] = cal_cfg['p_off']
        if cal_cfg.get('p_age') is not None:
            flags['cal-age'] = cal_cfg['p_age']
        if cal_cfg.get('p_max') is not None:
            flags['cal-max'] = cal_cfg['p_max']
        if training.get('repetition_max_pattern_size') is not None:
            flags['repetition-max-pattern-size'] = training['repetition_max_pattern_size']
    argv = [mode]
    for flag, value in flags.items():
        if value is not None:
            argv.extend((f'--{flag}', str(value)))
    switches = {
        'plan-only': mode == '--check', 'diag-metrics': config['diag_metrics'],
        'student-vllm-sync-scheduling': gpu.get('sync_scheduling', False),
        'no-actor-activation-offload': not gpu.get('actor_activation_offload', True),
        'keep-teacher-resident': gpu.get('keep_teacher_resident', False),
        'split-a100-rollout': gpu.get('split_a100_rollout', False),
        'cal-prot': method == 'mode_b' and bool(cal_cfg.get('p_prot', False)),
        'cal-per-item': method == 'mode_b' and bool(cal_cfg.get('p_per_item', False)),
        'no-cal-ib-pos': method == 'mode_b' and (cal_cfg.get('p_ib_pos', True) is False),
        'cal-ap-pos': method == 'mode_b' and bool(cal_cfg.get('p_ap_pos', False)),
        'cal-sel': method == 'mode_b' and bool(cal_cfg.get('p_sel', False)),
        'cal-filt': method == 'mode_b' and bool(cal_cfg.get('p_filt', False)),
        'mask-tail-rep': method in ('mode_b', 'mode_a') and bool(training.get('mask_tail_rep', False)),
    }
    argv.extend(f'--{flag}' for flag, enabled in switches.items() if enabled)
    return argv


def hold_launch_lock(path, locks):
    path.parent.mkdir(parents=True, exist_ok=True)
    lock = locks.enter_context(path.open('a'))
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise ValueError(f'Another process is launching this run: {path}') from None

    os.set_inheritable(lock.fileno(), True)


def static_preparation(config, mode):
    import run_full_pipeline as pipeline

    cal_cfg = config['cal']
    gpu = config['gpu']
    single_gpu = gpu.get('profile') == SINGLE_GPU_PROFILE
    prep = cal_cfg['preparation']
    args = [
        '--gpu-ids', ','.join(map(str, gpu['ids'])),
        '--wait-seconds', str(gpu['wait_seconds']),
        '--operator', cal_cfg['op'], '--alpha', str(cal_cfg['w']),
        '--layer-id', str(cal_cfg['layer_id']),
        '--cal-max-ctx', str(prep['max_context_tokens']),
        '--reference-max-tokens', str(prep['teacher_max_response_tokens']),
        '--source-max-tokens', str(prep['student_max_response_tokens']),
        '--presence-penalty', str(prep['teacher_presence_penalty']),
    ]
    source = prep.get('base_question_source')
    if single_gpu:
        args.extend(('--input-data-dir', PACKAGED_DATA, '--prep-gpu-memory', '0.96'))
        source = source or str(Path(PACKAGED_DATA) / 'questions_source.json')
    elif source is None and mode == '--check':
        source = pipeline.read_json(ROOT / 'configs/templates/base_env.json')['base_question_source']
    if source is not None:
        args.extend(('--base-question-source', source))
    cfg, prep_command = pipeline.preparation(pipeline.parser().parse_args(args), teacher_tp=1 if single_gpu else 2)
    if single_gpu:
        prep_command[prep_command.index('--param-name') + 1] += '_teacher_tp1_single_gpu'
        cfg = pipeline.build_config(pipeline.ablation_parser().parse_args(prep_command))
    elif gpu.get('profile') in DEDICATED_GPU_PROFILES:
        prep_command[prep_command.index('--teacher-tp') + 1] = '1'
        prep_command[prep_command.index('--gpu-memory') + 1] = '0.96'

        prep_command[prep_command.index('--param-name') + 1] += '_teacher_tp1'
        prep_command.extend(('--teacher-gpu-id', str(gpu['ids'][0])))
        cfg = pipeline.build_config(pipeline.ablation_parser().parse_args(prep_command))
    return cfg, prep_command


def static_bank(config, mode, env, locks):
    cal_cfg = config['cal']
    experiment = 'configs/templates/base_env.json'
    if cal_cfg['vec_file'] is not None or config['schedule'] == 'fast':
        return experiment, cal_cfg['vec_file']


    import run_full_pipeline as pipeline

    cfg, prep_command = static_preparation(config, mode)
    expected_bank = pipeline.component_target(cfg, 'bank_teacher') / 'ref_vec.pt'
    if mode == '--check':
        return experiment, expected_bank

    metadata = ROOT / pipeline.metadata_dir(cfg)
    hold_launch_lock(metadata / 'full_pipeline.lock', locks)
    if not (ROOT / cfg['data_dir'] / 'questions_source.json').is_file():
        pipeline.prepare_pool(cfg)
    preview = training_arguments(config, '--check', experiment=experiment, bank=expected_bank)
    subprocess.run([*TRAINER, *preview], env={**env, 'CUDA_VISIBLE_DEVICES': ''},
                   stdout=subprocess.DEVNULL, check=True)
    pipeline.run_command([sys.executable, 'scripts/launch_ablation.py', '--run', *prep_command], env)
    launch_config = metadata / 'launch_config.json'
    saved = pipeline.read_json(launch_config)
    receipt_fields = {'gpu_acceptance_binding', 'gpu_acceptance_receipt'}
    if {k: v for k, v in saved.items() if k not in receipt_fields} != {
            k: v for k, v in cfg.items() if k not in receipt_fields}:
        raise ValueError('Completed preparation config differs from the requested parameters')
    return launch_config, pipeline.committed_bank(cfg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config', type=Path)
    parser.add_argument('--single-gpu', type=int, metavar='ID',
                        help="")
    parser.add_argument('--rollout-memory', type=float, metavar='FRACTION',
                        help="")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--check', action='store_true', help="")
    mode.add_argument('--prepare', action='store_true', help="")
    mode.add_argument('--run', action='store_true', help="")
    args = parser.parse_args()
    config_path = args.config.resolve()
    try:
        config = json.loads(config_path.read_text())
        if args.single_gpu is not None:
            same_gpu = config['gpu'].get('profile') == SINGLE_GPU_PROFILE and config['gpu']['ids'] == [args.single_gpu]
            config['gpu'].update(ids=[args.single_gpu], profile=SINGLE_GPU_PROFILE,
                                 split_a100_rollout=False, keep_teacher_resident=False, rollout_exclude_ids=[])
            if not same_gpu:
                config['run_name'] += f'_single_gpu{args.single_gpu}_policy0'
        if args.rollout_memory is not None:
            if not 0 < args.rollout_memory < 1:
                raise ValueError('--rollout-memory must be in (0,1)')
            config['gpu']['rollout_memory'] = args.rollout_memory
            config['run_name'] += f'_rollout{args.rollout_memory:g}'
        validate_config(config)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(f'{args.config}: {exc}')

    os.chdir(ROOT)
    launch_mode = '--run' if args.run else '--prepare' if args.prepare else '--check'
    if not args.run:
        os.environ['CUDA_VISIBLE_DEVICES'] = ''
    method = config['method']
    if args.prepare and method == 'mode_c' and config['schedule'] == 'full' and config['cal']['vec_file'] is None:
        parser.error('Static formal --prepare requires an existing cal_cfg.bank path')
    source = prepare(baseline=method == 'mode_a', mode_b_rt=method == 'mode_b',
                     batch_rule=bool(config['training'].get('batch_rule', False)),
                     quick=config['schedule'] == 'fast', extend='extend_from' in config['training'],
                     external_evaluation=config['evaluation'].get('external', False))
    env = {**os.environ, 'PYTHONPATH': os.pathsep.join((str(source), os.environ.get('PYTHONPATH', '')))}
    with ExitStack() as locks:
        experiment, bank = config_path, None
        if args.run or args.prepare:
            from rt_core.engine.run_paths import training_output_dir
            from rt_core.engine.plan_builder import PAIR

            output = training_output_dir(config, config['run_name'], PAIR)
            hold_launch_lock(output / 'meta/launch.lock', locks)
        if method == 'mode_c':
            experiment, bank = static_bank(config, launch_mode, env, locks)
        command = [*TRAINER, *training_arguments(config, launch_mode, experiment=experiment, bank=bank)]
        os.execve(sys.executable, command, env)


if __name__ == '__main__':
    main()
