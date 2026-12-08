"""Test independent AIME2025 solving with and without S0 teacher injection."""
import argparse
from pathlib import Path

import torch

from steer_opd.checkpoint_identity import checkpoint_content_id
from steer_opd.direction_bank import file_sha256
from steer_opd.experiment_runtime import StageCheckpoint, configure_seed
from steer_opd.generation_policy import student_sampling
from steer_opd.math_data import prompt_ids
from steer_opd.opd_evaluation import aime_questions
from steer_opd.p0_reference import MAX_NEW_TOKENS, TEACHER, TOKENIZER
from steer_opd.p0_scoring import conditions, teacher_hooks
from steer_opd.p0_screen import OUTPUT, committed_file, load_codec, stage_identity
from steer_opd.resumable_core import ROOT, atomic_json, digest, read_json
from steer_opd.training.p0_protocol import SEED, graded_correct, repeated_tail


AIME = 'assets/datasets/AIME2025'
BATCH_SIZE = 4


@torch.inference_mode()
def solve(model, codec, questions, condition, seed):
    from transformers import StoppingCriteria, StoppingCriteriaList

    class StopTracker(StoppingCriteria):
        def __init__(self, width, count):
            self.width = width
            self.lengths = [None] * count

        def __call__(self, input_ids, scores, **kwargs):
            # Only the trailing 512 tokens can match the repository's repetition rule.
            tails = input_ids[:, max(self.width, input_ids.shape[1] - 512):].tolist()
            length = input_ids.shape[1] - self.width
            for index, tail in enumerate(tails):
                if self.lengths[index] is None and (tail[-1] in codec.eos or repeated_tail(tail)):
                    self.lengths[index] = length
            return torch.tensor([item is not None for item in self.lengths], device=input_ids.device)

    prompts = [prompt_ids(codec.tokenizer, row['question'], enable_thinking=False) for row in questions]
    width = max(map(len, prompts))
    padding = codec.tokenizer.pad_token_id
    device = model._input_device
    tokens = torch.tensor([[padding] * (width - len(prompt)) + prompt for prompt in prompts], device=device)
    attention = torch.tensor([[0] * (width - len(prompt)) + [1] * len(prompt) for prompt in prompts], device=device)
    stop = StopTracker(width, len(prompts))
    sample_options = student_sampling()
    sample_options.pop('presence_penalty')  # zero does not change HF's logits
    with torch.random.fork_rng(devices=[device.index]), teacher_hooks(model, width - 1, condition=condition):
        torch.manual_seed(seed)
        output = model.owner.generate(input_ids=tokens, attention_mask=attention, use_cache=True,
            do_sample=True, max_new_tokens=MAX_NEW_TOKENS, eos_token_id=sorted(codec.eos),
            pad_token_id=padding, stopping_criteria=StoppingCriteriaList([stop]),
            return_dict_in_generate=False, **sample_options)
    results = []
    for response, length in zip(output[:, width:].tolist(), stop.lengths, strict=True):
        result = response[:length]
        eos = bool(result and result[-1] in codec.eos)
        results.append({'token_ids': result, 'text': codec.tokenizer.decode(result, skip_special_tokens=True,
                         clean_up_tokenization_spaces=False), 'normal_eos': eos,
                         'repeated_without_eos': not eos and repeated_tail(result)})
    return results


def evaluate(output):
    from steer_opd.compass_scoring import load_text_scorer
    from steer_opd.stage_contracts import codec_key
    from steer_opd.training.verl_entry import activate_verl

    report_path = committed_file(output / 'offline_report', 'metrics.json')
    bank_path = committed_file(output / 'directions', 'directions.pt')
    report = read_json(report_path)
    directions = torch.load(bank_path, weights_only=True, map_location='cpu')
    questions, dataset = aime_questions(ROOT / AIME)
    teacher_model_id = checkpoint_content_id(ROOT / TEACHER)
    codec = load_codec(TOKENIZER)
    if (teacher_model_id != report['model_content_ids']['teacher']
            or codec_key(codec) != read_json(bank_path.parent / 'complete.json')['teacher_codec']):
        raise ValueError('Teacher AIME evaluation must use the same frozen teacher and tokenizer as S0 teacher scoring')
    binding = stage_identity(stage='frozen_teacher_aime', teacher=teacher_model_id,
        code=file_sha256(Path(__file__)), offline=file_sha256(report_path), bank=file_sha256(bank_path),
        codec=codec_key(codec), dataset=dataset, max_new=MAX_NEW_TOKENS, batch_size=BATCH_SIZE)
    stage = StageCheckpoint(output / 'teacher_aime', binding)
    if stage.load():
        return
    activate_verl()
    model = None
    all_conditions = [('vanilla', None, None, None)]
    all_conditions.extend(spec for spec in conditions() if 'unavailable' not in report['route_one'][spec[0]])
    summary = {}
    raw_outputs = []
    for name, layer, operator, alpha in all_conditions:
        evaluation = StageCheckpoint(stage.output / name, digest({'stage': binding, 'condition': name}))
        path = evaluation.output / 'responses.json'
        if not evaluation.load():
            condition = (layer, operator, alpha, directions[layer]['style']) if layer is not None else None
            rows = []
            for start in range(0, len(questions), BATCH_SIZE):
                items = questions[start:start + BATCH_SIZE]
                batch = StageCheckpoint(evaluation.output / f'{start:02d}',
                                        digest({'evaluation': evaluation.binding, 'start': start}))
                raw = batch.output / 'responses.json'
                if not batch.load():
                    if model is None:
                        model = load_text_scorer(ROOT / TEACHER, codec)
                    outputs = solve(model, codec, items, condition, SEED + start)
                    values = [{'id': item['id'], **response, 'correct': graded_correct(response['text'], item['answer'])}
                              for item, response in zip(items, outputs, strict=True)]
                    atomic_json(raw, values)
                    batch.commit([raw], questions=len(values), seed=SEED + start)
                rows.extend(read_json(raw))
                print(f'Teacher AIME2025 {name}: {len(rows)}/{len(questions)}', flush=True)
            atomic_json(path, rows)
            evaluation.commit([path], questions=len(questions), base_seed=SEED)
        rows = read_json(path)
        if [row['id'] for row in rows] != [item['id'] for item in questions]:
            raise ValueError(f'Responses changed the frozen AIME2025 question IDs: {name}')
        raw_outputs.append(path)
        correct = [row['correct'] for row in rows]
        if name == 'vanilla':
            original = correct
        summary[name] = {'correct': sum(correct), 'questions': len(questions), 'accuracy': sum(correct) / len(correct),
            'newly_correct': sum(c and not v for c, v in zip(correct, original, strict=True)),
            'newly_wrong': sum(v and not c for c, v in zip(correct, original, strict=True)),
            'teacher_accuracy_preserved': sum(correct) >= sum(original)}
    path = stage.output / 'scores.json'
    atomic_json(path, summary)
    stage.commit([path, *raw_outputs], conditions=len(all_conditions), questions=len(questions))


def finish(output):
    report_path = committed_file(output / 'offline_report', 'metrics.json')
    teacher_path = committed_file(output / 'teacher_aime', 'scores.json')
    report, teacher = read_json(report_path), read_json(teacher_path)
    expected = {name for name, _, _, _ in conditions()}
    scored = {name for name, result in report['route_one'].items() if 'unavailable' not in result}
    if report['route_one'].keys() != expected or teacher.keys() != {'vanilla', *scored}:
        raise ValueError('P0 finish requires scores for every identifiable S0 condition')
    one = {}
    for name, result in report['route_one'].items():
        aim_eval = teacher.get(name)
        checks = dict(result['offline_checks'])
        if aim_eval is not None:
            checks['teacher_aime'] = aim_eval['teacher_accuracy_preserved']
        one[name] = {**result, 'checks': checks, 'teacher_aime': aim_eval,
                     'go': aim_eval is not None and all(checks.values())}
    from steer_opd.p0_report import LAMBDAS, gate

    two = {}
    for layer, routes in report['route_two'].items():
        checks = {f'2A_gamma_{gamma}': gate(metrics) for gamma, metrics in routes['2A'].items()}
        if routes['2B']:
            paired_auc = routes['2B']['within_question']['auc']
            separates_correct_rollouts = paired_auc is not None and paired_auc > .5
            for strength in LAMBDAS:
                for kind in ('all', 'wrong'):
                    checks[f'2B_lambda_{strength}_{kind}'] = {
                        **gate(routes['2B'][str(strength)][kind]), 'within_question_auc': separates_correct_rollouts}
            for gamma, metrics in routes['2A+2B'].items():
                checks[f'2A+2B_gamma_{gamma}'] = {**gate(metrics), 'within_question_auc': separates_correct_rollouts}
        two[layer] = {'metrics': routes, 'checks': checks,
                      'go': {name: all(items.values()) for name, items in checks.items()}}
    stage = StageCheckpoint(output / 'result', stage_identity(stage='final_s0',
        offline=file_sha256(report_path), teacher_aime=file_sha256(teacher_path), code=file_sha256(Path(__file__))))
    if stage.load():
        return
    path = stage.output / 's0.json'
    atomic_json(path, {**report, 'route_one': one, 'route_two': two, 'teacher_aime_original': teacher['vanilla'],
                       'route_one_go': any(entry['go'] for entry in one.values()),
                       'route_two_go': any(any(entry['go'].values()) for entry in two.values())})
    stage.commit([path], p0_stage='S0', parameter_updates=0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage', choices=('evaluate', 'finish'))
    parser.add_argument('--output', default=OUTPUT)
    args = parser.parse_args()
    configure_seed(SEED)
    if args.stage == 'evaluate':
        evaluate(ROOT / args.output)
    else:
        finish(ROOT / args.output)


if __name__ == '__main__':
    main()
