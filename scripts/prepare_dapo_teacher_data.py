"""Freeze the unique DAPO problems after excluding the supplied evaluation sets."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re
import unicodedata

import pyarrow.parquet as pq

from steer_opd.direction_bank import file_sha256
from steer_opd.resumable_core import atomic_json


DAPO_PREFIX = ('Solve the following math problem step by step. The last line of your response should be '
               'of the form Answer: $Answer (without quotes) where $Answer is the answer to the problem.')
DAPO_SUFFIX = 'Remember to put your answer on its own line after "Answer:".'
PREFIX_WIDTH = 16
MIN_CONTAINMENT = 48


def normalized(text):
    text = unicodedata.normalize('NFKC', text)
    text = re.sub(r'\\{2,}(?=[A-Za-z])', lambda _: '\\', text)
    text = re.sub(r'\\(?:left|right)(?![A-Za-z])', '', text)
    text = re.sub(r'\\(?:dfrac|tfrac)(?![A-Za-z])', lambda _: r'\frac', text)
    text = re.sub(r'\\[\[\]()]|\$', '', text)
    return re.sub(r'\s+', '', text)


def unwrap(content):
    if not (content.startswith(DAPO_PREFIX) and content.rstrip().endswith(DAPO_SUFFIX)):
        raise ValueError('Unexpected DAPO prompt wrapper')
    question = content.removeprefix(DAPO_PREFIX).rstrip().removesuffix(DAPO_SUFFIX).strip()
    if not question:
        raise ValueError('Empty DAPO problem')
    # The published DAPO prompts use both single and double TeX escapes.
    return re.sub(r'\\{2,}(?=[A-Za-z])', lambda _: '\\', question)


def evaluation_rows(roots):
    paths = {path.resolve() for root in roots for path in root.rglob('*')
             if path.suffix in ('.parquet', '.jsonl') and path.is_file()}
    if not paths or any(not any(root.resolve() == p or root.resolve() in p.parents for p in paths) for root in roots):
        raise ValueError('Every supplied evaluation root must contain benchmark files')
    keys = defaultdict(list)
    sources = []
    for path in sorted(paths):
        if path.suffix == '.parquet':
            parquet = pq.ParquetFile(path)
            fields = [name for name in parquet.schema_arrow.names if name.casefold() in ('question', 'problem')]
            if len(fields) != 1:
                raise ValueError(f'Expected one question column in {path}')
            rows = parquet.read(columns=fields).to_pylist()
        else:
            with path.open() as stream:
                rows = [json.loads(line) for line in stream if line.strip()]
        for i, row in enumerate(rows):
            fields = [value for field, value in row.items() if field.casefold() in ('question', 'problem')]
            if len(fields) != 1 or not isinstance(fields[0], str) or not (key := normalized(fields[0]).casefold()):
                raise ValueError(f'Invalid evaluation question at {path}:{i + 1}')
            keys[key].append(f'{path}:{i + 1}')
        sources.append({'path': str(path), 'rows': len(rows), 'sha256': file_sha256(path)})
    return keys, sources


def dapo_rows(path):
    source = pq.ParquetFile(path)
    raw = {}
    for batch in source.iter_batches(batch_size=65536, columns=['prompt', 'reward_model', 'extra_info']):
        for row in batch.to_pylist():
            messages = row['prompt']
            if len(messages) != 1 or messages[0]['role'] != 'user':
                raise ValueError('Expected one DAPO user message')
            prompt = messages[0]['content']
            answer = str(row['reward_model']['ground_truth']).strip()
            existing = raw.get(prompt)
            if existing is None:
                raw[prompt] = {'source_id': row['extra_info']['index'], 'answers': {answer}, 'rows': 1}
            else:
                existing['answers'].add(answer)
                existing['rows'] += 1
    groups = {}
    for prompt, entry in raw.items():
        question = unwrap(prompt)
        key = normalized(question)
        if not key:
            raise ValueError('Empty normalized DAPO problem')
        if key not in groups:
            groups[key] = {**entry, 'question': question}
        else:
            groups[key]['answers'].update(entry['answers'])
            groups[key]['rows'] += entry['rows']
    if sum(group['rows'] for group in groups.values()) != source.metadata.num_rows:
        raise ValueError('DAPO row count changed during normalization')
    return groups, source.metadata.num_rows, len(raw)


def contained_queries(needles, haystacks):
    heads = defaultdict(list)
    for needle in needles:
        if len(needle) >= MIN_CONTAINMENT:
            heads[needle[:PREFIX_WIDTH]].append(needle)
    for haystack in haystacks:
        for start in range(len(haystack) - MIN_CONTAINMENT + 1):
            for needle in heads.get(haystack[start:start + PREFIX_WIDTH], ()):
                if haystack.startswith(needle, start):
                    yield needle, haystack


def prepare(dapo, benchmarks, output):
    evaluation, sources = evaluation_rows(benchmarks)
    groups, count, raw_prompts = dapo_rows(dapo)
    folded = {key.casefold() for key in groups}
    overlaps = defaultdict(set)
    for key in folded & evaluation.keys():
        overlaps[key].add(key)
    for needle, train in contained_queries(evaluation, folded):
        overlaps[train].add(needle)
    for train, benchmark in contained_queries(folded, evaluation):
        overlaps[train].add(benchmark)
    kept, removed = [], []
    reasons = Counter()
    duplicates = Counter()
    for key, entry in groups.items():
        question = entry['question']
        question_hash = hashlib.sha256(question.encode()).hexdigest()
        question_id = 'dapo-' + hashlib.sha256(key.encode()).hexdigest()[:24]
        matched = overlaps.get(key.casefold())
        answers = entry['answers']
        reason = 'evaluation_overlap' if matched else 'ambiguous_answer' if len(answers) != 1 or '' in answers else None
        if reason:
            reasons[reason] += 1
            duplicates[reason] += entry['rows']
            audit = {'id': question_id, 'reason': reason, 'source_id': entry['source_id'], 'source_rows': entry['rows']}
            if matched:
                audit['evaluation_ids'] = sorted({ref for item in matched for ref in evaluation[item]})
            removed.append(audit)
        else:
            kept.append({'id': question_id, 'question': question, 'question_hash': question_hash,
                         'answer': next(iter(answers)), 'source_id': entry['source_id'], 'source_rows': entry['rows']})
    if len({row['id'] for row in kept}) != len(kept) or len(kept) + sum(reasons.values()) != len(groups):
        raise ValueError('DAPO outputs are not unique or do not match the exclusion audit')
    if any(normalized(row['question']).casefold() in overlaps for row in kept):
        raise ValueError('An evaluation overlap survived')
    atomic_json(output / 'questions_source.json', kept)
    atomic_json(output / 'excluded.json', removed)
    report = {'dataset': str(dapo.resolve()), 'dataset_sha256': file_sha256(dapo), 'raw_rows': count,
              'distinct_wrapped_prompts': raw_prompts, 'distinct_normalized_questions': len(groups),
              'internal_duplicate_rows': count - len(groups), 'excluded_unique': dict(reasons),
              'excluded_source_rows': dict(duplicates), 'kept_questions': len(kept),
              'benchmark_questions': sum(s['rows'] for s in sources), 'benchmark_unique': len(evaluation),
              'benchmark_sources': sources, 'question_file_sha256': file_sha256(output / 'questions_source.json'),
              'matching': 'NFKC, whitespace, math delimiters and redundant TeX variation; exact group keys; '
                          'case-insensitive exact and bidirectional full-question containment for benchmark exclusion'}
    atomic_json(output / 'manifest.json', report)
    print(json.dumps({k: v for k, v in report.items() if k != 'benchmark_sources'}, ensure_ascii=False), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dapo', type=Path, required=True)
    parser.add_argument('--benchmark-root', type=Path, action='append', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    prepare(args.dapo, args.benchmark_root, args.output)


if __name__ == '__main__':
    main()
