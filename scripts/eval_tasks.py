""
import json
import re
import subprocess

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXTRAS = {'AIME2024': (30, 4), 'AIME2026': (30, 4), 'amc23': (40, 4), 'BeyondAIME': (100, 1),
          'OlympiadBench': (674, 1), 'GPQA': (198, 1), 'openai_humaneval': (164, 1)}

DATA = ROOT / 'data/test_benchmarks'
CODE = 'openai_humaneval'
PARQUET = {'AIME2024': ('Problem', 'Answer'), 'AIME2026': ('problem', 'answer'), 'amc23': ('question', 'answer')}


def extra_rows(names):
    rows = []
    for name, (count, samples) in EXTRAS.items():
        if name not in names:
            continue
        folder = DATA / name
        if name in PARQUET:
            import pyarrow.parquet as pq
            path, = folder.rglob('*.parquet')
            items = pq.read_table(path).to_pylist()
        else:
            path = folder / 'test.jsonl'
            items = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if len(items) != count:
            raise ValueError(f'Unexpected number of questions for {name}')
        for i, item in enumerate(items):
            if name in PARQUET:
                qkey, akey = PARQUET[name]
                question, answer = item[qkey], item[akey]
                if isinstance(answer, float) and answer.is_integer():
                    answer = int(answer)
                messages = None
            else:
                question, answer = item['problem'], item['answer']
                messages = item['messages']
            if not question or answer is None or not str(answer).strip():
                raise ValueError(f'Empty task or answer in {name} at {i}')
            qid = f'{name}/{path.name}:{i}'
            for slot in range(samples):
                row = {'benchmark': name, 'question_id': qid, 'sample_index': slot,
                       'sample_id': f'{qid}/sample-{slot:02d}', 'question': question,
                       'ground_truth': str(answer) if name == CODE else str(answer).strip(), 'messages': messages}
                if name == CODE:
                    row.update(test=item['test'], entry_point=item['entry_point'], task_id=item['task_id'])
                rows.append(row)
    return rows


def gpqa_letter(text):
    boxes = re.findall(r'\\boxed\s*\{((?:[^{}]|\{[^{}]*\})*)\}', text)
    if boxes:
        answer = re.sub(r'\\(?:text|mathrm|mathbf|textbf)\{([^{}]+)\}', r'\1', boxes[-1])
    else:
        lines = text.strip().splitlines()
        answer = lines[-1] if lines else ''
    match = re.fullmatch(r'(?:the )?(?:final )?(?:answer(?: is|:)?\s*)?(?:option\s*)?[(\s*$]*([A-D])[)\s*$.]*',
                         answer.strip(), re.IGNORECASE)
    return match.group(1).upper() if match else None




_SANDBOX = [
    '/usr/bin/bwrap', '--unshare-all', '--new-session', '--die-with-parent', '--cap-drop', 'ALL',
    '--ro-bind', '/usr/bin/python3', '/usr/bin/python3', '--ro-bind', '/usr/lib', '/usr/lib',
    '--ro-bind', '/usr/lib64', '/usr/lib64', '--symlink', 'usr/lib', '/lib', '--symlink', 'usr/lib64', '/lib64',
    '--chdir', '/', '--remount-ro', '/', '/usr/bin/python3', '-I', '-S', '-c',
    """import resource, random, sys, os
for typ, limit in ((resource.RLIMIT_CPU, 3), (resource.RLIMIT_AS, 512 << 20),
                   (resource.RLIMIT_NPROC, 1), (resource.RLIMIT_NOFILE, 32),
                   (resource.RLIMIT_CORE, 0), (resource.RLIMIT_FSIZE, 0)):
    resource.setrlimit(typ, (limit, limit))
random.seed(42)
exit_process = os._exit
exec(compile(sys.stdin.read(), '<solution>', 'exec'), {'__name__':'__candidate__'})
exit_process(42)
"""
]


def isolated_check(program):
    try:
        result = subprocess.run(_SANDBOX, input=program.encode(), stdout=subprocess.DEVNULL,
                                stderr=subprocess.DEVNULL, env={'PATH': '/usr/bin:/bin'}, timeout=6)
        return result.returncode == 42
    except subprocess.TimeoutExpired:
        return False


def code_passes(row, text):
    blocks = re.findall(r'```(?:py(?:thon)?)?[ \t]*\n(.*?)```', text, re.S | re.I)
    entry = row['entry_point']
    pattern = rf'\bdef\s+{re.escape(entry)}\s*\('
    code = next((b for b in reversed(blocks) if re.search(pattern, b)), text if not blocks else '')
    if not re.search(pattern, code):
        return False
    return isolated_check(f"{code}\n\n{row['test']}\ncheck({entry})\n")


def grade(row, text):
    if row['benchmark'] == 'GPQA':
        return gpqa_letter(text) == row['ground_truth']
    if row['benchmark'] == CODE:
        return code_passes(row, text)
    from verl.utils.reward_score.math_verify import compute_score
    gold = row['ground_truth'].replace('$', '') if row['benchmark'] == 'OlympiadBench' else row['ground_truth']
    return bool(compute_score(text, gold, timeout=10.))
