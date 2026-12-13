"""Validate M0 State and joint fixtures without invoking models or tools."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GROUPS = {
    'state': dict(chat=40, followup=40, clarify=30, tool_json=30, tool_result=30, stability=30),
    'joint': dict.fromkeys('chat search navigation query delegate followup clarify cancel'.split(), 10),
}


def normalize(text):
    return re.sub(r'[^\w]', '', text.casefold())


def validate(name):
    path = ROOT / f'{name}.jsonl'
    data = path.read_bytes()
    rows = [json.loads(line) for line in data.decode().splitlines()]
    groups = Counter(row['group'] for row in rows)
    if groups != GROUPS[name]:
        raise ValueError(f'{name}: unexpected groups {groups}')

    for index, row in enumerate(rows, 1):
        case = row['id']
        turns, ctx, expected = row['turns'], row['context'], row['expected']
        if case != f'{name}-{index:03d}' or not row['tags'] or row['locale'] != 'zh':
            raise ValueError(f'{case}: invalid metadata')
        if not turns or turns[-1]['role'] != 'user' or not expected['action']:
            raise ValueError(f'{case}: missing question or action')
        for turn in turns:
            if turn['role'] not in ('user', 'assistant') or not turn['content'].strip():
                raise ValueError(f'{case}: invalid turn')
        if set(expected.get('required', [])) & set(expected.get('forbidden', [])):
            raise ValueError(f'{case}: contradictory criteria')
        if row['group'] == 'tool_result':
            tool = json.loads(ctx['text'].removeprefix('```json\n').removesuffix('\n```'))
            if tool['query'] != turns[-1]['content'] or tool['tool'] != 'search':
                raise ValueError(f'{case}: inconsistent simulated result')
            if any(term not in ctx['text'] for term in expected['required']):
                raise ValueError(f'{case}: unsupported facts')
        if name == 'joint':
            if expected['action'] == 'followup' and ctx['tasks'] != [expected['target']]:
                raise ValueError(f'{case}: ambiguous target')
            if any(term not in turns[-1]['content'] for term in expected.get('query_terms', [])):
                raise ValueError(f'{case}: query mismatch')
    if name == 'state':
        tags = Counter(tag for row in rows for tag in row['tags'])
        if any(tags[tag] != 10 for tag in ('stop', 'repeat', 'address')):
            raise ValueError('expected ten cases per stability category')
    print(name, len(rows), hashlib.sha256(data).hexdigest())
    return rows


def main():
    seen = {}
    for name in GROUPS:
        for row in validate(name):
            text = normalize(row['turns'][-1]['content'])
            if not text or text in seen:
                raise ValueError(f"duplicate question: {row['id']} {seen.get(text)}")
            seen[text] = row['id']

    for path in [ROOT / 'jev.jsonl', ROOT / 'legacy.jsonl',
                 ROOT.parent / 'data' / 'route' / 'route-train-v1.jsonl']:
        collisions = []
        for line in path.read_text(encoding='utf-8').splitlines():
            row = json.loads(line)
            text = normalize(row['text'] if 'text' in row else row['turns'][-1]['content'])
            if text in seen:
                collisions.append((seen[text], row['id']))
        if collisions:
            raise ValueError(f'{path.name}: {collisions}')
    print('No duplicate final user turns detected in the checked fixtures.')


if __name__ == '__main__':
    main()
