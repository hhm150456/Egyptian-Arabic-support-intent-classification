import json, sys
from collections import Counter
from sklearn.model_selection import train_test_split
from helper import load, LABELS

SEED = 42
VAL_FRACTION = 0.15

rows = load('train.jsonl')
test = load('test.jsonl')

# --- sanity checks -----------------------------------------------------------
bad = [r for r in rows + test if r['label'] not in LABELS]
if bad:
    sys.exit('Unknown labels found, fix these first: %s' % sorted({r['label'] for r in bad}))

def key(r):
    return r['text'].strip().lower()

seen, uniq = set(), []
for r in rows:
    if key(r) not in seen:
        seen.add(key(r))
        uniq.append(r)
print('train.jsonl: %d rows, %d exact duplicates removed -> %d' % (len(rows), len(rows) - len(uniq), len(uniq)))

overlap = seen & {key(r) for r in test}
if overlap:
    print('LEAKAGE: %d messages appear in both train and test. Remove them from train.jsonl:' % len(overlap))
    for t in sorted(overlap)[:20]:
        print('   ', t)
    sys.exit(1)
print('test.jsonl: %d rows, no overlap with train' % len(test))

# --- split -------------------------------------------------------------------
y = [r['label'] for r in uniq]
core, val = train_test_split(uniq, test_size=VAL_FRACTION, stratify=y, random_state=SEED)

def dump(path, rs):
    with open(path, 'w', encoding='utf-8') as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + chr(10))

dump('train_core.jsonl', core)
dump('val.jsonl', val)

print()
print('train_core.jsonl: %d   val.jsonl: %d   test.jsonl: %d' % (len(core), len(val), len(test)))
cc, cv, ct = (Counter(r['label'] for r in s) for s in (core, val, test))
print('%-18s %6s %6s %6s' % ('intent', 'core', 'val', 'test'))
for lab in LABELS:
    print('%-18s %6d %6d %6d' % (lab, cc[lab], cv[lab], ct[lab]))
