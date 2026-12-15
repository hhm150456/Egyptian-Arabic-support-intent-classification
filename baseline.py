import time, json, random
from google import genai
from google.genai import types
from sklearn.metrics import accuracy_score, f1_score
from helper import *

# ===================== SETTINGS: edit these =====================
DATA_FILE = 'val.jsonl'
SHOTS_FROM = 'train_core.jsonl'
MODEL = 'gemini-3.5-flash-lite'
# ================================================================

client = genai.Client(api_key=GEMINI_API_KEY)                 # reads GEMINI_API_KEY from the environment
PRICE_IN, PRICE_OUT = 0.30, 2.50        # paid-tier USD per million tokens. CHECK the pricing page and edit.
SLEEP = 5                               # seconds between calls, keeps you under free-tier limits
NL = chr(10)

pool, data = load(SHOTS_FROM), load(DATA_FILE)
random.seed(0)
shots = []
for lab in LABELS:
    shots += random.sample([r for r in pool if r['label'] == lab], 3)
random.shuffle(shots)
examples = NL.join('Message: ' + r['text'] + NL + 'Label: ' + r['label'] for r in shots)
system = SYSTEM + NL + NL + 'Examples:' + NL + examples

cfg = types.GenerateContentConfig(system_instruction=system, max_output_tokens=64)

log = get_logger('baseline', 'baseline.log')
log.info('model=%s data=%s (%d messages)', MODEL, DATA_FILE, len(data))
if 'test' in DATA_FILE:
    log.warning('Scoring on the TEST set. Do this once, with your final settings only.')

def ask(text):
    for attempt in range(6):
        t0 = time.time()
        try:
            resp = client.models.generate_content(model=MODEL, contents=text, config=cfg)
            return resp, time.time() - t0
        except Exception as e:
            log.warning('retry %d after error: %s', attempt + 1, str(e)[:100])
            time.sleep(15 * (attempt + 1))
    raise RuntimeError('too many failures')

preds, lat, tin, tout = [], [], 0, 0
for r in data:
    resp, dt = ask(r['text'])
    lat.append(dt)
    preds.append(parse(resp.text or ''))
    log.info('%d/%d true=%s pred=%s %.2fs', len(preds), len(data), r['label'], preds[-1], dt)
    u = resp.usage_metadata
    tin += (u.prompt_token_count or 0)
    tout += (u.candidates_token_count or 0)
    time.sleep(SLEEP)

y = [r['label'] for r in data]
cost = (tin * PRICE_IN + tout * PRICE_OUT) / 1e6
lat_sorted = sorted(lat)
acc = accuracy_score(y, preds)
macro = f1_score(y, preds, average='macro', labels=LABELS)
log.info('accuracy %.3f   macro-F1 %.3f   invalid %d', acc, macro, preds.count('INVALID'))
log.info('p50 %.2fs   p95 %.2fs', lat_sorted[len(lat) // 2], lat_sorted[int(0.95 * len(lat))])
log.info('cost per 1k requests $%.2f (hypothetical, at the paid prices above)', cost / len(data) * 1000)
out = 'baseline_preds_%s.json' % DATA_FILE.replace('.jsonl', '')
json.dump(preds, open(out, 'w'))
log.info('predictions saved to %s', out)