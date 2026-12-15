import time, json, torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import PeftModel
from sklearn.metrics import accuracy_score, f1_score, classification_report
from helper import *

# ===================== SETTINGS: edit these =====================
BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
ADAPTER = 'adapter_b'           # folder written by train.py
USE_ADAPTER = True              # False = score the untuned base model
DATA_FILE = 'val.jsonl'         # 'val.jsonl' while tuning, 'test.jsonl' once at the end
# ================================================================

tag = ADAPTER if USE_ADAPTER else 'base'
preds_out = 'preds_%s_%s.json' % (tag, DATA_FILE.replace('.jsonl', ''))
log = get_logger('evaluate', 'evaluate.log')
if 'test' in DATA_FILE:
    log.warning('Scoring on the TEST set. Do this once, with your final settings only.')

tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.float16)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map='auto')
if USE_ADAPTER:
    model = PeftModel.from_pretrained(model, ADAPTER)
model.eval()

data = load(DATA_FILE)
y = [r['label'] for r in data]

def predict(text):
    msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': text}]
    enc = tok.apply_chat_template(msgs, add_generation_prompt=True,
                                  return_tensors='pt', return_dict=True).to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=8, do_sample=False)
    return tok.decode(out[0][enc['input_ids'].shape[1]:], skip_special_tokens=True)

for r in data[:3]:
    predict(r['text'])                      # warm-up

preds, lat = [], []
for r in data:
    torch.cuda.synchronize()
    t0 = time.time()
    out = predict(r['text'])
    torch.cuda.synchronize()
    lat.append(time.time() - t0)
    preds.append(parse(out))
    log.info('%d/%d true=%s pred=%s %.3fs', len(preds), len(data), r['label'], preds[-1], lat[-1])

lat_sorted = sorted(lat)
acc = accuracy_score(y, preds)
macro = f1_score(y, preds, average='macro', labels=LABELS)
log.info('===== %s on %s', tag, DATA_FILE)
log.info('accuracy %.3f   macro-F1 %.3f   invalid %d', acc, macro, preds.count('INVALID'))
log.info('p50 %.3fs   p95 %.3fs   mean %.3fs', lat_sorted[len(lat) // 2],
         lat_sorted[int(0.95 * len(lat))], sum(lat) / len(lat))
print(classification_report(y, preds, labels=LABELS, zero_division=0))
json.dump(preds, open(preds_out, 'w'))
log.info('predictions saved to %s', preds_out)