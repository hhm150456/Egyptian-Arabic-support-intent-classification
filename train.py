import json, torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
from peft import LoraConfig, prepare_model_for_kbit_training
from trl import SFTTrainer, SFTConfig
from helper import *

# ===================== SETTINGS: edit these =====================
BASE = 'Qwen/Qwen2.5-1.5B-Instruct'
TRAIN_FILE = 'train_core.jsonl'
VAL_FILE = 'val.jsonl'          # use '' for the final run (no validation set)
OUT = 'adapter_c'               # name of this run's adapter folder
EPOCHS = 3
LR = 2e-4
R = 32                          # LoRA rank (alpha is set to 2 x R)
SEED = 42
# ================================================================
use_val = bool(VAL_FILE)

log = get_logger('train', OUT + '.log')
log.info('settings: base=%s train=%s val=%s out=%s epochs=%s lr=%s r=%s seed=%s', BASE, TRAIN_FILE, VAL_FILE, OUT, EPOCHS, LR, R, SEED)

tok = AutoTokenizer.from_pretrained(BASE)
bnb = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type='nf4',
                         bnb_4bit_compute_dtype=torch.float16,
                         bnb_4bit_use_double_quant=True)
model = AutoModelForCausalLM.from_pretrained(BASE, quantization_config=bnb, device_map='auto')
model = prepare_model_for_kbit_training(model)

def to_example(r):
    return {'prompt': [{'role': 'system', 'content': SYSTEM},
                       {'role': 'user', 'content': r['text']}],
            'completion': [{'role': 'assistant', 'content': r['label']}]}

train_ds = Dataset.from_list([to_example(r) for r in load(TRAIN_FILE)])
val_ds = Dataset.from_list([to_example(r) for r in load(VAL_FILE)]) if use_val else None
log.info('train examples: %d, validation examples: %d', len(train_ds), len(val_ds) if val_ds else 0)

lora = LoraConfig(r=R, lora_alpha=2 * R, lora_dropout=0.05, task_type='CAUSAL_LM',
                  target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                                  'gate_proj', 'up_proj', 'down_proj'])

cfg = SFTConfig(output_dir=OUT + '_ckpt', num_train_epochs=EPOCHS,
                per_device_train_batch_size=8, per_device_eval_batch_size=8,
                gradient_accumulation_steps=2, learning_rate=LR,
                lr_scheduler_type='cosine',
                logging_steps=5, fp16=True, max_length=256,
                report_to='none', seed=SEED,
                eval_strategy='epoch' if use_val else 'no',
                save_strategy='epoch' if use_val else 'no',
                save_total_limit=1,
                load_best_model_at_end=use_val,
                metric_for_best_model='eval_loss', greater_is_better=False)

trainer = SFTTrainer(model=model, args=cfg, train_dataset=train_ds,
                     eval_dataset=val_ds, peft_config=lora, processing_class=tok)
trainer.model.print_trainable_parameters()
trainer.train()

if use_val:
    log.info('best checkpoint (lowest validation loss): %s', trainer.state.best_model_checkpoint)
trainer.model.save_pretrained(OUT)
tok.save_pretrained(OUT)
json.dump(trainer.state.log_history, open(OUT + '_log.json', 'w'), indent=2)

# loss curves: if validation loss rises while training loss keeps falling, it is overfitting
try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    hist = trainer.state.log_history
    tr = [(h['step'], h['loss']) for h in hist if 'loss' in h]
    ev = [(h['step'], h['eval_loss']) for h in hist if 'eval_loss' in h]
    plt.figure(figsize=(6, 4))
    plt.plot(*zip(*tr), label='train loss')
    if ev:
        plt.plot(*zip(*ev), marker='o', label='validation loss')
    plt.xlabel('step'); plt.ylabel('loss'); plt.legend(); plt.tight_layout()
    plt.savefig(OUT + '_loss.png', dpi=150)
    log.info('saved %s_loss.png', OUT)
except Exception as e:
    log.warning('could not plot loss curves: %s', e)
log.info('done, adapter saved to %s', OUT)