# Egyptian-Arabic Support Intent Classifier (QLoRA)

A QLoRA fine-tune of `Qwen/Qwen2.5-1.5B-Instruct` that labels Egyptian-Arabic customer support messages with one of 8 intents. It is compared with the same model without fine-tuning and with a large model using few-shot prompting.

**Status:** work in progress. On the validation set, fine-tuning raised accuracy from 61.4% to 85.5%. The current adapters have not been scored on the test set.

## Task

The model receives one message and replies with one label:

`refund`, `delivery_delay`, `cancel_order`, `payment_problem`, `account_locked`, `product_question`, `complaint`, `other`

Any other output is counted as `INVALID`, which is scored as wrong.

## Data

| Split | Messages | Use |
| --- | --- | --- |
| Training (`train_core`) | 468 | Fine-tuning and few-shot examples |
| Validation | 83 | Comparing runs and choosing settings |
| Test | 150 | Final comparison only |

The training and validation messages come from one pool, split by intent. Part of the data is synthetic.

In a manual spot check of 55 training-pool messages, none had a wrong label.

## Method

| Setting | Value |
| --- | --- |
| Quantization | 4-bit NF4 |
| LoRA | r=16, alpha=32, dropout 0.05 |
| Target modules | All attention and MLP projection layers |
| Epochs | 3 (adapter_a), 5 (adapter_b) |
| Seed | 42 |
| Checkpoint kept | Lowest validation loss |
| Learning rate | 2e-4 |
| Effective batch size | 16 |
| Precision | fp16 |
| Max length | 256 |
| Loss | On the label only |

The large-model baseline is `gemini-3.5-flash-lite` with 24 examples (3 per intent) and the same instruction.

## Results

Validation set (83 messages), one seed per run:

| Model | Accuracy | Macro-F1 | Invalid | p50 latency | p95 latency |
| --- | --- | --- | --- | --- | --- |
| Qwen2.5-1.5B, no fine-tuning | 61.4% | 0.614 | 2 | 0.24 s | 0.34 s |
| + QLoRA, adapter_a | 85.5% | 0.854 | 0 | 0.39 s | 0.51 s |
| + QLoRA, adapter_b (epoch 1 checkpoint) | 84.3% | 0.846 | 0 | 0.41 s | 0.55 s |
| Gemini 3.5 Flash-Lite, 24-shot | 100% | 1.000 | 0 | 0.60 s | 4.83 s |

- Gemini's 100% is not a reliable estimate of its real accuracy. In an earlier pilot on the 150-message test set it scored 94.7%, and the pilot fine-tune scored 88.7%.
- Latency is not like-for-like. Gemini timings include the network, while Qwen ran on a local GPU.
- adapter_a and adapter_b differ by one message, which is within noise.
- adapter_b was trained for 5 epochs, but the kept checkpoint is from epoch 1, so its scores do not show the effect of longer training.

### Cost per 1,000 requests

| Model | Cost | Basis |
| --- | --- | --- |
| Fine-tuned Qwen (adapter_a) | about $0.04 | Assumed T4 at $0.40/hour, mean latency 0.38 s |
| Gemini 3.5 Flash-Lite | $0.18 | Hypothetical, at the paid prices set in the script |

The Qwen figure assumes a fully used GPU serving one request at a time. An idle GPU raises the real cost. Check both prices before relying on them.

## Error analysis

- `delivery_delay` is the weakest intent: F1 0.63 for adapter_a and 0.69 for adapter_b.
- adapter_a also over-predicts `refund` (precision 0.69).
- adapter_b misses 4 of 10 `complaint` messages.

A review of the individual misclassified messages is still to be done.

## Training curves

| Run | Kept checkpoint | Curve |
| --- | --- | --- |
| adapter_a (3 epochs) | `checkpoint-90` (epoch 3) | [plot](graphs/adapter_a_loss.png) |
| adapter_b (5 epochs) | `checkpoint-30` (epoch 1) | [plot](graphs/adapter_b_loss.png) |

In the 5-epoch run, validation loss was lowest after epoch 1 (about 0.135) while training loss fell to nearly zero. This suggests overfitting after the first epoch.

## Limitations

- One seed per run.
- The validation set is small: one message is about 1.2 accuracy points.
- Validation data is partly synthetic, so scores are likely higher than on real messages.
- The label check is a small sample and does not cover the other messages.

## Reproduce

Requirements: a GPU such as a T4, and a Gemini API key in `GEMINI_API_KEY` for the baseline.

```bash
pip install -r requirements.txt
cp data/train.jsonl data/test.jsonl .   # the scripts read from the repo root
python split_data.py                    # creates train_core.jsonl and val.jsonl
python train.py                         # trains an adapter
python evaluate.py                      # scores a Qwen model
python baseline.py                      # scores Gemini
```

Set the options at the top of each script before running:

- `train.py`: `OUT`, `EPOCHS` and `R`. It is currently set for a rank 32 run (`adapter_c`), which has no reported results. Use `R = 16` with `EPOCHS = 3` or `5` for adapter_a or adapter_b.
- `evaluate.py`: `ADAPTER` and `DATA_FILE`. Set `USE_ADAPTER = False` to score the untuned model.
- `baseline.py`: `DATA_FILE`. Keep it on `val.jsonl` while tuning.

| Path | Contents |
| --- | --- |
| `helper.py` | Labels, instruction, parsing and logging |
| `split_data.py` | Duplicate and leakage checks, stratified split |
| `train.py` | QLoRA training |
| `evaluate.py` | Scores the Qwen models |
| `baseline.py` | Scores Gemini |
| `data/` | Data and label spot check |
| `logs/`, `results/`, `graphs/` | Run logs, predictions and loss curves |

## Next steps

1. Review the errors and fix any wrong labels.
2. Add Franco-Arabic examples and hard negatives for `delivery_delay`, `complaint` and `refund`.
3. Try LoRA rank 32 and Qwen2.5-3B, comparing on validation only.
4. Fix the number of epochs, retrain on all 551 training-pool examples, and score the test set once for both models.
5. Publish the adapter and dataset on the Hugging Face Hub.
