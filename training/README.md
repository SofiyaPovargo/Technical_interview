# Дообучение модели-интервьюера (Qwen2.5-1.5B, QLoRA, Unsloth)

Бесплатно на Google Colab (T4, fp16). Датасет — `ыща/data` (1365 train / 135 val).

## 0. Что понадобится
- Аккаунт Hugging Face + токен (write). В Colab: `%env HF_TOKEN=hf_...`
- Runtime: `Runtime → Change runtime type → T4 GPU`.

## 1. Загрузить датасет на HF Hub (один раз, локально)
```bash
export HF_TOKEN=hf_...
python push_dataset.py --data-dir "/Users/sofiya/Downloads/Telegram Desktop/ыща/data" \
  --repo-id <login>/ds-interviewer-sft
```

## 2. Colab: установка
```python
!pip install -q unsloth
!pip install -q --upgrade --no-cache-dir unsloth unsloth_zoo
!pip install -q trl peft transformers datasets accelerate bitsandbytes
```

## 3. Colab: данные и подготовка
Загрузите папку `training/` в `/content/training`. Затем:
```bash
%env HF_TOKEN=hf_...
!python /content/training/prepare_data.py \
  --data-dir /content/data --out-dir /content/prepared
```
`--data-dir` — локальная копия датасета или скачайте с HF:
```python
from datasets import load_dataset
ds = load_dataset("<login>/ds-interviewer-sft", split="train")
ds.to_json("data/train.jsonl", orient="records", lines=True, force_ascii=False)
```

## 4. Обучение (QLoRA)
```bash
!python /content/training/train.py \
  --train /content/prepared/train.jsonl \
  --val /content/prepared/val.jsonl \
  --output-dir /content/outputs/qwen15-interviewer \
  --hub-repo <login>/qwen2.5-1.5b-ds-interviewer-lora \
  --push-to-hub
```
Параметры по умолчанию: `r=16, α=32, lr=2e-4, 3 эпохи, batch=2, grad_accum=8, max_seq_len=2048`.
Чекпоинты каждые 100 шагов пушатся в HF (`hub_strategy`), при обрыве — `--resume-from-checkpoint ...`.

Проверка адаптера:
```bash
!python /content/training/infer.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter /content/outputs/qwen15-interviewer
```

## 5. Смержить адаптер (для приложения)
Приложению нужна **merged**-модель (без `peft`):
```bash
!python /content/training/merge.py \
  --model Qwen/Qwen2.5-1.5B-Instruct \
  --adapter /content/outputs/qwen15-interviewer \
  --output-dir /content/merged \
  --push-repo <login>/qwen2.5-1.5b-ds-interviewer-merged
```

## 6. Использовать в приложении
В `technical_interview_model/.env`:
```
LLM_MODEL_REPO=<login>/qwen2.5-1.5b-ds-interviewer-merged
```
и перезапустить приложение. Если модель не указана — берётся базовая `Qwen/Qwen2.5-1.5B-Instruct`.

## Замечания
- На T4 всегда `fp16` (bf16 недоступен).
- Данные маленькие: следите за `eval_loss`; при переобучении уменьшите эпохи до 2.
- Датасет синтетический — после обучения выборочно проверьте генерации.
- Если Unsloth не встал, есть запасной путь: TRL `SFTTrainer` + `peft` (медленнее, но переносимо).
