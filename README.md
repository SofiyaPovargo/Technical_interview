# technical-interview-model

Модель для симуляции и оценки технических собеседований (ML/DL-направление). Проект собирает реальные записи mock-интервью с YouTube, размечает реплики по ролям (интервьюер / кандидат) и использует полученный датасет для дообучения базовой LLM.

## Модель

- **Базовая LLM**: Qwen Instruct 7B–8B-класса.
- **Дообучение**: QLoRA/LoRA, SFT через Hugging Face `transformers` + `peft` + `trl` + `bitsandbytes`.
- **Inference**: vLLM через OpenAI-compatible API.
- **Стек пайплайна данных**: Python 3.13+, `uv`, `yt-dlp`, `youtube-transcript-api`, `openai`, `pyannote-audio`.

Разбивка на реплики выполняется **по звуку** (диаризация через pyannote HF-модель), а не по тексту. LLM классифицирует роль спикера (классы: `interviewer`, `candidate`, `other`) по контенту его реплик.

## Подход к сбору данных для обучения

Пайплайн идемпотентен: каждый шаг пропускает уже готовые артефакты.

### 1. Манифест видео — `data/manifests/videos.csv`

Список видео вручную: `video_id`, `url`, `title`, `language`, `target_role`, `status`, `transcript_language`, `is_generated`, `error`.

### 2. Скачивание аудио — `src/download_audio.py`

Скачивает аудиодорожку каждого видео из манифеста через `yt-dlp`, конвертирует в моно-WAV 16 кГц → `data/raw/audio/{video_id}.wav`.

### 3. Транскрипты — `src/fetch_transcripts.py`

Тянет субтитры YouTube (`en`/`ru`, в приоритете) → `data/raw/transcripts/{video_id}.json` с таймкодами сегментов.

### 4. Диаризация — `src/diarize_audio.py`

Разбивает аудиодорожку на спикеров через pyannote (`pyannote/speaker-diarization-3.1`) → `data/interim/diarization/{video_id}.json` с сегментами `start`/`end`/`speaker`.

### 5. Реплики по звуку — `src/build_speaker_turns.py`

Склеивает соседние диаризационные сегменты одного спикера (пауза ≤ 1.5 c) в реплики и приклеивает текст субтитров по пересечению таймкодов. Реплики короче 25 символов отбрасываются → `data/interim/speaker_turns/{video_id}.json`.

### 6. Разметка ролей — `src/classify_roles.py`

LLM классифицирует роль каждого спикера (`interviewer` / `candidate` / `other`) по всему его контенту в интервью, `temperature=0`. Роль присваивается всем репликам спикера → `data/interim/role_predictions/{video_id}.json`.

### 7. Сводный датасет — `src/build_role_dataset.py`

Собирает разметку всех видео в единый файл `data/interim/dataset_by_roles.json`, группируя реплики по ролям и добавляя статистику по датасету.

## Проверка качества

```bash
uv run ruff format .
uv run ruff check --fix .
uv run ty check
uv run pytest
```