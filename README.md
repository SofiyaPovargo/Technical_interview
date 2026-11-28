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

## Приложение-интервьюер с распознаванием голоса

Веб-приложение проводит техническое интервью: записывает ответ кандидата с
микрофона, распознаёт речь, генерирует реплику интервьюера дообученной моделью
Qwen2.5-1.5B и сохраняет сценарий интервью в PostgreSQL.

Поток: `браузер (микрофон) → VAD (silero) → ASR (faster-whisper) → Qwen2.5 + LoRA → ответ → (озвучка браузером) → PostgreSQL`.

### Запуск

```bash
docker compose up -d          # Qdrant + PostgreSQL
uv run technical-interview-model
# либо: uv run uvicorn technical_interview_model.api.main:app --reload
```

Открыть `http://127.0.0.1:8000`. Нажать «Прогрев» (загрузить модель), затем
«Начать интервью» и говорить в микрофон (или ввести ответ текстом).

Первый запуск скачивает модель Qwen (~3 ГБ) и модель Whisper. Требуется
`ffmpeg` (для декодирования webm из браузера) и валидный `HF_TOKEN` в `.env`.

### Модель

- По умолчанию `LLM_MODEL_REPO=Qwen/Qwen2.5-1.5B-Instruct` (базовая).
- После дообучения укажите merged-репозиторий:
  `LLM_MODEL_REPO=<login>/qwen2.5-1.5b-ds-interviewer-merged`.
  Скрипты обучения — в `../course_project/training/` (см. `training/README.md`).

### Ключевые переменные `.env`

```
POSTGRES_USER / POSTGRES_PASSWORD / POSTGRES_DB
HF_TOKEN=...
LLM_MODEL_REPO=Qwen/Qwen2.5-1.5B-Instruct
LLM_DEVICE=auto
ASR_MODEL_SIZE=small
ASR_DEVICE=cpu
ASR_COMPUTE_TYPE=int8
```

### API

- `POST /api/warmup` — загрузить модель заранее.
- `POST /api/sessions` — создать сессию (генерирует вступительный вопрос).
- `POST /api/sessions/{id}/turn` — аудио → `{transcript, reply}`.
- `POST /api/sessions/{id}/text` — текстовый ход (для тестов без микрофона).
- `GET /api/sessions/{id}` — сессия и ходы.
- `GET /api/sessions/{id}/export` — сценарий интервью в JSON.
- `GET /healthz`, `GET /docs` (Swagger).

## Проверка качества

```bash
uv run ruff format .
uv run ruff check --fix .
uv run ty check
uv run pytest
```