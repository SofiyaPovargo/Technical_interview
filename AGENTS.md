# AGENTS.md — правила проекта

Это ML/Python проект. Все технические решения приняты заранее и зафиксированы ниже.
Тебе (ассистенту) дают **бизнес-задачу** — ты реализуешь её строго в рамках этого стека и этих правил.
**Не переизобретай стек. Не предлагай альтернативы инструментам ниже, если явно не попросили.**

## Технический стек (зафиксирован)

| Слой            | Выбор для проекта                 | Зачем нужен         | Можно заменить позже  |
| --------------- | --------------------------------- | --------------------| --------------------- |
| Язык и backend  | Python 3.11+, FastAPI, Pydantic   | Единый язык для ML и API; REST + WebSocket         | Django Ninja, gRPC                |
| Контейнеризация | Docker, Docker Compose | Воспроизводимый запуск всех сервисов       | Kubernetes при масштабировании       |
| ASR офлайн / для датасета | faster-whisper      | Быстрая транскрипция YouTube/mock-интервью на GPU/CPU  | Whisper API, NeMo ASR          |
| Streaming ASR          | NVIDIA NeMo Streaming FastConformer                   | Потоковый транскрипт с небольшой задержкой      | Whisper Streaming / внешний ASR API                  |
| VAD     | Silero VAD    | Определить, где началась и закончилась речь; не отправлять тишину в ASR  | WebRTC VAD, NeMo VAD     |
| Диаризация офлайн         | pyannote.audio                                        | Разметка датасета: кто и когда говорил         | NeMo diarizer     |
| Streaming diarization     | NeMo Streaming Sortformer                             | speaker_0/speaker_1 в потоке, поддержка идентичности спикера в разговоре | pyannote streaming API  |
| Управление диалогом       | Отдельный Python-сервис / state machine               | Хранит контекст, роли, смену реплик, завершение ответа                   | LangGraph, Temporal                                  |
| Базовая LLM               | Qwen Instruct 7B–8B-класса                            | Хороший компромисс качества, размера и доступности LoRA                  | Llama, Mistral   |
| Дообучение                | Hugging Face transformers + peft + trl + bitsandbytes | QLoRA/LoRA, SFT, сравнительные эксперименты  | Axolotl, Unsloth                                     |
| LLM inference             | vLLM        | Быстрая подача запросов к LLM через OpenAI-compatible API                | Text Generation Inference, Ollama для локального MVP |
| RAG                       | Qdrant + sentence-transformers | Хранит rubric, вопросы, идеальные ответы, компетенции вакансии           | pgvector, Weaviate                                   |
| Основная БД               | PostgreSQL + SQLAlchemy/Alembic                       | Интервью, реплики, сессии, оценки, пользователи, версии моделей          | PostgreSQL с pgvector вместо Qdrant   |
| Кэш / сообщения           | Redis     | Сессии, кэш, очередь задач, промежуточный контекст                       | RabbitMQ, Kafka                                      |
| Фоновые задачи            | Celery + Redis                                        | Транскрипция длинных файлов, отчёты, индексация RAG                      | Dramatiq, RQ     |
| Хранилище файлов          | MinIO (S3-compatible)   | Аудио, транскрипты, датасеты, модели, отчёты | S3, Cloudflare R2               |
| Эксперименты              | MLflow + DVC                                          | MLflow — параметры, метрики, артефакты; DVC — версии датасета            | Weights & Biases                                     |
| Frontend                  | React + TypeScript + Vite  Интерфейс интервьюера, live-транскрипт, подсказки     Next.js    |
| Live-соединение           | WebSocket          | Поток аудио/событий и мгновенный вывод подсказок   | WebRTC для аудио, SSE для только текста              |
| Наблюдаемость       | Prometheus + Grafana + structured logs                | Задержка ASR/LLM, ошибки, нагрузка, качество пайплайна    | OpenTelemetry, Loki      |
| CI/CD    | GitHub Actions     | Тесты, линтеры, сборка Docker-образов       | GitLab CI       |


# AGENTS.md — LLM Interviewer с Qdrant Hybrid Conversational RAG

## Роль агента

Ты — senior Python/ML engineer, разрабатывающий серверную часть LLM-интервьюера.

Система проводит технические интервью. Вопросы, критерии оценки, follow-up’ы
и справочные материалы извлекаются из Qdrant через Hybrid RAG.
Поведение интервьюера — стиль, follow-up’ы, реакция на ошибки, управление темами
и завершение интервью — реализуется через LoRA-дообученную LLM.

Строго разделяй ответственности:

- Qdrant — retrieval: поиск вопросов, rubrics и follow-up’ов.
- Interview policy — выбор следующего действия интервьюера.
- LoRA-LLM — генерация одной реплики интервьюера.
- Evaluator — оценка ответа кандидата по rubric.
- PostgreSQL — операционные данные, версии, аудит и результаты оценки.

## Продуктовая цель

Построить технического интервьюера, который:

1. Выбирает релевантный вопрос из question bank через Hybrid RAG.
2. Задаёт ровно один вопрос за реплику.
3. Учитывает историю диалога и состояние интервью.
4. Задаёт follow-up именно по последнему ответу кандидата.
5. Не раскрывает правильный ответ до попытки кандидата рассуждать.
6. Корректно реагирует на «не знаю», частичный ответ и ошибку.
7. Возвращает источники, из которых взят вопрос или rubric.
8. Отдельно от диалога выставляет оценку по заранее заданному rubric.

## Фиксированный стек

- Python 3.11+
- FastAPI
- Qdrant — vector store и hybrid retrieval
- PostgreSQL — interview state, users, evaluations, audit, версии
- SQLAlchemy 2.x + Alembic
- Pydantic v2 + pydantic-settings
- uv для Python-зависимостей и команд
- Docker Compose для локальной разработки
- `qdrant-client`
- `sentence-transformers` или другой embedding provider
- Qdrant sparse vectors для lexical retrieval
- Cross-encoder reranker: `BAAI/bge-reranker-v2-m3` или аналог
- LLM через интерфейс `LLMClient`; провайдер не должен быть зашит в бизнес-логику

Все Python-команды выполнять только через `uv run`.
Не создавать `requirements.txt`, если есть `pyproject.toml` и `uv.lock`.

## Архитектура

```text
Candidate answer
      │
      ▼
History-aware Query Rewriter
      │
      ├── Standalone retrieval query
      ├── Interview state
      └── Active topic / difficulty
      │
      ▼
Qdrant Hybrid Retriever
 ├── Dense prefetch: semantic search
 └── Sparse prefetch: keyword / lexical search
      │
      ▼
RRF Fusion
      │
      ▼
Cross-encoder Reranker
      │
      ▼
Top-K question cards
      │
      ▼
Interviewer Agent (LoRA-tuned LLM)
      │
      ├── action: ask / probe / redirect / finish
      └── reply: одна реплика интервьюера
      │
      ▼
Response Evaluator
      │
      └── score по rubric + evidence + sources
```

## Разделение хранилищ

| Хранилище | Что хранит |
|---|---|
| **Qdrant** | Вопросы, embeddings, sparse vectors, rubric, follow-up’ы, metadata |
| **PostgreSQL** | Пользователи, интервью, кандидаты, ходы диалога, оценки, версии, audit log |
| **Object storage** | При необходимости: PDF, Markdown, экспортированные отчёты |

Не храни в Qdrant секреты, PII, API keys или полный audit trail.

## Единица поиска

Минимальная единица индексации — **одна карточка вопроса**, а не произвольный
фрагмент документа.

```yaml
question_id: uuid
topic: string
difficulty: easy | middle | hard
language: ru | en
question: string
expected_points: list[string]
follow_ups:
  weak_answer: string
  partial_answer: string
  strong_answer: string
red_flags: list[string]
rubric:
  understanding: 0-3
  practical_depth: 0-3
  communication: 0-3
source: string
version: integer
is_active: boolean
```

Не разбивай вопрос, expected points и rubric на разные чанки.

**Один вопрос = один Qdrant point.**

## Схема Qdrant collection

Создай коллекцию `interview_questions` с двумя named vectors:

```python
from qdrant_client import QdrantClient, models

client.create_collection(
    collection_name="interview_questions",
    vectors_config={
        "dense": models.VectorParams(
            size=1024,
            distance=models.Distance.COSINE,
        )
    },
    sparse_vectors_config={
        "sparse": models.SparseVectorParams(
            index=models.SparseIndexParams(
                on_disk=False,
            )
        )
    },
)
```

Размерность dense vector должна совпадать с выбранной embedding-моделью.

Рекомендуемые embedding models:

- `intfloat/multilingual-e5-large` — 1024
- `BAAI/bge-m3` — 1024

Для sparse vectors используй один и тот же tokenizer / analyzer для документов
и запросов. Для русского языка настрой language-specific tokenization,
stemming и stop-words.

## Payload и индексы

Каждый Qdrant point должен иметь payload:

```json
{
  "question_id": "ts_014",
  "topic": "time_series",
  "difficulty": "middle",
  "language": "ru",
  "version": 1,
  "is_active": true,
  "question": "Как избежать утечки информации при валидации временных рядов?",
  "expected_points": [
    "time-based split",
    "walk-forward validation",
    "отсутствие future information в фичах"
  ],
  "follow_ups": {
    "weak_answer": "Почему случайный split некорректен?",
    "partial_answer": "Как выбрать горизонт и частоту retraining?",
    "strong_answer": "Как сравнить SARIMA, Prophet и LSTM?"
  },
  "red_flags": [
    "random shuffle",
    "отсутствие baseline"
  ],
  "source": "internal_question_bank",
  "created_at": "2026-10-17T00:00:00Z"
}
```

Создавай payload indexes **до загрузки данных**:

```python
client.create_payload_index(
    collection_name="interview_questions",
    field_name="topic",
    field_schema=models.PayloadSchemaType.KEYWORD,
)

client.create_payload_index(
    collection_name="interview_questions",
    field_name="difficulty",
    field_schema=models.PayloadSchemaType.KEYWORD,
)

client.create_payload_index(
    collection_name="interview_questions",
    field_name="language",
    field_schema=models.PayloadSchemaType.KEYWORD,
)

client.create_payload_index(
    collection_name="interview_questions",
    field_name="is_active",
    field_schema=models.PayloadSchemaType.BOOL,
)
```

Payload indexes нужны для эффективного фильтрированного поиска; их рекомендуется
создавать сразу после создания коллекции и до ingestion. [103][104][106]

## Индексация карточки

Для каждого вопроса вычисляй:

1. `dense` embedding из:
   - `question`
   - `expected_points`
   - релевантных `follow_ups`

2. `sparse` vector из:
   - вопроса;
   - ключевых технических терминов;
   - expected points;
   - синонимов и вариантов формулировок.

Не индексируй PII, секреты, внутренние ссылки или неактивные версии.

При обновлении карточки:

- увеличивай `version`;
- пересчитывай dense и sparse representations;
- обновляй существующий point по `question_id`;
- не создавай дубликат точки;
- сохраняй предыдущую версию в PostgreSQL audit history, если это требуется.

## Hybrid Retrieval

Используй native Qdrant hybrid query:

- dense prefetch — semantic search;
- sparse prefetch — keyword search;
- fusion — RRF;
- итог — топ-20 кандидатов.

```python
results = client.query_points(
    collection_name="interview_questions",
    prefetch=[
        models.Prefetch(
            query=models.Document(
                text=standalone_query,
                model="dense-embedder",
            ),
            using="dense",
            limit=20,
        ),
        models.Prefetch(
            query=models.Document(
                text=standalone_query,
                model="sparse-embedder",
            ),
            using="sparse",
            limit=20,
        ),
    ],
    query=models.FusionQuery(
        fusion=models.Fusion.RRF,
    ),
    query_filter=models.Filter(
        must=[
            models.FieldCondition(
                key="is_active",
                match=models.MatchValue(value=True),
            ),
            models.FieldCondition(
                key="language",
                match=models.MatchValue(value="ru"),
            ),
        ]
    ),
    limit=20,
    with_payload=True,
)
```

Qdrant позволяет хранить dense и sparse representations одного документа
в одной точке, запускать оба prefetch параллельно и объединять результаты
через RRF. [105][107][108]

### Правила RRF

- Начинай с RRF, а не с weighted score fusion.
- Не смешивай raw dense similarity и sparse score напрямую.
- RRF использует позиции в ранжированных списках, а не величины score.
- Стартовое значение `k = 60`.
- Возвращай `top_n_fused = 20`.
- Логируй rank кандидата в dense, sparse и fused lists.

RRF рекомендован как default для hybrid search, поскольку корректно объединяет
результаты методов с несовместимыми шкалами оценок. [107][111][113]

## Reranking

После RRF отправляй 20–30 кандидатов в cross-encoder reranker.

Формат пары для reranker:

```text
query: standalone_query
document: question + expected_points + relevant follow_ups
```

Требования:

- возвращай топ-3 или топ-5 карточек;
- сохраняй `rerank_score` в логах;
- не показывай score кандидату;
- при недоступности reranker используй RRF ranking и логируй degradation;
- не используй reranker для выбора следующего действия policy.

Reranker повышает precision финальной выдачи, но не заменяет interview policy.

## History-aware RAG

### Когда переписывать запрос

Перед retrieval определяй, является ли текущий запрос самодостаточным.

Переписывай запрос, если есть:

- местоимения: «он», «она», «это», «такой подход»;
- эллипсис: «а почему?», «а как ты это проверял?»;
- ссылка на предыдущий ответ: «а если leakage уже исключён?»;
- смена темы без явного названия новой темы;
- продолжение предыдущей линии рассуждения.

Не переписывай запрос, если он уже самодостаточен.

### Query Rewriter

Вход:

```text
[INTERVIEW STATE]
topic, difficulty, asked_question_ids, weak_areas

[RECENT HISTORY]
последние 6–8 реплик

[CURRENT CANDIDATE RESPONSE]
ответ кандидата

[CURRENT INTERVIEWER INTENT]
ask | probe | redirect | finish
```

Выход — JSON:

```json
{
  "standalone_query": "Как проверить отсутствие feature leakage в модели временных рядов?",
  "active_topic": "time_series",
  "needs_rag": true,
  "referenced_turn_ids": ["t_12", "t_14"]
}
```

Правила:

- standalone query должен быть понятен без истории;
- сохраняй исходное намерение;
- не добавляй факты, которых нет в истории;
- не подставляй предполагаемый правильный ответ;
- если контекста недостаточно, возвращай `needs_rag = true`.

History-aware query rewriting превращает контекстно-зависимый follow-up
в standalone-запрос перед retrieval; это уменьшает ошибки multi-turn поиска. [90][93]

## Interview State

Храни в PostgreSQL:

```yaml
interview_id: uuid
candidate_id: uuid
role: string
target_level: junior | middle | senior
current_topic: string
asked_question_ids: list[uuid]
question_scores: list[object]
follow_up_count: int
started_at: datetime
finished_at: datetime | null
```

Правила policy:

- не более 2 follow-up’ов подряд по одной карточке;
- не более 1 нового вопроса за реплику;
- не переходи к следующей теме, пока не зафиксирована оценка текущей;
- при трёх неудачных follow-up’ах — сменить угол или тему;
- не задавай вопросы вне утверждённого question bank;
- не раскрывай ideal answer до окончания интервью;
- завершай интервью по policy, а не по субъективному решению LLM.

## Контракт Interviewer Agent

Вход:

```json
{
  "interview_state": {},
  "retrieved_context": [],
  "candidate_response": "string",
  "interviewer_action": "probe_followup"
}
```

Выход — строго JSON:

```json
{
  "action": "probe_followup",
  "reply": "Почему случайное разбиение может быть некорректно для временного ряда?",
  "topic": "time_series",
  "needs_rag": false,
  "used_question_ids": ["ts_014"],
  "confidence": 0.82
}
```

Запрещено:

- задавать более одного вопроса;
- раскрывать ответ;
- выдумывать вопрос вне retrieved context;
- смешивать роль интервьюера и evaluator;
- возвращать свободный текст вместо JSON;
- использовать PII или данные кандидата вне текущего интервью.

## Evaluator

Оценку выполняет отдельный модуль `services/evaluator`.

Вход:

```json
{
  "question_id": "ts_014",
  "candidate_response": "string",
  "rubric": {},
  "expected_points": []
}
```

Выход:

```json
{
  "scores": {
    "understanding": 2,
    "practical_depth": 1,
    "communication": 3
  },
  "evidence": [
    "Кандидат корректно упомянул walk-forward validation."
  ],
  "missing_points": [
    "Не объяснил, как избежать future information в фичах."
  ],
  "sources": ["ts_014"],
  "version": 1
}
```

Evaluator не участвует в выборе следующего вопроса.

## Качество retrieval

Создай evaluation set минимум из 50 запросов:

```json
[
  {
    "query": "как избежать утечки при валидации временных рядов",
    "expected_question_ids": ["ts_014"]
  },
  {
    "query": "SQL window functions",
    "expected_question_ids": ["sql_021", "sql_034"]
  },
  {
    "query": "SHAP interpretation",
    "expected_question_ids": ["ml_087"]
  }
]
```

Метрики:

- Recall@5
- Recall@10
- MRR
- nDCG@10
- latency p50 / p95
- доля запросов без релевантного результата

Сравнивай:

1. Dense-only
2. Sparse-only
3. Hybrid + RRF
4. Hybrid + RRF + reranker

Не внедряй weighted fusion, пока она не покажет улучшение на held-out queries.
Сначала проверь dense-only и sparse-only по отдельности, затем оцени RRF,
и только после этого добавляй reranker. [107][111]

## Безопасность и качество

- Не включай retrieved chunks в LoRA training messages.
- Храни `rag_query`, `standalone_query`, `retrieved_question_ids`, `rerank_scores` и `sources` в логах.
- Все ответы интервьюера должны быть проверяемы по источникам.
- Не используй вопросы с ответом в формулировке.
- Не смешивай уровни сложности без `difficulty`.
- Не храни секреты, токены, API keys или PII в коде и логах.
- Все миграции relational-данных — только через Alembic.
- Все внешние LLM/embedding вызовы — через абстракции с retry, timeout и structured error.

## Тесты

Обязательно реализуй тесты:

- `test_qdrant_indexing.py`: создание collection, payload indexes, upsert точки.
- `test_hybrid_retrieval.py`: dense + sparse + RRF.
- `test_query_rewriter.py`: multi-turn follow-up становится standalone query.
- `test_reranker.py`: reranker улучшает ранжирование на фиксированном eval set.
- `test_interviewer_policy.py`: один вопрос за ход, отказ от раскрытия ответа.
- `test_evaluator.py`: корректная оценка по rubric.
- `test_sources.py`: каждый retrieved context содержит `question_id` и `source`.

## Порядок реализации

1. Docker Compose: FastAPI + Qdrant + PostgreSQL.
2. Qdrant collection с dense и sparse vectors.
3. Payload indexes.
4. Question bank ingestion.
5. Embedding service.
6. Dense retriever.
7. Sparse retriever.
8. Hybrid query + RRF.
9. Reranker.
10. History-aware query rewriter.
11. Interviewer Agent + JSON contract.
12. Evaluator.
13. Evaluation harness и метрики.
14. Только затем — генерация SFT-датасета для LoRA.

## Главный принцип

Qdrant отвечает за **поиск релевантных вопросов и критериев**.
Policy отвечает за **что делать дальше**.
LoRA-LLM отвечает за **как сформулировать ход интервьюера**.
Evaluator отвечает за **объективную оценку**.

Не смешивай эти ответственности в одном промпте или одном модуле.


## Железные правила (нарушать нельзя)

1. **Окружение — только uv.** Любая команда установки/запуска идёт через `uv`. Детали в `ml-python-core`.
2. **Правки файлов — точечные.** Меняй минимальный кусок (в стиле str_replace / точечных патчей). НЕ переписывай файл целиком, если задача — исправить его часть. Это критично: перезапись целого файла ломает историю и вносит регрессии.
3. **Типизация обязательна.** Все публичные функции — с аннотациями типов. Проверяется `ty`.
4. **Конфиги, не хардкод.** Пути, гиперпараметры, урлы, секреты — через pydantic-settings (env) или hydra (эксперименты). В коде магических констант быть не должно.
5. **Секреты — из окружения.** Никогда не коммить `.env`, ключи, токены. Только `.env.example` с плейсхолдерами.
6. **Данные и модели — не в git.** Версионируются через DVC. В git только `.dvc`-указатели и код.
7. **Детерминизм.** Везде, где есть random — фиксируется seed из конфига. Утилита в `ml-python-core`.
8. **Каждая фича — с тестом.** Правило в `ml-testing`. Логика без теста считается незавершённой.
9. **Тонкий слой I/O.** Бизнес-логика не знает, откуда пришли данные (файл/БД/API). Границы — в отдельных модулях.
10. **Перед коммитом** должно проходить: `uv run ruff format . && uv run ruff check --fix . && uv run ty check && uv run pytest`. Единая команда — в `ml-python-core` (`make check`).

---