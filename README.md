# RAG-бот по базе знаний компании

MVP на FastAPI, Qdrant, BGE-M3 и OpenAI-совместимом LLM API. Отвечает только по проиндексированным документам, показывает источники и отклоняет вопросы с недостаточным контекстом. Включает веб-чат с SSE, Telegram-бота, ролевые фильтры, инкрементальную индексацию, feedback и eval.

## Быстрый старт: 5 шагов

1. Создайте локальную конфигурацию:
   ```bash
   cp .env.example .env
   ```
2. В `.env` заполните `LLM_API_KEY`, `LLM_MODEL`, при необходимости `LLM_BASE_URL`. Замените `INGEST_API_KEY`. Для Telegram задайте `TELEGRAM_ENABLED=true` и `TELEGRAM_BOT_TOKEN`.
3. Запустите Qdrant и приложение:
   ```bash
   docker-compose up --build
   ```
   При старте документы из `data/docs/` автоматически индексируются. Первая загрузка BGE-M3 требует интернет и несколько минут.
4. Откройте `http://localhost:8000` и задайте, например: «Сколько дней длится основной отпуск?» или задайте вопрос боту в Telegram.
5. Проверьте метрики:
   ```bash
   docker-compose exec app python eval.py --retrieval-only
   # Полная генерация + LLM-as-judge (расходует токены):
   docker-compose exec app python eval.py
   ```

Для повторного запуска после изменения документов перезапустите контейнер или выполните `docker-compose exec app python scripts/ingest.py`.

## Структура

```text
app/
  api/            Pydantic-схемы HTTP API
  bots/           aiogram 3 Telegram-бот
  config/         Настройки из .env
  core/           Доменные модели и общий RAG pipeline
  db/             SQLite, SQLAlchemy, история и telemetry
  generation/     OpenAI-совместимый клиент, промпты и источники
  ingestion/      Парсеры, структурный чанкер, инкрементальная загрузка
  retrieval/      Dense Qdrant + BM25 + RRF, опциональный реранкер
prompts/          Системный, rewrite и judge промпты на русском
data/docs/        Индексируемые документы и access.json
eval/             35 вопросов, 7 (20%) без ответа
tests/            32 unit- и локальных интеграционных теста
web/index.html    Одностраничный SSE-чат
scripts/ingest.py CLI индексации
```

## Добавление и обновление документов

Поддерживаются PDF, DOCX, TXT, MD, HTML. Положите файл в `data/docs/` и выполните:

```bash
docker-compose exec app python scripts/ingest.py
```

CLI без аргументов индексирует всю папку и удаляет чанки исчезнувших файлов. Можно указать один файл или папку: `python scripts/ingest.py data/docs/policy.md --keep-missing`. SHA-256 позволяет пропускать неизменённые документы. Версией служат первые 12 символов хэша содержимого.

Через HTTP (путь находится внутри `DOCS_DIR`; абсолютный путь тоже должен указывать внутрь неё):

```bash
curl -X POST http://localhost:8000/ingest \
  -H 'Content-Type: application/json' -H "X-Ingest-Key: $INGEST_API_KEY" \
  -d '{"path":"/workspace/data/docs","remove_missing":true}'
```

### Роли и теги

Настройки задаются относительными путями в `data/docs/access.json`:

```json
{
  "documents": {
    "*": {"roles": ["all"], "tags": ["public-internal"]},
    "security/incidents.md": {"roles": ["security"], "tags": ["incident"]}
  }
}
```

`all` доступен всем; доверенный пользователь с ролью `admin` видит документы с любыми ACL. `admin` нельзя назначать как тег документа — это суперпользовательская роль, а не группа доступа. Доступ проверяется в Qdrant и BM25 до слияния результатов. Выполните обычную переиндексацию после изменения `access.json`: изменённые роли и теги обнаруживаются даже при неизменном содержимом файла.

## Конфигурация

Все настройки берутся из `.env`; пример — `.env.example`. Важные группы:

| Переменные | Назначение / значение по умолчанию |
| --- | --- |
| `LLM_API_KEY`, `LLM_BASE_URL`, `LLM_MODEL` | Провайдер и модель генерации, имя модели не зашито |
| `EMBEDDING_MODEL`, `EMBEDDING_DEVICE` | `BAAI/bge-m3`, `cpu` |
| `CHUNK_MIN_TOKENS`, `CHUNK_MAX_TOKENS`, `CHUNK_OVERLAP_RATIO` | 400 / 700 / 0.12 |
| `RETRIEVAL_CANDIDATE_K`, `RETRIEVAL_TOP_N`, `RRF_K` | 25 кандидатов / 6 в контекст / 60 |
| `RELEVANCE_THRESHOLD`, `SPARSE_RELEVANCE_THRESHOLD` | Dense cosine 0.60, BM25 2.0; ниже обоих — отказ без генерации |
| `RERANKER_ENABLED`, `RERANKER_THRESHOLD` | `false`; при включении BGE reranker и его sigmoid-порог |
| `HISTORY_MESSAGES` | Последние 6 сообщений для rewrite |
| `RATE_LIMIT_REQUESTS`, `RATE_LIMIT_WINDOW_SECONDS` | 20 запросов за 60 секунд на пользователя |
| `RESPONSIBLE_CONTACT` | Контакт в корректном отказе |
| `AUTO_INGEST` | Автоматическая индексация при старте (`true` в Compose) |
| `TELEGRAM_ENABLED`, `TELEGRAM_BOT_TOKEN` | Polling Telegram в том же контейнере |
| `WEB_DEMO_ROLES` | Разрешённые роли demo-веба, по умолчанию `employee` |
| `WEB_DEMO_USER_ID` | Единый владелец demo-запросов и feedback, по умолчанию `web-demo` |

Пороги нужно проверять на собственном eval-наборе. Отказ по порогу всегда обходит генерацию; пустая база и отсутствие доступных чанков также отклоняются без LLM. Если LLM сообщает об отсутствии данных или выдаёт фактический ответ без корректных цитат, pipeline нормализует отказ и убирает источники. Одиночный уточняющий вопрос без фактов допускается без цитат. При смене embedding-модели используйте новый `QDRANT_COLLECTION` или удалите старую коллекцию: размерности векторов должны совпадать. Секреты хранятся только в `.env`, который исключён из Docker context. Если OpenAI-совместимый провайдер не поддерживает `stream_options`, установите `LLM_STREAM_INCLUDE_USAGE=false`.

## API

- `POST /ask` — вопрос, `session_id`, необязательные `roles` и `doc_types`; `user_id` игнорируется сервером.
- `POST /ask/stream` — те же данные, SSE-события `meta`, `token`, `replace`, `done`.
- `POST /feedback?query_id=...` — `{"user_id":"...","value":1}` или `-1`.
- `POST /ingest` — загрузка пути на сервере; требуется `X-Ingest-Key`.
- `GET /stats` — запросы, доля отказов и 👎, частые неотвеченные вопросы.
- `GET /health` — проверка процесса и доступности коллекции Qdrant; `/docs` — OpenAPI.

Пример:

```bash
curl http://localhost:8000/ask -H 'Content-Type: application/json' -d \
  '{"question":"Какой срок авансового отчёта?","session_id":"demo","user_id":"u1","roles":["employee"]}'
```

Веб-интерфейс — демонстрационный: полноценной аутентификации у него нет. Все его запросы принадлежат серверному `WEB_DEMO_USER_ID`; история фильтруется по пользователю и сессии. Роли ограничены серверным `WEB_DEMO_ROLES` (по умолчанию только `employee`), запрос `admin` или другой неразрешённой роли получает 403. Для production нужна OIDC/SSO-аутентификация и назначение пользователей и ролей на доверенном backend, а не из браузера.

## Оценка качества и тесты

```bash
# Внутри контейнера
python eval.py --ingest --retrieval-only  # Recall@5, MRR, отказы по порогу
python eval.py --ingest                  # + faithfulness/relevance/refusal LLM-as-judge
python eval.py --no-judge                # + генерация без расхода токенов на judge

# Локально в Python 3.11+
python -m venv .venv && .venv/bin/pip install -r requirements-dev.txt
.venv/bin/pytest                         # 32 теста
.venv/bin/ruff check app tests eval.py scripts
.venv/bin/mypy app --ignore-missing-imports --no-error-summary
```

`eval/questions.json` содержит 35 вопросов: 28 с эталонными ответами и 7 без ответа. `eval/results.json` сохраняет найденные документы, ответы и значения judge. Recall@5 требует наличия **всех** ожидаемых документов среди первых пяти уникальных файлов в кандидатной выдаче; MRR считается по первому ожидаемому документу. `--retrieval-only` не обращается к LLM. Полный запуск требует `LLM_API_KEY`; faithfulness и answer relevance вычисляются LLM-as-judge, correct refusal — детерминированно и через judge.

## Ограничения MVP

- Нет полноценной аутентификации SSO/OIDC и привязки пользователей к ролям; demo-веб ограничивает запрошенные роли через `WEB_DEMO_ROLES`, Telegram выдаёт всем роль `employee`.
- При массовом обновлении ACL нужна переиндексация; детализированный аудит доступа не входит в MVP.
- SQLite и in-memory BM25 подходят для небольшой базы; при большом числе чанков нужен внешний полнотекстовый поиск.
- PDF обрабатывается как текст; сканы без текстового слоя и сложные таблицы PDF требуют OCR/специализированного layout parser.
- Ответ и уточняющие вопросы зависят от LLM. Проверка цитат ограничивает номера источников, но не является доказательством смысловой полноты.
- SSE не восстанавливает поток после разрыва; Telegram отвечает без стриминга и ограничивает длинный ответ.
- Rate limit и история рассчитаны на один экземпляр приложения, хотя данные хранятся в SQLite.

## План развития

1. OIDC/SSO, мультитенантность, серверные группы и аудит доступа.
2. OCR для сканов, распознавание layout/таблиц, визуальная проверка PDF.
3. Внешний BM25, горизонтальное масштабирование ingestion и фоновые очереди.
4. Кэширование embeddings/частых запросов, семантический кэш с учётом версий и ACL.
5. Метрики Prometheus, трассировка OpenTelemetry, alerting и dashboards качества.
6. Расширенные eval-наборы по ролям и языкам, регрессии в CI, A/B-тесты промптов и моделей.
