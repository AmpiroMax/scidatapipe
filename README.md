# scidatapipe — нормализация + сборка SFT / GRPO-датасетов

End-to-end пайплайн, который превращает сырые экспертные сабмишны
(YAML-ы по Task 1 и review-бандлы по Task 2) в фиксированную схему,
скачивает упомянутые в них статьи, вытаскивает из них
фигуры / таблицы и на выходе даёт два обучающих корпуса (SFT и
GRPO) в виде валидированных pydantic-JSONL.

Всё крутится вокруг одного **data root** с двумя верхними папками —
`raw/` (входы) и `processed/` (выходы).

## Данные в репозитории (для тестового прогона)

В репо уже лежат минимальные входы, чтобы можно было прогнать
пайплайн сразу после клонирования:

- `data/raw/incoming_task1/gusarov_matvei_mikhailovich__9fd8433215ad - Matvey Gusarov.yaml`
  — пример сабмишна Task 1.
- `data/raw/incoming_task2/expert_validation_bundle (1) - Darina Minibaeva/`
  — пример бандла Task 2 c завершённым экспертным review.

Остальные сабмишны и всё содержимое `data/processed/` игнорируются
гитом (см. `.gitignore`): PDF / HTML / картинки качаются
автоматически, SFT и GRPO-JSONL пересобираются на каждом запуске.

## Структура пакета

```
scidatapipe/
├── README.md
├── requirements.txt
├── setup.py
├── scidatapipe/                # устанавливаемый Python-пакет
│   ├── __init__.py
│   ├── pipeline.py             # оркестратор (консоль: `scidatapipe`)
│   ├── common/
│   │   ├── utils/              # paper_ids, paths, prompts, schemas, io
│   │   └── datacls/            # pydantic: content / message / chat / sft / grpo
│   ├── normalize_task1/        # legacy YAML -> v4
│   ├── normalize_task2/        # review-бандл (+ manifest) -> gold.json + auto.json
│   ├── download_images/        # arxiv / doi / wiki / url + извлечение фигур
│   ├── build_sft/              # per-submission + merged SFT JSONL
│   └── build_grpo/             # per-bundle + merged GRPO JSONL
└── data/
    ├── raw/
    │   ├── incoming_task1/     # *.yaml экспертов Task 1
    │   └── incoming_task2/     # <bundle>/ — review-бандлы Task 2
    └── processed/
        ├── normalized_task1/
        │   └── <submission_id>/
        │       ├── <submission_id>.yaml     # замороженный v4
        │       ├── sft.jsonl                # per-submission SFT
        │       └── data/
        │           ├── pdfs/<paper_slug>.pdf
        │           ├── html/<paper_slug>.html          # DOI/wiki fallback
        │           ├── images/
        │           │   ├── <paper_slug>/fig1.png
        │           │   ├── <paper_slug>/fig1.caption.txt
        │           │   ├── <paper_slug>/tab2.png
        │           │   ├── <paper_slug>/p5_emb1.png    # сырые embedded
        │           │   └── index.json                   # локальный lookup
        │           └── cache/downloads.json             # статусы скачивания
        ├── normalized_task2/
        │   └── <submission_id>/
        │       ├── gold.json
        │       ├── auto.json
        │       ├── sft.jsonl                # per-bundle gold-реконструкция
        │       ├── grpo.jsonl               # per-bundle auto-review (с verdict'ами)
        │       └── data/…
        ├── sft.jsonl                         # merged по всем сабмишнам
        └── grpo.jsonl                        # merged по всем бандлам
```

Картинки намеренно дублируются по сабмишнам — если одну статью
упомянули два эксперта, PDF скачается в обе их папки. Диск дешёвый,
зато каждая папка сабмишна самодостаточна.

## Установка

Из корня репы:

```bash
cd scidatapipe
pip install -e .
```

В окружение попадают такие консольные команды:

| команда                          | модуль                                     |
|----------------------------------|--------------------------------------------|
| `scidatapipe`                    | `scidatapipe.pipeline`                     |
| `scidatapipe-normalize-task1`    | `scidatapipe.normalize_task1.normalizer`   |
| `scidatapipe-normalize-task2`    | `scidatapipe.normalize_task2.normalizer`   |
| `scidatapipe-extract-images`     | `scidatapipe.download_images.extractor`    |
| `scidatapipe-build-sft`          | `scidatapipe.build_sft.builder`            |
| `scidatapipe-build-grpo`         | `scidatapipe.build_grpo.builder`           |

## Полный прогон

```bash
# из корня scidatapipe/
scidatapipe --data-root data
```

На тех самых двух примерных сабмишнах, которые лежат в репе, прогон
проходит меньше минуты: нормализует оба задания, скачивает все
упомянутые статьи (арxiv + DOI + wiki + raw URL), вытаскивает фигуры
и пишет merged `data/processed/sft.jsonl` + `grpo.jsonl`.

Полезные флаги:

- `--unpaywall-email you@example.com` — включает Unpaywall для DOI
  (переменная окружения `UNPAYWALL_EMAIL` тоже подхватывается). Без
  неё DOI-стратегия деградирует до Semantic Scholar + landing-page.
- `--skip-download` — использовать только уже скачанные PDF/HTML (без
  сети).
- `--force` — пересобирать сабмишны, даже если их нормализованная
  папка уже существует (см. «Инкрементальные запуски» ниже).
- `--no-normalize` / `--no-images` / `--no-sft` / `--no-grpo` —
  пропустить отдельные стадии при итерациях.

## Инкрементальные запуски

Пайплайн идемпотентен по сабмишну. Без `--force`:

- `normalize_task1` пропускает YAML, если
  `processed/normalized_task1/<submission_id>/<submission_id>.yaml`
  уже есть.
- `normalize_task2` пропускает бандл, если оба файла
  `processed/normalized_task2/<submission_id>/{gold,auto}.json`
  уже на диске.
- `extract-images` пропускает сабмишн, если у него уже есть
  `data/cache/downloads.json` **и** `data/images/index.json` (значит
  скачивание + извлечение отработали раньше).
- `build-sft` / `build-grpo` всегда гоняются заново — они дешёвые и
  должны обновить per-submission + merged JSONL-ы, как только
  появляется новый сабмишн.

То есть после того как в `data/raw/incoming_task1/` или
`data/raw/incoming_task2/` падает новый файл эксперта, простой
`scidatapipe --data-root data` обработает только его. Флаг `--force`
— чтобы пересобрать всё с нуля.

## Запуск отдельных стадий

```bash
scidatapipe-normalize-task1 data/raw/incoming_task1 data/processed/normalized_task1
scidatapipe-normalize-task2 data/raw/incoming_task2 data/processed/normalized_task2
scidatapipe-extract-images \
    data/processed/normalized_task1 data/processed/normalized_task2 \
    --unpaywall-email you@example.com
scidatapipe-build-sft \
    data/processed/normalized_task1 data/processed/normalized_task2 \
    data/processed/sft.jsonl
scidatapipe-build-grpo \
    data/processed/normalized_task2 data/processed/grpo.jsonl
```

## Стратегии скачивания статей

| Тип    | Primary                           | Fallback                                           |
|--------|-----------------------------------|----------------------------------------------------|
| arxiv  | `arxiv.org/pdf/<id>.pdf`          | —                                                  |
| doi    | Unpaywall OA URL                  | Semantic Scholar OA URL → DOI landing (HTML dump)  |
| wiki   | Wikipedia REST `page/pdf/<slug>`  | Wikipedia REST `page/html/<slug>`                  |
| url    | Прямой GET (PDF или HTML)         | —                                                  |

Каждая статья ложится в `<submission>/data/pdfs/<paper_slug>.pdf` или
`<submission>/data/html/<paper_slug>.html`. В папке на каждую статью
(`<submission>/data/images/<paper_slug>/`) лежат извлечённые фигуры
(`figN.png`), таблицы (`tabN.png`), сырые embedded-картинки
(`p<page>_emb<idx>.png`) и рядом с каждым кропом — `figN.caption.txt`.

`<submission>/data/images/index.json` — локальный lookup, по нему
`build_sft` и `build_grpo` вставляют ImageContent-блоки в
user-сообщения.

## Source-of-truth для Task 2 (manifest-first)

Если в бандле лежит `task2_notebook_manifest.json` (новый формат из
ноутбука), он берётся как источник истины и декларирует, где лежат:

| поле манифеста       | смысл                                                 |
|----------------------|-------------------------------------------------------|
| `gold_graph`         | `reference_graph.json` → `triplets` — gold-ассершн    |
| `auto_graph_json`    | `automatic_graph/temporal_kg.json` — auto-граф        |
| `review_state_latest`| последний сейв экспертной валидации (verdict + даты)  |

Для старых бандлов без манифеста продолжает работать fallback по
`edge_reviews.json` / `review_templates/graph_review_prefill.json`.

## Pydantic data-классы

Все обучающие семплы сначала собираются как pydantic-модели из
`scidatapipe.common.datacls`:

- `content.py` — `TextContent`, `ImageContent` (оба с `trainable` +
  произвольным `meta`).
- `message.py` — `SystemMessage`, `UserMessage`, `AssistantMessage`;
  у каждого `content: list[TextContent | ImageContent]`.
- `chat.py` — `Chat` (упорядоченный список сообщений).
- `sft.py` — `SFTSample` c `chat: Chat` и `metadata: SFTMetadata`.
- `grpo.py` — `GRPOSample` c `prompt_chat: Chat`, строковыми
  reference_*_json, `expected_verdict` и `metadata: GRPOMetadata`.

Картинки прикрепляются **внутри user-сообщения** как
`ImageContent`-блок, отдельного top-level `image` поля нет — одно
поле меньше, которое надо синхронизировать с диалогом.

## Схемы

- Task 1 (trajectory) заморожен на **v4**: расширение v3 с явными
  `start_date` / `end_date` на каждом шаге. Legacy `valid_from`,
  `valid_to`, `time_interval`, `corrected_*` нормалайзер съедает и
  выкидывает из итогового YAML.
- Task 2 (assertion bundle) — JSON-схема с `submission_id`,
  `reviewer_id` и массивом `assertions` в том же `start_date` /
  `end_date` контракте.

Обе схемы лежат в `scidatapipe.common.utils.schemas` и
валидируются на этапе нормализации.
