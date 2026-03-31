# Table Cleaning CV для Dodo Pizza Russia

[English Version](./README.md) | [Production Plan](./docs/pyrus-production-plan.md) | [План Production Readiness](./docs/pyrus-production-plan.ru.md)

Этот репозиторий — мой production-oriented CV проект для Dodo Pizza Russia. Задача проекта простая: понимать, когда столик освободился, когда к нему снова подошёл гость, и отправлять понятное waiter-facing событие в Pyrus на русском языке.

Я начинал с одноразового прототипа на одном видео, но ветка `codex/pyrus-production-readiness` уже не выглядит как demo script. Сейчас это структурированный runtime с локальным event store, continuous worker для камер и реальной интеграцией с Pyrus, которая создаёт русскоязычные waiter-задачи со скриншотами.

## Что Уже Сделано

### 1. Прототип переведён в нормальную структуру проекта

Монолитный скрипт разложен в пакет `table_cleaning_cv/`. Сейчас проект разбит на отдельные части:

- runtime config;
- ROI и camera calibration;
- detection / state tracking;
- analytics и event contracts;
- storage и replay;
- интеграция с Pyrus;
- continuous stream processing.

Это уже не “один скрипт на удачу”, а кодовая база, которую можно дальше готовить к деплою.

### 2. Добавлен typed config и per-camera calibration

Проект теперь работает через TOML-конфиги с deployment-level настройками:

- ресторан;
- камера;
- столик;
- ROI;
- time zone;
- настройки Pyrus.

Это значит, что один и тот же runtime можно использовать для разных точек и разных камер, не переписывая код под каждую установку.

### 3. Введён production event contract и локальная персистентность

Каждое business event теперь сохраняется как нормализованное событие до отправки наружу:

- `artifacts/events.normalized.jsonl`
- `artifacts/event_store.sqlite`

Это даёт:

- durable storage;
- replay упавших sync;
- idempotent обработку событий;
- чистую границу между CV пайплайном и workflow-интеграцией.

### 4. Интеграция с Pyrus уже рабочая

В проекте есть полноценный Pyrus adapter:

- authentication;
- upload файлов;
- создание задач;
- field mapping;
- replay;
- русскоязычный waiter-facing mapping.

Текущий smoke-конфиг лежит в [configs/pyrus_smoke.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/pyrus_smoke.toml). Он уже замаплен на русскую форму Pyrus с полями:

- `Что произошло`
- `Ресторан`
- `Столик`
- `Время события`
- `Что сделать`
- `статус`
- `скриншот`

### 5. Добавлен continuous worker для камер

В проекте есть long-running worker [stream_worker.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/stream_worker.py), который:

- переподключается к источнику с exponential backoff;
- пишет heartbeat в JSONL и SQLite;
- эмитит события rolling-режимом, не дожидаясь конца файла или сессии;
- умеет отправлять подходящие события в Pyrus сразу;
- не падает, если Pyrus временно недоступен.

Это важный production шаг: при ошибке Pyrus worker продолжает обрабатывать камеру, а само событие остаётся локально и может быть догружено через replay.

### 6. Добавлены отдельные screenshot на каждое событие

Теперь проект сохраняет не только общий debug frame, а отдельный screenshot для каждого business event. Этот screenshot прикрепляется к нормализованному событию и затем уходит в file field формы Pyrus.

Для оператора это намного лучше: waiter видит именно момент события, а не случайный “проблемный кадр”.

## Что Уже Провалидировано

Самый показательный короткий сценарий сейчас — это отрезок `6:30-7:30` из `video_2.mp4` с ROI:

- `x=291`
- `y=292`
- `w=929`
- `h=788`

На этом отрезке система детектирует:

- `table_empty` в `00:06:50.667`
- `approach_after_empty` в `00:06:52.667`

Задержка составляет `2.0s`. Это хороший demo case, потому что он показывает не просто детекцию человека, а именно бизнес-логику вокруг готовности столика.

Самое важное: continuous worker уже был проверен с реальным Pyrus аккаунтом и реальной русской waiter-facing формой. Последний worker smoke run создал реальную задачу в Pyrus и положил туда event-specific screenshot, а не общий debug frame.

## Текущая Архитектура

```text
camera / video
    -> ROI-calibrated CV pipeline
    -> normalized business events
    -> local JSONL + SQLite event store
    -> optional live Pyrus sync
    -> waiter-facing task in Russian
```

Для production это правильная форма: Pyrus используется как workflow layer, а не как real-time source of truth для CV.

## Структура Репозитория

- [main.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/main.py) — совместимый entrypoint
- [table_cleaning_cv/app.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/app.py) — batch runtime
- [table_cleaning_cv/stream_worker.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/stream_worker.py) — continuous worker
- [table_cleaning_cv/integrations/pyrus](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/integrations/pyrus) — клиент и mapping для Pyrus
- [table_cleaning_cv/storage.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/storage.py) — SQLite persistence и replay support
- [configs/dodo_demo.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/dodo_demo.toml) — demo deployment config
- [configs/pyrus_smoke.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/pyrus_smoke.toml) — waiter-form Pyrus smoke config
- [tests](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/tests) — unit и integration tests

## Как Запускать

### 1. Установка зависимостей

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Короткая офлайн-валидация

```powershell
.\.venv\Scripts\python.exe main.py --video videos/video_2.mp4 --config configs/dodo_demo.toml --deployment-id dodo-demo-video-2 --start-sec 390 --max-frames 900
```

### 3. Проверка continuous worker на том же отрезке

```powershell
.\.venv\Scripts\python.exe -m table_cleaning_cv.stream_worker --video videos/video_2.mp4 --config configs/pyrus_smoke.toml --deployment-id dodo-pyrus-smoke-video-2 --start-sec 390 --max-frames 900 --heartbeat-sec 15
```

### 4. Replay неуспешно синхронизированных событий

```powershell
.\.venv\Scripts\python.exe -m table_cleaning_cv.replay_pyrus --config configs/pyrus_smoke.toml --event-db artifacts/stream_event_store.sqlite
```

Pyrus credentials в репозиторий не кладутся. Они должны приходить через environment variables, указанные в TOML-конфиге.

## Что Можно Считать Уже Готовым

На текущем этапе в репозитории уже есть:

- `34` passing tests;
- проверенные event transitions на коротких видео-сегментах;
- проверенный worker flow на file-backed validation run;
- проверенный live-style sync в Pyrus;
- проверенная загрузка screenshot в поле `скриншот`.

## Что Дальше До Деплоя

Следующий этап для меня — уже не исследование, а deployment preparation.

Приоритет такой:

1. упаковать worker для деплоя с environment-based конфигом;
2. провести более длинный RTSP / live-camera soak test с reconnect сценариями;
3. добавить service-level monitoring и health/supervisor слой;
4. финализировать production Pyrus form и права доступа;
5. подготовить pilot rollout для одной реальной точки.

## Почему Этот Репозиторий Важен

Для меня этот проект показывает не только детекцию, но и умение перевести CV prototype в production-minded систему с:

- понятным event contract;
- безопасной локальной персистентностью;
- устойчивой интеграцией с бизнес workflow;
- русским operator UX;
- понятным следующим шагом до реального deployment.
