# План Production Readiness для Dodo Pizza Russia

[English Version](./pyrus-production-plan.md) | [README](../README.md) | [README на русском](../README.ru.md)

Это план, по которому я довожу проект table-cleaning CV от сильного прототипа до deployment-ready системы для Dodo Pizza Russia.

Для меня цель проекта не в том, чтобы просто “подключить модель к Pyrus”. Реальная цель — запустить устойчивый CV сервис на ресторанных камерах, сохранить локальный контроль над событиями и retry-логикой, а уже потом создавать понятные waiter-facing инциденты в Pyrus для российской операционной команды.

## Где Проект Находится Сейчас

На текущем этапе в репозитории уже есть основные production-фундаменты:

- исходный прототип вынесен в пакет `table_cleaning_cv/`;
- runtime управляется через typed TOML config;
- deployment можно калибровать на уровне камеры и столика;
- business events экспортируются в normalized JSONL и пишутся в SQLite;
- неуспешный outbound sync можно воспроизвести через replay;
- интеграция с Pyrus реальная и уже проверена на live account;
- continuous worker умеет reconnect, heartbeat и rolling event emission;
- для waiter-facing задач создаются отдельные screenshot по каждому событию.

То есть проект уже прошёл стадию “только прототип”. Следующий шаг — именно подготовка к деплою.

## Что Уже Можно Считать Достаточно Production-Oriented

### Форма CV runtime

Кодовая база теперь устроена как service project, а не как одноразовый эксперимент в одном файле. Это уже удобно тестировать, развивать и готовить к deployment.

### Event contract

У пайплайна появилась нормальная durable граница:

- CV детектирует событие;
- событие нормализуется;
- событие сохраняется локально;
- Pyrus становится асинхронным downstream consumer.

Это правильная архитектура, потому что Pyrus должен быть workflow layer, а не real-time inference core.

### Worker model

В проекте уже есть worker-процесс, который ведёт себя как live service:

- reconnect/backoff;
- heartbeat logging;
- rolling event emission;
- нефатальные ошибки outbound sync.

### Pyrus workflow

Проект уже создаёт русскоязычные waiter-facing задачи с полями:

- описание события;
- ресторан;
- столик;
- время события;
- рекомендованное действие;
- статус;
- screenshot.

Это важно, потому что интеграция проверена не только на уровне API-запросов, а уже на уровне понятного business workflow.

## Что Ещё Нужно Сделать До Деплоя

### 1. Упаковка для deployment

Мне нужно довести worker до понятной deployable единицы с:

- environment-based секретами;
- startup configuration;
- предсказуемыми artifact paths;
- простым service / supervisor слоем.

### 2. RTSP / live camera soak validation

Сейчас worker уже провалидирован на контролируемых file slices и camera-like сценариях. Но до статуса deployment-ready мне всё ещё нужен более длинный live-style прогон, где будут:

- reconnect сценарии;
- временная потеря сети;
- длительная непрерывная работа;
- проверка роста логов и хранилища.

### 3. Операционный monitoring

Нужен лёгкий operational слой вокруг worker-а:

- health signal;
- детекция пропавших heartbeat;
- видимость backlog по sync;
- короткие runbook-level инструкции.

### 4. Финальная production форма в Pyrus

Smoke-форма уже работает, но до деплоя я хочу зафиксировать:

- финальный набор полей для Dodo operations;
- transitions по статусам;
- права для bot/operator ролей;
- какие поля должны быть waiter-facing, а какие manager-only.

### 5. Pilot deployment checklist

Перед реальным rollout мне нужен компактный checklist для одной пилотной точки:

- camera URI и credentials;
- откалиброванный ROI;
- timezone точки;
- ожидаемые event thresholds;
- доступы к Pyrus и права на форму;
- support / rollback инструкции.

## Приоритет Следующих Шагов

Дальше я хочу идти в таком порядке:

1. подготовить worker к deployment;
2. прогнать более длинную live-style проверку;
3. добавить monitoring и health handling;
4. зафиксировать финальную production форму Pyrus;
5. подготовить pilot rollout package.

## Что Для Меня Значит “Ready For Pilot”

Я буду считать проект готовым к реальному пилоту, когда одновременно выполнены все условия:

- worker умеет работать непрерывно и не теряет события;
- проблемы Pyrus не ломают CV processing;
- неуспешные sync можно безопасно догнать;
- форма Pyrus понятна для российских сотрудников ресторана;
- одну реальную камеру можно подключить по документированному setup path;
- логи и health signals позволяют реально сопровождать систему.

## Главный Принцип Текущей Архитектуры

Основной принцип этой ветки:

```text
CV сначала детектирует и сохраняет события.
Pyrus получает только actionable и operator-facing слой.
```

Именно это делает систему production-minded. Так я разделяю:

- inference;
- persistence;
- retry logic;
- human workflow.

## Ближайший Следующий Этап

Ближайший следующий этап — это deployment preparation. То есть:

- почистить и зафиксировать deployment config surface;
- подготовить worker runtime к long-lived execution;
- определить минимальную operating model для реальной точки Dodo.
