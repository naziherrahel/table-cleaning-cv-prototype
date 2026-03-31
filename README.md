# Table Cleaning CV for Dodo Pizza Russia

[Русская версия](./README.ru.md) | [Production Plan](./docs/pyrus-production-plan.md) | [План Production Readiness](./docs/pyrus-production-plan.ru.md)

This repository is my computer vision project for Dodo Pizza Russia, built with production deployment in mind. The goal is simple: detect when a table becomes free, detect when a guest comes back to that table, and route the right incident into Pyrus in a form that is understandable for restaurant staff in Russia.

I started from a single-video prototype, but the project is no longer just a demo script. It already includes a structured runtime, a durable event store, a continuous stream worker, and a real Pyrus integration that creates Russian-language tasks with screenshots.

## What The System Does

- monitors one calibrated table area per camera;
- detects `table_empty`, `table_occupied`, and `approach_after_empty`;
- stores normalized business events locally before any external sync;
- creates Russian-language Pyrus tasks for restaurant staff;
- supports both offline video validation and long-running camera-style processing.

## What Is Already Done

### 1. CV prototype -> production-shaped package

The original monolithic script has been split into the `table_cleaning_cv/` package. The current project now has separate modules for:

- runtime config;
- ROI and calibration;
- detection / state tracking;
- analytics and event contracts;
- storage and replay;
- Pyrus integration;
- continuous stream processing.

### 2. Typed config and per-camera calibration

The project now uses TOML configuration with deployment-level settings for:

- restaurant metadata;
- camera id;
- table id;
- ROI;
- time zone;
- Pyrus settings.

That means the same codebase can be reused for multiple stores or multiple cameras without hardcoding values inside the pipeline.

### 3. Production event contract and local persistence

Each business event is now exported as normalized JSONL and persisted in SQLite before sync:

- `artifacts/events.normalized.jsonl`
- `artifacts/event_store.sqlite`

This gives me:

- durable storage;
- replay of failed syncs;
- idempotent event handling;
- a clean boundary between CV inference and workflow integration.

### 4. Pyrus integration is real, not mocked

The repo now includes a working Pyrus adapter with:

- authentication;
- file upload;
- task creation;
- field mapping;
- replay support;
- Russian-language field mapping for the operational form.

The current smoke configuration is in [configs/pyrus_smoke.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/pyrus_smoke.toml), and it is mapped to a Russian Pyrus form with these fields:

- `Что произошло`
- `Ресторан`
- `Столик`
- `Время события`
- `Что сделать`
- `статус`
- `скриншот`

### 5. Continuous worker for real camera sessions

The project now has a long-running worker in [stream_worker.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/stream_worker.py) that:

- reconnects with exponential backoff;
- writes heartbeats to JSONL and SQLite;
- emits events continuously instead of waiting for the source to finish;
- syncs qualifying events to Pyrus live;
- keeps running even if Pyrus temporarily fails.

That last point is important: Pyrus sync failures are now non-fatal. The worker keeps processing frames, the event remains stored locally, and replay can send it later.

### 6. Per-event screenshots for waiter tasks

The project now creates a dedicated screenshot for each business event instead of reusing only a generic debug frame. Those screenshots are attached to the normalized event and then sent into the Pyrus file field.

This is a much better operator experience because staff can see the exact event moment, not just a random debug frame.

## Validated Scenario

The strongest validation slice so far is the `6:30-7:30` segment of `video_2.mp4` with ROI:

- `x=291`
- `y=292`
- `w=929`
- `h=788`

In that slice, the system detects:

- `table_empty` at `00:06:50.667`
- `approach_after_empty` at `00:06:52.667`

The measured delay is `2.0s`, which is recorded in [artifacts/delays.csv](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/artifacts/delays.csv) for the canonical tracked demo and in the short validation runs for production checks.

Most importantly, the live worker path has already been validated against a real Pyrus account and a real Russian operational form. The latest worker-based smoke run created a real Pyrus task with the event-specific screenshot attached.

## Current Architecture

```text
camera / video
    -> ROI-calibrated CV pipeline
    -> normalized business events
    -> local JSONL + SQLite event store
    -> optional live Pyrus sync
    -> Russian-language task in Pyrus
```

This is the right production shape for the project because Pyrus is being used as the workflow layer, not as the real-time source of truth for CV inference.

## Repository Structure

- [main.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/main.py) — compatibility entrypoint
- [table_cleaning_cv/app.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/app.py) — batch runtime
- [table_cleaning_cv/stream_worker.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/stream_worker.py) — continuous worker
- [table_cleaning_cv/integrations/pyrus](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/integrations/pyrus) — Pyrus client, mapping, and sync service
- [table_cleaning_cv/storage.py](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/table_cleaning_cv/storage.py) — SQLite persistence and replay support
- [configs/dodo_demo.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/dodo_demo.toml) — demo deployment config
- [configs/pyrus_smoke.toml](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/configs/pyrus_smoke.toml) — smoke config for the Russian Pyrus form
- [tests](C:/Users/Администратор/Desktop/dodo/table-cleaning-cv-prototype/tests) — unit and integration tests

## How To Run

### 1. Install dependencies

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 2. Offline validation on a short slice

```powershell
.\.venv\Scripts\python.exe main.py --video videos/video_2.mp4 --config configs/dodo_demo.toml --deployment-id dodo-demo-video-2 --start-sec 390 --max-frames 900
```

### 3. Continuous worker validation on the same slice

```powershell
.\.venv\Scripts\python.exe -m table_cleaning_cv.stream_worker --video videos/video_2.mp4 --config configs/pyrus_smoke.toml --deployment-id dodo-pyrus-smoke-video-2 --start-sec 390 --max-frames 900 --heartbeat-sec 15
```

### 4. Replay unsynced events

```powershell
.\.venv\Scripts\python.exe -m table_cleaning_cv.replay_pyrus --config configs/pyrus_smoke.toml --event-db artifacts/stream_event_store.sqlite
```

For local or CI safety, Pyrus credentials are not stored in the repo. They should be provided through environment variables referenced by the TOML config.

## Verified Quality Bar

At the current stage, the repo already has:

- `34` passing automated tests;
- validated event generation on known video segments;
- validated live-style worker execution on a short file slice;
- validated Pyrus form sync with Russian operator-facing fields;
- validated file upload into the `скриншот` field.

## What Is Next Before Deployment

The next workstream is not “research” anymore. It is deployment preparation.

My priority order from here is:

1. package the worker for deployment with environment-based configuration;
2. run a longer RTSP / live-camera soak test with reconnect scenarios;
3. add service-level monitoring and a simple health endpoint or supervisor model;
4. finalize the production Pyrus form and permissions model;
5. prepare pilot rollout instructions for one real restaurant setup.

## Why This Matters

This project is meant to show more than detection quality. It shows that I can take a CV prototype and move it toward a production system with:

- clear contracts;
- operational safety;
- real business workflow integration;
- Russian operator UX;
- deployment readiness as the next concrete step.
