# Production Readiness Plan for Dodo Pizza Russia

[Русская версия](./pyrus-production-plan.ru.md) | [README](../README.md) | [README на русском](../README.ru.md)

This is the plan I am following to take the table-cleaning CV project from a strong prototype to a deployment-ready system for Dodo Pizza Russia.

My goal is not just to “connect a model to Pyrus”. The real goal is to run a stable CV service on restaurant cameras, keep local control over events and retries, and then create clear waiter-facing incidents in Pyrus for the Russian operating team.

## Where The Project Stands Today

At this point, the repository already covers the main production foundations:

- the original prototype has been refactored into the `table_cleaning_cv/` package;
- runtime behavior is controlled through typed TOML configuration;
- deployments can be calibrated per camera and per table;
- business events are exported as normalized JSONL and stored in SQLite;
- failed outbound sync can be replayed;
- the Pyrus integration is real and already tested against a live account;
- the continuous worker supports reconnect, heartbeats, and rolling event emission;
- per-event screenshots are generated and attached to waiter-facing tasks.

That means the project has already moved past the “prototype only” stage. The next step is deployment preparation.

## What Is Already Production-Ready Enough

### CV runtime shape

The codebase is now structured like a service project instead of a one-file experiment. This makes it easier to test, deploy, and extend.

### Event contract

The pipeline now has a durable event boundary:

- CV detects the event;
- the event is normalized;
- the event is written locally;
- Pyrus becomes an asynchronous downstream consumer.

This is the correct architecture because Pyrus should be the workflow layer, not the real-time inference core.

### Worker model

The project already has a worker process that behaves like a live service:

- reconnect/backoff;
- heartbeat logging;
- rolling event emission;
- non-fatal outbound sync failures.

### Pyrus workflow

The project already creates Russian waiter-facing tasks with:

- event description;
- restaurant;
- table;
- event time;
- recommended action;
- status;
- screenshot.

This is important because it proves the integration works at the business workflow level, not just at the API request level.

## What Still Needs To Be Done Before Deployment

### 1. Deployment packaging

I need to package the worker as a clearly deployable unit with:

- environment-based secrets;
- startup configuration;
- predictable artifact paths;
- a simple service or supervisor model.

### 2. RTSP / live camera soak validation

So far the worker flow is validated on controlled file slices and on camera-like logic. Before calling it deployment-ready, I still need a longer live-style run that includes:

- reconnect scenarios;
- temporary network loss;
- long uptime behavior;
- log and storage growth checks.

### 3. Operational monitoring

I still need a lightweight operational layer around the worker:

- health signal;
- alertable heartbeat gap detection;
- sync backlog visibility;
- runbook-level troubleshooting notes.

### 4. Final production Pyrus form

The smoke form already works, but before deployment I want to finalize:

- the exact field set used by Dodo operations;
- status transitions and ownership;
- permissions for bot/operator roles;
- whether any manager-only fields should be hidden from waiters.

### 5. Pilot deployment checklist

Before a real rollout, I want a compact checklist for one pilot location:

- camera URI and credentials;
- calibrated ROI;
- store timezone;
- expected event thresholds;
- Pyrus access and form permissions;
- support / rollback instructions.

## Priority Order From Here

This is the order I want to follow next:

1. prepare the worker for deployment;
2. validate it on a longer live-style camera run;
3. add deployment monitoring and health handling;
4. lock the final Pyrus production form;
5. prepare the pilot rollout package.

## What “Ready For Pilot” Means For Me

I will consider this project ready for a real pilot when all of the following are true:

- the worker can run continuously without losing events;
- Pyrus outages do not break CV processing;
- failed syncs can be replayed safely;
- the Pyrus form is understandable for Russian restaurant staff;
- one calibrated restaurant camera can be deployed with a documented setup path;
- logs and health signals are good enough to support the system in practice.

## Main Principle Behind The Design

The core principle of this branch is:

```text
CV detects and stores events first.
Pyrus receives only the actionable, operator-facing layer.
```

That is the reason the system stays production-minded. It separates:

- inference;
- persistence;
- retry logic;
- human workflow.

## Immediate Next Workstream

The immediate next workstream is deployment preparation. Concretely, that means:

- cleaning up the deployment config surface;
- preparing the worker runtime for long-lived execution;
- defining the minimum operating model for a real Dodo store setup.
