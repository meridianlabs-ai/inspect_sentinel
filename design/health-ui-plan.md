# Implementation plan: the health UI

How [health-ui.md](health-ui.md) became code. Proposed 2026-12-20; built and merged by 2026-12-22. This document is kept as a record of the plan and of where the build departed from it.

The plan had three stages: a barebones app in ts-mono, that app shipped and served by the sentinel server, and then the real pages, one section at a time. Each pull request could be reviewed on its own and left `main` passing in both repositories.

Detailed design was deferred to each step. The server data and the response shapes are in [health-ui.md](health-ui.md); the app's own design notes are in ts-mono, under `apps/sentinel/design/`.

## Decided

- **The app lives in ts-mono**, as `apps/sentinel` beside `apps/inspect` and `apps/scout`, and uses the shared packages there. This answers open question 8 of health-ui.md.
- **inspect_sentinel follows inspect_scout's arrangement.** ts-mono is a git submodule at `src/inspect_sentinel/_view/ts-mono`, and the built app is checked in at `src/inspect_sentinel/_view/dist` and shipped in the wheel. Someone who works only on the Python needs no Node.
- **The sentinel server answers the data requests itself.** It holds the state in memory, so it serves both the built app and a read-only JSON API.
- **The UI has a port of its own, which no proxy forwards.** A new option, `--ui-port`, turns the UI on; without it the server serves no UI. The app and its API are served only on that port, never on the port proxies call or the port for evals. An agent's only way to the server is the model proxy, and anything that can reach the proxy can reach `/sentinel/` ([#189](https://github.com/meridianlabs-ai/inspect_sentinel/issues/189)), so the UI is not served there. This departs from health-ui.md, which is corrected in the same change, and answers its open questions 1 and 7.
- **The port listens only on the server's own machine by default, and can ask for a token.** `--ui-host` is `127.0.0.1` unless set, whatever `--host` is. There the UI needs no sign-in and answers only requests addressed to `localhost` or a loopback address. A token of at least 16 characters in `INSPECT_SENTINEL_UI_TOKEN` turns sign-in on, and the server refuses to start without one when the port listens beyond the machine. With a token, an operator signs in once and the browser keeps a cookie from then on. The plan first had the token always required; see "Where the build departed from the plan".
- **An operator connects to the port directly**: on the same machine at `localhost`, through an SSH tunnel or `kubectl port-forward`, or through an internal ingress of the deployment's own that agents' sandboxes can't reach.
- **One API route for each thing that changes on its own**: `status`, `in-flight`, `calls?window=`, `monitors`, `model-roles`, `endpoints`, `configuration`. A section's step added its route without reopening one already shipped, and changing the chart's window refetches only `calls`.
- **Full slices.** A section is done when its server data, its route and its UI are all in. Nothing is built against sample data and wired up later.
- **Data retrieval follows Scout**: TanStack Query, with the `queryOptions` factories of `apps/scout/design/react-query.md`.
- **No VS Code support.** The app runs only in a browser, served by the sentinel server. It has no zustand store and persists nothing.

## Confirmed as built

These were the plan's own calls. All were built as proposed.

- **Routes.** On its port, the app is served at `/` and its API under `/api/`. The port answers the plain-text `GET /health` too, as every port does.
- **Names.** The options are `--ui-port` and `--ui-host` (`ui_port` and `ui_host` in the `server` stanza) and the variable is `INSPECT_SENTINEL_UI_TOKEN`.
- **Tabs.** The header shows only the tabs that are built: Overview and Configuration.
- **The built app was kept in Git LFS**, as Scout's is. It no longer is; see "Where the build departed from the plan".
- **Configuration was the first page**, then Overview, section by section from top to bottom.

The open questions of health-ui.md that were left to the pages (refresh interval, bucket sizes, `busy` as an error, notice dismissal) are closed there.

## Layers

**The server, in `inspect_sentinel`**

| Layer | What it is |
|---|---|
| Collection | An in-memory recorder that the handler reports into as calls are judged: counters, time buckets, figures per monitor. It starts empty when the server starts, which is what "since the server started" means in the design. |
| Models | A pydantic model for each response. These define the API. |
| Routes | A GET handler for each route, which reads the state and the recorder and returns a model. No logic lives here. |
| Schema | An OpenAPI file, `src/inspect_sentinel/_view/openapi.json`, generated from the models and checked in, with a test that fails when it is out of date. |

**The app, in ts-mono's `apps/sentinel`**

| Layer | What it is |
|---|---|
| Types | Generated from the OpenAPI file. Never written by hand, and committed exactly as the generator writes them. |
| API client | One fetch function for each route, behind an interface that tests can replace. |
| Queries | A `queryOptions` factory and a hook for each route. Live and Paused switch the refetch interval on and off. A failed fetch leaves the last data in place. |
| Pages and sections | Components that are given data as props and know nothing of fetching. |

What is not in a store lives in the URL (the tab, the chart's window) or in React state (Live or Paused).

## Stage 1: a barebones app in ts-mono

Merged as [ts-mono #1031](https://github.com/meridianlabs-ai/ts-mono/pull/1031). One pull request to ts-mono.

- `apps/sentinel`: a Vite and React app with a relative base, wired into the workspace's `lint`, `typecheck`, `format:check`, `test` and `build` as the other apps are.
- It uses the shared theme (light and dark) and renders one page: the header with "Sentinel › Health", and a `Card` from `@tsmono/react`.
- It has the client layers in place for one route: a hand-written placeholder type, the fetch function, the `queryOptions` factory and hook, and a component that shows the answer, with loading and error states. The route is `status`. Until stage 2 serves it, a test answers it with MSW.
- The build copies `dist` into the Python repository when ts-mono is mounted in one (`copyDistToPythonRepo("inspect_sentinel")`), and does nothing otherwise.
- `pnpm dev` proxies `/api` to a local sentinel server's UI port.
- Building ts-mono inside inspect_ai or inspect_scout must not fail or change their `dist` because this app exists.

Done when ts-mono's `pnpm check`, `pnpm test` and `pnpm build` passed, and the page rendered from `pnpm dev`.

## Stage 2: the app in inspect_sentinel

Merged as [#410](https://github.com/meridianlabs-ai/inspect_sentinel/pull/410), with [ts-mono #1033](https://github.com/meridianlabs-ai/ts-mono/pull/1033) replacing the placeholder type with the generated one.

- The submodule at `src/inspect_sentinel/_view/ts-mono`, pinned to a commit on ts-mono's `main`.
- The built app at `src/inspect_sentinel/_view/dist`, tracked by Git LFS and included in the wheel.
- `--ui-port`, `--ui-host` and the token. The server serves the app at `/` on that port, over TLS when the server has a certificate. It refuses to start when the port listens beyond the machine and there is no token. Sign-in and the cookie are designed in [sidecar.md](sidecar.md), section 10.
- Tests that the app and its API answer on the UI port, answer nothing without the token when one is set, and are not served on the port proxies call or the port for evals.
- The first API route, `GET /api/status`, with all four server layers: it answers whether the server is serving, when it started, its host and listen address, and any notice. All of this is in the server today.
- The OpenAPI file and its test, and the script that generates the app's types from it.
- CI, following Scout's jobs: the submodule's commit is on ts-mono's `main`, the checked-in `dist` matches a fresh build, the generated types match the schema, and the wheel contains the app.
- Contributor documentation: setting up the submodule and Git LFS, and how a change that touches both repositories lands (ts-mono first, then the pointer and `dist` here).
- Operator documentation: `--ui-port`, the token, and the ways to reach the port.

Done when a running server showed the barebones page on its UI port with a live status, the page couldn't be had through Envoy, and a wheel built in CI served the same page.

## Stage 3: the pages

Each step was a ts-mono pull request and an inspect_sentinel pull request that added the server side, moved the submodule's pointer and rebuilt `dist`. The ts-mono pull request merged first each time.

| Step | Section | New on the server | ts-mono | Here |
|---|---|---|---|---|
| 3.1 | **Shell**: header with tabs, status chip, uptime, notice band, footer with "Updated" and Live / Paused | Nothing. `status` was in from stage 2. | #1034 | #415 |
| 3.2 | **Configuration, Settings card**: the grouped table, All / Changed | `configuration`, with the source of each setting and the resolved paths | #1035 | #416 |
| 3.3 | **Configuration, right column**: Process, Sentinel, Model roles, Endpoints | More of `configuration` | #1036 | #418 |
| 3.4 | **Overview, in-flight strip** | `in-flight` | #1037 | #419 |
| 3.5 | **Overview, calls chart**: line, event lanes, legend, window choice, hover | `calls`, with counts per time bucket | #1038 | #420 |
| 3.6 | **Overview, judging time strip** | Judging time percentiles per bucket, added to `calls` | #1039 | #421 |
| 3.7 | **Overview, Monitors** | `monitors`: counters, timings and score histograms per monitor | #1040 | #422 |
| 3.8 | **Overview, Model roles** | `model-roles`: judge calls and tokens per role, and calls in flight | #1041 | #423 |
| 3.9 | **Overview, Endpoints** | `endpoints`: call counters and call times per endpoint | #1042 | #424 |
| 3.10 | **Acceptance pass** against health-ui.md: both themes, phone width, accessibility, and nothing shown that must never be shown | | #1043 | #427 |

The ts-mono numbers are pull requests in [meridianlabs-ai/ts-mono](https://github.com/meridianlabs-ai/ts-mono/pulls?q=is%3Apr+sentinel).

Steps 3.5 and 3.6 share a card and a route. They were separate because the recorder and the chart were the largest pieces of new work, and each was easier to review alone.

Three changes followed the steps: ts-mono #1048 committed the generated types as the generator writes them, ts-mono #1044 and #427 here renamed the API's types from a `Ui` prefix to names by role (`StatusResponse`, `MonitorInfo`), and ts-mono #1046 ran the calls chart's line to both edges. #427 carried the built app for #1043, #1044 and #1046 together.

## Where the build departed from the plan

- **The token is optional on the server's own machine.** The plan had the server refuse to start with `--ui-port` and no token. As built, the port listens on `127.0.0.1` by default and needs no token there; the token is required only when `--ui-host` is beyond the machine. The conditions under which this keeps an agent out are in [sidecar.md](sidecar.md), section 10.
- **The built app is checked in as ordinary files, not in Git LFS.** It was built in LFS and moved out afterwards, because an install from a git commit got LFS's placeholder files instead of the app, and the server could not serve them.
- **The schema is an OpenAPI file**, not a JSON Schema file like `eval_endpoint.schema.json`, so that the app's types are generated with the tool Scout uses.
- **The task-by-task plan for stages 1 and 2** was a working document, `health-ui-stages-1-2.md`, and was removed when stage 2 merged. It is in this repository's history.

## Out of scope

As in health-ui.md: the Calls, Samples and sessions, Decisions and Tasks tabs, and the three detail pages. The route style above is chosen so that they fit it later.
