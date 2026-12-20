# Implementation plan: the health UI

How [health-ui.md](health-ui.md) becomes code. Proposed 2026-12-20.

The plan has three stages: a barebones app in ts-mono, that app shipped and served by the sentinel server, and then the real pages, one section at a time. Each pull request can be reviewed on its own and leaves `main` passing in both repositories.

Detailed design is deferred. Stages 1 and 2 are concrete enough to build from. Each page in stage 3 gets its own short design, for the server data and the response shapes, when work on it starts.

## Decided

- **The app lives in ts-mono**, as `apps/sentinel` beside `apps/inspect` and `apps/scout`, and uses the shared packages there. This answers open question 8 of health-ui.md.
- **inspect_sentinel follows inspect_scout's arrangement.** ts-mono is a git submodule at `src/inspect_sentinel/_view/ts-mono`, and the built app is checked in at `src/inspect_sentinel/_view/dist` and shipped in the wheel. Someone who works only on the Python needs no Node.
- **The sentinel server answers the data requests itself.** It holds the state in memory, so it serves both the built app and a read-only JSON API.
- **The UI has a port of its own, which no proxy forwards.** A new option, `--ui-port`, turns the UI on; without it the server serves no UI. The app and its API are served only on that port, never on the port proxies call or the port for evals. An agent's only way to the server is the model proxy, and anything that can reach the proxy can reach `/sentinel/` ([#189](https://github.com/meridianlabs-ai/inspect_sentinel/issues/189)), so the UI is not served there. This departs from health-ui.md, which is corrected in the same change, and answers its open questions 1 and 7.
- **The port also asks for a token**, because the server and an agent may share a network on which the port can be reached directly. The token comes from an environment variable, as the port for evals takes its own from `INSPECT_SENTINEL_EVAL_TOKEN`. An operator opens the UI once with the token, and the browser keeps a cookie from then on.
- **An operator connects to the port directly**: on the same machine at `localhost`, through an SSH tunnel or `kubectl port-forward`, or through an internal ingress of the deployment's own that agents' sandboxes can't reach.
- **One API route for each thing that changes on its own**: `status`, `in-flight`, `calls?window=`, `monitors`, `model-roles`, `endpoints`, `configuration`. A section's step adds its route without reopening one already shipped, and changing the chart's window refetches only `calls`.
- **Full slices.** A section is done when its server data, its route and its UI are all in. Nothing is built against sample data and wired up later.
- **Data retrieval follows Scout**: TanStack Query, with the `queryOptions` factories of `apps/scout/design/react-query.md`.
- **No VS Code support.** The app runs only in a browser, served by the sentinel server. It has no zustand store and persists nothing.

## Proposed, to confirm

These are this plan's own calls. Each can change without changing the plan's shape.

- **Routes.** On its port, the app is served at `/` and its API under `/api/`. The port answers the plain-text `GET /health` too, as every port does.
- **Names.** The option is `--ui-port` (`ui_port` in the `server` stanza) and the variable is `INSPECT_SENTINEL_UI_TOKEN`.
- **Tabs.** The header shows only the tabs that are built. (Open question 2.)
- **The built app is kept in Git LFS**, as Scout's is.
- **Configuration is the first page.** Most of its data exists in the server today, so it proves every layer with the least new bookkeeping. Overview follows, section by section from top to bottom.

The remaining open questions of health-ui.md (refresh interval, bucket sizes, `busy` as an error, notice dismissal) are settled in the design of the page they belong to.

## Layers

**The server, in `inspect_sentinel`**

| Layer | What it is |
|---|---|
| Collection | An in-memory recorder that the handler reports into as calls are judged: counters, time buckets, figures per monitor. It starts empty when the server starts, which is what "since the server started" means in the design. |
| Models | A pydantic model for each response. These define the API. |
| Routes | A GET handler for each route, which reads the state and the recorder and returns a model. No logic lives here. |
| Schema | A JSON Schema file generated from the models and checked in, with a test that fails when it is out of date, as `eval_endpoint.schema.json` has. |

**The app, in ts-mono's `apps/sentinel`**

| Layer | What it is |
|---|---|
| Types | Generated from the schema file. Never written by hand. |
| API client | One fetch function for each route, behind an interface that tests can replace. |
| Queries | A `queryOptions` factory and a hook for each route. Live and Paused switch the refetch interval on and off. A failed fetch leaves the last data in place. |
| Pages and sections | Components that are given data as props and know nothing of fetching. |

What is not in a store lives in the URL (the tab, the chart's window) or in React state (Live or Paused).

## Stage 1: a barebones app in ts-mono

In review as [ts-mono #1031](https://github.com/meridianlabs-ai/ts-mono/pull/1031). The task-by-task plan for this stage and the next is [health-ui-stages-1-2.md](health-ui-stages-1-2.md).

One pull request to ts-mono.

- `apps/sentinel`: a Vite and React app with a relative base, wired into the workspace's `lint`, `typecheck`, `format:check`, `test` and `build` as the other apps are.
- It uses the shared theme (light and dark) and renders one page: the header with "Sentinel › Health", and a `Card` from `@tsmono/react`.
- It has the client layers in place for one route: a hand-written placeholder type, the fetch function, the `queryOptions` factory and hook, and a component that shows the answer, with loading and error states. The route is `status`. Until stage 2 serves it, a test answers it with MSW.
- The build copies `dist` into the Python repository when ts-mono is mounted in one (`copyDistToPythonRepo("inspect_sentinel")`), and does nothing otherwise.
- `pnpm dev` proxies `/api` to a local sentinel server's UI port.
- Building ts-mono inside inspect_ai or inspect_scout must not fail or change their `dist` because this app exists.

Done when ts-mono's `pnpm check`, `pnpm test` and `pnpm build` pass, and the page renders from `pnpm dev`.

## Stage 2: the app in inspect_sentinel

One pull request to inspect_sentinel, after stage 1 has merged. A small ts-mono pull request goes with it, to replace the placeholder type with the generated one.

- The submodule at `src/inspect_sentinel/_view/ts-mono`, pinned to a commit on ts-mono's `main`.
- The built app at `src/inspect_sentinel/_view/dist`, tracked by Git LFS and included in the wheel.
- `--ui-port` and its token. The server serves the app at `/` on that port, over TLS when the server has a certificate. It refuses to start with `--ui-port` and no token. How the token is first presented and the cookie's details are designed in this step.
- Tests that the app and its API answer on the UI port with the token, answer nothing without it, and are not served on the port proxies call or the port for evals.
- The first API route, `GET /api/status`, with all four server layers: it answers whether the server is serving, when it started, its host and listen address, and any notice. All of this is in the server today.
- The schema file and its test, and the script that generates the app's types from it.
- CI, following Scout's jobs: the submodule's commit is on ts-mono's `main`, the checked-in `dist` matches a fresh build, the generated types match the schema, and the wheel contains the app.
- Contributor documentation: setting up the submodule and Git LFS, and how a change that touches both repositories lands (ts-mono first, then the pointer and `dist` here).
- Operator documentation: `--ui-port`, the token, and the ways to reach the port.

Done when a running server shows the barebones page on its UI port with a live status, the page can't be had through Envoy, and a wheel built in CI serves the same page.

## Stage 3: the pages

Each step is a ts-mono pull request and then an inspect_sentinel pull request that adds the server side, moves the submodule's pointer and rebuilds `dist`. Each starts with a short design of its data.

| Step | Section | New on the server |
|---|---|---|
| 3.1 | **Shell**: header with tabs, status chip, uptime, notice band, footer with "Updated" and Live / Paused | Nothing. `status` is in from stage 2. |
| 3.2 | **Configuration, Settings card**: the grouped table, All / Changed | `configuration`. The source of each setting and the resolved paths, which the server does not keep today. |
| 3.3 | **Configuration, right column**: Process, Sentinel, Model roles, Endpoints | More of `configuration`. All of it is in the server today. |
| 3.4 | **Overview, in-flight strip** | `in-flight`. The counts and the limit are in the server today. |
| 3.5 | **Overview, calls chart**: area, event lanes, legend, window choice, hover | `calls`. The recorder, with counts per time bucket. |
| 3.6 | **Overview, judging time strip** | Judging time percentiles per bucket, added to `calls`. |
| 3.7 | **Overview, Monitors** | `monitors`. Counters, timings and score histograms per monitor. |
| 3.8 | **Overview, Model roles** | `model-roles`. Judge calls and tokens per role, and connections in use. |
| 3.9 | **Overview, Endpoints** | `endpoints`. Call counters per endpoint. |
| 3.10 | **Acceptance pass** against health-ui.md: both themes, phone width, accessibility, and nothing shown that must never be shown | |

Steps 3.5 and 3.6 share a card and a route. They are separate because the recorder and the chart are the largest pieces of new work, and each is easier to review alone.

## Out of scope

As in health-ui.md: the Calls, Samples and sessions, Decisions and Tasks tabs, and the three detail pages. The route style above is chosen so that they fit it later.
