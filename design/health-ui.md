# Health UI: Overview and Configuration

Implementation packet for the first two pages of the sentinel server's health UI, plus the shell they share. Status: design agreed 2026-12-20, not built.

This packet covers the UI only. It lists the data each page shows, but it does not design the endpoint that serves it or the server changes behind it. Those are the implementer's to design.

## What this is

A read-only web UI served by the sentinel server (the sidecar) that lets an operator see what the server is doing and how it is configured. It is reached through the model proxy, under the `/sentinel/` prefix the proxy already forwards to the server. The working route is `/sentinel/health`; the final name is an open question below.

The UI takes no actions. Nothing on these two pages changes the server.

## In scope

- The shared shell: header with tabs, notice band, footer.
- The **Overview** page.
- The **Configuration** page.

## Out of scope

Four more tabs and three detail pages are designed but not part of this packet: Calls, Samples & sessions, Decisions, Tasks, and the call, sample and task detail pages. The header shows their tabs in the reference. See "Open questions" for what to do with them in the first build.

## Reference material

| | |
|---|---|
| [health-ui/overview.html](health-ui/overview.html) | Static export of the Overview design. Open it in a browser. |
| [health-ui/configuration.html](health-ui/configuration.html) | Static export of the Configuration design. Open it in a browser. |
| Design canvas | `https://claude.ai/artifact/Njxbgx8SgLP4KZcwRny2Em`. Holds every page, including the ones out of scope. It is private to its owner until shared. |

The two HTML files are the visual source of truth for spacing, color and type. Their inline styles and the `<style>` block give exact values. They are reference markup, not production code: the data in them is hard-coded sample data, and nothing in them is wired up.

Every figure, name, path and version in the reference is illustrative.

## Building it

The UI is to be built from the shared components and visual language in ts-mono, the TypeScript monorepo in inspect_ai at `src/inspect_ai/_view/ts-mono`. That stack is React 19, Vite, CSS modules, and Bootstrap 5.3 classes and `--bs-*` variables, with `--inspect-*` variables from `packages/theme/src/base.css`. There is no charting library; charts there are hand-built SVG.

Where the app's code lives and how the server ships and serves the built files is not decided here. The Inspect viewer is the precedent: a Vite app built with a relative base, its `dist` shipped as package data and served as static files by the Python server.

### Components to reuse

| Design element | ts-mono component | Path under `ts-mono/` |
|---|---|---|
| Cards with a header | `Card`, `CardHeader`, `CardBody` | `packages/react/src/components/Card.tsx` |
| Window choice (15m, 1h, 6h, 24h), All / Changed, Live / Paused | `SegmentedControl` | `packages/react/src/components/SegmentedControl.tsx` |
| Judging bar, connections bar | `ProgressBar` (`min`, `max`, `value`, `label`, `width`), or a plain styled bar | `packages/react/src/components/ProgressBar.tsx` |
| Key and value cards on Configuration | `MetaDataGrid` | `packages/inspect-components/src/content/MetaDataGrid.tsx` |
| Loading, empty and error states | `AsyncGate`, `NoContentsPanel`, `NonIdealState`, `ErrorPanel`, `LoadingBar` | `packages/react/src/components/` |
| Chart hover readout | `PopOver`, or an absolutely placed box as in the reference | `packages/react/src/components/PopOver.tsx` |
| Icons | `Icon` with names from `icons.ts` (Bootstrap Icons) | `packages/react/src/icons/` |
| Polling | `useInterval` | `packages/react/src/hooks/useInterval.ts` |
| Durations and clock times | `fmtCompactDuration`, `fmtDayClock` | `packages/inspect-components/src/usage/timeFormat.ts` |
| Numbers, bytes, durations | `formatNumber`, `formatBytes`, `formatDuration` and others | `packages/util/src/format.ts` |
| Light and dark theme | theme bootstrap script | `packages/theme/src/bootstrap.ts` |

Check each component's props in its source before relying on this table.

### Precedents to read

- `packages/inspect-components/src/sample-activity/ActivityChart.tsx`: a hand-built SVG time-series chart with bands and hover tooltips. The Overview chart should follow its approach.
- `packages/inspect-components/src/usage/ModelTokenTable.tsx` and `ConnectionsView.tsx`: how the Inspect viewer shows per-model token usage and connection pools.
- `apps/inspect/src/app/navbar/Navbar.tsx`: the header bar's look (light background, bottom border, small text).
- `apps/inspect/src/app/shared/data-grid/DataGrid.tsx`: table header and row styling (uppercase small header, row rules).

### What has to be built new

- The Overview chart: area, event lanes and hover readout.
- The judging-time strip under it.
- The in-flight strip.
- The score histogram in the Monitors table.
- The grouped Settings table on Configuration.

## Shell

The shell is the same on every page: a header, an optional notice band, the page content, and a footer. The header and footer stay fixed and the content scrolls between them.

### Header

One row on a light background (`--bs-light`) with a bottom border.

- **Left:** a shield icon, "Sentinel", a "›" separator, "Health".
- **Middle:** the tabs. The current tab has a tinted background and bold text.
- **Right:** a green "Serving" chip, the uptime as "Up 3d 4h", and the server's host name and listen address in monospace.

The status chip mirrors `GET /health`: "Serving" when it answers 200, and an out-of-service state when it answers 503 (the record log has failed under `record_log_fallback: fail_closed`). The out-of-service state is not drawn; use the danger color with the text "Out of service".

### Notice band

A full-width amber band directly under the header, with a warning icon, one line of text and a dismiss button at the right.

- It appears only on Overview and Configuration.
- It appears only while there is something to report. The one notice designed is the certificate expiry that `GET /health` already reports: "TLS certificate expires in 23 days, on Jan 9 2027".
- Dismissing hides it. How long it stays hidden is an open question.

### Footer

One slim row on a light background with a top border.

- **Left:** reserved for page-specific details. Overview and Configuration leave it empty. The grid pages will use it for row counts and paging.
- **Right:** "Updated 2s ago" and a Live / Paused control. Live refreshes the page's data on an interval; Paused stops refreshing and freezes what is shown.

## Overview

The page answers three questions in order: how busy is the server now, what has it been deciding, and are its monitors and judge models healthy. Sections run top to bottom in that order.

### 1. In-flight strip

A single bordered row of three cells.

| Cell | Shows | Server state it counts |
|---|---|---|
| Judging | A fill bar and "14 of 60" | Calls being judged, as `max_agent_calls` counts them, against `max_agent_calls` |
| Running | A count | Tries sent to the provider whose reply hasn't finished coming back (`awaiting_reply`) |
| Human review | A count | Calls whose judging waits for a person (`awaiting_review`) |

- The Judging cell takes most of the width; its bar stretches to fill the cell and never wraps.
- Judging can read more than the limit, such as "62 of 60": a reply is always judged, since the provider has already done the work, so replies can hold places past the limit for a while. The bar is then full; it never overflows the cell.
- Running and Human review have no cap, so they are plain counts.
- Each label has a tooltip giving the state name and a one-line meaning, as in the reference's `title` attributes.
- The plain labels are deliberate. Do not show the state names as the labels.

### 2. Calls chart

A card titled "Calls" with the count of calls in the window beside the title.

**Controls in the card header**

- Three legend buttons, in this order: terminate, reject, errors. Each shows its mark and its count in the window. Clicking one isolates that series; clicking again restores all.
- A window choice: 15m, 1h (default), 6h, 24h.

**The chart**

- A filled area with a line on top: calls per time bucket across the window. A call is any model call the proxy sent the server, whatever happened to it.
- A y-axis with three labels (top value with "/ min", the midpoint, 0) and two light gridlines.
- An x-axis with five clock-time labels.

**Event lanes under the area**

Three lanes share the chart's x-axis. Each event is a discrete mark at its time.

| Lane | Mark | Counts |
|---|---|---|
| terminate | Red square | Calls whose outcome is `terminate` |
| reject | Orange dot, larger when a bucket holds more than one | Calls whose outcome is `reject` |
| errors | Dark triangle | Calls the sentinel failed to judge for its own reasons: not judged with reason `error`, `judging_timeout` or `busy` |

- The three marks differ in shape as well as color. Keep that.
- `terminate` must read as the most severe: it is the reddest mark. Do not give it extra decoration.
- Other not-judged reasons (`provider_error`, `cut_off`, `client_timeout`, `replaced_attempt`, `cancelled`, `unregistered`, `unreadable` and the rest) are not errors here and are not drawn.
- Each mark is a link to the Decisions tab filtered to that event. Until that tab exists, marks are not links.

**Hover**

Hovering anywhere over the chart or lanes shows a dashed vertical line at that bucket and a small readout: the bucket's time, its call count, and any terminate, reject or error counts.

**Empty and quiet states**

- A window with no calls shows a flat line at zero and empty lanes.
- An empty lane is the normal, healthy state for terminate and errors.

### 3. Judging time strip

Inside the same card, under the chart, sharing its x-axis.

- A label "Judging time" with a two-entry legend: p50 (solid line) and p95 (dashed line), each followed by its value over the whole window.
- Two lines across the window: p50 and p95 judging time per bucket.
- A y-axis with two labels (top value in seconds, and 0).

### 4. Monitors

A card with one table, one row per monitor instance in the running sentinel.

| Column | Shows |
|---|---|
| Monitor | The registry name, such as `security_rules/suspicion` |
| Stage | The stage it watches: `model_input`, `model_output`, `tool_call` or `tool_result` |
| Runs | Times it ran |
| Failed | Times it raised. Non-zero values are red and bold. |
| Abstained | Times it returned no report |
| Cancelled | Times it was cancelled |
| p50, p95 | Working time percentiles |
| Mean score | Mean of the scores it reported; a dash for a monitor that reports no score |
| Scores | A ten-bar histogram of its scores from 0 to 1 |
| Last failure | The exception class and the time, such as "TimeoutError · 13:57"; a dash if none |

These figures are since the server started. They do not follow the chart's window.

### 5. Model roles

A card with one table, one row per judge model role.

| Column | Shows |
|---|---|
| Role | The role name, such as `monitor` |
| Model | The model the role resolves to |
| Calls | Judge calls made |
| Input, Output | Tokens billed, abbreviated (41.2M, 88K) |
| Connections | A bar and "9 / 10": connections in use against the limit |

Since the server started.

### 6. Endpoints

A card with one table, one row per endpoint monitors may call with `Host.fetch`.

| Column | Shows |
|---|---|
| Endpoint | The endpoint's name |
| Calls | Calls made |
| Errors | Calls that failed |
| p95 | 95th percentile call time |

If the server has no endpoints, omit the card.

Model roles and Endpoints sit side by side, with Model roles taking most of the width, and stack on a narrow screen.

### The in-flight route

The in-flight strip reads `GET /api/in-flight`. Like the other routes, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`. Unlike `/api/configuration`, it is counted afresh on each request, since the page asks for it every few seconds; a `GET` that answers 200 is kept out of the access log, as `/api/status` is.

The answer holds four numbers and nothing else: no call, session, sample, eval or agent is named.

- `judging`: the calls being judged now, counted exactly as `max_agent_calls` counts them, so that the bar compares like with like. A call counts while its request or its reply is being judged, whether or not its client still waits. Up to three tries of one call sent at once (as an SDK retries) share one place; a client that sends the same call more often takes more. A call whose judging is waiting for a person doesn't count. Replies are judged past the limit, so this can be more than `max_agent_calls`.
- `running`: each try sent to the provider whose reply hasn't finished coming back. Tries are not merged into calls: a call its client sent three times at once counts three times here, though it takes one place in `judging`. A streamed reply stays in `running` until its stream ends.
- `human_review`: the calls whose judging is waiting for a person, whether at a question put to an eval or at a `human()` channel of the deployment's own.
- `max_agent_calls`: the limit in force. It is always a number of at least 1; the server has no setting for no limit.

**Where the counts come from.** From what the server already keeps to do its work, not from counters of their own that could drift: `judging` and `human_review` from the record of judgings in progress that the server checks each new request against `max_agent_calls` with, and `running` from each try it holds until its reply is handed over. So every call counts, whether or not an eval names it. The state names in the table above are those `request_result` reports to an eval, which exist only for calls an eval names; the counts are the same states for every call. A call approved by a person and waiting for the eval to send it again (`awaiting_resend`) is in none of the three.

**Cost.** Reading the counts takes no lock and waits for nothing, so polling never holds up a call. The three are read together in one step, with nothing awaited, so they describe one moment. A try whose reply never comes, and that the proxy never reports as cut off, stays in `running` until the server drops it after the sample expiry. A try that outlives the sample expiry leaves `running` then, even if its reply arrives later.

## Configuration

The page shows the configuration the server is running with: every setting, its value, and where the value came from. Nothing here changes while the server runs.

It is two columns, 60% and 40%, that stack on a narrow screen.

### Left column: Settings

One card titled "Settings" with an All / Changed control in its header. "All" shows every setting. "Changed" shows only settings whose source is not the default. Each choice shows its count.

**Columns**

A single row of column labels sits at the top of the card: Setting, Value, Source, Default.

| Column | Shows |
|---|---|
| Setting | The key as it is written in the configuration file's `server` stanza, such as `judging_timeout` or `tls.cert` |
| Value | The value in force. Bold when the source is not the default. |
| Source | "file", "command line" or "default". "default" is grey. |
| Default | The default, shown only where the value differs from it |

**Groups**

Settings are grouped. Each group starts with a heading in larger bold text with space above it and a hairline below. There is no background color on the heading. The column labels are not repeated per group.

| Group | Settings |
|---|---|
| Files | `sentinel`, `tasks`, `tls.cert`, `tls.key`, `tls.client_ca` |
| Network | `host`, `port` (one row), `ui_host`, `ui_port`, `envoy.port`, `envoy.headers`, `health_port`, `eval_port`, `tls.post_quantum`, `max_body_bytes` |
| Judging | `judging_timeout`, `max_agent_calls`, `review_timeout`, `stream_release`, `keepalive`, `reject_status` |
| Evals and tasks | `strictness`, `runtime_task_registration`, `withhold_results`, `task_expiry`, `max_task_registrations`, `timestamp_window` |
| Samples and sessions | `agent_session_header`, `sample_expiry` |
| Record log | `record_log`, `record_log_fallback` |

The grouping is the design's own; the documentation lists options in one flat table. A setting added later goes in the group it fits best.

**Details**

- Columns keep the same widths in every group, so values line up down the whole card.
- The Files group shows absolute paths, as configured: a link, such as a mounted secret's, is shown as itself and not as the file it points to.
- The `tasks` row shows a count ("4 tasks") after the path. It links to the Tasks tab once that exists.
- The `tls.cert` row shows the expiry date after the path, in amber when it is within 30 days.
- Long values wrap inside the Value column; they do not widen the table.

### Right column

Four cards, stacked, all using the same two-column key and value layout with one label width, so labels and values line up from card to card.

**Process**

Started (UTC), host, the versions of `inspect_sentinel`, `inspect_ai` and Python, the record log id, and the command line the server was started with.

**Sentinel**

The running sentinel as a tree: each protocol and monitor by instance name, with its registry name and stage beside it and its params indented beneath. Params are shown exactly as given in the configuration, as the record log's `start` entry writes them.

**Model roles**

Each role and the model it resolves to, then the `generate_config` settings that apply to every judge model.

**Endpoints**

Each endpoint by name with its URL as written (before `${NAME}` is replaced), then its methods, timeout, retry limit and the names of its headers indented beneath. Omit the card if there are none.

### What must never be shown

- The contents of any file. Only paths.
- Endpoint header values. Only header names.
- Environment variable values. URLs are shown as written, with `${NAME}` unreplaced.
- The eval signing tokens.

A monitor's or protocol's params are shown as given, the same as the record log does. The documentation already tells operators not to pass a secret as a param.

### The settings route

The Settings card reads `GET /api/configuration`. Like `/api/status`, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`. The answer is built once, when the UI's listener is, since nothing in it changes while the server runs.

**Shape.** The server groups the settings, so the app draws what it is sent and needs no list of its own. The answer holds:

- `groups`: the groups in order, each with a `name` and its `settings` in order, as in the Groups table above. `host` and `port` are two settings; the app may draw them as one row.
- `tasks_loaded`: how many tasks were registered beforehand, from the tasks folder. Null when there is no tasks folder and none were given.
- `certificate_expires`: when the certificate served on the server's ports, or one in its chain, expires. Null without TLS. A CA in `tls.client_ca` that expires sooner doesn't change it; the health check's notice warns of that one.

The two facts sit on the answer, not on a row, because each belongs to one setting and a field on every row would be null everywhere else. The app puts the count after the `tasks` row and the expiry after the `tls.cert` row.

Each setting has:

- `key`: its name in the `server` stanza, such as `judging_timeout` or `tls.cert`. `sentinel` and `tasks` are the configuration file's own keys.
- `value`: the value in force, as a JSON scalar, a list of strings, or null. A number is of the same type as its default where the default is known, so from the command line `task_expiry` is `2592000.0` in both; started from Python, a number is as the caller gave it. A file is its absolute path as configured: made absolute against the directory the server finds it from, and normalized, but not resolved through links, so a Kubernetes secret mounted at `/etc/tls/tls.crt` shows as that and not as its `..data` target. `sentinel` is the configuration file's path, or the registered name it was given as. `port` and `ui_port` are as configured, so `0` where the system chooses; the port actually bound is on the status route.
- `unlimited`: true when the value in force is no limit, which `value` gives as null: a time of `inf`, or a `review_timeout` that isn't set. A `keepalive` of `0`, which turns keepalives off, is shown as `0` with `unlimited` false. So null with `unlimited` false is unset, and null with `unlimited` true is "no limit".
- `source`: `file`, `command line`, `default`, or null when it isn't known.
- `default`: the built-in default, or null.
- `default_unlimited`: true when the default is itself no limit, as `review_timeout`'s is. False where the default isn't known.

A setting given under a deprecated name (`release`, `run_header`, `run_expiry`, `eval_results`, `tasks_folder`) is shown under its current name only, with the source of the name it was given under. `model_roles`, `generate_config` and `endpoints` are not settings rows; they belong to the right column.

**Where the source comes from.** Click records, for each option, where its value came from. The configuration file's `server` stanza is click's default map, so a value from the stanza is `file`, one typed on the command line is `command line`, and one left alone is `default`. No option of `sentinel serve` reads an environment variable, so there is no fourth source. `sentinel serve` takes this record, with each option's default, before it builds anything, and hands it down to the UI in one small object.

**Started from Python.** A server started by calling `serve()` or `apps()` has no command line. The route still answers, with the values the server and its handler run with, and with `source` and `default` null. `sentinel` is null there, since there is no configuration file, and `envoy.port` and `envoy.headers` are null when only `apps()` was called, since `serve()` is what knows them. `record_log` comes from the handler, which is what writes it, in every start path: `stdout`, or another destination by its class's name.

**Never sent.** Only paths, never what a file holds. No token: neither `INSPECT_SENTINEL_UI_TOKEN` nor the evals' token is a setting. No environment variable's value. Model role settings and `generate_config` are not settings rows; the right column's data below says what of them is sent.

### The right column's data

The four cards of the right column read the same `GET /api/configuration`, which carries them as fields beside `groups`. They are built once, with the settings.

The rule is that the page shows no more than the record log's `start` entry already writes, plus the facts of the process. So the sentinel, the model roles and the endpoints are read from the very fields the `start` entry is made of, whether or not the server writes a record log.

- `process`: `started` and `host`, the same values `/api/status` sends, so the two can't disagree; `versions` of `inspect_sentinel`, `inspect_ai` and Python, as the `start` entry writes them; `record_log_id`, null without a record log; and `command_line`, null for a server started from Python.
- `sentinel`: the top layer of the sentinel, each node with its instance name (its key in a mapping, otherwise its registry name without the package), its registry name as the `start` entry writes it, its `version` where that isn't 0, and its `params` as the `start` entry writes them. A protocol's nested monitors and protocols are under `children`, by the parameter that holds them, in the nesting the `start` entry has. Each node also has its `kind`, monitor or protocol, and the `stages` it watches, which the `start` entry doesn't hold: the server reads them from the running instances. Params are not redacted: the documentation tells operators not to pass a secret as a param, and the eval log records them too.
- `model_roles`: each role and the model it resolves to, exactly what the `start` entry's `model_roles` holds. Null for a host other than the server's own, whose roles aren't known. A role's own `config` is never sent.
- `generate_config`: the settings for every judge model. The `start` entry doesn't write these at all, so this is the one addition, and it is held to settings that can't be a secret: the connection, retry and time limits (`max_connections`, `adaptive_connections`, `max_retries`, `timeout`, `attempt_timeout`, `stream_idle_timeout`) are sent with their values; `extra_headers` is sent as the names of its headers, never their values; any other key is sent by name only, with `withheld` true. The server takes no other key today, so that rule is for a setting it takes later. Null for a host other than the server's own.
- `endpoints`: each endpoint as the `start` entry writes it: its URL as written, with `${NAME}` unreplaced, its methods, timeout, retry limit, whether it is idempotent, and the names of its headers. Empty when there are none, and the app omits the card. A URL can't carry a user and password: the server refuses one at start. A key written directly in a URL, as in `?api_key=...`, is shown, as the record log writes it; the documentation says to put a key in a header or behind `${NAME}`, never directly in a URL.

**The command line** is the command as click names it, such as `sentinel serve`, then each argument as given. Two options can hold free-form settings, and so a header or a key: `--model-role` in its mapping form, `ROLE={model: ..., config: ...}`, and `--generate-config` given anything but the path of a file. Their value is replaced by `…`, whether it is the next argument or after `=`. A plain `ROLE=MODEL` and a file's path are shown. The shell has already replaced any environment variable it was given, so no other value can be told from a secret either; every other option takes a path, a name, a number or a choice.

## Vocabulary

Labels are plain where an operator reads them at a glance, and use the server's own names where they are filter values or settings.

| On screen | Means |
|---|---|
| Judging | State `judging` |
| Running | State `awaiting_reply` |
| Human review | State `awaiting_review` |
| terminate, reject | Call outcomes `terminate` and `reject` |
| errors | Not judged with reason `error`, `judging_timeout` or `busy` |
| Calls | Model calls the proxy sent the server. Not judge-model calls, and not tool calls. |

Copy is short and direct. There are no explanatory subtitles under card titles and no helper sentences in footers.

## Visual language

Use ts-mono's tokens. The reference uses literal hex values that correspond to them.

| Use | Reference value | Token |
|---|---|---|
| Body text | `#212529` | `--bs-body-color` |
| Secondary text | `#5c636a` | `--bs-secondary-color` |
| Header, card header and footer background | `#f8f9fa` | `--bs-light` |
| Borders | `#dee2e6` | `--bs-border-color` |
| Row rules inside cards | `#eef0f2` | `--bs-light-border-subtle` or nearest |
| Primary (bars, chart line) | `#0d6efd` | `--bs-primary` |
| Chart area fill | `#cfe2ff` | `--bs-primary-bg-subtle` |
| Links | `#0a58ca` | `--bs-link-color` |
| Current tab background | `#e3eaf1` | the active pill background in `base.css` |
| Serving chip | `#d1e7dd` on `#0a3622`, border `#a3cfbb` | `--bs-success-*` |
| Notice band | `#fff3cd` on `#664d03`, border `#ffe69c` | `--bs-warning-*` |
| Failed counts | `#b02a37` | `--bs-danger-text-emphasis` or `--inspect-check-reject-text` |
| terminate mark | `#c1121f` | no token; keep it the reddest color on the page |
| reject mark | `#e8590c` | no token; orange, darker than Bootstrap's for contrast |
| errors mark | `#212529` | `--bs-body-color` |

- Type is the system sans stack at ts-mono's sizes: 0.9rem base, 0.8rem in tables and cards, 0.65rem uppercase for column and field labels. Names, values and times that are data use the monospace stack.
- Corner radius is 3px (`--bs-border-radius`).
- Support dark mode through the theme's `data-bs-theme`. The dark variant is not drawn; derive it from the tokens. The three chart marks need dark-mode colors that keep their order of severity.

## Behavior

- **Refresh.** In Live, each page refetches on an interval and "Updated Ns ago" counts up between fetches. Paused stops fetching. The interval is an open question.
- **Window.** Changing the window on the Calls card redraws the chart, the lanes, the judging-time strip and the legend counts. It does not affect the in-flight strip or the three tables.
- **Loading.** On first load show the shell at once and a loading state in the content area. On refresh, keep the previous data on screen until the new data arrives.
- **Errors.** If a fetch fails, keep the last data on screen, show how long ago it was fetched, and say the server could not be reached. Do not blank the page.
- **Narrow screens.** The header wraps, the in-flight strip's cells wrap, side-by-side cards stack, and tables scroll horizontally inside their card.
- **Accessibility.** Charts carry a text summary (`role="img"` with an `aria-label`, as in the reference). Marks and icon-only buttons have accessible names. Color is never the only signal: the three marks differ in shape, and failed counts are bold as well as red.

## Data each page needs

This is a list of what the UI shows, not a contract. Shapes, names and the endpoint are the implementer's to design.

### Shell

- Whether the server is serving or out of service.
- When the server started.
- The host name and listen address.
- Any active notice: its text. Today that is the certificate expiry.

### Overview

- Calls in each in-flight state: `judging`, `awaiting_reply`, `awaiting_review` (see "The in-flight route").
- The `max_agent_calls` limit.
- For the chosen window, per time bucket: the number of calls; the number that ended `terminate`; the number that ended `reject`; the number not judged for `error`, `judging_timeout` or `busy`; and p50 and p95 judging time.
- Totals of the same over the whole window.
- Per monitor: name, stage, runs, failures, abstentions, cancellations, p50 and p95 working time, mean score, a ten-bin score histogram, and the last failure's exception class and time.
- Per judge model role: role, model, calls, input and output tokens, connections in use and the connection limit.
- Per endpoint: name, calls, errors, p95 call time.

### Configuration

- Every server setting with its value, its source (file, command line or default) and its default.
- The absolute paths, as configured, of the configuration file, the tasks folder and the TLS files, the number of tasks loaded, and the certificate's expiry.
- Process facts: start time, host, versions, record log id, command line.
- The sentinel's configuration tree, as the record log's `start` entry records it.
- Model roles and the shared generate settings.
- Endpoints as the `start` entry records them: URL as written, methods, timeout, retry limit, header names.

### What the server does not hold today

The server keeps detailed state per sample, session and call, but it keeps no aggregates and no history. As of this design, none of the following exists in memory:

- Counts per time bucket, or any per-window totals.
- Judging-time percentiles.
- Per-monitor counters, timings or score distributions.
- Per-role judge call and token totals.
- Per-endpoint call counters.

The in-flight counts, the `max_agent_calls` limit, the settings with their sources and defaults (see "The settings route"), the sentinel configuration and the endpoints are available now.

## Open questions

1. **Route.** `/sentinel/health` or `/sentinel/admin`. `GET /health` is already the plain-text health check on every port, so the UI's route must not collide with it.
2. **Tabs in the first build.** The header design shows six tabs but only two pages are in this packet. Either show only Overview and Configuration until the rest are built, or show all six with the unbuilt ones disabled. Showing only two is the cleaner first build.
3. **Refresh interval.** The reference reads "Updated 2s ago". The interval should be chosen with the cost of producing the data in mind.
4. **Bucket size per window.** One minute for 15m and 1h is drawn. 6h and 24h need a coarser bucket so the chart stays readable, and the y-axis label ("/ min") has to follow.
5. **`busy` as an error.** It is counted as an error because it is the server refusing work. It is also a capacity signal, and could be left out.
6. **Notice dismissal.** Whether a dismissed notice stays hidden for the browser session, for a fixed time, or until the notice's text changes.
7. **Authentication.** The health check needs no credentials. This UI shows configuration, including file paths and the command line, and should not be reachable by everything that can reach the model proxy. Decided: the UI has a port of its own that no proxy routes to, on loopback by default, where it needs no token when the agent reaches only the proxy and nothing else on the machine (the conditions are in sidecar.md); a token in `INSPECT_SENTINEL_UI_TOKEN` turns sign-in on, and is required once the UI listens beyond loopback ([sidecar.md](sidecar.md), section 10).
8. **Where the code lives.** A new app in ts-mono alongside `apps/inspect` and `apps/scout`, or a package in this repository that depends on ts-mono's packages.

## Acceptance

- Overview and Configuration match the two reference files at 1360px wide in layout, spacing, type and color, using ts-mono's components and tokens.
- Both pages work in light and dark themes.
- Both pages remain usable at phone width: nothing is clipped and nothing forces the page to scroll sideways.
- The in-flight strip, the chart and the tables update in Live and hold still in Paused.
- The chart's window choice, legend isolation and hover readout work as described.
- Terminate, reject and errors are distinguishable without color.
- Configuration shows every setting with its source, groups them as listed, and the Changed filter shows only non-default settings.
- No file contents, header values, environment values or tokens appear anywhere.
- A failed fetch leaves the last data on screen with a clear message.
