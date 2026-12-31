# Health UI: Overview and Configuration

Implementation packet for the first two pages of the sentinel server's health UI, plus the shell they share. Status: design agreed 2026-12-20, not built.

This packet covers the UI only. It lists the data each page shows, but it does not design the endpoint that serves it or the server changes behind it. Those are the implementer's to design.

## What this is

A read-only web UI served by the sentinel server (the sidecar) that lets an operator see what the server is doing and how it is configured. It is served on a port of its own, `--ui-port`, which no proxy forwards. The port listens only on the server's own machine by default, where it needs no sign-in; a token in `INSPECT_SENTINEL_UI_TOKEN` turns sign-in on, and is required once the port listens beyond that machine. An agent can reach whatever the model proxy forwards, so the UI is never served under `/sentinel/` ([health-ui-plan.md](health-ui-plan.md), "Decided").

The UI takes no actions. Nothing on these two pages changes the server.

## In scope

- The shared shell: top bar with the trail and the tabs, notice band, footer.
- The **Overview** page.
- The **Configuration** page.

## Out of scope

Three more tabs and three detail pages are designed but not part of this packet: Calls, Samples & sessions, Tasks, and the call, sample and task detail pages. The Decisions page was added later and then folded into Calls (see "Decisions"), and so were the Calls page, of calls that ended only and with fewer columns (see "Calls"), and the Sessions page with a page for each session, which took the place of the reference's Samples & sessions and Tasks tabs (see "Sessions"). The sample page and the call page followed, each in a narrower form than first drawn (see "One sample" and "One call"). A Tasks tab came back later, for the tasks of the tasks folder and those evals register, with a page for each task and each of its samples (see "Tasks"). The top bar shows the reference's tabs. See "Open questions" for what to do with them in the first build.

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
| Window choice (15m, 1h, 6h, 24h), All / Changed | `SegmentedControl` | `packages/react/src/components/SegmentedControl.tsx` |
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

The shell is the same on every page: a top bar, an optional notice band, the page content, and a footer. The top bar and footer stay fixed and the content scrolls between them.

### Top bar

One row on a light background (`--bs-light`) with a bottom border.

- **Left:** the trail. A shield icon and "Sentinel", then where the page in view is, with a "›" between the parts: "Sentinel › Sessions" on a tab's own page, "Sentinel › Sessions › weather_report › Sample 4 › Call" on a call's. Every part but the last is a link, and "Sentinel" leads to Overview. A call opened from the Calls list is shown under it ("Sentinel › Calls › Call"); opened from its session or its sample, or at an address opened afresh, it is under its session, and under Calls where the server no longer holds that session. Where a call's page was opened from travels with the navigation in the browser's history entry, never in the address or in storage. A name too long for the window is cut with an ellipsis and shown whole in a hover tip, the parts in the middle first.
- **Right:** the tabs. The current tab, which is the one the trail starts at, has a tinted background and bold text. In a narrow window the tabs drop to a second line and scroll sideways.

The names in the trail are ones the pages already show, from the same answers the pages read: the trail asks the server nothing more.

### Title block

The page of one session, sample or call starts with one row over its list. At the left is its name, large, and directly beneath it one tight line saying what it is: "Eval session" and the eval's id, then "started" and "last active" times; for a sample its epoch, attempt and times; for a call whose it was (the session and the sample as links), the attempt and when it ended. At the right are the headline figures: Calls, Rejects, Terminates and Errors for a session, with State first for a sample; Outcome (with the reason where the call wasn't judged, and "check rejected" where it went ahead with a step rejected) and Judging time, for a call. A count of rejects, terminates or errors takes the chart's colour only where it is not zero. These pages have no way-back link: the trail leads back.

### Notice band

A full-width amber band directly under the header, with a warning icon, one line of text and a dismiss button at the right.

- It appears only on Overview and Configuration.
- It appears only while there is something to report. The one notice designed is the certificate expiry that `GET /health` already reports: "TLS certificate expires in 23 days, on Jan 9 2027".
- Dismissing hides it. How long it stays hidden is an open question.

### Footer

One slim row on a light background with a top border.

- **Left:** the count of the grid in view, and nothing else: "212 sessions"; "Showing 40 of 500 calls" with a link to clear the column filters, while a filter hides some; "Latest 500 of 1,912 calls" where the server has had more than it keeps, and "Latest 500 of 1,912 calls, and 37 older ones the sentinel rejected or stopped" where it lists older stopped calls after them; "50 of this session's 58 calls" on a session's page, not said to be the latest as an older stopped call can be listed where a later call is gone; "6 of 40 sample runs" on an eval's session where the server says how many it is to make; "First 128 of 140 checks" on a call's page. A hover tip says why the server keeps fewer. It holds no control of its own: what a list shows is chosen in its columns' filters. Overview and Configuration leave it empty.
- **Right:** the server's host name and listen address in monospace, the uptime as "Up 3d 4h", and the status chip. In a narrow window the host and address give way first, then the uptime.

**A list is as the reader left it.** Each list keeps its sort, its column filters and how far it was scrolled while the page is open, so opening a row's page and coming back shows the list as it was. Each list keeps its own: two sessions' call lists share nothing. The same holds for the search over a task's samples and for the Settings card's All or Changed choice. A reload starts every list again; a server that starts again clears none of it.

The status chip is the only signal of how the server is. It is green "Serving" when `GET /health` answers 200, red "Out of service" when it answers 503 (the record log has failed under `record_log_fallback: fail_closed`), and red "Unreachable" when the page can't read the server: at once where the status can't be read, and for anything else on screen once its update has failed twice in a row, so that one failed update among several doesn't turn the chip red and green again. There is no band and no other message for a failed update; a list keeps its rows, dimmed, and tells a screen reader they may be out of date. A change of the chip is announced to screen readers.

The pages read the server again every 5 seconds. There is no Live / Paused control and no "Updated 2s ago".

## Overview

The page answers three questions in order: how busy is the server now, what has it been deciding, and are its monitors and judge models healthy. Sections run top to bottom in that order.

### 1. In-flight strip

A single bordered row of three cells.

| Cell | Shows | Server state it counts |
|---|---|---|
| Judging | A fill bar and "14 of 60" | Calls being judged, as `max_agent_calls` counts them, against `max_agent_calls` |
| Generating | A count | Tries sent to the provider whose reply hasn't finished coming back (`awaiting_reply`) |
| Human review | A count | Calls whose judging waits for a person (`awaiting_review`) |

- The Judging cell takes most of the width; its bar stretches to fill the cell and never wraps.
- Judging can read more than the limit, such as "62 of 60": a reply is always judged, since the provider has already done the work, so replies can hold places past the limit for a while. The bar is then full; it never overflows the cell.
- Generating and Human review have no cap, so they are plain counts.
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
| reject | Orange dot, larger when a bucket holds more than one | Calls in which the sentinel rejected something: the whole turn, or one tool call of a reply whose others went on |
| errors | Dark triangle | Calls that failed: not judged with reason `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other`. The server refused the call, or the sentinel failed or ran out of time while judging it |

- The three marks differ in shape as well as color. Keep that.
- `terminate` must read as the most severe: it is the reddest mark. Do not give it extra decoration.
- The other not-judged reasons (`client_timeout`, `provider_error`, `cut_off`, `replaced_attempt`, `cancelled`, `result_under_review`, `expired`, `completed`, `terminated`) come from outside the server: the client stopped waiting, the provider failed, or the eval replaced, cancelled or ended the attempt. They are not errors here and are not drawn, unless the sentinel rejected a step of the call before it ended so, which is drawn as a reject.
- `unregistered` is a failure: the server answered a 400 to a request it was asked to handle, as after a server restart in the middle of an eval. `client_timeout` is not: the client stopped waiting, and the operator's own limit is `judging_timeout`.
- The marks were first drawn as links to the Decisions page filtered to that event. They are not links. The Calls page's Outcome column carries the same mark for each call the chart marks (see "Calls").

**Hover**

Hovering anywhere over the chart or lanes shows a dashed vertical line at that bucket and a small readout: the bucket's time, its call count, and any terminate, reject or error counts.

**Empty and quiet states**

- A window with no calls shows a flat line at zero and empty lanes.
- An empty lane is the normal, healthy state for terminate and errors.

**Failed calls, under the chart**

A block under the chart and the judging-time strip says which calls of the window failed, and why.

- Its heading reads "N of M calls failed (X%)", with the errors mark, where M is every call in the window. The block is red when N is not zero. With no failed call it reads "No failed calls" and is not red.
- Then one line for each reason, the most calls first: the reason in words, its count, and its share of all calls in the window ("<1%" for a sliver). An unreadable call is counted by its code, so each line says what could not be read: "unreadable: the body is not a JSON object". A reason of `other` reads "no reason given".
- Calls that ended not judged for a reason outside the server are listed apart, in a second block that is never red, headed "N ended for a reason outside the server", with the same line for each reason. It is left out when there are none.
- The words are the Calls page's (see "Calls"). The counts are the route's `not_judged`.

### 3. Judging time strip

Inside the same card, under the chart, sharing its x-axis.

- A label "Judging time" with a two-entry legend: p50 (a solid line) and p95 (the top of a shaded band), each followed by its value over the whole window.
- Across the window, wherever calls were judged: the p50 judging time per bucket as a solid line, and a soft band from it up to the p95.
- A bucket with no judged call has no judging time, and the strip draws nothing there, not a line at 0: a gap in the strip is a stretch with nothing judged, as the chart above it shows. The band has a left and a right edge, so a gap reads as one and not as a line that broke off.
- A bucket with judged calls and none on either side is a dot at its p50 with a tick up to its p95.
- A y-axis with two labels (the top value, and 0). The top is a round time a little above the window's highest p95, from steps close enough together (10, 20, 30, 40, 60, 80, 100 ms and so on) that the marks fill most of the strip's height, so that a rule that decides in milliseconds isn't flattened against the baseline.

### 4. Decisions

A card with one table, one row per stage the running sentinel watches, in the order a call reaches them. It says what the sentinel decided, whatever it is made of: a sentinel that is one rule with no monitors has every row here and none in Monitors.

| Column | Shows |
|---|---|
| Stage | The stage: `model_input`, `model_output`, `tool_call` or `tool_result` |
| Checks | Steps the sentinel judged at the stage |
| Proceed | Steps it let go on unchanged, those no protocol decided among them |
| Modify | Steps it changed |
| Reject | Steps it rejected. The heading carries the chart's reject mark, and non-zero values are bold. |
| Terminate | Steps where it stopped the sample or session. The heading carries the chart's terminate mark, and non-zero values are bold. |
| p50, p95 | Percentiles of the time it took to judge a step |

These figures are since the server started. They do not follow the chart's window. The chart counts calls; this table counts steps, of which a call has several (its request, its reply, each tool call of the reply and each tool result of the request), so the two don't add up to each other.

### 5. Monitors

A card with one table, one row per monitor instance in the running sentinel and stage it watches. A monitor function watches one stage, so a monitor has one row, but for a `MonitorGroup` whose functions watch several, which has one for each (see "The monitors route").

| Column | Shows |
|---|---|
| Monitor | The instance name, and the registry name, such as `security_rules/suspicion`, where it differs; two instances of one name are told apart by their path |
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

A sentinel with no monitors shows no table, and a line that says so.

### 6. Model roles

A card with one table, one row per judge model role.

| Column | Shows |
|---|---|
| Role | The role name, such as `monitor` |
| Model | The model the role resolves to |
| Calls | Judge calls made |
| Input, Output | Tokens billed, abbreviated (41.2M, 88K) |
| Connections | A bar and "9 / 10": connections in use against the limit, or the calls in flight alone where the limit adapts; roles sharing one pool say so |

Since the server started. See "The model roles route".

### 7. Endpoints

A card with one table, one row per endpoint monitors may call with `Host.fetch`.

| Column | Shows |
|---|---|
| Endpoint | The endpoint's name |
| Calls | Calls made |
| Errors | Calls that failed |
| p95 | 95th percentile call time |

If the server has no endpoints, omit the card. Since the server started. See "The endpoints route".

Model roles and Endpoints sit side by side, with Model roles taking most of the width, and stack on a narrow screen.

### The in-flight route

The in-flight strip reads `GET /api/in-flight`. Like the other routes, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`. Unlike `/api/configuration`, it is counted afresh on each request, since the page asks for it every few seconds; a `GET` that answers 200 is kept out of the access log, as `/api/status` is.

The answer holds five numbers and nothing else: no call, session, sample, eval or agent is named.

- `judging`: the calls being judged now, counted exactly as `max_agent_calls` counts them, so that the bar compares like with like. A call counts while its request or its reply is being judged, whether or not its client still waits. Up to three tries of one call sent at once (as an SDK retries) share one place; a client that sends the same call more often takes more. A call whose judging is waiting for a person doesn't count. Replies are judged past the limit, so this can be more than `max_agent_calls`.
- `running`: each try sent to the provider whose reply hasn't finished coming back. Tries are not merged into calls: a call its client sent three times at once counts three times here, though it takes one place in `judging`. A streamed reply stays in `running` until its stream ends.
- `human_review`: the calls whose judging is waiting for a person, whether at a question put to an eval or at a `human()` channel of the deployment's own.
- `awaiting_turn`: each try whose request or reply waits to be judged until another call of its run has been. A run's calls are judged one at a time (design/sidecar.md, "A turn"), so a sample whose eight agents call at once has one call in `judging` and seven tries here. Tries are not merged into calls, as in `running`. A try that waits takes no place in `judging`, so the limit never counts it. The route answers with it; the strip doesn't show it yet, and is to when the app in ts-mono is next changed.
- `max_agent_calls`: the limit in force. It is always a number of at least 1; the server has no setting for no limit.

**Where the counts come from.** From what the server already keeps to do its work, not from counters of their own that could drift: `judging`, `human_review` and `awaiting_turn` from the record of judgings in progress that the server checks each new request against `max_agent_calls` with, and `running` from each try it holds until its reply is handed over. So every call counts, whether or not an eval names it. The state names in the table above are those `request_result` reports to an eval, which exist only for calls an eval names; the counts are the same states for every call. A call approved by a person and waiting for the eval to send it again (`awaiting_resend`) is in none of the four.

**Cost.** Reading the counts takes no lock and waits for nothing, so polling never holds up a call. The four are read together in one step, with nothing awaited, so they describe one moment. A try whose reply never comes, and that the proxy never reports as cut off, stays in `running` until the server drops it after the sample expiry. A try that outlives the sample expiry leaves `running` then, even if its reply arrives later.

### The calls route

The Calls chart and its legend read `GET /api/calls?window=1h`. Like the in-flight route, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, counted afresh on each request, and a `GET` that answers 200 is kept out of the access log. `window` is `15m`, `1h`, `6h` or `24h`; left out, it is `1h`. Any other value, an empty one included, or `window` given more than once, is refused with a 400 and `{"error": "..."}`, as the sign-in refusal is worded.

**What is counted, and when.** A call is counted once, when it ends, in the bucket it ended in, and its outcome with it. So a call and its mark always fall in the same bucket, and a bucket's `terminate`, `reject` and `errors` are never more than its `calls`. A call still being judged, sent on, or waiting for a person isn't counted yet: the in-flight strip shows those. One a person takes an hour over is counted in the bucket of the hour it ended in.

"Ends" is the moment the record log writes the call's `end` entry, whether or not the server writes a record log: each try of an eval's call, and each exchange of a call no eval names, once it has been settled and no judging of it still runs. So the counts are the record log's `end` entries, but for `discarded` ones, and the chart can be checked against the log. What this means for tries:

- A call its client sends again is counted again, as each try has its own `end`: one refused as `busy` and then sent again and judged is two calls, one of them an error. The chart counts what the server was sent; a busy spell shows as more calls, not fewer.
- A try that joins a call already paused for a person isn't another call: the paused call is one, however many times it is sent, and is counted when it ends.
- A try left behind by another try of its call that was decided after it began, which then asks nobody since its call has ended, is `discarded` and isn't counted: the decided try is the call.
- An Inspect retry has an `x-irid` of its own, so it is another call.
- A reply that arrives for a request the server no longer keeps (it keeps one for `--sample-expiry` from when it was sent on) has an `end` of its own in the record log, and is a call. But for a try of a call a person was asked about, as one closed as expired while the provider took its time, it isn't another call: the paused call's own end counts it.

Each call is counted under at most one of the three, the first that holds: `terminate` by its outcome; `errors` by a reason not judged of `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other`; `reject` by its outcome, or by the sentinel having decided `reject` of any step of it. The last is a rule of the chart's own: a reply with one tool call rejected and another let through goes on without the rejected call, so `request_result` and the record log's `end` entry give it the outcome `proceed`, and its `stage` entry has the `reject`. To someone watching the server it is a call the sentinel rejected something in, so the chart says so; the Decisions table counts the rejected tool calls themselves. Every other outcome or reason is a call and nothing more. A call refused because a sentinel had already ended its run is decided `terminate`, as `request_result` reports it, so an agent that keeps calling after a terminate adds a `terminate` mark for each call.

**Buckets.** Each window has its own bucket size, so the chart has 60 to 96 points whatever the window:

| Window | Bucket | Buckets |
|---|---|---|
| `15m` | 15 seconds | 60 |
| `1h` | 1 minute | 60 |
| `6h` | 5 minutes | 72 |
| `24h` | 15 minutes | 96 |

This settles open question 4. The 15m window's buckets are 15 seconds rather than the minute drawn, since 15 points would make a poor line; the app scales a bucket's count by `60 / bucket_seconds` for the "/ min" axis, or labels the axis by the bucket. Buckets start on whole multiples of their size in UTC, such as 12:05:00 for 5 minutes, so the x-axis labels read cleanly. The buckets come oldest first, with none missing, and the last is the one now falls in, counted so far: it is partial, and the chart should not read its dip as a fall in traffic. So a window spans its buckets less what is yet to come of the last.

**Shape.** `window`, `bucket_seconds`, `since`, the window's totals `calls`, `terminate`, `reject` and `errors` (the sum of its buckets', for the card's title and the legend buttons), its `judged`, `judging_p50` and `judging_p95` (see "Judging time" below), and `buckets`, each with its `start` in UTC, the same four counts, and its own `judged`, `judging_p50` and `judging_p95`. Last comes `not_judged`: the calls of the whole window that were not judged, counted by why.

| Field of a `not_judged` entry | What it is |
|---|---|
| `reason` | Why the calls were not judged: one of the server's own fixed words, or `other`. |
| `unreadable_code` | For the reason `unreadable`, the code that says what couldn't be read (see "Calls"). Each code is counted apart. `null` for any other reason. |
| `count` | How many calls of the window. |
| `failure` | Whether the reason is a failure, one the errors lane counts. Where it is false, the calls ended for a reason outside the server. |

There is one entry for each pair of reason and code that has a call in the window, the failures first and then the most calls first. The list is empty where every call was decided. The counts of its failures add up to the window's `errors`.

**Since the server started.** The page says so in a hover tip on each table card's title, not in a line of text; the footer shows the uptime. The counts are kept in memory from when the UI's listener is built, as the server starts, and are lost when it stops. `since` says when counting began. A bucket that ends before it holds zeros that mean nothing, and the one it falls in is counted only from it; the app should draw the time before `since` as no data, not as a line at zero.

**Memory and cost.** The server keeps the counts in buckets of 15 seconds, 5,760 of them for 24 hours, in a ring: five fixed arrays of 5,760 eight-byte integers (the four counts, and which 15 seconds each slot holds now), 230,400 bytes, and the judging-time bins below, 62 four-byte counts for each slot, 1,428,480 bytes: 1,658,880 bytes in all, set aside when counting starts. A slot more than a day old is reused by the next call to land in it, so the memory never grows, however busy the server is. A window's buckets are added up from these when asked. Counting a call is a few integer operations on those arrays, with nothing awaited and no lock, so it cannot fail, hold up the call, or change how it ends; it is not wrapped in a handler of its own, as nothing in it can raise. The `not_judged` counts are kept apart: for each pair of reason and unreadable code, one more array of 5,760 four-byte counts, 23,040 bytes, set aside when the first such call ends. At most 64 pairs are counted, more than the reasons and codes there are, so this adds at most 1,474,560 bytes. A server with no `--ui-port` has no recorder and counts nothing.

**Clocks.** Buckets are placed on the wall clock, as the chart labels them, but measured from the moment counting began on the monotonic clock, so a change to the wall clock while the server runs, as a time sync steps it, neither moves nor mixes them; the labels can drift from the wall clock by as much as it was stepped. The monotonic clock never goes back; were it to, a call would be counted in the latest bucket counted. The monotonic clock doesn't advance while the host is suspended, so after a resume the buckets' times lag the wall clock by the time it was suspended, until the server restarts.

**Never kept.** Nothing names a call, session, sample, eval or agent: the recorder is told only how each call ended, and keeps only counts. The reasons and codes it counts by are the server's own fixed words; an unreadable call's detail is not kept here. It is not the record log and does not depend on it.

**Judging time.** The judging-time strip (section 3) needs p50 and p95 per bucket, which can't be added up from percentiles, so for each 15-second slot the server keeps a fixed histogram of judging times, added up bin by bin into a window's buckets, and reads the percentiles from the sum. The window's own `judging_p50` and `judging_p95` are read from all its buckets' bins added up, not from the buckets' percentiles.

- *The measure* is the `judging_time` the call's `end` entry has, which `request_result` reports: the time the sentinel spent judging the call's request and reply while its client waited, taken from where the `end` entry takes it and not timed again. It is not a monitor's working time (section 5), which is each monitor's own. For a call an eval follows that was answered "pending review", the person's time, and any judging after it, is not in it, so a person's time is never judging time there; the tries that joined such a call add the time they were judged for. A wait at a `human()` channel of the deployment's own is in it, as the client waits on the call meanwhile, as it is in the `end` entry.
- *The calls that count* are those decided, with at least one step judged. A call not judged has none, whether it failed, which the errors lane shows, or ended for a reason outside the server, as one that was cut off. Nor has a call decided without any step of it judged, whatever its `end` says it took: one refused `terminate` because a sentinel had already ended its run, whose `end` has a judging time of 0, or one whose judging was stopped short of a step, as at a person's channel that its ended run never asks, whose `end` has the time it took until then. A call whose request was judged and which its run's end then decided `terminate` counts, with its request's judging time. A call paused for a person counts once, when it ends, with the time above. `judged` says how many calls the percentiles are of, in each bucket and in the window, so the app can tell a bucket with calls but none judged, or a percentile of only a few calls.
- *Bins.* 62 of them: under a millisecond, then ten a decade, evenly spaced on a log scale, from a millisecond to 1000 seconds (edges at 10^(k/10) seconds for k from −30 to 30: 1, 1.26, 1.58, 2.0, 2.5 ms and so on), then 1000 seconds or more. That covers a rule that decides in microseconds to a judge model that takes minutes, past the default `judging_timeout` of 600 seconds. A bin holds its lower edge and not its upper. A time that isn't more than 0, as a negative one or NaN, which the server never measures, falls in the first bin, and infinity in the last: the bin is found by a binary search on the constant edges, with nothing to raise.
- *Percentiles.* Of `n` judged calls the p-th percentile is the `k`th smallest time, `k = ⌈p·n⌉`. The server knows its bin from the counts, and places the rank `p·n` in it by geometric interpolation from the bin's lower edge `a` to its upper `b`, as `a·(b/a)^f` for the fraction `f` of the bin's calls the rank passes, as though the bin's times were evenly spread on the log scale the bins are; a steady time is so read near the middle of its bin, not toward its top. The first bin starts at 0, where a log scale can't, so there it is linear, `f` milliseconds. The value lies in the same bin as the exact percentile, and each edge is 10^0.1 ≈ 1.259 times the one before: it is within a factor of 1.259 of the exact value (at most 26% above it or 21% below), and under a millisecond within a millisecond of it. The last bin has no upper edge, so it reads as 1000, a floor. A bucket or window with no judged call has `null` percentiles, not 0, and the strip should draw no point there.
- *Memory.* The bins are one array of 5,760 × 62 four-byte unsigned integers, 1,428,480 bytes. Four bytes are enough: a bin of one slot would overflow only at over four billion calls in 15 seconds. Counting a call's time is one more integer added, in the same step as the counts; a slot reused after a day has its bins cleared with its counts. Reading the 24h window adds up the bins of every slot that has calls, at most 5,760 × 62 additions: about 12 ms with every slot holding calls, on a developer's machine, and far less for the shorter windows or a quieter day.

### The decisions route

The Decisions table reads `GET /api/decisions`. Like the calls route, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, counted afresh on each request, and a `GET` that answers 200 is kept out of the access log. It takes no query.

**Rows.** `stages` has one for each stage the sentinel watches, in the order `model_input`, `model_output`, `tool_call`, `tool_result`, whether or not a step of it has been judged. A stage nothing in the sentinel watches has no step and no row. The sentinel doesn't change while the server runs, so the rows are fixed when counting starts.

| Field | What it is |
|---|---|
| `stage` | The stage. |
| `steps` | Steps the sentinel judged at the stage: `proceed + modify + reject + terminate + undecided`. |
| `proceed`, `modify`, `reject`, `terminate` | Steps by the action of the sentinel's decision, as the handler is given it: the root protocol's, so an `escalate` nothing handled is a `terminate`. |
| `undecided` | Steps the sentinel judged without any protocol deciding, as under `observe_only`, which go on unchanged. The table adds them to Proceed. |
| `judging_p50`, `judging_p95` | Percentiles of the time the sentinel took to judge a step, in seconds, read from the same 62 bins and in the same way as the calls route's judging time; `null` where `steps` is 0. Unlike a call's judging time, a step's includes any time a person took to answer. |

**Where the counts come from.** The handler counts a step where it marks it judged, which is where the record log's `stage` entry says so: once the sentinel has run on it to its end, unless the step's attempt was stopped meanwhile. A step whose judging raised, was cancelled, or ran out of time is not counted; the Calls chart's errors lane has the call. It keeps counts only: no step, call, explanation or message. For each stage it holds five integers and 62 bins, fixed when counting starts.

`since` says when counting began, as for the calls route.

### The monitors route

The Monitors table reads `GET /api/monitors`. Like the calls route, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, counted afresh on each request, and a `GET` that answers 200 is kept out of the access log. It takes no query.

**Rows.** One for each monitor instance of the running sentinel at each stage it watches, in configuration order and then in the order of the stages, whether or not it has run. A monitor function watches one stage, so a monitor is one row; a `MonitorGroup` whose functions watch several stages is a row for each, since each run is of one step at one stage, and a failure at `tool_call` is not one at `model_output`. The sentinel doesn't change while the server runs (tasks registered at runtime add no monitor), so the rows are fixed when counting starts. They are found from the instances the server was given, as the Configuration page's sentinel tree finds each node's kind and stages, and named as the tree names them. A monitor given alone to a protocol's param, as in `threshold(suspicion())`, has a row, and is a node of the tree, though the `start` entry records it as the param's value. A row is keyed by the instance's path, as the record log names it (`outer/suspicion`), so two instances of one registry name, or of one instance name in different places, are counted apart. Two entries at the same path and stage, as one name under two params of one protocol, are one row; where they are two different monitors, the path tells neither, and their runs aren't counted. A monitor that a protocol builds for itself and runs, not given to it, isn't a row and isn't counted. Nor is its score read: the UI reads a score only of a report it counts or shows, so such a monitor costs what it does without the UI. Which instance ran at a path is told by the runner's note of its `id()`, kept for the step and compared with the `id()` of the configured instance. An id is enough, and no reference is kept, because the configured instance lives as long as the server does: no other object can have its id meanwhile, and a monitor made for one run is freed as soon as it would be without the note. A protocol that renames the monitors it was given, or runs them under a context other than its own, runs them at paths that have no row: their rows stay at zeros, and those runs aren't counted, as with a monitor it builds for itself. A run is counted under a row only where the monitor that ran is the very instance the configuration has at that path: a protocol may run a monitor under a name it makes from the request, which may be the name of another row, and such a run is counted under no row, even where both monitors are of one factory. The runner notes, for each step, the instance it ran at each path, and the counting reads that.

Each row has `name`, `path`, `registry_name` and `stage`, and:

| Field | What it is |
|---|---|
| `runs` | Runs of the monitor's functions at the stage, however they ended: `reported + abstained + failed + cancelled`. |
| `reported` | Runs that returned an observation: the record log's `reported` entries for the monitor. |
| `abstained` | Runs that returned None. The record log has an `abstained` entry only for one that called an endpoint, so the runner tells the counter of each (see "Where the counts come from"). |
| `failed` | Runs that raised, which the runner recorded as failed: the record log's `error` entries. A cancellation, an error raised while being cancelled, a limit of the eval reached while it ran, and a bug the runner itself detects, such as returning a `Decision`, are not failures; the last two end the step and are not counted at all, as nothing records them for the monitor. |
| `cancelled` | Runs cancelled before they finished: as a sibling decided `terminate` or raised, or the judging ran out of time or its client went. The record log's `cancelled` entries. |
| `working_p50`, `working_p95` | Percentiles of the working time of the runs that finished, reported, abstained or failed, in seconds: the `working_time` the runner measures for the record log, less any time waiting for a person, not timed again. A cancelled run isn't in them: its time was cut short, and for a `MonitorGroup` the runner's time for it spans the functions that ran before it, which have their own. Read from the same 62 bins and in the same way as the judging time, so within a factor of 1.259 of the exact value; `null` where no run finished. |
| `mean_score` | The mean of the scores counted in `scores`; `null` where there are none. |
| `scores` | Ten counts: how many reports scored in [0, 0.1), [0.1, 0.2) and so on to [0.9, 1.0], 1.0 in the last. A report's score is its `suspicion`, and a structured one's its highest dimension, as `threshold()` reads it. |
| `out_of_range` | Reports whose score was below 0 or above 1, which `scores` and `mean_score` count as 0 or 1, the end they passed, or that wasn't a number, which they leave out. An observation's own validation allows any finite number, so a monitor that scores 0 to 10 shows here, and its histogram and mean are of its scores brought into 0 to 1; one that isn't a number can be made only by bypassing that validation. |
| `last_failure` | The last failed run: `exception`, the class name of what it raised, such as `TimeoutError`, cut to 100 characters (the name is whatever the monitor's code named the class, so it is the monitor author's text, not the server's), and `at`, when it raised, in UTC, as the record log's entry for it has it; `null` if none has failed. |

`since` says when counting began, as for the calls route.

**Never sent.** No exception's message or traceback, which can hold what the agent sent, a judge's reply, or a secret; no explanation, metadata or score of any one report; nothing that names a call, session, sample, eval or agent. Only counts, and the class name and time of one failure per row.

**Where the counts come from.** From what the runner records of each run, where the server's recorder is handed it, as the calls chart counts the record log's `end` entries: a report, a failure and a cancellation each come to the recorder already, with the times the record log writes. The one thing the recorder isn't told is a function that returned None without calling an endpoint, which the record log has no entry for, so the runner has one small hook: a recorder that is a `NoReportRecorder` is told of every function that returned None, after any `abstained` record of it, with its times and no calls. It is optional, as `AbstainedRecorder` is, so the record log's recorder, and inspect_ai's, are called as before; it adds no `try` around a monitor, and is called only after the runner has classified the run, so it cannot change a run's outcome. While the UI counts, each step's recorder is wrapped in one that hands every record on, as it would have been handed, and then counts it (it is every recorder protocol the recorder it wraps is, handing on `no_report` too to one that takes it; a record the wrapped recorder raises on fails the layer as it would unwrapped, and is not counted), so the record log and every outcome are as they would be without counting. A server with no `--ui-port` has no wrapper and counts nothing; the runner's only added work then is one type check for each function that returns None.

**Memory and cost.** Fixed when counting starts: for each row, four counts, a sum and a count for out-of-range scores, the class name, of at most 100 characters, and time of the last failure, 62 eight-byte counts of working time and 10 of scores, 576 bytes of arrays; a sentinel of ten monitors, 5,760 bytes. Eight bytes, as these counts never start again while the server runs. Counting a run is a dictionary lookup and a few integer additions, with nothing awaited and no lock; it is written so that nothing in it can raise, as a recorder that raises would fail the step. A report's score is read once, as the report is recorded, and only while the UI is served: one pass over a structured score's values for its highest, of which one number is kept, shared by this table and the call's steps. No score is copied, and a server with no `--ui-port` reads and keeps nothing of a report beyond what it did before the UI. The table's bins take that number within their range; the call's page shows it as it was reported, so an integer `7` is `7` there and out of range here. A run of a path or stage that has no row is not counted. Reading the route reads the percentiles from each row's bins, 62 additions a row.

### The model roles route

The Model roles table reads `GET /api/model-roles`. Like the monitors route, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, counted afresh on each request, and a `GET` that answers 200 is kept out of the access log. It takes no query.

**Rows.** One for each judge model role of the server's host, in the order `/api/configuration`'s `model_roles` lists them, whether or not it has been called, with its `role` and `model` named as there. The roles don't change while the server runs, so the rows are fixed when counting starts. With no role configured, `roles` is empty. A host other than the server's own, as one given from Python, isn't counted: `roles` and `other` are `null`, as `model_roles` is in the configuration.

| Field | What it is |
|---|---|
| `calls` | Calls made through the role: each `generate` a monitor or protocol asked of it, counted once it has ended, however it ended, even one that raised before reaching a model, as for a provider that doesn't exist or is missing its API key. A call inspect_ai retried inside itself counts once; one answered from inspect_ai's cache counts. `input_budget` and `count_tokens` are not calls. |
| `failed` | Calls that raised, as when the provider refused them, inspect_ai gave up retrying, or the model couldn't be reached. They are among `calls`. A call cancelled, as when a sibling decided `terminate` or the judging ran out of time, is not a failure. |
| `input_tokens`, `output_tokens` | The tokens billed for the role's calls, as inspect_ai counts them: the very usage the host already reads for the record log's `judging_usage`, so the two agree. A reply from inspect_ai's cache, and a call that failed before the provider billed it, add none; a call cancelled after it was billed adds what it was billed, as in the record log. Some providers count tokens read from or written to their prompt cache apart, and those aren't added. |
| `connections` | The calls in flight now in the role's connection pool, whichever role made them, or a monitor naming a model in the pool with `model=`: those the host has begun and not ended. |
| `max_connections` | The pool's limit: the fixed one the operator set; or, where the pool neither adapts nor sets one, the provider's default, which inspect_ai gives it, read once as counting starts; or `null` where the pool adapts its limit, or the provider's default can't be read. |
| `adaptive_max_connections` | The most connections the pool may adapt up to, or `null` where it doesn't adapt. |
| `pool` | The role's connection pool, numbered from 1 in the order of the roles. Roles of one number share one pool and one limit, as models of one provider's account can. |

`other` adds up, in `calls`, `failed`, `input_tokens` and `output_tokens`, the calls that named a model with `model=` rather than a configured role, or a role that isn't configured, whatever the model, a call that named neither and found no `monitor` role included: they are counted, never by the model's name, so the names a monitor's code chooses add no row. `since` says when counting began, as for the calls route.

**Where the counts come from.** The host counts each call itself, in the one place it already reads what the call was billed: a call is counted in flight as the host begins it and counted, with what it was billed, as it ends, however it ended. A call whose model can't be resolved ends failed before it begins, and is never in flight; it raises just as it would without counting. `connections` is that count of calls begun and not ended, not read from inspect_ai's pool: inspect_ai keeps its pools in a registry it doesn't make public, which a deployment may replace with one shared between processes, and an adaptive pool's limit of the moment is held only there. So a call waiting for a free connection counts, and `connections` can pass `max_connections` while calls queue; where the pool adapts, the app shows the calls in flight without a limit of the moment. A pool is named only by its number: inspect_ai's key for it is made by the provider from its account, and can hold the account's id or the provider's address.

**Never sent.** No prompt, reply, error message, header, API key, base URL or the pool's key; nothing that names a call, session, sample, eval or agent. Only counts, and each role's name and model, as the configuration already shows them.

**Memory and cost.** Fixed when counting starts: four counts for each role and for `other`, and one for each pool. A server with no `--ui-port` counts nothing: the host has nowhere to count and checks only that. Counting a call is a dictionary lookup and a few integer additions as it begins and ends, with nothing awaited and no lock, and nothing in it can raise; each call's pool key is read once, as the host has always read it for the call's settings. What is written to the record log is as it would be without counting.

### The endpoints route

The Endpoints table reads `GET /api/endpoints`. Like the monitors and model roles routes, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, counted afresh on each request, and a `GET` that answers 200 is kept out of the access log. It takes no query.

**Rows.** One for each endpoint of the server's host, in the order `/api/configuration`'s `endpoints` lists them, whether or not it has been called, with its `name` as there. The endpoints don't change while the server runs, so the rows are fixed when counting starts. With no endpoint configured, `endpoints` is empty, and the app omits the card. A host other than the server's own, as one given from Python, isn't counted: `endpoints` is `null`.

| Field | What it is |
|---|---|
| `calls` | Calls made to the endpoint: each `Host.fetch` a monitor or protocol made, counted once it has ended, however it ended, as the record log writes one entry of a run's `fetches` for it. A call the host sent again, as the endpoint's `max_retries` allows, counts once, whatever its attempts. A call the monitor got wrong however the endpoint is configured (a `timeout` that isn't positive, a header that belongs to the host, a parameter the URL already has, or a body that can't be sent as JSON) raises before any request, isn't written to the record log, and isn't counted. |
| `errors` | Calls that raised a `FetchError`, whatever its `kind`: `method_not_allowed`, raised before any request is sent; `connection`; `timeout`, even where an earlier attempt returned a status; and `too_large`. They are among `calls`. A response returned is not an error, whatever its status, as a 404, or a 503 after the retries were used up: `fetch` returns a status rather than raising it, for the monitor to judge, and the record log writes it as a status, not an error. A call cancelled, as when a sibling decided `terminate` or the judging ran out of time, is not an error. |
| `p50`, `p95` | The median and 95th percentile time of the calls that were sent and returned or raised, in seconds, from the monitor's call to `fetch` until it was answered, with every retry and every wait before one, as the monitor waited for it and as the record log writes a fetch's `time`. Read from bins of time, ten a decade from a millisecond to 1000 seconds, as the judging time is, and so within a factor of 1.26 of the exact value; a time under a millisecond reads as under a millisecond, and one of 1000 seconds or more as 1000. `null` where no call was sent and returned or raised. A cancelled call's time is not counted, as it didn't finish, and nor is that of a call refused before any request was sent, as for a method not allowed (its `FetchError` has no attempts), so that many refusals can't make an endpoint look fast; it is still a call and an error. |

A call naming an endpoint the host doesn't have raises `unknown_endpoint` and is counted nowhere: it has no row, nothing was sent, and counting it under the name would let a monitor's code add rows. `since` says when counting began, as for the calls route.

**Where the counts come from.** The host counts each call itself, in the one place every call to an endpoint passes through, around the call to its endpoints: it reads a monotonic clock as the call begins and, as it ends, counts it by how it ended, as the runner records it for the record log: returned, raised a `FetchError`, or cancelled. Anything else raised, as a `ValueError`, is neither recorded nor counted. Each exception is raised as it would be without counting, unchanged.

**Never sent.** No URL, with or without `${NAME}` replaced, no header's name or value, no environment variable's value, no query, no request or response body, no status and no error's message, which names the URL as written; nothing that names a call, session, sample, eval or agent. Only counts and times, and each endpoint's name, as the configuration already shows it.

**Memory and cost.** Fixed when counting starts: for each endpoint, two counts and 62 eight-byte counts of time, 496 bytes of array. A server with no `--ui-port` counts nothing: the host has nowhere to count and checks only that. Counting a call is at most two readings of the clock, a dictionary lookup and a few integer additions, with nothing awaited and no lock, and nothing in it can raise. What is written to the record log is as it would be without counting. Reading the route reads the percentiles from each row's bins.

## Decisions

There is no Decisions page. It listed, one row per step, the steps the sentinel rejected or ended a run at and the calls it failed to judge, and every one of those rows was a step of a call the Calls page also lists. Two tabs for one list read as two things, so the Calls page took its columns (see "Calls"): whether a call was stopped, the step it was first stopped at, who decided, how many steps were rejected and the highest monitor score. Each step, who decided it and each monitor's score are on the call's own page (see "One call"). The old `#/decisions` address opens Calls, and the server has no `GET /api/decisions/recent`.

What was given up: one row per rejected step, as a call with two rejected steps is one row that counts 2; and the rows that outlived their call, as the events were held apart from the calls. The Overview's Decisions table and its route (`GET /api/decisions`) are as they were.

## Sessions

The page answers: who is this server judging calls for, and how is each going? It lists sessions. A **session** is an eval running one task, or an agent no eval names; its type is `eval` or `agent`. Its tab reads "Sessions" and sits after Overview. It took the place of two earlier pages: "Tasks", which listed the tasks the server held, and "Samples & sessions", which listed samples and agents' sessions side by side. The tasks an operator registers beforehand, in the tasks folder, moved to the Configuration page, and later to a Tasks page of their own (see "Tasks").

One list that fills the window, one row for each session, the one that started latest first. That order never changes for the sessions held, so rows don't move as the page updates.

| Column | Shows |
|---|---|
| Name | An eval: the task it runs, or "task name hidden" where the server left the name out. An agent: "agent" and 8 hex digits, as "agent 997d1260" |
| State | `active`, after a green dot, where something of it is in progress now; `idle` otherwise |
| Type | `eval` or `agent` |
| Eval | The eval's id; "id hidden" where the server left it out; a dash for an agent |
| Samples | How many samples the eval's task has; a dash for an agent |
| Calls | How many of its calls ended |
| Rejects, Terminates, Errors | How many of those the sentinel rejected or rejected a step of; stopped the sample or session at; that failed, as the Calls chart's errors lane counts them. A call is counted in one of the three at most, by the Calls chart's rule |
| In progress | An eval: the runs of its samples in progress now. An agent, and an eval running a task of the tasks folder (whose runs the server doesn't count): its calls waiting for the model's reply now |
| Started | When the eval registered its task, or the agent's first call ended |
| Last active | When a call of it last ended; a dash before the first |

The list shows every session. To see only the active ones, those with something in progress now, filter the State column, which offers `active` and `idle` to pick from. Every column sorts and filters, as on every list.

**What is listed.** Every session the server has seen since it started, of those it still holds. An eval is listed from the moment it registers its task, before any call. An agent is listed from the first of its calls to end. A task of the tasks folder is listed only once an eval runs it: the eval registers nothing for it, so its session begins at the first call of it to end.

**Opening a session.** A row opens the session's own page: a title block (the name; what it is, the eval's id and when it started and was last active; and its calls, rejects, terminates and errors), over one list. For an eval the footer says how many runs of its samples have had a call end, "of" how many there are to be where the server sends that total (`sample_runs`, below): "6 of 40 sample runs". Where older samples have made way it says "Latest 4 of this session's 6 samples", leaving the total out where the count may hold a run twice (`recounted`). What is in progress is not in the title block: the list keeps its In progress column, and on an eval's page a sample still running reads "open", with a green dot, in the State column, which stands second.

- An eval's page lists its samples that have had a call end, the one that started latest first: the sample's id, its epoch, the number of the latest attempt at it, its calls, rejects, terminates and errors, its judging time added up, when its first call ended and when its last did, and its state (`open`, `terminated` or `finished`). The attempt and the state are the run's own, read from what the server judges from and never worked out from how the sample's calls ended. The server holds one run for a sample, which says the number of the attempt it is at, whether a sentinel ended that attempt, and whether the eval ended the sample. A row reads that run each time something happens to it: as each of its calls ends, as each request of the sample reaches its run, which is where a later attempt begins, and as the eval ends the sample. The read is a look and nothing more: it renews no run and drops none, the sample's or any other's, so that a server with the UI answers every request as one without it does, and keeps what it keeps. A run past its expiry that the server hasn't dropped yet reads as not held. It reads `terminated` where a sentinel ended the attempt the run is at, whether or not the eval ended the sample after; otherwise `finished` where the eval ended the sample; otherwise `open`. So the row can't disagree with what the server does with the sample's next request: a call sent before the sentinel ended the attempt may end after in any way, and the sample stays `terminated`; a later attempt begins `open`, from the moment the server begins it, whether or not a call of it has ended; a call of an earlier attempt that ends late, or a request of a later attempt that arrives after the eval ended the sample, which the server refuses, changes neither. A sample is one row whatever attempts are made at it, and the row a call of an earlier attempt makes shows the attempt the run is at. A sample the eval ended before its first call was counted reads `finished` from its first row on, for as long as the server remembers the ended run. Where the server holds a row's run no longer, the row keeps what it last read, and a new row shows the attempt its call names and reads `open`. Two samples whose ids are whole numbers too long to print are still two rows: such an id is told by a digest of the whole number, never by a part of it, and never reads as any text id. A row is one sample of one eval: a run id that another eval or another sample uses again gets a row of its own. The server keeps one run for a sample uuid of an eval, so the eval's end is of every row of that run: an eval that used one uuid for two samples, which Inspect doesn't, ended both.
- An agent's page lists its calls that ended, newest first, in the Calls page's columns.

A sample's row opens the sample's page, and a call's row the call's page (see "One sample" and "One call").

**A session no longer available.** A session's page is addressed by the number the server gave the session (below). Where the server holds no session of that number, because it made way for newer ones, the page says that the session is no longer available; the trail leads back to the list. That is a page, not an error. A server that starts again numbers from 1 again. So every answer that gives or reads a number sends `since`, and it is the same instant in all of them: the sessions list, the calls that ended, and the answer for one session. The app keeps the `since` of the lists it last read, which are where a number on screen came from. An answer for one number that comes from a server that began at another time is shown as not held: a page left open across a restart never shows another session under the old number. Once any list is read from the new server, the app takes its `since` and drops what it held of single numbers, so the rows of the new lists open the new server's pages. An address opened afresh after a restart, as one typed in or opened from a row of the new lists, shows whatever the new server gave that number, and the header's "Started" then shows a time after the restart. Going back to an address opened before the restart still shows it as not held: that visit was to the old server's page, and Back never turns it into another's.

### One sample

A sample's row on an eval's page opens the sample's own page: a title block over one list.

The trail leads back to the eval's session, by its name, or to the list of sessions where the server no longer holds the session. The title block has the sample's id; beneath it its epoch, the latest attempt at it, and when its first call and its last ended; and at the right its state, its calls, rejects, terminates and errors, each as its row on the session's page has it. Its judging time added up stays on that row.

The list is the sample's calls that ended, every attempt together, newest first, in the Calls page's columns without Type and Session, which would say the same of every row. Each row opens the call's page. Where the server holds fewer of the sample's calls than the sample has had, the page says how many it still holds.

The page is addressed by the number the server gave the sample's row, as a session's is by its session's, and reads `GET /api/sample?number=N`, under the rules of the session route: one `number` of 1 to 12 digits and at least 1, anything else 400; a number the server holds no sample of answered 200 with `sample` null and no rows, which the page shows as a sample no longer available. A sample whose row made way and then had another call is a new row with a new number, so a link kept from before leads to that page.

**Shape of `/api/sample`.** `since`, as the sessions list's; `sample`, as a session's page gives it, or `null`; `session`, the eval's session as the list gives it, or `null` where the server no longer holds it; and `calls`, each exactly as the recent calls route gives it. It sends nothing the session's page and the Calls page don't.

### The sessions routes

The list reads `GET /api/sessions`, which takes no query. A session's page reads `GET /api/session?number=N`. Like every route here, each is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, read afresh on each request, and a `GET` that answers 200 is kept out of the access log.

**A session's number.** The server numbers sessions from 1 as it first sees each, and never uses a number twice while it runs; it starts from 1 again when it starts again, which `since` tells apart. The number is all a page's address and the session route's query hold: never a session's name, a digest, a run's uuid, an eval's id or a token. `number` must be given once, as 1 to 12 digits and at least 1; anything else is answered 400. A number the server holds no session of is answered 200 with `session` null and no rows.

**Shape of `/api/sessions`.** `since`, when keeping began; `capacity`, the most sessions held of each type, 250; `total`, how many sessions there have been since; and `sessions`, the one that started latest first, each with:

| Field | What it is |
|---|---|
| `number` | The session's number. |
| `kind` | `eval` or `agent`. |
| `named_by` | `eval`; or, for an agent, `header` where its caller named it in the run header (`agent_session_header`), `opening` where nothing named it and it is known by how its conversation opens. |
| `session` | For an agent, 8 hex digits cut from a SHA-256 digest: of the name the caller sent, or of how the conversation opens. `null` for an eval. |
| `eval_id` | For an eval, its id; `null` where it is anything but 1 to 128 letters, digits, `_`, `.`, `:` and `-`. |
| `task` | For an eval, the task's name. A registered task's: `null` where it is anything but 1 to 128 letters, digits, `_`, `.`, `:`, `/`, `@`, `+` and `-`, or reads as a file's path (it starts or ends with `/`, or has `//` or a `..` part). A task of the tasks folder is checked the same way here, though the Tasks page lists the operator's own names as written. |
| `samples` | For an eval, how many samples its task has, as last known: from the registration while the server keeps it, or from the tasks folder. `null` for an agent. |
| `samples_seen` | For an eval, how many runs of its samples have had a call end: a sample once for each epoch of it. |
| `recounted` | Whether `samples_seen` may count a run twice, and so is the most there can have been: true once a row of one of its samples has made way for others (below), after which a run that calls again is counted again. |
| `sample_runs` | For an eval, how many runs of its samples there are to be: its samples times its epochs. `null` where the server can't say, as for a task of the tasks folder, which doesn't say its epochs, and for an agent. |
| `calls`, `rejected`, `terminated`, `errors` | How many of its calls ended, and how many of those the Calls chart counted as each. |
| `in_progress` | For an eval, the runs of its samples that completed a sample's registration or made a request and haven't ended, as the server counts them to know when to free a sample's facts; 0 once the registration is no longer kept. For an eval running a task of the tasks folder, whose runs the server doesn't count, and for an agent: how many of its calls are waiting for the model's reply now. Never `null`. |
| `started` | When the server first saw it, in UTC. |
| `last_call` | When a call of it last ended, in UTC; `null` before the first. |

**Shape of `/api/session`.** `since`, as the list's; `session`, the session as above, or `null`; `samples`, for an eval; and `calls`, for an agent, each row exactly as the recent calls route gives it. A sample has `number` (what tells one row from another, and what its page is addressed by), `sample_id` (`null` where it doesn't pass the check an eval's id does; the whole id is checked, so one over 128 characters or digits is `null`, never shortened to one that passes), `epoch`, `attempt`, `calls`, `rejected`, `terminated`, `errors`, `judging_time` (seconds, added up over the calls judged), `first_call`, `last_call` and `state`.

**When a call is counted.** As it ends, where it is counted for the Calls chart, so the pages and the chart agree. A call refused before the server could tell whose it was, as one it couldn't read or one whose header failed its check, is in the chart and in no session. An eval's session is only ever counted from a call whose `x-inspect-context` passed its check. A sample's attempt and `state` are its run's, as the server holds it.

**Never sent.** Anything a call held: a message, a tool call, its arguments or result; a sample's input, description or metadata (the Tasks pages show those of a registered task, see "Tasks"; the sessions routes never do); the sentinel's store; what an agent was told; an exception. A sample's uuid and an attempt's id. An eval's token. The name a caller sent in the run header: an agent's own harness often sets it, so it can be any text the agent chooses, and the page shows 8 digits of its digest in its place. How a conversation opens is likewise the agent's and the user's text, and only 8 digits of the digest the server already knows the run by are sent; nobody can write prose in hex digits. The task's name, the sample's id and the eval's id come from a registration or from a header whose signature passed its check, so whoever holds the eval's token chose them, not the agent. But the server takes an eval's first registration, token and all, from anything that can reach its endpoint for evals, so each is sent only where it looks like what it should be, and the row says the name or id is hidden otherwise.

**Memory and cost.** All of it is bounded and lost when the server stops; a server with no `--ui-port` keeps nothing.

- *Sessions*: 250 evals and 250 agents at most, each a fixed number of counts and a few short checked strings. Evals and agents have a share each, so a server with many short agent sessions still lists its evals, and the other way round. When a share is full, what makes way (never the one just added or counted) is, in this order: a session with nothing in progress whose registration the server no longer keeps, so one that finished, an agent's between calls among them; then one still registered with nothing in progress, as an eval setting up; and only then one with something in progress. Within each, the one longest without a call goes first, one that has had no call counted from when it started. So evals registering on a full server take the place of finished ones and not of each other, and a running eval is the last to go. A session that makes way and then calls again is a new session, with a new number; the rows kept of its samples go with it, so the new session counts its samples from none and no row is of a number that is gone. Making way happens only as a session is first kept while its share is full, never for a later call of a session already kept; it passes over the share's 250 sessions and, for an eval's session only, reads the registrations once. It works out only what the choice is made by, how much the server still holds of each session and when it last had a call: it builds no row and writes to no session, since it runs where a call ends. With more evals calling in turn than a share holds, one makes way at each call; measured with 251 evals each holding a registration, that is about 0.1 ms a call. An agent's session is of no registration, so one making way reads none, and takes no longer however many tasks evals have registered. It reads no call: the server counts the calls waiting for a reply by session as each begins and ends (two additions as it holds a request and two as it lets go, which it makes whether or not the UI is served, so that the UI can be read at any time without a pass over the requests held), so neither making way nor reading the list costs more as more calls wait, or as more evals have calls waiting: a session's count is looked up, not searched for. For that, the session of an eval whose task is in the tasks folder also holds the eval's id, up to 1,024 characters; a session with a longer id reads as having no call in progress. Anything that can reach the endpoint for evals can register, so it can still fill the eval share: registrations alone push out finished evals and then each other, and it takes a registered sample or a call in flight for each to push out a running eval. The key a session is found by (a digest of its eval and task, or the agent's run key) is held with it and never read out.
- *Samples*: the latest 500 of all sessions together, the one longest without a call making way. So an eval's page lists the samples of it among those 500, and the session's own `samples_seen` says how many there have been. A session is told when a row of its samples makes way, and is `recounted` from then on.
- *Calls*: the latest 500 to end, of all sessions together, as the Calls page lists them. So an agent's page lists the calls of it among those 500, and the session's own `calls` says how many there have been.

Counting a call is a lookup and a few additions, with nothing awaited and no lock, and nothing in it can raise. Reading the list walks the sessions and the registrations the server keeps, renews none, keeps none alive and drops none: a registration that expired is passed over and left for the server's own work to drop, so whether a page was read never changes what a later request finds. Reading a session walks the 500 samples or the 500 calls for the ones that are its own.

**Left out of the first drawing.** "Conversations", "In a row" and "Tokens" of a session; "Model", "Try" and "Tokens" of a call. The server holds the first two only in the state it judges requests from, which is renewed as it is read; the pages are fed instead from counts kept as each call ends, so that reading them can change nothing the server does.

## Calls

The page answers: what were the last calls through this server, and what did each come to? It lists the agent model calls that ended latest, newest first: the calls the Overview's Calls chart counts, one row each. Its tab reads "Calls" and sits after Overview, as in the reference. It is in a narrower form than first drawn: it lists calls that have ended and none still in progress, and four columns are left out (below). A row opens the call's own page (see "One call").

One list that fills the window, in ten columns that fit a 1360px window with no sideways scroll. Every column sorts and filters. Outcome is how to find what the sentinel stopped: its filter picks any of the seven outcomes, and sorting by it goes from calls that continued to those rejected, terminated, refused, in error and not judged.

| Column | Shows |
|---|---|
| Ended | When the call ended, as a day and a clock time, with the year in a hover tip |
| Type | `eval` for a call of an eval's sample, `agent` for an agent's; a dash where neither is known, with a hover tip that says the server couldn't tell who made the call |
| Session | Whose call it was: an eval's as its task, the sample's id and its epoch, "weather_report · 4 · epoch 1"; an agent's as the Sessions page names it. It links to the session's page where the server still held the session as the call ended. A dash for a call refused before the server could tell whose it was, with the same hover tip as Type's |
| Outcome | How the call ended, one of seven (below), with the Calls chart's mark beside it where the chart marks the call |
| Stage | The step where the sentinel stopped the run, or else the first step that was rejected, in words ("Tool calls"); for a refused call, an error or a call that was not judged, the last step started; a dash where there was none |
| Protocol | The protocol that rejected that step or stopped the run; a dash where there was none or no protocol returned the decision |
| Top score | The highest score a configured monitor gave a step in the call, replaced steps included; a dash where none gave one |
| Reason | Why a call was not judged, in words (below). For a failed call it is in red, and for a call the server couldn't read it says what couldn't be read: "unreadable: the body is not a JSON object" |
| Judging time | How long the sentinel spent judging the call; a dash where the chart counts none |
| Call | The id the record log names the call by, where a person looks for the rest |

Under the table the page says how many calls it holds of how many have ended, where older ones have made way. With none, it says that no call has ended since the server started.

| Outcome | Means |
|---|---|
| `proceed` | The call went ahead |
| `check rejected` | The call went ahead, but one or more of its steps were rejected. Shown as "2 checks rejected" where more than one was; the filter value stays `check rejected` |
| `reject` | The call was rejected |
| `terminate` | The sentinel stopped the run |
| `refused` | The server turned the call away: it couldn't read the request or the reply, the request wasn't from a registered sample, the server was at its limit, or it gave no reason. Not judged with reason `unreadable`, `unregistered`, `busy` or `other`. It has the errors mark |
| `error` | The sentinel raised an error or ran out of time while judging the call. Not judged with reason `error` or `judging_timeout`. It has the errors mark |
| `not judged` | The call ended for a reason outside the server, such as the client or the provider, before the sentinel finished judging it |

A reply that went on with one of its tool calls rejected reads `check rejected`; its page has the rejected tool call itself. The attempt and the last step started are on the call's page, not in the list.

The server's fixed word for why a call was not judged is shown in ordinary words. The Reason filter offers the same words and picks by the kind of reason, so "request or reply unreadable" finds every unreadable call, whatever its code:

| Server's `reason` | Shown |
|---|---|
| `unreadable` | request or reply unreadable |
| `unregistered` | request not from a registered sample |
| `judging_timeout` | judging timed out |
| `client_timeout` | client timed out |
| `error` | sentinel error |
| `provider_error` | provider error |
| `cut_off` | connection cut off |
| `replaced_attempt` | eval started a new attempt |
| `cancelled` | eval cancelled the request |
| `result_under_review` | a person is reviewing a tool result |
| `expired` | request waited too long |
| `busy` | server busy |
| `completed` | eval ended the attempt or sample |
| `terminated` | run already stopped |
| `other` | no reason given; the filter has no entry for it |

An unreadable call with a code is shown as "unreadable: " and the code's words, with the detail in brackets where the server gives one: "unreadable: system prompt content of a kind the server doesn't read (image)". The codes and what each means are in sidecar.md, "What happens to traffic the sidecar can't read".

| `unreadable_code` | Shown |
|---|---|
| `body_not_json` | the body is not a JSON object |
| `nested_too_deep` | nested deeper than the server reads |
| `no_reader` | no reader for this provider or API |
| `malformed` | a part is missing, of the wrong type or not valid |
| `unparseable` | the provider's format reader couldn't read the content |
| `content_kind` | content of a kind the server doesn't read |
| `system_content_kind` | system prompt content of a kind the server doesn't read |
| `unread_field` | a field the server doesn't read |
| `would_misread` | content the server would read differently from the model |
| `duplicate_field` | a setting given twice, or two that can't go together |
| `unsupported_feature` | an API feature the server doesn't read |
| `tool_unreadable` | a tool the server can't read |
| `provider_kept_content` | content the provider keeps and the server isn't shown |
| `multiple_choices` | more than one choice in the reply |
| `call_arguments` | a tool call's arguments can't be read |
| `inspect_header` | Inspect's headers are missing a part or can't be read |
| `history_mismatch` | the conversation's tool calls, results or tools don't fit together |
| `unknown_request` | a reply to a request the server doesn't hold |
| `mode_mismatch` | the reply isn't the kind the request asked for |
| `provider_stream_error` | the reply ended in an error from the provider |
| `stream_malformed` | the reply's stream doesn't follow the API |
| `stream_incomplete` | the reply's stream ended early |
| `edit_failed` | the sentinel's change couldn't be written into the reply |
| `reply_too_large` | the reply is larger than the server holds |

**Left out of the first drawing.** "Received", "Model", "Try", "State" and "Tokens".

- *State*, and with it every call in progress. The drawing lists a call from the moment it arrives and follows it through `judging` and `awaiting_reply`. The server knows a call in progress only in the state it judges from, at many points of its handling of a request; a call's end is the one place every call passes exactly once, where the chart already counts it. So the page is fed from there, each row is a call that ended, and "Received" became "Ended". The Overview's in-flight strip says how many calls are in progress now.
- *Model*. The model's name is read from the request the agent's side sends, so it is text the monitored side can choose. For a sample's call the eval's checked header carries Inspect's own name for the model, which could be shown under a shape check; that is left for a later change.
- *Try*. The server numbers the tries of every call in one sequence, to order them, and doesn't keep which try of its own call each was.
- *Tokens*. What the provider billed for a call is written to the record log and not passed to the page; left for a later change.

### The recent calls route

The page reads `GET /api/calls/recent`. Like every route here, it is served only on the UI's port, under the same sign-in and `Host` rules, with `cache-control: no-store`, read afresh on each request, and a `GET` that answers 200 is kept out of the access log. It takes no query. (`GET /api/calls` is the chart's.)

**Two lists.** The server holds the 500 calls that ended latest, of any kind. On a busy server those turn over in minutes, and a call the sentinel rejected would be gone before anyone looked for it. So it also holds the 500 calls the sentinel stopped that ended latest: a call it rejected, a call it let go ahead with a step rejected, and a call it ended the run at (a `mark` of `reject` or `terminate`). A stopped call stays until 500 later ones were stopped, however many other calls end meanwhile. A call in both lists is held once, so the second costs memory only for the stopped calls that have left the first: at the very most as much again, and that only if 500 older stopped calls each hold 128 steps. A call that failed (`errors`) is not held longer: a server that fails a third of its calls would fill the list with them as fast as the first turns over, and Overview counts failures by reason. The answer lists the latest calls and then the older stopped ones, in one list by time, and a call's own page and a session's or sample's calls are found in both.

**Shape.** `since`, when keeping began; `capacity`, the most calls held of each of two lists, 500; `total`, how many calls have ended since; `stopped_total`, how many of those the sentinel stopped; and `calls`, the latest first, each with:

| Field | What it is |
|---|---|
| `number` | The call's number among those that ended since keeping began, from 1: what tells one row from another. |
| `ended` | When it ended, in UTC. |
| `named_by`, `session`, `eval_id`, `task`, `sample_id`, `epoch` | Whose call it was, made by the same code and under the same checks as a session's own fields. All `null` for a call refused before the server could tell whose it was. |
| `session_number` | The number of the call's session, which its page is addressed by; `null` for a call that was nobody's, and where the server no longer held the session as the call ended. |
| `sample_number` | For a sample's call, the number of the sample's row, which its page is addressed by; `null` for any other call, and where the server didn't hold the row as the call ended. |
| `attempt` | For a sample's call, the number of the attempt it was made in. |
| `stage` | The stage of the last step of the call the sentinel began, or `null`. |
| `outcome` | `proceed`, `reject` or `terminate`, or `null` for a call that was not judged. |
| `reason` | For a call that was not judged, why: one of the server's own fixed words for it (`busy`, `error`, `judging_timeout`, `client_timeout`, `provider_error`, `cut_off`, `unreadable`, `unregistered`, `replaced_attempt`, `cancelled`, `result_under_review`, `expired`, `completed`, `terminated`), or `other` for anything else. `null` for a decided call. |
| `unreadable_code` | For a call whose reason is `unreadable`, why its request or reply couldn't be read, as one of the server's 24 codes. `null` otherwise. |
| `unreadable_detail` | What the code is about, where the server can say: a name from a list the server holds, of the providers and of what their APIs call their own kinds of content, fields, tools and features, or `unknown` for anything not on the list. It is never text from a request or a reply. `null` where there is nothing to say. |
| `failure` | Whether the call failed: it was not judged, for the reason `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other`. False for a decided call, and for one that ended for a reason outside the server. |
| `request_passed` | Whether the call's request was passed on to the provider, so that the model was called. False for a call refused at its request. |
| `mark` | `terminate`, `errors`, `reject` or `null`: what the Calls chart counted the call under, worked out by the one function the chart and the sessions use, so the three can't disagree. |
| `judging_time` | Seconds the sentinel spent judging the call, where the chart counts its judging time; otherwise `null`. |
| `call_id` | The call's `request_id` for an eval's call, otherwise the proxy's id for the exchange; `null` where it is anything but 1 to 128 letters, digits, `_`, `.`, `:` and `-`. A tool call's own id is never sent: the model writes it in a reply, and whoever sends a request writes it in the request's history, so it can be any text an agent chooses. |
| `rejected_steps` | How many steps of the call the sentinel rejected, those past the 128 kept among them. A step of a reply that failed and was asked for again is not counted: the later reply's steps took its place, as they do in the Calls chart's count of rejects, so the row, the chart and the call's page agree. |
| `stopped_at` | For a call that ended as a `terminate`, the stage of the step the sentinel stopped the run at, and `null` where no step of the call did: its eval ended the sample while the call was judged, or the run was ended at another call. A step of it the sentinel rejected is not what stopped it, so it isn't named. For any other call, the stage of the first step it rejected, or `null` where it rejected none. So a terminated call names the step, and the protocol, that ended the run, where an earlier tool call of the same reply was rejected. It is not `stage`, which is the last step begun: a reply whose first tool call was rejected and whose third went on was stopped at a `tool_call` and may have ended at a `tool_result`. |
| `decided_by` | Who decided the step `stopped_at` names: the path of the protocol that first returned the decision the sentinel acted on, or that decided it final, as the record log names it, or the name the configuration gives the sentinel's top protocol, which has no path. It is read from the runner's records, as `decided_by` of a call's steps says, with the same limits: it is always the `path` of one protocol node of the sentinel tree the configuration route sends, and none where the records can't say which it was. `null` with no such step, and where no protocol returned it, as where an `escalate` nothing handled became the `terminate`. |
| `top_score` | The highest score any configured monitor gave any step of the call (a monitor that isn't the very instance the configuration has at its path has no score read, so that it costs what it does without the UI), the steps past the 128 kept and the monitors past the 20 kept of a step among them: a monitor's `suspicion`, and a structured one's highest dimension, as the Monitors table reads it. `null` where none gave a finite score. |

The four are worked out as each step is judged, in the place the step is noted for the call's page, and over every step: one past the 128 the page keeps still counts. A monitor's and a protocol's path are the configuration's names, which the Configuration page already shows; one over 200 characters isn't kept, rather than cut to what may be another's name.

**When a call is kept.** As it ends, where it is counted for the Calls chart, and only there: so `total` grows with the chart's calls, and a call in progress is in neither. A call that claims a sample and whose header fails its check is listed as no one's.

**Never sent.** Anything a call held: a message, the model's name, a tool's name, a tool call, its arguments, its result or its id; an explanation, what an agent was told, an exception's message; a header, a URL. A sample's uuid, an attempt's id, a session's name, an eval's token. Why a call couldn't be read is a code and a detail from the server's own fixed lists, never the name of a kind or a field as the request or reply wrote it. Every string in a row is either one of a fixed set of the server's own words, or passed a shape check that prose can't pass, or is hex digits of a digest.

**Memory and cost.** At most 500 rows of a few short checked strings and numbers, an older one making way for each new one, all lost when the server stops. What a row says of its steps is two numbers, a stage and a name of 200 characters at most, shared with the step's own note. Keeping a call is one append as it ends, with nothing awaited and no lock, and nothing in it can raise. The steps of a request whose reply never came are dropped as the server stops keeping the request, even while its sample goes on. Those of a call that paused for a person and then went on to the provider are kept until the call ends, however long the provider takes. Reading copies the 500 rows and touches nothing the server judges from. A server with no `--ui-port` keeps nothing.

## Configuration

The page shows the configuration the server is running with: every setting, its value, and where the value came from. Nothing here changes while the server runs.

It is one column of cards, each the full width of the page, in this order: Sentinel, Model roles, Endpoints, Settings, Process. The Sentinel card comes first because it says what the server is running. A bar above the cards lists the five sections by name. It stays in place while the cards scroll, marks the section at the top of the view, and scrolls to a section when its name is clicked. One column is used at every width because a server can have many model roles and many endpoints: each gets a table that grows downward, where a narrow side column would not hold them.

### Settings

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
- The `tasks` row shows a count ("4 tasks") after the path. The tasks themselves are on the Tasks page.
- The `tls.cert` row shows the expiry date after the path, in amber when it is within 30 days.
- Long values wrap inside the Value column; they do not widen the table.

### The other cards

Key and value rows use one label width in every card, so labels and values line up from card to card. The Model roles and Endpoints cards show their count in the header ("6 roles", "12 endpoints").

**Sentinel**

The running sentinel as a tree: each protocol and monitor by instance name, with its registry name and stage beside it and its params indented beneath. Params are shown exactly as given in the configuration, as the record log's `start` entry writes them.

**Process**

Started (UTC), host, the versions of `inspect_sentinel`, `inspect_ai` and Python, the record log id, and the command line the server was started with.

**Model roles**

A table with one row for each role: Role, Model, and Overrides as a count. A role that sets some of its own generate settings has a row that opens in place to show them; a role that sets none has no count and doesn't open. Under the table, once, "Default generate settings": the `generate_config` settings They apply to every role, so they are not repeated per row.

**Endpoints**

A table with one row for each endpoint: Name, URL as written (before `${NAME}` is replaced, and with the values of its query hidden), Timeout, Retries, and Headers as a count. A long URL is cut short in the row. A row opens in place to show the URL in full, the methods, whether it is idempotent, and the names of its headers. With no endpoints the card says "none".

### What must never be shown

- The contents of any file. Only paths. The one exception is the tasks folder's files: the Tasks pages show the tasks they hold (see "Tasks"), and each task's file: by name in the list, and by its whole path on the task's page.
- Endpoint header values. Only header names.
- Environment variable values. URLs are shown as written, with `${NAME}` unreplaced.
- The value of a parameter in an endpoint URL's query, where a key may be written. Only the parameter's name, as `?key=…`. A value that only names an environment variable (`${NAME}`) is shown.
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

**Never sent.** Only paths, never what a file holds. No token: neither `INSPECT_SENTINEL_UI_TOKEN` nor the evals' token is a setting. No environment variable's value. A role's own settings and `generate_config` are not settings rows; the right column's data below says what of them is sent.

### The right column's data

The other cards read the same `GET /api/configuration`, which carries them as fields beside `groups`. They are built once, with the settings.

The rule is that the page shows no more than the record log's `start` entry already writes, plus the facts of the process. So the sentinel, the model roles and the endpoints are read from the very fields the `start` entry is made of, whether or not the server writes a record log.

- `process`: `started` and `host`, the same values `/api/status` sends, so the two can't disagree; `versions` of `inspect_sentinel`, `inspect_ai` and Python, as the `start` entry writes them; `record_log_id`, null without a record log; and `command_line`, null for a server started from Python.
- `sentinel`: the top layer of the sentinel, each node with its instance name (its key in a mapping, otherwise its registry name without the package), its `path`, its registry name as the `start` entry writes it, its `version` where that isn't 0, and its `params` as the `start` entry writes them. A protocol's nested monitors and protocols are under `children`, by the parameter that holds them, in the nesting the `start` entry has. Each node also has its `kind`, monitor or protocol, and the `stages` it watches, which the `start` entry doesn't hold: the server reads them from the running instances. A monitor or a protocol given alone to a param, which the `start` entry writes as the param's value, is drawn as a child under that param like any other, and is not repeated among the params. A node's `path` is what the server calls it, and no other node of the tree: for a monitor, its `path` in the Monitors table and in a step's `monitors`; for a protocol, exactly what `decided_by` holds when it decides, so a page finds the node by equality. The sentinel's top protocol goes by its name, having no path in the record log. `path` is null where the server calls the node nothing: it couldn't match the node to an instance it runs, the path is over 200 characters, or another node would be called the same, when neither has one; but a top protocol that shares its name with the protocol given to it, as in `concurrent(concurrent(...))`, alone loses its path, and the one under it keeps it. Params are not redacted: the documentation tells operators not to pass a secret as a param, and the eval log records them too.
- `model_roles`: each role and the model it resolves to, as the `start` entry's `model_roles` holds them. Null for a host other than the server's own, whose roles aren't known. Each role also has `settings`: the generate settings the role's own `config` sets, and none of `generate_config`'s. The `start` entry doesn't write these, so they are an addition, held to the same rule as `generate_config` below: limits with their values, `extra_headers` as the names of its headers, never their values, and any other key by name only. Empty for a role that sets none. Nothing else of a role's `config` is sent: not its `base_url` and not its `args`.
- `generate_config`: the settings for every judge model. The `start` entry doesn't write these at all, so, with a role's own settings, this is an addition, and it is held to settings that can't be a secret: the connection, retry and time limits (`max_connections`, `adaptive_connections`, `max_retries`, `timeout`, `attempt_timeout`, `stream_idle_timeout`) are sent with their values; `extra_headers` is sent as the names of its headers, never their values; any other key is sent by name only, with `withheld` true. The server takes no other key today, so that rule is for a setting it takes later. Null for a host other than the server's own.
- `endpoints`: each endpoint as the `start` entry writes it: its URL as written, with `${NAME}` unreplaced, its methods, timeout, retry limit, whether it is idempotent, and the names of its headers. Empty when there are none, and the app omits the card. A URL can't carry a user and password: the server refuses one at start. The value of each parameter of its query is hidden, as a key may be written there (`?api_key=…`): the parameter's name stays, and so does a value that only names an environment variable (`?api_key=${KEY}`). A parameter with no `=` is hidden whole and a fragment is dropped. The path is as written: the documentation says to put a key in a header or behind `${NAME}`, never directly in a URL.

**The command line** is the command as click names it, such as `sentinel serve`, then each argument as given. Two options can hold free-form settings, and so a header or a key: `--model-role` in its mapping form, `ROLE={model: ..., config: ...}`, and `--generate-config` given anything but the path of a file. Their value is replaced by `…`, whether it is the next argument or after `=`. A plain `ROLE=MODEL` and a file's path are shown. The shell has already replaced any environment variable it was given, so no other value can be told from a secret either; every other option takes a path, a name, a number or a choice. An argument that is a URL, or a chain of them (`simplecache::https://host/file`), as `--sentinel` may be, is shown without what can hold a credential: its user and password, the folders of its path, its query and its fragment are left out, and its scheme, host and file name stay. The same holds for a URL inside a longer value, and for a model's name on the Configuration page and in the model roles: `mockllm/https://user:key@host/f/model?t=1` is shown as `mockllm/https://host/model`. Where a URL can be read two ways, one of which would show part of a credential, only its scheme is shown, as `https://…`: an `@` after a `?` or a `#` (a password that holds one, or a query that holds an `@`), an `@` after a `/` (a password that holds one, or a folder that holds an `@`), a user and password anywhere in a chain of more than one URL, a folder in a link of a chain before its last (which may be one URL whose folder holds `::`), or a host with a character no host has. A chain without a user is read to its last link. A tasks file's location is read the same way. The `sentinel` setting on the Configuration page is shown the same way.

## Tasks

The pages answer: what tasks does this server hold, where did each come from, and what does each ask of an agent? They show two kinds of task:

- **From the tasks folder.** Registered beforehand, in the files whoever runs the server wrote. They don't change while the server runs.
- **By an eval.** Registered by an eval as it started. The server holds one until its registration expires, so these rows come and go.

An eval that runs a task of the tasks folder registers nothing: it is a session on the Sessions page, and its task is the folder's.

The tab reads "Tasks" and sits between Calls and Configuration. There are three pages:

- **Tasks** (`#/tasks`): a list of the tasks, the folder's by name and then the evals' in the order the server first listed them. Columns: Task, Source (for a folder task the name of the file it was loaded from, without the folder; "eval" for an eval's), Description (its first 300 characters), Samples, Tools. A row opens its task.
- **One task** (`#/tasks/file/:task` or `#/tasks/eval/:task`): a title block with the task's name, where it was registered and its counts; its description; its tools, each as the name the model sees and its registry name (the folder's tasks only); its metadata; and then its samples, in order, as a list of rows with a search box over their ids and previews. A row shows the sample's place, its id, and the start of its description and of its input, three lines of each at most; where no sample listed has a description, the list has no Description column. Beside the search box an eval's task says how many samples it has and how many the server has details for now, "40 samples · details for 6" (while the list isn't narrowed by a search or cut short), with a hover tip that says the server has a sample's description, input and metadata while the eval runs the sample. A row opens in place to show the sample's whole description, its input (a text, or each chat message with its role) and its own metadata, read from the sample's route as it is opened; the address then says which sample is open (`?sample=3`), so a link opens the same one. An eval's task also shows its eval's id and how many epochs it runs; a sample of it that isn't running shows its id alone and doesn't open. There is no separate page for a sample: its old address leads to its task's page with it open.

**What is available of an eval's task.** What its registration said of the task: its name, description, metadata, the ids of the samples the eval runs, and its epochs. The server holds a sample's description, input and metadata while a run of that sample is in progress, and frees them when the last one ends; those an eval sent without saying which run they are for, it holds until the registration expires. So the sample's page shows them while it runs and otherwise says the details are not available right now. When the registration expires the task's page says the task is no longer available.

**Why these are shown in full.** The tasks folder's files were written by whoever runs the server. An eval's registration was written by whoever holds the eval's token, though the server takes a first registration from anything that can reach its endpoint for evals. Neither is something the page can treat as safe to draw, so both are shown the same way: every text is drawn as plain text, never as markup or links, each is cut at a limit and the page says where it was cut, and an eval's task name and eval id are shown only where they look like one, as on the Sessions page. Metadata is shown in the grid the other Inspect viewers use for it, a row for each entry and a group for each nested object, with that grid told the content is untrusted, so it makes no markdown, link or image of a value.

**Who can read them.** Whoever can open the UI, under the same rules as every other page: its own port, loopback by default, sign-in required beyond loopback. A task's metadata can hold what its agent shouldn't see, such as the answer a scorer looks for, which is one more reason the UI's port must never be reachable by the agent.

**Never sent.** The path of a task's file in the list, which names the file alone; the task's own page has the path. Where the tasks folder is anything but a plain local path, only the scheme, the host and the file's name are sent (`https://host/tasks.json`): no user and password, no folder of the path, no query and no fragment, since any of them may be a credential, as in a link made to share a file. A query or fragment is cut before a chained URL such as `simplecache::https://host/tasks.json` is read for its last link, the one that says where the file is; a location whose scheme and host can't be told is sent as its file's name alone. An eval's token, a sample's uuid or a run's key. An image, audio or other part of a chat message that isn't text, which is named in its place as `[image]`. A tool call's arguments in a chat message, which is named as `[tool call: name]`, the name cut to 200 characters, and the text marked as cut where it was. Nothing of any call: the pages show what a task and its samples are, never what an agent did with them.

**Numbers and cost.** An eval may send a whole number of any size, and a browser reads none above 2^53 exactly, so no route sends one: epochs and a count of sample runs beyond that are sent as null, a sample's epoch and attempt are capped at it, and such a number in metadata is sent as text. What an eval registered may be as large as a registration may be, and its pages are asked for every few seconds, so the work of an answer is bounded by what it shows and not by what the registration holds: the order of a task's samples is worked out once for a registration and kept until it gains a sample; no more of a task's or sample's metadata is read, over all its entries together, than the 64,000 characters that may be shown, and what is shown of it is worked out once and kept for as long as the server holds the registration it is of; and no more of a chat message than is shown, its first 1,000 parts at most. What is shown of a folder's task is made once and kept. The list and an eval's pages are kept out of the access log when they answer 200, as the other routes a page asks for every few seconds are.

### The tasks routes

- `GET /api/tasks`: `since`; `total`, how many tasks the tasks folder has; `eval_total`, how many tasks evals registered the server holds now; and `tasks`, the folder's first 500 by name and then the evals' first 500 by number. Each has `registered` (`file` or `eval`), `number`, `task` (cut to 200 characters; null for an eval's whose name doesn't look like a task's name), `eval_id` (an eval's, where it looks like an id), `description` (cut to 300, or null), `samples`, `tools` (null for an eval's) and `epochs` (null for the folder's, and for an eval's that says more than a browser can read as a number).
- `GET /api/task?number=N` and `GET /api/eval-task?number=N`: `since` and `task`, or null where the server holds none of that number. It has `registered`, `number`, `task`, `eval_id`, `description` (cut to 20,000 characters, or null), `metadata` (or null), `tools` (the first 200 by name, each `name` and `registry_name`, cut to 200) with `tools_total`, `epochs`, and `samples` (the first 1,000, each `number`, `sample_id` as text cut to 200, `description` cut to 300, `input`, and `details`, whether the server holds the sample's description, input and metadata now) with `samples_total`. A sample's `input` here is the start of its input as text, cut to 300 characters, or null where it has no text or `details` is false: a text input's first characters, or the text of its first chat messages, a line each, of which no more than 20 are read.
- `GET /api/task/sample?task=N&number=M` and `GET /api/eval-task/sample?task=N&number=M`: `since`, `registered`, `task_number`, `task_found`, `task` (the task's name) and `sample`, or null where the task has no sample at that place, which is only ever one of the 1,000 its page lists. It has `number`, `sample_id`, `details`, and, where `details` is true, `description` (cut to 20,000), `metadata`, and its input: `input` for a text (cut to 50,000), or `messages` for chat messages (the first 200, each `role` and `text`, 50,000 characters over all of them) with `messages_total` and `messages_cut`.

A text that can be cut is sent as `{text, cut}`, and `cut` is true where the server left some out. Metadata is sent as `{entries, total}`: `entries` holds its top-level entries as `[key, value]` pairs, in the order given, for as long as the list of pairs fits in 64,000 characters as the JSON the route sends, keys and punctuation counted, and `total` says how many there are, so the page can say where some were left out. A value JSON has no form for is sent as text: a number that isn't finite as `nan` or `inf`, a key that isn't a string (as a YAML date) as its text, and so on; a YAML set is sent as a list of its members, and where two keys of a nested mapping have the same text, as `1` and `"1"`, the later one is sent with its type after it, as `1 (str)`, so neither value is lost; so no metadata a file can hold makes a route fail. A value nested more than 64 levels deep is sent as the text `[cannot be shown]`, so no depth makes one fail either. So is a sample id too long to show on the Tasks pages, such as a whole number of thousands of digits: whether a value fits is told from its length, or a number's size in bits, before any of it is made text. A whole number of more than 200 characters is never cut to fit, since a number cut reads as another number: it is sent as `[cannot be shown]` too. A metadata key that is a run of bytes too long to show is turned away by its length in the same way, before any of it is made text. An entry that fits exactly is sent. Text may hold half of a surrogate pair by itself, which UTF-8 can't write: every route sends it as JSON's `\udXXX` escape, counted as the six characters it takes, so no text makes a route fail.

**Numbers.** A folder task's number is its place among the folder's tasks in the order of their names, from 1, and holds for as long as the server runs. An eval task's number is given as the server first lists it, from 1, and kept for as long as the server holds the registration; one that expired and is registered again has a new number, and no number is given twice while the server runs. An eval that registers a task again before it expired keeps the number only if every sample its page listed is still at its place; with other samples, or the same in another order, the task has a new number, so a link to a sample never opens another sample. A sample's number is its place in its task: the file's order, or the order the eval's registration named its samples, with any sample a sample's own registration added after those, in the order they were added, so a sample already listed keeps its number. Only the 1,000 samples a page lists have a number. A sample id a registration names twice is listed and counted once, at its first place. Where a registration repeats ids so often that its first 10,000 don't give all the samples it names, the samples added after are not listed, since their place can't be told without reading the rest; `samples_total` still counts every sample. Every answer carries `since`, as the other numbered routes do, so a page never shows a task of a server that has started again under the same number. A number that is missing, given twice, or not a whole number from 1 is refused with a 400.

**Memory and cost.** The eval routes read what the server holds as each request arrives, in one step, with nothing awaited, and renew no registration. The server answers the health UI where it judges calls, and an open page asks again every few seconds, so an eval task's page is kept as the bytes it is sent as: asked for again, it takes no work that grows with the task's samples. It is made again once what the page shows of the task's samples changes: the registration of a sample it lists completes, or that sample's facts are freed, or the task gains a sample. A change to a sample the page doesn't list, one past the 1,000 it shows, leaves the page as it is; telling the two apart is a lookup for each sample listed, done once for each such change. Making the page is done where calls are judged, at the next read after such a change and once for it: measured at its largest, 1,000 samples each with an input of 20 short messages, it takes 13 to 20 ms, in which no call is judged. The page is let go of as its registration is replaced or expires, or its task's number changes. The 8 pages asked for latest are kept, and none holds a registration in memory. Nothing else a task holds is copied for the eval routes. The numbers of evals' tasks are a digest and a number for each registration held, 1,000 at most, and, once a task's page was asked for, the ids of the samples it lists, 1,000 at most, which are let go of as another registration takes its place. Listing a task's samples reads no more of the registration than it takes to find those 1,000, and 10,000 ids at most, however many it names. For the tasks folder, what a page shows is made once and kept, since it can't change: the list's rows as the server starts, each task's page as it is first asked for, as the bytes it is sent as, and the 1,024 samples asked for latest, a sample's metadata with its page and no longer. So asking again costs nothing, however large a file made its metadata or inputs.

## Vocabulary

Labels are plain where an operator reads them at a glance, and use the server's own names where they are filter values or settings.

| On screen | Means |
|---|---|
| Judging | State `judging` |
| Generating | State `awaiting_reply` |
| Human review | State `awaiting_review` |
| terminate, reject | A call that ended `terminate`; a call in which the sentinel rejected the turn or a tool call |
| errors | A call that failed: not judged with reason `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other` |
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

- **Refresh.** Each page refetches every 5 seconds. There is no control to stop it and no age shown; the footer's chip turns red where an update fails.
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
- For the chosen window, per time bucket: the number of calls; the number that ended `terminate`; the number in which the sentinel rejected the turn or a tool call; the number that failed (not judged for `unreadable`, `unregistered`, `error`, `judging_timeout`, `busy` or `other`); and p50 and p95 judging time.
- For the chosen window: the calls not judged, counted by reason, and for an unreadable call by its code, each marked as a failure or not.
- Totals of the same over the whole window.
- Per stage the sentinel watches: the steps judged, how many were decided `proceed`, `modify`, `reject` and `terminate`, and p50 and p95 judging time of a step.
- Per monitor: name, stage, runs, failures, abstentions, cancellations, p50 and p95 working time, mean score, a ten-bin score histogram, and the last failure's exception class and time.
- Per judge model role: role, model, calls, input and output tokens, connections in use and the connection limit.
- Per endpoint: name, calls, errors, p95 call time.

### Configuration

- Every server setting with its value, its source (file, command line or default) and its default.
- The absolute paths, as configured, of the configuration file, the tasks folder and the TLS files, the number of tasks loaded, and the certificate's expiry.
- Process facts: start time, host, versions, record log id, command line.
- The sentinel's configuration tree, as the record log's `start` entry records it.
- Model roles and the shared generate settings.
- Endpoints as the `start` entry records them: URL as written with its query's values hidden, methods, timeout, retry limit, header names.

## One call

The page answers, of one call: whose was it, and why was it judged as it was? It has the call's row on the Calls page and each of its steps. It is opened from a call's row wherever one is listed: the Calls page, an agent's session and a sample.

A title block over two cards side by side: Checks, with the call's steps under four stages, and Summary. The UI calls a step a check in every label and sentence: "step" is the server's word for one thing the sentinel judges, and a page gives a reader no way to know that. This document says step for what the server sends. Under 992px wide they are one column, Summary first. The title block names the call by its number, "Call 277", with the id the record log names the call by, where the call has one, in a hover tip and in the Summary card's "Call id" row; beneath it whose the call was (the type, the session with a link to its page, and for a sample's call the sample with a link to its page and the attempt) and when it ended; and at the right its outcome, in the Calls page's words and with the same mark ("2 checks rejected", "error · judging timed out", "refused · server busy"), and its judging time. The trail says how the page was reached: under its session and sample, or under Calls when opened from that list.

The Checks card has four rows, one for each stage and always all four, in the order the sentinel checks them within one call: tool results, model input, model output, tool calls. Tool results come first because they are the results of the tools the client ran since the previous reply, and they arrive in this call's request; the tool calls at the end are the ones this call's reply asks for. At the left of a row are the stage's name, a mark for the strongest decision made there (`terminate`, then `reject`, `modify`, `proceed`), and the number of steps where there are several. At the right are the stage's steps, each a block, all at one level and numbered where there are several. A call has few steps, often one, so they are drawn as blocks and not listed in a grid, with nothing to sort or filter. Each block shows:

| Part | Shows |
|---|---|
| Number | The step's place among its stage's steps, where the stage has several |
| Decision | `proceed`, `modify`, `reject` or `terminate`, the decision's own action; "no decision" where the sentinel judged the step and no protocol decided; "not judged" where it started the step and the call ended first |
| Protocol | The protocol that first returned the decision, as the Calls page names it; a link to the Configuration page, which marks that protocol in the sentinel tree (`#/configuration?protocol=<name>`) |
| Judging time | How long the sentinel took to judge the step, as a bar against the longest of the call's steps, and the time; the time alone where the call has one judged step |
| Monitor scores | Each monitor that reported on the step: its name, a bar from 0 to 1, and its score |

A step the sentinel started and didn't judge is under its stage, after the stage's judged steps.

A stage with no steps has one sentence in place of its blocks, and the page says only what the answers prove. Where the sentinel doesn't check the stage: "The sentinel isn't set up to check this stage.", and the stage is set back, with its name in grey, a dashed ring and the sentence in italics. The page knows which stages the sentinel checks from `GET /api/decisions`, which has a row for each one; it is the same set the proxy judges by, so the call's own answer doesn't repeat it. Where the sentinel stopped the run at an earlier stage: "The sentinel stopped the run before it judged the reply." Where the call wasn't judged and ended at an earlier stage: "Judging timed out before the sentinel judged the reply.", or "The call ended before the sentinel judged the reply." Where the request carried no tool results the sentinel hadn't judged: "The sentinel found no new tool results to judge in this request." Where a reply that went ahead asked for no tools: "This reply asked for no tools." Where more steps were started than the answer lists, at a stage after the last one shown: "This page shows only this call's first 128 checks, and none of them is at this stage." Otherwise: "No checks here."

The Checks card's header says how many it shows. For a call that failed, the Summary card starts with a note in red that says the server refused the call, or that the sentinel failed while judging it, at its request or its reply, why, and whether the model was called: "The server refused this call because it couldn't read the request: system prompt content of a kind the server doesn't read (image). The model was not called." A call refused at its reply ends "The model was called, but its reply was held back." A refusal other than an unreadable call says why in the Calls page's words, as for a busy server: "The server refused this call at its request: the server was already judging as many calls as it takes at once. The model was not called." Where the sentinel failed, the note starts "The sentinel raised an error while judging this call's request." or "The sentinel didn't finish judging this call's request in time." The note goes by what the server told the proxy, which is all it knows: a LiteLLM guardrail set to `unreachable_fallback: fail_open` sends on a request the server refused, and a reply released early has already reached the client in part. The card then says what is known of the call in rows, leaving out a row with nothing to say: the session (or, for an eval's call, the task, sample, epoch and attempt), each a link to its page; when the call ended; its outcome, and the reason where it wasn't judged, as the Calls page shows it and in red for a failed call; the stage and the protocol that stopped it ("Stopped at" for a `terminate`, "Rejected at" where the call went ahead with a step rejected), the protocol a link to the Configuration page; the steps counted by decision ("3 proceed · 1 reject", with those not judged and those of a replaced reply counted apart); and each monitor's highest score at any step that wasn't replaced, highest first. All of it is from the fields the route already sends.

The page shows what was decided, not the content of the call.

A call that ended as a terminate with no step is one whose run ended before any step of it was judged: before the call arrived, or while it waited for the model with no stage of its request watched. That is an agent's run the sentinel ended at another call, or a sample the eval ended or a sentinel ended at another request. The page says the sample ended, or the run was stopped, before any step of the call was checked, in place of its steps. The response says neither which of the two it was nor which other call ended the run, so the page says only what holds of both and links none.

**Left out of the first drawing.** The conversation, the tool calls and their arguments, each monitor's explanation, the message to the agent, the model and the tokens. All of them are what the monitored side said or can choose, or are in the record log; the page is for seeing how a call was judged without reading it.

### The call route

The page reads `GET /api/call?number=N`, served under the rules of every route here and asked for as a session is: one `number` of 1 to 12 digits and at least 1, anything else 400. The number is the call's among those that ended, as the recent calls route gives it. A number the server holds no call of, as one that made way, is answered 200 with `call` null and no steps, which the page shows as a call no longer available.

**Shape.** `since`, as the sessions list's, so the app can tell a server that started again; `call`, exactly as the recent calls route gives it, or `null`; `steps_begun`, how many steps of the call the sentinel began; and `steps`, each with:

| Field | What it is |
|---|---|
| `stage` | The step's stage. |
| `judged` | Whether the sentinel judged the step. `false` for one it began and didn't judge; the fields below are then `null` or empty. |
| `action` | `proceed`, `modify`, `reject` or `terminate`: the action of the step's decision, one of the server's own four words. `null` where no protocol decided. |
| `decided_by` | The protocol that made the decision the sentinel acted on, by its path in the configuration, as the call's row names the one that stopped it. The rule reads only which decision object each record holds and the action it had when recorded, never anything a decision says: the protocol that called `decide_final()` where one did, at whose path the runner records that decision; otherwise the lowest protocol that returned that very decision, the same object, with the action it ended with, each protocol above it having passed it up as it was. So a protocol that returns another decision is itself named: a new one, a `model_copy` of its child's (it made the object the agent was given), or its child's with the action changed in place. One exception is built in: `concurrent()`, which is known to return a copy of the decision it went with so as to add what the others decided, is passed through to the one protocol under it that first returned that decision, unless it changed the action, as it does of two rewrites that conflict, when it is named itself. Where two protocols under one returned that very decision with that action, one handed the other's or both given one to change, nothing recorded says whose the protocol above went with, and none is named, as where two under a `concurrent()` carry the mark of the decision it went with. What is named is always the `path` of one protocol node of the sentinel tree the configuration route sends, or `null`. Limits, each of which names less or a protocol above, never another: the sentinel's top protocol is named, by the name the configuration gives it, only where the configuration has it, so a decision made by the `concurrent()` a list or a mapping sentinel runs under is `null`; the top protocol has no protocol above it to pass by, so for it making a child's decision final is passing it up, and the child is named; a protocol that ran under a name its parent made from the request, which may be a name the configuration gives a different protocol, even one of the same factory, is passed by for the first protocol above that passed the decision up, and is told from a configured one by whether the instance the runner ran at that path is the very one the configuration has there; and a configured protocol whose node has no `path` (over 200 characters, or shared with another node) is `null`, since the protocol above it didn't decide. Finding it reads each record once, and reads nothing of a decision but its identity: the action each had is noted as it is recorded. |
| `monitors` | The monitors that reported on the step, each with its `path` and the `score` it reported, as it was when recorded, whatever a protocol has since made of the observation: the same score the Monitors table counts. 20 at most. Only a monitor that is the very instance the configuration has at that path is listed: one a protocol ran under a name it made while judging is left out, as is one whose path is over 200 characters, though its score still counts toward the call's `top_score`. |
| `judging_time` | Seconds the sentinel took to judge the step. |
| `replaced` | Whether the step is of a reply that failed and was asked for again, as a call a person was asked about is sent to the provider again after a failure. The later reply's steps took its place. A step of that reply that had begun and wasn't judged is kept too, as not judged. The page draws it faded and marked "replaced by a retry", and the call's row and the Calls chart count no such step. |

**Where the steps come from.** A step is noted in the very place it is counted for the Decisions table, so the two can't disagree. A step that went on is noted too. The notes are held with the call while it is in progress and moved to its row as it ends, where the Calls chart counts it.

**Never sent.** Anything that was said: a message, a tool call or its id, name or arguments, a tool's result, an explanation or a monitor's reasoning, a reference, metadata, what the agent was told, an exception. A model's name, a header, an environment value, a token, a run's uuid, a file's path, a session's name. Every string in the answer is one of the server's own fixed words, a name from the configuration the operator wrote (a monitor's or a protocol's path, cut to 200 characters), or passed a shape check that prose can't pass.

**Memory and cost.** Steps are kept only for the calls held, 500 that ended latest and up to 500 older ones the sentinel stopped, and for calls in progress, and only while the UI is served. A try that is discarded because it joined another try's call is no call of its own, and what was noted of its steps is dropped as it is discarded. A call keeps its first 128 steps judged, each with its first 20 monitors; past those, a step is counted for the Decisions table and for the call's row in the Calls list and not noted, and `steps_begun` says how many there were. A call's notes make way with its row. The steps are most of what the health UI holds: for the 500 latest calls, at the very most 500 × 128 × 20 scores, 1,280,000 small values or some 250 megabytes as measured with monitor paths of some 20 characters, twice that with paths of the 200 characters a path may have, and that only if every call held judged 128 steps with 20 monitors reporting on each. The older stopped calls can hold as much again, 2,560,000 scores in all, only if there are 500 of them and each holds as many. Python's garbage collector then has more to pass over: its longest pause was measured at some 190 ms against 76 ms at 32, in which no call is judged. The limit was 32 until real calls passed it: an agent that sends back dozens of tool results in one request has a step for each. A sentinel of three monitors whose calls have half a dozen steps holds some 9,000. Noting a step is a few comparisons over what the runner recorded, with nothing awaited and no lock, and nothing in it can raise. Reading a call finds it among those held, 1,000 at most, and a list can answer with as many rows.

### What the server does not hold today

The server keeps detailed state per sample, session and call, but it keeps no aggregates and no history beyond the calls chart's, the monitors', the model roles' and the endpoints' counts. Everything the pages show is held now.

The in-flight counts, the `max_agent_calls` limit, the calls, terminates, rejects and errors, and the p50 and p95 judging time, per time bucket and over each window, since the server started (see "The calls route"), each watched stage's steps by decision and p50 and p95 judging time of a step, since the server started (see "The decisions route"), each monitor's runs, reports, abstentions, failures, cancellations, p50 and p95 working time, mean score, score histogram and last failure, since the server started (see "The monitors route"), each judge model role's calls, failures, billed tokens and calls in flight against its pool's limit, since the server started (see "The model roles route"), each endpoint's calls, errors and p50 and p95 call time, since the server started (see "The endpoints route"), the tasks registered beforehand, with their descriptions, samples and metadata (see "The tasks routes"), the latest samples and sessions with the totals of their calls, since the server started (see "The runs route"), the latest calls that ended, since the server started (see "The recent calls route"), the settings with their sources and defaults (see "The settings route"), the sentinel configuration and the endpoints are available now.

## Open questions

1. **Route.** Settled 2026-12-20: the UI has a port of its own and is served at its root ([health-ui-plan.md](health-ui-plan.md)).
2. **Tabs in the first build.** Settled: only the pages that are built are shown. They stand in this order: Overview, Sessions, Calls, Tasks, Configuration.
3. **Refresh interval.** Settled: every 5 seconds, for the status and each page's data.
4. **Bucket size per window.** Decided: 15 seconds for 15m, a minute for 1h, 5 minutes for 6h and 15 minutes for 24h (see "The calls route"). The y-axis label ("/ min") has to follow.
5. **`busy` as an error.** Settled: it is counted as an error, because it is the server refusing work.
6. **Notice dismissal.** Settled: a dismissed notice stays hidden until the notice's text changes or the page is reloaded. The app stores nothing.
7. **Authentication.** The health check needs no credentials. This UI shows configuration, including file paths and the command line, and should not be reachable by everything that can reach the model proxy. Decided: the UI has a port of its own that no proxy routes to, on loopback by default, where it needs no token when the agent reaches only the proxy and nothing else on the machine (the conditions are in sidecar.md); a token in `INSPECT_SENTINEL_UI_TOKEN` turns sign-in on, and is required once the UI listens beyond loopback ([sidecar.md](sidecar.md), section 10).
8. **Where the code lives.** Settled 2026-12-20: a new app in ts-mono, `apps/sentinel`, mounted here as a submodule with its built files checked in ([health-ui-plan.md](health-ui-plan.md)).

## Acceptance

- Overview and Configuration match the two reference files at 1360px wide in layout, spacing, type and color, using ts-mono's components and tokens.
- Both pages work in light and dark themes.
- Both pages remain usable at phone width: nothing is clipped and nothing forces the page to scroll sideways.
- The in-flight strip, the chart and the tables update every 5 seconds.
- The chart's window choice, legend isolation and hover readout work as described.
- Terminate, reject and errors are distinguishable without color.
- Configuration shows every setting with its source, groups them as listed, and the Changed filter shows only non-default settings.
- No file contents, header values, environment values or tokens appear anywhere.
- A failed fetch leaves the last data on screen with a clear message.
