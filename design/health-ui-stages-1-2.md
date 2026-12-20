# Health UI, stages 1 and 2: Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** A barebones health app in ts-mono, built into inspect_sentinel and served by the sentinel server on a port of its own behind a token, showing a live status.

**Architecture:** ts-mono gets a third app, `apps/sentinel`, with the client layers (types, API client, queries, components) wired for one route. inspect_sentinel mounts ts-mono as a submodule, checks in the built app, and serves it with a read-only JSON API from a new listener that only `--ui-port` turns on. The API's shape is defined by pydantic models, written out as an OpenAPI file, from which the app's types are generated.

**Tech Stack:** React 19, Vite, TanStack Query, MSW and Vitest in ts-mono (pnpm, Turbo). Starlette, uvicorn, pydantic and pytest in inspect_sentinel (uv). Git LFS for the built app.

**Spec:** [health-ui-plan.md](health-ui-plan.md), stages 1 and 2, with [health-ui.md](health-ui.md) for what the shell shows. Stage 3 is planned later, one page at a time.

## Global Constraints

- Two repositories. Part A is one pull request to ts-mono. Part B is one pull request to inspect_sentinel, with one small ts-mono pull request (Task B6) that must merge before it.
- The submodule's commit must be on ts-mono's `main` before the inspect_sentinel pull request can merge.
- The UI and its API are served only on `--ui-port`. Never on `--port`, `--eval-port`, `--health-port` or the Envoy shim's port, and never under `/sentinel/`.
- The option is `--ui-port` (`ui_port` in the `server` stanza). The token is read from `INSPECT_SENTINEL_UI_TOKEN`.
- On the UI port the app is at `/`, the API under `/api/`, the sign-in page at `/login`, and `GET /health` answers as on every port.
- The UI is read-only. No route changes the server.
- The server downloads nothing at run time. A missing or unfetched built app is an error at start, not a fetch.
- No zustand store, no persistence, no VS Code support in the app.
- ts-mono: pnpm only; `workspace:*` for workspace dependencies; no `as` casts and no `!` in production code (lint-enforced); a function that handles its own errors is declared `(): void`, not `async`. Run `pnpm check`, `pnpm test` and `pnpm build` before pushing.
- inspect_sentinel: Python 3.11 syntax; every function annotated, tests included; async tests are `async def` marked `@pytest.mark.anyio`; no docstrings on private functions or `_`-prefixed modules' private names; docstring paragraphs are single unwrapped lines. Run `make check` and `make test` before committing.
- Pull request titles are Conventional Commits. The inspect_sentinel pull request is `feat:`. Do not edit `CHANGELOG.md` or version numbers.
- Never put account names, hosts or tokens from a real deployment in either repository.

## Review Focus

Conditions the spec implies and a person will meet. Each has a test in the task named.

1. **A checkout without Git LFS, or without the built app.** `dist/index.html` is then a pointer stub or absent. With `--ui-port`, the server refuses to start and says to run `git lfs pull`; without `--ui-port`, it starts as before. (B4)
2. **A wrong or malformed token.** Empty, a different length, non-ASCII, or a cookie from an earlier token: each is refused with a 401 or the sign-in page, never an exception. A sign-in body over 4096 bytes is refused with a 413. (B2)
3. **A path that is not a file of the app.** `/assets/../../pyproject.toml`, `/%2e%2e/x`, `/nope`: each is a 404 once signed in, and the sign-in redirect before. Nothing outside `dist` is ever read. (B4)
4. **The server goes away, or the token changes, while the page is open.** A failed fetch keeps the last status on screen with a message. A 401 sends the browser to `/login`. (A3)
5. **`--ui-port` equal to another port the server listens on.** The server refuses to start and names both options, rather than failing in uvicorn's bind. (B5)

---

# Part A: ts-mono

Built, and in review as [ts-mono #1031](https://github.com/meridianlabs-ai/ts-mono/pull/1031). The app's bundle is larger than it should be ([ts-mono #1030](https://github.com/meridianlabs-ai/ts-mono/issues/1030)); settle that before Task B6 checks in the built app.

Work in a branch `feat/sentinel-app` off ts-mono's `main`. Read `AGENTS.md`, `docs/scripts.md` and `apps/scout/design/react-query.md` first. `apps/scout` is the model for every file below; copy its form and leave out what this app does not use (library build, e2e, workers, VS Code, zustand).

## File structure

```
apps/sentinel/
  package.json            name "sentinel"; scripts as apps/scout, without lib, e2e and types:generate
  tsconfig.json           as apps/scout, include ["src"]
  eslint.config.js        as apps/scout, without the playwright config
  vite.config.ts          app build only
  vitest.config.ts        splitTestEnvironments, setupFiles ["src/test/setup-msw.ts"]
  index.html              title "Sentinel Health", root <div id="app">, THEME_BOOTSTRAP placeholder
  favicon.svg
  .prettierignore
  README.md
  src/
    main.tsx              the composition root: query client, API, render
    App.tsx               the page: header and the status section
    App.module.css
    theme/bootstrap.ts    createApplyTheme from @tsmono/theme/bootstrap
    types/api-types.ts    the API's types (hand-written here; generated in Task B6)
    api/api.ts            the SentinelUiApi interface
    api/api-server.ts     the fetch implementation
    state/api.tsx         ApiProvider and useApi
    app/server/queries.ts queryOptions factories
    app/server/useStatus.ts
    app/status/StatusCard.tsx        props only
    app/status/StatusSection.tsx     the container: hook to card
    test/setup-msw.ts
```

### Task A1: The app scaffold

**Files:**
- Create: `apps/sentinel/{package.json,tsconfig.json,eslint.config.js,vite.config.ts,vitest.config.ts,index.html,favicon.svg,.prettierignore}`
- Create: `apps/sentinel/src/{main.tsx,App.tsx,App.module.css,theme/bootstrap.ts,test/setup-msw.ts}`
- Test: `apps/sentinel/src/App.test.tsx`

**Interfaces:**
- Produces: `App: FC` exported from `src/App.tsx`, rendering a header and a `<main>`; the workspace package `sentinel` with scripts `build`, `dev`, `lint`, `typecheck`, `format`, `format:check`, `test`, `generate:css`.

- [ ] **Step 1: Write `package.json`.** Dependencies: `@tanstack/react-query`, `clsx`, `react`, `react-dom`. Dev dependencies: the `@tsmono/*` workspace packages scout lists except `inspect-common`, `inspect-components` and `scout-components`; `@swc/core`, `@vitejs/plugin-react-swc`, `vite`, `vitest`, `jsdom`, `msw`, `@testing-library/react`, `eslint`, `typescript-eslint`, `prettier`, `typescript` and `@typescript/native` with scout's aliases, `@types/node`, `@types/react`, `@types/react-dom`. Use the version ranges `apps/scout/package.json` uses, so the lockfile gains no new versions. Run `pnpm install` and `pnpm manypkg:check`.

- [ ] **Step 2: Write `vite.config.ts`.** App build only, following the app branch of `apps/scout/vite.config.ts`:
  - the React SWC plugin with the React Compiler and `panicThreshold: "all_errors"`;
  - `inlineThemeBootstrap(resolve(import.meta.dirname, "src/theme/bootstrap.ts"))`;
  - `contentSecurityPolicy(VIEWER_CSP_DIRECTIVES)`;
  - `warnIfWatchingWithoutSubmodule("inspect_sentinel")` and `copyDistToPythonRepo("inspect_sentinel")`;
  - `base: ""`, `build.outDir: "dist"`, `emptyOutDir: true`, `sourcemap: true`, hashed names under `assets/`;
  - `server.port: 5179`, `strictPort: true`, and a proxy of `/api`, `/login` and `/health` to `process.env.SENTINEL_UI_URL ?? "http://127.0.0.1:8910"` with `secure: false`.

- [ ] **Step 3: Write the failing test**

```tsx
// src/App.test.tsx
// @vitest-environment jsdom
it("shows the header", () => {
  render(<App />, { wrapper: withProviders(fakeApi()) });
  expect(screen.getByRole("banner")).toHaveTextContent("Sentinel");
  expect(screen.getByRole("banner")).toHaveTextContent("Health");
});
```

`withProviders` and `fakeApi` are defined in Task A3; until then render `<App />` bare.

- [ ] **Step 4: Run it.** `pnpm --filter sentinel test`. Expected: FAIL, `App` not found.

- [ ] **Step 5: Implement `App`, `main.tsx`, `index.html` and `theme/bootstrap.ts`.** The header is a `<header>` on `--bs-light` with a bottom border: a shield icon (`Icon` from `@tsmono/react`), "Sentinel", "›", "Health". No tabs, chip or footer yet; those are step 3.1 of the spec. Import the theme's CSS as `apps/scout/src/main.tsx` and its `App.css` do. `index.html` follows scout's, with `data-bs-theme="light"` and the `__APPLY_BROWSER_THEME__` call.

- [ ] **Step 6: Run the test, then the gates.** `pnpm --filter sentinel test` passes. `pnpm --filter sentinel build` writes `apps/sentinel/dist/index.html` and `dist/content-security-policy.json`.

- [ ] **Step 7: Commit.** `git commit -m "Add the sentinel health app's scaffold"`

### Task A2: The API client

**Files:**
- Create: `apps/sentinel/src/types/api-types.ts`, `src/api/api.ts`, `src/api/api-server.ts`
- Test: `apps/sentinel/src/api/api-server.test.ts`

**Interfaces:**
- Produces:

```ts
// types/api-types.ts — replaced by generated types in Task B6; keep these names
export interface UiStatus {
  serving: boolean;
  started: string; // ISO 8601, UTC
  host: string;
  listen: string; // "127.0.0.1:8900"
  notice: string | null;
}

// api/api.ts
export interface SentinelUiApi {
  getStatus(): Promise<UiStatus>;
}

// api/api-server.ts
export const apiServer = (customFetch?: typeof fetch): SentinelUiApi;
```

- [ ] **Step 1: Write the failing tests** with MSW (`server` from `src/test/setup-msw.ts`, which follows scout's without the EventSource polyfill):

```ts
it("reads the status", async () => {
  server.use(http.get("*/api/status", () => HttpResponse.json(STATUS)));
  await expect(apiServer().getStatus()).resolves.toEqual(STATUS);
});

it.each([401, 500])("raises an ApiError with status %i", async (status) => {
  server.use(http.get("*/api/status", () => HttpResponse.json({ error: "no" }, { status })));
  await expect(apiServer().getStatus()).rejects.toMatchObject({ status });
});

it("asks with a relative path, so the app works under any base", async () => {
  const seen: string[] = [];
  const spy: typeof fetch = (input, init) => { seen.push(String(input)); return fetch(input, init); };
  server.use(http.get("*/api/status", () => HttpResponse.json(STATUS)));
  await apiServer(spy).getStatus();
  expect(seen).toEqual(["api/status"]);
});
```

`STATUS` is a `UiStatus` literal checked with `satisfies`.

- [ ] **Step 2: Run them.** Expected: FAIL, `apiServer` not found.

- [ ] **Step 3: Implement.** One private `getJson<T>(path: string, isT: (value: unknown) => value is T): Promise<T>` that fetches with `credentials: "same-origin"`, throws `ApiError(status, message)` from `@tsmono/util` on a non-2xx answer, and narrows the parsed body with a type guard. `isUiStatus` is the guard; no casts.

- [ ] **Step 4: Run the tests.** Expected: PASS.

- [ ] **Step 5: Commit.** `git commit -m "Add the sentinel app's API client"`

### Task A3: The query layer and the status card

**Files:**
- Create: `apps/sentinel/src/state/api.tsx`, `src/app/server/queries.ts`, `src/app/server/useStatus.ts`, `src/app/status/StatusCard.tsx`, `src/app/status/StatusSection.tsx`, `src/test/providers.tsx`
- Modify: `apps/sentinel/src/App.tsx`, `src/main.tsx`
- Test: `src/app/status/StatusSection.test.tsx`, `src/app/status/StatusCard.test.tsx`

**Interfaces:**
- Consumes: `SentinelUiApi`, `UiStatus` (Task A2).
- Produces:

```ts
// state/api.tsx
export const ApiProvider: FC<{ api: SentinelUiApi; children: ReactNode }>;
export const useApi: () => SentinelUiApi;

// app/server/queries.ts — every query key in the app is built here
export const STATUS_REFETCH_MS = 5000;
export const statusOptions = (api: SentinelUiApi) =>
  queryOptions({
    queryKey: ["status"] as const,
    queryFn: () => api.getStatus(),
    refetchInterval: STATUS_REFETCH_MS,
  });

// app/server/useStatus.ts
export interface Polled<T> { data: T | undefined; error: Error | null; updatedAt: number; }
export const useStatus: () => Polled<UiStatus>;

// app/status/StatusCard.tsx — props only, no hooks that fetch
export const StatusCard: FC<{ status: UiStatus | undefined; error: Error | null }>;

// test/providers.tsx
export const fakeApi: (overrides?: Partial<SentinelUiApi>) => SentinelUiApi;
export const withProviders: (api: SentinelUiApi) => FC<{ children: ReactNode }>;
```

`useStatus` returns the query's `data`, `error` and `dataUpdatedAt`. It does not use `useAsyncDataFromQuery`, because that drops the last data when a refetch fails, and this app must keep it.

- [ ] **Step 1: Write the failing tests**

```tsx
// StatusCard.test.tsx
it("shows a loading state before the first answer", ...);        // status undefined, error null → LoadingBar
it("shows Serving, the host and the listen address", ...);       // STATUS → "Serving", "sentinel-1", "127.0.0.1:8900"
it("shows Out of service when the server is not serving", ...);  // serving: false → "Out of service"
it("keeps the last status and says the server could not be reached", ...);
// status STATUS, error new Error("x") → "Serving" still shown, and "could not be reached"
it("shows the error alone when there is no status yet", ...);    // undefined + error → ErrorPanel

// StatusSection.test.tsx
it("shows the status the API answers with", async () => {
  render(<StatusSection />, { wrapper: withProviders(fakeApi({ getStatus: () => Promise.resolve(STATUS) })) });
  expect(await screen.findByText("Serving")).toBeInTheDocument();
});
it("keeps the last status when a later fetch fails", async () => { ... });
// getStatus answers STATUS once, then rejects; refetch; "Serving" and "could not be reached" both shown
```

- [ ] **Step 2: Run them.** Expected: FAIL.

- [ ] **Step 3: Implement.** `StatusCard` uses `Card`, `CardHeader`, `CardBody`, `LoadingBar` and `ErrorPanel` from `@tsmono/react`; check each one's props in its source. `main.tsx` builds the `QueryClient` with `defaultRetry` from `@tsmono/react` and a `QueryCache` whose `onError` sends the browser to the sign-in page on a 401:

```ts
new QueryCache({
  onError: (error) => {
    if (error instanceof ApiError && error.status === 401) window.location.assign("login");
  },
});
```

- [ ] **Step 4: Add the 401 test** in `src/main.test.tsx` or beside the query client's factory (`createQueryClient(onUnauthorized: () => void)` exported from `src/app/server/queryClient.ts`, which `main.tsx` calls with the `location.assign`): a query that rejects with `new ApiError(401, "no")` calls `onUnauthorized` once; one that rejects with a 500 does not.

- [ ] **Step 5: Run the tests.** Expected: PASS. Then un-bare the `App` test of Task A1 with `withProviders(fakeApi())`.

- [ ] **Step 6: Commit.** `git commit -m "Add the sentinel app's status query and card"`

### Task A4: The app in the monorepo

**Files:**
- Modify: `tooling/vite-plugins/python-repo.test.js` only if a case is missing (see step 1)
- Modify: `AGENTS.md` (the app in the list of consumers), `docs/submodule-guide.md` (add the inspect_sentinel path)
- Create: `apps/sentinel/README.md`

- [ ] **Step 1: Verify the build is inert elsewhere.** (Turbo does not pass `TSMONO_PYTHON_ROOT_*` on to a task, so add `--env-mode=loose` to the second `pnpm build` here; found when this step was run.) From ts-mono's root, not mounted in any Python repository, run `pnpm build`. Expected: all three apps build, and no line says `Copied`. Then, with `TSMONO_PYTHON_ROOT_INSPECT_SCOUT` set to a scratch directory holding a `pyproject.toml` with `name = "inspect_scout"`, run `pnpm build` again. Expected: the scratch directory gains only `src/inspect_scout/_view/dist`, holding scout's app, and nothing for `inspect_sentinel`.

- [ ] **Step 2: Write `apps/sentinel/README.md`**, following `apps/scout/README.md`: what the app is, that the sentinel server serves it on `--ui-port`, the commands, and how to run `pnpm dev` against a local server (`SENTINEL_UI_URL`, signing in once at `/login`).

- [ ] **Step 3: Run the gates from the root.** `pnpm check && pnpm test && pnpm build`. Expected: all pass.

- [ ] **Step 4: Look at it.** `pnpm --filter sentinel dev`, open `http://localhost:5179`. With no server running, the header shows and the card shows the error state. Check light and dark.

- [ ] **Step 5: Commit, review, open the pull request.** `git commit -m "Document the sentinel health app"`. Run a code review pass in a fresh context before opening. Title: `Add a barebones Sentinel health app`.

---

# Part B: inspect_sentinel

Work in a branch `feat/ui-port` off inspect_sentinel's `main`, after Part A has merged. Read `AGENTS.md` and `CONTRIBUTING.md`. `sidecar/_eval_endpoint.py` (its token check and its schema file) and `sidecar/_serve.py` (`apps`, `Listener`, `ServerSettings`) are the models.

## File structure

```
src/inspect_sentinel/
  _view/
    __init__.py           empty
    .gitignore            "turbo/"
    openapi.json          generated by sidecar/_ui_models.py
    dist/                 the built app, in Git LFS
    ts-mono/              the submodule
  sidecar/
    _ui_models.py         the API's pydantic models and openapi()
    _ui_auth.py           the token, the cookie, the sign-in routes
    _ui_api.py            the API's routes
    _ui.py                the UI port's app: dist, headers, assembly
    _serve.py             --ui-port, ui_port, the listener
tests/sidecar/
    test_ui_models.py  test_ui_auth.py  test_ui_api.py  test_ui.py
    test_cli.py           --ui-port cases added
```

### Task B1: The models and the OpenAPI file

**Files:**
- Create: `src/inspect_sentinel/sidecar/_ui_models.py`, `src/inspect_sentinel/_view/__init__.py`, `src/inspect_sentinel/_view/openapi.json`
- Test: `tests/sidecar/test_ui_models.py`

**Interfaces:**
- Produces:

```python
class UiStatus(BaseModel):
    """What the UI's header shows of the server."""
    model_config = ConfigDict(extra="forbid")
    serving: bool
    started: datetime        # UTC, timezone-aware
    host: str                # the machine's host name
    listen: str              # "<host>:<port>" of the port proxies call
    notice: str | None = None

API_PREFIX = "/api"
ROUTES: dict[str, type[BaseModel]] = {"/status": UiStatus}   # path under API_PREFIX -> its answer
def openapi() -> dict[str, Any]: ...
OPENAPI_FILE: Path   # src/inspect_sentinel/_view/openapi.json
```

`openapi()` returns an OpenAPI 3.1 document: `info.title` "Sentinel UI API", one `get` per entry of `ROUTES` at `API_PREFIX + path` with `operationId` the path's name (`status`) and a 200 answer of `application/json` referring to the model, and `components.schemas` from `pydantic.json_schema.models_json_schema(..., ref_template="#/components/schemas/{model}")`. Running the module (`python -m inspect_sentinel.sidecar._ui_models`) rewrites `OPENAPI_FILE` with `json.dumps(openapi(), indent=2) + "\n"`, as `_eval_endpoint.py` does for its schema.

- [ ] **Step 1: Write the failing tests**

```python
def test_the_openapi_file_is_current() -> None:
    assert json.loads(OPENAPI_FILE.read_text()) == openapi()

def test_every_route_answers_with_a_model_the_document_defines() -> None:
    document = openapi()
    for path, model in ROUTES.items():
        answer = document["paths"][API_PREFIX + path]["get"]["responses"]["200"]
        ref = answer["content"]["application/json"]["schema"]["$ref"]
        assert ref == f"#/components/schemas/{model.__name__}"
        assert model.__name__ in document["components"]["schemas"]
```

- [ ] **Step 2: Run them.** `.venv/bin/pytest tests/sidecar/test_ui_models.py -v`. Expected: FAIL on import.
- [ ] **Step 3: Implement, then write the file** with `python -m inspect_sentinel.sidecar._ui_models`.
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(sidecar): the health UI's status model and OpenAPI file"`

### Task B2: The token and the sign-in

**Files:**
- Create: `src/inspect_sentinel/sidecar/_ui_auth.py`
- Test: `tests/sidecar/test_ui_auth.py`

**Interfaces:**
- Produces:

```python
UI_TOKEN_VARIABLE = "INSPECT_SENTINEL_UI_TOKEN"
COOKIE = "sentinel_ui"
LOGIN_PATH = "/login"
MAX_LOGIN_BYTES = 4096

def session_value(token: str) -> str: ...
# hex HMAC-SHA256 keyed by the token over b"inspect_sentinel.ui.session"; the cookie's value, so the cookie never holds the token

def signed_in(http: HttpRequest, token: str) -> bool: ...
# True for a COOKIE equal to session_value(token), or an "Authorization: Bearer <token>" header; hmac.compare_digest on bytes

def login_routes(token: str, *, secure: bool) -> list[Route]: ...
# GET  /login: the sign-in page, 200
# POST /login: form field "token"; right -> 303 to "/" with the cookie; wrong -> the page again, 401
```

The cookie is `HttpOnly`, `SameSite=Strict`, `Path=/`, a session cookie with no `Max-Age`, and `Secure` when `secure` is True. The token is never accepted in a URL, because uvicorn's access log writes query strings. The sign-in page is plain HTML with one password field named `token` and a submit button: no script and no inline style, so it needs nothing from the app's Content-Security-Policy. A wrong token's page says "That token was not accepted." Read the body with `read_within(http, MAX_LOGIN_BYTES)` from `_http.py`, and answer a 413 when it returns None.

- [ ] **Step 1: Write the failing tests**, through a `Starlette(routes=login_routes(TOKEN, secure=...))` and `httpx.AsyncClient` with `ASGITransport`, as the other sidecar tests call apps:

```python
@pytest.mark.anyio
async def test_the_right_token_sets_the_cookie_and_goes_to_the_app() -> None:
    # POST /login token=TOKEN -> 303, location "/", set-cookie sentinel_ui=session_value(TOKEN)
    # with HttpOnly, SameSite=strict, Path=/, and no Max-Age or Expires

@pytest.mark.anyio
@pytest.mark.parametrize("secure", [True, False])
async def test_the_cookie_is_secure_only_over_tls(secure: bool) -> None: ...

@pytest.mark.anyio
@pytest.mark.parametrize("given", ["", "wrong", TOKEN + "x", TOKEN[:-1], "tøken", " " + TOKEN])
async def test_a_wrong_token_is_refused_with_the_page_again(given: str) -> None:
    # 401, no set-cookie, body holds "That token was not accepted."

@pytest.mark.anyio
async def test_a_sign_in_larger_than_the_limit_is_not_read() -> None:
    # POST /login with a body of MAX_LOGIN_BYTES + 1 -> 413, no set-cookie

@pytest.mark.parametrize(
    ("headers", "expected"),
    [
        ({"cookie": f"sentinel_ui={session_value(TOKEN)}"}, True),
        ({"authorization": f"Bearer {TOKEN}"}, True),
        ({"cookie": f"sentinel_ui={session_value('an earlier token')}"}, False),
        ({"cookie": f"sentinel_ui={TOKEN}"}, False),          # the token itself is not a session
        ({"authorization": f"Bearer {TOKEN}x"}, False),
        ({"authorization": "Bearer tøken"}, False),
        ({}, False),
    ],
)
def test_signed_in(headers: dict[str, str], expected: bool) -> None: ...

def test_the_sign_in_page_has_no_script_and_no_inline_style() -> None: ...
```

- [ ] **Step 2: Run them.** Expected: FAIL on import.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS on asyncio and trio.
- [ ] **Step 5: Commit.** `git commit -m "feat(sidecar): the health UI's token and sign-in"`

### Task B3: The API's routes

**Files:**
- Create: `src/inspect_sentinel/sidecar/_ui_api.py`
- Test: `tests/sidecar/test_ui_api.py`

**Interfaces:**
- Consumes: `UiStatus`, `API_PREFIX`, `ROUTES` (B1).
- Produces:

```python
def read_status(
    handler: Handler, *, started: datetime, listen: str, notice: Callable[[], str | None] | None
) -> UiStatus: ...
# serving is `not handler.record_log_failed`; host is socket.gethostname(); notice is notice() if given

def api_routes(status: Callable[[], UiStatus]) -> list[Route]: ...
# GET /api/status -> the model as JSON, with "cache-control: no-store"
```

A route holds no logic: it calls the reader it is given and returns the model with `model_dump(mode="json")`. Later routes are added the same way: a reader, a model, an entry in `ROUTES`.

- [ ] **Step 1: Write the failing tests**

```python
@pytest.mark.anyio
async def test_status_answers_what_the_reader_gives() -> None:
    # api_routes(lambda: STATUS); GET /api/status -> 200, body == STATUS.model_dump(mode="json"),
    # cache-control no-store, and UiStatus.model_validate(body) round-trips

def test_every_route_in_the_document_is_served_and_no_other() -> None:
    # {route.path for route in api_routes(...)} == {API_PREFIX + path for path in ROUTES}

@pytest.mark.parametrize("failed", [False, True])
def test_read_status_says_whether_the_server_is_serving(failed: bool) -> None:
    # a handler whose record log has failed under fail_closed -> serving False; build it as tests/sidecar/test_record_log.py does

def test_read_status_carries_the_notice() -> None: ...
```

- [ ] **Step 2: Run them.** Expected: FAIL on import.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS.
- [ ] **Step 5: Commit.** `git commit -m "feat(sidecar): the health UI's status route"`

### Task B4: The UI port's app

**Files:**
- Create: `src/inspect_sentinel/sidecar/_ui.py`
- Test: `tests/sidecar/test_ui.py`

**Interfaces:**
- Consumes: `login_routes`, `signed_in`, `LOGIN_PATH` (B2); `api_routes`, `read_status` (B3); `health_route` (`_http.py`).
- Produces:

```python
DIST = Path(__file__).parent.parent / "_view" / "dist"

def built_app(dist: Path = DIST) -> Path: ...
# returns dist. Raises ValueError if dist/index.html is absent ("... has no built UI ...") or begins
# "version https://git-lfs.github.com/spec/v1" ("... is a Git LFS pointer: run `git lfs pull` ...")

def ui_app(
    handler: Handler,
    *,
    token: str,
    listen: str,
    started: datetime,
    secure: bool,
    notice: Callable[[], str | None] | None = None,
    out_of_service: Callable[[], bool] | None = None,
    dist: Path = DIST,
) -> Starlette: ...
```

What the app answers:

| Request | Not signed in | Signed in |
|---|---|---|
| `GET /health` | as on every port | the same |
| `GET`, `POST /login` | the sign-in routes | the same |
| `GET /api/...` | 401, `{"error": "Sign in at /login."}` | the route, or 404 |
| `GET /`, `GET /<file of dist>` | 303 to `/login` | the file |
| any other path or method | 303 to `/login` for a GET, else 401 | 404 or 405 |

- Files are served with Starlette's `StaticFiles(directory=dist, html=True)`, which refuses paths outside its directory. There is no fallback to `index.html` for unknown paths.
- Every answer carries `x-content-type-options: nosniff` and `referrer-policy: no-referrer`. Every answer for a file of the app carries the `content-security-policy` built from `dist/content-security-policy.json` with `frame-ancestors 'none'` appended. Read `inspect_scout/_view/_csp.py` for the file's format and write the smallest reader of it here; do not import inspect_scout's private module.
- `index.html` is served with `cache-control: no-cache`; files under `assets/`, whose names carry a hash, with `public, max-age=31536000, immutable`.
- The check for a session is one piece of middleware in front of everything but `/health` and `/login`, so a route added later cannot be left unguarded.

- [ ] **Step 1: Write the failing tests**, against a `dist` made in `tmp_path` with `index.html`, `assets/app-abc123.js` and a `content-security-policy.json` in the built format, and a file `secret.txt` beside `dist`:

```python
@pytest.mark.anyio
@pytest.mark.parametrize("path", ["/", "/index.html", "/assets/app-abc123.js", "/nope"])
async def test_a_page_not_signed_in_goes_to_the_sign_in(path: str) -> None:  # 303, location "/login"

@pytest.mark.anyio
async def test_the_api_not_signed_in_is_refused() -> None:  # GET /api/status -> 401 JSON, no redirect

@pytest.mark.anyio
async def test_signed_in_the_app_and_its_api_are_served() -> None:
    # sign in through POST /login, then GET / -> 200 index.html; GET /api/status -> 200 and a UiStatus

@pytest.mark.anyio
@pytest.mark.parametrize(
    "path", ["/nope", "/assets/../../secret.txt", "/%2e%2e/secret.txt", "/..%2fsecret.txt", "/assets/"]
)
async def test_a_path_that_is_not_a_file_of_the_app_is_not_found(path: str) -> None:
    # signed in -> 404, and "secret" not in the body

@pytest.mark.anyio
async def test_health_needs_no_sign_in() -> None:  # GET /health -> 200 "ok"

@pytest.mark.anyio
async def test_the_app_is_served_with_its_policy_and_headers() -> None:
    # content-security-policy holds the file's script-src and "frame-ancestors 'none'";
    # nosniff and no-referrer present; index.html no-cache; the asset immutable

@pytest.mark.anyio
@pytest.mark.parametrize("method", ["POST", "PUT", "DELETE", "PATCH"])
async def test_nothing_but_the_sign_in_takes_a_write(method: str) -> None:
    # signed in, method on /api/status and on / -> 405

def test_a_dist_that_was_never_fetched_is_refused(tmp_path: Path) -> None:
    # index.html holding an LFS pointer -> ValueError matching "git lfs pull"

def test_a_missing_dist_is_refused(tmp_path: Path) -> None:  # ValueError matching "no built UI"
```

- [ ] **Step 2: Run them.** Expected: FAIL on import.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the tests.** Expected: PASS on asyncio and trio.
- [ ] **Step 5: Commit.** `git commit -m "feat(sidecar): the health UI's app, behind its token"`

### Task B5: `--ui-port`

**Files:**
- Modify: `src/inspect_sentinel/sidecar/_serve.py` (`ServerSettings`, the `serve` command's options, `_option_defaults` if it lists options by name, `apps`, `serve`)
- Test: `tests/sidecar/test_cli.py`, `tests/sidecar/test_ui.py`

**Interfaces:**
- Consumes: `ui_app`, `built_app` (B4); `UI_TOKEN_VARIABLE` (B2).
- Produces: the option `--ui-port PORT` with help `f"Serve the health UI on a port of its own, with a token from {UI_TOKEN_VARIABLE}."`; `ServerSettings.ui_port: int | None = None`; `apps(..., ui_port: int | None = None, host: str = "127.0.0.1")`; `serve(..., ui_port: int | None = None)`.

`apps` appends `Listener(ui_app(...), ui_port)` when `ui_port` is given: TLS when the server has a certificate (`Listener.tls` True, so `secure` is `tls is not None`), no client certificate. `listen` is `f"{host}:{port}"` and `started` is `datetime.now(timezone.utc)` taken when `apps` runs. With `ui_port`, `apps` raises `ValueError`:

- if `INSPECT_SENTINEL_UI_TOKEN` is unset or empty: `"The health UI has a port of its own, and needs a token in INSPECT_SENTINEL_UI_TOKEN."`;
- if `built_app()` raises, with its message;
- if `ui_port` equals `port`, `eval_port` or `health_port`, naming both options. `serve` makes the same check against the Envoy shim's port.

- [ ] **Step 1: Write the failing tests**

```python
def test_ui_port_is_read_from_the_command_line_and_the_file() -> None:
    # serve_options("--sentinel", ..., "--ui-port", "8910")["ui_port"] == 8910;
    # a configuration file with `server: {ui_port: 8911}` gives 8911; the command line wins over the file

def test_without_ui_port_no_listener_serves_the_ui(monkeypatch: pytest.MonkeyPatch) -> None:
    # apps(handler) with the token set: no listener answers GET / with the app or GET /api/status with 200

@pytest.mark.anyio
async def test_the_ui_is_served_only_on_its_port(monkeypatch: pytest.MonkeyPatch) -> None:
    # apps(handler, port=8900, eval_port=8901, health_port=8902, ui_port=8910) with both tokens set:
    # on each listener but the UI's, GET /, GET /login and GET /api/status are each 404 or 405;
    # on the UI's, GET /login is 200

def test_ui_port_without_a_token_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    # ValueError matching "INSPECT_SENTINEL_UI_TOKEN"; the same for a token of ""

@pytest.mark.parametrize("other", ["port", "eval_port", "health_port"])
def test_ui_port_equal_to_another_port_is_refused(other: str, ...) -> None:
    # ValueError naming --ui-port and the other option

def test_ui_port_with_no_built_app_is_refused(...) -> None:  # DIST patched to an empty directory

def test_the_ui_listener_takes_tls_and_asks_for_no_client_certificate() -> None:
    # the UI's Listener has tls True and client_certificate False
```

- [ ] **Step 2: Run them.** Expected: FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run the sidecar's tests.** `.venv/bin/pytest tests/sidecar -q`. Expected: PASS, the earlier tests included.
- [ ] **Step 5: Commit.** `git commit -m "feat(sidecar): --ui-port, the health UI's listener"`

### Task B6: The submodule, the generated types and the built app

**Files (inspect_sentinel):**
- Create: `.gitmodules`, `.gitattributes`, `src/inspect_sentinel/_view/.gitignore`, `src/inspect_sentinel/_view/dist/**` (built), the gitlink `src/inspect_sentinel/_view/ts-mono`
- Modify: `pyproject.toml` (`[tool.hatch.build]`)
- Test: `tests/test_package.py`

**Files (ts-mono, a branch `feat/sentinel-generated-types`):**
- Create: `apps/sentinel/scripts/generate-types.js`, `apps/sentinel/src/types/generated.ts`
- Modify: `apps/sentinel/package.json` (script `"types:generate": "node scripts/generate-types.js"`, dev dependency `openapi-typescript` at scout's range), `apps/sentinel/src/types/api-types.ts`, `apps/sentinel/eslint.config.js` and `.prettierignore` (ignore `src/types/generated.ts`)

**Interfaces:**
- Produces: `api-types.ts` becomes `export type UiStatus = components["schemas"]["UiStatus"];` over `generated.ts`. No other file of the app changes; if one must, the hand-written type of Task A2 was wrong and is fixed here.

- [ ] **Step 1: Check Git LFS.** `git lfs version` must answer. If it does not, stop and install it; a `dist` committed without it is committed as plain files.

- [ ] **Step 2: Add the submodule.** `git submodule add https://github.com/meridianlabs-ai/ts-mono.git src/inspect_sentinel/_view/ts-mono`, then `cd` into it, `pnpm install`, and branch `feat/sentinel-generated-types`.

- [ ] **Step 3: Write `generate-types.js`**, following `apps/scout/scripts/generate-types.js` without the `JsonValue` transform: it reads `src/inspect_sentinel/_view/openapi.json` under `requirePythonRepoRoot("inspect_sentinel")` and writes `src/types/generated.ts`. Run `pnpm --filter sentinel types:generate`, replace `api-types.ts`, and run `pnpm check && pnpm test`. Expected: PASS with no change outside the files listed.

- [ ] **Step 4: Land the ts-mono change.** Commit, review, open the pull request `Generate the Sentinel health app's types from its OpenAPI file`, and wait for it to merge. Then check out the merged commit of `main` in the submodule.

- [ ] **Step 5: Track the built app in LFS and package it.**

```
# .gitattributes
src/inspect_sentinel/_view/dist/** filter=lfs diff=lfs merge=lfs -text
```

```toml
# pyproject.toml, [tool.hatch.build]
exclude = ["docs/", "tests/", "design/", "src/inspect_sentinel/_view/ts-mono"]
artifacts = ["src/**/py.typed", "src/inspect_sentinel/_view/dist"]
```

- [ ] **Step 6: Write the failing test** in `tests/test_package.py`:

```python
def test_the_checkout_holds_a_built_ui() -> None:
    # built_app() returns without raising: index.html is there and is not an LFS pointer.
    # Skipped, with the reason, when `git lfs` is not installed and index.html is a pointer.
```

- [ ] **Step 7: Build.** In the submodule, `pnpm turbo run build --filter=sentinel`. Expected: a line `Copied … → …/src/inspect_sentinel/_view/dist`. Run the test: PASS.

- [ ] **Step 8: Check what the wheel holds.** Build one as CI's `py-build` job does, then `python -m zipfile -l dist/*.whl`. Expected: `inspect_sentinel/_view/dist/index.html` and its `assets/` are listed, `inspect_sentinel/_view/openapi.json` is listed, and no path holds `ts-mono`.

- [ ] **Step 9: Commit.** `git lfs ls-files` must list the files of `dist`. The hooks directory may be read-only; if `git push` later fails on the LFS hook, run `git lfs push origin <branch>` first. `git commit -m "build: mount ts-mono and check in the built health UI"`

### Task B7: CI

**Files:**
- Modify: `.github/workflows/build.yaml`, `.github/workflows/publish.yaml`
- Modify: `tests/test_workflow_cache.py` only if it pins the workflow's jobs and now fails

Follow inspect_scout's `build.yaml` for each job's form, with the action versions this repository already pins.

- [ ] **Step 1: Check out LFS where the built app is needed.** Add `lfs: true` to the checkout of `py-test` and `py-build` in `build.yaml`, and `lfs: true` to the `with:` of the shared `build-python-dist.yml` in `publish.yaml`, with scout's comment.

- [ ] **Step 2: Verify the wheel in `py-build`.** After "Verify package", a step that fails unless the built wheel holds `inspect_sentinel/_view/dist/index.html` whose first line is `<!doctype html>` and holds no path containing `ts-mono`. Use `python -I` and `zipfile` inline; no new script.

- [ ] **Step 3: Add `submodule-on-main`**, as scout's job, for `src/inspect_sentinel/_view/ts-mono`.

- [ ] **Step 4: Add `ui-dist-validation`**: checkout with `submodules: true` and `lfs: true`; pnpm and Node 22 as scout sets them up; `pnpm install --frozen-lockfile`; `pnpm check`; `pnpm --filter sentinel types:generate` and `git -C src/inspect_sentinel/_view/ts-mono diff --exit-code -- apps/sentinel/src/types/generated.ts`; `pnpm turbo run build --filter=sentinel`; `git diff --exit-code src/inspect_sentinel/_view/dist`. Each failure prints the command that fixes it.

- [ ] **Step 5: Prove each check fails when it should.** Locally: change one byte of `dist/index.html` and run the last diff (fails); add a field to `UiStatus` without regenerating and run `pytest tests/sidecar/test_ui_models.py` (fails); regenerate `openapi.json` without `types:generate` and run the types diff (fails). Restore each.

- [ ] **Step 6: Commit.** `git commit -m "ci: check the health UI's submodule, types, dist and wheel"`

### Task B8: Documentation, and the whole thing running

**Files:**
- Modify: `docs/server.qmd` (the options table near `--eval-port`, and a section "The health UI")
- Modify: `CONTRIBUTING.md` (a section "The health UI's frontend"), `AGENTS.md` (the submodule pointer rule, as inspect_scout's AGENTS.md states it, with this repository's path)
- Modify: `design/README.md` (rows for `health-ui.md`, `health-ui-plan.md`; the count of documents), `design/health-ui-plan.md` (mark stages 1 and 2 built)
- Test: `tests/sidecar/test_envoy.py`
- Delete: this file, once the pull request has merged (git keeps it)

- [ ] **Step 1: Write the failing test** beside the existing `/sentinel/info` test in `tests/sidecar/test_envoy.py`, which starts Envoy and a server in Docker:

```python
@pytest.mark.parametrize("path", ["/", "/login", "/api/status", "/sentinel/health", "/sentinel/login"])
def test_the_health_ui_cannot_be_had_through_envoy(stack: ..., path: str) -> None:
    # the stack's server is started with --ui-port and a token; GET {stack.url}{path} is a 404
```

If the fixture cannot start the server with extra options, add a parameter to it; do not start a second stack.

- [ ] **Step 2: Run it.** This suite is opt-in (Docker). Expected: PASS once the fixture passes `--ui-port`; a FAIL here is a real finding, and stops the work.

- [ ] **Step 3: Write `docs/server.qmd`.** The table row: `--ui-port` | none | Serve the health UI on a separate port, with a token from `INSPECT_SENTINEL_UI_TOKEN`. The section says, in the docs' plain style: what the UI is; that it is off unless `--ui-port` is given; that no proxy forwards the port, so an agent that can reach the model proxy cannot reach it; how to make a token (`python -c "import secrets; print(secrets.token_urlsafe(32))"`) and sign in; the ways to reach the port (the same machine, an SSH tunnel, `kubectl port-forward`, an internal ingress that agents' sandboxes can't reach); and that it must not be given a route in the model proxy.

- [ ] **Step 4: Write `CONTRIBUTING.md`'s section**: Python-only work needs neither Node nor the submodule, but needs `git lfs install` for the UI to be served from a checkout; frontend work needs `git submodule update --init` and `pnpm install` in the submodule; a change that touches both repositories lands in ts-mono first, then here with the pointer, `openapi.json` and `dist` (the order of Task B6); and the commands that regenerate each checked-in file.

- [ ] **Step 5: Run it for real.**

```bash
export INSPECT_SENTINEL_UI_TOKEN=$(python -c "import secrets; print(secrets.token_urlsafe(32))")
.venv/bin/sentinel serve --sentinel examples/<any example's configuration> --ui-port 8910
```

Open `http://127.0.0.1:8910/`. Expected: the sign-in page; a wrong token is refused; the right one shows the header and a card reading "Serving" with the host and `127.0.0.1:8900`; the card refreshes every 5 seconds; stopping the server leaves the last status with "could not be reached". `curl -i http://127.0.0.1:8900/` and `/login` and `/api/status` on the proxies' port: each a 404. Repeat the sign-in with `--tls-cert` and `--tls-key` and check the cookie is `Secure`.

- [ ] **Step 6: Run everything.** `make check && make test`, and the opt-in Docker suite that covers `test_envoy.py`. Record the results for the pull request.

- [ ] **Step 7: Review and open the pull request.** A code review pass in a fresh context, then a second; fix or dismiss each finding. Title: `feat(sidecar): serve a health UI on a port of its own`. The description says which tests ran with their results, has the `### Agent review` section, and links the two ts-mono pull requests.

---

## What this plan leaves to the implementer

- The sign-in page's markup and the status card's layout, within the constraints given.
- How the session middleware is written (a Starlette `BaseHTTPMiddleware`, a pure ASGI wrapper, or a route wrapper), so long as it guards everything but `/health` and `/login`.
- The exact wording of error messages not quoted above.

## What comes next

Step 3.1 of [health-ui-plan.md](health-ui-plan.md), the shell: tabs, the status chip, uptime, the notice band, and the footer with "Updated" and Live / Paused. It adds no route. It starts with a short design of its own.
