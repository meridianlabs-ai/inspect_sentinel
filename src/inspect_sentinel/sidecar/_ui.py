import os
import time
from collections.abc import Callable
from pathlib import Path

from pydantic import BaseModel, ConfigDict
from starlette.applications import Starlette
from starlette.datastructures import MutableHeaders
from starlette.exceptions import HTTPException
from starlette.middleware import Middleware
from starlette.requests import Request as HttpRequest
from starlette.responses import (
    JSONResponse,
    PlainTextResponse,
    RedirectResponse,
    Response,
)
from starlette.routing import Mount
from starlette.staticfiles import StaticFiles
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from ._handler import Handler
from ._host import SidecarHost
from ._http import HEALTH_PATH, health_route
from ._ui_api import (
    api_routes,
    read_call,
    read_calls,
    read_decisions,
    read_ended,
    read_endpoint_calls,
    read_in_flight,
    read_model_roles,
    read_monitors,
    read_sample,
    read_session,
    read_sessions,
    read_status,
    task_routes,
)
from ._ui_auth import (
    LOGIN_PATH,
    addressed_to_loopback,
    login_routes,
    no_login_routes,
    signed_in,
)
from ._ui_calls import CallCounts
from ._ui_decisions import DecisionCounts
from ._ui_details import (
    instance_paths,
    monitor_rows,
    named_protocols,
    read_sentinel,
    top_protocol,
)
from ._ui_ended import EndedCalls
from ._ui_endpoints import EndpointCounts
from ._ui_models import API_PREFIX, ConfigurationResponse
from ._ui_monitors import MonitorCounts
from ._ui_roles import RoleCounts
from ._ui_runs import SeenSamples
from ._ui_sessions import Sessions
from ._ui_tasks import FileTasks

DIST = Path(__file__).parent.parent / "_view" / "dist"

_POLICY_FILE = "content-security-policy.json"
_FRAME_ANCESTORS_NONE = "frame-ancestors 'none'"
_HEADERS = {
    "x-content-type-options": "nosniff",
    "referrer-policy": "no-referrer",
    "x-frame-options": "DENY",
    # no other site is handed an answer, even one it can't read
    "cross-origin-resource-policy": "same-origin",
}
_CSP = "content-security-policy"
_API_FOLDER = API_PREFIX.strip("/")
_OPEN_PATHS = frozenset({HEALTH_PATH, LOGIN_PATH})
_SIGN_IN = {"error": f"Sign in at {LOGIN_PATH}."}
_NOT_SERVED = "This address is not served."
_ASSETS = "assets"
_IMMUTABLE = "private, max-age=31536000, immutable"


def built_app(dist: Path = DIST) -> Path:
    index = dist / "index.html"
    if not index.is_file():
        raise ValueError(
            f"{dist} has no built UI: there is no index.html in it. Build the health UI's frontend into it."
        )
    return dist


class _PolicyFile(BaseModel):
    model_config = ConfigDict(strict=True)

    version: int
    directives: dict[str, list[str]]


def _token(value: str, what: str) -> str:
    # a policy goes into a header: no space, `;`, `,`, control or non-ASCII character
    if not value or any(not 0x21 <= ord(c) <= 0x7E or c in ";," for c in value):
        raise ValueError(f"{what} {value!r} is not a policy token")
    return value


def _policy_string(text: str) -> str:
    built = _PolicyFile.model_validate_json(text)
    if built.version != 1:
        raise ValueError(f"version {built.version} is not version 1")
    if not built.directives:
        raise ValueError("it has no directives")
    parts: list[str] = []
    seen: set[str] = set()
    for name, sources in built.directives.items():
        _token(name, "directive")
        if name.lower() in seen:
            raise ValueError(f"directive {name!r} is named twice")
        seen.add(name.lower())
        if name.lower() == "frame-ancestors":
            raise ValueError(
                "frame-ancestors is set by the server, so the build must not set it"
            )
        parts.append(
            " ".join([name, *(_token(s, f"a source of {name!r}") for s in sources)])
        )
    return "; ".join([*parts, _FRAME_ANCESTORS_NONE])


def _policy(dist: Path) -> str:
    file = dist / _POLICY_FILE
    try:
        return _policy_string(file.read_text(encoding="utf-8"))
    except FileNotFoundError as ex:
        raise ValueError(
            f"{dist} has no {_POLICY_FILE}, so the UI cannot be served with its policy. Rebuild the health UI's frontend."
        ) from ex
    except (OSError, UnicodeDecodeError, ValueError) as ex:
        raise ValueError(f"{file} is not a valid {_POLICY_FILE}: {ex}") from ex


class _AppFiles(StaticFiles):
    def __init__(self, dist: Path, policy: str) -> None:
        super().__init__(directory=dist, html=True, follow_symlink=False)
        self._policy = policy

    async def get_response(self, path: str, scope: Scope) -> Response:
        # `path` is normalised, with no `..` left in it; compared without case,
        # as a filesystem that ignores case would find `api/x` for `API/x`
        folded = path.lower()
        if folded == _API_FOLDER or folded.startswith(_API_FOLDER + os.sep):
            # the API's paths are the API's: no file is looked up for one
            if scope["method"] in ("GET", "HEAD"):
                raise HTTPException(status_code=404)
            raise HTTPException(status_code=405, headers={"allow": "GET, HEAD"})
        response = await super().get_response(path, scope)
        response.headers[_CSP] = self._policy
        immutable = response.status_code in (200, 304) and path.startswith(
            _ASSETS + os.sep
        )
        response.headers["cache-control"] = _IMMUTABLE if immutable else "no-cache"
        return response


class _Session:
    # with no token, a request must be addressed to loopback: a page that
    # reaches it through a name pointed at loopback is not served
    def __init__(self, app: ASGIApp, token: str | None) -> None:
        self._app = app
        self._token = token

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "websocket":
            # the UI has no websocket, and none is served to anyone
            await send({"type": "websocket.close", "code": 1008})
            return
        if scope["type"] != "http":
            await self._app(scope, receive, send)
            return

        async def send_with_headers(message: Message) -> None:
            if message["type"] == "http.response.start":
                headers = MutableHeaders(scope=message)
                for name, value in _HEADERS.items():
                    headers[name] = value
                if _CSP not in headers:
                    # no answer is framed, whatever else its policy is
                    headers[_CSP] = _FRAME_ANCESTORS_NONE
            await send(message)

        path: str = scope["path"]
        if self._token is None:
            hosts = [value for name, value in scope["headers"] if name == b"host"]
            if path == HEALTH_PATH or addressed_to_loopback(hosts):
                await self._app(scope, receive, send_with_headers)
                return
            refused = PlainTextResponse(_NOT_SERVED, status_code=403)
            await refused(scope, receive, send_with_headers)
            return
        if path in _OPEN_PATHS or signed_in(HttpRequest(scope), self._token):
            await self._app(scope, receive, send_with_headers)
            return
        api = path == API_PREFIX or path.startswith(API_PREFIX + "/")
        refusal: Response = (
            RedirectResponse(LOGIN_PATH, status_code=303)
            if scope["method"] in ("GET", "HEAD") and not api
            else JSONResponse(_SIGN_IN, status_code=401)
        )
        await refusal(scope, receive, send_with_headers)


async def _failed(http: HttpRequest, exc: Exception) -> Response:
    # answered outside the middleware, so it carries the headers itself
    return PlainTextResponse(
        "Internal Server Error",
        status_code=500,
        headers={**_HEADERS, _CSP: _FRAME_ANCESTORS_NONE},
    )


def ui_app(
    handler: Handler,
    *,
    token: str | None,
    listen: Callable[[], str],
    secure: bool,
    configuration: ConfigurationResponse,
    notice: Callable[[], str | None] | None = None,
    out_of_service: Callable[[], bool] | None = None,
    dist: Path = DIST,
) -> Starlette:
    # with no token, no one signs in: the server listens on loopback only
    sign_in = no_login_routes() if token is None else login_routes(token, secure=secure)
    files = _AppFiles(built_app(dist), _policy(dist))
    # counted from now, for as long as the UI is served: a server with no UI
    # counts nothing
    counts = CallCounts()
    handler.count_calls(counts)
    # each stage the sentinel watches
    decisions = DecisionCounts(handler.watched_stages)
    handler.count_decisions(decisions)
    # all that gives the app numbers began at one instant, which every answer
    # that gives or reads a number sends, so that the app can tell a server
    # that started again, whose numbers begin again, by any one of them
    began = time.time()
    # and each session's totals and each sample's, as its calls end
    sessions = Sessions(
        handler.held_tasks()[0],
        live=(lambda: handler.held_tasks()[1], handler.calls_awaiting_reply),
        since=began,
    )
    seen = SeenSamples(sessions=sessions)
    handler.keep_runs(seen)
    # and the calls that ended latest, each with its session's number
    # naming only the monitors and protocols the configuration has
    # by the names the sentinel tree of `/api/configuration` gives them, and
    # only where the runner ran the very instance the configuration has
    known = instance_paths(handler)
    tree = read_sentinel(handler, handler.start_entry())
    ended = EndedCalls(
        session_of=sessions.number_of,
        sample_of=seen.number_of,
        known=known,
        named=named_protocols(tree),
        top_protocol=top_protocol(handler, tree),
        since=began,
    )
    handler.keep_ended(ended)
    # each monitor instance of the sentinel tree the configuration shows
    monitors = MonitorCounts(monitor_rows(handler), known=known)
    handler.count_monitors(monitors)
    # each judge model role of the server's own host; another host's calls
    # aren't the server's to count
    host = handler.host
    roles: RoleCounts | None = None
    # and each endpoint it may call, as `/api/configuration` lists them
    endpoints: EndpointCounts | None = None
    if isinstance(host, SidecarHost):
        roles = RoleCounts(host.role_rows())
        host.count_roles(roles)
        endpoints = EndpointCounts(list(host.endpoints))
        host.count_endpoints(endpoints)
    return Starlette(
        routes=[
            health_route(notice, out_of_service),
            *sign_in,
            *api_routes(
                # as the configuration has them, so that the two agree
                lambda: read_status(
                    handler,
                    started=configuration.process.started,
                    host=configuration.process.host,
                    listen=listen(),
                    notice=notice,
                ),
                configuration,
                lambda: read_in_flight(handler),
                lambda window: read_calls(counts, window),
                lambda: read_decisions(decisions),
                lambda: read_sessions(handler, sessions),
                lambda number: read_session(handler, sessions, seen, ended, number),
                lambda number: read_sample(handler, sessions, seen, ended, number),
                lambda number: read_call(sessions, ended, number),
                lambda: read_ended(ended),
                lambda: read_monitors(monitors),
                lambda: read_model_roles(roles, configuration.process.started),
                lambda: read_endpoint_calls(endpoints, configuration.process.started),
            ),
            # the tasks registered beforehand, which whoever runs the server
            # wrote, and those evals registered, as they are when asked
            *task_routes(
                FileTasks(handler.held_tasks()[0]),
                lambda: handler.held_tasks()[1],
                began,
            ),
            Mount("/", app=files),
        ],
        middleware=[Middleware(_Session, token=token)],
        exception_handlers={Exception: _failed},
    )
