from collections.abc import Callable
from datetime import datetime, timezone

import httpx
import pytest
from pydantic import BaseModel
from starlette.applications import Starlette

from inspect_sentinel.sidecar import Handler
from inspect_sentinel.sidecar._record_log import RecordLogError
from inspect_sentinel.sidecar._ui_api import api_routes, read_status
from inspect_sentinel.sidecar._ui_models import (
    API_PREFIX,
    ROUTES,
    UiConfiguration,
    UiEndpoint,
    UiGenerateSetting,
    UiModelRole,
    UiProcess,
    UiSentinelChildren,
    UiSentinelNode,
    UiSetting,
    UiSettingGroup,
    UiStatus,
    UiVersions,
)
from tests.sidecar._traffic import weather_rule

STARTED = datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc)
STATUS = UiStatus(
    serving=True,
    started=STARTED,
    host="sidecar-host",
    listen="127.0.0.1:8080",
    notice="A notice.",
)
CONFIGURATION = UiConfiguration(
    groups=[
        UiSettingGroup(
            name="Judging",
            settings=[
                UiSetting(
                    key="judging_timeout",
                    value=30.0,
                    unlimited=False,
                    source="file",
                    default=600.0,
                    default_unlimited=False,
                ),
                UiSetting(
                    key="review_timeout",
                    value=None,
                    unlimited=True,
                    source=None,
                    default=None,
                    default_unlimited=False,
                ),
            ],
        ),
        UiSettingGroup(
            name="Network",
            settings=[
                UiSetting(
                    key="envoy.headers",
                    value=["x-team"],
                    unlimited=False,
                    source="command line",
                    default=[],
                    default_unlimited=False,
                )
            ],
        ),
    ],
    tasks_loaded=4,
    certificate_expires=STARTED,
    process=UiProcess(
        started=STARTED,
        host="sidecar-host",
        versions=UiVersions(
            inspect_sentinel="1.0.0", inspect_ai="0.3.1", python="3.13.1"
        ),
        record_log_id="0123abcd",
        command_line=["sentinel serve", "--sentinel", "sentinel.yaml"],
    ),
    sentinel=[
        UiSentinelNode(
            name="threshold",
            registry_name="threshold",
            kind="protocol",
            stages=["tool_call"],
            version=None,
            params={"reject_at": 0.8},
            children=[
                UiSentinelChildren(
                    param="monitors",
                    nodes=[
                        UiSentinelNode(
                            name="suspicion",
                            registry_name="security_rules/suspicion",
                            kind="monitor",
                            stages=["tool_call"],
                            version=2,
                            params={"rules": ["a", "b"]},
                            children=[],
                        )
                    ],
                )
            ],
        )
    ],
    model_roles=[UiModelRole(role="monitor", model="mockllm/model")],
    generate_config=[
        UiGenerateSetting(key="timeout", value=60, withheld=False),
        UiGenerateSetting(key="extra_headers", value=["x-team"], withheld=False),
    ],
    endpoints=[
        UiEndpoint(
            name="policy",
            url="https://policy.internal/${ENV}",
            methods=["GET"],
            timeout=5.0,
            max_retries=2,
            idempotent=False,
            headers=["authorization"],
        )
    ],
)


class _Refusing:
    def write(self, entry: str) -> None:
        raise RecordLogError("The destination refused the entry.")


def _handler(*, failed: bool) -> Handler:
    handler = Handler(
        weather_rule(),
        record_log=_Refusing() if failed else None,
        record_log_fallback="fail_closed",
    )
    if failed:
        assert handler.flush_record_log(5)
    assert handler.record_log_failed is failed
    return handler


@pytest.mark.anyio
@pytest.mark.parametrize(
    ("path", "given"), [("/status", STATUS), ("/configuration", CONFIGURATION)]
)
async def test_each_route_answers_what_it_is_given(path: str, given: BaseModel) -> None:
    app = Starlette(routes=api_routes(lambda: STATUS, CONFIGURATION))
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="http://sidecar"
    ) as client:
        answered = await client.get(f"{API_PREFIX}{path}")

    assert answered.status_code == 200
    assert answered.headers["cache-control"] == "no-store"
    assert answered.json() == given.model_dump(mode="json")
    assert ROUTES[path].model_validate(answered.json()) == given


def test_every_route_in_the_document_is_served_and_no_other() -> None:
    served = {route.path for route in api_routes(lambda: STATUS, CONFIGURATION)}

    assert served == {API_PREFIX + path for path in ROUTES}


@pytest.mark.parametrize("failed", [False, True])
def test_read_status_says_whether_the_server_is_serving(failed: bool) -> None:
    status = read_status(
        _handler(failed=failed),
        started=STARTED,
        host="sidecar-host",
        listen="127.0.0.1:8080",
        notice=None,
    )

    assert status.serving is (not failed)
    assert status.started == STARTED
    assert status.listen == "127.0.0.1:8080"
    assert status.host == "sidecar-host"


def test_read_status_carries_the_notice() -> None:
    def status(notice: Callable[[], str | None] | None) -> UiStatus:
        return read_status(
            _handler(failed=False),
            started=STARTED,
            host="sidecar-host",
            listen="127.0.0.1:8080",
            notice=notice,
        )

    assert status(lambda: "Heads up.").notice == "Heads up."
    assert status(None).notice is None
