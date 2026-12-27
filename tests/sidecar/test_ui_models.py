import json
from datetime import datetime, timezone

import pytest
from pydantic import ValidationError

from inspect_sentinel.sidecar._ui_models import (
    OPENAPI_FILE,
    StatusResponse,
    openapi,
)


def test_the_openapi_file_is_current() -> None:
    # rewrite it with: python -m inspect_sentinel.sidecar._ui_models
    assert json.loads(OPENAPI_FILE.read_text()) == openapi()


@pytest.mark.parametrize(
    ("started", "accepted"),
    [
        (datetime(2026, 1, 2, 3, 4, 5, tzinfo=timezone.utc), True),
        (datetime(2026, 1, 2, 3, 4, 5), False),
    ],
    ids=["aware", "naive"],
)
def test_the_status_takes_only_a_time_with_a_zone(
    started: datetime, accepted: bool
) -> None:
    def status() -> StatusResponse:
        return StatusResponse(
            serving=True, started=started, host="h", listen="127.0.0.1:8900"
        )

    if accepted:
        assert status().started == started
    else:
        with pytest.raises(ValidationError):
            status()
