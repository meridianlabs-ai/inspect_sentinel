"""Generate `deploy-server.excalidraw`: a sentinel running on a sentinel server.

The agent's host (a grey frame) holds the agent (violet): an Inspect eval, or an agent such as Claude Code. Its model calls go to a proxy (grey), Envoy or LiteLLM, on their way to the model provider. The proxy sends each request and reply to the sentinel server (indigo), which runs the sentinel and says whether the call goes on.

Regenerate with `python3 docs/diagrams/build.py` (or this script alone).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from _excalidraw import (  # noqa: E402
    BODY,
    FRAME_LINE,
    GREY_FILL,
    INDIGO_FILL,
    INDIGO_STRONG,
    INDIGO_TEXT,
    MUTED,
    PANEL_FILL,
    SANS,
    VIOLET_FILL,
    VIOLET_LINE,
    VIOLET_TEXT,
    Scene,
)

HOST_X, HOST_Y, HOST_W, HOST_H = 0, 0, 216, 132
BOX_W, BOX_H = 184, 64
TOP_Y = 44
AGENT_X = 16
PROXY_X = 312
MODEL_X = 580
SERVER_Y = 196


def box(
    s: Scene, x: float, y: float, title: str, sub: str, fill: str, line: str, color: str
) -> None:
    s.rect(x, y, BOX_W, BOX_H, fill, line, 1)
    s.text(x + 14, y + 12, title, 16, SANS, color)
    s.text(x + 14, y + 36, sub, 12, SANS, MUTED, max_w=BOX_W - 24)


def main() -> Path:
    s = Scene(seed=20261211)

    # the agent's host
    s.rect(HOST_X, HOST_Y, HOST_W, HOST_H, PANEL_FILL, FRAME_LINE, 1)
    s.text(HOST_X + 16, HOST_Y + 14, "Inspect host or laptop", 14, SANS, MUTED)
    box(s, AGENT_X, TOP_Y, "agent", "an eval or Claude Code", VIOLET_FILL, VIOLET_LINE, VIOLET_TEXT)

    # the proxy and the model provider
    box(s, PROXY_X, TOP_Y, "proxy", "Envoy or LiteLLM", GREY_FILL, FRAME_LINE, BODY)
    box(s, MODEL_X, TOP_Y, "model provider", "Anthropic, OpenAI, ...", GREY_FILL, FRAME_LINE, BODY)

    cy = TOP_Y + BOX_H / 2
    for x1, x2 in ((AGENT_X + BOX_W, PROXY_X), (PROXY_X + BOX_W, MODEL_X)):
        s.arrow([(x1 + 4, cy), (x2 - 4, cy)], tail="triangle")
        s.text((x1 + x2) / 2, cy - 24, "model calls", 12, SANS, MUTED, align="center")

    # the sentinel server, beside the proxy
    s.rect(PROXY_X, SERVER_Y, BOX_W, BOX_H, INDIGO_FILL, INDIGO_STRONG, 1.5)
    s.text(PROXY_X + 14, SERVER_Y + 12, "sentinel server", 16, SANS, INDIGO_TEXT)
    s.text(PROXY_X + 14, SERVER_Y + 36, "runs your sentinel", 12, SANS, BODY)

    px = PROXY_X + BOX_W / 2
    s.arrow(
        [(px, TOP_Y + BOX_H + 4), (px, SERVER_Y - 4)],
        color=INDIGO_STRONG,
        tail="triangle",
    )
    s.text(px + 10, TOP_Y + BOX_H + 18, "each request and reply", 12, SANS, MUTED)

    return s.write("deploy-server")


if __name__ == "__main__":
    main()
