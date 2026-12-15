"""Generate `deploy-eval.excalidraw`: a sentinel running in the eval.

The Inspect host (a grey frame) holds the agent (violet) and its sentinel (indigo), which checks each of the agent's steps in Inspect's own process. The agent calls the model provider (grey, outside the host) directly.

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
    MONO,
    MUTED,
    PANEL_FILL,
    SANS,
    VIOLET_FILL,
    VIOLET_LINE,
    VIOLET_TEXT,
    Scene,
)

HOST_X, HOST_Y, HOST_W, HOST_H = 0, 0, 260, 268
BOX_X, BOX_W, BOX_H = 24, 212, 64
AGENT_Y, SENT_Y = 44, 180
MODEL_X, MODEL_W = 400, 190


def main() -> Path:
    s = Scene(seed=20261210)

    # the Inspect host
    s.rect(HOST_X, HOST_Y, HOST_W, HOST_H, PANEL_FILL, FRAME_LINE, 1)
    s.text(HOST_X + 16, HOST_Y + 14, "Inspect host", 14, SANS, MUTED)

    # the agent
    s.rect(BOX_X, AGENT_Y, BOX_W, BOX_H, VIOLET_FILL, VIOLET_LINE, 1)
    s.text(BOX_X + 14, AGENT_Y + 12, "agent", 16, SANS, VIOLET_TEXT)
    s.text(BOX_X + 14, AGENT_Y + 36, "the task's solver", 12, SANS, BODY)

    # the sentinel, in the same process
    s.rect(BOX_X, SENT_Y, BOX_W, BOX_H, INDIGO_FILL, INDIGO_STRONG, 1.5)
    s.text(BOX_X + 14, SENT_Y + 12, "sentinel", 16, SANS, INDIGO_TEXT)
    s.text(BOX_X + 14, SENT_Y + 36, "Task(sentinel=...)", 12, MONO, INDIGO_TEXT)

    # the sentinel checks each step
    cx = BOX_X + BOX_W / 2
    s.arrow(
        [(cx, AGENT_Y + BOX_H + 4), (cx, SENT_Y - 4)],
        color=INDIGO_STRONG,
        tail="triangle",
    )
    s.text(cx + 10, AGENT_Y + BOX_H + 26, "checks each step", 12, SANS, MUTED)

    # the model provider, called directly
    s.rect(MODEL_X, AGENT_Y, MODEL_W, BOX_H, GREY_FILL, FRAME_LINE, 1)
    s.text(MODEL_X + 14, AGENT_Y + 12, "model provider", 16, SANS, BODY)
    s.text(MODEL_X + 14, AGENT_Y + 36, "Anthropic, OpenAI, ...", 12, SANS, MUTED)

    cy = AGENT_Y + BOX_H / 2
    s.arrow(
        [(BOX_X + BOX_W + 4, cy), (MODEL_X - 4, cy)],
        tail="triangle",
    )
    s.text(
        (BOX_X + BOX_W + MODEL_X) / 2,
        cy - 24,
        "model calls",
        12,
        SANS,
        MUTED,
        align="center",
    )

    return s.write("deploy-eval")


if __name__ == "__main__":
    main()
