"""Adapters that connect `Host.classify` to a classifier service.

`jev_noul()` and `jev_score()` connect it to TypeSafe Jev, asking each dimension as a yes-or-no `noul` question or as a `score` question rated on a rubric. An adapter for another classifier is any value that meets the `Classifier` protocol.
"""

from ._jev import jev_noul, jev_score

__all__ = ["jev_noul", "jev_score"]
