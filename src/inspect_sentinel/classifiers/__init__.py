"""Adapters that connect `Host.classify` to a classifier service.

`jev_noul()` connects it to TypeSafe Jev, asking each question as a `noul` question. An adapter for another classifier is any value that meets the `Classifier` protocol.
"""

from ._jev import jev_noul

__all__ = ["jev_noul"]
