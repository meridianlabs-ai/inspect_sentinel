"""Adapters that connect `Host.classify` to a classifier service.

`jev()` connects it to TypeSafe Jev. An adapter for another classifier is any value that meets the `Classifier` protocol.
"""

from ._jev import jev

__all__ = ["jev"]
