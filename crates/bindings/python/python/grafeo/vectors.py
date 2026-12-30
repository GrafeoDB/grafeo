"""The type ``grafeo.vector`` returns."""

from __future__ import annotations

__all__ = ["Vector"]


class Vector(list):
    """A ``list`` of floats that Grafeo stores as a vector of 32-bit floats.

    ``grafeo.vector`` makes one. It is a list in every other way; a slice, a
    sum or a ``list(...)`` of it is a plain list, which is stored as a list.
    """

    __slots__ = ()
