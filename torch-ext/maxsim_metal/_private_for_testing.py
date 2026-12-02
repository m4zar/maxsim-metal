"""Private surface used by the tests, exposed so they avoid importlib."""

from ._metal import _layout, _library, maxsim

__all__ = ["_layout", "_library", "maxsim"]
