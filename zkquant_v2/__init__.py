"""Clean-room TopK short-horizon quant system skeleton.

The package is intentionally independent from the legacy GAT project.  It may
read legacy raw CSV data, but it does not reuse legacy model weights or ranking
state.
"""

__all__ = [
    "config",
]
