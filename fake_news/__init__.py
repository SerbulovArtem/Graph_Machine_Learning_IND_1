"""`fake_news` package: independent copy of `src` modules for experimentation.

Avoid importing heavy submodules at package import time; users should import
submodules explicitly (e.g., `from fake_news import config`).
"""

__all__ = ["config", "dataset", "plots", "modeling"]
