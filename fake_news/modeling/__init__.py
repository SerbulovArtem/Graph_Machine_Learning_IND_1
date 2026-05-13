"""`fake_news.modeling` package: local copies of modeling modules.

Avoid importing submodules at package import time; import them explicitly
instead (e.g. `from fake_news.modeling import train`).
"""

__all__ = ["train", "predict"]
