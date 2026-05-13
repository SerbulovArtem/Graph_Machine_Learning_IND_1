"""Compatibility shim for torchdata.dataloader2.graph."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class TraversalOrder(Enum):
    PRE_ORDER = "pre_order"
    POST_ORDER = "post_order"


@dataclass
class DataPipe:
    data_pipe: object


def find_dps(*args, **kwargs):
    return []


def replace_dp(*args, **kwargs):
    return args[0] if args else None


def remove_dp(*args, **kwargs):
    return args[0] if args else None
