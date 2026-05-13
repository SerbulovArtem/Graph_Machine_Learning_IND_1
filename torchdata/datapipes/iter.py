"""Compatibility shim for torchdata.datapipes.iter."""

from __future__ import annotations


class IterDataPipe:
    """Minimal stand-in used to satisfy DGL imports in this workspace."""

    def __iter__(self):
        raise NotImplementedError


class _PassthroughIterDataPipe(IterDataPipe):
    def __init__(self, datapipe=None, *args, **kwargs):
        self.datapipe = datapipe

    def __iter__(self):
        if self.datapipe is None:
            return iter(())
        return iter(self.datapipe)


class Mapper(_PassthroughIterDataPipe):
    pass


class IterableWrapper(_PassthroughIterDataPipe):
    pass


class Batcher(_PassthroughIterDataPipe):
    pass


class Collator(_PassthroughIterDataPipe):
    pass


class Zipper(_PassthroughIterDataPipe):
    pass


class Shuffler(_PassthroughIterDataPipe):
    pass


class ShardingFilter(_PassthroughIterDataPipe):
    pass


class Demultiplexer(_PassthroughIterDataPipe):
    pass


class Filter(_PassthroughIterDataPipe):
    pass
