"""torch.utils.data: datasets, samplers, and the DataLoader.

Every random choice draws the same numbers with the same calls as PyTorch, so a
seed gives the same order and the same split.

There are no worker processes. With `num_workers` above zero the loader plays
the workers in this process: each has its own copy of the dataset object, its
own random state (seeded as PyTorch seeds it) and its own `get_worker_info()`,
and the batches come in the order real workers would deliver them.
"""
import bisect as _bisect
import collections as _collections
import copy as _copy
import itertools as _itertools
import math as _math
import os as _os
import random as _random
import warnings as _warnings
from collections import abc as _abc
from contextlib import contextmanager as _contextmanager
from dataclasses import dataclass as _dataclass
from typing import Generic as _Generic, TypeVar as _TypeVar

if _os.environ.get("PARTY_TORCH_ON") == "torch":
    import torch
else:
    import party.torch as torch

__all__ = ["BatchSampler", "ChainDataset", "ConcatDataset", "DataLoader", "Dataset", "DistributedSampler", "IterableDataset", "RandomSampler", "Sampler",
           "SequentialSampler", "StackDataset", "Subset", "SubsetRandomSampler", "TensorDataset", "WeightedRandomSampler", "default_collate", "default_convert",
           "get_worker_info", "random_split"]

_T = _TypeVar("_T", covariant=True)


# ---- datasets -----------------------------------------------------------------------------

class Dataset(_Generic[_T]):
    """Something with an item for every index."""

    def __getitem__(self, index):
        raise NotImplementedError("Subclasses of Dataset should implement __getitem__.")

    def __add__(self, other):
        return ConcatDataset([self, other])


class IterableDataset(Dataset[_T], _abc.Iterable):
    """Something to go through once, without indices."""

    def __add__(self, other):
        return ChainDataset([self, other])


class TensorDataset(Dataset):
    """Item i is the tuple of row i of every tensor."""

    def __init__(self, *tensors):
        if any(tensors[0].size(0) != tensor.size(0) for tensor in tensors):
            raise AssertionError("Size mismatch between tensors")
        self.tensors = tensors

    def __getitem__(self, index):
        return tuple(tensor[index] for tensor in self.tensors)

    def __len__(self):
        return self.tensors[0].size(0)


def _items(dataset, indices):
    """The items at `indices`, all at once where the dataset can do that."""
    if callable(getattr(dataset, "__getitems__", None)):
        return dataset.__getitems__(indices)
    return [dataset[i] for i in indices]


class StackDataset(Dataset):
    """Item i is the tuple (or, for datasets given by name, the dict) of item i of every dataset."""

    def __init__(self, *args, **kwargs):
        if args and kwargs:
            raise ValueError("Supported either ``tuple``- (via ``args``) or``dict``- (via ``kwargs``) like input/output, but both types are given.")
        if not args and not kwargs:
            raise ValueError("At least one dataset should be passed")
        self.datasets = args or kwargs
        lengths = [len(dataset) for dataset in (args or kwargs.values())]
        self._length = lengths[0]
        if any(length != self._length for length in lengths):
            raise ValueError("Size mismatch between datasets")

    def __getitem__(self, index):
        if isinstance(self.datasets, dict):
            return {name: dataset[index] for name, dataset in self.datasets.items()}
        return tuple(dataset[index] for dataset in self.datasets)

    def __getitems__(self, indices):
        named = isinstance(self.datasets, dict)
        columns = [_items(dataset, indices) for dataset in (self.datasets.values() if named else self.datasets)]
        for column in columns:
            if len(column) != len(indices):
                raise ValueError(f"Nested dataset's output size mismatch. Expected {len(indices)}, got {len(column)}")
        rows = zip(*columns)
        return [dict(zip(self.datasets, row)) for row in rows] if named else list(rows)

    def __len__(self):
        return self._length


class ConcatDataset(Dataset[_T]):
    """The items of several datasets, one dataset after the other."""

    @staticmethod
    def cumsum(sequence):
        return list(_itertools.accumulate(len(item) for item in sequence))

    def __init__(self, datasets):
        self.datasets = list(datasets)
        if not self.datasets:
            raise AssertionError("datasets should not be an empty iterable")
        if any(isinstance(dataset, IterableDataset) for dataset in self.datasets):
            raise AssertionError("ConcatDataset does not support IterableDataset")
        self.cumulative_sizes = self.cumsum(self.datasets)

    def __len__(self):
        return self.cumulative_sizes[-1]

    def __getitem__(self, idx):
        if idx < 0:
            if -idx > len(self):
                raise ValueError("absolute value of index should not exceed dataset length")
            idx += len(self)
        i = _bisect.bisect_right(self.cumulative_sizes, idx)
        return self.datasets[i][idx - (self.cumulative_sizes[i - 1] if i else 0)]


class ChainDataset(IterableDataset):
    """Several iterable datasets, one after the other."""

    def __init__(self, datasets):
        self.datasets = datasets

    def _each(self):
        for dataset in self.datasets:
            if not isinstance(dataset, IterableDataset):
                raise AssertionError("ChainDataset only supports IterableDataset")
            yield dataset

    def __iter__(self):
        for dataset in self._each():
            yield from dataset

    def __len__(self):
        return sum(len(dataset) for dataset in self._each())


class Subset(Dataset[_T]):
    """The items of `dataset` at `indices`, in that order."""

    def __init__(self, dataset, indices):
        self.dataset, self.indices = dataset, indices
        kind = type(self)
        if kind.__getitem__ is not Subset.__getitem__ and kind.__getitems__ is Subset.__getitems__:
            raise NotImplementedError(f"{kind.__name__} overrides __getitem__ but not __getitems__. When subclassing Subset and overriding __getitem__, you must "
                                      "also override __getitems__, which the DataLoader uses: "
                                      "def __getitems__(self, indices): return [self.__getitem__(idx) for idx in indices]")

    def __getitem__(self, idx):
        return self.dataset[[self.indices[i] for i in idx] if isinstance(idx, list) else self.indices[idx]]

    def __getitems__(self, indices):
        return _items(self.dataset, [self.indices[i] for i in indices])

    def __len__(self):
        return len(self.indices)


def random_split(dataset, lengths, generator=None):
    """Split `dataset` at random into subsets of these lengths, or of these fractions of it when they add up to 1."""
    if _math.isclose(sum(lengths), 1) and sum(lengths) <= 1:
        sizes = []
        for i, part in enumerate(lengths):
            if part < 0 or part > 1:
                raise ValueError(f"Fraction at index {i} is not between 0 and 1")
            sizes.append(_math.floor(len(dataset) * part))
        for i in range(len(dataset) - sum(sizes)):      # what rounding down left over goes round, one each
            sizes[i % len(sizes)] += 1
        for i, size in enumerate(sizes):
            if size == 0:
                _warnings.warn(f"Length of split at index {i} is 0. This might result in an empty dataset.", stacklevel=2)
        lengths = sizes
    if sum(lengths) != len(dataset):
        raise ValueError("Sum of input lengths does not equal the length of the input dataset!")
    order = iter(torch.randperm(sum(lengths), generator=generator).tolist())
    return [Subset(dataset, list(_itertools.islice(order, size))) for size in lengths]


# ---- samplers -----------------------------------------------------------------------------

def _fresh_seed(generator=None):
    """A whole number from 0 to 2**63 - 1, the one `empty((), dtype=int64).random_()` would draw."""
    return (int(torch.randint(-2 ** 63, 2 ** 63 - 1, (), generator=generator, dtype=torch.int64).item()) + 2 ** 63) % 2 ** 63


def _need_count(name, value):
    if not isinstance(value, int) or isinstance(value, bool) or value <= 0:
        raise ValueError(f"{name} should be a positive integer value, but got {name}={value}")


class Sampler(_Generic[_T]):
    """Gives the indices to load, in order."""

    def __iter__(self):
        raise NotImplementedError


class SequentialSampler(Sampler[int]):
    def __init__(self, data_source):
        self.data_source = data_source

    def __iter__(self):
        return iter(range(len(self.data_source)))

    def __len__(self):
        return len(self.data_source)


class RandomSampler(Sampler[int]):
    """Indices in random order: permutations one after the other, or with `replacement` each on its own."""

    def __init__(self, data_source, replacement=False, num_samples=None, generator=None):
        self.data_source, self.replacement, self._num_samples, self.generator = data_source, replacement, num_samples, generator
        if not isinstance(replacement, bool):
            raise TypeError(f"replacement should be a boolean value, but got replacement={replacement}")
        if not isinstance(self.num_samples, int) or self.num_samples <= 0:
            raise ValueError(f"num_samples should be a positive integer value, but got num_samples={self.num_samples}")

    @property
    def num_samples(self):
        return len(self.data_source) if self._num_samples is None else self._num_samples

    def __iter__(self):
        n, wanted, generator = len(self.data_source), self.num_samples, self.generator
        if generator is None:
            generator = torch.Generator()
            generator.manual_seed(_fresh_seed())
        if self.replacement:
            for size in [32] * (wanted // 32) + [wanted % 32]:
                yield from torch.randint(high=n, size=(size,), dtype=torch.int64, generator=generator).tolist()
        else:
            for size in [n] * (wanted // n) + [wanted % n]:
                yield from torch.randperm(n, generator=generator).tolist()[:size]

    def __len__(self):
        return self.num_samples


class SubsetRandomSampler(Sampler[int]):
    """The given indices in random order."""

    def __init__(self, indices, generator=None):
        self.indices, self.generator = indices, generator

    def __iter__(self):
        for i in torch.randperm(len(self.indices), generator=self.generator).tolist():
            yield self.indices[i]

    def __len__(self):
        return len(self.indices)


class WeightedRandomSampler(Sampler[int]):
    """Indices drawn as often as their weights say."""

    def __init__(self, weights, num_samples, replacement=True, generator=None):
        _need_count("num_samples", num_samples)
        if not isinstance(replacement, bool):
            raise ValueError(f"replacement should be a boolean value, but got replacement={replacement}")
        weights = torch.as_tensor(weights, dtype=torch.float64)
        if len(weights.shape) != 1:
            raise ValueError(f"weights should be a 1d sequence but given weights have shape {tuple(weights.shape)}")
        self.weights, self.num_samples, self.replacement, self.generator = weights, num_samples, replacement, generator

    def __iter__(self):
        yield from torch.multinomial(self.weights, self.num_samples, self.replacement, generator=self.generator).tolist()

    def __len__(self):
        return self.num_samples


class BatchSampler(Sampler[list]):
    """The indices of another sampler in lists of `batch_size`."""

    def __init__(self, sampler, batch_size, drop_last):
        _need_count("batch_size", batch_size)
        if not isinstance(drop_last, bool):
            raise ValueError(f"drop_last should be a boolean value, but got drop_last={drop_last}")
        self.sampler, self.batch_size, self.drop_last = sampler, batch_size, drop_last

    def __iter__(self):
        indices = iter(self.sampler)
        while batch := list(_itertools.islice(indices, self.batch_size)):
            if len(batch) < self.batch_size and self.drop_last:
                return
            yield batch

    def __len__(self):
        return (len(self.sampler) + (0 if self.drop_last else self.batch_size - 1)) // self.batch_size


class DistributedSampler(Sampler[_T]):
    """The share of one of `num_replicas` equal trainers in a permutation all of them make alike."""

    def __init__(self, dataset, num_replicas=None, rank=None, shuffle=True, seed=0, drop_last=False):
        if num_replicas is None or rank is None:
            raise RuntimeError("Requires distributed package to be available")
        if rank >= num_replicas or rank < 0:
            raise ValueError(f"Invalid rank {rank}, rank should be in the interval [0, {num_replicas - 1}]")
        self.dataset, self.num_replicas, self.rank = dataset, num_replicas, rank
        self.epoch, self.shuffle, self.seed, self.drop_last = 0, shuffle, seed, drop_last
        self.num_samples = len(dataset) // num_replicas if drop_last else _math.ceil(len(dataset) / num_replicas)
        self.total_size = self.num_samples * num_replicas

    def __iter__(self):
        n = len(self.dataset)
        if self.shuffle:
            generator = torch.Generator()
            generator.manual_seed(self.seed + self.epoch)
            indices = torch.randperm(n, generator=generator).tolist()
        else:
            indices = list(range(n))
        if n < self.total_size:         # the first ones again, so that every trainer has as many
            indices *= _math.ceil(self.total_size / n)
        return iter(indices[:self.total_size][self.rank::self.num_replicas])

    def __len__(self):
        return self.num_samples

    def set_epoch(self, epoch):
        """Choose the permutation for this epoch."""
        self.epoch = epoch


# ---- making batches -----------------------------------------------------------------------

def _is_array(x):
    """Whether `x` is an array or a number of numpy or of party.numpy."""
    kind = type(x)
    return "numpy" in kind.__module__.split(".") and hasattr(x, "dtype") and kind.__name__ not in ("str_", "string_", "bytes_")


def _holds_objects(array):
    return array.dtype.kind in "SaUO"


def _rebuilt(like, pairs, give_up):
    """`pairs` of (key, value) in a container of the kind of `like`, or `give_up(values)` when it cannot be made that way."""
    try:
        if isinstance(like, (_abc.MutableMapping, _abc.MutableSequence)):
            out = _copy.copy(like)
            for key, value in pairs:
                out[key] = value
            return out
        return type(like)(dict(pairs) if isinstance(like, _abc.Mapping) else [value for _, value in pairs])
    except TypeError:
        return give_up(pairs)


def default_convert(data):
    """`data` with its arrays made tensors, however deep they are; everything else as it was."""
    if torch.is_tensor(data):
        return data
    if _is_array(data):
        return data if _holds_objects(data) else torch.as_tensor(data)
    if isinstance(data, _abc.Mapping):
        return _rebuilt(data, [(key, default_convert(data[key])) for key in data], dict)
    if isinstance(data, tuple):
        values = [default_convert(value) for value in data]
        return type(data)(*values) if hasattr(data, "_fields") else values
    if isinstance(data, _abc.Sequence) and not isinstance(data, (str, bytes)):
        values = [default_convert(value) for value in data]
        return _rebuilt(data, list(enumerate(values)), lambda _: values)
    return data


def default_collate(batch):
    """A batch from a list of samples: tensors stacked, numbers made a tensor, containers taken apart and collated inside."""
    first = batch[0]
    if torch.is_tensor(first):
        return torch.stack(list(batch), 0)
    if _is_array(first):
        if _holds_objects(first):
            raise TypeError(f"default_collate: batch must contain tensors, numpy arrays, numbers, dicts or lists; found {first.dtype}")
        return torch.stack([torch.as_tensor(sample) for sample in batch], 0)
    if isinstance(first, float):
        return torch.tensor(batch, dtype=torch.float64)
    if isinstance(first, int):
        return torch.tensor(batch)
    if isinstance(first, (str, bytes)):
        return batch
    if isinstance(first, _abc.Mapping):
        return _rebuilt(first, [(key, default_collate([sample[key] for sample in batch])) for key in first], dict)
    if isinstance(first, tuple) and hasattr(first, "_fields"):
        return type(first)(*(default_collate(values) for values in zip(*batch)))
    if isinstance(first, _abc.Sequence):
        if any(len(sample) != len(first) for sample in batch):
            raise RuntimeError("each element in list of batch should be of equal size")
        values = [default_collate(values) for values in zip(*batch)]
        return values if isinstance(first, tuple) else _rebuilt(first, list(enumerate(values)), lambda _: values)
    raise TypeError(f"default_collate: batch must contain tensors, numpy arrays, numbers, dicts or lists; found {type(first)}")


# ---- fetching -----------------------------------------------------------------------------

class _FromIndices:
    """Makes the batch for what the sampler gave, from a dataset with indices."""

    def __init__(self, loader, dataset):
        self._loader, self._dataset = loader, dataset

    def fetch(self, index):
        return self._loader.collate_fn(_items(self._dataset, index) if self._loader._auto_collation else self._dataset[index])


class _FromIteration:
    """Makes the next batch of an iterable dataset; raises StopIteration when there is none."""

    def __init__(self, loader, dataset):
        self._loader, self._samples, self._ended = loader, iter(dataset), False

    def fetch(self, index):
        if self._ended:
            raise StopIteration
        if not self._loader._auto_collation:
            return self._loader.collate_fn(next(self._samples))
        samples = list(_itertools.islice(self._samples, len(index)))
        self._ended = len(samples) < len(index)
        if not samples or (self._ended and self._loader.drop_last):
            raise StopIteration
        return self._loader.collate_fn(samples)


def _fetcher(loader, dataset):
    return (_FromIteration if isinstance(dataset, IterableDataset) else _FromIndices)(loader, dataset)


# ---- workers ------------------------------------------------------------------------------

@_dataclass(frozen=True, slots=True)
class WorkerInfo:
    id: int
    num_workers: int
    seed: int
    dataset: object


_current_worker = None


def get_worker_info():
    """What a dataset may ask inside a worker: its number, how many there are, its seed, its copy of the dataset. None outside."""
    return _current_worker


class _Worker:
    """One worker: what it loads from, and the random state it goes on with."""

    def __init__(self, loader, number, seed):
        self._loader = loader
        self.info = WorkerInfo(number, loader.num_workers, seed, _copy.copy(loader.dataset))
        outside = _random.getstate(), torch.get_rng_state()
        _random.seed(seed)
        torch.manual_seed(seed)
        self._random = _random.getstate(), torch.get_rng_state()
        _random.setstate(outside[0])
        torch.set_rng_state(outside[1])
        with self._at_work():
            if loader.worker_init_fn is not None:
                loader.worker_init_fn(number)
        self.begin()

    def begin(self):
        """Start on the dataset from its beginning."""
        with self._at_work():
            self._from = _fetcher(self._loader, self.info.dataset)
        self.active = True

    def fetch(self, index):
        with self._at_work():
            return self._from.fetch(index)

    @_contextmanager
    def _at_work(self):
        global _current_worker
        outside = _random.getstate(), torch.get_rng_state(), _current_worker
        _random.setstate(self._random[0])
        torch.set_rng_state(self._random[1])
        _current_worker = self.info
        try:
            yield
        finally:
            self._random = _random.getstate(), torch.get_rng_state()
            _random.setstate(outside[0])
            torch.set_rng_state(outside[1])
            _current_worker = outside[2]


# ---- the loader ---------------------------------------------------------------------------

class _Endless(Sampler):
    """The sampler of an iterable dataset, which has no indices to give."""

    def __iter__(self):
        return _itertools.repeat(None)


class _Batches:
    """One pass over a loader."""

    def __init__(self, loader):
        self._loader, self._yielded = loader, 0
        self._indices = iter(loader._index_sampler)
        self._base_seed = _fresh_seed(loader.generator)

    def __iter__(self):
        return self

    def __len__(self):
        return len(self._loader._index_sampler)

    def __next__(self):
        data = self._next_data()
        self._yielded += 1
        said = self._loader._IterableDataset_len_called
        if said is not None and self._yielded > said:
            _warnings.warn(f"Length of IterableDataset {self._loader.dataset} was reported to be {said}(when accessing len(dataloader)), but {self._yielded} "
                           "samples have been fetched. ", stacklevel=2)
        return data


class _BatchesHere(_Batches):
    def __init__(self, loader):
        super().__init__(loader)
        self._from = _fetcher(loader, loader.dataset)

    def _next_data(self):
        return self._from.fetch(next(self._indices))


class _BatchesByWorkers(_Batches):
    """The batches of `num_workers` workers taking turns, with the sampler read as far ahead as they would."""

    def __init__(self, loader):
        super().__init__(loader)
        self._workers = [_Worker(loader, i, self._base_seed + i) for i in range(loader.num_workers)]
        self._start()

    def again(self):
        """Another pass with the same workers."""
        self._yielded = 0
        for worker in self._workers:
            worker.begin()
        self._start()
        return self

    def _start(self):
        self._indices, self._turns, self._ahead = iter(self._loader._index_sampler), _itertools.cycle(self._workers), _collections.deque()
        for _ in range(self._loader.prefetch_factor * len(self._workers)):
            self._assign()

    def _assign(self):
        if any(worker.active for worker in self._workers):
            for index in _itertools.islice(self._indices, 1):
                self._ahead.append((next(worker for worker in self._turns if worker.active), index))

    def _next_data(self):
        while self._ahead:
            worker, index = self._ahead.popleft()
            if not worker.active:
                continue
            try:
                data = worker.fetch(index)
            except StopIteration:
                worker.active = False
                self._assign()
                continue
            self._assign()
            return data
        raise StopIteration


class DataLoader(_Generic[_T]):
    """Batches of a dataset: in order, shuffled, or as a sampler says."""

    _fixed = ("batch_size", "batch_sampler", "sampler", "drop_last", "dataset", "persistent_workers")
    _made = False

    def __init__(self, dataset, batch_size=1, shuffle=None, sampler=None, batch_sampler=None, num_workers=0, collate_fn=None, pin_memory=False,
                 drop_last=False, timeout=0, worker_init_fn=None, multiprocessing_context=None, generator=None, *, prefetch_factor=None,
                 persistent_workers=False, pin_memory_device="", in_order=True):
        def need(ok, message):
            if not ok:
                raise ValueError(message)

        need(num_workers >= 0, "num_workers option should be non-negative; use num_workers=0 to disable multiprocessing.")
        need(timeout >= 0, "timeout option should be non-negative")
        need(num_workers > 0 or prefetch_factor is None, "prefetch_factor option could only be specified in multiprocessing."
             "let num_workers > 0 to enable multiprocessing, otherwise set prefetch_factor to None.")
        need(prefetch_factor is None or prefetch_factor >= 0, "prefetch_factor option should be non-negative")
        need(num_workers > 0 or not persistent_workers, "persistent_workers option needs num_workers > 0")
        need(num_workers > 0 or multiprocessing_context is None,
             f"multiprocessing_context can only be used with multi-process loading (num_workers > 0), but got num_workers={num_workers}")
        streaming = isinstance(dataset, IterableDataset)
        if streaming:
            for name, value in (("shuffle", shuffle or None), ("sampler", sampler), ("batch_sampler", batch_sampler)):
                need(value is None, f"DataLoader with IterableDataset: expected unspecified {name} option, but got {name}={value}")
        need(sampler is None or not shuffle, "sampler option is mutually exclusive with shuffle")
        if batch_sampler is not None:
            need(batch_size == 1 and not shuffle and sampler is None and not drop_last,
                 "batch_sampler option is mutually exclusive with batch_size, shuffle, sampler, and drop_last")
            batch_size = None
        need(batch_size is not None or not drop_last, "batch_size=None option disables auto-batching and is mutually exclusive with drop_last")
        if sampler is None:
            sampler = _Endless() if streaming else RandomSampler(dataset, generator=generator) if shuffle else SequentialSampler(dataset)
        if batch_size is not None:
            batch_sampler = BatchSampler(sampler, batch_size, drop_last)
        if pin_memory:
            _warnings.warn("'pin_memory' argument is set as true but no accelerator is found, then device pinned memory won't be used.", stacklevel=2)

        self.dataset, self.batch_size, self.sampler, self.batch_sampler, self.drop_last = dataset, batch_size, sampler, batch_sampler, drop_last
        self.num_workers, self.worker_init_fn, self.persistent_workers, self.in_order = num_workers, worker_init_fn, persistent_workers, in_order
        self.prefetch_factor = 2 if num_workers > 0 and prefetch_factor is None else prefetch_factor
        self.pin_memory, self.pin_memory_device, self.timeout, self.multiprocessing_context = pin_memory, pin_memory_device, timeout, multiprocessing_context
        self.generator = generator
        self.collate_fn = collate_fn if collate_fn is not None else default_collate if self._auto_collation else default_convert
        self._IterableDataset_len_called = None
        self._iterator = None
        self._made = True

    def __setattr__(self, name, value):
        if self._made and name in self._fixed:
            raise ValueError(f"{name} attribute should not be set after {type(self).__name__} is initialized")
        super().__setattr__(name, value)

    @property
    def _auto_collation(self):
        return self.batch_sampler is not None

    @property
    def _index_sampler(self):
        return self.batch_sampler if self._auto_collation else self.sampler

    def __iter__(self):
        if self.num_workers == 0:
            return _BatchesHere(self)
        if not self.persistent_workers:
            return _BatchesByWorkers(self)
        self._iterator = _BatchesByWorkers(self) if self._iterator is None else self._iterator.again()
        return self._iterator

    def __len__(self):
        """How many batches a pass has; for an iterable dataset, as many as its own length says."""
        if not isinstance(self.dataset, IterableDataset):
            return len(self._index_sampler)
        length = self._IterableDataset_len_called = len(self.dataset)
        if self.batch_size is None:
            return length
        return length // self.batch_size if self.drop_last else _math.ceil(length / self.batch_size)
