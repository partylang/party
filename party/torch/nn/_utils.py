"""torch.nn.utils: gradient clipping, parameters as one vector, and sequences of different lengths.

`rnn` holds the sequence functions, as torch.nn.utils.rnn does; they are also names of this module.
"""
import os as _os
import types
import warnings
from collections import namedtuple
from collections.abc import Iterable

if _os.environ.get("PARTY_TORCH_ON") == "torch":
    import torch                    # for developing and checking this file against PyTorch itself
else:
    import party.torch as torch     # what it runs on in the cup

__all__ = [
    "clip_grad_norm", "clip_grad_norm_", "clip_grads_with_norm_", "clip_grad_value_", "get_total_norm",
    "parameters_to_vector", "vector_to_parameters", "rnn",
]

_RNN_NAMES = [
    "PackedSequence", "invert_permutation", "pack_padded_sequence", "pad_packed_sequence", "pad_sequence",
    "unpad_sequence", "pack_sequence", "unpack_sequence",
]


# ---- gradient clipping ---------------------------------------------------------------------------
# `foreach` picks between two ways of doing the same arithmetic in PyTorch, so here it changes nothing.

def _as_list(tensors):
    return [tensors] if isinstance(tensors, torch.Tensor) else list(tensors)


def get_total_norm(tensors, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """The norm of all the tensors together, as if they were one long vector."""
    norm_type = float(norm_type)
    tensors = _as_list(tensors)
    if not tensors:
        return torch.tensor(0.0)
    with torch.no_grad():
        total = torch.stack(_by_dtype([t.norm(norm_type) for t in tensors])).norm(norm_type)
    if error_if_nonfinite and not torch.isfinite(total):
        raise RuntimeError(
            f"The total norm of order {norm_type} for gradients from `parameters` is non-finite, so it cannot "
            "be clipped. To disable this error and scale the gradients by the non-finite norm anyway, set "
            "`error_if_nonfinite=False`")
    return total


def _by_dtype(norms):
    """The norms with those of one dtype side by side, which is the order PyTorch adds them up in."""
    groups = {}
    for norm in norms:
        groups.setdefault(norm.dtype, []).append(norm)
    return [norm for group in groups.values() for norm in group]


def clip_grads_with_norm_(parameters, max_norm, total_norm, foreach=None):
    """Scales every gradient down by max_norm / total_norm, if that is below one."""
    grads = [p.grad for p in _as_list(parameters) if p.grad is not None]
    with torch.no_grad():
        scale = torch.clamp(float(max_norm) / (total_norm + 1e-6), max=1.0)
        for grad in grads:
            grad.mul_(scale)


def clip_grad_norm_(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """Scales the gradients down until their total norm is at most max_norm; gives back the norm they had."""
    from_generator = isinstance(parameters, types.GeneratorType)
    parameters = _as_list(parameters)
    if from_generator and not parameters:
        warnings.warn("`parameters` is an empty generator, no gradient clipping will occur.", stacklevel=2)
    grads = [p.grad for p in parameters if p.grad is not None]
    total = get_total_norm(grads, norm_type, error_if_nonfinite, foreach)
    clip_grads_with_norm_(parameters, max_norm, total, foreach)
    return total


def clip_grad_norm(parameters, max_norm, norm_type=2.0, error_if_nonfinite=False, foreach=None):
    """The old name of clip_grad_norm_."""
    warnings.warn("`torch.nn.utils.clip_grad_norm` is now deprecated in favor of "
                  "`torch.nn.utils.clip_grad_norm_`.", FutureWarning, stacklevel=2)
    return clip_grad_norm_(parameters, max_norm, norm_type, error_if_nonfinite, foreach)


def clip_grad_value_(parameters, clip_value, foreach=None):
    """Moves every number in the gradients to between -clip_value and clip_value."""
    clip_value = float(clip_value)
    with torch.no_grad():
        for p in _as_list(parameters):
            if p.grad is not None:
                p.grad.clamp_(min=-clip_value, max=clip_value)


# ---- parameters as one vector --------------------------------------------------------------------

def parameters_to_vector(parameters):
    """All the parameters, end to end in one vector."""
    return torch.cat([p.view(-1) for p in parameters])


def vector_to_parameters(vec, parameters):
    """Puts the numbers of one long vector back into the parameters, in order."""
    if not isinstance(vec, torch.Tensor):
        raise TypeError(f"expected torch.Tensor, but got: {type(vec).__name__}")
    start = 0
    for p in parameters:
        stop = start + p.numel()
        p.data = vec[start:stop].view(p.shape).data
        start = stop


# ---- sequences of different lengths --------------------------------------------------------------

class PackedSequence(namedtuple("PackedSequence_", "data batch_sizes sorted_indices unsorted_indices")):
    """Sequences of different lengths, stored step by step with no padding.

    data holds the first step of every sequence, then the second step of those that have one, and so on;
    batch_sizes says how many sequences reach each step. The two index tensors, or None, lead from the
    order the caller gave to longest-first order and back.
    """
    __slots__ = ()

    def __new__(cls, data, batch_sizes=None, sorted_indices=None, unsorted_indices=None):
        if batch_sizes is None:
            if not (isinstance(data, (list, tuple)) and len(data) == 2):
                raise AssertionError("Expected data to be a list or tuple of length 2")
            data, batch_sizes = data
        if unsorted_indices is None:
            unsorted_indices = invert_permutation(sorted_indices)
        return super().__new__(cls, data, batch_sizes, sorted_indices, unsorted_indices)

    def to(self, *args, **kwargs):
        """The same sequences with data of another dtype."""
        data = self.data.to(*args, **kwargs)
        if data is self.data:
            return self
        return type(self)(data, self.batch_sizes, self.sorted_indices, self.unsorted_indices)

    def cpu(self, *args, **kwargs):
        return self.to(*args, device="cpu", **kwargs)

    def double(self):
        return self.to(dtype=torch.float64)

    def float(self):
        return self.to(dtype=torch.float32)

    def half(self):
        return self.to(dtype=torch.float16)

    def long(self):
        return self.to(dtype=torch.int64)

    def int(self):
        return self.to(dtype=torch.int32)

    def short(self):
        return self.to(dtype=torch.int16)

    def char(self):
        return self.to(dtype=torch.int8)

    def byte(self):
        return self.to(dtype=torch.uint8)

    @property
    def is_cuda(self):
        return False

    def is_pinned(self):
        return False


def invert_permutation(permutation):
    """The index tensor that undoes this one."""
    if permutation is None:
        return None
    inverse = torch.empty_like(permutation)
    inverse[permutation] = torch.arange(permutation.numel(), dtype=permutation.dtype)
    return inverse


def pack_padded_sequence(input, lengths, batch_first=False, enforce_sorted=True):
    """Drops the padding from a batch of padded sequences with these lengths."""
    lengths = torch.as_tensor(lengths, dtype=torch.int64)
    batch_dim = 0 if batch_first else 1
    order = None
    if not enforce_sorted:
        lengths, order = torch.sort(lengths, descending=True)
        input = input.index_select(batch_dim, order)
    if batch_first:
        input = input.transpose(0, 1)
    if input.numel() == 0:
        raise RuntimeError("Cannot pack empty tensors.")
    if lengths.dim() != 1 or lengths.numel() != input.shape[1]:
        raise RuntimeError(f"Expected `len(lengths)` to be equal to batch_size, but got {lengths.numel()} "
                           f"(batch_size={input.shape[1]})")
    sizes = lengths.tolist()
    if sizes[-1] <= 0:
        raise RuntimeError("Length of all samples has to be greater than 0, but found an element in "
                           "'lengths' that is <= 0")
    if any(after > before for before, after in zip(sizes, sizes[1:])):
        raise RuntimeError("`lengths` array must be sorted in decreasing order when `enforce_sorted` is True. "
                           "You can pass `enforce_sorted=False` to pack_padded_sequence and/or pack_sequence "
                           "to sidestep this requirement if you do not need ONNX exportability.")
    if sizes[0] > input.shape[0]:
        raise RuntimeError(f"Expected lengths of at most {input.shape[0]}, but got {sizes[0]}")
    reaching = [sum(size > step for size in sizes) for step in range(sizes[0])]
    data = torch.cat([input[step, :count] for step, count in enumerate(reaching)])
    return PackedSequence(data, torch.tensor(reaching, dtype=torch.int64), order, None)


def pad_packed_sequence(sequence, batch_first=False, padding_value=0.0, total_length=None):
    """The padded batch a PackedSequence came from, and the sequences' lengths."""
    reaching = sequence.batch_sizes.tolist()
    steps = len(reaching)
    if total_length is not None:
        if total_length < steps:
            raise ValueError(f"Expected total_length to be at least the length of the longest sequence in input, "
                             f"but got total_length={total_length} and max sequence length being {steps}")
        steps = total_length
    data = sequence.data
    padded = torch.full((steps, reaching[0]) + tuple(data.shape[1:]), padding_value, dtype=data.dtype)
    for step, part in enumerate(data.split(reaching)):
        padded[step, :reaching[step]] = part
    lengths = torch.tensor([sum(count > i for count in reaching) for i in range(reaching[0])], dtype=torch.int64)
    if batch_first:
        padded = padded.transpose(0, 1)
    if sequence.unsorted_indices is not None:
        padded = padded.index_select(0 if batch_first else 1, sequence.unsorted_indices)
        lengths = lengths[sequence.unsorted_indices]
    return padded, lengths


def pad_sequence(sequences, batch_first=False, padding_value=0.0, padding_side="right"):
    """Sequences of different lengths in one tensor, the short ones filled up with padding_value."""
    if not isinstance(sequences, Iterable):
        raise RuntimeError(f"pad_sequence: Expected iterable for input sequences, but got arg of type: "
                           f"{type(sequences)}")
    sequences = tuple(sequences)
    if not sequences:
        raise RuntimeError("received an empty list of sequences")
    if padding_side not in ("left", "right"):
        raise RuntimeError(f"Expected padding_side to be one of left or right, but got {padding_side}.")
    longest = max(s.shape[0] for s in sequences)
    shape = (len(sequences), longest) + tuple(sequences[0].shape[1:])
    if not batch_first:
        shape = (shape[1], shape[0]) + shape[2:]
    padded = torch.full(shape, padding_value, dtype=sequences[0].dtype)
    for i, s in enumerate(sequences):
        start = longest - s.shape[0] if padding_side == "left" else 0
        steps = slice(start, start + s.shape[0])
        padded[(i, steps) if batch_first else (steps, i)] = s
    return padded


def unpad_sequence(padded_sequences, lengths, batch_first=False):
    """The list of sequences that a padded batch was made from."""
    if not batch_first:
        padded_sequences = padded_sequences.transpose(0, 1)
    steps = torch.arange(padded_sequences.shape[1])
    return [padded[steps < length] for padded, length in zip(padded_sequences, lengths, strict=True)]


def pack_sequence(sequences, enforce_sorted=True):
    """A list of sequences of different lengths as a PackedSequence."""
    lengths = torch.as_tensor([s.shape[0] for s in sequences])
    return pack_padded_sequence(pad_sequence(sequences), lengths, enforce_sorted=enforce_sorted)


def unpack_sequence(packed_sequences):
    """The list of sequences a PackedSequence was made from."""
    padded, lengths = pad_packed_sequence(packed_sequences, batch_first=True)
    return unpad_sequence(padded, lengths, batch_first=True)


rnn = types.ModuleType(__name__ + ".rnn", "torch.nn.utils.rnn: sequences of different lengths.")
rnn.__all__ = _RNN_NAMES
rnn.__dict__.update({name: globals()[name] for name in _RNN_NAMES})
