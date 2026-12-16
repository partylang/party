"""Arrays of records whose fields are attributes: numpy.rec, numpy.lib.recfunctions and numpy.ma.mrecords."""
import builtins as _b
import contextlib as _contextlib
import itertools as _itertools
import os as _os
import warnings as _warnings
from collections import Counter as _Counter

import party.numpy as np

from . import _ma as ma

# ================================================================ numpy.rec

_ORDERS = {"b": ">", "l": "<", "n": "=", "s": "s", "i": "|", ">": ">", "<": "<", "=": "=", "|": "|"}


def find_duplicate(list):
    """The items that come more than once."""
    return [item for item, times in _Counter(list).items() if times > 1]


class format_parser:
    """The dtype that formats, names and titles given apart make; it is `.dtype`."""

    def __init__(self, formats, names, titles, aligned=False, byteorder=None):
        if formats is None:
            raise ValueError("Need formats argument")
        d = np.dtype([(f"f{i}", f) for i, f in enumerate(formats)] if isinstance(formats, list) else formats, aligned)
        if d.names is None:
            d = np.dtype([("f1", d)], aligned)
        own = [d.fields[n] for n in d.names]
        self._f_formats, self._offsets, self._nfields = [f[0] for f in own], [f[1] for f in own], len(own)
        self._names, self._titles = self._checked_names(names), self._checked_titles(titles)
        made = np.dtype({"names": self._names, "formats": self._f_formats, "offsets": self._offsets, "titles": self._titles})
        self.dtype = made if byteorder is None else made.newbyteorder(_ORDERS[byteorder[0].lower()])

    def _checked_names(self, names):
        names = names.split(",") if isinstance(names, str) else names or []
        if not isinstance(names, (list, tuple)):
            raise NameError(f"illegal input names {names!r}")
        out = [n.strip() for n in names[:self._nfields]]
        out += [f"f{i}" for i in range(len(out), self._nfields)]
        twice = find_duplicate(out)
        if twice:
            raise ValueError(f"Duplicate field names: {twice}")
        return out

    def _checked_titles(self, titles):
        out = [t.strip() for t in (titles or [])[:self._nfields]]
        return out + [None] * (self._nfields - len(out))


class record(np.void):
    """One record, whose fields are attributes."""
    __module__ = "numpy"

    def __getattribute__(self, name):
        try:
            return np.void.__getattribute__(self, name)
        except AttributeError:
            pass
        if name.startswith("_"):
            raise AttributeError(f"'record' object has no attribute '{name}'")
        field = (np.void.__getattribute__(self, "dtype").fields or {}).get(name)
        if field is None:
            raise AttributeError(f"'record' object has no attribute '{name}'")
        found = self.getfield(*field[:2])
        d = getattr(found, "dtype", None)
        return found.view((type(self), d)) if d is not None and d.names is not None else found

    def __setattr__(self, name, value):
        if name in ("setfield", "getfield", "dtype"):
            raise AttributeError(f"Cannot set '{name}' attribute")
        if name == "_a":                    # what a record is made of here
            np.void.__setattr__(self, name, value)
            return
        field = (self.dtype.fields or {}).get(name)
        if field is not None:
            self.setfield(value, *field[:2])
        elif getattr(self, name, None):
            np.void.__setattr__(self, name, value)
        else:
            raise AttributeError(f"'record' object has no attribute '{name}'")

    def __getitem__(self, index):
        found = np.void.__getitem__(self, index)
        return found.view((type(self), found.dtype)) if isinstance(found, np.void) and found.dtype.names is not None else found

    def pprint(self):
        """The fields below one another."""
        names = self.dtype.names
        width = _b.max(len(n) for n in names)
        return "\n".join(f"{n:>{width}}: {getattr(self, n)}" for n in names)


def _as_records(d):
    """A record dtype whose elements are of the class above."""
    return np.dtype((record, d))


class recarray(np.ndarray):
    """An array of records whose fields are attributes."""

    def __new__(cls, shape, dtype=None, buf=None, offset=0, strides=None, formats=None, names=None, titles=None, byteorder=None, aligned=False, order="C"):
        d = np.dtype(dtype) if dtype is not None else format_parser(formats, names, titles, aligned, byteorder).dtype
        more = {} if buf is None else {"buffer": buf, "offset": offset, "strides": strides}
        return np.ndarray.__new__(cls, shape, (record, d), order=order, **more)

    def __array_finalize__(self, obj):
        d = np.ndarray.dtype.__get__(self)
        if d.type is not record and issubclass(d.type, np.void) and d.names is not None:
            np.ndarray._set_dtype(self, _as_records(d))

    def __getattribute__(self, name):
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            pass
        fields = np.ndarray.dtype.__get__(self).fields
        if not fields or name not in fields:
            raise AttributeError(f"recarray has no attribute {name}")
        found = self.getfield(*fields[name][:2])
        if found.dtype.names is None:
            return found.view(np.ndarray)
        return found.view(dtype=(self.dtype.type, found.dtype)) if issubclass(found.dtype.type, np.void) else found

    def __setattr__(self, name, value):
        if name == "dtype" and issubclass(value.type, np.void) and value.names is not None:
            value = _as_records(value)
        fields = np.ndarray.dtype.__get__(self).fields or {}
        if name not in fields:
            object.__setattr__(self, name, value)
            return
        if name in self.__dict__ or hasattr(type(self), name):        # an attribute that hides a field of that name
            try:
                object.__setattr__(self, name, value)
                if name in self.__dict__ or isinstance(getattr(type(self), name, None), property):
                    return
            except Exception:
                pass
        self.setfield(value, *fields[name][:2])

    def __getitem__(self, index):
        found = super().__getitem__(index)
        if not isinstance(found, np.ndarray):
            return found
        if found.dtype.names is None:
            return found.view(type=np.ndarray)
        found = found.view(type(self))
        return found.view(dtype=(self.dtype.type, found.dtype)) if issubclass(found.dtype.type, np.void) else found

    def __repr__(self):
        d = self.dtype
        ours = d.type is record or not issubclass(d.type, np.void)
        start = "rec.array(" if ours else "array("
        d = np.dtype((np.void, d)) if d.type is record else d
        text = np.array2string(self, separator=", ", prefix=start, suffix=",") if self.size > 0 or self.shape == (0,) else f"[], shape={self.shape!r}"
        return f"{start}{text},\n{' ' * len(start)}dtype={d})" + ("" if ours else ".view(numpy.recarray)")

    def field(self, attr, val=None):
        """A field by its name or number; with `val`, sets it."""
        d = np.ndarray.dtype.__get__(self)
        place = d.fields[d.names[attr] if isinstance(attr, int) else attr][:2]
        if val is not None:
            return self.setfield(val, *place)
        found = self.getfield(*place)
        return found if found.dtype.names is not None else found.view(np.ndarray)


def _asked_shape(shape):
    if isinstance(shape, int) and shape == 0:
        _warnings.warn("Passing `shape=0` to have the shape be inferred is deprecated, and in future will be equivalent to `shape=(0,)`. To infer the shape and "
                       "suppress this warning, pass `shape=None` instead.", FutureWarning, stacklevel=4)
        return None
    return shape


def _asked_dtype(dtype, formats, names, titles, aligned, byteorder):
    return np.dtype(dtype) if dtype is not None else format_parser(formats, names, titles, aligned, byteorder).dtype


def fromarrays(arrayList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    """Records out of arrays, one for each field."""
    arrays = [np.asarray(x) for x in arrayList]
    shape = _asked_shape(shape)
    shape = arrays[0].shape if shape is None else (shape,) if isinstance(shape, int) else shape
    if formats is None and dtype is None:
        formats = [a.dtype for a in arrays]
    d = _asked_dtype(dtype, formats, names, titles, aligned, byteorder)
    if len(d) != len(arrays):
        raise ValueError("mismatch between the number of fields and the number of arrays")
    inner = len(d[0].shape)
    shape = shape[:-inner] if inner else shape
    out = recarray(shape, d)
    for k, (name, a) in enumerate(zip(d.names, arrays)):
        if a.shape[:a.ndim - d[k].ndim] != shape:
            raise ValueError(f'array-shape mismatch in array {k} ("{name}")')
        out[name] = a
    return out


def fromrecords(recList, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    """Records out of a list of tuples."""
    if formats is None and dtype is None:
        table = np.array(recList, dtype=object)
        return fromarrays([np.array(table[..., i].tolist()) for i in range(table.shape[-1])], shape=shape, names=names, titles=titles, aligned=aligned,
                          byteorder=byteorder)
    d = _as_records(dtype) if dtype is not None else format_parser(formats, names, titles, aligned, byteorder).dtype
    try:
        out = np.array(recList, dtype=d)
    except (TypeError, ValueError):
        shape = _asked_shape(shape)
        shape = len(recList) if shape is None else shape
        shape = (shape,) if isinstance(shape, int) else shape
        if len(shape) > 1:
            raise ValueError("Can only deal with 1-d array.") from None
        out = recarray(shape, d)
        for k in range(out.size):
            out[k] = tuple(recList[k])
        _warnings.warn("fromrecords expected a list of tuples, may have received a list of lists instead. In the future that will raise an error", FutureWarning,
                       stacklevel=2)
        return out
    if shape is not None and out.shape != shape:
        out = out.reshape(shape)
    return out.view(recarray)


def _no_objects(d):
    if d.hasobject:
        raise ValueError(f"Cannot create record array for dtype {d}. Arrays containing references are not supported.")


def fromstring(datastring, dtype=None, shape=None, offset=0, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    """Records on the memory of some bytes."""
    if dtype is None and formats is None:
        raise TypeError("fromstring() needs a 'dtype' or 'formats' argument")
    d = _asked_dtype(dtype, formats, names, titles, aligned, byteorder)
    _no_objects(d)
    shape = _asked_shape(shape)
    if shape in (None, -1):
        shape = (len(datastring) - offset) // d.itemsize
    return recarray(shape, d, buf=datastring, offset=offset)


def get_remaining_size(fd):
    """How many bytes of a file are left."""
    here = fd.tell()
    try:
        fd.seek(0, 2)
        return fd.tell() - here
    finally:
        fd.seek(here, 0)


def fromfile(fd, dtype=None, shape=None, offset=0, formats=None, names=None, titles=None, aligned=False, byteorder=None):
    """Records out of a file."""
    if dtype is None and formats is None:
        raise TypeError("fromfile() needs a 'dtype' or 'formats' argument")
    shape = _asked_shape(shape)
    shape = (-1,) if shape is None else (shape,) if isinstance(shape, int) else tuple(shape)
    with _contextlib.nullcontext(fd) if hasattr(fd, "readinto") else open(_os.fspath(fd), "rb") as file:
        if offset > 0:
            file.seek(offset, 1)
        size = get_remaining_size(file)
        d = _asked_dtype(dtype, formats, names, titles, aligned, byteorder)
        _no_objects(d)
        count = int(np.prod(shape))
        if count * d.itemsize < 0:
            shape = list(shape)
            shape[shape.index(-1)] = size // -(count * d.itemsize)
            shape = tuple(shape)
            count = int(np.prod(shape))
        if count * d.itemsize > size:
            raise ValueError("Not enough bytes left in file for specified shape and type.")
        out = recarray(shape, d)
        if file.readinto(memoryview(np.asarray(out).view(np.uint8).reshape(-1)) if out.size else bytearray()) != count * d.itemsize:
            raise OSError("Didn't read as many bytes as expected")
    return out


def array(obj, dtype=None, shape=None, offset=0, strides=None, formats=None, names=None, titles=None, aligned=False, byteorder=None, copy=True):
    """Records out of nearly anything."""
    if (obj is None or isinstance(obj, str) or hasattr(obj, "readinto")) and formats is None and dtype is None:
        raise ValueError("Must define formats (or dtype) if object is None, string, or an open file")
    more = {}
    if dtype is not None:
        dtype = np.dtype(dtype)
    elif formats is not None:
        dtype = format_parser(formats, names, titles, aligned, byteorder).dtype
    else:
        more = dict(formats=formats, names=names, titles=titles, aligned=aligned, byteorder=byteorder)
    if obj is None:
        if shape is None:
            raise ValueError("Must define a shape if obj is None")
        return recarray(shape, dtype, buf=obj, offset=offset, strides=strides)
    if isinstance(obj, bytes):
        return fromstring(obj, dtype, shape=shape, offset=offset, **more)
    if isinstance(obj, (list, tuple)):
        return (fromrecords if isinstance(obj[0], (tuple, list)) else fromarrays)(obj, dtype=dtype, shape=shape, **more)
    if hasattr(obj, "readinto"):
        return fromfile(obj, dtype=dtype, shape=shape, offset=offset)
    if not isinstance(obj, np.ndarray):
        if not isinstance(getattr(obj, "__array_interface__", None), dict):
            raise ValueError("Unknown input type")
        obj, copy = np.array(obj), False
    out = obj.view(dtype) if dtype is not None and obj.dtype != dtype else obj
    out = out.copy() if copy else out
    return out if isinstance(obj, recarray) else out.view(recarray)


# ================================================================ numpy.lib.recfunctions

class recfunctions:
    """np.lib.recfunctions: putting records together, taking them apart, and changing their fields."""

    def recursive_fill_fields(input, output):
        """Copies the fields of one array of records into the fields of the same names of another."""
        for name in output.dtype.names:
            try:
                found = input[name]
            except ValueError:
                continue
            if found.dtype.names is not None:
                recfunctions.recursive_fill_fields(found, output[name])
            else:
                output[name][:len(found)] = found
        return output

    def _get_fieldspec(dtype):
        """The fields as the list that np.dtype takes."""
        if dtype.names is None:
            return [("", dtype)]
        own = [(n, dtype.fields[n]) for n in dtype.names]
        return [(n if len(f) == 2 else (f[2], n), f[0]) for n, f in own]

    def get_names(adtype):
        """The names of the fields; of a field of records, (name, its fields' names)."""
        return tuple(n if adtype[n].names is None else (n, recfunctions.get_names(adtype[n])) for n in adtype.names)

    def get_names_flat(adtype):
        """The names of the fields, and after each those of the fields in it."""
        out = []
        for n in adtype.names:
            out += [n, *(recfunctions.get_names_flat(adtype[n]) if adtype[n].names is not None else ())]
        return tuple(out)

    def flatten_descr(ndtype):
        """The fields that are not records, as (name, dtype)."""
        if ndtype.names is None:
            return (("", ndtype),)
        out = []
        for n in ndtype.names:
            d = ndtype.fields[n][0]
            out += recfunctions.flatten_descr(d) if d.names is not None else [(n, d)]
        return tuple(out)

    def _zip_dtype(seqarrays, flatten=False):
        """The dtype of arrays side by side."""
        out = []
        for a in seqarrays:
            d = a.dtype
            if flatten:
                out += recfunctions.flatten_descr(d)
            elif d.names is not None and len(d.names) == 1:
                out += recfunctions._get_fieldspec(d)
            else:
                out.append(("", d))
        return np.dtype(out)

    def _zip_descr(seqarrays, flatten=False):
        return recfunctions._zip_dtype(seqarrays, flatten=flatten).descr

    def get_fieldstructure(adtype, lastname=None, parents=None):
        """For each field the fields it is in, from the outermost."""
        parents = {} if parents is None else parents
        for n in adtype.names:
            d = adtype[n]
            if d.names is not None:
                parents[n] = [lastname] if lastname else []
                parents.update(recfunctions.get_fieldstructure(d, n, parents))
            else:
                above = list(parents.get(lastname) or [])
                parents[n] = above + [lastname] if lastname else []
        return parents

    def _izip_records(seqarrays, fill_value=None, flatten=True):
        """The records at each place of several sequences, joined."""
        def flat(items):
            for x in items:
                if isinstance(x, np.void):
                    yield from flat(tuple(x))
                else:
                    yield x

        def parts(items):
            for x in items:
                if hasattr(x, "__iter__") and not isinstance(x, (str, np.void)) or isinstance(x, np.void) and len(tuple(x)) == 1:
                    yield from parts(x)
                else:
                    yield x
        for row in _itertools.zip_longest(*seqarrays, fillvalue=fill_value):
            yield tuple((flat if flatten else parts)(row))

    def _fix_output(output, usemask=True, asrecarray=False):
        """The result as it was asked for: masked or not, with fields as attributes or not."""
        if usemask and isinstance(output, ma.MaskedArray):
            return output.view(MaskedRecords) if asrecarray else output
        output = ma.filled(output)
        return output.view(recarray) if asrecarray else output

    def _fix_defaults(output, defaults=None):
        """Puts defaults where fields are masked."""
        data, mask, fill = output.data, output.mask, output.fill_value
        for name, value in (defaults or {}).items():
            if name in output.dtype.names:
                fill[name] = value
                data[name][mask[name]] = value
        return output

    def merge_arrays(seqarrays, fill_value=-1, flatten=False, usemask=False, asrecarray=False):
        """Arrays side by side as the fields of records; short ones go on with the fill value."""
        if len(seqarrays) == 1:
            seqarrays = np.asanyarray(seqarrays[0])
        if isinstance(seqarrays, (np.ndarray, np.void)):
            d = seqarrays.dtype
            d = np.dtype([("", d)]) if d.names is None else d
            if not flatten or recfunctions._zip_dtype((seqarrays,), flatten=True) == d:
                kind = (MaskedRecords if asrecarray else ma.MaskedArray) if usemask else recarray if asrecarray else np.ndarray
                return seqarrays.ravel().view(dtype=d, type=kind)
            seqarrays = (seqarrays,)
        else:
            seqarrays = [np.asanyarray(a) for a in seqarrays]
        longest = _b.max(a.size for a in seqarrays)
        d = recfunctions._zip_dtype(seqarrays, flatten=flatten)
        data, masks = [], []
        for a in seqarrays:
            missing = longest - a.size
            hidden = ma.getmaskarray(a).ravel()
            value, mask = None, True
            if missing:
                value = ma._check_fill_value(fill_value, a.dtype)
                if isinstance(value, (np.ndarray, np.void)):
                    if len(value.dtype) == 1:
                        value = value.item()[0]
                    else:
                        value, mask = np.array(value, dtype=a.dtype, ndmin=1), np.ones((1,), dtype=hidden.dtype)
                        value = value[0] if a.dtype.names is None else value
            data.append(_itertools.chain(np.asarray(a.ravel()), [value] * missing))
            masks.append(_itertools.chain(hidden, [mask] * missing))
        out = np.fromiter(tuple(recfunctions._izip_records(data, flatten=flatten)), dtype=d, count=longest)
        if usemask:
            out = ma.array(out, mask=list(recfunctions._izip_records(masks, flatten=flatten)))
        return out.view(MaskedRecords if usemask else recarray) if asrecarray else out

    def drop_fields(base, drop_names, usemask=True, asrecarray=False):
        """The records without some fields."""
        drop = {drop_names} if isinstance(drop_names, str) else set(drop_names)

        def kept(d):
            out = []
            for n in d.names:
                if n in drop:
                    continue
                inner = kept(d[n]) if d[n].names is not None else d[n]
                if inner or d[n].names is None:
                    out.append((n, inner))
            return out
        out = recfunctions.recursive_fill_fields(base, np.empty(base.shape, dtype=kept(base.dtype)))
        return recfunctions._fix_output(out, usemask=usemask, asrecarray=asrecarray)

    def _keep_fields(base, keep_names, usemask=True, asrecarray=False):
        """The records with only some fields."""
        out = recfunctions.recursive_fill_fields(base, np.empty(base.shape, dtype=[(n, base.dtype[n]) for n in keep_names]))
        return recfunctions._fix_output(out, usemask=usemask, asrecarray=asrecarray)

    def rec_drop_fields(base, drop_names):
        """drop_fields that gives a recarray."""
        return recfunctions.drop_fields(base, drop_names, usemask=False, asrecarray=True)

    def rename_fields(base, namemapper):
        """The same records with other names for their fields."""
        def renamed(d):
            return [(namemapper.get(n, n), renamed(d[n]) if d[n].names is not None else d[n]) for n in d.names]
        return base.view(renamed(base.dtype))

    def append_fields(base, names, data, dtypes=None, fill_value=-1, usemask=True, asrecarray=False):
        """The records with more fields."""
        if isinstance(names, (tuple, list)):
            if len(names) != len(data):
                raise ValueError("The number of arrays does not match the number of names")
        elif isinstance(names, str):
            names, data = [names], [data]
        if dtypes is None:
            dtypes = [None] * len(data)
        else:
            dtypes = list(dtypes) if isinstance(dtypes, (tuple, list)) else [dtypes]
            if len(dtypes) != len(data):
                if len(dtypes) != 1:
                    raise ValueError("The dtypes argument must be None, a dtype, or a list.")
                dtypes = dtypes * len(data)
        data = [np.array(a, copy=None, subok=True, dtype=d) for a, d in zip(data, dtypes)]
        data = [a.view([(n, a.dtype)]) for a, n in zip(data, names)]
        base = recfunctions.merge_arrays(base, usemask=usemask, fill_value=fill_value)
        data = recfunctions.merge_arrays(data, flatten=True, usemask=usemask, fill_value=fill_value) if len(data) > 1 else data[0]
        out = ma.masked_all(_b.max(len(base), len(data)), dtype=recfunctions._get_fieldspec(base.dtype) + recfunctions._get_fieldspec(data.dtype))
        for part in (base, data):
            out = recfunctions.recursive_fill_fields(part, out)
        return recfunctions._fix_output(out, usemask=usemask, asrecarray=asrecarray)

    def rec_append_fields(base, names, data, dtypes=None):
        """append_fields that gives a recarray."""
        return recfunctions.append_fields(base, names, data=data, dtypes=dtypes, asrecarray=True, usemask=False)

    def repack_fields(a, align=False, recurse=False):
        """The records, or a dtype, without gaps between the fields, or with those that align=True makes."""
        if not isinstance(a, np.dtype):
            return a.astype(recfunctions.repack_fields(a.dtype, align=align, recurse=recurse), copy=False)
        if a.names is None:
            return a
        fields = []
        for n in a.names:
            f = a.fields[n]
            fields.append(((f[2], n) if len(f) == 3 else n, recfunctions.repack_fields(f[0], align=align, recurse=True) if recurse else f[0]))
        return np.dtype((a.type, np.dtype(fields, align=align)))

    def _get_fields_and_offsets(dt, offset=0):
        """(dtype, count, offset) for each field that is not a record, in order."""
        out = []
        for n in dt.names:
            d, at = dt.fields[n][0], dt.fields[n][1] + offset
            count = 1
            while d.shape != ():
                count *= int(np.prod(d.shape))
                d = d.base
            if d.names is None:
                out.append((np.dtype((d, (count,))), count, at))
            else:
                inner = recfunctions._get_fields_and_offsets(d, at)
                out += [(k, c, o + i * d.itemsize) for i in range(count) for k, c, o in inner]
        return out

    def _common_stride(offsets, counts, itemsize):
        """The distance between the fields when it is always the same, else None."""
        if len(offsets) <= 1:
            return itemsize
        back = offsets[1] < offsets[0]
        last = stride = None
        for offset, count in zip(offsets[::-1], counts[::-1]) if back else zip(offsets, counts):
            end = offset
            if count != 1:
                if back or stride not in (None, itemsize):
                    return None
                stride, end = itemsize, offset + (count - 1) * itemsize
            if last is not None:
                apart = offset - last
                if stride not in (None, apart):
                    return None
                stride = apart
            last = end
        return -stride if back else stride

    def structured_to_unstructured(arr, dtype=None, copy=False, casting="unsafe"):
        """The fields as a last dimension."""
        if arr.dtype.names is None:
            raise ValueError("arr must be a structured array")
        fields = recfunctions._get_fields_and_offsets(arr.dtype)
        if not fields:
            raise ValueError("arr has no fields. Unable to guess dtype") if dtype is None else NotImplementedError("arr with no fields is not supported")
        kinds, counts, offsets = zip(*fields)
        names = [f"f{n}" for n in range(len(fields))]
        d = np.result_type(*[k.base for k in kinds]) if dtype is None else np.dtype(dtype)
        arr = arr.view(np.dtype({"names": names, "formats": kinds, "offsets": offsets, "itemsize": arr.dtype.itemsize}))
        if not copy and type(arr) in (np.ndarray, recarray, np.memmap) and _b.all(k.base == d for k in kinds):
            stride = recfunctions._common_stride(offsets, counts, d.itemsize)
            if stride is not None:          # the fields can be seen as a dimension where they lie
                plain = np.asarray(arr)
                first = _b.min(offsets)
                out = plain._window(first, (*arr.shape, _b.sum(counts)), (*arr.strides, _b.abs(stride)), d)
                out = out[..., ::-1] if stride < 0 else out
                return out if type(arr) is np.ndarray else arr.__array_wrap__(out)
        arr = arr.astype(np.dtype({"names": names, "formats": [(d, k.shape) for k in kinds]}), copy=copy, casting=casting)
        return arr.view((d, (_b.sum(counts),)))

    def unstructured_to_structured(arr, dtype=None, names=None, align=False, copy=False, casting="unsafe"):
        """The last dimension as fields."""
        if arr.shape == ():
            raise ValueError("arr must have at least one dimension")
        n = arr.shape[-1]
        if n == 0:
            raise NotImplementedError("last axis with size 0 is not supported")
        if dtype is None:
            d = np.dtype([(name, arr.dtype) for name in (names if names is not None else [f"f{i}" for i in range(n)])], align=align)
        else:
            if names is not None:
                raise ValueError("don't supply both dtype and names")
            d = np.dtype(dtype)
        fields = recfunctions._get_fields_and_offsets(d)
        kinds, counts, offsets = zip(*fields) if fields else ((), (), ())
        if dtype is not None:
            if n != _b.sum(counts):
                raise ValueError("The length of the last dimension of arr must be equal to the number of fields in dtype")
            if align and not d.isalignedstruct:
                raise ValueError("align was True but dtype is not aligned")
        names = [f"f{i}" for i in range(len(fields))]
        arr = np.ascontiguousarray(arr).view(np.dtype({"names": names, "formats": [(arr.dtype, k.shape) for k in kinds]}))
        arr = arr.astype(np.dtype({"names": names, "formats": kinds, "offsets": offsets, "itemsize": d.itemsize}), copy=copy, casting=casting)
        return arr.view(d)[..., 0]

    def apply_along_fields(func, arr):
        """func(the fields as a last dimension, axis=-1)."""
        if arr.dtype.names is None:
            raise ValueError("arr must be a structured array")
        return func(recfunctions.structured_to_unstructured(arr), axis=-1)

    def assign_fields_by_name(dst, src, zero_unassigned=True):
        """Sets each field from the field of the same name, others to 0."""
        if dst.dtype.names is None:
            dst[...] = src
            return
        for name in dst.dtype.names:
            if name in src.dtype.names:
                recfunctions.assign_fields_by_name(dst[name], src[name], zero_unassigned)
            elif zero_unassigned:
                dst[name] = 0

    def require_fields(array, required_dtype):
        """The records with the fields of another dtype."""
        out = np.empty(array.shape, dtype=required_dtype)
        recfunctions.assign_fields_by_name(out, array)
        return out

    def stack_arrays(arrays, defaults=None, usemask=True, asrecarray=False, autoconvert=False):
        """Arrays of records one after the other, with the fields of all."""
        if isinstance(arrays, np.ndarray):
            return arrays
        if len(arrays) == 1:
            return arrays[0]
        parts = [np.asanyarray(a).ravel() for a in arrays]
        fields = []
        for a in parts:
            for name, d in recfunctions._get_fieldspec(a.dtype):
                at = next((i for i, (n, _) in enumerate(fields) if n == name), None)
                if at is None or a is parts[0]:
                    fields.append((name, d))
                elif autoconvert:
                    fields[at] = (name, _b.max(d, fields[at][1]))
                elif d != fields[at][1]:
                    raise TypeError(f"Incompatible type '{fields[at][1]}' <> '{d}'")
        if len(fields) == 1:
            out = ma.concatenate(parts)
        else:
            out = ma.masked_all((_b.sum(len(a) for a in parts),), fields)
            at, seen = 0, []
            for a in parts:
                if a.dtype.names is None:
                    out[f"f{len(seen)}"][at:at + len(a)] = a
                for name in a.dtype.names or ():
                    out[name][at:at + len(a)] = a[name]
                    if name not in seen:
                        seen.append(name)
                at += len(a)
        return recfunctions._fix_output(recfunctions._fix_defaults(out, defaults), usemask=usemask, asrecarray=asrecarray)

    def find_duplicates(a, key=None, ignoremask=True, return_index=False):
        """The records that come more than once, by all fields or by one."""
        a = np.asanyarray(a).ravel()
        base = a
        if key:
            for name in recfunctions.get_fieldstructure(a.dtype)[key]:
                base = base[name]
            base = base[key]
        places = base.argsort()
        in_order = base[places]
        data = in_order.filled()
        same = data[:-1] == data[1:]
        if ignoremask:
            same[in_order.recordmask[1:]] = False
        same = np.concatenate(([False], same))
        same[:-1] = same[:-1] + same[1:]
        found = a[places][same]
        return (found, places[same]) if return_index else found

    def join_by(key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None, usemask=True, asrecarray=False):
        """The records of two arrays that have the same key joined; with `outer` or `leftouter` the others too."""
        if jointype not in ("inner", "outer", "leftouter"):
            raise ValueError(f"The 'jointype' argument should be in 'inner', 'outer' or 'leftouter' (got '{jointype}' instead)")
        key = (key,) if isinstance(key, str) else key
        if len(set(key)) != len(key):
            raise ValueError(f"duplicate join key {next(x for n, x in enumerate(key) if x in key[n + 1:])!r}")
        for name in key:
            for r, what in ((r1, "r1"), (r2, "r2")):
                if name not in r.dtype.names:
                    raise ValueError(f"{what} does not have key field {name!r}")
        r1, r2 = r1.ravel(), r2.ravel()
        count = len(r1)
        names1, names2 = r1.dtype.names, r2.dtype.names
        if (set(names1) & set(names2)) - set(key) and not (r1postfix or r2postfix):
            raise ValueError("r1 and r2 contain common names, r1postfix and r2postfix can't both be empty")
        keys = [n for n in names1 if n in key]
        mine = recfunctions._keep_fields(r1, keys)
        both = ma.concatenate((mine, recfunctions._keep_fields(r2, keys)))
        order = both.argsort(order=key)
        both = both[order]
        paired = ma.concatenate(([False], both[1:] == both[:-1]))
        paired[:-1] = paired[1:] + paired[:-1]
        found = order[paired]
        at1, at2 = found[found < count], found[found >= count] - count
        common1, common2 = len(at1), len(at2)
        if jointype != "inner":
            alone = order[~paired]
            at1 = np.concatenate((at1, alone[alone < count]))
            if jointype == "outer":
                at2 = np.concatenate((at2, alone[alone >= count] - count))
        more1, more2 = len(at1) - common1, len(at2) - common2
        fields = recfunctions._get_fieldspec(mine.dtype) + [f for f in recfunctions._get_fieldspec(r1.dtype) if f[0] not in key]
        for name, d in recfunctions._get_fieldspec(r2.dtype):
            at = next((i for i, (n, _) in enumerate(fields) if n == name), None)
            if at is None:
                fields.append((name, d))
            elif name in key:
                fields[at] = (name, _b.max(d, fields[at][1]))
            else:
                fields[at:at + 1] = [(name + r1postfix, fields[at][1]), (name + r2postfix, d)]
        common = _b.max(common1, common2)
        out = ma.masked_all((common + more1 + more2,), dtype=np.dtype(fields))
        names = out.dtype.names
        for name in names1:
            part = r1[at1][name]
            if name not in names or name in names2 and not r2postfix and name not in key:
                name += r1postfix
            out[name][:common1] = part[:common1]
            if jointype != "inner":
                out[name][common:common + more1] = part[common1:]
        for name in names2:
            part = r2[at2][name]
            if name not in names or name in names1 and not r1postfix and name not in key:
                name += r2postfix
            out[name][:common2] = part[:common2]
            if jointype == "outer" and more2:
                out[name][-more2:] = part[common2:]
        out.sort(order=key)
        return recfunctions._fix_output(recfunctions._fix_defaults(out, defaults), usemask=usemask, asrecarray=asrecarray)

    def rec_join(key, r1, r2, jointype="inner", r1postfix="1", r2postfix="2", defaults=None):
        """join_by that gives a recarray."""
        return recfunctions.join_by(key, r1, r2, jointype=jointype, r1postfix=r1postfix, r2postfix=r2postfix, defaults=defaults, usemask=False, asrecarray=True)


for _name, _value in list(vars(recfunctions).items()):
    if callable(_value) and not isinstance(_value, type):
        setattr(recfunctions, _name, staticmethod(_value))


# ================================================================ numpy.ma.mrecords

_RESERVED = ["_data", "_mask", "_fieldmask", "dtype"]


class MaskedRecords(ma.MaskedArray):
    """An array of records whose fields are attributes and can be masked one by one."""

    def __new__(cls, shape, dtype=None, buf=None, offset=0, strides=None, formats=None, names=None, titles=None, byteorder=None, aligned=False, mask=ma.nomask,
                hard_mask=False, fill_value=None, keep_mask=True, copy=False, **options):
        self = recarray.__new__(cls, shape, dtype=dtype, buf=buf, offset=offset, strides=strides, formats=formats, names=names, titles=titles, byteorder=byteorder,
                                aligned=aligned)
        kind = ma.make_mask_descr(self.dtype)
        if mask is ma.nomask or not np.size(mask):
            if not keep_mask:
                self._mask = tuple([False] * len(kind))
            return self
        mask = np.array(mask, copy=True if copy else None)
        if mask.shape != self.shape:
            if mask.size == 1:
                mask = np.resize(mask, self.shape)
            elif mask.size == self.size:
                mask = np.reshape(mask, self.shape)
            else:
                raise ma.MAError(f"Mask and data not compatible: data size is {self.size}, mask size is {mask.size}.")
        if not keep_mask:
            self.__setmask__(mask)
            self._sharedmask = True
        else:
            self._mask = mask if mask.dtype == kind else np.array([tuple([m] * len(kind)) for m in mask], dtype=kind)
        return self

    def __array_finalize__(self, obj):
        mask = getattr(obj, "_mask", None)
        d = np.ndarray.dtype.__get__(self)
        if mask is None:
            mask = ma.make_mask_none(self.shape, dtype=d)
        elif mask is ma.nomask:
            mask = ma.make_mask_none(self.shape, dtype=d)
        self.__dict__["_mask"] = mask
        self._update_from(obj)
        if self.__dict__["_baseclass"] is np.ndarray:
            self.__dict__["_baseclass"] = recarray

    _data = property(lambda self: np.ndarray.view(self, recarray), doc="The records without their mask.")
    _fieldmask = property(lambda self: self._mask, doc="The mask, with a field for each field.")

    def __len__(self):
        return len(self._data) if self.ndim else len(self.dtype)

    def __getattribute__(self, name):
        try:
            return object.__getattribute__(self, name)
        except AttributeError:
            pass
        fields = np.ndarray.dtype.__get__(self).fields
        if not fields or name not in fields:
            raise AttributeError(f"record array has no attribute {name}")
        own = object.__getattribute__(self, "__dict__")
        found = np.ndarray.view(self, own["_baseclass"]).getfield(*fields[name][:2])
        if found.dtype.names is not None:
            raise NotImplementedError("MaskedRecords is currently limited to simple records.")
        mask = own.get("_mask")
        mask = mask[name] if mask is not None and mask.dtype.names is not None else mask
        if not found.shape and not np.any(mask):
            return found.item()
        out = found.view(ma.MaskedArray)
        out._baseclass, out._isfield, out._mask = np.ndarray, True, mask
        fill = own.get("_fill_value")
        out._fill_value = fill[name] if fill is not None else out._fill_value
        return out

    def __setattr__(self, name, value):
        if name in ("mask", "fieldmask"):
            self.__setmask__(value)
            return
        fields = np.ndarray.dtype.__get__(self).fields or {}
        if name not in fields:
            object.__setattr__(self, name, value)
            return
        own = object.__getattribute__(self, "__dict__")
        if value is ma.masked:
            fill = own["_fill_value"]
            data, mask = (fill[name] if fill is not None else value), True
        else:
            data, mask = ma.filled(value), ma.getmaskarray(value)
        self._data.setfield(data, *fields[name][:2])
        own["_mask"][name] = mask

    def __getitem__(self, index):
        own = self.__dict__
        data, mask = np.ndarray.view(self, own["_baseclass"]), own["_mask"]
        if isinstance(index, str):
            out = data[index].view(ma.MaskedArray)
            out._mask, out._sharedmask = mask[index], True
            if own["_fill_value"] is not None:
                out._fill_value = own["_fill_value"][index]
            return ma.masked if not out.ndim and out._mask else out
        out = np.asarray(data[index]).view(MaskedRecords)
        out._mask = np.asarray(mask[index]).view(recarray)
        return out

    def __setitem__(self, index, value):
        ma.MaskedArray.__setitem__(self, index, value)
        if isinstance(index, str):
            self._mask[index] = ma.getmaskarray(value)

    def __str__(self):
        columns = [getattr(self, name) for name in self.dtype.names]
        if self.size > 1:
            return "[" + ", ".join("(" + ",".join(map(str, row)) + ")" for row in zip(*columns)) + "]"
        return "(" + ", ".join(",".join(map(str, row)) for row in zip(columns)) + ")"

    def __repr__(self):
        names = self.dtype.names
        width = _b.max(len(n) for n in names) + 4
        lines = [f"{n:>{width}} : {getattr(self, n)}" for n in names]
        return "\n".join(["masked_records(", *lines, f"{'    fill_value':>{width}} : {self.fill_value}", "              )"])

    def view(self, dtype=None, type=None):
        """The same memory, as another dtype or class."""
        if type is None and dtype is not None and not (isinstance(dtype, _b.type) and issubclass(dtype, np.ndarray)):
            dtype = np.dtype(dtype)
            if dtype.names is None:
                type = self.__class__.__bases__[0]
        return super().view(*[x for x in (dtype, type) if x is not None])

    def harden_mask(self):
        """From now on assigning to a masked element does not unmask it."""
        self._hardmask = True

    def soften_mask(self):
        """Assigning to a masked element unmasks it again."""
        self._hardmask = False

    def copy(self):
        """A copy of the records and of the mask."""
        out = self._data.copy().view(type(self))
        out._mask = self._mask.copy()
        return out

    def tolist(self, fill_value=None):
        """The records as a list of tuples, None for what is masked."""
        if fill_value is not None:
            return self.filled(fill_value).tolist()
        out = np.array(self.filled().tolist(), dtype=object)
        out[np.array(self._mask.tolist())] = None
        return out.tolist()

    def __getstate__(self):
        return 1, self.shape, self.dtype, self.flags.fnc, self._data.tobytes(), self._mask.tobytes(), self._fill_value

    def __setstate__(self, state):
        _, shape, dtype, turned, raw, mask, fill = state
        np.ndarray.__setstate__(self, (1, shape, dtype, turned, raw))
        kept = np.ndarray((0,), bool)
        kept.__setstate__((1, shape, np.dtype([(name, np.bool_) for name in dtype.names]), turned, mask))
        self.__dict__["_mask"] = kept
        self.fill_value = fill

    def __reduce__(self):
        return _mrreconstruct, (type(self), self._baseclass, (0,), "b"), self.__getstate__()


def _mrreconstruct(subtype, baseclass, baseshape, basetype):
    """Empty masked records for a pickle to fill."""
    data = np.ndarray.__new__(baseclass, baseshape, basetype).view(subtype)
    return subtype.__new__(subtype, data.shape, mask=np.ndarray.__new__(np.ndarray, baseshape, "b1"), dtype=basetype)


class mrecords:
    """numpy.ma.mrecords."""
    MaskedRecords = mrecarray = MaskedRecords
    _mrreconstruct = staticmethod(_mrreconstruct)

    @staticmethod
    def fromarrays(arraylist, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None, fill_value=None):
        """Masked records out of arrays, one for each field."""
        masks = [np.atleast_1d(ma.getmaskarray(x)) for x in arraylist]
        out = fromarrays([ma.getdata(x) for x in arraylist], dtype=dtype, shape=shape, formats=formats, names=names, titles=titles, aligned=aligned,
                         byteorder=byteorder).view(MaskedRecords)
        out._mask.flat = list(zip(*masks))
        if fill_value is not None:
            out.fill_value = fill_value
        return out

    @staticmethod
    def fromrecords(reclist, dtype=None, shape=None, formats=None, names=None, titles=None, aligned=False, byteorder=None, fill_value=None, mask=ma.nomask):
        """Masked records out of records."""
        own = getattr(reclist, "_mask", None)
        if isinstance(reclist, np.ndarray):
            if isinstance(reclist, ma.MaskedArray):
                reclist = reclist.filled().view(np.ndarray)
            dtype = reclist.dtype if dtype is None else dtype
            reclist = reclist.tolist()
        out = fromrecords(reclist, dtype=dtype, shape=shape, formats=formats, names=names, titles=titles, aligned=aligned, byteorder=byteorder).view(MaskedRecords)
        if fill_value is not None:
            out.fill_value = fill_value
        if mask is not ma.nomask:
            mask = np.asarray(mask)
            if len(mask.dtype):
                out._mask.flat = mask
            elif mask.ndim == 2:
                out._mask.flat = [tuple(m) for m in mask]
            else:
                out.__setmask__(mask)
        if own is not None:
            out._mask[:] = own
        return out

    @staticmethod
    def _guessvartypes(arr):
        """The dtype of each column of a table of texts."""
        arr = np.asarray(arr)
        if arr.ndim > 2:
            raise ValueError("The array should be 2D at most!")
        out = []
        for text in arr[0] if arr.ndim == 2 else arr:
            for kind in (int, float, complex):
                try:
                    kind(text)
                except (ValueError, TypeError):
                    continue
                out.append(np.dtype(kind))
                break
            else:
                out.append(arr.dtype)
        return out

    @staticmethod
    def openfile(fname):
        """A file of text, opened."""
        if hasattr(fname, "readline"):
            return fname
        try:
            file = open(fname)
        except FileNotFoundError as e:
            raise FileNotFoundError(f"No such file: '{fname}'") from e
        if file.readline()[:2] != "\\x":
            file.seek(0, 0)
            return file
        file.close()
        raise NotImplementedError("Wow, binary file")

    @staticmethod
    def fromtextfile(fname, delimiter=None, commentchar="#", missingchar="", varnames=None, vartypes=None):
        """Masked records out of a file whose first line has the names of the columns."""
        with mrecords.openfile(fname) as file:
            while True:
                line = file.readline()
                found = line[:line.find(commentchar)].strip().split(delimiter)
                if len(found) > 1:
                    break
            table = ma.masked_array([line.strip().split(delimiter) for line in file if line[0] != commentchar and len(line) > 1])
        kinds = None if vartypes is None else [np.dtype(v) for v in vartypes]
        if kinds is not None and len(kinds) != table.shape[1]:
            _warnings.warn(f"Attempting to {len(kinds)} dtypes for {table.shape[1]} fields! Reverting to default.", stacklevel=2)
            kinds = None
        kinds = mrecords._guessvartypes(table[0]) if kinds is None else kinds
        columns = [ma.masked_array(a, mask=m, dtype=k, fill_value=ma.default_fill_value(k)) for a, m, k in zip(table.T, table.T == missingchar, kinds)]
        return mrecords.fromarrays(columns, dtype=list(zip(found if varnames is None else varnames, kinds)))

    @staticmethod
    def addfield(mrecord, newfield, newfieldname=None):
        """The records with one more field."""
        data, mask = mrecord._data, mrecord._mask
        if newfieldname is None or newfieldname in _RESERVED:
            newfieldname = f"f{len(data.dtype)}"
        newfield = ma.array(newfield)
        d = np.dtype(data.dtype.descr + [(newfieldname, newfield.dtype)])
        out, hidden = recarray(data.shape, d), recarray(data.shape, np.dtype([(n, np.bool_) for n in d.names]))
        for name in data.dtype.names:
            out[name], hidden[name] = data[name], mask[name]
        out[newfieldname], hidden[newfieldname] = newfield._data, ma.getmaskarray(newfield)
        out = out.view(MaskedRecords)
        out._mask = hidden
        return out
