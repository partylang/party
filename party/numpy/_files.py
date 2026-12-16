"""Arrays in files: .npy and .npz (np.lib.format), tables of text (loadtxt, genfromtxt, fromregex), and where files are found
(DataSource). numpy.lib's parts for this are the classes and functions here.
"""
import builtins as _b
import collections.abc as _abc
import contextlib as _contextlib
import functools as _functools
import io as _io
import itertools as _itertools
import math as _math
import operator as _operator
import os as _os
import pickle as _pickle
import re as _re
import struct as _struct
import warnings as _warnings
import weakref as _weakref

import party.numpy as np

from . import _more, _wide

# ---------------------------------------------------------------- finding and opening files

def _openers():
    """What opens a file of each kind of compression."""
    import bz2
    import gzip
    import lzma
    return {None: _b.open, ".bz2": bz2.open, ".gz": gzip.open, ".xz": lzma.open, ".lzma": lzma.open}


def _check_mode(mode, encoding, newline):
    if "t" in mode:
        if "b" in mode:
            raise ValueError(f"Invalid mode: {mode!r}")
    elif encoding is not None:
        raise ValueError("Argument 'encoding' not supported in binary mode")
    elif newline is not None:
        raise ValueError("Argument 'newline' not supported in binary mode")


class DataSource:
    """Files by name or address: those of the web are copied into a folder first, compressed ones opened as they read."""

    def __init__(self, destpath=_os.curdir):
        self._istmpdest = not destpath
        if destpath:
            self._destpath = _os.path.abspath(destpath)
        else:
            import tempfile
            self._destpath = tempfile.mkdtemp()

    def __del__(self):
        if getattr(self, "_istmpdest", False):
            import shutil
            shutil.rmtree(self._destpath)

    def _iszip(self, filename):
        return _os.path.splitext(filename)[1] in _openers()

    def _iswritemode(self, mode):
        return "w" in mode or "+" in mode

    def _splitzipext(self, filename):
        return _os.path.splitext(filename) if self._iszip(filename) else (filename, None)

    def _possible_names(self, filename):
        return [filename] + ([] if self._iszip(filename) else [filename + ext for ext in _openers() if ext])

    def _isurl(self, path):
        from urllib.parse import urlparse
        parts = urlparse(path)
        return bool(parts.scheme and parts.netloc)

    def _cache(self, path):
        """Copies a file into the folder; its path there."""
        import shutil
        from urllib.request import urlopen
        here = self.abspath(path)
        _os.makedirs(_os.path.dirname(here), exist_ok=True)
        if self._isurl(path):
            with urlopen(path) as source, _b.open(here, "wb") as target:
                shutil.copyfileobj(source, target)
        else:
            shutil.copyfile(path, here)
        return here

    def _findfile(self, path):
        there, here = self._possible_names(path), self._possible_names(self.abspath(path))
        for name in here + there if self._isurl(path) else there + here:
            if self.exists(name):
                return self._cache(name) if self._isurl(name) else name
        return None

    def abspath(self, path):
        """Where a file is, or would be, in the folder."""
        from urllib.parse import urlparse
        inside = path.split(self._destpath, 2)
        parts = urlparse(inside[1] if len(inside) > 1 else path)
        return _os.path.join(self._destpath, self._sanitize_relative_path(parts.netloc), self._sanitize_relative_path(parts.path))

    def _sanitize_relative_path(self, path):
        """A path that cannot lead out of the folder."""
        last, path = None, _os.path.normpath(path)
        while path != last:
            last = path
            path = path.lstrip(_os.sep).lstrip("/").lstrip(_os.pardir).removeprefix("..")
            path = _os.path.splitdrive(path)[1]
        return path

    def exists(self, path):
        """Whether the file is there: on disk, in the folder, or on the web."""
        if _os.path.exists(path) or _os.path.exists(self.abspath(path)):
            return True
        if not self._isurl(path):
            return False
        from urllib.error import URLError
        from urllib.request import urlopen
        try:
            urlopen(path).close()
        except URLError:
            return False
        return True

    def open(self, path, mode="r", encoding=None, newline=None):
        """Opens the file."""
        if self._isurl(path) and self._iswritemode(mode):
            raise ValueError("URLs are not writeable")
        found = self._findfile(path)
        if not found:
            raise FileNotFoundError(f"{path} not found.")
        ext = self._splitzipext(found)[1]
        _check_mode(mode, encoding, newline) if ext else None
        return _openers()[ext](found, mode=mode, encoding=encoding, newline=newline)


class Repository(DataSource):
    """Files whose names begin with one address."""

    def __init__(self, baseurl, destpath=_os.curdir):
        super().__init__(destpath)
        self._baseurl = baseurl

    def _fullpath(self, path):
        return path if len(path.split(self._baseurl, 2)) > 1 else _os.path.join(self._baseurl, path)

    def _findfile(self, path):
        return super()._findfile(self._fullpath(path))

    def abspath(self, path):
        return super().abspath(self._fullpath(path))

    def exists(self, path):
        return super().exists(self._fullpath(path))

    def open(self, path, mode="r", encoding=None, newline=None):
        return super().open(self._fullpath(path), mode, encoding, newline)

    def listdir(self):
        """The files there are."""
        if self._isurl(self._baseurl):
            raise NotImplementedError("Directory listing of URLs, not supported yet.")
        return _os.listdir(self._baseurl)


def open_text(path, mode="r", destpath=_os.curdir, encoding=None, newline=None):
    """Opens a file that may be compressed or on the web."""
    return DataSource(destpath).open(path, mode, encoding=encoding, newline=newline)


# ---------------------------------------------------------------- .npy

class format:
    """np.lib.format: what a .npy file looks like. A magic string, a version, the length of a header, the header (a dict written
    as Python writes it, with the dtype, the order in memory and the shape), and the bytes of the array."""
    MAGIC_PREFIX, MAGIC_LEN, ARRAY_ALIGN, BUFFER_SIZE = b"\x93NUMPY", 8, 64, 2 ** 18
    EXPECTED_KEYS, GROWTH_AXIS_MAX_DIGITS, _MAX_HEADER_SIZE = {"descr", "fortran_order", "shape"}, 21, 10000
    _header_size_info = {(1, 0): ("<H", "latin1"), (2, 0): ("<I", "latin1"), (3, 0): ("<I", "utf8")}

    def _check_version(version):
        if version not in ((1, 0), (2, 0), (3, 0), None):
            raise ValueError(f"we only support format version (1,0), (2,0), and (3,0), not {version}")

    def magic(major, minor):
        """The first eight bytes of a file of a version."""
        for number, name in ((major, "major"), (minor, "minor")):
            if not 0 <= number <= 255:
                raise ValueError(f"{name} version must be 0 <= {name} < 256")
        return format.MAGIC_PREFIX + bytes([major, minor])

    def read_magic(fp):
        """The version of a file, from its first bytes."""
        start = format._read_bytes(fp, format.MAGIC_LEN, "magic string")
        if start[:-2] != format.MAGIC_PREFIX:
            raise ValueError(f"the magic string is not correct; expected {format.MAGIC_PREFIX!r}, got {start[:-2]!r}")
        return start[-2], start[-1]

    def drop_metadata(dtype, /):
        """A dtype without metadata, its fields' included; itself when there are none."""
        if dtype.fields is not None:
            found = dtype.metadata is not None
            names, formats, offsets, titles = [], [], [], []
            for name in dtype.names:
                field = dtype.fields[name]
                plain = format.drop_metadata(field[0])
                found = found or plain is not field[0]
                names.append(name)
                formats.append(plain)
                offsets.append(field[1])
                titles.append(None if len(field) < 3 else field[2])
            if not found:
                return dtype
            made = np.dtype({"names": names, "formats": formats, "offsets": offsets, "titles": titles, "itemsize": dtype.itemsize}, align=dtype.isalignedstruct)
            return made
        if dtype.subdtype is not None:
            base = format.drop_metadata(dtype.subdtype[0])
            return dtype if dtype.metadata is None and base is dtype.subdtype[0] else np.dtype((base, dtype.subdtype[1]))
        return dtype if dtype.metadata is None else np.dtype(dtype.str)

    def dtype_to_descr(dtype):
        """What the header says of a dtype."""
        plain = format.drop_metadata(dtype)
        if plain is not dtype:
            _warnings.warn("metadata on a dtype is not saved to an npy/npz. Use another format (such as pickle) to store it.", UserWarning, stacklevel=2)
        if plain.names is not None:
            return plain.descr
        if not type(plain)._legacy:
            _warnings.warn("Custom dtypes are saved as python objects using the pickle protocol. Loading this file requires allow_pickle=True to be set.",
                           UserWarning, stacklevel=2)
            return "|O"
        return plain.str

    def descr_to_dtype(descr):
        """The dtype that a header speaks of; fields without a name are gaps."""
        if isinstance(descr, str):
            return np.dtype(descr)
        if isinstance(descr, tuple):
            return np.dtype((format.descr_to_dtype(descr[0]), descr[1]))
        names, formats, offsets, titles, at = [], [], [], [], 0
        for field in descr:
            d = format.descr_to_dtype(field[1])
            d = d if len(field) == 2 else np.dtype((d, field[2]))
            name = field[0]
            if not (name == "" and d.type is np.void and d.names is None):
                title, name = name if isinstance(name, tuple) else (None, name)
                names.append(name)
                titles.append(title)
                formats.append(d)
                offsets.append(at)
            at += d.itemsize
        return np.dtype({"names": names, "formats": formats, "titles": titles, "offsets": offsets, "itemsize": at})

    def header_data_from_array_1_0(array):
        """The header of an array, as a dict."""
        flags = array.flags
        return {"shape": array.shape, "fortran_order": not flags.c_contiguous and flags.f_contiguous, "descr": format.dtype_to_descr(array.dtype)}

    def _wrap_header(header, version):
        """The start of a file: magic, length and header, spaces so that the array begins at a multiple of 64."""
        form, encoding = format._header_size_info[version]
        raw = header.encode(encoding)
        length = len(raw) + 1
        pad = format.ARRAY_ALIGN - (format.MAGIC_LEN + _struct.calcsize(form) + length) % format.ARRAY_ALIGN
        try:
            start = format.magic(*version) + _struct.pack(form, length + pad)
        except _struct.error:
            raise ValueError(f"Header length {length} too big for version={version}") from None
        return start + raw + b" " * pad + b"\n"

    def _wrap_header_guess_version(header):
        """The same in the oldest version that can hold it."""
        for version in ((1, 0), (2, 0), (3, 0)):
            try:
                made = format._wrap_header(header, version)
            except (UnicodeEncodeError, ValueError):
                if version == (3, 0):
                    raise
                continue
            if version != (1, 0):
                _warnings.warn(f"Stored array in format {version[0]}.0. It can only be read by NumPy >= {'1.9' if version[0] == 2 else '1.17'}", UserWarning,
                               stacklevel=2)
            return made

    def _write_array_header(fp, d, version=None):
        text = "{" + "".join(f"'{key}': {value!r}, " for key, value in sorted(d.items())) + "}"
        shape = d["shape"]
        if len(shape):                  # room for the growing dimension to be written over
            text += " " * (format.GROWTH_AXIS_MAX_DIGITS - len(repr(shape[-1 if d["fortran_order"] else 0])))
        fp.write(format._wrap_header_guess_version(text) if version is None else format._wrap_header(text, version))

    def write_array_header_1_0(fp, d):
        """Writes a header in version 1.0."""
        format._write_array_header(fp, d, (1, 0))

    def write_array_header_2_0(fp, d):
        """Writes a header in version 2.0."""
        format._write_array_header(fp, d, (2, 0))

    def read_array_header_1_0(fp, max_header_size=_MAX_HEADER_SIZE):
        """(shape, whether in columns, dtype) from a header of version 1.0."""
        return format._read_array_header(fp, (1, 0), max_header_size)

    def read_array_header_2_0(fp, max_header_size=_MAX_HEADER_SIZE):
        """The same from a header of version 2.0."""
        return format._read_array_header(fp, (2, 0), max_header_size)

    def _filter_header(s):
        """A header that Python 2 wrote, without the L after long numbers."""
        import tokenize
        kept, number = [], False
        for token in tokenize.generate_tokens(_io.StringIO(s).readline):
            if not (number and token[0] == tokenize.NAME and token[1] == "L"):
                kept.append(token)
            number = token[0] == tokenize.NUMBER
        return tokenize.untokenize(kept)

    def _read_array_header(fp, version, max_header_size=_MAX_HEADER_SIZE):
        import ast
        if version not in format._header_size_info:
            raise ValueError(f"Invalid version {version!r}")
        form, encoding = format._header_size_info[version]
        [length] = _struct.unpack(form, format._read_bytes(fp, _struct.calcsize(form), "array header length"))
        text = format._read_bytes(fp, length, "array header").decode(encoding)
        if len(text) > max_header_size:
            raise ValueError(f"Header info length ({len(text)}) is large and may not be safe to load securely.\n"
                             "To allow loading, adjust `max_header_size` or fully trust the `.npy` file using `allow_pickle=True`.\n"
                             "For safety against large resource use or crashes, sandboxing may be necessary.")
        try:
            d = ast.literal_eval(text)
        except SyntaxError as e:
            if version > (2, 0):
                raise ValueError(f"Cannot parse header: {text!r}") from e
            text = format._filter_header(text)
            try:
                d = ast.literal_eval(text)
            except SyntaxError as second:
                raise ValueError(f"Cannot parse header: {text!r}") from second
            _warnings.warn("Reading `.npy` or `.npz` file required additional header parsing as it was created on Python 2. Save the file again to speed up "
                           "loading and avoid this warning.", UserWarning, stacklevel=4)
        if not isinstance(d, dict):
            raise ValueError(f"Header is not a dictionary: {d!r}")
        if d.keys() != format.EXPECTED_KEYS:
            raise ValueError(f"Header does not contain the correct keys: {sorted(d)!r}")
        if not isinstance(d["shape"], tuple) or not _b.all(isinstance(n, int) for n in d["shape"]):
            raise ValueError(f"shape is not valid: {d['shape']!r}")
        if not isinstance(d["fortran_order"], bool):
            raise ValueError(f"fortran_order is not a valid bool: {d['fortran_order']!r}")
        try:
            return d["shape"], d["fortran_order"], format.descr_to_dtype(d["descr"])
        except TypeError as e:
            raise ValueError(f"descr is not a valid dtype descriptor: {d['descr']!r}") from e

    def write_array(fp, array, version=None, allow_pickle=True, pickle_kwargs=None):
        """Writes an array to an open file."""
        format._check_version(version)
        format._write_array_header(fp, format.header_data_from_array_1_0(array), version)
        if array.dtype.hasobject or not type(array.dtype)._legacy:
            if not allow_pickle:
                raise ValueError("Object arrays cannot be saved when allow_pickle=False" if array.dtype.hasobject else
                                 "User-defined dtypes cannot be saved when allow_pickle=False")
            _pickle.dump(array, fp, protocol=4, **(pickle_kwargs or {}))
            return
        turned = array.flags.f_contiguous and not array.flags.c_contiguous
        raw = np.asarray(array.T if turned else array).tobytes()
        for at in range(0, len(raw), 2 ** 24):
            fp.write(raw[at:at + 2 ** 24])

    def read_array(fp, allow_pickle=False, pickle_kwargs=None, *, max_header_size=_MAX_HEADER_SIZE):
        """Reads the array in an open file."""
        version = format.read_magic(fp)
        format._check_version(version)
        shape, turned, dtype = format._read_array_header(fp, version, 2 ** 64 if allow_pickle else max_header_size)
        if dtype.hasobject:
            if not allow_pickle:
                raise ValueError("Object arrays cannot be loaded when allow_pickle=False")
            try:
                return _pickle.load(fp, **(pickle_kwargs or {}))
            except UnicodeError as e:
                raise UnicodeError(f"Unpickling a python object failed: {e!r}\nYou may need to pass the encoding= option to numpy.load") from e
        count = _math.prod(shape)
        out = np.empty(count, dtype=dtype)
        if dtype.itemsize:
            size = count * dtype.itemsize
            if format.isfileobj(fp):
                raw = fp.read(size)
                if len(raw) != size:
                    raise ValueError(f"Failed to read all data for array. Expected {shape} = {count} elements, could only read {len(raw) // dtype.itemsize} elements. "
                                     "(file seems not fully written?)")
            else:
                step = _b.max(1, format.BUFFER_SIZE // _b.min(format.BUFFER_SIZE, dtype.itemsize)) * dtype.itemsize
                raw = b"".join(format._read_bytes(fp, _b.min(step, size - at), "array data") for at in range(0, size, step))
            _wide.put_bytes(out, raw)
        return out.reshape(shape[::-1]).transpose() if turned else out.reshape(shape)

    def open_memmap(filename, mode="r+", dtype=None, shape=None, fortran_order=False, version=None, *, max_header_size=_MAX_HEADER_SIZE):
        """A .npy file as an array that lives in the file."""
        if format.isfileobj(filename):
            raise ValueError("Filename must be a string or a path-like object.  Memmap cannot use existing file handles.")
        path = _os.fspath(filename)
        held = "Array can't be memory-mapped: Python objects in dtype."
        if "w" in mode:
            format._check_version(version)
            dtype = np.dtype(dtype)
            if dtype.hasobject:
                raise ValueError(held)
            with _b.open(path, mode + "b") as fp:
                format._write_array_header(fp, {"descr": format.dtype_to_descr(dtype), "fortran_order": fortran_order, "shape": shape}, version)
                offset = fp.tell()
        else:
            with _b.open(path, "rb") as fp:
                version = format.read_magic(fp)
                format._check_version(version)
                shape, fortran_order, dtype = format._read_array_header(fp, version, max_header_size)
                if dtype.hasobject:
                    raise ValueError(held)
                offset = fp.tell()
        return np.memmap(path, dtype=dtype, shape=shape, order="F" if fortran_order else "C", mode="r+" if mode == "w+" else mode, offset=offset)

    def _read_bytes(fp, size, error_template="ran out of data"):
        """So many bytes of a file, which may give them little by little."""
        data = b""
        while len(data) < size:
            try:
                part = fp.read(size - len(data))
            except BlockingIOError:
                continue
            if not part:
                raise ValueError(f"EOF: reading {error_template}, expected {size} bytes got {len(data)}")
            data += part
        return data

    def isfileobj(f):
        """Whether f is a file of the system's."""
        if not isinstance(f, (_io.FileIO, _io.BufferedReader, _io.BufferedWriter)):
            return False
        try:
            f.fileno()
        except OSError:
            return False
        return True


for _name, _value in list(vars(format).items()):
    if callable(_value) and not isinstance(_value, type):
        setattr(format, _name, staticmethod(_value))


# ---------------------------------------------------------------- load and save

class _Names:
    """The arrays of an archive as attributes."""

    def __init__(self, archive):
        self._archive = _weakref.proxy(archive)

    def __getattribute__(self, key):
        try:
            return object.__getattribute__(self, "_archive")[key]
        except KeyError:
            raise AttributeError(key) from None

    def __dir__(self):
        return list(object.__getattribute__(self, "_archive").keys())


def _archive_at(file, *args, **kwargs):
    import zipfile
    return zipfile.ZipFile(file if hasattr(file, "read") or hasattr(file, "write") else _os.fspath(file), *args, allowZip64=True, **kwargs)


class NpzFile(_abc.Mapping):
    """The arrays in a .npz file, each read when it is asked for."""
    zip = fid = None
    _MAX_REPR_ARRAY_COUNT = 5

    def __init__(self, fid, own_fid=False, allow_pickle=False, pickle_kwargs=None, *, max_header_size=format._MAX_HEADER_SIZE):
        archive = _archive_at(fid)
        names = archive.namelist()
        self.files = [n.removesuffix(".npy") for n in names]
        self._files = {**dict(zip(self.files, names)), **dict(zip(names, names))}
        self.allow_pickle, self.max_header_size, self.pickle_kwargs = allow_pickle, max_header_size, pickle_kwargs
        self.zip, self.f = archive, _Names(self)
        if own_fid:
            self.fid = fid

    def __enter__(self):
        return self

    def __exit__(self, *exc_info):
        self.close()

    def close(self):
        """Closes the file."""
        for name in ("zip", "fid"):
            if getattr(self, name) is not None:
                getattr(self, name).close()
                setattr(self, name, None)
        self.f = None

    def __del__(self):
        self.close()

    def __iter__(self):
        return iter(self.files)

    def __len__(self):
        return len(self.files)

    def __contains__(self, key):
        return key in self._files

    def __getitem__(self, key):
        try:
            name = self._files[key]
        except KeyError:
            raise KeyError(f"{key} is not a file in the archive") from None
        with self.zip.open(name) as member:
            start = member.read(len(format.MAGIC_PREFIX))
            member.seek(0)
            if start != format.MAGIC_PREFIX:
                return member.read()
            return format.read_array(member, allow_pickle=self.allow_pickle, pickle_kwargs=self.pickle_kwargs, max_header_size=self.max_header_size)

    def __repr__(self):
        name = self.fid if isinstance(self.fid, str) else getattr(self.fid, "name", "object")
        shown = ", ".join(self.files[:self._MAX_REPR_ARRAY_COUNT]) + ("..." if len(self.files) > self._MAX_REPR_ARRAY_COUNT else "")
        return f"NpzFile {name!r} with keys: {shown}"


def load(file, mmap_mode=None, allow_pickle=False, fix_imports=True, encoding="ASCII", *, max_header_size=format._MAX_HEADER_SIZE):
    """What np.save, np.savez or pickle wrote to a file."""
    if encoding not in ("ASCII", "latin1", "bytes"):
        raise ValueError("encoding must be 'ASCII', 'latin1', or 'bytes'")
    options = {"encoding": encoding, "fix_imports": fix_imports}
    with _contextlib.ExitStack() as stack:
        own = not hasattr(file, "read")
        fid = stack.enter_context(_b.open(_os.fspath(file), "rb")) if own else file
        start = fid.read(len(format.MAGIC_PREFIX))
        if not start:
            raise EOFError("No data left in file")
        fid.seek(-len(start), 1)
        if start.startswith((b"PK\x03\x04", b"PK\x05\x06")):
            stack.pop_all()
            return NpzFile(fid, own_fid=own, allow_pickle=allow_pickle, pickle_kwargs=options, max_header_size=max_header_size)
        if start == format.MAGIC_PREFIX:
            if mmap_mode:
                return format.open_memmap(file, mode=mmap_mode, max_header_size=2 ** 64 if allow_pickle else max_header_size)
            return format.read_array(fid, allow_pickle=allow_pickle, pickle_kwargs=options, max_header_size=max_header_size)
        if not allow_pickle:
            raise ValueError("This file contains pickled (object) data. If you trust the file you can load it unsafely using the `allow_pickle=` keyword argument or "
                             "`pickle.load()`.")
        try:
            return _pickle.load(fid, **options)
        except Exception as e:
            raise _pickle.UnpicklingError(f"Failed to interpret file {file!r} as a pickle") from e


def save(file, arr, allow_pickle=True):
    """Writes an array to a .npy file."""
    if hasattr(file, "write"):
        opened = _contextlib.nullcontext(file)
    else:
        path = _os.fspath(file)
        opened = _b.open(path if path.endswith(".npy") else path + ".npy", "wb")
    with opened as fid:
        format.write_array(fid, np.asanyarray(arr), allow_pickle=allow_pickle)


def _savez(file, args, kwds, compressed, allow_pickle):
    import zipfile
    if not hasattr(file, "write"):
        file = _os.fspath(file)
        file = file if file.endswith(".npz") else file + ".npz"
    for i, value in enumerate(args):
        if f"arr_{i}" in kwds:
            raise ValueError(f"Cannot use un-named variables and keyword arr_{i}")
        kwds[f"arr_{i}"] = value
    with _archive_at(file, mode="w", compression=zipfile.ZIP_DEFLATED if compressed else zipfile.ZIP_STORED) as archive:
        for name, value in kwds.items():
            value = np.asanyarray(value)
            with archive.open(name + ".npy", "w", force_zip64=True) as member:
                format.write_array(member, value, allow_pickle=allow_pickle)


def savez(file, *args, allow_pickle=True, **kwds):
    """Writes several arrays to a .npz file."""
    _savez(file, args, kwds, False, allow_pickle)


def savez_compressed(file, *args, allow_pickle=True, **kwds):
    """Writes several arrays to a compressed .npz file."""
    _savez(file, args, kwds, True, allow_pickle)


# ---------------------------------------------------------------- loadtxt

class _Table:
    """The rows of a text as lists of fields. `delimiter` None: white space; `quote`: what may stand around a field."""

    def __init__(self, source, delimiter, comment, quote, lines):
        self.source, self.delimiter, self.comment, self.quote = source, delimiter, comment, quote
        self.lines = lines                          # whether the source gives line by line, which then have no other ends of line in them
        self.text, self.at, self.ended = "", 0, False

    def _more(self):
        """Reads on; False at the end."""
        if self.ended:
            return False
        part = self.source()
        if part is None:
            self.ended = True
            return False
        self.text, self.at = self.text[self.at:] + part, 0
        return True

    def _peek(self):
        while self.at >= len(self.text):
            if not self._more():
                return ""
        return self.text[self.at]

    def row(self):
        """The fields of the next line, with whether each was quoted; None at the end of the text."""
        if not self._peek():
            return None
        fields = []
        while True:
            if self.delimiter is None:
                while (c := self._peek()) and c.isspace() and c not in "\r\n":
                    self.at += 1
            field, quoted, done = self._field()
            fields.append((field, quoted))
            if done:
                break
        if self.delimiter is None and fields[-1] == ("", False):
            fields.pop()
        return [] if fields == [("", False)] else fields

    def _field(self):
        """(the field, whether it was quoted, whether the line ends with it)."""
        out, quoted = [], False
        if self.quote is not None and self._peek() == self.quote:
            quoted = True
            self.at += 1
            while c := self._peek():
                self.at += 1
                if c == self.quote:
                    if self._peek() != self.quote:
                        break
                    self.at += 1
                out.append(c)
        while True:
            c = self._peek()
            if not c:
                return "".join(out), quoted, True
            if c in "\r\n":
                self.at += 1
                if c == "\r" and self.at < len(self.text) and self.text[self.at] == "\n":
                    self.at += 1
                elif c == "\r" and not self.lines and self._peek() == "\n":
                    self.at += 1
                if self.lines and self.at < len(self.text):
                    raise ValueError("Found an unquoted embedded newline within a single line of input.  This is currently not supported.")
                return "".join(out), quoted, True
            self.at += 1
            if c == self.delimiter or self.delimiter is None and c.isspace():
                return "".join(out), quoted, False
            if c == self.comment:
                while (c := self._peek()) and c not in "\r\n":
                    self.at += 1
                if c:
                    self.at += 1
                    if c == "\r" and self._peek() == "\n" and (not self.lines or self.at < len(self.text)):
                        self.at += 1
                return "".join(out), quoted, True
            out.append(c)


def _flat_kinds(d):
    """The dtypes of the columns that one row of dtype d is made of."""
    if d.subdtype:
        return _flat_kinds(d.subdtype[0]) * _math.prod(d.subdtype[1])
    if d.names is not None:
        return [k for n in d.names for k in _flat_kinds(d.fields[n][0])]
    return [d]


def _folded(values, d):
    """The values of the columns of one row, taken from an iterator, as an element of dtype d."""
    if d.subdtype:
        base, shape = d.subdtype
        flat = [_folded(values, base) for _ in range(_math.prod(shape))]
        for n in shape[:0:-1]:
            flat = [flat[i:i + n] for i in range(0, len(flat), n)]
        return flat
    if d.names is not None:
        return tuple(_folded(values, d.fields[n][0]) for n in d.names)
    return next(values)


_FLOAT_TEXT = _re.compile(r"[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?|inf|infinity|nan)", _re.IGNORECASE)


def _reads(d, unit, as_bytes):
    """The function that makes the value of a column of dtype d from the text of a field."""
    def number(text):
        text = text.strip()
        if not _FLOAT_TEXT.fullmatch(text):
            raise ValueError
        return float(text)

    def whole(text):
        text = text.strip()
        if not _re.fullmatch(r"[+-]?\d+", text):
            raise ValueError
        value = int(text)
        low, high = np.iinfo(d).min, np.iinfo(d).max
        if not low <= value <= high:
            raise ValueError
        return value

    def pair(text):
        text = text.strip()
        if text.startswith("(") != text.endswith(")"):
            raise ValueError
        text = text[1:-1].strip() if text.startswith("(") else text
        first = _FLOAT_TEXT.match(text)
        if first is None:
            raise ValueError
        rest = text[first.end():]
        if not rest:
            return complex(float(first.group()), 0.0)
        if rest == unit:
            return complex(0.0, float(first.group()))
        second = _FLOAT_TEXT.fullmatch(rest[1:-1] if rest[:2] == "+-" else rest[:-1]) if rest[0] in "+-" and rest[-1] == unit else None
        if second is None:
            raise ValueError
        return complex(float(first.group()), float(second.group()))

    def truth(text):
        text = text.strip()
        if not _re.fullmatch(r"[+-]?\d+", text):
            raise ValueError
        return int(text) != 0

    def narrow(text):
        return text.encode("latin1")
    plain = {"f": number, "i": whole, "u": whole, "c": pair, "b": truth, "U": str, "S": narrow}.get(d.kind)
    if plain is None:
        return (lambda text: text.encode("latin1")) if as_bytes else str
    return plain


_USE_COLUMNS = "use `usecols` to select a subset and avoid this error"
_EMPTY_LINE = ("Input line {line} contained no data and will not be counted towards `max_rows={rows}`.  This differs from the behaviour in NumPy <=1.22 which counted lines "
               "rather than rows.  If desired, the previous behaviour can be achieved by using `itertools.islice`.\nPlease see the 1.23 release notes for an example on how to "
               "do this.  If you wish to ignore this warning, use `warnings.filterwarnings`.  This warning is expected to be removed in the future and is given only once per "
               "`loadtxt` call.")


def _converters_of(converters, count, usecols):
    """The converter of each column, None for a column without one."""
    if converters is None:
        return [None] * count
    if callable(converters):
        return [converters] * count
    if not isinstance(converters, dict):
        raise TypeError("converters must be a dictionary mapping columns to converter functions or a single callable.")
    out = [None] * count
    for key, function in converters.items():
        try:
            column = _operator.index(key)
        except TypeError:
            raise TypeError(f"keys of the converters dictionary must be integers; got {key!r}") from None
        if usecols is not None:
            column = next((i for i, c in enumerate(usecols) if c == column), None)
            if column is None:
                continue
        else:
            if not -count <= column < count:
                raise ValueError(f"converter specified for column {key}, which is invalid for the number of fields {count}")
            column %= count
        if not callable(function):
            raise TypeError(f"values of the converters dictionary must be callable, but the value for key {key!r} is not")
        out[column] = function
    return out


def _is_symbol(text, name):
    """Checks that a control character is one, and may be used."""
    if text is not None and (not isinstance(text, str) or len(text) != 1):
        raise TypeError(f"Text reading control character must be a single unicode character or None; but got: {text!r}")
    if text in ("\n", "\r") and text:
        raise TypeError(f"loadtxt() control character {name!r} cannot be a newline (`\\r` or `\\n`).")


def _read_rows(table, d, usecols, skiplines, max_rows, converters, unit, as_bytes, objects_as_bytes):
    """The rows of a table as Python values, and how many columns there are."""
    flat = _flat_kinds(d)
    whole = d.names is not None or d.subdtype is not None
    for _ in range(skiplines):
        if table.row() is None:
            break
    rows, columns, reads, convert, warned, line = [], None, None, None, False, skiplines
    while max_rows < 0 or len(rows) < max_rows:
        fields = table.row()
        if fields is None:
            break
        line += 1
        if not fields:
            if max_rows > 0 and not warned:
                _warnings.warn(_EMPTY_LINE.format(line=line, rows=max_rows), UserWarning, stacklevel=4)
                warned = True
            continue
        if columns is None:
            columns = len(usecols) if usecols is not None else len(fields)
            count = len(fields)
            if whole and columns != len(flat):
                raise ValueError(f"the dtype passed requires {len(flat)} columns but {columns} were found at row {len(rows) + 1}; {_USE_COLUMNS}"
                                 if usecols is None else f"length of usecols ({columns}) and number of fields in dtype ({len(flat)}) do not match.")
            kinds = flat if whole else [d] * columns
            reads = [_reads(k, unit, objects_as_bytes) for k in kinds]
            convert = _converters_of(converters, columns, usecols)
        if usecols is None and len(fields) != columns:
            raise ValueError(f"the number of columns changed from {columns} to {len(fields)} at row {len(rows) + 1}; {_USE_COLUMNS}")
        out = []
        for i in range(columns):
            at = i if usecols is None else usecols[i]
            if not -len(fields) <= at < len(fields):
                raise ValueError(f"invalid column index {at} at row {len(rows) + 1} with {len(fields)} columns")
            text = fields[at][0]
            function = convert[i]
            if function is not None:
                value = function(text.encode("latin1") if as_bytes else text)
                out.append(value)
                continue
            try:
                out.append(reads[i](text))
            except (ValueError, OverflowError) as e:
                raise ValueError(f"could not convert string {text!r} to {kinds[i]} at row {len(rows)}, column {at % len(fields) + 1}.") from (e if e.args else None)
        rows.append(out)
    return rows, columns, whole


def _squeezed(a, ndmin):
    """A table with as few dimensions as ndmin lets it have."""
    if a.ndim > ndmin:
        a = np.squeeze(a)
    if a.ndim < ndmin:
        a = np.atleast_1d(a) if ndmin == 1 else np.atleast_2d(a).T
    return a


def _check_ndmin(ndmin):
    if ndmin not in (0, 1, 2):
        raise ValueError(f"Illegal value of ndmin keyword: {ndmin}")


def _not_negative(value, name="argument"):
    try:
        value = _operator.index(value)
    except TypeError:
        raise TypeError(f"{name} must be an integer") from None
    if value < 0:
        raise ValueError(f"{name} must be nonnegative")
    return value


def _without_comments(lines, comments, encoding):
    """Lines cut at the first of several comment marks."""
    for line in lines:
        if isinstance(line, bytes):
            line = line.decode(encoding)
        for mark in comments:
            line = line.split(mark, 1)[0]
        yield line


def _texts_from(source, encoding, whole):
    """The function that gives the next piece of a text: of a file, or of an iterator of lines."""
    def piece():
        if whole:
            part = source.read(2 ** 16)
            if not part:
                return None
            if not isinstance(part, str):
                raise TypeError(f"non-string returned while reading data") if not isinstance(part, bytes) else None
            return part if isinstance(part, str) else part.decode(encoding)
        try:
            line = next(source)
        except StopIteration:
            return None
        if isinstance(line, bytes):
            line = line.decode(encoding)
        if not isinstance(line, str):
            raise TypeError("non-string returned while reading data")
        return line + ("" if line[-1:] in ("\n", "\r") else "\n")
    return piece


def loadtxt(fname, dtype=float, comments="#", delimiter=None, converters=None, skiprows=0, usecols=None, unpack=False, ndmin=0, encoding=None, max_rows=None, *,
            quotechar=None, like=None):
    """The table in a text file."""
    d = np.dtype(float if dtype is None else dtype)
    as_bytes = encoding == "bytes"
    encoding = None if as_bytes else encoding
    if comments is not None:
        comments = [c.decode("latin1") if isinstance(c, bytes) else c for c in ([comments] if isinstance(comments, (str, bytes)) else comments)]
    delimiter = delimiter.decode("latin1") if isinstance(delimiter, bytes) else delimiter
    if usecols is not None:
        usecols = list(usecols) if np.iterable(usecols) and not isinstance(usecols, str) else [usecols]
        for i, column in enumerate(usecols):
            try:
                usecols[i] = _operator.index(column)
            except TypeError:
                raise TypeError(f"usecols must be an int or a sequence of ints but it contains at least one element of type '{type(column).__name__}'") from None
    _check_ndmin(ndmin)
    comment = None
    if comments is not None:
        if "" in comments:
            raise ValueError("comments cannot be an empty string. Use comments=None to disable comments.")
        if len(comments) == 1 and isinstance(comments[0], str) and len(comments[0]) == 1:
            [comment], comments = comments, None
        elif len(comments) > 1 and delimiter in comments:
            raise TypeError(f"Comment characters '{tuple(comments)}' cannot include the delimiter '{delimiter}'")
    if comments and quotechar is not None:
        raise ValueError("when multiple comments or a multi-character comment is given, quotes are not supported.  In this case quotechar must be set to None.")
    skiprows = _not_negative(skiprows)
    rows_wanted = -1 if max_rows is None else _not_negative(max_rows)
    for text, name in ((delimiter, "delimiter"), (comment, "comment"), (quotechar, "quotechar")):
        _is_symbol(text, name)
    given = [c for c in (delimiter, comment, quotechar) if c is not None]
    if len(set(given)) != len(given) or delimiter is None and _b.any(c is not None and c.isspace() for c in (comment, quotechar)):
        raise TypeError("The values for control characters 'delimiter', 'quotechar', and 'comment' are incompatible" if len(set(given)) != len(given) else
                        "The values for control characters 'delimiter', 'quotechar', and 'comment' are incompatible (white space)")
    closing, whole = _contextlib.nullcontext(), False
    try:
        path = _os.fspath(fname) if isinstance(fname, _os.PathLike) else fname
        if isinstance(path, str):
            source = open_text(path, "rt", encoding=encoding)
            encoding = encoding or getattr(source, "encoding", "latin1")
            closing, whole = _contextlib.closing(source), True
        else:
            encoding = encoding or getattr(fname, "encoding", None) or "latin1"
            source = iter(fname)
    except TypeError as e:
        raise ValueError(f"fname must be a string, filehandle, list of strings,\nor generator. Got {type(fname)} instead.") from e
    with closing:
        if comments:
            source, whole = _without_comments(iter(source), comments, encoding), False
        loose = d.kind in "SUmM" and (not d.itemsize or d.kind in "mM" and d._info.unit[0] is None)         # the size, or the unit, is found from the texts
        table = _Table(_texts_from(source, encoding, whole), delimiter, comment, quotechar, not whole)
        rows, columns, records = _read_rows(table, np.dtype(object) if loose else d, usecols, skiprows, rows_wanted, converters, "j", as_bytes, d.kind == "S" and loose)
    if records:
        out = _wide.made_from([_folded(iter(row), d) for row in rows], d) if rows else np.empty((0, *d.shape), dtype=d.base if d.subdtype else d)
    elif not rows:
        out = np.empty((0, len(usecols) if usecols is not None else 1), dtype=d)
    else:
        kind = np.dtype(object) if loose else d
        out = _wide.packed([v for row in rows for v in row], (len(rows), columns), kind)
        out = out.astype(d) if loose else out
    out = _squeezed(out, ndmin)
    if out.shape and out.shape[0] == 0:
        _warnings.warn(f'loadtxt: input contained no data: "{fname}"', UserWarning, stacklevel=3)
    if not unpack:
        return out
    return out.T if out.dtype.names is None else [out[n] for n in out.dtype.names]


def fromstring(string, dtype=float, count=-1, *, sep, like=None):
    """An array of the numbers written in a text with something between them."""
    d = np.dtype(dtype)
    if sep == "":
        raise ValueError("The binary mode of fromstring is removed, use frombuffer instead")
    if d.hasobject:
        raise ValueError("Cannot create an object array from a string")
    text = string.decode("latin1") if isinstance(string, (bytes, bytearray)) else string
    return _more.numbers_in(text, d, count, sep)[0]


# ---------------------------------------------------------------- genfromtxt and what it is made of (numpy.lib._iotools)

class ConverterError(Exception):
    """A text that no converter takes."""


class ConverterLockError(ConverterError):
    """A converter that may not be changed for another."""


class ConversionWarning(UserWarning):
    """Lines that could not be read."""


def _decoded(line, encoding=None):
    return line.decode(encoding or "latin1") if type(line) is bytes else line


def _is_string_like(obj):
    """Whether obj acts like text."""
    try:
        obj + ""
    except (TypeError, ValueError):
        return False
    return True


def _is_bytes_like(obj):
    """Whether obj acts like bytes."""
    try:
        obj + b""
    except (TypeError, ValueError):
        return False
    return True


def has_nested_fields(ndtype):
    """Whether a field of a record is a record itself."""
    return _b.any(ndtype[name].names is not None for name in ndtype.names or ())


def flatten_dtype(ndtype, flatten_base=False):
    """The dtypes of the fields of a record, those of records in it included; `flatten_base`: one for each element of a field's array."""
    if ndtype.names is None:
        return [ndtype.base] * (int(np.prod(ndtype.shape)) if flatten_base else 1)
    return [d for name in ndtype.names for d in flatten_dtype(ndtype.fields[name][0], flatten_base)]


class LineSplitter:
    """Cuts a line into fields: at a delimiter, or after so many characters."""

    def __init__(self, delimiter=None, comments="#", autostrip=True, encoding=None):
        delimiter, self.comments = _decoded(delimiter), _decoded(comments)
        split = self._delimited_splitter
        if delimiter is None or isinstance(delimiter, str):
            delimiter = delimiter or None
        elif hasattr(delimiter, "__iter__"):
            split = self._variablewidth_splitter
            ends = list(_itertools.accumulate(delimiter, initial=0))
            delimiter = [slice(i, j) for i, j in zip(ends, ends[1:])]
        elif int(delimiter):
            split, delimiter = self._fixedwidth_splitter, int(delimiter)
        else:
            delimiter = None
        self.delimiter, self.encoding = delimiter, encoding
        self._handyman = self.autostrip(split) if autostrip else split

    def autostrip(self, method):
        """The same splitter, with the white space around fields taken off."""
        return lambda line: [field.strip() for field in method(line)]

    def _uncommented(self, line):
        return line if self.comments is None else line.split(self.comments)[0]

    def _delimited_splitter(self, line):
        line = self._uncommented(line).strip(" \r\n")
        return line.split(self.delimiter) if line else []

    def _fixedwidth_splitter(self, line):
        line = self._uncommented(line).strip("\r\n")
        return [line[i:i + self.delimiter] for i in range(0, len(line), self.delimiter)]

    def _variablewidth_splitter(self, line):
        line = self._uncommented(line)
        return [line[s] for s in self.delimiter] if line else []

    def __call__(self, line):
        return self._handyman(_decoded(line, self.encoding))


class NameValidator:
    """Makes names that fields can have."""
    defaultexcludelist = "return", "file", "print"
    defaultdeletechars = frozenset(r"""~!@#$%^&*()-=+~\|]}[{';: /?.>,<""")

    def __init__(self, excludelist=None, deletechars=None, case_sensitive=None, replace_space="_"):
        self.excludelist = [] if excludelist is None else excludelist
        self.excludelist.extend(self.defaultexcludelist)
        self.deletechars = set(self.defaultdeletechars if deletechars is None else deletechars) | {'"'}
        if case_sensitive is None or case_sensitive is True:
            self.case_converter = lambda x: x
        elif case_sensitive is False or case_sensitive.startswith("u"):
            self.case_converter = str.upper
        elif case_sensitive.startswith("l"):
            self.case_converter = str.lower
        else:
            raise ValueError(f"unrecognized case_sensitive value {case_sensitive}.")
        self.replace_space = replace_space

    def validate(self, names, defaultfmt="f%i", nbfields=None):
        """The names, put right: no two the same, and one for each of nbfields."""
        if names is None:
            if nbfields is None:
                return None
            names = []
        names = [names] if isinstance(names, str) else list(names)
        if nbfields is not None:
            names = (names + [""] * (nbfields - len(names)))[:nbfields]
        out, seen, empty = [], {}, 0
        for name in names:
            name = self.case_converter(name).strip()
            name = name.replace(" ", self.replace_space) if self.replace_space else name
            name = "".join(c for c in name if c not in self.deletechars)
            if not name:
                name = defaultfmt % empty
                while name in names:
                    empty += 1
                    name = defaultfmt % empty
                empty += 1
            elif name in self.excludelist:
                name += "_"
            times = seen.get(name, 0)
            out.append(f"{name}_{times}" if times else name)
            seen[name] = times + 1
        return tuple(out)

    __call__ = validate


def str2bool(value):
    """The truth that "true" or "false" says."""
    try:
        return {"TRUE": True, "FALSE": False}[value.upper()]
    except KeyError:
        raise ValueError("Invalid boolean") from None


def _as_text(x):
    return x.decode("latin1") if isinstance(x, bytes) else str(x)


def _as_bytes(x):
    return x if isinstance(x, bytes) else str(x).encode("latin1")


class StringConverter:
    """Makes values of one kind from text, and goes over to a wider kind when a text does not fit."""
    _mapper = [(np.bool_, str2bool, False), (np.int_, int, -1), (np.float64, float, np.nan), (np.complex128, complex, np.nan + 0j), (np.longdouble, np.longdouble, np.nan),
               (np.integer, int, -1), (np.floating, float, np.nan), (np.complexfloating, complex, np.nan + 0j), (np.str_, _as_text, "???"), (np.bytes_, _as_bytes, "???")]

    @classmethod
    def _getdtype(cls, val):
        return np.array(val).dtype

    @classmethod
    def _getsubdtype(cls, val):
        return np.array(val).dtype.type

    @classmethod
    def _dtypeortype(cls, dtype):
        return dtype if dtype.type == np.datetime64 else dtype.type

    @classmethod
    def upgrade_mapper(cls, func, default=None):
        """Adds converters to the ones a StringConverter goes through."""
        if callable(func):
            cls._mapper.insert(-1, (cls._getsubdtype(default), func, default))
        elif hasattr(func, "__iter__"):
            if isinstance(func[0], (tuple, list)):
                for entry in func:
                    cls._mapper.insert(-1, entry)
                return
            defaults = [None] * len(func) if default is None else list(default) + [None] * (len(func) - len(default))
            for f, d in zip(func, defaults):
                cls._mapper.insert(-1, (cls._getsubdtype(d), f, d))

    @classmethod
    def _find_map_entry(cls, dtype):
        for fits in (lambda kind: dtype.type == kind, lambda kind: np.issubdtype(dtype.type, kind)):
            for i, entry in enumerate(cls._mapper):
                if fits(entry[0]):
                    return i, entry
        raise LookupError

    def __init__(self, dtype_or_func=None, default=None, missing_values=None, locked=False):
        self._locked = bool(locked)
        if dtype_or_func is None:
            self.func, self._status, self.default, dtype = str2bool, 0, default or False, np.dtype("bool")
        else:
            try:
                self.func, dtype = None, np.dtype(dtype_or_func)
            except TypeError:
                if not callable(dtype_or_func):
                    raise TypeError("The input argument `dtype` is neither a function nor a dtype (got '%s' instead)" % type(dtype_or_func)) from None
                self.func = dtype_or_func
                if default is None:
                    try:
                        default = self.func("0")
                    except ValueError:
                        default = None
                dtype = self._getdtype(default)
            try:
                self._status, (_, func, usual) = self._find_map_entry(dtype)
                self.default = usual if default is None else default
            except LookupError:
                self._status, func, self.default = 0, self._mapper[-1][1], default
            self.func = func if self.func is None else self.func
            if self.func == self._mapper[1][1]:
                self.func = np.uint64 if issubclass(dtype.type, np.uint64) else np.int64 if issubclass(dtype.type, np.int64) else lambda x: int(float(x))
        if missing_values is None:
            self.missing_values = {""}
        else:
            self.missing_values = {*(missing_values.split(",") if isinstance(missing_values, str) else missing_values), ""}
        self._callingfunction = self._strict_call
        self.type, self._checked, self._initial_default = self._dtypeortype(dtype), False, default

    def _loose_call(self, value):
        try:
            return self.func(value)
        except ValueError:
            return self.default

    def _strict_call(self, value):
        try:
            made = self.func(value)
            if self.func is int:
                try:
                    np.array(value, dtype=self.type)
                except OverflowError:
                    raise ValueError from None
            return made
        except ValueError:
            if value.strip() in self.missing_values:
                if not self._status:
                    self._checked = False
                return self.default
            raise ValueError(f"Cannot convert string '{value}'") from None

    def __call__(self, value):
        return self._callingfunction(value)

    def _do_upgrade(self):
        if self._locked:
            raise ConverterLockError("Converter is locked and cannot be upgraded")
        last = len(self._mapper)
        if self._status == last:
            raise ConverterError("Could not find a valid conversion function")
        if self._status < last - 1:
            self._status += 1
        self.type, self.func, usual = self._mapper[self._status]
        self.default = usual if self._initial_default is None else self._initial_default

    def upgrade(self, value):
        """The value of a text, after going over to a kind that takes it if need be."""
        self._checked = True
        while True:
            try:
                return self._strict_call(value)
            except ValueError:
                self._do_upgrade()

    def iterupgrade(self, value):
        """Goes over to a kind that takes all of some texts."""
        self._checked = True
        texts = value if hasattr(value, "__iter__") else (value,)
        while True:
            try:
                for text in texts:
                    self._strict_call(text)
                return
            except ValueError:
                self._do_upgrade()

    def update(self, func, default=None, testing_value=None, missing_values="", locked=False):
        """Takes another function."""
        self.func, self._locked = func, locked
        if default is not None:
            self.default = default
            self.type = self._dtypeortype(self._getdtype(default))
        else:
            try:
                sample = func(testing_value or "1")
            except (TypeError, ValueError):
                sample = None
            self.type = self._dtypeortype(self._getdtype(sample))
        if missing_values is None:
            self.missing_values = set()
            return
        missing_values = missing_values if np.iterable(missing_values) else [missing_values]
        if not _b.all(isinstance(v, str) for v in missing_values):
            raise TypeError("missing_values must be strings or unicode")
        self.missing_values.update(missing_values)


def easy_dtype(ndtype, names=None, defaultfmt="f%i", **validationargs):
    """A dtype, or a list of them, as a record dtype with these names."""
    try:
        ndtype = np.dtype(ndtype)
    except TypeError:
        count = len(ndtype)
        names = [""] * count if names is None else names.split(",") if isinstance(names, str) else names
        names = NameValidator(**validationargs)(names, nbfields=count, defaultfmt=defaultfmt)
        return np.dtype({"formats": ndtype, "names": names})
    if names is not None:
        validate = NameValidator(**validationargs)
        names = names.split(",") if isinstance(names, str) else names
        if ndtype.names is None:
            formats = tuple([ndtype.type] * len(names))
            names = validate(names, defaultfmt=defaultfmt)
            return np.dtype(list(zip(names, formats)))
        ndtype.names = validate(names, nbfields=len(ndtype.names), defaultfmt=defaultfmt)
    elif ndtype.names is not None:
        validate = NameValidator(**validationargs)
        usual = tuple(f"f{i}" for i in range(len(ndtype.names)))
        if ndtype.names == usual and defaultfmt != "f%i":
            ndtype.names = validate([""] * len(ndtype.names), defaultfmt=defaultfmt)
        else:
            ndtype.names = validate(ndtype.names, defaultfmt=defaultfmt)
    return ndtype


def fromregex(file, regexp, dtype, encoding=None):
    """Records of the groups that a regular expression finds in a file."""
    own = not hasattr(file, "read")
    if own:
        file = open_text(_os.fspath(file), "rt", encoding=encoding)
    try:
        d = np.dtype(dtype)
        if d.names is None:
            raise TypeError("dtype must be a structured datatype.")
        content = file.read()
        if isinstance(content, bytes) and isinstance(regexp, str):
            regexp = regexp.encode("latin1")
        found = (regexp if hasattr(regexp, "match") else _re.compile(regexp)).findall(content)
        if found and not isinstance(found[0], tuple):           # one group: each is a record of one field
            return np.array(found, dtype=d[d.names[0]]).view(d)
        return np.array(found, dtype=d)
    finally:
        if own:
            file.close()


def _per_column(given, count, names, usecols, put):
    """Calls put(column, value) for what a dict says of columns by name or number."""
    for key, value in given.items():
        if _is_string_like(key):
            if key not in (names or ()):
                continue
            key = names.index(key)
        if usecols and key in usecols:
            key = usecols.index(key)
        put(key, value)


def _missing_texts(given, count, names, usecols):
    """The texts that stand for missing values in each column."""
    out = [[""] for _ in range(count)]
    given = given.decode("latin1") if isinstance(given, bytes) else given
    if isinstance(given, dict):
        def put(key, value):
            texts = [str(v) for v in value] if isinstance(value, (list, tuple)) else [str(value)]
            for entry in out if key is None else [out[key]]:
                entry.extend(texts)
        _per_column(given, count, names, usecols, put)
    elif isinstance(given, (list, tuple)):
        for value, entry in zip(given, out):
            if str(value) not in entry:
                entry.append(str(value))
    else:
        for entry in out:
            entry.extend(given.split(",") if isinstance(given, str) else [str(given)])
    return out


def _fillings(given, count, names, usecols):
    """What missing values are filled with in each column."""
    out = [None] * count
    if isinstance(given, dict):
        _per_column(given, count, names, usecols, out.__setitem__)
    elif isinstance(given, (list, tuple)):
        out = (list(given) + out[len(given):])[:count]
    elif given is not None:
        out = [given] * count
    return out


def _first_fields(lines, skip, split, names, comments, encoding, fname):
    """(the first line with something on it, its fields)."""
    try:
        for _ in range(skip):
            next(lines)
        fields = None
        while not fields:
            line = _decoded(next(lines), encoding)
            if names is True and comments is not None and comments in line:
                line = "".join(line.split(comments)[1:])
            fields = split(line)
    except StopIteration:
        _warnings.warn(f'genfromtxt: Empty input file: "{fname}"', stacklevel=3)
        return "", []
    return line, fields


def genfromtxt(fname, dtype=float, comments="#", delimiter=None, skip_header=0, skip_footer=0, converters=None, missing_values=None, filling_values=None, usecols=None,
               names=None, excludelist=None, deletechars="".join(sorted(NameValidator.defaultdeletechars)), replace_space="_", autostrip=False, case_sensitive=True,
               defaultfmt="f%i", unpack=None, usemask=False, loose=True, invalid_raise=True, max_rows=None, encoding=None, *, ndmin=0, like=None):
    """The table in a text file some of whose values may be missing."""
    _check_ndmin(ndmin)
    if max_rows is not None:
        if skip_footer:
            raise ValueError("The keywords 'skip_footer' and 'max_rows' can not be specified at the same time.")
        if max_rows < 1:
            raise ValueError("'max_rows' must be at least 1.")
    own_converters = converters or {}
    if not isinstance(own_converters, dict):
        raise TypeError(f"The input argument 'converter' should be a valid dictionary (got '{type(own_converters)}' instead)")
    as_bytes = encoding == "bytes"
    encoding = None if as_bytes else encoding
    fname = _os.fspath(fname) if isinstance(fname, _os.PathLike) else fname
    if isinstance(fname, str):
        fid = open_text(fname, "rt", encoding=encoding)
        closing = _contextlib.closing(fid)
    else:
        fid, closing = fname, _contextlib.nullcontext(fname)
    try:
        lines = iter(fid)
    except TypeError as e:
        raise TypeError(f"fname must be a string, a filehandle, a sequence of strings,\nor an iterator of strings. Got {type(fname)} instead.") from e
    about_names = dict(excludelist=excludelist, deletechars=deletechars, case_sensitive=case_sensitive, replace_space=replace_space)
    with closing:
        split = LineSplitter(delimiter=delimiter, comments=comments, autostrip=autostrip, encoding=encoding)
        validate = NameValidator(**about_names)
        first_line, first = _first_fields(lines, skip_header, split, names, comments, encoding, fname)
        if names is True and comments is not None and first[0].strip() in comments:
            del first[0]
        if usecols is not None:
            usecols = [c.strip() for c in usecols.split(",")] if isinstance(usecols, str) else list(usecols) if np.iterable(usecols) else [usecols]
        count = len(usecols or first)
        if names is True:
            names, first_line = validate([str(v.strip()) for v in first]), ""
        elif _is_string_like(names):
            names = validate([n.strip() for n in names.split(",")])
        elif names:
            names = validate(names)
        if dtype is not None:
            dtype = easy_dtype(dtype, defaultfmt=defaultfmt, names=names, **about_names)
        names = None if names is None else list(names)
        if usecols:
            for i, column in enumerate(usecols):
                usecols[i] = names.index(column) if _is_string_like(column) else column + len(first) if column < 0 else column
            if dtype is not None and len(dtype) > count:
                fields = dtype.descr
                dtype = np.dtype([fields[c] for c in usecols])
                names = list(dtype.names)
            elif names is not None and len(names) > count:
                names = [names[c] for c in usecols]
        elif names is not None and dtype is not None:
            names = list(dtype.names)
        missing = _missing_texts(missing_values or (), count, names, usecols)
        filling = _fillings(filling_values, count, names, usecols)
        if dtype is None:
            kinds = [None] * count
        else:
            kinds = flatten_dtype(dtype, flatten_base=True)
            kinds = kinds if len(kinds) > 1 else [dtype] * count
        readers = [StringConverter(k, locked=dtype is not None, missing_values=m, default=f) for k, m, f in zip(kinds, missing, filling)]
        changed = []
        for key, function in own_converters.items():
            if _is_string_like(key):
                if key not in (names or ()):
                    continue
                key = at = names.index(key)
            elif usecols:
                if key not in usecols:
                    continue
                at = usecols.index(key)
            else:
                at = key
            if function is bytes:
                function = _as_bytes
            elif as_bytes:
                function = _functools.partial(lambda x, f: f(x if type(x) is bytes else x.encode("latin1")), f=function)
            readers[at].update(function, locked=True, testing_value=first[key] if first_line else None, default=filling[at], missing_values=missing[at])
            changed.append((at, function))
        own_converters.update(changed)
        rows, masks, invalid = [], [], []
        for i, line in enumerate(_itertools.chain([first_line], lines)):
            fields = split(line)
            if not fields:
                continue
            if usecols:
                if _b.any(not -len(fields) <= c < len(fields) for c in usecols):
                    invalid.append((i + skip_header + 1, len(fields)))
                    continue
                fields = [fields[c] for c in usecols]
            elif len(fields) != count:
                invalid.append((i + skip_header + 1, len(fields)))
                continue
            rows.append(tuple(fields))
            if usemask:
                masks.append(tuple(v.strip() in m for v, m in zip(fields, missing)))
            if len(rows) == max_rows:
                break
    if dtype is None:
        for i, reader in enumerate(readers):
            column = [row[i] for row in rows]
            try:
                reader.iterupgrade(column)
            except ConverterLockError:
                for j, text in enumerate(column):
                    try:
                        reader.upgrade(text)
                    except (ConverterError, ValueError):
                        raise ConverterError(f"Converter #{i} is locked and cannot be upgraded: (occurred line #{j + 1 + skip_header} for value '{text}')") from None
    if invalid:
        total = len(rows) + len(invalid) - skip_footer
        if skip_footer > 0:
            late = len([1 for line, _ in invalid if line > total + skip_header])
            invalid = invalid[:len(invalid) - late]
            skip_footer -= late
        if invalid:
            text = "\n".join(["Some errors were detected !"] + [f"    Line #{line} (got {n} columns instead of {count})" for line, n in invalid])
            if invalid_raise:
                raise ValueError(text)
            _warnings.warn(text, ConversionWarning, stacklevel=2)
    if skip_footer > 0:
        rows, masks = rows[:-skip_footer], masks[:-skip_footer]
    data = list(zip(*[[(r._loose_call if loose else r._strict_call)(row[i]) for row in rows] for i, r in enumerate(readers)]))
    out, mask = _as_table(data, masks, dtype, names, defaultfmt, readers, as_bytes, usemask, own_converters)
    named = out.dtype.names
    if usemask and named:                   # a missing value in a column of numbers is masked; of a field, by its name
        for name, reader in zip(named or (), readers):
            for value in [reader(text) for text in reader.missing_values if text != ""]:
                mask[name] |= out[name] == value
    if usemask:
        out = out.view(np.ma.MaskedArray)
        out._mask = mask
    out = _squeezed(out, ndmin)
    if unpack:
        if names is None:
            return out.T
        if len(names) == 1:
            return out[names[0]]
        return [out[name] for name in names]
    return out


def _as_table(data, masks, dtype, names, defaultfmt, readers, as_bytes, usemask, changed):
    """(the rows that genfromtxt read as an array, their mask). `changed`: the columns with a converter of the user's."""
    if dtype is None:
        return _with_found_kinds(data, masks, names, defaultfmt, readers, as_bytes, usemask)
    if names and dtype.names is not None:
        dtype.names = names
    flat = flatten_dtype(dtype, flatten_base=True)
    if len(flat) > 1:
        if _b.any(d.char == "O" for d in flat):
            if has_nested_fields(dtype):
                raise NotImplementedError("Nested fields involving objects are not supported...")
            out = np.array(data, dtype=dtype)
        else:
            out = np.array(data, dtype=[("", d) for d in flat]).view(dtype)
        if not usemask:
            return out, None
        return out, np.array(masks, dtype=np.dtype([("", bool) for _ in flat])).view(np.ma.make_mask_descr(dtype))
    if changed:                             # functions of the user's may give something else than the dtype
        kinds, same = [], True
        for i, reader in enumerate(readers):
            kind = reader.type if i in changed else dtype
            if i in changed:
                same = same and reader.type == dtype.type
                if np.issubdtype(kind, np.character):
                    kind = np.dtype((kind, _b.max((len(row[i]) for row in data), default=1)))
            kinds.append(kind)
        if not same:
            dtype = np.dtype([("", k) for k in kinds]) if len(kinds) > 1 else np.dtype(kinds[0])
    out = np.array(data, dtype)
    if not usemask:
        return out, None
    return out, np.array(masks, dtype=[(n, bool) for n in dtype.names] if dtype.names is not None else bool)


def _with_found_kinds(data, masks, names, defaultfmt, readers, as_bytes, usemask):
    """The same when the dtype of each column is what its texts look like."""
    kinds = [r.type for r in readers]
    texts = [i for i, k in enumerate(kinds) if k == np.str_]
    if as_bytes and texts:
        _warnings.warn("Reading unicode strings without specifying the encoding argument is deprecated. Set the encoding, use None for the system default.",
                       np.exceptions.VisibleDeprecationWarning, stacklevel=4)
        try:
            data = [tuple(v.encode("latin1") if i in texts else v for i, v in enumerate(row)) for row in data]
            kinds = [np.bytes_ if i in texts else k for i, k in enumerate(kinds)]
        except UnicodeEncodeError:
            pass
    sized = [np.dtype((k, _b.max((len(row[i]) for row in data), default=0))) if np.issubdtype(k, np.character) else k for i, k in enumerate(kinds)]
    if names is not None:
        fields, mask = list(zip(names, sized)), [(n, bool) for n in names]
    else:
        found = {k for k, r in zip(kinds, readers) if r._checked}
        if len(found) == 1:
            [fields], mask = found, bool
        else:
            fields = [(defaultfmt % i, d) for i, d in enumerate(sized)]
            mask = [(n, bool) for n, _ in fields]
    return np.array(data, dtype=fields), np.array(masks, dtype=mask) if usemask else None
