"""Bounded GGUF v3 source reads, preserving stored block rows and file extents.

Adapted from iamwavecut/ninfer-all tools/convert/sources/gguf.py and the
GGUFShards reader in tools/convert/deepseek_v41.py at 7c80f1553e41c207eff762073f74822accdc832b
(Apache-2.0; see LICENSE). Modified for Lightning-Infer: stream only the header,
validate shard identities and payload bounds, and expose external extents rather
than mapping or copying whole expert banks. This is source interpretation, not
an inference artifact or a declaration of runtime kernel support.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import prod
from pathlib import Path
import re
import struct
from types import MappingProxyType
from typing import BinaryIO


@dataclass(frozen=True, slots=True)
class BlockFormat:
    name: str
    elements: int
    nbytes: int


GGML_FORMATS = MappingProxyType({
    0: BlockFormat("F32", 1, 4),
    1: BlockFormat("F16", 1, 2),
    8: BlockFormat("Q8_0", 32, 34),
    10: BlockFormat("Q2_K", 256, 84),
    11: BlockFormat("Q3_K", 256, 110),
    12: BlockFormat("Q4_K", 256, 144),
    13: BlockFormat("Q5_K", 256, 176),
    14: BlockFormat("Q6_K", 256, 210),
    16: BlockFormat("IQ2_XXS", 256, 66),
    17: BlockFormat("IQ2_XS", 256, 74),
    18: BlockFormat("IQ3_XXS", 256, 98),
    19: BlockFormat("IQ1_S", 256, 50),
    20: BlockFormat("IQ4_NL", 32, 18),
    21: BlockFormat("IQ3_S", 256, 110),
    22: BlockFormat("IQ2_S", 256, 82),
    23: BlockFormat("IQ4_XS", 256, 136),
    26: BlockFormat("I32", 1, 4),
    27: BlockFormat("I64", 1, 8),
    29: BlockFormat("IQ1_M", 256, 56),
    30: BlockFormat("BF16", 1, 2),
    39: BlockFormat("MXFP4", 32, 17),
})
SCALAR_FORMATS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i",
                  6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
SPLIT_NAME = re.compile(r"(.*)-(\d{5})-of-(\d{5})\.gguf")
MAX_HEADER_BYTES = 64 * 1024 * 1024
MAX_READ_BYTES = 64 * 1024 * 1024


@dataclass(frozen=True, slots=True)
class FileExtent:
    path: Path
    offset: int
    nbytes: int

    def read(self, *, max_bytes: int = MAX_READ_BYTES) -> bytes:
        if self.nbytes > max_bytes:
            raise ValueError(f"{self.path}: bounded read of {self.nbytes} exceeds {max_bytes}")
        with self.path.open("rb") as source:
            source.seek(self.offset)
            result = source.read(self.nbytes)
        if len(result) != self.nbytes:
            raise ValueError(f"{self.path}: truncated GGUF payload")
        return result


@dataclass(frozen=True, slots=True)
class TensorInfo:
    name: str
    shape: tuple[int, ...]
    type_id: int
    offset: int

    @property
    def format(self) -> BlockFormat:
        try:
            return GGML_FORMATS[self.type_id]
        except KeyError:
            raise ValueError(f"{self.name}: unsupported GGML type {self.type_id}") from None

    @property
    def row_bytes(self) -> int:
        block = self.format
        if self.shape[-1] % block.elements:
            raise ValueError(f"{self.name}: row width {self.shape[-1]} is not whole blocks")
        return self.shape[-1] // block.elements * block.nbytes

    @property
    def nbytes(self) -> int:
        return prod(self.shape[:-1]) * self.row_bytes


class _Header:
    def __init__(self, source: BinaryIO) -> None:
        self.source = source

    def read(self, count: int) -> bytes:
        if count < 0 or self.source.tell() + count > MAX_HEADER_BYTES:
            raise ValueError("GGUF header exceeds the bounded header size")
        result = self.source.read(count)
        if len(result) != count:
            raise ValueError("truncated GGUF header")
        return result

    def unpack(self, format: str):
        return struct.unpack("<" + format, self.read(struct.calcsize("<" + format)))

    def string(self) -> str:
        length, = self.unpack("Q")
        return self.read(length).decode("utf-8")

    def value(self, type_id: int):
        if type_id == 8:
            return self.string()
        if type_id == 9:
            element_type, count = self.unpack("IQ")
            if element_type == 9:
                raise ValueError("nested GGUF arrays are not supported")
            if count > MAX_HEADER_BYTES:
                raise ValueError("GGUF array exceeds the bounded header size")
            return [self.value(element_type) for _ in range(count)]
        if type_id not in SCALAR_FORMATS:
            raise ValueError(f"unsupported GGUF metadata type {type_id}")
        return self.unpack(SCALAR_FORMATS[type_id])[0]


class GGUFFile:
    """Read descriptors without touching tensor payloads or mapping the model."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path).resolve(strict=True)
        self.file_bytes = self.path.stat().st_size
        with self.path.open("rb") as source:
            header = _Header(source)
            if header.read(4) != b"GGUF":
                raise ValueError(f"{self.path}: not a GGUF file")
            version, tensor_count, metadata_count = header.unpack("IQQ")
            if version != 3:
                raise ValueError(f"{self.path}: unsupported GGUF version {version}")
            self.kv = {}
            for _ in range(metadata_count):
                key = header.string()
                if key in self.kv:
                    raise ValueError(f"{self.path}: duplicate metadata key {key}")
                type_id, = header.unpack("I")
                self.kv[key] = header.value(type_id)
            self.tensors = {}
            for _ in range(tensor_count):
                name = header.string()
                rank, = header.unpack("I")
                if not 1 <= rank <= 4:
                    raise ValueError(f"{name}: unsupported tensor rank {rank}")
                shape = tuple(reversed(header.unpack("Q" * rank)))
                if any(dimension <= 0 for dimension in shape):
                    raise ValueError(f"{name}: tensor dimensions must be positive")
                type_id, offset = header.unpack("IQ")
                if name in self.tensors:
                    raise ValueError(f"{self.path}: duplicate tensor {name}")
                self.tensors[name] = TensorInfo(name, shape, type_id, offset)
            self.header_bytes = source.tell()
        alignment = self.kv.get("general.alignment", 32)
        if type(alignment) is not int or alignment <= 0 or alignment & (alignment - 1):
            raise ValueError(f"{self.path}: invalid GGUF alignment {alignment}")
        self.data_offset = (self.header_bytes + alignment - 1) // alignment * alignment
        intervals = []
        for info in self.tensors.values():
            if info.offset % alignment:
                raise ValueError(f"{info.name}: unaligned tensor offset")
            end = info.offset + info.nbytes
            if self.data_offset + end > self.file_bytes:
                raise ValueError(f"{info.name}: tensor runs past the GGUF payload")
            intervals.append((info.offset, end, info.name))
        previous_end = 0
        for start, end, name in sorted(intervals):
            if start < previous_end:
                raise ValueError(f"{name}: overlapping GGUF tensor payload")
            previous_end = end

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def extent(self, name: str, row_begin: int = 0, row_end: int | None = None) -> FileExtent:
        info = self.info(name)
        rows = prod(info.shape[:-1])
        end = rows if row_end is None else row_end
        if not 0 <= row_begin <= end <= rows:
            raise ValueError(f"{name}: row range [{row_begin},{end}) exceeds {rows}")
        return FileExtent(self.path, self.data_offset + info.offset + row_begin * info.row_bytes,
                          (end - row_begin) * info.row_bytes)

    def integers(self, name: str) -> tuple[int, ...]:
        info = self.info(name)
        if info.type_id not in (26, 27):
            raise ValueError(f"{name}: expected I32 or I64, got {info.format.name}")
        format = "i" if info.type_id == 26 else "q"
        return tuple(value for value, in struct.iter_unpack("<" + format, self.extent(name).read()))


class GGUFShards:
    """One explicitly selected split GGUF, retaining a file owner for each tensor."""

    def __init__(self, first: str | Path) -> None:
        first = Path(first)
        match = SPLIT_NAME.fullmatch(first.name)
        if match is None:
            paths = [first]
        else:
            stem, number, count_text = match.groups()
            count = int(count_text)
            if int(number) != 1 or count < 1:
                raise ValueError(f"{first}: name the first shard of the split GGUF")
            paths = [first.with_name(f"{stem}-{index:05d}-of-{count:05d}.gguf")
                     for index in range(1, count + 1)]
        self.files = tuple(GGUFFile(path) for path in paths)
        self.kv = self.files[0].kv
        self.tensors = {}
        self._owners = {}
        for index, file in enumerate(self.files):
            if file.kv.get("split.count", 1) != len(self.files):
                raise ValueError(f"{file.path}: split.count does not match the selected files")
            if len(self.files) > 1 and file.kv.get("split.no") != index:
                raise ValueError(f"{file.path}: split.no does not match the shard filename")
            for name, info in file.tensors.items():
                if name in self._owners:
                    raise ValueError(f"{file.path}: tensor {name} repeats another shard")
                self.tensors[name] = info
                self._owners[name] = file
        for file in self.files:
            total = file.kv.get("split.tensors.count", len(self.tensors))
            if total != len(self.tensors):
                raise ValueError(f"{file.path}: split.tensors.count does not match the directory")

    def file(self, name: str) -> GGUFFile:
        return self._owners[name]

    def info(self, name: str) -> TensorInfo:
        return self.tensors[name]

    def extent(self, name: str, row_begin: int = 0, row_end: int | None = None) -> FileExtent:
        return self.file(name).extent(name, row_begin, row_end)

    def integers(self, name: str) -> tuple[int, ...]:
        return self.file(name).integers(name)
