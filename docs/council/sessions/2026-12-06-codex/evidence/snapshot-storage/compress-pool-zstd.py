import ctypes
import ctypes.util
import json
from pathlib import Path
import statistics
import sys
import time

import numpy as np

csize = ctypes.c_size_t
voidp = ctypes.c_void_p
lib = ctypes.CDLL(ctypes.util.find_library("zstd"))
lib.ZSTD_compressBound.argtypes = [csize]
lib.ZSTD_compressBound.restype = csize
lib.ZSTD_compress.argtypes = [voidp, csize, voidp, csize, ctypes.c_int]
lib.ZSTD_compress.restype = csize
lib.ZSTD_decompress.argtypes = [voidp, csize, voidp, csize]
lib.ZSTD_decompress.restype = csize
lib.ZSTD_isError.argtypes = [csize]
lib.ZSTD_isError.restype = ctypes.c_uint
lib.ZSTD_versionNumber.restype = ctypes.c_uint


def compress(blob):
    buffer = ctypes.create_string_buffer(lib.ZSTD_compressBound(len(blob)))
    used = lib.ZSTD_compress(buffer, len(buffer), blob, len(blob), 1)
    assert not lib.ZSTD_isError(used)
    return buffer[:used]


def decompress(blob, size):
    buffer = ctypes.create_string_buffer(size)
    used = lib.ZSTD_decompress(buffer, size, blob, len(blob))
    assert not lib.ZSTD_isError(used) and used == size
    return buffer.raw


def shuffle(xor):
    split = (len(xor) // 4) * 4
    unshuffled_tail = xor[split:].tobytes()
    return xor[:split].reshape(-1, 4).T.tobytes() + unshuffled_tail


def unshuffle(data):
    flat = np.frombuffer(data, dtype=np.uint8)
    split = (len(flat) // 4) * 4
    return np.concatenate((flat[:split].reshape(4, -1).T.ravel(), flat[split:]))


def decode(data, variant, anchor, size):
    raw = np.frombuffer(decompress(data, size), dtype=np.uint8)
    if variant == "shuffle":
        raw = unshuffle(raw)
    return np.bitwise_xor(raw, np.frombuffer(anchor, dtype=np.uint8)).tobytes()


root = Path(sys.argv[1])
roster = Path(sys.argv[2]).read_text().splitlines()
assert len(roster) == 12
records = []
for i in range(0, len(roster), 4):
    names = roster[i:i + 4]
    anchor = (root/names[0]).read_bytes()
    anchor_zstd = compress(anchor)
    size = len(anchor)
    totals = {"independent": len(anchor_zstd), "xor": len(anchor_zstd), "shuffle": len(anchor_zstd)}
    for name in names[1:]:
        target = (root/name).read_bytes()
        assert len(target) == size
        separate = compress(target)
        totals["independent"] += len(separate)
        xor = np.bitwise_xor(np.frombuffer(anchor, dtype=np.uint8), np.frombuffer(target, dtype=np.uint8))
        for variant, content in (("xor", xor.tobytes()), ("shuffle", shuffle(xor))):
            stored = compress(content)
            totals[variant] += len(stored)
            durations = {"warm": [], "cold": []}
            for _ in range(3):
                for path in durations:
                    start = time.perf_counter()
                    restored_anchor = anchor if path == "warm" else decompress(anchor_zstd, size)
                    recovered = decode(stored, variant, restored_anchor, size)
                    durations[path].append(time.perf_counter() - start)
                    assert recovered == target
            records.append({"anchor": names[0], "target": name, "variant": variant,
                            "encoded_ratio": len(stored)/size,
                            "median_seconds": {key:statistics.median(values) for key,values in durations.items()}})
    records.append({"group": names, "archive_ratios": {key:value/(4*size) for key,value in totals.items()}})
print(json.dumps({"libzstd": lib.ZSTD_versionNumber(), "level": 1, "records": records}, indent=2))
