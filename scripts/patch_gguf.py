"""
DEPRECATED / REFERENCE ONLY — Use HuggingFace GGUFs instead (see below).

Ollama-extracted Qwen3.5 GGUFs have TWO incompatibilities with llama.cpp:
  1. qwen35.rope.dimension_sections is arr[i32,3] instead of arr[i32,4]  ← this script fixes
  2. SSM tensor names differ (e.g. no 'blk.0.ssm_dt.bias') — NOT fixable by metadata patching

RECOMMENDED PATH: Download from HuggingFace (lmstudio-community), which are
built directly by llama.cpp and have correct tensor names + metadata:
  uv run --project d:\\XPU_Agents hf download lmstudio-community/Qwen3.5-0.8B-GGUF Qwen3.5-0.8B-Q4_K_M.gguf --local-dir d:\\XPU_Agents\\models\\hf
  uv run --project d:\\XPU_Agents hf download lmstudio-community/Qwen3.5-2B-GGUF  Qwen3.5-2B-Q4_K_M.gguf  --local-dir d:\\XPU_Agents\\models\\hf
  uv run --project d:\\XPU_Agents hf download lmstudio-community/Qwen3.5-4B-GGUF  Qwen3.5-4B-Q4_K_M.gguf  --local-dir d:\\XPU_Agents\\models\\hf

This script is kept for reference only. It only fixes issue #1 above.
"""

import struct
import sys
import shutil
from pathlib import Path

CHUNK = 4 * 1024 * 1024  # 4 MB chunks for tensor data streaming
GGUF_MAGIC = b"GGUF"
GGUF_ALIGNMENT = 32      # default GGUF alignment

# GGUF value types
TYPE_UINT8   = 0
TYPE_INT8    = 1
TYPE_UINT16  = 2
TYPE_INT16   = 3
TYPE_UINT32  = 4
TYPE_INT32   = 5
TYPE_FLOAT32 = 6
TYPE_BOOL    = 7
TYPE_STRING  = 8
TYPE_ARRAY   = 9
TYPE_UINT64  = 10
TYPE_INT64   = 11
TYPE_FLOAT64 = 12

TYPE_SIZES = {
    TYPE_UINT8: 1, TYPE_INT8: 1,
    TYPE_UINT16: 2, TYPE_INT16: 2,
    TYPE_UINT32: 4, TYPE_INT32: 4, TYPE_FLOAT32: 4,
    TYPE_BOOL: 1,
    TYPE_UINT64: 8, TYPE_INT64: 8, TYPE_FLOAT64: 8,
}


def read_kv_value(data: bytes, offset: int, vtype: int) -> tuple[object, int]:
    """Parse one metadata value (non-string, non-array). Returns (value, new_offset)."""
    if vtype == TYPE_STRING:
        slen = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        s = data[offset:offset + slen].decode("utf-8", errors="replace")
        offset += slen
        return s, offset
    elif vtype == TYPE_ARRAY:
        inner_type = struct.unpack_from("<I", data, offset)[0]
        offset += 4
        count = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        if inner_type == TYPE_STRING:
            items = []
            for _ in range(count):
                slen = struct.unpack_from("<Q", data, offset)[0]
                offset += 8
                s = data[offset:offset + slen].decode("utf-8", errors="replace")
                offset += slen
                items.append(s)
            return items, offset
        else:
            elem_size = TYPE_SIZES[inner_type]
            offset += count * elem_size
            return None, offset  # value contents not needed
    else:
        sz = TYPE_SIZES[vtype]
        offset += sz
        return None, offset


def scan_metadata(data: bytes, n_kv: int) -> tuple[dict, int]:
    """
    Scan all metadata KV entries, returning:
      - info dict with entry byte ranges
      - offset just after the last KV entry
    """
    TARGET_KEY = b"qwen35.rope.dimension_sections"
    offset = 0
    entry_info = {}

    for i in range(n_kv):
        entry_start = offset
        klen = struct.unpack_from("<Q", data, offset)[0]
        offset += 8
        key = data[offset:offset + klen]
        offset += klen
        vtype = struct.unpack_from("<I", data, offset)[0]
        offset += 4

        if key == TARGET_KEY:
            # vtype must be ARRAY
            inner_type = struct.unpack_from("<I", data, offset)[0]   # should be INT32=5
            offset += 4
            count_offset = offset
            count = struct.unpack_from("<Q", data, offset)[0]         # should be 3
            offset += 8
            data_offset = offset
            offset += count * 4   # 3 × int32
            entry_info["target"] = {
                "entry_start": entry_start,
                "inner_type": inner_type,
                "count_offset": count_offset,
                "count": count,
                "data_offset": data_offset,
                "entry_end": offset,
            }
        else:
            _, offset = read_kv_value(data, offset, vtype)

    return entry_info, offset


def scan_tensor_infos(data: bytes, offset: int, n_tensors: int) -> int:
    """Skip over all tensor info entries, return offset just after the last one."""
    for _ in range(n_tensors):
        # tensor name
        nlen = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + nlen
        # n_dims + dims
        n_dims = struct.unpack_from("<I", data, offset)[0]
        offset += 4 + n_dims * 8
        # tensor type (uint32) + offset (uint64)
        offset += 4 + 8
    return offset


def align_up(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


def patch_file(src: Path, dst: Path) -> bool:
    """
    Patch src GGUF → dst GGUF by adding the missing 4th element (0) to
    qwen35.rope.dimension_sections. Returns True if patch was applied.
    """
    print(f"\nPatching: {src.name}")
    file_size = src.stat().st_size

    with open(src, "rb") as f:
        # Read header
        magic = f.read(4)
        if magic != GGUF_MAGIC:
            print(f"  ERROR: not a GGUF file (magic={magic!r})")
            return False
        version = struct.unpack("<I", f.read(4))[0]
        n_tensors = struct.unpack("<Q", f.read(8))[0]
        n_kv = struct.unpack("<Q", f.read(8))[0]
        header_size = 24  # magic(4)+version(4)+n_tensors(8)+n_kv(8)

        print(f"  GGUF v{version}, {n_kv} KV entries, {n_tensors} tensors")

        # Read all pre-tensor-data bytes (metadata + tensor infos).
        # Upper bound: metadata is much smaller than 10 MB for these models.
        # We'll read conservatively up to min(file_size, 256MB) for safety.
        preload_size = min(file_size, 256 * 1024 * 1024)
        f.seek(header_size)
        pre_data = f.read(preload_size - header_size)

    # Scan metadata
    info, kv_end = scan_metadata(pre_data, n_kv)

    if "target" not in info:
        print("  SKIP: qwen35.rope.dimension_sections not found (already patched or different architecture)")
        return False

    t = info["target"]
    if t["count"] != 3:
        print(f"  SKIP: array already has {t['count']} elements (expected 3)")
        return False
    if t["inner_type"] != TYPE_INT32:
        print(f"  WARN: unexpected inner type {t['inner_type']} (expected INT32=5)")

    # Validate current values
    vals = struct.unpack_from("<iii", pre_data, t["data_offset"])
    if vals != (11, 11, 10):
        print(f"  WARN: unexpected values {vals} (expected (11, 11, 10))")

    print(f"  Found: rope.dimension_sections = [{', '.join(str(v) for v in vals)}]")
    print(f"  Will patch to: [{', '.join(str(v) for v in (*vals, 0))}]")

    # Find where tensor infos end (= end of pre-data section before alignment)
    tensor_info_end = scan_tensor_infos(pre_data, kv_end, n_tensors)

    # Current alignment boundary (tensor data starts here in the original file)
    old_tensor_data_start = align_up(header_size + tensor_info_end, GGUF_ALIGNMENT)
    # After patch: metadata is 4 bytes larger
    new_tensor_data_start = align_up(header_size + tensor_info_end + 4, GGUF_ALIGNMENT)

    print(f"  KV section end (rel):  {kv_end} bytes")
    print(f"  Meta+TensorInfo end:   {header_size + tensor_info_end} bytes")
    print(f"  Tensor data (old):     byte {old_tensor_data_start}")
    print(f"  Tensor data (new):     byte {new_tensor_data_start}")

    # Build the patched pre-data buffer:
    # Split pre_data at the count field (relative to header_size=0 in pre_data coords)
    count_pos = t["count_offset"]       # offset within pre_data
    data_end_pos = t["data_offset"] + t["count"] * 4   # = t["entry_end"]

    patched_pre = bytearray()
    patched_pre += pre_data[:count_pos]                 # everything before count
    patched_pre += struct.pack("<Q", 4)                 # new count = 4
    patched_pre += pre_data[count_pos + 8:data_end_pos] # original 3 int32 values
    patched_pre += struct.pack("<i", 0)                 # new 4th element = 0
    patched_pre += pre_data[data_end_pos:tensor_info_end]  # tensor infos unchanged

    # Padding to reach new_tensor_data_start
    new_pad_size = new_tensor_data_start - (header_size + len(patched_pre))
    if new_pad_size < 0:
        print(f"  ERROR: negative padding ({new_pad_size}), aborting")
        return False
    padded_pre = bytes(patched_pre) + b"\x00" * new_pad_size

    tensor_data_size = file_size - old_tensor_data_start
    new_file_size = new_tensor_data_start + tensor_data_size
    print(f"  Writing {new_file_size / 1e9:.2f} GB → {dst.name}")

    with open(src, "rb") as fin, open(dst, "wb") as fout:
        # Write header (unchanged)
        fin.seek(0)
        fout.write(fin.read(header_size))

        # Write patched metadata + tensor infos + padding
        fout.write(padded_pre)

        # Stream tensor data in chunks
        fin.seek(old_tensor_data_start)
        remaining = tensor_data_size
        while remaining > 0:
            chunk = fin.read(min(CHUNK, remaining))
            if not chunk:
                break
            fout.write(chunk)
            remaining -= len(chunk)
            pct = (tensor_data_size - remaining) / tensor_data_size * 100
            print(f"\r  Copying tensor data: {pct:.1f}%", end="", flush=True)

    print(f"\r  Done. Patched file: {dst}")
    return True


def main():
    models_dir = Path(__file__).parent.parent / "models"

    if len(sys.argv) > 1:
        targets = [Path(a) for a in sys.argv[1:]]
    else:
        targets = sorted(models_dir.glob("Qwen3.5-*.gguf"))
        # Skip files that are already patched (_fixed suffix)
        targets = [p for p in targets if "_fixed" not in p.stem]

    if not targets:
        print(f"No GGUF files found in {models_dir}")
        sys.exit(1)

    patched = []
    skipped = []
    for src in targets:
        if not src.exists():
            print(f"File not found: {src}")
            continue
        dst = src.with_stem(src.stem + "_fixed")
        if dst.exists():
            print(f"\nSkip (already exists): {dst.name}")
            skipped.append(dst)
            continue
        ok = patch_file(src, dst)
        if ok:
            patched.append(dst)
        else:
            # Remove incomplete output
            if dst.exists():
                dst.unlink()

    print("\n" + "=" * 60)
    if patched:
        print(f"Patched {len(patched)} file(s):")
        for p in patched:
            print(f"  {p}")
        print("\nNow update start_server.bat to use the _fixed.gguf files.")
    if skipped:
        print(f"Already patched: {', '.join(p.name for p in skipped)}")
    if not patched and not skipped:
        print("Nothing was patched.")


if __name__ == "__main__":
    main()
