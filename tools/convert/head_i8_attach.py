"""Attach a row-scaled int8 output head (`head_i8` section) from a BF16 checkpoint or safetensors file to a qwen4exp .basalt pack."""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile

import numpy as np

import model_sections as S

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from model_file import ModelFile, append_section  # noqa: E402

SECTION = "head_i8"
I8_ALIGN = 256
ROWS_PER_CHUNK = 2048


def _find_lm_head(source: pathlib.Path) -> tuple[pathlib.Path, int, str, list[int], int]:
    st_files: list[pathlib.Path]
    if source.is_file():
        st_files = [source]
    elif source.is_dir():
        st_files = sorted(source.glob("*.safetensors")) + sorted(source.glob("tensors/*.safetensors"))
    else:
        raise S.ConvertError(f"missing input: {source}")
    if not st_files:
        raise S.ConvertError(f"{source}: no .safetensors files found")

    file_sizes = {sf: sf.stat().st_size for sf in st_files}
    found: tuple[pathlib.Path, int, str, list[int], int] | None = None
    for sf in st_files:
        hdr, base = S.read_safetensors_header(sf)
        if "lm_head.weight" not in hdr:
            continue
        if found is not None:
            raise S.ConvertError(f"{source}: duplicate lm_head.weight across safetensors shards")
        info = hdr["lm_head.weight"]
        a_off, b_off = info["data_offsets"]
        found = (sf, base + int(a_off), str(info["dtype"]), [int(d) for d in info["shape"]], int(b_off - a_off))
    if found is None:
        raise S.ConvertError(f"{source}: checkpoint has no lm_head.weight")
    sf, off, dt, shape, nbytes = found
    if dt != "BF16" or len(shape) != 2:
        raise S.ConvertError(f"lm_head.weight is {dt} {shape}; head_i8 requires a 2D BF16 matrix")
    n_out, n_in = shape[0], shape[1]
    expect = n_out * n_in * 2
    if nbytes != expect or off + nbytes > file_sizes[sf]:
        raise S.ConvertError(f"lm_head.weight payload size mismatch or truncated file ({nbytes} vs {expect})")
    return found


def quantize_bf16_rows_i8(u16_rows: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Round BF16 rows [R, K] once to symmetric int8 codes [-127, 127] (ties to even) and FP32 row scales amax / 127."""
    x = S._bf16_to_f32(u16_rows)
    if not np.isfinite(x).all():
        raise S.ConvertError("lm_head.weight contains non-finite values")
    amax = np.max(np.abs(x), axis=1)
    scale = (amax / np.float32(127.0)).astype(np.float32)
    inv = np.zeros_like(scale)
    nz = scale > np.float32(0.0)
    with np.errstate(divide="ignore", over="ignore"):
        inv[nz] = np.float32(1.0) / scale[nz]
    use_inv = nz & np.isfinite(inv)
    scaled = np.zeros_like(x, dtype=np.float32)
    if np.any(use_inv):
        scaled[use_inv] = x[use_inv] * inv[use_inv, None]
    sub = nz & ~use_inv
    if np.any(sub):
        scaled[sub] = x[sub] / scale[sub, None]
    codes = np.clip(np.rint(scaled), -127, 127).astype(np.int8)
    return codes, scale


def add_head_i8(a, die) -> None:
    pack = pathlib.Path(a.into)
    if not pack.is_file():
        die(f"missing input: {pack}")
    m = ModelFile(str(pack))
    meta = json.loads(m.read("meta"))
    if SECTION in m.sections or meta.get("head_i8"):
        die(f"{pack} already has a head_i8 section")
    gk = meta.get("gguf_kv") or {}
    arch = gk.get("general.architecture")
    if arch != "qwen4exp":
        die(f"{pack}: --into --head-i8 supports qwen4exp packs (got {arch!r})")

    try:
        sf, base_off, _dt, shape, _nbytes = _find_lm_head(pathlib.Path(a.head_i8))
    except S.ConvertError as e:
        die(str(e))
        return

    n_out, n_in = shape[0], shape[1]
    pack_embd = int(gk.get("qwen4exp.embedding_length") or 0)
    pack_vocab = int(gk.get("qwen4exp.vocab_size") or len(gk.get("tokenizer.ggml.tokens") or []))
    if not pack_vocab and "output.weight" in (meta.get("tensors") or {}):
        ow_shape = meta["tensors"]["output.weight"].get("shape") or []
        if len(ow_shape) == 2:
            pack_embd = pack_embd or int(ow_shape[0])
            pack_vocab = int(ow_shape[1])
    if (pack_embd and n_in != pack_embd) or (pack_vocab and n_out != pack_vocab):
        die(f"lm_head.weight shape [{n_out}, {n_in}] != pack [{pack_vocab}, {pack_embd}]")
    if n_in != 2048 or n_out <= 0 or n_out % 128 != 0:
        die(f"head_i8 requires n_in == 2048 and n_out a positive multiple of 128 (got [{n_out}, {n_in}])")

    codes_bytes = n_in * n_out
    scales_offset = codes_bytes + (-codes_bytes) % I8_ALIGN
    end = scales_offset + 4 * n_out
    total = end + (-end) % I8_ALIGN

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = pathlib.Path(tmp) / "head_i8.bin"
        scales_parts: list[np.ndarray] = []
        try:
            with open(tmp_path, "wb") as out_f:
                for r0 in range(0, n_out, ROWS_PER_CHUNK):
                    rn = min(ROWS_PER_CHUNK, n_out - r0)
                    u16 = np.fromfile(
                        sf,
                        dtype="<u2",
                        count=rn * n_in,
                        offset=base_off + r0 * n_in * 2,
                    ).reshape(rn, n_in)
                    q, sc = quantize_bf16_rows_i8(u16)
                    out_f.write(q.tobytes())
                    scales_parts.append(sc)
                pad_mid = scales_offset - codes_bytes
                if pad_mid:
                    out_f.write(b"\0" * pad_mid)
                sc_all = np.concatenate(scales_parts).astype("<f4").tobytes()
                out_f.write(sc_all)
                pad_tail = total - end
                if pad_tail:
                    out_f.write(b"\0" * pad_tail)
        except S.ConvertError as e:
            die(str(e))
            return

        meta["head_i8"] = {
            "section": SECTION,
            "bytes": total,
            "in": n_in,
            "out": n_out,
            "align": I8_ALIGN,
            "scales_offset": scales_offset,
            "scale": "fp32",
            "codes": "int8 [out][in] row-major, the rows of the checkpoint's lm_head.weight",
            "scales": "fp32 [out]: amax / 127 of each row; the codes rounded against it to nearest, ties to even, clamped to +-127",
            "from": "the checkpoint's BF16 lm_head.weight, rounded once",
        }
        try:
            append_section(
                str(pack),
                SECTION,
                str(tmp_path),
                json.dumps(meta, ensure_ascii=False, separators=(",", ":")).encode("utf-8"),
                a.undo_dir,
            )
        except (ValueError, FileExistsError) as e:
            die(str(e))
            return

    m = ModelFile(str(pack))
    if not m.verify(SECTION) or not m.verify("meta"):
        die(f"{pack}: head_i8 verification failed; --roll-back puts the file back")
    print(f"done: {pack} is {pack.stat().st_size} bytes, {len(m.names())} sections, head_i8 [{n_out} x {n_in}] ({total / (1 << 20):.1f} MiB)")
