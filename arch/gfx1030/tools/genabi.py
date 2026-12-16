"""Generate the gfx1030 host and device ABI from the dense Qwen3 launch manifest."""

import argparse
import json
import re
from pathlib import Path

ARGS = ["dst", "x", "y", "w", "n", "m", "pos", "aux"]
# Group counts: n/32 (Q8 blocks), m, ceil(n/32), 128, 1, 4.
GRIDS = ("blocks", "rows", "tiles", "argmax_groups", "one", "smoke")
OP_GRIDS = {
    "Embed": ("blocks",),
    "Gemv": ("rows",),
    "Norm": ("rows",),
    "Rope": ("rows",),
    "Attention": ("rows",),
    "Add": ("tiles",),
    "Swiglu": ("tiles",),
    "Argmax": ("argmax_groups", "one"),
}
KERNARG_SIZE = 64


def unique_object(pairs):
    obj = dict(pairs)
    if len(obj) != len(pairs):
        raise ValueError("duplicate JSON key")
    return obj


def engine_ops():
    names = []
    for line in Path("../../rdna2/ops.inc").read_text().splitlines():
        match = re.fullmatch(r"\s*RDNA2_OP\((\w+),\s*(\d+)u\)\s*", line)
        if not match or int(match[2]) != len(names):
            raise ValueError(f"expected dense op {len(names)} in ops.inc: {line}")
        names.append(match[1])
    if len(names) != len(OP_GRIDS) or set(names) != OP_GRIDS.keys():
        raise ValueError("ops.inc does not match the supported Qwen3 operations")
    return names


def check_kernel(kernel, symbol, grid, local):
    expected = {"symbol": symbol, "grid": grid, "local": local, "lds": 0, "kernarg": KERNARG_SIZE}
    if not isinstance(kernel, dict) or kernel.keys() != expected.keys() | {"source"}:
        raise ValueError(f"invalid kernel fields for {symbol}")
    for key, value in expected.items():
        if type(kernel[key]) is not type(value) or kernel[key] != value:
            raise ValueError(f"{symbol}: expected {key}={value}")
    # Only canonical source paths may become Make prerequisites.
    source = "tests/smoke/index.s" if grid == "smoke" else f"kernels/qwen3/{symbol[2:]}.s"
    if kernel["source"] != source or not Path(source).is_file():
        raise ValueError(f"{symbol}: expected existing source {source}")


def validate(manifest):
    if not isinstance(manifest, dict) or manifest.keys() != {"args", "ops", "smoke"}:
        raise ValueError("expected manifest with args, ops and smoke")
    if manifest.get("args") != ARGS:
        raise ValueError(f"expected Args fields in order: {ARGS}")
    names = engine_ops()
    ops = manifest.get("ops")
    if not isinstance(ops, list) or len(ops) != len(names):
        raise ValueError("expected one entry per ops.inc ID")
    kernels = []
    first = [0]
    for index, (name, op) in enumerate(zip(names, ops)):
        if not isinstance(op, dict) or op.keys() != {"id", "name", "kernels"}:
            raise ValueError(f"invalid fields for op {index}")
        if type(op["id"]) is not int or op["id"] != index or op["name"] != name:
            raise ValueError(f"expected ops.inc entry {index}: {name}")
        stages = op["kernels"]
        grids = OP_GRIDS[name]
        if not isinstance(stages, list) or len(stages) != len(grids):
            raise ValueError(f"{name}: expected {len(grids)} stages")
        for stage, (kernel, grid) in enumerate(zip(stages, grids), 1):
            suffix = f"_s{stage}" if len(grids) > 1 else ""
            check_kernel(kernel, f"k_{name.lower()}{suffix}", grid, 32)
        kernels.extend(stages)
        first.append(len(kernels))
    # Smoke has a kernel index but never an engine op ID.
    smoke = manifest["smoke"]
    check_kernel(smoke, "k_index", "smoke", 64)
    kernels.append(smoke)
    return names, kernels, first


def layout(names, kernels):
    constants = {
        "KERNARG_SIZE": KERNARG_SIZE,
        "KA_WEIGHTS": 0,
        "KA_ARENA": 8,
        **{f"KA_{name.upper()}": 16 + 4 * i for i, name in enumerate(ARGS)},
        "KA_RESERVED": 48,
        "OP_COUNT": len(names),
        **{f"OP_{name.upper()}": i for i, name in enumerate(names)},
        "KERNEL_COUNT": len(kernels),
        **{f"INDEX_{k['symbol'].upper()}": i for i, k in enumerate(kernels)},
        **{f"GRID_{grid.upper()}": i for i, grid in enumerate(GRIDS)},
        "ARGMAX_GROUPS": 128,
        "KI_LOCAL": 0,
        "KI_GRID": 4,
        "KI_LDS": 8,
        "KI_KERNARG": 12,
        "KI_AVAILABLE": 16,
        "KI_SIZE": 20,
    }
    return constants


def nasm_tables(kernels, first):
    # Expand once in read-only data. op_first[i..i+1] bounds each stage range.
    lines = ["%macro GFX1030_TABLES 0", "align 4", "op_first:", "    dd " + ", ".join(map(str, first)), "kernel_info:"]
    for k in kernels:
        lines.append(f"    dd {k['local']}, GRID_{k['grid'].upper()}, {k['lds']}, {k['kernarg']}, 1 ; {k['symbol']}")
    lines.append("%endmacro")
    return lines


def nasm_blobs(symbols):
    lines = ["%macro GFX1030_BLOBS 0", "align 4", "dense_blobs:"]
    for symbol in symbols:
        lines.append(f"    dd .{symbol} - dense_blobs, .{symbol}_end - .{symbol}")
    for symbol in symbols:
        lines.extend(["align 256, db 0", f".{symbol}:", f'    incbin "build/{symbol}.bin"', f".{symbol}_end:"])
    lines.append("%endmacro")
    return lines


def header(names, constants):
    lines = [
        "#pragma once",
        '#include "engine.hpp"',
        "",
        "namespace gfx1030 {",
        *(f"inline constexpr unsigned {key} = {value};" for key, value in constants.items()),
        "",
        "struct Kernarg {",
        "    std::uint64_t weights, arena;",
        "    rdna2::Args args;",
        "    std::uint32_t reserved[4]{};",
        "};",
        "",
        "static_assert(sizeof(Kernarg) == KERNARG_SIZE);",
        "static_assert(offsetof(Kernarg, weights) == KA_WEIGHTS);",
        "static_assert(offsetof(Kernarg, arena) == KA_ARENA);",
        "static_assert(offsetof(Kernarg, reserved) == KA_RESERVED);",
        "static_assert(sizeof(rdna2::Args) == 32);",
    ]
    for field in ARGS:
        lines.append(f"static_assert(offsetof(Kernarg, args) + offsetof(rdna2::Args, {field}) == KA_{field.upper()});")
    lines.append("static_assert(rdna2::op_count == OP_COUNT);")
    lines.append("static_assert(rdna2::argmax_groups == ARGMAX_GROUPS);")
    for name in names:
        lines.append(f"static_assert(static_cast<unsigned>(rdna2::Op::{name}) == OP_{name.upper()});")
    lines.append("} // namespace gfx1030")
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        manifest = json.loads(args.manifest.read_text(), object_pairs_hook=unique_object)
        names, kernels, first = validate(manifest)
        constants = layout(names, kernels)
        dense = {k["symbol"]: k["source"] for k in kernels[: first[-1]]}
        outputs = {
            "kernels.mk": [
                "KERNEL_SOURCES := " + " ".join(k["source"] for k in kernels),
                "DENSE_KERNELS := " + " ".join(dense),
                *(f"override {symbol}_source := {source}" for symbol, source in dense.items()),
                f"override SMOKE_SOURCE := {manifest['smoke']['source']}",
            ],
            "kernels.inc": [
                *(f"%define {k} {v}" for k, v in constants.items()),
                *nasm_tables(kernels, first),
                *nasm_blobs(dense),
            ],
            "kernels.s.inc": [f".set {k}, {v}" for k, v in constants.items()],
            "layout.hpp": header(names, constants),
        }
        args.out.mkdir(parents=True, exist_ok=True)
        for filename, lines in outputs.items():
            path = args.out / filename
            data = ("\n".join(lines) + "\n").encode()
            if not path.exists() or path.read_bytes() != data:
                path.write_bytes(data)
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
