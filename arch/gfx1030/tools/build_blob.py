"""Assemble and link a gfx1030 kernel with the recorded AMDGPU toolchain."""

import argparse
import json
import subprocess
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source")
    parser.add_argument(
        "symbol",
        choices=(
            "k_index",
            "k_vram",
            "k_embed",
            "k_gemv",
            "k_norm",
            "k_rope",
            "k_attention",
            "k_add",
            "k_swiglu",
            "k_argmax_s1",
            "k_argmax_s2",
        ),
    )
    args = parser.parse_args()
    inventory = json.loads(Path("build/llvm.json").read_text(encoding="utf-8"))
    tools = inventory["tools"]
    obj = f"build/{args.symbol}.o"
    subprocess.run(
        [tools["llvm-mc"]["path"], *inventory["mc_flags"], "-Ibuild", args.source, "-o", obj],
        check=True,
    )
    subprocess.run(
        [tools["ld.lld"]["path"], *inventory["lld_flags"], obj, "-o", f"build/{args.symbol}.so"],
        check=True,
    )


if __name__ == "__main__":
    main()
