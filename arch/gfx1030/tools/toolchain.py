"""Record the host or AMDGPU build tools without querying any device."""

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path


def identify(command):
    executable = shutil.which(str(command))
    if not executable:
        raise ValueError(f"executable not found: {command}")
    # LLD selects its driver from argv[0]; never invoke the resolved 'lld'.
    path = Path(executable).absolute()
    result = subprocess.run(
        [path, "--version"], text=True, stdout=subprocess.PIPE, env={**os.environ, "LC_ALL": "C"}, check=True
    )
    version = result.stdout.strip()
    if not version:
        raise ValueError(f"{path} --version returned no version")
    digest = hashlib.sha256()
    with path.open("rb") as binary:
        for chunk in iter(lambda: binary.read(1024 * 1024), b""):
            digest.update(chunk)
    return {"path": str(path), "version": version, "sha256": digest.hexdigest()}


def host_inventory(args):
    hint = "NASM >= 3 required for host assembly; set NASM=/path/to/nasm"
    try:
        nasm = identify(args.nasm)
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        raise ValueError(f"{hint}: {error}") from error
    match = re.match(r"NASM version (\d+)\.", nasm["version"])
    if not match or int(match[1]) < 3:
        raise ValueError(f"{hint}; found {nasm['version']}")
    return {
        "nasm": nasm,
        "python": identify(sys.executable),
        "cxx": identify(args.cxx),
        "binutils": {name: identify(name) for name in ("as", "ld", "objdump", "readelf")},
    }


def llvm_inventory(args):
    directory = args.llvm.absolute()
    tools = {name: identify(directory / name) for name in ("llvm-mc", "llvm-objdump", "llvm-readobj", "ld.lld")}
    for name in ("llvm-mc", "llvm-objdump"):
        if not re.search(r"^\s*amdgcn\s+-", tools[name]["version"], re.MULTILINE):
            raise ValueError(
                f"{tools[name]['path']} lacks the AMDGPU amdgcn target; "
                "set LLVM to an AMDGPU-enabled LLVM bin directory"
            )
    triple = "amdgcn-amd-amdhsa"
    cpu = "gfx1030"
    features = "+wavefrontsize32"
    code_object = 5
    return {
        "tools": tools,
        "amdgpu": True,
        "triple": triple,
        "cpu": cpu,
        "features": features,
        "code_object_version": code_object,
        "mc_flags": [
            f"-triple={triple}",
            f"-mcpu={cpu}",
            f"-mattr={features}",
            f"--amdhsa-code-object-version={code_object}",
            "-filetype=obj",
        ],
        "lld_flags": ["-shared", "--no-undefined"],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    groups = parser.add_subparsers(required=True)
    host = groups.add_parser("host")
    host.add_argument("--nasm", default="nasm")
    host.add_argument("--cxx", default="c++")
    host.set_defaults(inventory=host_inventory)
    llvm = groups.add_parser("llvm")
    llvm.add_argument("--llvm", type=Path, required=True)
    llvm.set_defaults(inventory=llvm_inventory)
    for group in (host, llvm):
        group.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        inventory = args.inventory(args)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(inventory, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    except (OSError, ValueError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"toolchain: {error}\n")


if __name__ == "__main__":
    main()
