#!/usr/bin/env python3
"""Verify raw AMDGPU code by disassembling a minimal ELF object with llvm-objdump."""

import argparse
import re
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ELF_MACH_FLAGS = {
    "gfx950": 0x4F,
    "gfx1030": 0x36,
    "gfx1201": 0x4E,  # EF_AMDGPU_MACH_AMDGCN_GFX1201
    "gfx1250": 0x49,  # EF_AMDGPU_MACH_AMDGCN_GFX1250
    "gfx1250-strict": 0xEB,  # EF_AMDGPU_MACH_AMDGCN_GFX1250_STRICT
}

BAD_INSTRUCTION = re.compile(r"invalid|<unknown>|code_end", re.IGNORECASE)

GFX1250_MAX_LDS_BYTES = 320 * 1024  # 320 KiB max LDS per workgroup
HSA_KCP_WAVEFRONT_SIZE32 = 0x0400  # kernel_code_properties bit 10 (Wave32)


def wrap_amdgpu_elf(code: bytes | memoryview, sym_name: str = "kernel", arch: str = "gfx1201") -> bytes:
    """Build a minimal ELF64 EM_AMDGPU relocatable object containing .text."""
    if arch not in ELF_MACH_FLAGS:
        raise ValueError(f"unknown AMDGPU target: {arch}")
    shstrtab = b"\x00.text\x00.shstrtab\x00.symtab\x00.strtab\x00"
    strtab = b"\x00" + sym_name.encode() + b"\x00"
    # Elf64_Sym: null + kernel symbol at .text+0
    symtab = struct.pack("<IBBHQQ", 0, 0, 0, 0, 0, 0)
    symtab += struct.pack("<IBBHQQ", 1, 0x12, 0, 1, 0, len(code))  # STB_GLOBAL|STT_FUNC

    ehdr_sz = 64
    text_off = ehdr_sz
    shstr_off = text_off + len(code)
    str_off = shstr_off + len(shstrtab)
    sym_off = (str_off + len(strtab) + 7) & ~7
    pad = b"\x00" * (sym_off - (str_off + len(strtab)))
    sh_off = sym_off + len(symtab)

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01\x40\x02" + b"\x00" * 7,  # ELF64, LE, ELFOSABI_AMDGPU_HSA
        1,  # ET_REL
        224,  # EM_AMDGPU
        1,  # EV_CURRENT
        0,
        0,
        sh_off,
        ELF_MACH_FLAGS[arch],
        ehdr_sz,
        0,
        0,
        64,
        5,
        2,
    )
    shdrs = b"".join(
        [
            struct.pack("<IIQQQQIIQQ", 0, 0, 0, 0, 0, 0, 0, 0, 0, 0),
            struct.pack("<IIQQQQIIQQ", 1, 1, 6, 0, text_off, len(code), 0, 0, 4, 0),  # .text
            struct.pack("<IIQQQQIIQQ", 7, 3, 0, 0, shstr_off, len(shstrtab), 0, 0, 1, 0),  # .shstrtab
            struct.pack("<IIQQQQIIQQ", 17, 2, 0, 0, sym_off, len(symtab), 4, 1, 8, 24),  # .symtab
            struct.pack("<IIQQQQIIQQ", 25, 3, 0, 0, str_off, len(strtab), 0, 0, 1, 0),  # .strtab
        ]
    )
    return ehdr + code + shstrtab + strtab + pad + symtab + shdrs


def verify_strict_invariants(raw: bytes, disasm: str, skip_desc: int) -> list[str]:
    """Validate gfx1250-strict descriptor and ISA encoding invariants."""
    errors: list[str] = []
    if skip_desc >= 64 and len(raw) >= 64:
        lds_bytes = struct.unpack_from("<I", raw, 0x00)[0]
        entry_off = struct.unpack_from("<Q", raw, 0x10)[0]
        kcp = struct.unpack_from("<H", raw, 0x38)[0]
        if lds_bytes > GFX1250_MAX_LDS_BYTES:
            errors.append(f"LDS size {lds_bytes} exceeds gfx1250 limit ({GFX1250_MAX_LDS_BYTES} B)")
        if entry_off != skip_desc or (entry_off % 256) != 0:
            errors.append(
                f"kernel_code_entry_byte_offset={entry_off} must match skip_desc={skip_desc} and be 256-byte aligned"
            )
        if (kcp & HSA_KCP_WAVEFRONT_SIZE32) == 0:
            errors.append(f"kernel_code_properties=0x{kcp:04x} missing Wave32 bit (0x{HSA_KCP_WAVEFRONT_SIZE32:04x})")

    inst_lines = [ln.strip() for ln in disasm.splitlines() if "\t" in ln and "//" in ln]
    if not any(ln.startswith("s_endpgm") for ln in inst_lines):
        errors.append("missing s_endpgm terminator in kernel instruction stream")
    legacy_wait = [ln for ln in inst_lines if ln.startswith("s_waitcnt ") or ln == "s_waitcnt"]
    if legacy_wait:
        errors.append(f"legacy pre-GFX12 s_waitcnt found ({len(legacy_wait)} occurrence(s))")
    return errors


GFX1030_ENTRY = 256
GFX1030_DENSE_SYMBOLS = frozenset(
    "k_embed k_gemv k_norm k_rope k_attention k_add k_swiglu k_argmax_s1 k_argmax_s2".split()
)
GFX1030_SYMBOLS = GFX1030_DENSE_SYMBOLS | {"k_index", "k_vram"}

# ELF relocation checks alone cannot exclude calls, PC reads or indirect
# branches. Admit only the operations used by each family, not ISA prefixes.
GFX1030_COMMON_OPS = frozenset(
    "s_lshl_b32 s_waitcnt s_waitcnt_vscnt s_nop s_endpgm v_add_nc_u32 v_lshlrev_b32 global_store_dword".split()
)
GFX1030_SMOKE_OPS = GFX1030_COMMON_OPS | {"s_load_dword", "s_load_dwordx2"}
GFX1030_VRAM_OPS = GFX1030_SMOKE_OPS | {
    "s_sub_u32",
    "s_cmp_lg_u32",
    "s_cbranch_scc1",
    "global_load_dword",
    "v_xor_b32",
}
GFX1030_DENSE_OPS = GFX1030_COMMON_OPS | frozenset(
    """
    s_load_dwordx4 s_load_dwordx8 s_waitcnt_depctr s_and_saveexec_b32 s_mov_b32
    s_add_u32 s_addc_u32 s_sub_u32 s_mul_i32 s_lshr_b32
    s_cmp_eq_u32 s_cmp_lg_u32 s_cmp_lt_u32 s_branch s_cbranch_scc1
    global_load_dword global_load_ushort global_load_sbyte ds_bpermute_b32
    v_mov_b32 v_and_b32 v_xor_b32 v_bfe_i32 v_bfi_b32 v_cndmask_b32
    v_cmp_lt_i32 v_cmp_gt_u32 v_cmp_eq_u32 v_sub_nc_u32 v_min_u32 v_max_u32
    v_cvt_f32_i32 v_cvt_f32_u32 v_cvt_u32_f32 v_cvt_f32_f16
    v_add_f32 v_sub_f32 v_mul_f32 v_fma_f32 v_max_f32 v_rcp_f32 v_rsq_f32
    v_exp_f32 v_fract_f32 v_sin_f32 v_cos_f32
    """.split()
)
GFX1030_BRANCHES = {"s_branch": 0xBF82, "s_cbranch_scc1": 0xBF85}


def validate_gfx1030_descriptor(raw: bytes | bytearray) -> bool:
    """Validate the packed ABI and return whether RSRC1 selects the dense allocation."""
    if len(raw) <= GFX1030_ENTRY or len(raw) % 4:
        raise ValueError("expected nonempty dword code at +256")
    lds, scratch, kernarg, reserved, entry = struct.unpack_from("<IIIIq", raw)
    if (lds, scratch, kernarg) != (0, 0, 64):
        raise ValueError("expected zero LDS and scratch, 64-byte kernarg")
    if entry != GFX1030_ENTRY:
        raise ValueError(f"bad kernel_code_entry_byte_offset: {entry}")
    if reserved or any(raw[24:44]) or any(raw[58:GFX1030_ENTRY]):
        raise ValueError("nonzero reserved descriptor, preload or padding bytes")

    # LLVM Support/AMDHSAKernelDescriptor.h, GFX10. One or four Wave32
    # VGPR blocks of eight; SGPR field zero, no shared VGPRs in RSRC3.
    rsrc3, rsrc1, rsrc2, properties = struct.unpack_from("<IIIH", raw, 44)
    # FP mode 0xc0, DX10_CLAMP, IEEE, WGP_MODE and MEM_ORDERED.
    modes = (0xC0 << 12) | (1 << 21) | (1 << 23) | (1 << 29) | (1 << 30)
    dense = rsrc1 == modes | 3
    if rsrc3 or (not dense and rsrc1 != modes):
        raise ValueError(f"invalid gfx1030 allocation or modes: RSRC1={rsrc1:#x}, RSRC3={rsrc3:#x}")
    # Two user SGPRs, group X only, workitem X (encoding zero).
    if rsrc2 != (2 << 1) | (1 << 7):
        raise ValueError(f"invalid gfx1030 RSRC2={rsrc2:#x}")
    if properties != HSA_KCP_WAVEFRONT_SIZE32 | (1 << 3):
        raise ValueError("expected Wave32 with only the kernarg segment pointer")
    if struct.unpack_from("<I", raw, len(raw) - 4)[0] != 0xBF810000:
        raise ValueError("missing final gfx1030 s_endpgm word")
    if dense and len(raw) > 4096:
        raise ValueError("dense image exceeds one page")
    return dense


def validate_gfx1030_decode(code: bytes | memoryview, disasm: str, symbol: str, *, dense: bool) -> None:
    """Match LLVM annotations to bytes and resolve branches against decoded boundaries."""
    ops = GFX1030_VRAM_OPS if symbol == "k_vram" else GFX1030_SMOKE_OPS
    if dense:
        ops = GFX1030_DENSE_OPS
    limits = {"v": 32, "s": 48} if dense else {"v": 8, "s": 16}
    starts = set()
    targets = []
    offset = 0
    last = None
    for line in disasm.splitlines():
        if BAD_INSTRUCTION.search(line):
            raise ValueError(f"invalid gfx1030 instruction: {line}")
        text, sep, encoding = line.partition("//")
        if not sep:
            continue
        fields = text.split()
        if fields and fields[0] in GFX1030_BRANCHES:
            # LLVM may append the wrapper symbol after the SOPP word.
            # This is presentation only; resolve the signed SIMM16 below.
            encoding = re.sub(rf"\s+<{re.escape(symbol)}(?:[+-]0x[0-9a-fA-F]+)?>\s*$", "", encoding)
        match = re.fullmatch(r"\s*([0-9a-fA-F]+):((?:\s+[0-9a-fA-F]{8}){1,3})\s*", encoding)
        if not fields or not match or int(match[1], 16) != offset:
            raise ValueError(f"expected instruction at {offset:#x}: {line}")
        last = fields[0]
        # LLVM marks VOP encoding width on mnemonics with both forms.
        op = re.sub(r"_e(?:32|64)$", "", last) if last.startswith("v_") else last
        if op not in ops:
            raise ValueError(f"invalid gfx1030 instruction: {line}")
        for kind, reg in re.findall(r"\b([sv])(?:\[\d+:)?(\d+)\b", text):
            if int(reg) >= limits[kind]:
                raise ValueError(f"register outside gfx1030 allocation: {line}")
        if re.search(r"\b(?:ttmp\d*|m0|flat_scratch\w*|xnack_mask\w*|src_\w+|exec_hi|vcc_hi)\b", text):
            raise ValueError(f"unexpected gfx1030 special register: {line}")
        start = offset
        starts.add(start)
        for word in match[2].split():
            if offset >= len(code) or struct.unpack_from("<I", code, offset)[0] != int(word, 16):
                raise ValueError(f"disassembly bytes disagree at {offset:#x}")
            offset += 4
        if last in GFX1030_BRANCHES:
            # SOPP SIMM16 counts signed dwords from the following PC.
            displacement, opcode = struct.unpack_from("<hH", code, start)
            if opcode != GFX1030_BRANCHES[last] or offset != start + 4:
                raise ValueError(f"invalid {last} encoding at {start:#x}")
            targets.append(offset + 4 * displacement)
        if last == "s_endpgm" and offset != len(code):
            raise ValueError("bytes after s_endpgm")
    if offset != len(code) or last != "s_endpgm":
        raise ValueError(f"incomplete decode ({offset}/{len(code)} bytes) or missing final s_endpgm")
    for target in targets:
        if target not in starts:
            raise ValueError(f"branch target {target:#x} is not an instruction start in the function")


def disassemble(code: memoryview, symbol: str, arch: str, objdump: str) -> str:
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory) / "kernel.o"
        tmp.write_bytes(wrap_amdgpu_elf(code, symbol, arch))
        # Strict ELF variants use the base CPU name in LLVM.
        cmd = [objdump, "-d", f"--mcpu={arch.removesuffix('-strict')}", str(tmp)]
        if arch != "gfx1030":
            return subprocess.check_output(cmd, text=True)
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if result.returncode or result.stderr:
            raise ValueError(f"llvm-objdump exited {result.returncode}: {result.stderr.strip()}")
        return result.stdout


def verify_gfx1030(raw: bytes | bytearray, symbol: str, objdump: str) -> str:
    """Check a packed image, binding known kernel names to their required allocation."""
    dense = validate_gfx1030_descriptor(raw)
    if symbol in GFX1030_SYMBOLS and dense != (symbol in GFX1030_DENSE_SYMBOLS):
        raise ValueError(f"wrong gfx1030 allocation for {symbol}")
    code = memoryview(raw)[GFX1030_ENTRY:]
    out = disassemble(code, symbol, "gfx1030", objdump)
    validate_gfx1030_decode(code, out, symbol, dense=dense)
    return out


def verify_bin(path: Path, objdump: str, arch: str, skip_desc: int) -> int:
    raw = path.read_bytes()
    size = len(raw) - skip_desc
    if arch == "gfx1030":
        if skip_desc != GFX1030_ENTRY:
            raise ValueError("gfx1030 requires --skip-desc 256")
        out = verify_gfx1030(raw, path.stem, objdump)
    else:
        if not 0 <= skip_desc < len(raw) or skip_desc % 4 or size % 4:
            raise ValueError(f"bad descriptor or code length: skip={skip_desc}, file={len(raw)}")
        out = disassemble(memoryview(raw)[skip_desc:], path.stem, arch, objdump)
    print(out)
    if arch != "gfx1030":
        bad = [line for line in out.splitlines() if BAD_INSTRUCTION.search(line)]
        if bad:
            print("VERIFY FAIL — invalid/unknown instructions:", file=sys.stderr)
            for line in bad:
                print("  " + line, file=sys.stderr)
            return 1
    if arch == "gfx1250-strict":
        strict_errs = verify_strict_invariants(raw, out, skip_desc)
        if strict_errs:
            print(f"STRICT VERIFY FAIL ({arch}):", file=sys.stderr)
            for err in strict_errs:
                print("  " + err, file=sys.stderr)
            return 1
        print(
            f"GFX1250-STRICT VERIFY PASS: {path.name} "
            f"({size} bytes, 0 invalid instructions, strict invariants OK on {arch})"
        )
    else:
        print(f"RDNA VERIFY PASS: {path.name} ({size} bytes, 0 invalid instructions on {arch})")
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("bin_file", type=Path)
    ap.add_argument("--arch", choices=ELF_MACH_FLAGS, default="gfx1201")
    ap.add_argument("--objdump", default="/opt/rocm/llvm/bin/llvm-objdump")
    ap.add_argument("--skip-desc", type=int, default=64, help="bytes of HSA kernel descriptor to skip")
    args = ap.parse_args()
    try:
        return verify_bin(args.bin_file, args.objdump, args.arch, args.skip_desc)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"VERIFY FAIL: {exc}")


if __name__ == "__main__":
    sys.exit(main())
