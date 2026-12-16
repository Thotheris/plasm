"""Pack or recheck a linked gfx1030 HSA v5 kernel and its identity manifest."""

import argparse
import hashlib
import json
import runpy
import struct
from pathlib import Path
from typing import NamedTuple

VERIFIER = runpy.run_path(str(Path(__file__).resolve().parents[3] / "toolchain/verify/amdgpu.py"))
TARGET = "gfx1030"
ENTRY = VERIFIER["GFX1030_ENTRY"]
EHDR = struct.Struct("<16sHHIQQQIHHHHHH")
PHDR = struct.Struct("<IIQQQQQQ")
SHDR = struct.Struct("<IIQQQQIIQQ")
SYM = struct.Struct("<IBBHQQ")
DYN = struct.Struct("<qQ")
PROGBITS, SYMTAB, STRTAB, DYNAMIC, NOBITS, DYNSYM = 1, 2, 3, 6, 8, 11


class Section(NamedTuple):
    name: int
    kind: int
    flags: int
    addr: int
    offset: int
    size: int
    link: int
    info: int
    align: int
    stride: int


class Symbol(NamedTuple):
    addr: int
    offset: int
    size: int


def bounded(offset, size, limit):
    if offset + size > limit:
        raise ValueError("ELF range out of bounds")


def string(elf, table, index):
    if table.kind != STRTAB or index >= table.size:
        raise ValueError("invalid string table reference")
    start = table.offset + index
    return elf[start : elf.index(b"\0", start, table.offset + table.size)]


def nonoverlapping(spans):
    end = 0
    for offset, size in sorted(spans):
        if offset < end:
            raise ValueError("overlapping ELF ranges")
        end = offset + size


def sections(elf):
    ident, kind, machine, version, entry, ph, sh, flags, ehsize, ps, pn, ss, sn, names = EHDR.unpack_from(elf)
    # ELF64, little endian, ELFOSABI_AMDGPU_HSA, ELFABIVERSION_AMDGPU_HSA_V5.
    if ident != b"\x7fELF\x02\x01\x01\x40\x03" + bytes(7) or (kind, machine, version, entry) != (3, 224, 1, 0):
        raise ValueError("expected linked AMDGPU HSA v5 ELF")
    # gfx1030 has neither XNACK nor SRAMECC feature bits.
    if flags != VERIFIER["ELF_MACH_FLAGS"][TARGET]:
        raise ValueError("expected gfx1030 ELF flags")
    if (ehsize, ps, ss) != (EHDR.size, PHDR.size, SHDR.size) or not pn or not names < sn or ph % 8 or sh % 8:
        raise ValueError("invalid ELF header tables")
    bounded(ph, pn * ps, len(elf))
    bounded(sh, sn * ss, len(elf))
    files = [(0, ehsize), (ph, pn * ps), (sh, sn * ss)]
    loads = []
    dynamic = []
    for i in range(pn):
        tag, mode, off, va, _, size, mem, align = PHDR.unpack_from(elf, ph + i * ps)
        bounded(off, size, len(elf))
        bounded(va, mem, 1 << 64)
        if align and (align & (align - 1) or (va - off) % align):
            raise ValueError("invalid segment alignment")
        if tag == 1:  # PT_LOAD
            if size > mem or mode not in (4, 5, 6):
                raise ValueError("invalid load segment")
            loads.append((va, off, size, mem, mode))
        elif tag == 2:  # PT_DYNAMIC must describe the exact table checked below.
            dynamic.append((va, off, size))
        elif tag not in (0, 4, 6, 0x6474E551, 0x6474E552):  # NULL, NOTE, PHDR, GNU_STACK, GNU_RELRO
            raise ValueError("unsupported program header")
    nonoverlapping((va, mem) for va, _, _, mem, _ in loads if mem)
    table = [Section(*SHDR.unpack_from(elf, sh + i * ss)) for i in range(sn)]
    if any(table[0]):
        raise ValueError("nonzero null section")
    for sec in table[1:]:
        # Allow only data, symbol/string tables, (GNU) hash, dynamic and notes.
        # In particular no REL, RELA, RELR or packed relocation sections.
        if sec.kind not in (PROGBITS, SYMTAB, STRTAB, 5, DYNAMIC, 7, NOBITS, DYNSYM, 0x6FFFFFF6):
            raise ValueError("relocation or unsupported section type")
        if sec.link >= sn or sec.align & (sec.align - 1) or (sec.align and sec.addr % sec.align):
            raise ValueError("invalid section link or alignment")
        if sec.kind != NOBITS:
            bounded(sec.offset, sec.size, len(elf))
            if sec.size:
                files.append((sec.offset, sec.size))
        if sec.kind == STRTAB and (not sec.size or elf[sec.offset] or elf[sec.offset + sec.size - 1]):
            raise ValueError("invalid ELF string table")
        if sec.flags & 2 and sec.size:  # SHF_ALLOC: file and virtual views must agree.
            for va, off, size, mem, mode in loads:
                delta = sec.addr - va
                if delta < 0 or delta + sec.size > mem:
                    continue
                if sec.kind != NOBITS and (sec.offset != off + delta or delta + sec.size > size):
                    continue
                if (sec.flags & 4 and mode != 5) or (sec.flags & 1 and mode != 6):
                    raise ValueError("inconsistent section permissions")
                break
            else:
                raise ValueError("unmapped allocated section")
    nonoverlapping(files)
    nonoverlapping((s.addr, s.size) for s in table if s.flags & 2 and s.size)
    if dynamic != [(s.addr, s.offset, s.size) for s in table if s.kind == DYNAMIC] or len(dynamic) > 1:
        raise ValueError("inconsistent dynamic segment")
    for sec in table:
        string(elf, table[names], sec.name)
    return table


def check_dynamic(elf, table, sec):
    strings = table[sec.link]
    if sec.stride != DYN.size or sec.size % DYN.size or strings.kind != STRTAB or not sec.flags & 2:
        raise ValueError("invalid dynamic table")
    # This image is never dynamically loaded. Accept lookup metadata only,
    # not dependencies, relocation tags, constructors or unknown extensions.
    expected = {5: strings.addr, 10: strings.size, 11: SYM.size}
    for other in table:
        if other.kind == DYNSYM:
            if other.link != sec.link:
                raise ValueError("inconsistent dynamic string tables")
            expected[6] = other.addr
        elif other.kind == 5:
            expected[4] = other.addr
        elif other.kind == 0x6FFFFFF6:
            expected[0x6FFFFEF5] = other.addr
    if 6 not in expected:
        raise ValueError("missing dynamic symbol table")
    for pos in range(sec.offset, sec.offset + sec.size, DYN.size):
        tag, value = DYN.unpack_from(elf, pos)
        if tag == 0:
            if any(memoryview(elf)[pos : sec.offset + sec.size]) or expected:
                raise ValueError("invalid dynamic table terminator")
            return
        if expected.pop(tag, None) != value:
            raise ValueError("dependency, relocation or invalid dynamic tag")
    raise ValueError("unterminated dynamic table")


def symbols(elf, table, sec, name):
    strings = table[sec.link]
    if sec.stride != SYM.size or sec.size % SYM.size or not 0 < sec.info <= sec.size // SYM.size:
        raise ValueError("invalid symbol table")
    if strings.kind != STRTAB or any(elf[sec.offset : sec.offset + SYM.size]):
        raise ValueError("invalid symbol strings or null symbol")
    descriptor = name + b".kd"
    found = {}
    for i in range(1, sec.size // SYM.size):
        index, info, other, section, addr, size = SYM.unpack_from(elf, sec.offset + i * SYM.size)
        label = string(elf, strings, index)
        if not section or (info < 16) != (i < sec.info):
            raise ValueError("undefined import or invalid symbol binding")
        selected = label == name or label == descriptor
        if section == 0xFFF1 and not selected:  # SHN_ABS assembler constants
            continue
        if section >= len(table):
            raise ValueError("invalid symbol section")
        source = table[section]
        delta = addr - source.addr
        if delta < 0 or delta + size > source.size:
            raise ValueError("symbol outside its section")
        if not selected:
            continue
        if label in found or source.kind != PROGBITS or other not in (0, 3):
            raise ValueError("duplicate or invalid kernel symbol")
        if label == name:
            if info != 0x12 or source.flags != 6 or addr % ENTRY or not size or size % 4:
                raise ValueError("expected aligned global function in executable text")
        elif info != 0x11 or source.flags != 2 or addr % 64 or size != 64:
            raise ValueError("expected aligned 64-byte global descriptor in read-only data")
        found[label] = Symbol(addr, source.offset + delta, size)
    if len(found) != 2:
        raise ValueError("missing kernel function or descriptor")
    return found[name], found[descriptor]


def pack(elf, symbol, objdump):
    # Unlike a standalone raw file, an ELF must select a known ISA profile.
    if symbol not in VERIFIER["GFX1030_SYMBOLS"]:
        raise ValueError(f"unsupported gfx1030 kernel symbol: {symbol}")
    if not Path(objdump).is_absolute():
        raise ValueError("--objdump must be an absolute path")
    name = symbol.encode("ascii")
    table = sections(elf)
    pairs = {}
    for sec in table:
        if sec.kind == DYNAMIC:
            check_dynamic(elf, table, sec)
        if sec.kind in (SYMTAB, DYNSYM):
            if sec.kind in pairs:
                raise ValueError("duplicate symbol table")
            pairs[sec.kind] = symbols(elf, table, sec, name)
    if len(set(pairs.values())) != 1:
        raise ValueError("missing or inconsistent symbol tables")
    code, desc = next(iter(pairs.values()))
    (relative,) = struct.unpack_from("<q", elf, desc.offset + 0x10)
    if desc.addr + relative != code.addr:
        raise ValueError("linked descriptor does not point at function")
    raw = bytearray(ENTRY + code.size)
    view = memoryview(elf)
    raw[:64] = view[desc.offset : desc.offset + desc.size]
    struct.pack_into("<q", raw, 0x10, ENTRY)
    raw[ENTRY:] = view[code.offset : code.offset + code.size]
    VERIFIER["verify_gfx1030"](raw, symbol, objdump)
    return raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare both outputs without writing")
    parser.add_argument("--objdump", required=True, help="absolute path to llvm-objdump")
    parser.add_argument("elf", type=Path)
    parser.add_argument("symbol")
    parser.add_argument("blob", type=Path)
    args = parser.parse_args()
    try:
        manifest = args.blob.with_suffix(".json")
        if len({path.resolve() for path in (args.elf, args.blob, manifest)}) != 3:
            raise ValueError("input, blob and manifest paths must be distinct")
        elf = args.elf.read_bytes()
        blob = pack(elf, args.symbol, args.objdump)
        identity = {
            "symbol": args.symbol,
            "target": TARGET,
            "elf_sha256": hashlib.sha256(elf).hexdigest(),
            "blob_sha256": hashlib.sha256(blob).hexdigest(),
        }
        record = (json.dumps(identity, indent=2, sort_keys=True) + "\n").encode()
        if args.check:
            if args.blob.read_bytes() != blob or manifest.read_bytes() != record:
                raise ValueError("blob or manifest does not match linked ELF and symbol")
        else:
            args.blob.write_bytes(blob)
            manifest.write_bytes(record)
    except (OSError, ValueError, struct.error) as error:
        parser.exit(1, f"mkblob: {error}\n")


if __name__ == "__main__":
    main()
