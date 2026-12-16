"""Exercise both blob CLIs against linked diagnostic and dense kernels, never a device."""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

ARCH = Path(__file__).resolve().parents[1]
BUILD = ARCH / "build"
PACK = ARCH / "tools/mkblob.py"
VERIFY = ARCH / "../../toolchain/verify/amdgpu.py"
SHDR = struct.Struct("<IIQQQQIIQQ")
SYM = struct.Struct("<IBBHQQ")


def symbols(elf, name):
    """Find all copies in the linked fixture so mutations don't just create a table disagreement."""
    start = struct.unpack_from("<Q", elf, 40)[0]
    count = struct.unpack_from("<H", elf, 60)[0]
    sections = [SHDR.unpack_from(elf, start + i * SHDR.size) for i in range(count)]
    for table in sections:
        if table[1] not in (2, 11):  # SHT_SYMTAB, SHT_DYNSYM
            continue
        strings = sections[table[6]][4]
        for pos in range(table[4], table[4] + table[5], SYM.size):
            key, _, _, index, va, size = SYM.unpack_from(elf, pos)
            if elf.startswith(name + b"\0", strings + key):
                section = sections[index]
                yield pos, section[4] + va - section[3], size, va


def cli(script, *args):
    return subprocess.run(
        [sys.executable, "-I", script, *args], cwd=ARCH, capture_output=True, text=True, check=False, timeout=15
    )


class BlobTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.elf = (BUILD / "k_index.so").read_bytes()
        cls.raw = (BUILD / "k_index.bin").read_bytes()
        cls.manifest = json.loads((BUILD / "k_index.json").read_text())
        cls.code = list(symbols(cls.elf, b"k_index"))
        cls.kd = list(symbols(cls.elf, b"k_index.kd"))

    def setUp(self):
        tmp = tempfile.TemporaryDirectory(dir=BUILD)
        self.addCleanup(tmp.cleanup)
        self.source = Path(tmp.name) / "k_index.so"
        self.blob = self.source.with_suffix(".bin")
        self.meta = self.source.with_suffix(".json")
        self.source.write_bytes(self.elf)

    def pack(self, *flags, tool=None):
        return cli(PACK, "--objdump", tool or OBJDUMP, *flags, self.source, "k_index", self.blob)

    def write_manifest(self, **changes):
        record = json.dumps({**self.manifest, **changes}, indent=2, sort_keys=True)
        self.meta.write_text(record + "\n")

    def verify(self, raw, *, arch="gfx1030", skip=256, tool=None):
        candidate = self.source.with_name("verify.bin")
        candidate.write_bytes(raw)
        return cli(VERIFY, "--arch", arch, "--skip-desc", str(skip), "--objdump", tool or OBJDUMP, candidate)

    def assertAccepted(self, result):
        self.assertEqual(result.returncode, 0, result.stdout + result.stderr)

    def assertRejected(self, result):
        self.assertGreater(result.returncode, 0, result.stdout + result.stderr)
        self.assertNotIn("Traceback (most recent call last)", result.stderr)

    def reject_elf(self, data, *, tool=None):
        self.source.write_bytes(data)
        self.assertRejected(self.pack(tool=tool))
        self.assertFalse(self.blob.exists())
        self.assertFalse(self.meta.exists())

    def reject_decode(self, elf, raw, *, tool=None):
        self.assertRejected(self.verify(raw, tool=tool))
        self.reject_elf(elf, tool=tool)
        # Give --check a matching extraction and identity, not a stale hash or missing file.
        self.blob.write_bytes(raw)
        self.write_manifest(elf_sha256=hashlib.sha256(elf).hexdigest(), blob_sha256=hashlib.sha256(raw).hexdigest())
        self.assertRejected(self.pack("--check", tool=tool))
        self.blob.unlink()
        self.meta.unlink()

    def test_round_trip(self):
        _, kd, size, kd_va = self.kd[0]
        _, code, length, code_va = self.code[0]
        self.assertEqual(size, 64)
        self.assertEqual(struct.unpack_from("<q", self.elf, kd + 16)[0], code_va - kd_va)
        desc = bytearray(self.elf[kd : kd + size])
        struct.pack_into("<q", desc, 16, 256)
        self.assertEqual(self.raw, desc + bytes(192) + self.elf[code : code + length])
        self.assertEqual(self.manifest["target"], "gfx1030")
        self.assertEqual(self.manifest["symbol"], "k_index")
        self.assertEqual(self.manifest["elf_sha256"], hashlib.sha256(self.elf).hexdigest())
        self.assertEqual(self.manifest["blob_sha256"], hashlib.sha256(self.raw).hexdigest())
        result = self.pack()
        self.assertAccepted(result)
        self.assertEqual(result.stdout, "")
        self.assertEqual(self.blob.read_bytes(), self.raw)
        self.assertEqual(json.loads(self.meta.read_text()), self.manifest)
        self.write_manifest()
        result = self.pack("--check")
        self.assertAccepted(result)
        self.assertEqual(result.stdout, "")
        self.assertAccepted(self.verify(self.raw))

    def test_manifest_binding(self):
        self.blob.write_bytes(self.raw)
        for field in ("target", "symbol", "elf_sha256", "blob_sha256"):
            with self.subTest(field=field):
                value = {"target": "gfx1036", "symbol": "k_other"}.get(field, "0" * 64)
                self.write_manifest(**{field: value})
                self.assertRejected(self.pack("--check"))
        # Updating the blob and its digest together must not bypass re-extraction.
        changed = self.raw[:-4] + struct.pack("<II", 0xBF800000, 0xBF810000)
        self.blob.write_bytes(changed)
        self.write_manifest(blob_sha256=hashlib.sha256(changed).hexdigest())
        self.assertRejected(self.pack("--check"))
        self.assertEqual(self.blob.read_bytes(), changed)

    def test_elf_identity_and_bounds(self):
        for field, offset, value in (
            ("magic", 0, 0),
            ("OS ABI", 7, 0),
            ("code object version", 8, 2),
            ("relocatable", 16, 1),
            ("machine", 18, 62),
            ("gfx1201", 48, 0x4E),
        ):
            with self.subTest(field=field):
                elf = bytearray(self.elf)
                elf[offset] = value
                self.reject_elf(elf)
        self.reject_elf(self.elf[:48])
        self.reject_elf(self.elf[:-1])

    def test_symbol_extents(self):
        for field, copies, offset, fmt, value in (
            ("not a function", self.code, 4, "B", 0x11),
            ("undefined", self.code, 6, "H", 0),
            ("outside section", self.code, 8, "Q", 2**64 - 4),
            ("empty", self.code, 16, "Q", 0),
            ("partial dword", self.code, 16, "Q", self.code[0][2] - 1),
            ("overflow", self.code, 16, "Q", 2**64 - 4),
            ("short descriptor", self.kd, 16, "Q", 60),
            ("descriptor before section", self.kd, 8, "Q", 0),
        ):
            with self.subTest(field=field):
                elf = bytearray(self.elf)
                for pos, *_ in copies:
                    struct.pack_into("<" + fmt, elf, pos + offset, value)
                self.reject_elf(elf)

    def test_outstanding_relocation(self):
        # Add SHT_RELA pointing at the first instruction, leaving existing tables intact.
        start = struct.unpack_from("<Q", self.elf, 40)[0]
        count = struct.unpack_from("<H", self.elf, 60)[0]
        symtab = next(i for i in range(count) if SHDR.unpack_from(self.elf, start + i * SHDR.size)[1] == 2)
        pos, _, _, va = self.code[0]
        text = SYM.unpack_from(self.elf, pos)[3]
        elf = bytearray(self.elf)
        rela = len(elf)
        elf.extend(struct.pack("<QQq", va, 13, 0))  # R_AMDGPU_RELATIVE64
        struct.pack_into("<Q", elf, 40, len(elf))
        struct.pack_into("<H", elf, 60, count + 1)
        elf.extend(self.elf[start : start + count * SHDR.size])
        elf.extend(SHDR.pack(0, 4, 0, 0, rela, 24, symtab, text, 8, 24))
        self.reject_elf(elf)

    def test_descriptor_in_both_formats(self):
        for field, offset, mask in (
            ("LDS", 0, 1),
            ("private segment", 4, 1),
            ("kernarg size", 8, 4),
            ("entry", 16, 4),
            ("entry sign", 23, 128),
            ("RSRC3", 44, 16),
            ("VGPR allocation", 48, 1),
            ("SGPR allocation", 48, 64),
            ("scratch enable", 52, 1),
            ("user SGPR count", 52, 2),
            ("group X", 52, 128),
            ("group Y", 53, 1),
            ("local Y", 53, 8),
            ("kernarg pointer", 56, 8),
            ("Wave32", 57, 4),
        ):
            with self.subTest(field=field):
                elf = bytearray(self.elf)
                elf[self.kd[0][1] + offset] ^= mask
                self.reject_elf(elf)
                raw = bytearray(self.raw)
                raw[offset] ^= mask
                self.assertRejected(self.verify(raw))

    def test_raw_contract(self):
        self.assertRejected(self.verify(self.raw, arch="gfx9999"))
        self.assertRejected(self.verify(self.raw, skip=252))
        self.assertRejected(self.verify(self.raw[:64] + b"\x01" + self.raw[65:]))
        for name, data in (
            ("truncated descriptor", self.raw[:63]),
            ("empty code", self.raw[:256]),
            ("partial dword", self.raw[:-1]),
            ("missing terminator", self.raw[:-4]),
            ("replaced terminator", self.raw[:-4] + struct.pack("<I", 0xBF800000)),
            ("trailing instruction", self.raw + struct.pack("<I", 0xBF800000)),
            ("invalid opcode", self.raw[:-4] + b"\xff" * 4 + self.raw[-4:]),
            ("embedded s_code_end", self.raw[:-4] + struct.pack("<I", 0xBF9F0000) + self.raw[-4:]),
        ):
            with self.subTest(case=name):
                self.assertRejected(self.verify(data))

    def test_self_contained_code(self):
        # Replace the single-dword wait before s_endpgm without changing symbol extents
        # or introducing relocations. SOP encodings: LLVM test/MC/AMDGPU/gfx10_asm_sop.s.
        _, start, length, _ = self.code[0]
        for case, word in (
            ("s_branch to first byte past function", 0xBF820001),
            ("s_cbranch_scc0 to terminator", 0xBF840000),
            ("s_cbranch_scc1 to terminator", 0xBF850000),
            ("s_call_b64", 0xBB000000),
            ("s_getpc_b64", 0xBE801F00),
            ("s_setpc_b64", 0xBE802000),
            ("s_swappc_b64", 0xBE802102),
            ("early s_endpgm", 0xBF810000),
            ("s_code_end", 0xBF9F0000),
            ("invalid opcode", 0xFFFFFFFF),
        ):
            with self.subTest(case=case):
                elf = bytearray(self.elf)
                struct.pack_into("<I", elf, start + length - 8, word)
                raw = self.raw[:256] + elf[start : start + length]
                self.reject_decode(elf, raw)

    def test_vram_branch_boundaries(self):
        # Replace the last wait in the straight-line fixture with SOPP.
        # Its first instruction is a two-dword s_load_dwordx2.
        candidate = self.source.with_name("k_vram.bin")
        raw = bytearray(self.raw)
        next_pc = len(raw) - 256 - 4
        for target in (0, next_pc, -4, 4, next_pc + 4):
            with self.subTest(target=target):
                struct.pack_into("<hH", raw, len(raw) - 8, (target - next_pc) // 4, 0xBF85)
                candidate.write_bytes(raw)
                result = cli(VERIFY, "--arch", "gfx1030", "--skip-desc", "256", "--objdump", OBJDUMP, candidate)
                if target in (0, next_pc):
                    self.assertAccepted(result)
                else:
                    self.assertRejected(result)
                    self.assertIn("branch target", result.stderr)

    def test_dense_profile_binding(self):
        # Raw verification must also work under an unrelated temporary filename.
        raw = (BUILD / "k_add.bin").read_bytes()
        self.assertAccepted(self.verify(raw))
        self.assertEqual(struct.unpack_from("<I", raw, 48)[0], 0x60AC0003)
        changed = bytearray(raw)
        changed[48] ^= 1
        self.assertRejected(self.verify(changed))
        oversized = raw[:-4] + struct.pack("<I", 0xBF800000) * ((4096 - len(raw)) // 4 + 1) + raw[-4:]
        self.assertRejected(self.verify(oversized))

        # Each alternate allocation is itself legal, but not for this ELF symbol.
        for symbol, allocation in (("k_index", 3), ("k_vram", 3), ("k_add", 0)):
            with self.subTest(symbol=symbol):
                elf = bytearray((BUILD / f"{symbol}.so").read_bytes())
                _, kd, _, _ = next(symbols(elf, symbol.encode() + b".kd"))
                elf[kd + 48] = allocation
                self.source.write_bytes(elf)
                result = cli(PACK, "--objdump", OBJDUMP, self.source, symbol, self.blob)
                self.assertRejected(result)
                self.assertIn("wrong gfx1030 allocation", result.stderr)
                self.assertFalse(self.blob.exists())

    def test_dense_instruction_limits(self):
        raw = bytearray((BUILD / "k_add.bin").read_bytes())
        # SMEM SDATA[12:6] names the first register of the destination tuple.
        load = struct.unpack_from("<I", raw, 256)[0]
        struct.pack_into("<I", raw, 256, (load & ~(127 << 6)) | (48 << 6))
        result = self.verify(raw)
        self.assertRejected(result)
        self.assertIn("register outside", result.stderr)
        struct.pack_into("<I", raw, 256, load)

        # Replace the one-dword wait after the two SMEM argument loads.
        for word in (
            0x8F2F8602,  # s_lshl_b32 s47, s2, 6
            0x343E0282,  # v_lshlrev_b32 v31, 2, v1
        ):
            struct.pack_into("<I", raw, 256 + 16, word)
            self.assertAccepted(self.verify(raw))
        for case, word in (
            ("s48", 0x8F308602),
            ("v32", 0x34400282),
            ("s_getpc_b64", 0xBE801F00),
            ("s_setpc_b64", 0xBE802000),
            ("s_call_b64", 0xBB000000),
            ("s_cbranch_scc0", 0xBF840000),
        ):
            with self.subTest(case=case):
                struct.pack_into("<I", raw, 256 + 16, word)
                self.assertRejected(self.verify(raw))

    def test_dense_branch_boundaries(self):
        raw = bytearray((BUILD / "k_add.bin").read_bytes())
        elf = bytearray((BUILD / "k_add.so").read_bytes())
        _, code, length, _ = next(symbols(elf, b"k_add"))
        # Target +4 is inside the first s_load_dwordx4. No relocation or
        # symbol extent changes: both tools must reject on decode alone.
        for opcode in (0xBF82, 0xBF85):
            for target in (0, 24, -4, 4, length):
                with self.subTest(opcode=opcode, target=target):
                    branch = struct.pack("<hH", (target - 20) // 4, opcode)
                    raw[256 + 16 : 256 + 20] = branch
                    result = self.verify(raw)
                    if target in (0, 24):
                        self.assertAccepted(result)
                    else:
                        self.assertRejected(result)
                        self.assertIn("branch target", result.stderr)
                    if target == 4:
                        elf[code + 16 : code + 20] = branch
                        self.source.write_bytes(elf)
                        result = cli(PACK, "--objdump", OBJDUMP, self.source, "k_add", self.blob)
                        self.assertRejected(result)
                        self.assertIn("branch target", result.stderr)
                        self.assertFalse(self.blob.exists())

    def test_objdump_failures(self):
        # Forward to the real tool, then independently corrupt its output or exit status.
        wrapper = self.source.with_name("objdump")
        self.reject_decode(self.elf, self.raw, tool=wrapper)
        wrapper.write_text(
            f"#!{sys.executable} -I\n"
            "import subprocess, sys\n"
            "from pathlib import Path\n"
            f"out = subprocess.check_output([{str(OBJDUMP)!r}, *sys.argv[1:]], text=True)\n"
            "lines = out.splitlines(keepends=True)\n"
            "instructions = [i for i, line in enumerate(lines) if '//' in line]\n"
            "mode = Path(__file__).name\n"
            "if mode == 'objdump-gap':\n"
            "    del lines[instructions[1]]\n"
            "    Path(__file__).with_suffix('.removed').touch()\n"
            "elif mode == 'objdump-warning':\n"
            "    print('partial decode', file=sys.stderr)\n"
            "elif mode == 'objdump-altered':\n"
            "    i = instructions[-1]\n"
            "    lines[i] = lines[i].rstrip()[:-8] + 'BF800000\\n'\n"
            "sys.stdout.writelines(lines)\n"
            "sys.exit(1 if mode == 'objdump-fail' else 0)\n"
        )
        wrapper.chmod(0o700)
        self.assertAccepted(self.verify(self.raw, tool=wrapper))
        self.reject_elf(self.elf, tool=wrapper.relative_to(ARCH))
        for mode in ("gap", "altered", "fail", "warning"):
            with self.subTest(mode=mode):
                wrapper = wrapper.rename(wrapper.with_name(f"objdump-{mode}"))
                self.reject_decode(self.elf, self.raw, tool=wrapper)
        self.assertTrue(wrapper.with_name("objdump-gap.removed").exists())


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--objdump", required=True)
    args, remaining = parser.parse_known_args()
    OBJDUMP = args.objdump
    unittest.main(argv=[sys.argv[0], *remaining])
