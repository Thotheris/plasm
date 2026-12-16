"""Generate the native Qwen2 splitter's property pages using build-host PCRE2."""

import argparse
import ctypes as C
import hashlib
from pathlib import Path

UNICODE = b"17.0.0"
PROPERTY_SHA256 = "379df5c9127275486544e0223f1928d54f719b5e0d62c107602f21e6fc95dfa4"
CONFIG_UNICODE_VERSION = 10
UTF = 0x00080000
UCP = 0x00020000
NO_UTF_CHECK = 0x40000000
NOMATCH = -1


def properties():
    lib = C.CDLL("libpcre2-8.so.0")
    ptr, size, uint = C.c_void_p, C.c_size_t, C.c_uint32

    def bind(name, result, *args):
        func = getattr(lib, f"pcre2_{name}_8")
        func.restype = result
        func.argtypes = args
        return func

    config = bind("config", C.c_int, uint, ptr)
    compile_re = bind("compile", ptr, C.c_char_p, size, uint, C.POINTER(C.c_int), C.POINTER(size), ptr)
    free_re = bind("code_free", None, ptr)
    create = bind("match_data_create_from_pattern", ptr, ptr, ptr)
    free = bind("match_data_free", None, ptr)
    match = bind("match", C.c_int, ptr, C.c_char_p, size, size, uint, ptr, ptr)
    vector = bind("get_ovector_pointer", C.POINTER(size), ptr)

    version = C.create_string_buffer(32)
    if config(CONFIG_UNICODE_VERSION, version) < 0 or version.value != UNICODE:
        raise SystemExit(f"need PCRE2 Unicode {UNICODE!r}, found {version.value!r}")

    # Match runs, not individual scalars. The highest participating capture
    # (return value minus one) is the class; unmatched slots stay zero.
    pattern = rb"(\p{L}+)|(\p{N}+)|(\s+)"
    error, offset = C.c_int(), size()
    code = compile_re(pattern, len(pattern), UTF | UCP, C.byref(error), C.byref(offset), None)
    if not code:
        raise SystemExit(f"PCRE2 compilation error {error.value} at {offset.value}")
    data = create(code, None)
    try:
        if not data:
            raise MemoryError("PCRE2 match data")
        bounds = vector(data)
        table = bytearray(0x110000)
        # Fixed-width UTF-8 subjects give a direct byte offset -> scalar index.
        # Skip surrogates; Python emits valid UTF-8, so omit repeated checks.
        ranges = [(0, 0x80, 1), (0x80, 0x800, 2), (0x800, 0xD800, 3), (0xE000, 0x10000, 3), (0x10000, len(table), 4)]
        for low, high, width in ranges:
            for base in range(low, high, 65536):
                block = range(base, min(base + 65536, high))
                text = "".join(map(chr, block)).encode("utf-8")
                pos = 0
                while pos < len(text):
                    rc = match(code, text, len(text), pos, NO_UTF_CHECK, data, None)
                    if rc == NOMATCH:
                        break
                    if rc not in (2, 3, 4):
                        raise SystemExit(f"unexpected Unicode match result {rc}")
                    start = base + bounds[0] // width
                    pos = bounds[1]
                    end = base + pos // width
                    table[start:end] = bytes([rc - 1]) * (end - start)
        return table
    finally:
        free(data)
        free_re(code)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    table = properties()
    digest = hashlib.sha256(table).hexdigest()
    if digest != PROPERTY_SHA256:
        raise SystemExit(f"unexpected PCRE2 property SHA256: {digest}")

    # Intern identical 256-scalar pages. Page zero always covers Latin-1.
    pages = {}
    indices = []
    for start in range(0, len(table), 256):
        page = bytes(table[start : start + 256])
        indices.append(pages.setdefault(page, len(pages)))
    with args.output.open("w", encoding="ascii") as out:
        print(f"; Unicode {UNICODE.decode()} properties SHA256 {digest}", file=out)
        print("page_index:", file=out)
        for i in range(0, len(indices), 16):
            print("    dw " + ",".join(map(str, indices[i : i + 16])), file=out)
        print("page_data:", file=out)
        for page in pages:
            for i in range(0, 256, 32):
                print("    db " + ",".join(map(str, page[i : i + 32])), file=out)


if __name__ == "__main__":
    main()
