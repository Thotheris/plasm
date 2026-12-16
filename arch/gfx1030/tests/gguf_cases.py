"""Small, reversible edits to a sparse Qwen3 GGUF. Never copy the weights."""

from struct import pack, unpack_from

PAYLOAD = 633495552
HEADER_LIMIT = 64 << 20


def u32(n):
    return pack("<I", n)


def u64(n):
    return pack("<Q", n)


def count(data, at):
    return unpack_from("<Q", data, at)[0]


def header(model):
    size = model.stat().st_size - PAYLOAD
    if not 24 <= size <= HEADER_LIMIT:
        raise ValueError("model size outside Qwen3 profile")
    with model.open("rb") as src:
        prefix = src.read(24)
        # Two optional 32-byte records isolate duplicate-key detection from
        # missing required keys and leave tensor alignment unchanged.
        return b"".join(
            (
                prefix[:16],
                u64(count(prefix, 16) + 2),
                u64(16),
                b"fixture.test.one",
                u32(4),
                u32(0),
                u64(16),
                b"fixture.test.two",
                u32(4),
                u32(0),
                src.read(size - 24),
            )
        )


def after_string(h, name):
    key = name.encode("ascii")
    return h.index(u64(len(key)) + key) + 8 + len(key)


def mutations(h):
    """Yield (reason, file offset, replacement) for invalid GGUF files."""

    def after(name):
        return after_string(h, name)

    yield "magic", 0, b"X"
    yield "version", 4, u32(2)
    yield "64-bit tensor count", 8, u64(310 + (1 << 32))
    yield "64-bit metadata count", 16, u64(count(h, 16) + (1 << 32))
    yield "empty key", 24, u64(0)
    yield "overflowing key length", 24, b"\xff" * 8
    yield "duplicate metadata", 64, b"fixture.test.one"
    yield "unknown profile key", 32, b"qwen3."
    yield "nested array", 48, u32(9) + u32(9) + u64(1)
    yield "overflowing array size", 48, u32(9) + u32(12) + b"\xff" * 8
    yield "missing required metadata", after("general.file_type") - 1, b"X"
    yield "wrong integer type", after("qwen3.block_count"), u32(5)
    for key in (
        "general.file_type",
        "qwen3.context_length",
        "qwen3.block_count",
        "qwen3.embedding_length",
        "qwen3.feed_forward_length",
        "qwen3.attention.head_count",
        "qwen3.attention.head_count_kv",
        "qwen3.attention.key_length",
        "qwen3.attention.value_length",
        "qwen3.rope.freq_base",
        "qwen3.attention.layer_norm_rms_epsilon",
        "tokenizer.ggml.eos_token_id",
        "tokenizer.ggml.bos_token_id",
        "tokenizer.ggml.padding_token_id",
    ):
        yield key, after(key) + 4, u32(0)
    for key in ("general.architecture", "tokenizer.ggml.model", "tokenizer.ggml.pre"):
        yield key, after(key) + 12, b"X"
    for key in ("tokens", "merges", "token_type"):
        at = after("tokenizer.ggml." + key)
        yield key + " element type", at + 4, u32(4)
        yield key + " count", at + 8, u64(count(h, at + 8) + (1 << 32))

    tokens = after("tokenizer.ggml.tokens") + 16
    types = after("tokenizer.ggml.token_type") + 16
    merges = after("tokenizer.ggml.merges") + 16
    yield "empty token", tokens, u64(0)
    yield "overflowing token length", tokens, b"\xff" * 8
    yield "invalid token type", types, u32(7)
    for code, marker in enumerate(("<|endoftext|>", "<|im_start|>", "<|im_end|>"), 151643):
        yield marker + " type", types + code * 4, u32(1)
        yield marker + " spelling", after(marker) - 1, b"X"
    yield "empty merge", merges, u64(0)
    yield "oversized merge", merges, u64(4097)
    rule = merges + 8
    yield "no merge separator", h.index(b" ", rule, rule + count(h, merges)), b"X"
    yield "extra merge separator", rule, b" "

    emb = after("token_embd.weight")
    norm = after("output_norm.weight")
    yield "unknown tensor", emb - 1, b"X"
    yield "duplicate tensor", after("blk.1.attn_q.weight") - len("blk.1.attn_q.weight"), b"blk.0"
    yield "tensor rank", emb, u32(1)
    yield "Q8_0 width", emb + 4, u64(1023)
    yield "64-bit extent", emb + 12, u64((1 << 32) + 151936)
    yield "matrix type", emb + 20, u32(0)
    yield "norm type", norm + 12, u32(8)
    yield "unaligned tensor", emb + 24, u64(count(h, emb + 24) + 1)
    yield "offset overflow", emb + 24, u64((1 << 64) - 32)
    yield "span past payload", emb + 24, u64(PAYLOAD - 32)
    yield "overlapping spans", norm + 16, u64(count(h, emb + 24))
    # Reach the final block/element: the scale is a half every 34 bytes,
    # not a contiguous array, and the norm uses full-width floats.
    yield "nonfinite Q8_0 scale", len(h) + count(h, emb + 24) + (151936 * 32 - 1) * 34, pack("<H", 0x7C00)
    yield "nonfinite norm", len(h) + count(h, norm + 16) + 1023 * 4, u32(0x7FC00000)


def tokenizer_mutations(h):
    """Structurally valid GGUFs that must fail vocabulary/BPE initialization."""
    tokens = after_string(h, "tokenizer.ggml.tokens") + 16
    yield "missing byte spelling", tokens + 8, b'"'
    at = after_string(h, "tokenizer.ggml.merges") + 16
    yield "missing merge operand", at + 8, b"\x00"
    # Duplicate a complete rule, preserving all lengths and following offsets.
    seen = {}
    for _ in range(151387):
        n = count(h, at)
        at += 8
        if n in seen:
            yield "duplicate BPE pair", at, h[seen[n] : seen[n] + n]
            return
        seen[n] = at
        at += n
    raise ValueError("no two merge rules have equal byte length")
