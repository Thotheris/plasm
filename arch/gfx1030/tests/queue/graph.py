"""Check an unpublished Qwen3-0.6B token against the complete Session layout."""

EMBED, GEMV, NORM, ROPE, ATTENTION, ADD, SWIGLU, ARGMAX = range(8)
LAYERS, DIM, HIDDEN, VOCAB = 28, 1024, 3072, 151936
HEADS, KV_HEADS, WIDTH = 16, 8, 128
QUERY_SIZE, KV_SIZE = HEADS * WIDTH, KV_HEADS * WIDTH

# Float offsets. Only dead vectors may be reused: attention dies before the
# MLP, the MLP before logits, and the residual before Argmax's 129 words.
RESIDUAL, WORK, LOGITS = 0, DIM, 2 * DIM
QUERY, ATTENDED = LOGITS, LOGITS + QUERY_SIZE
GATE, UP = LOGITS, LOGITS + HIDDEN
CACHE = LOGITS + VOCAB


def validate(calls, weight_bytes, arena_floats):
    """Return (position, context) for one full or greedy batch, or raise RuntimeError."""
    full = 1 + LAYERS * 17 + 2
    if not isinstance(calls, (list, tuple)) or len(calls) not in (full, full + 1):
        raise RuntimeError("expected one complete token graph")
    if type(weight_bytes) is not int or type(arena_floats) is not int:
        raise RuntimeError("invalid model allocation sizes")
    context, remainder = divmod(arena_floats - CACHE, 2 * LAYERS * KV_SIZE)
    if remainder or not 1 <= context <= 2048:
        raise RuntimeError("invalid model arena or context")
    for index, call in enumerate(calls):
        if not isinstance(call, tuple) or len(call) != 9 or any(type(v) is not int or not 0 <= v < 2**32 for v in call):
            raise RuntimeError(f"invalid model call {index}")

    embedding, token = calls[0][4], calls[0][7]
    position = calls[6][7]  # First query RoPE; Embed.pos is the input token.
    if token >= VOCAB or position >= context:
        raise RuntimeError("token or cache position out of range")

    spans = []
    cursor = 0

    def expect(op, dst, x=0, y=0, *, w=0, n, m=0, pos=0, aux=0):
        nonlocal cursor
        call = calls[cursor]
        # GGUF permits arbitrary tensor order. Count the tied matrix once,
        # at the final GEMV, which must cover every row, not just this token.
        if op in (NORM, GEMV):
            w = call[4]
            size = 4 * n if op == NORM else n // 32 * 34 * m
            spans.append((w, size))
        if call != (op, dst, x, y, w, n, m, pos, aux):
            raise RuntimeError(f"unexpected model graph at call {cursor}: {call}")
        cursor += 1

    expect(EMBED, RESIDUAL, w=embedding, n=DIM, pos=token)
    stride = context * KV_SIZE
    for layer in range(LAYERS):
        keys = CACHE + 2 * layer * stride
        values = keys + stride
        key = keys + position * KV_SIZE
        value = values + position * KV_SIZE

        expect(NORM, WORK, RESIDUAL, n=DIM, m=1)
        expect(GEMV, QUERY, WORK, n=DIM, m=QUERY_SIZE)
        expect(GEMV, key, WORK, n=DIM, m=KV_SIZE)
        expect(GEMV, value, WORK, n=DIM, m=KV_SIZE)
        for vector, heads in ((QUERY, HEADS), (key, KV_HEADS)):
            expect(NORM, vector, vector, n=WIDTH, m=heads)
            expect(ROPE, vector, vector, n=WIDTH, m=heads, pos=position)
        expect(ATTENTION, ATTENDED, QUERY, keys, w=values, n=WIDTH, m=HEADS, pos=position, aux=KV_HEADS)
        expect(GEMV, WORK, ATTENDED, n=QUERY_SIZE, m=DIM)
        expect(ADD, RESIDUAL, RESIDUAL, WORK, n=DIM)

        expect(NORM, WORK, RESIDUAL, n=DIM, m=1)
        expect(GEMV, GATE, WORK, n=DIM, m=HIDDEN)
        expect(GEMV, UP, WORK, n=DIM, m=HIDDEN)
        expect(SWIGLU, GATE, GATE, UP, n=HIDDEN)
        expect(GEMV, WORK, GATE, n=HIDDEN, m=DIM)
        expect(ADD, RESIDUAL, RESIDUAL, WORK, n=DIM)

    expect(NORM, WORK, RESIDUAL, n=DIM, m=1)
    if calls[cursor][4] != embedding:
        raise RuntimeError("final projection not tied to embedding")
    expect(GEMV, LOGITS, WORK, n=DIM, m=VOCAB)
    if len(calls) == full + 1:
        expect(ARGMAX, RESIDUAL, LOGITS, n=VOCAB, m=128)

    # As in the loader, all 310 tensor sizes are multiples of 32 bytes;
    # exact partition proves alignment, containment and absence of aliases.
    spans.sort()
    end = 0
    for offset, size in spans:
        if offset != end:
            raise RuntimeError(f"overlapping or missing model weights at byte {offset}")
        end += size
    if end != weight_bytes:
        raise RuntimeError("model weight payload size mismatch")
    return position, context
