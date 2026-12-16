// Included by lifecycle.c only in the offline N4 driver. All packet addresses
// must match the driver's live BO ledger before the CPU consumer follows them.
#pragma once

extern int vram_main(int, char **);
extern const unsigned char gfx_vram_blob[], gfx_vram_end[];
extern const int gfx_render_fd;

static uint64_t consumed, first_seq;
static unsigned rounds, wraps, invalidations;

static enum fault vram_fault(void) {
    static const char *const names[] = {
        [VR_MAP] = "map", [VR_PLACEMENT] = "placement", [VR_RANGE] = "range",
        [VR_DIRECT] = "direct", [VR_COPY] = "copy", [VR_GUARD] = "guard",
        [VR_TICKET] = "ticket", [VR_TIMEOUT] = "timeout", [VR_WRAP] = "wrap",
        [VR_TEARDOWN] = "teardown", [VR_HDP_MAP] = "hdp-map", [VR_HDP_TOKEN] = "hdp-token",
    };
    const char *name = getenv("N4_FIXTURE_FAULT");
    if (!name) return NORMAL;
    for (enum fault f = VR_MAP; f <= VR_HDP_TOKEN; f++) {
        if (!strcmp(name, names[f])) return f;
    }
    assert(!"unknown VRAM fixture fault");
}

// Ordinary fixture RAM only. Alternate poison and zero independently for
// each direction, so neither drain can stand in for the other.
static void check_hdp_page(bool flushed) {
    const struct bo *bo = &dev.bos[INTERNAL];
    assert(dev.count >= VR_USER && bo->handle && bo->cpu && !bo->gpu);
    assert(bo->va == gfx_hdp && bo->flags == hdp_flags && bo->offset == hdp_token);
    const unsigned char *page = (const unsigned char *)bo->va;
    for (unsigned i = 0; i < PAGE; i++) assert(page[i] == (flushed && i < 4 ? 0 : 0xcc));
}

void n4_check_invalidation(void) {
    assert(rounds == invalidations + 1 && dev.queue && gfx_state == 1);
    check_hdp_page(true);
    invalidations++;
    if (rounds < 192) memset((void *)gfx_hdp, 0xcc, 4);
}

static void check_hdp_teardown(void) {
    assert(rounds == invalidations);
    if (dev.fault == VR_HDP_MAP || dev.fault == VR_HDP_TOKEN) {
        assert(!gfx_hdp && dev.count == INTERNAL);
    } else if (rounds == 192) {
        check_hdp_page(true);
    }
}

int n4_residency(uint64_t *resident_kib, uint64_t *requested_kib) {
    assert(dev.queue && dev.vm && gfx_render_fd == DRM);
    check_hdp_page(dev.count > VR_USER);
    uint64_t kib = 0;
    for (unsigned i = 0; i < dev.count; i++) {
        const struct bo *bo = &dev.bos[i];
        if (bo->gpu && (bo->flags & vram)) kib += bo->bytes / 1024;
    }
    *requested_kib = kib;
    *resident_kib = kib - (dev.fault == VR_PLACEMENT && dev.count > VR_USER);
    return 0;
}

static uint64_t mapped(unsigned slot, const struct kfd_buffer *buffer,
                       uint64_t bytes, uint32_t flags) {
    const struct bo *bo = &dev.bos[VR_USER + slot];
    check_bo(bo->va, (bytes + PAGE - 1) & -(uint64_t)PAGE, flags);
    assert(bo->cpu && buffer->size == bytes);
    assert(buffer->va == bo->va && (uintptr_t)buffer->cpu == bo->va);
    return bo->va;
}

static void transfer(struct stream *s, uint64_t image, unsigned ordinal,
                     uint64_t src, uint64_t dst, unsigned bytes) {
    const uint32_t *start = s->next;
    unsigned groups = bytes == 256 ? 1 : bytes == PAGE ? 16 : 64;
    decode_grid(s, image, gfx_args + (ordinal - 1) * 64, gfx_signal + 64, ordinal, groups);
    assert(s->next == start + DISPATCH_DW);
    uint32_t *ticket = (uint32_t *)pair(start + 3);
    assert(*ticket == ordinal - 1);
    *ticket = start[5];
    assert(*ticket == start[12]);

    const uint32_t *args = (const uint32_t *)pair(s->next - 7);
    assert(pair(args) == src && pair(args + 2) == dst);
    assert(args[8] == bytes / (256 * groups) && args[9] == 256 * groups);
    assert(args[11] == (ordinal == 1 ? 0xa53cc35au : 0));
    for (unsigned i = 4; i < 16; i++) {
        if (i != 8 && i != 9 && i != 11) assert(!args[i]);
    }

    // Execute the actual shader addressing, not the host's expected formula.
    // The second dispatch reads the first one's stores through its own record.
    const uint32_t *in = (const uint32_t *)pair(args);
    uint32_t *out = (uint32_t *)pair(args + 2);
    for (unsigned n = 0; n < args[8]; n++) {
        for (unsigned thread = 0; thread < 64 * s->next[-4]; thread++) {
            unsigned i = n * (args[9] / 4) + thread;
            out[i] = in[i] ^ args[11];
        }
    }
}

static void consume_vram(void) {
    enum { CAP = RING / 4, BATCH = 2 * DISPATCH_DW + FENCE_DW, MAX_BYTES = 1 << 20 };
    const struct kfd_ioctl_create_queue_args *q = &dev.created;
    assert(dev.queue && dev.doorbell && dev.count == VR_USER + 4 && rounds < 192);
    assert(rounds == invalidations);
    check_hdp_page(true);
    assert(gfx_seq == first_seq + rounds && gfx_doorbell == (uintptr_t)&bells[BELL]);
    const uint32_t *ring = (const uint32_t *)q->ring_base_address;
    uint32_t *rptr = (uint32_t *)q->read_pointer_address;
    unsigned offset = consumed % CAP;
    assert(*rptr == offset);
    unsigned pad = CAP - offset < 144 ? CAP - offset : 0;
    uint64_t tail = consumed + pad + BATCH, bell;
    memcpy(&bell, &bells[BELL], sizeof bell);
    assert(gfx_tail == tail && *(uint64_t *)q->write_pointer_address == tail && bell == tail);
    if (pad) {
        assert(pad == 70 && rounds == 33 * (wraps + 1));
        for (unsigned i = offset; i < CAP; i++) assert(ring[i] == NOP_PAD);
        wraps++;
        offset = 0;
    }
    struct stream s = {ring + offset, ring + offset, ring + offset + BATCH};
    check_bo(gfx_signal, PAGE, gtt);
    check_bo(gfx_args, 512 * 64, gtt);
    assert(gfx_signal != q->write_pointer_address && !*(uint64_t *)gfx_signal);
    uint64_t blob = (uintptr_t)gfx_vram_end - (uintptr_t)gfx_vram_blob;
    uint64_t image = mapped(0, &vram_image, blob + KFD_CODE_GUARD, gtt | exec);
    assert(!memcmp((void *)image, gfx_vram_blob, blob));
    for (unsigned i = 0; i < KFD_CODE_GUARD; i++) assert(!*(unsigned char *)(image + blob + i));

    unsigned bytes = rounds < 64 ? 256 : rounds < 128 ? PAGE : MAX_BYTES;
    const struct kfd_buffer *buffers[] = {&vram_weights, &vram_arena, &vram_copy};
    uint64_t payload[3];
    uint32_t seed = ((rounds >> 1) * 0x10204081u) ^ ((rounds & 1) ? UINT32_MAX : 0);
    for (unsigned i = 0; i < 3; i++) {
        uint32_t flags = i == 2 ? gtt : vram | visible;
        payload[i] = mapped(i + 1, buffers[i], MAX_BYTES + 2 * PAGE, flags) + PAGE;
        const uint32_t *base = (const uint32_t *)(payload[i] - PAGE);
        for (unsigned j = 0; j < PAGE / 4; j++) {
            assert(base[j] == 0xa5a5a5a5 && base[(PAGE + bytes) / 4 + j] == 0xa5a5a5a5);
        }
        for (unsigned j = 0; j < bytes / 4; j++) {
            assert(base[PAGE / 4 + j] == (i ? 0xa5a5a5a5 : (j * 0x9e3779b9u) ^ seed));
        }
    }
    transfer(&s, image, 1, payload[0], payload[1], bytes);
    transfer(&s, image, 2, payload[1], payload[2], bytes);
    const uint32_t *release = s.next;
    decode_fence(&s, gfx_signal, gfx_seq);
    assert(release[5] && release[6]);
    if (dev.fault == VR_DIRECT) *(unsigned char *)payload[1] ^= 1;
    if (dev.fault == VR_COPY) *(unsigned char *)(payload[2] + bytes - 1) ^= 1;
    if (dev.fault == VR_GUARD) *(unsigned char *)(payload[1] + bytes) ^= 1;
    if (dev.fault == VR_TICKET) *(uint32_t *)(gfx_signal + 64) = 1;
    if (!(dev.fault == VR_WRAP && pad)) *rptr = tail % CAP;
    consumed = tail;
    rounds++;
    memset((void *)gfx_hdp, 0xcc, 4);
    if (dev.fault != VR_TIMEOUT) *(uint64_t *)pair(release + 3) = pair(release + 5);
}
