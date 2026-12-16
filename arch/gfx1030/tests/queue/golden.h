// Offline gfx1030 decoder. Independent of the NASM definitions. Source pins:
// Linux v7.3 c03c1a14507dfaf8b856c2608f9ac216021fc222: AMD gc_10_3_0_offset.h,
// kfd_mqd_manager_v10.c. Mesa 26.3.1 fec8830e9c94b1d67f3d8469467d5529fb2978cd:
// src/amd/registers/{gfx103,pkt3}.json, common/{sid.h,ac_cmdbuf.h,
// ac_cmdbuf_cp.c,ac_barrier.c}, radeonsi/gfx/si_compute.c. No GPU input.
#pragma once

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

struct stream {
    const uint32_t *start, *next, *end;
};

// sid.h PKT3: [31:30] type, [29:16] following DW minus one, [15:8]
// opcode. The entire low byte must be zero except compute shader bit 1
// on SH writes and DISPATCH_DIRECT; no predication or unknown flags.
static void packet(struct stream *s, unsigned op, unsigned flags,
                   const uint32_t *payload, size_t words)
{
    if (s->next == s->end) {
        fprintf(stderr, "missing packet %#x\n", op);
        exit(1);
    }
    uint32_t h = *s->next++;
    size_t count = ((h >> 16) & 0x3fff) + 1;
    if (h >> 30 != 3 || ((h >> 8) & 0xff) != op || (h & 0xff) != flags ||
        count != words || count > (size_t)(s->end - s->next)) {
        fprintf(stderr, "DW %td: header %#x, expected type 3 op %#x flags %#x, %zu payload DW\n",
                s->next - s->start - 1, h, op, flags, words);
        exit(1);
    }
    for (size_t i = 0; i < count; i++, s->next++) {
        if (*s->next != payload[i]) {
            fprintf(stderr, "DW %td (op %#x, payload %zu): got %#x, expected %#x\n",
                    s->next - s->start, op, i, *s->next, payload[i]);
            exit(1);
        }
    }
}

#define EXPECT(op, flags, ...) do {                                      \
    const uint32_t data[] = {__VA_ARGS__};                               \
    packet(s, op, flags, data, sizeof(data) / sizeof(*data));             \
} while (0)
#define LO_HI(x) (uint32_t)(x), (uint32_t)((uint64_t)(x) >> 32)

// Linux mmCOMPUTE_DISPATCH_INITIATOR 0x1ba0 corresponds to gfx103.json
// 47104 = 0xb800. Rebase the Linux DW indices on SI_SH_REG_OFFSET 0xb000.
// Do not touch CU enables: KFD initializes the four STATIC_THREAD_MGMT
// masks in the MQD and may restrict them via the queue's CU mask.
#define SH(index, ...) EXPECT(0x76, 2, (0xb800 - 0xb000) / 4 + (index) - 0x1ba0, __VA_ARGS__)

enum {
    // k_index descriptor: Wave32 allocates one 8-VGPR block (encoded 0),
    // SGPRS=0 on gfx10. FLOAT_MODE=0xc0, DX10_CLAMP, IEEE, WGP, MEM_ORDERED.
    RSRC1 = (0xc0u << 12) | (1u << 21) | (1u << 23) | (1u << 29) | (1u << 30),
    RSRC2 = (2u << 1) | (1u << 7), // s[0:1], TGID_X in s2, v0 only, no scratch/LDS
    RSRC3 = 0,                    // no shared VGPRs
    // RELEASE_MEM_OP: BOTTOM_OF_PIPE_TS, index 5, GLM WB+INV, GLV+GL1 INV,
    // GL2 INV+WB, SEQ_FORWARD. All ranges. Different layout from GCR_CNTL.
    RELEASE_OP = 40 | (5 << 8) | (15 << 12) | (3 << 20) | (1 << 22),
    DISPATCH_DW = 57,
    FENCE_DW = 8,
    NOP_PAD = 0xffff1000u,        // sid.h PKT3_NOP_PAD: exceptional zero payload
};

static void decode_grid(struct stream *s, uint64_t image, uint64_t record,
                        uint64_t sync_va, uint32_t ticket, uint32_t groups)
{
    // ac_gfx10_emit_barrier: send low 32 bits after write confirm; unused
    // upper half and context are zero. ac_emit_cp_wait_mem: memory space,
    // equality, all bits, poll interval 4, no PFP or ACE offload flags.
    EXPECT(0x49, 0, RELEASE_OP, (3 << 24) | (1 << 29), LO_HI(sync_va), ticket, 0, 0);
    EXPECT(0x3c, 0, (1 << 4) | 3, LO_HI(sync_va), ticket, UINT32_MAX, 4);

    // MEC ACQUIRE_MEM, entire 40-bit coher size, base zero, poll interval 10.
    // pkt3.json GCR_CNTL:
    // GLI_ALL, GLM WB+INV, GLK/GLV/GL1 INV, GL2 INV+WB. All ranges,
    // parallel sequence, no discard, no physical-address override.
    EXPECT(0x58, 0, 0, UINT32_MAX, 0xff, 0, 0, 10,
           1 | (3 << 4) | (7 << 7) | (3 << 14));

    SH(0x1ba4, 0, 0, 0, 64, 1, 1); // START_X..Z, NUM_THREAD_X..Z, full groups
    SH(0x1bac, LO_HI((image + 256) >> 8)); // PGM_LO=VA[39:8], HI=VA[47:40]
    SH(0x1bb2, RSRC1, RSRC2);
    SH(0x1bb5, 0); // RESOURCE_LIMITS: no wave/TG caps, default scheduling
    SH(0x1bb8, 0); // TMPRING_SIZE: zero scratch waves and wave size
    SH(0x1bc8, RSRC3);
    SH(0x1be0, LO_HI(record)); // USER_DATA_0..1, byte address

    // si_compute.c direct group grid. COMPUTE_SHADER_EN, FORCE_START_AT_000,
    // ORDER_MODE, CS_W32_EN. Neither partial TG nor thread dimensions.
    EXPECT(0x15, 2, groups, 1, 1, 1 | (1 << 2) | (1 << 6) | (1 << 15));
}

static void decode_dispatch(struct stream *s, uint64_t image, uint64_t record,
                            uint64_t sync_va, uint32_t ticket)
{
    decode_grid(s, image, record, sync_va, ticket, 4);
}

static void decode_fence(struct stream *s, uint64_t signal, uint64_t seq)
{
    // sid.h EOP_DST_SEL_MEM=0, SEND_DATA_AFTER_WR_CONFIRM=3, VALUE_64BIT=2.
    EXPECT(0x49, 0, RELEASE_OP, (3 << 24) | (2 << 29), LO_HI(signal), LO_HI(seq), 0);
    if (s->next != s->end) {
        fprintf(stderr, "%td unexpected DW after RELEASE_MEM\n", s->end - s->next);
        exit(1);
    }
}

#undef SH
#undef LO_HI
#undef EXPECT
