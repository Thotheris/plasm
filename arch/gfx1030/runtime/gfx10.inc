; Direct PM4 on gfx1030 (MEC). Source pins for this file and pm4.asm:
; Linux v7.3 c03c1a14507dfaf8b856c2608f9ac216021fc222, drivers/gpu/drm/amd/
; Mesa 26.3.1 fec8830e9c94b1d67f3d8469467d5529fb2978cd, src/amd/ unless noted.
;
; Mesa common/sid.h PKT3, Linux amdgpu/nvd.h PACKET3[_COMPUTE]. Count is
; total dwords minus two. No predication; shader type applies to SH/dispatch.
PKT3_TYPE             equ 3 << 30
PKT3_COMPUTE          equ 1 << 1
WAIT_REG_MEM          equ PKT3_TYPE | (0x3c << 8) | (5 << 16)
ACQUIRE_MEM           equ PKT3_TYPE | (0x58 << 8) | (6 << 16)
RELEASE_MEM           equ PKT3_TYPE | (0x49 << 8) | (6 << 16)
DISPATCH_DIRECT       equ PKT3_TYPE | (0x15 << 8) | (3 << 16) | PKT3_COMPUTE
SET_SH_REG            equ PKT3_TYPE | (0x76 << 8) | PKT3_COMPUTE  ; add #regs << 16

; Linux include/asic_reg/gc/gc_10_3_0_offset.h mmCOMPUTE_* (dwords,
; BASE_IDX 0). Use the delta from DISPATCH_INITIATOR, mapped to byte
; 0xb800 in Mesa registers/gfx103.json. SET_SH_REG indexes dwords from
; SI_SH_REG_OFFSET (common/sid.h), not raw Linux mm offsets.
SH_COMPUTE_BASE       equ (0xb800 - 0xb000) / 4 - 0x1ba0
SH_START_X            equ SH_COMPUTE_BASE + 0x1ba4
SH_PGM_LO             equ SH_COMPUTE_BASE + 0x1bac
SH_PGM_RSRC1          equ SH_COMPUTE_BASE + 0x1bb2
SH_RESOURCE_LIMITS    equ SH_COMPUTE_BASE + 0x1bb5
SH_TMPRING_SIZE       equ SH_COMPUTE_BASE + 0x1bb8
SH_PGM_RSRC3          equ SH_COMPUTE_BASE + 0x1bc8
SH_USER_DATA_0        equ SH_COMPUTE_BASE + 0x1be0

; registers/gfx103.json COMPUTE_DISPATCH_INITIATOR. As in Mesa
; src/gallium/drivers/radeonsi/gfx/si_compute.c for full groups without
; ordered atomics. ORDER_MODE permits out-of-order waves *within* the grid.
COMPUTE_SHADER_EN     equ 1 << 0
FORCE_START_AT_000    equ 1 << 2
ORDER_MODE            equ 1 << 6
CS_W32_EN             equ 1 << 15

; registers/gfx103.json VGT_EVENT_TYPE, common/ac_cmdbuf_cp.c TS index.
BOTTOM_OF_PIPE_TS     equ 40 | (5 << 8)

; common/sid.h WAIT_REG_MEM_MEM_SPACE(1) and WAIT_REG_MEM_EQUAL.
WAIT_MEMORY_EQUAL     equ (1 << 4) | 3

; registers/pkt3.json GCR_CNTL vs RELEASE_MEM_OP. Scope as in
; common/ac_barrier.c ac_gfx10_emit_barrier: all ranges, no discard.
; GLM requires INV with WB. Scalar loads only (no GLK WB).
ACQ_GLI_ALL           equ 1
ACQ_GLM_WB_INV        equ (1 << 4) | (1 << 5)
ACQ_GLK_INV           equ 1 << 7
ACQ_GLV_INV           equ 1 << 8
ACQ_GL1_INV           equ 1 << 9
ACQ_GL2_INV_WB        equ (1 << 14) | (1 << 15)
ACQ_GCR               equ ACQ_GLI_ALL | ACQ_GLM_WB_INV | ACQ_GLK_INV | ACQ_GLV_INV | ACQ_GL1_INV | ACQ_GL2_INV_WB

; Forward sequence on EOP releases (also amdgpu/gfx_v10_0.c GCR_SEQ).
; The standalone acquire above retains parallel sequencing.
REL_GLM_WB_INV        equ (1 << 12) | (1 << 13)
REL_GLV_INV           equ 1 << 14
REL_GL1_INV           equ 1 << 15
REL_GL2_INV_WB        equ (1 << 20) | (1 << 21)
REL_SEQ_FORWARD       equ 1 << 22
REL_GCR               equ REL_GLM_WB_INV | REL_GLV_INV | REL_GL1_INV | REL_GL2_INV_WB | REL_SEQ_FORWARD

; common/sid.h EOP_* selectors.
EOP_DST_MEM           equ 0 << 16
EOP_AFTER_WR_CONFIRM  equ 3 << 24
EOP_VALUE_32BIT       equ 1 << 29
EOP_VALUE_64BIT       equ 2 << 29
