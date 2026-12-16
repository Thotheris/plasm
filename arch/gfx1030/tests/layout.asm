bits 64
%include "runtime/kfd.inc"
%include "build/kernels.inc"

section .rodata align=8
global nasm_layout, nasm_layout_count
nasm_layout:
    dq kfd_buffer_size, kfd_buffer.va, kfd_buffer.size, kfd_buffer.cpu
    dq kfd_launch_size, kfd_launch.image, kfd_launch.blob_bytes
    dq kfd_launch.groups_x, kfd_launch.local_x, kfd_launch.kernarg
    dq KFD_GTT, KFD_VRAM, KFD_EXEC
    dq KFD_CODE_OFFSET, KFD_CODE_GUARD, KFD_KERNARG_SIZE
    dq KFD_STAGE_NONE, KFD_STAGE_INIT, KFD_STAGE_ALLOC, KFD_STAGE_BEGIN
    dq KFD_STAGE_EMIT, KFD_STAGE_SUBMIT, KFD_STAGE_WAIT, KFD_STAGE_CLOSE
    dq KERNARG_SIZE, KA_WEIGHTS, KA_ARENA
    dq KA_DST, KA_X, KA_Y, KA_W, KA_N, KA_M, KA_POS, KA_AUX, KA_RESERVED
    dq OP_EMBED, OP_GEMV, OP_NORM, OP_ROPE, OP_ATTENTION, OP_ADD, OP_SWIGLU, OP_ARGMAX, OP_COUNT
nasm_layout_count:
    dq ($ - nasm_layout) / 8

section .note.GNU-stack noalloc noexec nowrite progbits
