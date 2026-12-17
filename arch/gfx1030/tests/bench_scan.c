#define _POSIX_C_SOURCE 200809L
#include <assert.h>
#include <float.h>
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

enum { VOCAB = 151936, LAST = VOCAB - 1 };
static float logits[VOCAB];
extern uint64_t bench_readback_ns;
int64_t bench_endpoint(const float *data);

uint64_t bench_now(void) {
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC_RAW, &ts)) abort();
    return (uint64_t)ts.tv_sec * 1000000000 + (uint64_t)ts.tv_nsec;
}

static void check(int64_t expected) {
    uint64_t before = bench_readback_ns;
    uint64_t start = bench_now();
    int64_t id = bench_endpoint(logits);
    uint64_t elapsed = bench_now() - start;
    assert(id == expected);
    assert(bench_readback_ns > before);
    assert(bench_readback_ns - before <= elapsed);
}

int main(void) {
    for (int i = 0; i < VOCAB; ++i) logits[i] = -FLT_MAX;
    check(0);
    logits[7] = -3.0f;
    logits[81] = logits[LAST] = -2.0f;
    check(81);
    logits[7] = -0.0f;
    logits[81] = 0.0f;
    check(7);
    logits[LAST] = FLT_TRUE_MIN;
    check(LAST);
    logits[LAST] = FLT_MAX;
    check(LAST);
    logits[0] = FLT_MAX;
    check(0);

    // Reject nonfinite values even after a maximal finite winner.
    logits[LAST] = -INFINITY;
    check(-1);
    logits[LAST] = NAN;
    check(-1);
    logits[LAST] = 1.0f;
    logits[0] = INFINITY;
    check(-1);
    logits[0] = 0.0f;
    const uint32_t negative_snan = 0xff800001;
    memcpy(&logits[VOCAB / 2], &negative_snan, sizeof negative_snan);
    check(-1);
    return 0;
}
