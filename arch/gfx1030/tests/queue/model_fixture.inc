#include <stdexcept>

namespace {
// Included by dense_fixture.cpp. Allocate distinct byte ranges for every tensor
// in sparse RAM; the recording backend never needs a copy of the weight data.
rdna2::Model model_layout() {
    rdna2::Model model{};
    U end = 32;
    auto tensor = [&](U cols, U rows = 0) {
        U offset = end;
        end += rows ? (cols / 32) * 34 * rows : cols * 4;
        CHECK(offset % 32 == 0 && end > offset);
        return offset;
    };
    model.embedding = tensor(1024, vocab);
    model.output_norm = tensor(1024);
    for (auto &b : model.blocks) {
        b.attn_norm = tensor(1024);
        b.q = tensor(1024, 2048);
        b.k = tensor(1024, 1024);
        b.v = tensor(1024, 1024);
        b.q_norm = tensor(128);
        b.k_norm = tensor(128);
        b.o = tensor(2048, 1024);
        b.ffn_norm = tensor(1024);
        b.gate = tensor(1024, 3072);
        b.up = tensor(1024, 3072);
        b.down = tensor(3072, 1024);
    }
    weights = buffer(end + 2 * page);
    return model;
}

struct ExpectedStep {
    U capacity, position, token;
    bool greedy, capture, pending;
} step;

// Independent float offsets and dimensions. Check the graph before using its
// recorded calls as the golden inputs to the packet and kernarg audit.
void check_graph(const rdna2::Model &model, std::span<const q3_call> calls) {
    CHECK(calls.size() == (step.greedy ? 480 : 479));
    auto expect = [&](Op op, Args args, std::source_location where = std::source_location::current()) {
        auto expected = call(op, args);
        if (calls.empty() || std::memcmp(&calls.front(), &expected, sizeof expected)) {
            std::fprintf(stderr, "%s:%u: unexpected graph call at position %u, %zu calls left\n",
                         where.file_name(), where.line(), step.position, calls.size());
            std::exit(1);
        }
        calls = calls.subspan(1);
    };
    expect(Embed, {.w = model.embedding, .n = 1024, .pos = step.token});
    U keys = 153984;
    for (const auto &b : model.blocks) {
        U values = keys + 1024 * step.capacity;
        U key = keys + 1024 * step.position, value = values + 1024 * step.position;
        expect(Norm, {.dst = 1024, .w = b.attn_norm, .n = 1024, .m = 1});
        expect(Gemv, {.dst = 2048, .x = 1024, .w = b.q, .n = 1024, .m = 2048});
        expect(Gemv, {.dst = key, .x = 1024, .w = b.k, .n = 1024, .m = 1024});
        expect(Gemv, {.dst = value, .x = 1024, .w = b.v, .n = 1024, .m = 1024});
        expect(Norm, {.dst = 2048, .x = 2048, .w = b.q_norm, .n = 128, .m = 16});
        expect(Rope, {.dst = 2048, .x = 2048, .n = 128, .m = 16, .pos = step.position});
        expect(Norm, {.dst = key, .x = key, .w = b.k_norm, .n = 128, .m = 8});
        expect(Rope, {.dst = key, .x = key, .n = 128, .m = 8, .pos = step.position});
        expect(Attention, {.dst = 4096, .x = 2048, .y = keys, .w = values,
                           .n = 128, .m = 16, .pos = step.position, .aux = 8});
        expect(Gemv, {.dst = 1024, .x = 4096, .w = b.o, .n = 2048, .m = 1024});
        expect(Add, {.y = 1024, .n = 1024});
        expect(Norm, {.dst = 1024, .w = b.ffn_norm, .n = 1024, .m = 1});
        expect(Gemv, {.dst = 2048, .x = 1024, .w = b.gate, .n = 1024, .m = 3072});
        expect(Gemv, {.dst = 5120, .x = 1024, .w = b.up, .n = 1024, .m = 3072});
        expect(Swiglu, {.dst = 2048, .x = 2048, .y = 5120, .n = 3072});
        expect(Gemv, {.dst = 1024, .x = 2048, .w = b.down, .n = 3072, .m = 1024});
        expect(Add, {.y = 1024, .n = 1024});
        keys = values + 1024 * step.capacity;
    }
    CHECK(keys * sizeof(float) + 2 * page == arena.size);
    expect(Norm, {.dst = 1024, .w = model.output_norm, .n = 1024, .m = 1});
    expect(Gemv, {.dst = 2048, .x = 1024, .w = model.embedding, .n = 1024, .m = vocab});
    if (step.greedy) expect(Argmax, {.x = 2048, .n = vocab, .m = 128});
    CHECK(calls.empty());
}

float *model_data() {
    return reinterpret_cast<float *>(arena.va + page);
}

class Recording final : public rdna2::Backend {
    const rdna2::Model &model;
    std::array<q3_call, 480> calls;
    U count = 0;
    bool recording = false;

  public:
    explicit Recording(const rdna2::Model &model) : model(model) {}

    void begin() override {
        CHECK(step.pending && !recording);
        recording = true;
        count = 0;
    }

    void run(Op op, Args args) override {
        CHECK(recording && count < calls.size());
        calls[count++] = call(op, args);
    }

    std::span<float> finish() override {
        CHECK(recording && step.pending);
        recording = step.pending = false;
        std::span<const q3_call> graph(calls.data(), count);
        check_graph(model, graph);
        U launches = step.greedy ? 481 : 479;
        U suffix = ring - gfx_tail % ring;
        U pad = suffix < 64 * launches + 16 ? suffix : 0;
        if (step.capture) {
            std::printf("model mode=%s capacity=%u pos=%u token=%u calls=%u launches=%u "
                        "kernarg_bytes=%zu tail=%" PRIu64 " pad_dw=%u\n",
                        step.greedy ? "greedy" : "full", step.capacity, step.position, step.token,
                        count, launches, launches * sizeof(Record), gfx_tail, pad);
        }
        // Preserve actual fence, RPTR, WPTR and monotonic tail across tokens.
        poison_queue();
        ::run(graph, launches, pad, false, step.capture);
        CHECK(batch.launches * sizeof(Record) == (step.greedy ? 30784 : 30656));
        return {model_data(), (arena.size - 2 * page) / sizeof(float)};
    }
};

std::unique_ptr<rdna2::Backend> record_model(const rdna2::Model &model, U size) {
    CHECK(step.capacity && size == 153984 + 57344 * step.capacity);
    arena = buffer(size * sizeof(float) + 2 * page);
    return std::make_unique<Recording>(model);
}

void model_cases(bool capture) {
    const auto model = model_layout();
    for (U invalid : {0u, 2049u}) {
        try {
            rdna2::Session rejected(model, invalid, record_model);
            CHECK(false);
        } catch (const std::invalid_argument &) {}
    }
    for (U capacity : {5u, 2048u}) {
        fresh(0);
        step = {.capacity = capacity};
        rdna2::Session session(model, capacity, record_model);
        auto consume = [&](U position, U token, bool greedy, bool dump_batch = false) {
            CHECK(session.position() == position);
            step = {capacity, position, token, greedy, dump_batch, true};
            auto seq = gfx_seq;
            if (greedy) {
                // No shader execution: seed only the scratch result read by Session.
                model_data()[0] = float(13 + position);
                CHECK(session.step_greedy(token) == 13 + position);
            } else {
                auto logits = session.step(token);
                CHECK(logits.size() == vocab && logits.data() == model_data() + 2048);
            }
            CHECK(!step.pending && session.position() == position + 1 && gfx_seq == seq + 1);
        };
        auto invalid = [&](U token) {
            auto tail = gfx_tail, seq = gfx_seq;
            U position = session.position();
            for (bool greedy : {false, true}) {
                try {
                    if (greedy) session.step_greedy(token);
                    else session.step(token);
                    CHECK(false);
                } catch (const std::out_of_range &) {}
                CHECK(session.position() == position);
                published(tail, seq);
            }
        };
        consume(0, 0, false);
        invalid(vocab);
        invalid(UINT32_MAX);
        consume(1, vocab - 1, false);
        if (capacity == 2048) continue; // Maximum layer stride, without a long prefill.
        consume(2, 42, false);
        consume(3, 123, false, capture);
        consume(4, 456, true, capture);
        CHECK(batch.pad == 21828 && gfx_tail == ring + 27425);
        invalid(17);
        session.reset();
        consume(0, 17, true);
        consume(1, 13, false);
        consume(2, 18, true);
        consume(3, 15, true);
        consume(4, 16, false);
        invalid(0);
    }
}
} // namespace
