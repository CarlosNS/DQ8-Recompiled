#include "runtime/gs/gs_kept_upload.h"
#include "runtime/gs/gs_threaded_backend.h"
#include "runtime/gs/gs_frontend.h"
#include "runtime/gs/gs_run_backend.h"
#include "runtime/ps2_memory.h"

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cfenv>
#include <cstdio>
#include <cstring>
#include <future>
#include <mutex>
#include <random>
#include <stdexcept>
#include <thread>

namespace {
void require(bool condition, const char *message)
{
    if (!condition) throw std::runtime_error(message);
}

struct Gate
{
    std::mutex mutex;
    std::condition_variable changed;
    bool entered = false, released = false;
    void block()
    {
        std::unique_lock lock(mutex);
        entered = true;
        changed.notify_all();
        changed.wait(lock, [&] { return released; });
    }
    void wait()
    {
        std::unique_lock lock(mutex);
        require(changed.wait_for(lock, std::chrono::seconds(5), [&] { return entered; }), "worker did not progress");
    }
    void release()
    {
        std::lock_guard lock(mutex);
        released = true;
        changed.notify_all();
    }
    ~Gate() { release(); }
};

struct Record
{
    std::vector<uint32_t> events;
    std::vector<int> rounding;
    std::thread::id submitThread, presentThread;
    Gate *drawGate = nullptr, *presentGate = nullptr;
    bool fail = false;
};

class Probe : public GSRasterBackend
{
public:
    explicit Probe(Record &record) : r(record) {}
    void Initialize(uint8_t *, uint32_t size) override { add(1, size); }
    void Reset() override { add(2); }
    void Submit(const GSPrimitiveBatch &batch) override
    {
        r.submitThread = std::this_thread::get_id();
        r.rounding.push_back(std::fegetround());
        if (r.drawGate) r.drawGate->block();
        if (r.fail) throw std::runtime_error("worker failure");
        add(3, batch.vertices[0].r);
    }
    void BeginTransfer(const GSTransferCommand &c) override { add(4, c.trxreg.rrw); }
    void UploadImage(const uint8_t *bytes, uint32_t size) override
    {
        if (size == 0u) return; // the worker leaves out those that carry nothing
        add(5, size);
        for (uint32_t i = 0; i < size; ++i) r.events.push_back(bytes[i]);
    }
    void Flush() override { add(6); }
    void TextureFlush() override { add(7); }
    void Sync(GSSyncReason reason) override { add(8, static_cast<uint32_t>(reason)); }
    PresentationFrame Present(const GSPresentationRequest &request) override
    {
        r.presentThread = std::this_thread::get_id();
        if (r.presentGate) r.presentGate->block();
        add(9, static_cast<uint32_t>(request.vsyncTick));
        PresentationFrame frame;
        frame.width = 123;
        frame.pixels = {1, 2, 3, 4};
        return frame;
    }
    bool ClearFramebuffer(const GSContext &, uint32_t color) override { add(10, color); return color == 19; }
    uint32_t ConsumeLocalToHostBytes(uint8_t *dst, uint32_t size) override
    {
        add(11, size);
        if (size) *dst = 42;
        return size ? 1u : 0u;
    }
    uint32_t ReadVram(uint32_t, uint32_t, uint32_t, uint32_t x, uint32_t y) const override { add(12, x + y); return 73; }
    void WriteVram(uint32_t, uint32_t, uint32_t, uint32_t, uint32_t, uint32_t value) override { add(13, value); }
    void SnapshotVram(std::vector<uint8_t> &out) const override { add(14); out = {17, 31}; }
    GSTransferSnapshot GetTransferSnapshot() const override
    {
        add(15);
        GSTransferSnapshot s;
        s.copiedPixels = 91;
        return s;
    }
private:
    void add(uint32_t op, uint32_t value = 0) const { r.events.push_back(op); r.events.push_back(value); }
    Record &r;
};

void sequence(GSRasterBackend &backend)
{
    backend.Initialize(nullptr, 0);
    GSPrimitiveBatch draw;
    draw.vertices[0].r = 17;
    backend.Submit(draw);
    GSTransferCommand transfer;
    transfer.trxreg.rrw = 123;
    backend.BeginTransfer(transfer);
    uint8_t bytes[] = {42, 17, 29};
    backend.UploadImage(bytes, sizeof(bytes));
    backend.UploadImage(nullptr, 0);
    std::memset(bytes, 0, sizeof(bytes));
    backend.Flush();
    backend.TextureFlush();
    backend.WriteVram(0, 0, 1, 0, 0, 91);
    backend.Sync(GSSyncReason::Finish);
    require(backend.ReadVram(0, 0, 1, 2, 3) == 73, "read result changed");
    std::vector<uint8_t> snapshot;
    backend.SnapshotVram(snapshot);
    require(snapshot == std::vector<uint8_t>({17, 31}), "snapshot changed");
    require(backend.GetTransferSnapshot().copiedPixels == 91, "transfer snapshot changed");
    require(backend.ConsumeLocalToHostBytes(bytes, sizeof(bytes)) == 1 && bytes[0] == 42, "FIFO read changed");
    require(backend.ClearFramebuffer({}, 19), "clear result changed");
    GSPresentationRequest request;
    request.vsyncTick = 789;
    const auto frame = backend.Present(request);
    require(frame.width == 123 && frame.pixels == std::vector<uint8_t>({1, 2, 3, 4}), "presentation changed");
    backend.Reset();
}

void orderedOwnership()
{
    Record direct, threaded;
    Probe reference(direct);
    const int previous = std::fegetround();
    for (int mode : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
        std::fesetround(mode);
        sequence(reference);
    }
    {
        GSThreadedBackend worker(std::make_unique<Probe>(threaded));
        for (int mode : {FE_TONEAREST, FE_TOWARDZERO, FE_DOWNWARD, FE_UPWARD}) {
            std::fesetround(mode);
            sequence(worker);
        }
    }
    std::fesetround(previous);
    require(direct.events == threaded.events, "command order or copied payload changed");
    require(direct.rounding == threaded.rounding, "producer rounding mode changed");
    require(threaded.submitThread != std::this_thread::get_id(), "draw stayed on producer");
    require(threaded.presentThread == std::this_thread::get_id(), "presentation left its caller");
}

void joinedUpload()
{
    Record record;
    {
        GSThreadedBackend worker(std::make_unique<Probe>(record));
        GSTransferCommand transfer{};
        transfer.bitbltbuf.dpsm = GS_PSM_CT32;
        transfer.trxreg.rrw = 2;
        transfer.trxreg.rrh = 2;
        const uint8_t bytes[16] = {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
        // Pieces of one transfer, with something in between, and in an own one.
        for (bool interrupted : {false, true}) {
            record.events.clear();
            worker.BeginTransfer(transfer);
            worker.UploadImage(bytes, 4);
            worker.UploadImage(nullptr, 0);
            if (interrupted) worker.TextureFlush();
            worker.UploadImage(bytes + 4, 12);
            worker.TextureFlush();
            worker.Sync(GSSyncReason::Finish);
            std::vector<uint32_t> payload;
            bool between = false;
            const auto &e = record.events;
            for (size_t i = 0; i < e.size();) {
                const uint32_t op = e[i], size = e[i + 1];
                i += 2;
                if (op == 7) between = between || payload.size() == 4;
                if (op == 5) for (uint32_t n = 0; n < size; ++n) payload.push_back(e[i++]);
            }
            require(payload.size() == 16 && std::equal(payload.begin(), payload.end(), bytes), "joined payload changed");
            require(between == interrupted, "upload pieces moved past another command");
        }
    }
}

class KeptProbe final : public Probe, public GSKeptUploadBackend
{
public:
    using Probe::Probe;
    void UploadImageKept(const GSKeptBytes &bytes) override { kept.push_back(bytes); }
    std::vector<GSKeptBytes> kept;
};

void keptUpload()
{
    alignas(4096) static uint8_t page[4096];
    for (size_t i = 0; i < sizeof(page); ++i) page[i] = static_cast<uint8_t>(i * 13u);
    auto lease = std::make_shared<int>(0);
    Record record;
    auto probe = std::make_unique<KeptProbe>(record);
    KeptProbe &seen = *probe;
    GSThreadedBackend worker(std::move(probe));
    GSTransferCommand transfer{};
    transfer.bitbltbuf.dpsm = GS_PSM_CT32;
    transfer.trxreg.rrw = 16;
    transfer.trxreg.rrh = 16; // 1024 bytes
    const auto upload = [&](const uint8_t *data, uint32_t size, bool kept) {
        const GSKeptBytes bytes{data, size, 5u, lease};
        g_gsKeptBytes = kept ? &bytes : nullptr;
        worker.UploadImage(data, size);
        g_gsKeptBytes = nullptr;
    };
    const uint8_t head[16] = {page[256], page[257], page[258], page[259], page[260], page[261], page[262], page[263],
                              page[264], page[265], page[266], page[267], page[268], page[269], page[270], page[271]};
    const uint8_t other[16] = {};

    // All in one piece; a copied beginning that the kept page has as well; two
    // kept pieces. None of them needs a copy.
    worker.BeginTransfer(transfer);
    upload(page + 256, 1024, true);
    worker.BeginTransfer(transfer);
    upload(head, 16, false);
    upload(page + 272, 1008, true);
    worker.BeginTransfer(transfer);
    upload(page + 256, 512, true);
    upload(page + 768, 512, true);
    worker.Sync(GSSyncReason::Finish);
    size_t bytes = 0u;
    for (const GSKeptBytes &kept : seen.kept) {
        require(kept.lease == lease && kept.version == 5u, "a kept upload lost its lease");
        require(kept.data >= page + 256 && kept.data + kept.size <= page + 1280, "a kept upload moved");
        bytes += kept.size;
    }
    // An idle worker may have fetched the first piece of a transfer already.
    require(bytes == 3072u || bytes == 3056u, "kept uploads were copied");
    // Different beginnings, or a copy that follows, make one of the bytes.
    for (const bool keptFirst : {false, true}) {
        seen.kept.clear();
        record.events.clear();
        worker.BeginTransfer(transfer);
        if (keptFirst) {
            upload(page, 1008, true);
            upload(other, 16, false);
        } else {
            upload(other, 16, false);
            upload(page + 16, 1008, true);
        }
        worker.Sync(GSSyncReason::Finish);
        std::vector<uint8_t> copied;
        for (size_t i = 0; i < record.events.size();) {
            const uint32_t op = record.events[i], size = record.events[i + 1];
            i += 2;
            if (op == 5) for (uint32_t n = 0; n < size; ++n) copied.push_back(static_cast<uint8_t>(record.events[i++]));
        }
        size_t kept = 0u;
        for (const GSKeptBytes &piece : seen.kept) kept += piece.size;
        require(copied.size() + kept == 1024u, "an upload lost bytes");
        const std::vector<uint8_t> tail(other, other + 16);
        require(copied.size() >= 16u && (keptFirst ? std::equal(tail.begin(), tail.end(), copied.end() - 16)
                                                   : std::equal(tail.begin(), tail.end(), copied.begin())),
                "a copied piece changed");
    }
    require(lease.use_count() >= 1, "the lease is gone");
    seen.kept.clear();
}

void boundedQueue()
{
    Gate gate;
    Record record;
    record.drawGate = &gate;
    GSThreadedBackend worker(std::make_unique<Probe>(record), 1);
    worker.Submit({});
    gate.wait();
    std::promise<void> started;
    auto blocked = std::async(std::launch::async, [&] {
        started.set_value();
        const std::vector<uint8_t> large(8192, 35);
        worker.UploadImage(large.data(), static_cast<uint32_t>(large.size()));
    });
    started.get_future().wait();
    const bool waited = blocked.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
    gate.release();
    blocked.get();
    worker.Sync(GSSyncReason::LocalToHost);
    require(waited, "producer outran queue capacity");
    require(record.events[2] == 5 && record.events[3] == 8192 && record.events[4] == 35, "oversized packet changed");
}

void presentationBarrier()
{
    Gate gate;
    Record record;
    record.presentGate = &gate;
    GSThreadedBackend worker(std::make_unique<Probe>(record));
    auto present = std::async(std::launch::async, [&] { worker.Present({}); });
    gate.wait();
    std::promise<void> started;
    auto next = std::async(std::launch::async, [&] { started.set_value(); worker.Submit({}); });
    started.get_future().wait();
    const bool waited = next.wait_for(std::chrono::milliseconds(20)) == std::future_status::timeout;
    gate.release();
    present.get();
    next.get();
    worker.Sync(GSSyncReason::Finish);
    require(waited, "new draw passed presentation barrier");
    require(record.events == std::vector<uint32_t>({9, 0, 3, 0, 8, static_cast<uint32_t>(GSSyncReason::Finish)}), "presentation reordered draws");
}

void shutdownAndFailure()
{
    Record record;
    {
        GSThreadedBackend worker(std::make_unique<Probe>(record));
        for (unsigned i = 0; i < 5000; ++i) worker.Submit({});
    }
    require(record.events.size() == 10000, "shutdown lost queued draws");
    Record failure;
    failure.fail = true;
    GSThreadedBackend worker(std::make_unique<Probe>(failure));
    worker.Submit({});
    bool caught = false;
    try { worker.Sync(GSSyncReason::Finish); }
    catch (const std::runtime_error &e) { caught = std::strcmp(e.what(), "worker failure") == 0; }
    require(caught, "worker failure was lost");
}

struct PreparedProbe : Probe
{
    struct Frame final : GSPreparedPresentation
    {
        uint32_t draw = 0;
        uint64_t tick = 0;
        int rounding = 0;
    };
    explicit PreparedProbe(Record &record) : Probe(record) {}
    std::atomic<uint32_t> latestDraw{0};
    Gate *prepareGate = nullptr, *displayGate = nullptr;
    bool failPrepare = false, failDisplay = false;
    std::atomic<bool> cancelled{false};
    void Submit(const GSPrimitiveBatch &batch) override
    {
        Probe::Submit(batch);
        latestDraw = batch.vertices[0].r;
    }
    bool SupportsPreparedPresentation() const override { return true; }
    GSPresentationTicket PreparePresentation(const GSPresentationRequest &request) override
    {
        if (prepareGate) prepareGate->block();
        if (failPrepare || cancelled) throw std::runtime_error("prepare failure");
        auto frame = std::make_shared<Frame>();
        frame->draw = latestDraw;
        frame->tick = request.vsyncTick;
        frame->rounding = std::fegetround();
        return frame;
    }
    PresentationFrame DisplayPreparedPresentation(const GSPresentationTicket &ticket) override
    {
        if (displayGate) displayGate->block();
        if (failDisplay) throw std::runtime_error("display failure");
        const auto &prepared = dynamic_cast<const Frame &>(*ticket);
        PresentationFrame frame;
        frame.width = prepared.draw;
        frame.height = static_cast<uint32_t>(prepared.tick);
        frame.rowPitchBytes = static_cast<uint32_t>(prepared.rounding);
        frame.mode = GSPresentationMode::HostPixels;
        frame.pixels = {1, 2, 3, 4};
        return frame;
    }
    void CancelPreparedPresentations() noexcept override
    {
        cancelled = true;
        if (prepareGate) prepareGate->release();
    }
};

void orderedPresentationTicket()
{
    Gate prepareGate, displayGate;
    Record record;
    auto probe = std::make_unique<PreparedProbe>(record);
    auto *raw = probe.get();
    raw->prepareGate = &prepareGate;
    raw->displayGate = &displayGate;
    GSThreadedBackend worker(std::move(probe));
    GSPrimitiveBatch draw;
    draw.vertices[0].r = 17;
    worker.Submit(draw);
    GSPresentationRequest request;
    request.vsyncTick = 123;
    const int rounding = std::fegetround();
    std::fesetround(FE_DOWNWARD);
    auto ticket = worker.PreparePresentation(request);
    std::fesetround(rounding);
    request.vsyncTick = 999;
    prepareGate.wait();
    auto display = std::async(std::launch::async, [&] { return worker.DisplayPreparedPresentation(ticket); });
    auto later = std::async(std::launch::async, [&] {
        draw.vertices[0].r = 29;
        worker.Submit(draw);
    });
    const bool enqueued = later.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    prepareGate.release();
    displayGate.wait();
    auto drained = std::async(std::launch::async, [&] { worker.Sync(GSSyncReason::Finish); });
    const bool progressed = drained.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    displayGate.release();
    later.get();
    drained.get();
    const auto frame = display.get();
    require(enqueued, "presentation wait retained producer submission lock");
    require(progressed && raw->latestDraw == 29, "window display blocked following GS work");
    require(frame.width == 17 && frame.height == 123, "ticket observed a later draw or mutable request");
    require(ticket->sourceVsyncTick == 123, "ticket lost its guest VBlank metadata");
    require(frame.rowPitchBytes == FE_DOWNWARD, "preparation lost caller rounding mode");
    require(worker.DisplayPreparedPresentation(ticket).width == 17, "repeated ticket changed frame");
    require(record.rounding.back() == rounding, "preparation rounding leaked into later draw");
    const std::vector<uint32_t> expected = {3, 17, 6, 0, 8,
        static_cast<uint32_t>(GSSyncReason::Presentation), 3, 29, 8,
        static_cast<uint32_t>(GSSyncReason::Finish)};
    require(record.events == expected, "ticket changed GS observation ordering");
}

void presentationTicketFailures()
{
    Gate gate;
    Record record;
    auto probe = std::make_unique<PreparedProbe>(record);
    probe->prepareGate = &gate;
    probe->failPrepare = true;
    GSThreadedBackend worker(std::move(probe));
    auto first = worker.PreparePresentation({});
    gate.wait();
    auto second = worker.PreparePresentation({});
    gate.release();
    for (const auto &ticket : {first, second}) {
        bool failed = false;
        try { worker.DisplayPreparedPresentation(ticket); }
        catch (const std::runtime_error &e) { failed = std::strcmp(e.what(), "prepare failure") == 0; }
        require(failed, "queued preparation did not propagate worker failure");
    }
    Record displayRecord;
    auto displayProbe = std::make_unique<PreparedProbe>(displayRecord);
    displayProbe->failDisplay = true;
    GSThreadedBackend displayWorker(std::move(displayProbe));
    bool failed = false;
    try { displayWorker.Present({}); }
    catch (const std::runtime_error &e) { failed = std::strcmp(e.what(), "display failure") == 0; }
    require(failed, "window display error was lost");
    bool wrongOwner = false;
    try { displayWorker.DisplayPreparedPresentation(first); }
    catch (const std::invalid_argument &) { wrongOwner = true; }
    require(wrongOwner, "ticket from another backend was accepted");
    Gate blockedGate;
    Record blockedRecord;
    auto blockedProbe = std::make_unique<PreparedProbe>(blockedRecord);
    blockedProbe->prepareGate = &blockedGate;
    auto blockedWorker = std::make_unique<GSThreadedBackend>(std::move(blockedProbe));
    auto held = blockedWorker->PreparePresentation({});
    blockedGate.wait();
    blockedWorker.reset();
}

void frontendPresentationLifecycle(bool replace)
{
    Gate displayGate;
    Record record;
    GSRegisters registers{};
    registers.vsyncTick = 1;
    std::vector<uint8_t> memory(64);
    GS gs;
    gs.init(memory.data(), static_cast<uint32_t>(memory.size()), &registers);
    auto probe = std::make_unique<PreparedProbe>(record);
    probe->latestDraw = 1;
    probe->displayGate = &displayGate;
    gs.setRasterBackend(std::make_unique<GSThreadedBackend>(std::move(probe)));
    // The first call only has the picture prepared; a later one shows it.
    auto display = std::async(std::launch::async, [&] {
        while (!displayGate.entered) {
            gs.latchHostPresentationFrame();
            std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
    });
    displayGate.wait();
    auto producer = std::async(std::launch::async, [&] { gs.writeRegister(0, 0); });
    const bool progressed = producer.wait_for(std::chrono::seconds(1)) == std::future_status::ready;
    auto lifecycle = std::async(std::launch::async, [&] {
        if (replace) gs.setRasterBackend(nullptr);
        else gs.reset();
    });
    const bool guarded = lifecycle.wait_for(std::chrono::milliseconds(25)) == std::future_status::timeout;
    displayGate.release();
    producer.get();
    display.get();
    lifecycle.get();
    require(progressed, "display held frontend state against producer");
    require(guarded, "reset or backend replacement passed in-flight display");
    std::vector<uint8_t> pixels;
    uint32_t width, height;
    if (!replace)
        require(!gs.copyLatchedHostPresentationFrame(pixels, width, height), "reset was followed by stale frame publication");
}

void frontendEnqueueSnapshot()
{
    struct EnqueueProbe final : PreparedProbe
    {
        Gate &enqueueGate;
        EnqueueProbe(Record &record, Gate &gate) : PreparedProbe(record), enqueueGate(gate) {}
        bool QueuesPreparedPresentation() const override { return true; }
        GSPresentationTicket PreparePresentation(const GSPresentationRequest &request) override
        {
            enqueueGate.block();
            return PreparedProbe::PreparePresentation(request);
        }
    };
    Gate enqueueGate;
    Record record;
    GSRegisters registers{};
    registers.vsyncTick = 1;
    std::vector<uint8_t> memory(64);
    GS gs;
    gs.init(memory.data(), static_cast<uint32_t>(memory.size()), &registers);
    gs.setRasterBackend(std::make_unique<EnqueueProbe>(record, enqueueGate));
    auto display = std::async(std::launch::async, [&] { gs.latchHostPresentationFrame(); });
    enqueueGate.wait();
    auto producer = std::async(std::launch::async, [&] { gs.writeRegister(0, 0); });
    const bool atomic = producer.wait_for(std::chrono::milliseconds(25)) == std::future_status::timeout;
    enqueueGate.release();
    display.get();
    producer.get();
    require(atomic, "frontend request capture and preparation enqueue were not atomic");
}
} // namespace

// A backend that takes runs gets the same primitives in the same order, those
// with the same state and rounding together.
class RunProbe final : public Probe, public GSRunBackend
{
public:
    using Probe::Probe;
    void SubmitRun(const GSDrawState &state, const GSRunPrimitives &primitives) override
    {
        runs.push_back(primitives.count);
        const uint32_t corners = primitives.corners;
        for (size_t i = 0; i < primitives.count; ++i) {
            const uint32_t first = primitives.firsts[i];
            kept += i != 0 && first == primitives.firsts[i - 1] + 1 ? 1 : corners;
            GSPrimitiveBatch batch;
            batch.state = state;
            std::copy_n(primitives.vertices + first, corners, batch.vertices.begin());
            batch.vertexCount = static_cast<uint8_t>(corners);
            Submit(batch);
            order.push_back(batch.vertices[1].u * 16u + batch.state.fogR);
            all.push_back(batch);
            copies += corners;
        }
    }
    std::vector<size_t> runs;
    std::vector<uint32_t> order;
    std::vector<GSPrimitiveBatch> all;
    size_t copies = 0u, kept = 0u; // vertices
};

void primitiveRuns()
{
    Record record;
    Gate gate;
    record.drawGate = &gate; // everything waits staged behind the first run
    auto target = std::make_unique<RunProbe>(record);
    RunProbe &probe = *target;
    GSThreadedBackend backend(std::move(target));
    std::vector<uint32_t> expected;
    GSPrimitiveBatch draw{};
    draw.vertexCount = 3;
    auto put = [&](uint16_t number, uint8_t state) {
        draw.vertices[1].u = number;
        draw.state.fogR = state;
        backend.Submit(draw);
        expected.push_back(number * 16u + state);
    };
    put(0, 0);
    backend.Flush();
    gate.wait();
    for (uint16_t i = 1; i < 11; ++i) put(i, 1);
    put(11, 2);
    const int previous = std::fegetround();
    std::fesetround(FE_TOWARDZERO);
    put(12, 2);
    std::fesetround(previous);
    backend.TextureFlush();
    for (uint16_t i = 13; i < 2000; ++i) put(i, 3); // many times the publishing limit
    gate.release();
    backend.Sync(GSSyncReason::Finish);
    require(probe.order == expected, "runs changed the primitives or their order");
    require(record.rounding.size() == 2000 && record.rounding[12] == FE_TOWARDZERO &&
                record.rounding[11] == previous && record.rounding[13] == previous, "runs changed the rounding");
    require(probe.runs.size() > 4 && probe.runs.size() < 200 && probe.runs[1] == 10 && probe.runs[2] == 1 &&
                probe.runs[3] == 1, "runs are not grouped by state and rounding");
}

// Takes every primitive whole.
struct WholeProbe final : Probe
{
    using Probe::Probe;
    void Submit(const GSPrimitiveBatch &batch) override { all.push_back(batch); }
    std::vector<GSPrimitiveBatch> all;
};

void requireSame(const std::vector<GSPrimitiveBatch> &sent, const std::vector<GSPrimitiveBatch> &expected)
{
    // A triangle of a strip or a fan may come as one on its own; so may a line.
    const auto kind = [](const GSPrimitiveBatch &batch) {
        const GSPrimType type = batch.state.prim.type;
        return type == GS_PRIM_TRISTRIP || type == GS_PRIM_TRIFAN ? GS_PRIM_TRIANGLE
               : type == GS_PRIM_LINESTRIP                        ? GS_PRIM_LINE
                                                                  : type;
    };
    require(sent.size() == expected.size(), "the frontend's short way lost primitives");
    for (size_t i = 0u; i < sent.size(); ++i) {
        const GSPrimitiveBatch &a = sent[i], &b = expected[i];
        require(a.vertexCount == b.vertexCount && kind(a) == kind(b) && a.state.prim.iip == b.state.prim.iip &&
                    a.state.prim.tme == b.state.prim.tme && a.state.context.alpha == b.state.context.alpha,
                "the frontend's short way changed the state");
        for (uint32_t v = 0u; v < a.vertexCount; ++v) {
            const GSVertex &p = a.vertices[v], &q = b.vertices[v];
            require(p.x == q.x && p.y == q.y && p.z == q.z && p.r == q.r && p.g == q.g && p.b == q.b && p.a == q.a &&
                        p.q == q.q && p.s == q.s && p.t == q.t && p.u == q.u && p.v == q.v && p.fog == q.fog,
                    "the frontend's short way changed the vertices");
        }
    }
}

// What the frontend sends without its state again is what it sends whole.
void frontendStrips()
{
    Record record, wholeRecord;
    Gate gate;
    record.drawGate = &gate;
    auto target = std::make_unique<RunProbe>(record);
    RunProbe &probe = *target;
    auto whole = std::make_unique<WholeProbe>(wholeRecord);
    WholeProbe &expected = *whole;
    std::vector<uint8_t> vram(4u * 1024u * 1024u);
    GSRegisters registers{};
    GS shared, plain;
    shared.init(vram.data(), static_cast<uint32_t>(vram.size()), &registers);
    plain.init(vram.data(), static_cast<uint32_t>(vram.size()), &registers);
    shared.setRasterBackend(std::make_unique<GSThreadedBackend>(std::move(target)));
    plain.setRasterBackend(std::move(whole));
    const auto write = [&](uint8_t reg, uint64_t value) {
        shared.writeRegister(reg, value);
        plain.writeRegister(reg, value);
    };
    uint64_t number = 0u;
    const auto vertices = [&](unsigned count, unsigned hidden = ~0u) {
        for (unsigned i = 0u; i < count; ++i, ++number) {
            write(GS_REG_RGBAQ, number * 0x01030507u);
            write(GS_REG_UV, number);
            write(i == hidden ? GS_REG_XYZ3 : GS_REG_XYZ2, (number * 0x00110013u) | (number << 32u));
        }
    };
    for (unsigned type = GS_PRIM_POINT; type <= GS_PRIM_SPRITE; ++type) {
        write(GS_REG_PRIM, type);
        vertices(9u);
        vertices(9u, 4u);            // one that draws nothing
        write(GS_REG_TEXFLUSH, 0u);  // something in between
        vertices(5u);
        write(GS_REG_ALPHA_1, type); // another state in the middle of it
        vertices(5u);
        write(GS_REG_PRIM, type);    // from the start again, with the same state
        vertices(5u);
    }
    write(GS_REG_PRIM, GS_PRIM_TRISTRIP);
    vertices(5000u); // more than one lot
    gate.release();
    write(GS_REG_FINISH, 0u);
    requireSame(probe.all, expected.all);
    require(probe.kept * 2u < probe.copies, "the triangles of a strip do not share vertices");
}

// The vertices of a PACKED tag are taken together: the same primitives as
// from one register after another, whatever comes before and after them.
void packedVertices()
{
    Record record, wholeRecord;
    auto target = std::make_unique<RunProbe>(record);
    RunProbe &probe = *target;
    auto whole = std::make_unique<WholeProbe>(wholeRecord);
    WholeProbe &expected = *whole;
    std::vector<uint8_t> vram(4u * 1024u * 1024u);
    GSRegisters registers{};
    GS packed, plain;
    packed.init(vram.data(), static_cast<uint32_t>(vram.size()), &registers);
    plain.init(vram.data(), static_cast<uint32_t>(vram.size()), &registers);
    packed.setDebugHistoryPaused(true);
    plain.setDebugHistoryPaused(false); // one register after another
    packed.setRasterBackend(std::make_unique<GSThreadedBackend>(std::move(target)));
    plain.setRasterBackend(std::move(whole));

    std::mt19937 random(7u);
    const auto upTo = [&](uint32_t most) { return static_cast<uint32_t>(random() % (most + 1u)); };
    constexpr uint64_t kLayouts[] = {0x412u, 0x512u, 0x51u, 0x5u, 0x513u, 0x4u, 0x5512u, 0xE412u};
    for (uint32_t tag = 0u; tag < 4000u; ++tag) {
        std::vector<uint64_t> packet;
        const uint64_t layout = kLayouts[upTo(7u)];
        const uint32_t registersEach = layout > 0xFFFu ? 4u : layout > 0xFFu ? 3u : layout > 0xFu ? 2u : 1u;
        const uint32_t loops = tag % 100u == 0u ? 400u : upTo(12u);
        // Now and then a new primitive, of another type or just another start.
        const bool begins = upTo(2u) != 0u;
        const uint64_t prim = upTo(6u) | (upTo(9u) == 0u ? 8u : 0u) | 16u;
        packet.push_back(loops | (begins ? (1ull << 46u) | (prim << 47u) : 0ull) | (uint64_t(registersEach) << 60u));
        packet.push_back(layout);
        for (uint32_t i = 0u; i < loops * registersEach; ++i) {
            const uint32_t reg = (layout >> (4u * (i % registersEach))) & 15u;
            uint64_t lo = random() | (uint64_t(random()) << 32u), hi = random() | (uint64_t(random()) << 32u);
            if (reg == 2u) {
                const float s = float(upTo(1000u)) / 7.0f, t = float(upTo(1000u)) / 9.0f, q = float(upTo(3u));
                uint32_t bits[3];
                std::memcpy(&bits[0], &s, 4u);
                std::memcpy(&bits[1], &t, 4u);
                std::memcpy(&bits[2], &q, 4u);
                lo = bits[0] | (uint64_t(bits[1]) << 32u);
                hi = bits[2];
            } else if (reg == 4u || reg == 5u) {
                hi &= ~(1ull << 47u);
                if (upTo(5u) == 0u)
                    hi |= 1ull << 47u; // draws nothing
            } else if (reg == 14u) { // another register: the blend
                lo = upTo(1u) ? 0x42u : 0x48u;
                hi = GS_REG_ALPHA_1;
            }
            packet.push_back(lo);
            packet.push_back(hi);
        }
        const auto *const bytes = reinterpret_cast<const uint8_t *>(packet.data());
        // A few end too soon.
        const uint32_t size = static_cast<uint32_t>(packet.size() * 8u) - (loops > 1u && upTo(30u) == 0u ? 16u : 0u);
        packed.processGIFPacket(bytes, size);
        plain.processGIFPacket(bytes, size);
    }
    packed.writeRegister(GS_REG_FINISH, 0u);
    plain.writeRegister(GS_REG_FINISH, 0u);
    require(expected.all.size() > 5000u, "the packed vertices draw next to nothing");
    requireSame(probe.all, expected.all);
}

int main()
{
    try
    {
        orderedOwnership();
        joinedUpload();
        keptUpload();
    boundedQueue();
        primitiveRuns();
        frontendStrips();
        packedVertices();
        presentationBarrier();
        shutdownAndFailure();
        orderedPresentationTicket();
        presentationTicketFailures();
        frontendPresentationLifecycle(false);
        frontendPresentationLifecycle(true);
        frontendEnqueueSnapshot();
        std::puts("PASS GS worker: ordering, ownership, barriers, bounded queue, shutdown, failure, presentation tickets");
        return 0;
    }
    catch (const std::exception &error)
    {
        std::fprintf(stderr, "FAIL GS worker: %s\n", error.what());
        return 1;
    }
}
