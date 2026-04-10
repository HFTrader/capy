//
// Stripped-down benchmark: synchronous completion only, no thread pool.
// Measures pure async machinery overhead without mutex/condvar noise.
//
// This isolates the actual cost difference between awaitables and senders
// by removing the dominant cost (thread pool synchronization) from the measurement.
//

#include "allocation_tracker.hpp"
#include "sndr_read_stream.hpp"
#include "sndr_any_read_stream.hpp"
#include "sndr_io_read_stream.hpp"
#include "sndr_sync_read_stream.hpp"
#include "ioaw_read_stream.hpp"
#include "ioaw_io_read_stream.hpp"
#include "ioaw_sync_read_stream.hpp"
#include "sender_awaitable.hpp"
#include "awaitable_sender.hpp"
#include "repeat_until.hpp"
#include "sender_io_env.hpp"

#include <boost/capy.hpp>
#include <boost/capy/io/any_read_stream.hpp>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <x86intrin.h>

namespace bex = beman::execution;
namespace capy = boost::capy;

static counting_memory_resource g_counting_resource{
    capy::get_recycling_memory_resource()};

auto get_counting_resource() -> std::pmr::memory_resource*
{
    return &g_counting_resource;
}

static constexpr int OPS       = 20'000'000;
static constexpr int OUTER     = 2'000;
static constexpr int INNER     = 10'000;
static constexpr int NUM_RUNS  = 10;  // more runs for better stats

struct result {
    double ns;
    int64_t allocs;
    uint64_t cycles;
};

// ===================================================================
// Synchronous awaitable — capy::task on inline executor
// ===================================================================

template <class Stream>
capy::task<> sync_aw_session(Stream& stream)
{
    char buf[64];
    for (int i = 0; i < INNER; ++i)
        (void)co_await stream.read_some(
            capy::mutable_buffer(buf, sizeof(buf)));
}

template <class Stream>
capy::task<> sync_aw_accept(Stream& stream, result& out)
{
    auto before = g_alloc_count.load(std::memory_order_relaxed);
    auto t0 = __rdtsc();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < OUTER; ++i)
        co_await sync_aw_session(stream);
    auto elapsed = std::chrono::steady_clock::now() - start;
    auto t1 = __rdtsc();
    auto after = g_alloc_count.load(std::memory_order_relaxed);
    out.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    out.allocs = after - before;
    out.cycles = t1 - t0;
}

// ===================================================================
// Synchronous sender — bex::task with as_awaitable bypass
// ===================================================================

template <class Stream>
bex::task<void, io_env> sync_sndr_session(Stream& stream)
{
    char buf[64];
    for (int i = 0; i < INNER; ++i)
        (void)co_await stream.read_some(
            capy::mutable_buffer(buf, sizeof(buf)));
}

template <class Stream>
bex::task<void, io_env> sync_sndr_accept(
    Stream& stream, result& out,
    std::allocator_arg_t = {},
    std::pmr::polymorphic_allocator<std::byte> = {})
{
    auto before = g_alloc_count.load(std::memory_order_relaxed);
    auto t0 = __rdtsc();
    auto start = std::chrono::steady_clock::now();
    for (int i = 0; i < OUTER; ++i)
        co_await sync_sndr_session(stream);
    auto elapsed = std::chrono::steady_clock::now() - start;
    auto t1 = __rdtsc();
    auto after = g_alloc_count.load(std::memory_order_relaxed);
    out.ns = std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count();
    out.allocs = after - before;
    out.cycles = t1 - t0;
}

void print_results(const char* name, result runs[], int n)
{
    double sum_ns = 0, sum_ns2 = 0;
    double sum_cy = 0;
    double ops = OPS;
    for (int i = 0; i < n; ++i) {
        double v = runs[i].ns / ops;
        sum_ns += v;
        sum_ns2 += v * v;
        sum_cy += (double)runs[i].cycles / ops;
    }
    double mean = sum_ns / n;
    double var = sum_ns2 / n - mean * mean;
    double sd = std::sqrt(var > 0 ? var : 0);
    double mean_cy = sum_cy / n;
    double al = (double)runs[0].allocs / ops;
    std::printf("  %-28s %6.1f +/- %4.1f ns/op  %5.1f cy/op  %d al/op\n",
                name, mean, sd, mean_cy, (int)al);
}

int main()
{
    std::printf("Sync-only benchmark: %d ops, %d runs (no thread pool)\n\n", OPS, NUM_RUNS);

    // --- Awaitable path (capy::task) ---
    std::printf("capy::task (awaitable, synchronous completion):\n");
    {
        // Sync stream
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            capy::thread_pool pool(1);
            ioaw_sync_read_stream stream;
            result out{};
            capy::run_async(pool.get_executor())(
                sync_aw_accept(stream, out));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Sync stream", runs, NUM_RUNS);
    }
    {
        // Native stream (async but still single-threaded)
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            capy::thread_pool pool(1);
            ioaw_read_stream stream;
            result out{};
            capy::run_async(pool.get_executor())(
                sync_aw_accept(stream, out));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Native stream", runs, NUM_RUNS);
    }
    {
        // Type-erased stream
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            capy::thread_pool pool(1);
            ioaw_read_stream concrete;
            capy::any_read_stream stream(&concrete);
            result out{};
            capy::run_async(pool.get_executor())(
                sync_aw_accept(stream, out));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Type-erased stream", runs, NUM_RUNS);
    }

    std::printf("\nbex::task (sender, synchronous completion):\n");
    {
        // Sync stream
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            sender_thread_pool pool(1);
            sndr_sync_read_stream stream;
            auto sched = pool.get_scheduler();
            auto* mr = get_counting_resource();
            result out{};
            bex::sync_wait(bex::starts_on(sched,
                sync_sndr_accept(stream, out,
                    std::allocator_arg,
                    std::pmr::polymorphic_allocator<std::byte>(mr))));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Sync stream", runs, NUM_RUNS);
    }
    {
        // Native stream
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            sender_thread_pool pool(1);
            sndr_read_stream stream{&pool};
            auto sched = pool.get_scheduler();
            auto* mr = get_counting_resource();
            result out{};
            bex::sync_wait(bex::starts_on(sched,
                sync_sndr_accept(stream, out,
                    std::allocator_arg,
                    std::pmr::polymorphic_allocator<std::byte>(mr))));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Native stream", runs, NUM_RUNS);
    }
    {
        // Type-erased stream
        result runs[NUM_RUNS];
        for (int r = -1; r < NUM_RUNS; ++r) {
            sender_thread_pool pool(1);
            sndr_any_read_stream stream(sndr_read_stream{&pool});
            auto sched = pool.get_scheduler();
            auto* mr = get_counting_resource();
            result out{};
            bex::sync_wait(bex::starts_on(sched,
                sync_sndr_accept(stream, out,
                    std::allocator_arg,
                    std::pmr::polymorphic_allocator<std::byte>(mr))));
            pool.join();
            if (r >= 0) runs[r] = out;
        }
        print_results("Type-erased stream", runs, NUM_RUNS);
    }

    return 0;
}
