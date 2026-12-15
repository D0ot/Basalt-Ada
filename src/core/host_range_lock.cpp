// src/core/host_range_lock.cpp - OS page lock as a HostRangeLock for parked conversation K/V buffers.
#include "basalt/core/conversation_cache.hpp"
#include "basalt/log.hpp"
#include "basalt/platform/memory.hpp"

#include <atomic>
#include <chrono>

namespace basalt::core {
namespace {

void note_short_lock(size_t asked, size_t got, const std::string& note) {
    static std::atomic<int64_t> last{0};
    const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
                            std::chrono::steady_clock::now().time_since_epoch()).count();
    int64_t prev = last.load();
    if (now - prev < 10 || !last.compare_exchange_strong(prev, now)) return;
    basalt::log::warn("basalt serve", "conversation cache: page lock took %zu of %zu MiB (%s)",
                      got >> 20, asked >> 20, note.c_str());
}

size_t lock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return 0;
    const basalt::platform::LockResult r = basalt::platform::lock_resident(const_cast<void*>(p), bytes);
    if (r.locked_bytes < bytes) note_short_lock(bytes, r.locked_bytes, r.note);
    return r.locked_bytes;
}

void unlock_range(const void* p, size_t bytes) {
    if (p == nullptr || bytes == 0) return;
    basalt::platform::unlock_resident(const_cast<void*>(p), bytes);
}

}  // namespace

const HostRangeLock kMlockRange = {lock_range, unlock_range};

void ConversationCache::enable_default_lock() {
    if (!enabled()) return;
    set_lock(&kMlockRange, [this] {
        bool known = false;
        const uint64_t spare = basalt::platform::ram_budget(&known);
        return known && spare < budget_ ? static_cast<size_t>(spare) : static_cast<size_t>(budget_);
    });
}

}  // namespace basalt::core
