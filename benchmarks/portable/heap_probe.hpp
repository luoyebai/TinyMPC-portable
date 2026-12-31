#pragma once
// Test-only allocation accounting. A small, uninstrumented ledger keeps
// addresses so an allocation made outside tiny_solve does not get charged
// to it if the solver later releases that memory.
#include <cstddef>
#include <cstdlib>
#include <new>

namespace heap_probe {
struct Block {
    void *p;
    std::size_t n;
};
inline Block ledger[8192];
inline std::size_t count = 0, live = 0, peak = 0, calls = 0;
inline bool recording = false;
inline void note(void *p, std::size_t n) {
    if (!p || !recording) return;
    if (count == sizeof(ledger) / sizeof(*ledger)) std::abort();
    ledger[count++] = {p, n};
    live += n;
    if (peak < live) peak = live;
    ++calls;
}
inline void forget(void *p) {
    if (!p) return;
    for (std::size_t i = count; i; --i) {
        if (ledger[i - 1].p != p) continue;
        live -= ledger[i - 1].n;
        ledger[i - 1] = ledger[--count];
        return;
    }
}
inline void *allocate(std::size_t n) {
    void *p = std::malloc(n ? n : 1);
    note(p, n);
    return p;
}
inline void release(void *p) {
    forget(p);
    std::free(p);
}
inline void *resize(void *p, std::size_t n) {
    forget(p);
    void *q = std::realloc(p, n);
    if (n && !q) std::abort();
    note(q, n);
    return q;
}
} // namespace heap_probe
