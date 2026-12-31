// Separate allocation probe, not used for timing or production code.
#include "heap_probe.hpp"
#include "models.hpp"
#ifndef TINY_HEAP_PROBE_ACTIVE
#error "The test-only Eigen allocation hooks are missing"
#endif
using namespace bench;
namespace hp = heap_probe;
namespace tp = tiny_portable;
void *operator new(std::size_t n) {
    if (void *p = hp::allocate(n)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void operator delete(void *p) noexcept { hp::release(p); }
void operator delete[](void *p) noexcept { hp::release(p); }
void operator delete(void *p, std::size_t) noexcept { hp::release(p); }
void operator delete[](void *p, std::size_t) noexcept { hp::release(p); }

void measure(const Model &a) {
    std::vector<V> states(a.count);
    states[0] = a.x0;
    std::cout << a.id << ',' << a.n << ',' << a.m << ',' << a.N << ',' << a.cap << ',' << a.count;
    for (bool fast : {false, true}) {
        require(!hp::live && !hp::count, "stale allocations");
        Solver holder;
        a.make(holder);
        auto *s = holder.p;
        auto &w = *s->work;
        tp::enabled = fast;
        tp::local() = tp::Predictor{};
        hp::peak = hp::calls = 0;
        std::size_t retained = 0, first = 0, steady = 0;
        int success = 0;
        for (int k = 0; k < a.count; ++k) {
            a.input(s, states[k], k);
            const auto before = hp::calls;
            hp::recording = true;
            const int rc = tiny_solve(s);
            hp::recording = false;
            success += !rc;
            retained = std::max(retained, hp::live);
            if (!k) first = hp::calls;
            if (k >= a.count / 2) steady += hp::calls - before;
            if (!fast && k + 1 < a.count) states[k + 1] = w.Adyn * states[k] + w.Bdyn * w.u.col(0) + w.fdyn;
        }
        std::cout << ',' << success << ',' << hp::peak << ',' << retained << ',' << hp::calls << ','
                  << first << ',' << steady;
        tp::local() = tp::Predictor{};
    }
    std::cout << ',' << sizeof(tp::Predictor) << '\n';
}
int main() try {
    hp::recording = true;
    {
        V data = V::Ones(19);
        hp::recording = false;
        require(hp::live >= 19 * sizeof(tinytype), "missing Eigen allocation");
    }
    require(!hp::live && !hp::count, "missing Eigen release");
    std::cout << "model,nx,nu,N,cap,calls,solved_base,peak_base,retained_base,allocations_base,"
                 "first_allocations_base,last_half_allocations_base,solved_fast,peak_fast,"
                 "retained_fast,allocations_fast,first_allocations_fast,last_half_allocations_fast,"
                 "predictor_object_bytes\n";
    for (auto a : suite()) {
        measure(a);
        if (a.id == "hover") {
            a.cap = 1000;
            measure(a);
        }
    }
    require(!hp::live && !hp::count, "outstanding solver allocations");
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL " << e.what() << '\n';
    return 1;
}
