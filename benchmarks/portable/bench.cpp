#include "models.hpp"
#include <chrono>
#include <iomanip>
#include <numeric>
#include <sstream>

namespace {
using namespace bench;
namespace tp = tiny_portable;
using Clock = std::chrono::steady_clock;
struct Point {
    V x;
    int rc[2] = {}, it[2] = {};
    bool prediction = false, suffix = false;
};
struct Batch {
    std::vector<double> avg, common, first, all, warm;
    int iterations = 0, solved = 0;
};
double quantile(std::vector<double> v, double p = .5) {
    if (v.empty()) return -1;
    std::sort(v.begin(), v.end());
    return v[std::min(size_t(p * v.size()), v.size() - 1)];
}
template <typename T> void field(const T &v) { std::cout << ',' << v; }
double violations(const TinySolver *s, bool future_only = false) {
    const auto &w = *s->work;
    const auto &opt = *s->settings;
    double v = 0;
    for (int part = 0; part < 2; ++part) {
        const bool state = part == 0;
        const M &x = state ? s->solution->x : s->solution->u;
        if (state ? opt.en_state_bound : opt.en_input_bound) {
            const M &lo = state ? w.x_min : w.u_min;
            const M &hi = state ? w.x_max : w.u_max;
            v = std::max({v, (x - hi).maxCoeff(), (lo - x).maxCoeff()});
        }
        for (int t = int(future_only && state); t < x.cols(); ++t) {
            if (state ? opt.en_state_linear : opt.en_input_linear) {
                const M &A = state ? w.Alin_x : w.Alin_u;
                const V &b = state ? w.blin_x : w.blin_u;
                if (b.size()) v = std::max(v, (A * x.col(t) - b).maxCoeff());
            }
            if (state ? opt.en_tv_state_linear : opt.en_tv_input_linear) {
                const M &A = state ? w.tv_Alin_x : w.tv_Alin_u;
                const M &b = state ? w.tv_blin_x : w.tv_blin_u;
                auto count = b.rows();
                if (count)
                    v = std::max(v, (A.middleRows(t * count, count) * x.col(t) - b.col(t)).maxCoeff());
            }
            if (state ? opt.en_state_soc : opt.en_input_soc) {
                auto &starts = state ? w.Acx : w.Acu;
                auto &lengths = state ? w.qcx : w.qcu;
                auto &mu = state ? w.cx : w.cu;
                for (int j = 0; j < starts.size(); ++j) {
                    int k = starts[j], d = lengths[j] - 1;
                    v = std::max(v, x.col(t).segment(k, d).norm() - mu[j] * x(k + d, t));
                }
            }
        }
    }
    return v;
}

// Numerical payload currently owned by the predictor. Excludes allocator
// overhead, STL/Eigen metadata and temporary factorizations during setup.
size_t payload_bytes(const tp::Predictor &predictor) {
    const auto &p = predictor.problem;
    const auto &c = p.policy;

    size_t bytes = 0;
    auto add = [&](const auto &...arrays) { ((bytes += arrays.size() * sizeof(tinytype)), ...); };
    add(c.A, c.B, c.Ft, c.K, c.M, c.P, c.f, c.ap, c.bp, c.Q, c.R, c.refX, c.refU, c.terminal, c.h, c.next,
        c.t, c.ff, c.response);
    add(c.KT, c.MT, c.Einv, c.dyn.diag, p.slopes);
    bytes += c.dyn.off.size() * sizeof(tp::Transition::Entry);
    add(c.preview.v, c.preview.anchor, c.preview.coeff, c.preview.base);
    for (const auto &z : c.preview.basis)
        add(z.effect, z.sample);
    add(c.gain, c.control, c.bias);
    add(p.input_map, p.free, p.trial, p.lambda, p.inverse, p.left, p.pivot_col, p.rhs);
    for (const auto &d : p.columns)
        add(d.result, d.normal);
    return bytes;
}

// Repeat the unmodified upstream sweep on a copy of the returned workspace.
// This is outside timing and does not share the new elimination code.
double upstream_recheck(TinySolver *solver, bool inverse) {
    auto w = *solver->work;
    auto s = *solver;
    s.work = &w;
    const auto &sol = *s.solution;
    const double pri = std::max(w.primal_residual_state, w.primal_residual_input);
    const double dua = std::max(w.dual_residual_state, w.dual_residual_input);
    require(termination_condition(&s), "original stopping check");
    require(std::max(w.primal_residual_state, w.primal_residual_input) == pri &&
                std::max(w.dual_residual_state, w.dual_residual_input) == dua,
            "reported residuals");
    if (inverse) {
        // Recreate the recovered seed as well as the next iterate.
        w.vnew = w.v;
        w.znew = w.z;
        update_linear_cost(&s);
        backward_pass_grad(&s);
        forward_pass(&s);
        update_slack(&s);
        update_dual(&s);
        require(termination_condition(&s), "reconstructed inverse seed");
        require((w.u - sol.u).cwiseAbs().maxCoeff() < s.settings->abs_pri_tol &&
                    (w.x - sol.x).cwiseAbs().maxCoeff() < s.settings->abs_pri_tol,
                "reconstructed primal");
        w = *solver->work;
    }
    w.v = w.vnew;
    w.z = w.znew;
    update_linear_cost(&s);
    backward_pass_grad(&s);
    forward_pass(&s);
    update_slack(&s);
    update_dual(&s);
    require(termination_condition(&s), "fresh upstream step");
    return std::max((sol.x - w.vnew).cwiseAbs().maxCoeff(), (sol.u - w.znew).cwiseAbs().maxCoeff());
}

void run(const Model &a, int repeats, bool reference) {
    Solver holder;
    a.make(holder);
    auto *s = holder.p;
    auto &w = *s->work;
    const TinyWorkspace initial = w;
    const TinyCache cache = *s->cache;
    const TinySettings settings = *s->settings;
    const TinySolution sol = *s->solution;
    auto reset = [&](bool fast) {
        w = initial;
        *s->cache = cache;
        *s->solution = sol;
        *s->settings = settings;
        tp::enabled = fast;
        tp::builds = 0;
        tp::local() = tp::Predictor{};
    };
    std::vector<Point> ps(a.count);
    Batch result[2];
    V x = a.x0;
    int hits = 0, common = 0, loss = 0, gain = 0, max_rank = 0, passes = 0, misses = 0;
    double maxpri = 0, maxdua = 0, maxdyn = 0, peak_du = 0, violation[2] = {}, pred_v = 0;
    int violated[2] = {}, suffix_calls = 0, suffix_violations = 0, preview = 0, rechecks = 0;
    double max_recheck = 0, suffix_future = 0;
    int future_violations = 0;
    size_t payload = 0;
    std::vector<M> ub(a.count), uf(a.count), xf(a.count);
    for (int side = 0; side < 2; ++side) {
        reset(side != 0);
        for (int k = 0; k < a.count; ++k) {
            Point &p = ps[k];
            if (!side) p.x = x;
            a.input(s, p.x, k);
            p.rc[side] = tiny_solve(s);
            p.it[side] = s->solution->iter;
            result[side].solved += !p.rc[side];
            result[side].iterations += w.iter;
            require(w.iter == p.it[side] && (w.status == 1) == (!p.rc[side]) &&
                        s->solution->solved == int(!p.rc[side]),
                    "status mismatch");
            double v = 0;
            if (!p.rc[side]) {
                v = violations(s);
                violation[side] = std::max(violation[side], v);
                violated[side] += v > a.tol;
            }
            if (side) {
                p.prediction = tp::accepted;
                p.suffix = tp::suffix_seed;
                auto &problem = tp::local().problem;
                if (p.prediction || (p.suffix && !p.rc[side])) {
                    ++rechecks;
                    max_recheck =
                        std::max(max_recheck, upstream_recheck(s, p.prediction && problem.implicit_seed));
                    require(max_recheck < a.tol, "upstream agreement");
                }
                preview += int(p.prediction && problem.policy.extrapolated);
                if (!p.rc[side]) {
                    const double future = violations(s, true);
                    future_violations += future > a.tol;
                    if (p.suffix) {
                        ++suffix_calls;
                        suffix_violations += v > a.tol;
                        suffix_future = std::max(suffix_future, future);
                        require(!tp::initial_feasible(w, *s->settings) && future < a.tol,
                                "invalid suffix initialization");
                    }
                }
                payload = std::max(payload, payload_bytes(tp::local()));
                if (p.prediction) {
                    pred_v = std::max(pred_v, v);
                    require(v < a.tol, "predicted constraint violation");
                }
                if (std::getenv("TINY_TRACE")) {
                    const auto &q = tp::local().problem;
                    std::cerr << a.id << " step " << k << ", accept " << p.prediction << ", rank "
                              << q.basis.size() << ", passes " << tp::last_passes << ", columns "
                              << tp::last_misses << ", iters " << p.it[0];
                    if (a.id == "linear")
                        std::cerr << ", initial excess " << w.Alin_x.row(0).dot(p.x) - w.blin_x[0];
                    if (a.id == "tv_linear")
                        std::cerr << ", initial excess " << w.tv_Alin_x.row(0).dot(p.x) - w.tv_blin_x(0, 0);
                    std::cerr << ", preview " << q.policy.extrapolated << ", suffix " << p.suffix;
                    std::cerr << '\n';
                }
                hits += int(p.prediction);
                max_rank = std::max(max_rank, tp::last_rank);
                passes += tp::last_passes;
                misses += tp::last_misses;
                if (p.prediction) require(!p.rc[1] && w.iter == 1, "acceptance status");
                common += (!p.rc[0] && !p.rc[1]);
                loss += (!p.rc[0] && p.rc[1]);
                gain += (p.rc[0] && !p.rc[1]);
                uf[k] = s->solution->u;
                xf[k] = s->solution->x;
                if (!p.rc[0] && !p.rc[1])
                    peak_du = std::max(peak_du, (uf[k].col(0) - ub[k].col(0)).cwiseAbs().maxCoeff());
                if (!p.rc[1]) {
                    require(w.x.allFinite() && w.u.allFinite() && xf[k].allFinite() && uf[k].allFinite(),
                            "non-finite solution");
                    maxpri = std::max({maxpri, w.primal_residual_state, w.primal_residual_input});
                    maxdua = std::max({maxdua, w.dual_residual_state, w.dual_residual_input});
                    require(maxpri < a.tol && maxdua < a.tol, "user tolerance");
                    for (int j = 0; j < a.N - 1; ++j) {
                        V r = xf[k].col(j + 1) - w.Adyn * xf[k].col(j) - w.Bdyn * uf[k].col(j) - w.fdyn;
                        maxdyn = std::max(maxdyn, r.cwiseAbs().maxCoeff());
                    }
                }
            } else {
                ub[k] = s->solution->u;
                x = w.Adyn * p.x + w.Bdyn * w.u.col(0) + w.fdyn;
            }
        }
    }
    const int builds = tp::builds;
    // Timing excludes setting x0 and references, includes all work inside
    // tiny_solve. Clear the model cache before every sequence on both sides.
    for (int b = -2; b < repeats; ++b)
        for (int r = 0; r < 2; ++r) {
            int side = r ^ ((b + 2) % 2);
            reset(side != 0);
            auto &m = result[side];
            double total = 0, successful = 0, first = 0;
            for (int k = 0; k < a.count; ++k) {
                const auto &p = ps[k];
                a.input(s, p.x, k);
                const auto start = Clock::now();
                int rc = tiny_solve(s);
                const auto end = Clock::now();
                require(rc == p.rc[side] && w.iter == p.it[side] && (!side || p.prediction == tp::accepted),
                        "non-repeatable");
                const double us = std::chrono::duration<double, std::micro>(end - start).count();
                if (k == 0) first = us;
                total += us;
                if (!p.rc[0] && !p.rc[1]) successful += us;
                if (b >= 0) m.all.push_back(us);
            }
            if (b >= 0) {
                m.avg.push_back(total / a.count);
                m.first.push_back(first);
                m.warm.push_back((total - first) / (a.count - 1));
                if (common) m.common.push_back(successful / common);
            }
        }
    int nref = 0, nsuffix = 0;
    double suffix_dx = 0, suffix_du = 0;
    double dxref = 0, duref = 0, dubref = 0;
    // Converged fixed points of upstream are the reference for the *actual*
    // recursion. Do not change rho or substitute a textbook terminal cost.
    if (reference && !settings.adaptive_rho) {
        reset(false);
        s->settings->abs_pri_tol = s->settings->abs_dua_tol = 1e-10;
        s->settings->max_iter = 250000;
        for (int k = 0; k < a.count; ++k) {
            if (!ps[k].prediction) continue;
            a.input(s, ps[k].x, k);
            if (tiny_solve(s)) {
                std::cerr << "Reference did not converge: " << a.id << " step " << k << "\n";
                continue;
            }
            ++nref;
            duref = std::max(duref, (uf[k] - s->solution->u).cwiseAbs().maxCoeff());
            dxref = std::max(dxref, (xf[k] - s->solution->x).cwiseAbs().maxCoeff());
            if (!ps[k].rc[0]) dubref = std::max(dubref, (ub[k] - s->solution->u).cwiseAbs().maxCoeff());
        }
    }
    // The immutable measurement can make the state inequalities
    // infeasible. Keep these warm starts out of the feasible-hit counts.
    if (reference && suffix_calls) {
        reset(false);
        s->settings->abs_pri_tol = s->settings->abs_dua_tol = 1e-10;
        s->settings->max_iter = 250000;
        for (int k = 0; k < a.count; ++k) {
            if (!ps[k].suffix || ps[k].rc[1]) continue;
            a.input(s, ps[k].x, k);
            if (tiny_solve(s)) continue;
            ++nsuffix;
            suffix_dx = std::max(suffix_dx, (xf[k] - s->solution->x).cwiseAbs().maxCoeff());
            suffix_du = std::max(suffix_du, (uf[k] - s->solution->u).cwiseAbs().maxCoeff());
        }
    }
    const auto &b = result[0];
    const auto &f = result[1];
    std::cout << a.id;
    field(a.n);
    field(a.m);
    field(a.N);
    field(a.rho);
    field(a.tol);
    field(a.cap);
    field(a.count);
    field(b.solved);
    field(f.solved);
    field(loss);
    field(gain);
    field(hits);
    field(builds);
    field(max_rank);
    field(passes);
    field(misses);
    field(double(b.iterations) / a.count);
    field(double(f.iterations) / a.count);
    field(quantile(b.avg));
    field(quantile(f.avg));
    field(quantile(b.avg) / quantile(f.avg));
    field(common ? quantile(b.common) / quantile(f.common) : -1.);
    field(quantile(b.first));
    field(quantile(f.first));
    field(quantile(b.warm));
    field(quantile(f.warm));
    field(quantile(b.all, .95));
    field(quantile(f.all, .95));
    field(quantile(b.all, .99));
    field(quantile(f.all, .99));
    field(maxpri);
    field(maxdua);
    field(maxdyn);
    field(peak_du);
    field(nref);
    field(nref ? dxref : -1);
    field(nref ? duref : -1);
    field(nref ? dubref : -1);
    field(violation[0]);
    field(violation[1]);
    field(violated[0]);
    field(violated[1]);
    field(pred_v);
    field(payload);
    field(suffix_calls);
    field(suffix_violations);
    field(suffix_future);
    field(future_violations);
    field(preview);
    field(rechecks);
    field(max_recheck);
    field(nsuffix);
    field(nsuffix ? suffix_dx : -1);
    field(nsuffix ? suffix_du : -1);
    std::cout << std::endl;
}
} // namespace

int main(int argc, char **argv) try {
    int repeats = argc > 1 ? std::stoi(argv[1]) : 11;
    const bool reference = argc > 2 && std::string(argv[2]) == "ref";
    const std::string only = argc > 3 ? argv[3] : "";
    require(repeats > 0, "repetitions");
    std::cout
        << std::setprecision(10)
        << "model,nx,nu,N,rho,tolerance,cap,calls,solved_base,solved_fast,lost,gained,hits,builds,max_"
           "rank,"
           "working_set_passes,new_columns,base_iter,fast_iter,base_us,fast_us,speedup,common_speedup,"
           "base_first_us,fast_first_us,base_repeat_us,fast_repeat_us,base_p95,fast_p95,base_p99,fast_"
           "p99,"
           "pri,dual,dynamics,delta_u0,reference_count,x_vs_ref,u_vs_ref,base_u_vs_ref,"
           "max_violation_base,max_violation_fast,violations_base,violations_fast,max_violation_pred,"
           "payload_bytes,suffix_seeds,suffix_violations,max_suffix_future,violations_future_fast,"
           "preview_hits,rechecks,max_new_step_delta,suffix_ref_count,suffix_x_vs_ref,suffix_u_vs_ref"
        << std::endl;
    if (only == "rho_grid") {
        auto a = affine("rho_grid", 5, 2, 17, 3);
        for (double rho : {.01, .1, 1., 10., 100.}) {
            a.rho = rho;
            run(a, repeats, reference);
        }
        return 0;
    }
    for (Model a : suite()) {
        if (!only.empty() && a.id != only) continue;
        run(a, repeats, reference);
        if (a.id == "hover") {
            a.cap = 1000;
            run(a, repeats, reference);
            a.tol = 1e-6;
            a.cap = 100;
            run(a, repeats, reference);
        }
        if (a.id == "equilibrium" || a.id == "near" || a.id == "steady" || a.id == "rocket_soc" ||
            a.id == "adaptive")
            continue;
        a.tol = 1e-6;
        a.cap = 1000;
        run(a, repeats, reference);
    }
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 1;
}
