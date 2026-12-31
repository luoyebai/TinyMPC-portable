#include "models.hpp"
#include <iomanip>
#include <random>

namespace {
using namespace bench;
namespace tp = tiny_portable;
std::mt19937 rng(68419137);
double random_unit() { return (rng() / double(rng.max()) - .5) * 2.; }

template <class T> void fill(T &a, double scale = 1.) {
    for (Eigen::Index i = 0; i < a.size(); ++i)
        a.data()[i] = scale * random_unit();
}
double infdiff(const M &a, const M &b) {
    require(a.allFinite() && b.allFinite(), "nonfinite");
    return (a - b).cwiseAbs().maxCoeff();
}
double residual(const TinyWorkspace &w) {
    return std::max(
        {w.primal_residual_input, w.primal_residual_state, w.dual_residual_input, w.dual_residual_state});
}
void check_band() {
    double worst = 0;
    for (int k = 0; k < 100; ++k) {
        auto a = affine("rho", 1 + rng() % 10, 1 + rng() % 6, 2 + rng() % 30, 5);
        Solver s;
        a.make(s);
        auto &w = *s.p->work;
        fill(w.u);
        fill(w.x);
        fill(w.g);
        fill(w.y);
        fill(w.vnew);
        fill(w.znew);
        fill(w.Xref);
        fill(w.Uref);
        RhoAdapter dense{}, blocks{};
        dense.clip = blocks.clip = false;
        RhoBenchmarkResult d{}, b{};
        benchmark_rho_adaptation(&dense, w.x, w.u, w.vnew, w.znew, w.g, w.y, s.p->cache, &w, w.N, &d);
        tp::stagewise_rho(blocks, s.p, b);
        auto err = [](double x, double y) { return std::abs(x - y) / (1 + std::abs(x)); };
        worst = std::max(
            {worst, err(d.pri_res, b.pri_res), err(d.dual_res, b.dual_res), err(d.final_rho, b.final_rho)});
        require(blocks.A_matrix.size() == 0 && blocks.P_matrix.size() == 0, "dense allocation");
    }
    require(worst < 1e-12, "rho mismatch");
    std::cout << "stagewise_rho cases=100 max_scaled_error=" << worst << '\n';
}

void check_fallback() {
    int cases = 0;
    for (int mode = 0; mode < 8; ++mode) {
        auto a = integrator("integrator");
        a.tol = 1e-7;
        Solver l, r;
        a.make(l);
        a.make(r);
        for (auto *s : {l.p, r.p}) {
            a.input(s, a.x0, 3);
            auto &w = *s->work;
            auto &opt = *s->settings;
            switch (mode) {
            case 0:
                opt.max_iter = 1;
                break;
            case 1:
                opt.check_termination = 3;
                break;
            case 2:
                w.x(0, 0) = 15;
                opt.max_iter = 30;
                break;
            case 3:
                opt.max_iter = 0;
                break;
            case 4:
                opt.max_iter = 2;
                w.u_min.setConstant(-.01);
                w.u_max.setConstant(.01);
                break;
            case 5:
                w.x_max(0, 1) = w.x_min(0, 1) = -1;
                opt.max_iter = 12;
                break;
            case 6:
                opt.abs_pri_tol = opt.abs_dua_tol = 1e-30;
                opt.max_iter = 50;
                break;
            case 7: {
                // The free solution is outside this cone. Exercise rejection
                // after the speculative check and verify rollback exactly.
                break;
            }
            }
        }
        if (mode == 7) {
            auto cone = affine("cone", 3, 3, 9, 5);
            Solver q, t;
            cone.make(q);
            cone.make(t);
            for (auto *s : {q.p, t.p}) {
                cone.input(s, cone.x0, 1);
                Eigen::VectorXi i = Eigen::VectorXi::Zero(1), dim = Eigen::VectorXi::Constant(1, 3);
                require(!tiny_set_cone_constraints(s, i, dim, V::Ones(1), Eigen::VectorXi(),
                                                   Eigen::VectorXi(), V()),
                        "set cone");
                s->settings->en_state_soc = 1;
                s->settings->max_iter = 40;
                s->work->x(2, 0) = -1;
            }
            tp::enabled = false;
            int rc = tiny_solve(q.p);
            tp::enabled = true;
            require(tiny_solve(t.p) == rc && !tp::accepted, "cone rollback");
            require(infdiff(q.p->work->x, t.p->work->x) == 0 &&
                        infdiff(q.p->work->gc, t.p->work->gc) == 0 &&
                        infdiff(q.p->solution->u, t.p->solution->u) == 0,
                    "cone trajectory");
        } else {
            tp::enabled = false;
            int rc = tiny_solve(l.p);
            tp::enabled = true;
            require(tiny_solve(r.p) == rc && !tp::accepted, "fallback status " + std::to_string(mode));
            require(l.p->solution->iter == r.p->solution->iter &&
                        infdiff(l.p->solution->x, r.p->solution->x) == 0 &&
                        infdiff(l.p->solution->u, r.p->solution->u) == 0 &&
                        infdiff(l.p->work->g, r.p->work->g) == 0 &&
                        infdiff(l.p->work->y, r.p->work->y) == 0,
                    "fallback state");
        }
        ++cases;
    }
    std::cout << "fallback cases=" << cases << " identical=1\n";
}

void check_key() {
    tp::enabled = true;
    tp::builds = 0;
    tp::local() = tp::Predictor{};
    auto a = affine("key", 5, 2, 14, 10);
    a.tol = 1e-8;
    Solver s;
    a.make(s);
    auto *p = s.p;
    auto &w = *p->work;
    auto pass = [&](int expected) {
        V x = a.x0;
        x[0] += 0.01 * expected;
        a.input(p, x, expected);
        p->work->Xref(0, 1) += p->work->u_max(1, 0) * 0.01;
        const int rc = tiny_solve(p);
        require(!rc && tp::accepted && tp::builds == expected,
                "key mismatch expected=" + std::to_string(expected) + " rebuilds=" +
                    std::to_string(tp::builds) + " accepted=" + std::to_string(tp::accepted));
    };
    pass(1);
    w.Xref(0, 2) += .04;
    require(!tiny_solve(p) && tp::accepted && tp::builds == 1, "reference update");
    w.u_max(1, 0) = 2;
    pass(1);
    w.Q[0] *= 1.1;
    require(!tiny_set_cache_rho(p, a.rho), "new weight");
    pass(2);
    w.Bdyn(0, 1) += .027;
    require(!tiny_set_cache_rho(p, a.rho), "new B");
    pass(3);
    w.fdyn[2] += .014;
    require(!tiny_set_cache_rho(p, a.rho), "new f");
    pass(4);
    require(!tiny_set_cache_rho(p, a.rho * 2.), "new rho");
    pass(5);
    Solver t;
    a.make(t);
    a.input(t.p, a.x0, 3);
    require(!tiny_solve(t.p) && tp::builds == 6, "interleaved A");
    pass(7);
    std::cout << "cache model_rebuilds=" << tp::builds << " bound_ref_rebuilds=0\n";
}

// Independent check for box examples. Regard the original, unconstrained
// ADMM subproblem as an affine black box R(v) = a + H v. Assemble its
// full matrix by probing unit vectors, then solve the piecewise-linear
// fixed point with a dense full-pivot factorization. No policy matrices,
// response columns or inverse updates from the predictor are used.
void check_dense() {
    int cases = 0, constrained = 0;
    double error = 0;
    for (auto a : {quad_model("hover"), quad_model("near"), pole(), integrator("integrator"),
                   affine("affine5", 5, 2, 17, 3), affine("saturated", 6, 3, 22, .14)}) {
        a.tol = 1e-8;
        a.cap = 1000;
        Solver t, raw;
        a.make(t);
        a.make(raw);
        auto &w = *raw.p->work;
        const int nx = a.n * a.N, nu = a.m * (a.N - 1), size = nx + nu;
        auto stack = [&](const M &x, const M &u) {
            V v(size);
            v.head(nx) = Eigen::Map<const V>(x.data(), nx);
            v.tail(nu) = Eigen::Map<const V>(u.data(), nu);
            return v;
        };
        auto map = [&](int j) {
            w.vnew.setZero();
            w.znew.setZero();
            if (j >= 0) (j < nx ? w.vnew.data()[j] : w.znew.data()[j - nx]) = 1;
            update_linear_cost(raw.p);
            backward_pass_grad(raw.p);
            forward_pass(raw.p);
            return stack(w.x, w.u);
        };
        // The linear part is independent of references and x0. Use zero
        // references when extracting it to avoid large constant offsets.
        V offset = map(-1);
        M H(size, size);
        for (int j = 0; j < size; ++j)
            H.col(j) = map(j) - offset;
        const M L = M::Identity(size, size) - H;
        V lo = stack(a.xl, a.ul), hi = stack(a.xh, a.uh), state = a.x0;
        for (int step = 0; step < 4; ++step) {
            a.input(t.p, state, step);
            a.input(raw.p, state, step);
            tp::enabled = true;
            int rc = tiny_solve(t.p);
            state = t.p->work->x.col(1);
            if (!tp::accepted) continue;
            require(!rc, "dense predictor status");
            V dual = stack(t.p->work->g, t.p->work->y);
            V z = stack(t.p->solution->x, t.p->solution->u);
            V rhs = map(-1);
            V fixed = V::Zero(size);
            M lhs = L;
            bool active = false;
            for (int j = 0; j < size; ++j) {
                if (std::abs(dual[j]) <= 1e-10) continue;
                active = true;
                fixed[j] = dual[j] > 0 ? hi[j] : lo[j];
                lhs.col(j) = H.col(j);
            }
            rhs.noalias() -= L * fixed;
            Eigen::FullPivLU<M> fact(lhs);
            require(fact.isInvertible(), "dense reference rank");
            V sol = fact.solve(rhs), v = fixed, y = V::Zero(size);
            for (int j = 0; j < size; ++j) {
                if (std::abs(dual[j]) <= 1e-10)
                    v[j] = sol[j];
                else {
                    y[j] = sol[j];
                    require(y[j] * dual[j] >= -1e-10, "normal sign");
                }
            }
            require((lo - v).maxCoeff() < a.tol && (v - hi).maxCoeff() < a.tol, "dense bounds");
            require(infdiff(v, map(-1) + H * (v - y)) < a.tol, "dense residual");
            error = std::max(error, infdiff(v, z));
            ++cases;
            constrained += active;
        }
    }
    std::cout << "dense cases=" << cases << " with_active_bounds=" << constrained << " max_diff=" << error
              << '\n';
    require(cases > 0 && error < 1e-8, "dense mismatch");
}

// Train on a low-rank shifting reference. Then leave both endpoints
// untouched and perturb an interior knot, so a boundary-only predictor
// must fail its independent stationarity check and retry.
void check_preview() {
    int trained = 0, changed = 0, handled = 0;
    double err = 0;
    for (auto a :
         {affine("test", 4, 2, 18, 5), affine("test", 9, 3, 25, 5), affine("test", 15, 4, 13, 5)}) {
        Solver fast, ref;
        a.make(fast);
        a.make(ref);
        auto *s = fast.p, *b = ref.p;
        auto &w = *s->work;
        b->settings->max_iter = 20000;
        b->settings->abs_pri_tol = b->settings->abs_dua_tol = 1e-10;
        V x = a.x0;
        for (int k = 0; k < 22; ++k) {
            a.input(s, x, k);
            if (k == 14) {
                require(tp::local().problem.policy.extrapolated, "preview failed to train");
                w.Xref(0, a.N / 2) += .125;
                w.Uref(a.m - 1, 2) -= .17;
            }
            if (k >= 15 && k < 18) {
                w.u_max.setConstant(.02);
                w.u_min.setConstant(-.08);
            } else {
                w.u_max.setConstant(5);
                w.u_min.setConstant(-5);
            }
            if (k == 19) {
                w.fdyn[0] += .04;
                require(!tiny_set_cache_rho(s, .8), "rho update fast");
                b->work->fdyn = w.fdyn;
                require(!tiny_set_cache_rho(b, .8), "rho update reference");
            }
            tiny_set_x0(b, x);
            b->work->Xref = w.Xref;
            b->work->Uref = w.Uref;
            b->work->u_max = w.u_max;
            b->work->u_min = w.u_min;
            tp::enabled = true;
            require(!tiny_solve(s), "varying preview failed");
            trained += tp::local().problem.policy.extrapolated;
            if (k == 14) {
                require(tp::accepted && !tp::local().problem.policy.extrapolated,
                        "interior change not detected");
                ++changed;
            }
            const bool predicted = tp::accepted;
            tp::enabled = false;
            require(!tiny_solve(b), "varying preview reference");
            if (predicted) {
                ++handled;
                err = std::max({err, infdiff(s->solution->x, b->solution->x),
                                infdiff(s->solution->u, b->solution->u)});
            }
            x = w.x.col(1);
        }
    }
    require(trained > 0 && changed == 3 && err < 1e-7, "preview mismatch");
    std::cout << "rolling samples=66 interpolated=" << trained << " interior_retries=" << changed
              << " compared=" << handled << " max_error=" << err << '\n';
}

void check_switching() {
    auto a = integrator("integrator");
    a.tol = 1e-7;
    auto b = affine("switch", 7, 3, 21, 10);
    b.tol = 1e-7;
    Solver sa, sb;
    a.make(sa);
    b.make(sb);
    int active = 0;
    double worst = 0;
    for (int i = 0; i < 60; ++i) {
        const auto &model = i % 2 ? a : b;
        auto *s = i % 2 ? sa.p : sb.p;
        auto &w = *s->work;
        model.input(s, model.x0, i % 7);
        if (i % 3 == 0) {
            w.u_max.col(0).setConstant(-.1);
            w.u_min.col(0).setConstant(-1.);
        } else {
            w.u_max = model.uh;
            w.u_min = model.ul;
        }
        Solver ref;
        model.make(ref);
        *ref.p->work = w;
        ref.p->settings->abs_pri_tol = ref.p->settings->abs_dua_tol = 1e-10;
        ref.p->settings->max_iter = 20000;
        tp::enabled = false;
        require(!tiny_solve(ref.p), "interleave reference");
        tp::enabled = true;
        require(!tiny_solve(s), "switching status");
        active += tp::last_rank > 0;
        if (tp::accepted)
            worst = std::max({worst, infdiff(ref.p->solution->x, s->solution->x),
                              infdiff(ref.p->solution->u, s->solution->u)});
    }
    require(worst < 1e-7, "switching discrepancy");
    std::cout << "interleaved samples=60 active=" << active << " max_error=" << worst << '\n';
}

void check_zero() {
    auto a = integrator("equilibrium");
    Solver f;
    a.make(f);
    auto *s = f.p;
    auto &w = *s->work;
    tp::enabled = true;
    fill(w.y);
    fill(w.g);
    fill(w.vnew);
    fill(w.znew);
    require(!tiny_solve(s) && tp::accepted && residual(w) == 0 && w.x.isZero() && w.u.isZero() &&
                w.g.isZero() && w.y.isZero() && termination_condition(s),
            "zero origin");
    w.u_min(0, 1) = .1;
    require(!tiny_solve(s) && s->solution->u(0, 1) >= .1, "nonzero bound");
    w.u_min(0, 1) = -.1;
    w.Xref(1, 5) = 1;
    require(!tiny_solve(s) && !s->solution->u.isZero(), "reference leaves origin");
    std::cout << "homogeneous cases=3 passed=3\n";
}

void check_expansion() {
    // Switch from a preassembled input response to a state face while
    // preserving both column identity and the already bordered inverse.
    auto a = affine("expand", 5, 3, 7, 1);
    Solver h;
    a.make(h);
    const auto &w = *h.p->work;
    const auto &s = *h.p->settings;
    tp::ActiveSet active;
    auto &p = active.policy;
    require(p.build(w, *h.p->cache, a.rho, a.rho), "expansion model");
    active.compact = true;
    p.assemble_inputs(active.input_map);
    active.generation = active.input_map.rows();
    for (int i = 0; i < 4; ++i) {
        tp::Face f{tp::Box, false, i + 1, (i + 1) % a.m, 1};
        require(f.init(w, s, p) && active.attach(f, 12), "cached control");
    }
    active.reserve_rank(4, 12);
    for (int i = 0; i < 4; ++i)
        require(active.border(), "cached pivot");
    tp::Face state{tp::Box, true, 3, 0, -1};
    require(state.init(w, s, p) && active.attach(state, 12) && !active.compact && !active.input_map.size(),
            "state expansion");
    double worst = 0;
    for (int i = 0; i < 5; ++i) {
        const auto &f = active.basis[i];
        if (i < 4) require(active.tag(f) == active.order[i], "stale inverse row");
        V q = V::Zero(p.size), col;
        q[f.offset] = 1;
        p.impulse(q, col, f.step);
        worst = std::max(worst, infdiff(col, active.direction(f)));
    }
    require(worst < 1e-9, "expanded impulse mismatch");
    std::cout << "expansion columns=5 max_diff=" << worst << '\n';
}
void check_input_response() {
    // A different size and aspect ratio at each horizon. Include dense,
    // sparse, affine and one-step cases. The individual-column oracle
    // constructs the original full state/input impulse independently.
    int models = 0, columns = 0;
    double worst = 0;
    for (int j = 0; j < 36; ++j) {
        auto a = affine("response", 1 + (j * 7) % 13, 1 + (j * 5) % 6, 2 + j % 11, 3);
        if (j % 2 == 0) {
            a.A.setConstant(0.013);
            a.A.diagonal().array() += .72;
        }
        if (j % 3 == 0) a.f.setZero();
        Solver instance;
        a.make(instance);
        auto *s = instance.p;
        tp::Policy p;
        require(p.build(*s->work, *s->cache, a.rho, a.rho), "input response build");
        M J;
        p.assemble_inputs(J);
        int controls = a.m * (a.N - 1);
        require(J.rows() == controls && J.cols() == controls && J.allFinite() &&
                    infdiff(J, J.transpose()) == 0,
                "input response symmetry");
        V unit = V::Zero(p.size), full, short_column;
        for (int i = 0; i < controls; ++i) {
            unit[p.ns + i] = 1;
            p.impulse(unit, full, i / a.m);
            unit[p.ns + i] = 0;
            p.control_impulse(short_column, i / a.m, i % a.m);
            worst = std::max({worst, infdiff(full.tail(controls), J.col(i)),
                              infdiff(full.tail(controls), short_column)});
            ++columns;
        }
        ++models;
    }
    require(worst < 1e-9, "input response difference");
    std::cout << "input_response models=" << models << " columns=" << columns << " max_diff=" << worst
              << '\n';
}
// An early fixed-rho prediction would change the future penalty schedule.
// Compare the restored trajectory, not only the final feasibility flag.
void check_adaptive_policy() {
    const auto a = integrator("adaptive");
    Solver base, fast, adapt;
    for (auto *h : {&base, &fast, &adapt})
        a.make(*h);
    adapt.p->settings->abs_pri_tol = adapt.p->settings->abs_dua_tol = 1e-10;
    adapt.p->settings->max_iter = 10000;
    int converged = 0;
    double diff_adapt = 0, diff_base = 0, diff_cross = 0, rho_error = 0, trajectory = 0;
    V x = a.x0;
    for (int i = 0; i < a.count; ++i) {
        for (auto *s : {base.p, fast.p, adapt.p})
            a.input(s, x, i);
        tp::enabled = false;
        require(!tiny_solve(base.p), "adaptive baseline");
        int ref = tiny_solve(adapt.p);
        tp::enabled = true;
        require(!tiny_solve(fast.p) && !tp::accepted && !tp::suffix_seed, "adaptive schedule");
        require(base.p->work->iter == fast.p->work->iter, "adaptive iteration count");
        const auto &pred = fast.p->solution->u;
        const auto &raw = base.p->solution->u;
        rho_error = std::max(rho_error, std::abs(base.p->cache->rho - fast.p->cache->rho));
        trajectory =
            std::max({trajectory, infdiff(raw, pred), infdiff(base.p->solution->x, fast.p->solution->x)});
        diff_cross = std::max(diff_cross, infdiff(raw.col(0), pred.col(0)));
        if (!ref) {
            ++converged;
            diff_adapt = std::max(diff_adapt, infdiff(pred, adapt.p->solution->u));
            diff_base = std::max(diff_base, infdiff(raw, adapt.p->solution->u));
        }
        x = a.A * x + a.B * base.p->work->u.col(0) + a.f;
    }
    require(trajectory < 1e-7 && rho_error < 1e-7, "adaptive trajectory or penalty mismatch");
    std::cout << "adaptive samples=" << a.count << " high_adaptive_solved=" << converged
              << " rho_base_final=" << base.p->cache->rho << " rho_fast_final=" << fast.p->cache->rho
              << " rho_high_adaptive_final=" << adapt.p->cache->rho << " max_rho_diff=" << rho_error
              << " max_trajectory_diff=" << trajectory << " fast_vs_high_adaptive=" << diff_adapt
              << " base_vs_high_adaptive=" << diff_base << " base_fast_first_control=" << diff_cross
              << '\n';
}

void check_random(int count) {
    int hits = 0, active = 0, compared = 0, miss = 0, base_ok = 0;
    double worst = 0, worst_ref = 0;
    for (int i = 0; i < count; ++i) {
        int n = 1 + rng() % 14, m = 1 + rng() % 6, N = 2 + rng() % 31;
        auto a = affine("test", n, m, N, (i % 2 == 0) ? .20 : 4);
        a.rho = .4 + .7 * (1. + random_unit());
        a.tol = 1e-7;
        a.cap = 2000;
        fill(a.A, .19 / std::sqrt(double(n)));
        a.A.diagonal().array() += .78;
        fill(a.B, .29 / std::sqrt(double(n)));
        fill(a.f, .02);
        fill(a.x0, .4);
        for (auto &q : a.Q)
            q = .1 + 1.9 * (1. + random_unit());
        for (auto &r : a.R)
            r = .1 + .5 * (1. + random_unit());
        if (i % 7 == 0) {
            // A reachable bound on one future state, with slack for the rest.
            V x1 = a.A * a.x0 + a.f;
            a.xh(0, 1) = x1[0] - .02 * a.B.row(0).norm();
        }
        Solver fast, ref;
        a.make(fast);
        a.make(ref);
        auto *s = fast.p;
        auto *b = ref.p;
        auto &w = *s->work;
        auto &r = *b->work;
        if (i % 11 == 0) {
            s->settings->en_input_bound = b->settings->en_input_bound = 0;
        }
        if (i % 13 == 0) {
            s->settings->en_state_bound = b->settings->en_state_bound = 0;
        }
        if (i % 17 == 0) {
            M c = M::Zero(1, m);
            fill(c);
            for (auto *t : {s, b}) {
                t->settings->en_input_linear = 1;
                require(!tiny_set_linear_constraints(t, M(0, n), V(), c, V::Constant(1, .15)), "linear");
            }
        }
        V x = a.x0;
        for (int k = 0; k < 3; ++k) {
            fill(w.Xref, .6);
            fill(w.Uref, .3);
            r.Xref = w.Xref;
            r.Uref = w.Uref;
            if (k == 1) {
                w.u_max(0, 0) = r.u_max(0, 0) = .04;
                if (s->settings->en_input_linear) {
                    w.Alin_u(0, 0) += .14;
                    r.Alin_u = w.Alin_u;
                }
            }
            tiny_set_x0(s, x);
            tiny_set_x0(b, x);
            tp::enabled = true;
            int rc = tiny_solve(s);
            const bool hit = tp::accepted;
            if (hit) {
                ++hits;
                active += tp::last_rank > 0;
                require(!rc && w.iter == 1 && residual(w) < a.tol, "residual");
                require(infdiff(s->solution->x.col(0), x) < a.tol, "initial state");
                for (int j = 0; j < N - 1; ++j) {
                    V next = a.A * s->solution->x.col(j) + a.B * s->solution->u.col(j) + a.f;
                    require(infdiff(next, s->solution->x.col(j + 1)) < a.tol, "dynamics");
                    if (s->settings->en_input_linear)
                        require((w.Alin_u * s->solution->u.col(j) - w.blin_u).maxCoeff() < a.tol, "linear");
                }
                if (s->settings->en_state_bound)
                    require((s->solution->x - w.x_max).maxCoeff() <= 0 &&
                                (w.x_min - s->solution->x).maxCoeff() <= 0,
                            "state bound");
                if (s->settings->en_input_bound)
                    require((s->solution->u - w.u_max).maxCoeff() <= 0 &&
                                (w.u_min - s->solution->u).maxCoeff() <= 0,
                            "input bound");
                worst = std::max(worst, double(residual(w)));
                // Independently run the unmodified upstream update again.
                auto old = *s->solution;
                auto oldwork = w;
                w.v = w.vnew;
                w.z = w.znew;
                tp::enabled = false;
                s->settings->max_iter = 1;
                int rr = tiny_solve(s);
                require(!rr && infdiff(old.x, s->solution->x) < a.tol &&
                            infdiff(old.u, s->solution->u) < a.tol,
                        "recheck");
                w = oldwork;
                *s->solution = old;
                s->settings->max_iter = a.cap;
            } else
                ++miss;
            if (k == 0) {
                tp::enabled = false;
                b->settings->abs_pri_tol = b->settings->abs_dua_tol = 1e-10;
                b->settings->max_iter = 10000;
                if (!tiny_solve(b)) {
                    ++base_ok;
                    if (hit) {
                        double e = std::max(infdiff(b->solution->x, s->solution->x),
                                            infdiff(b->solution->u, s->solution->u));
                        worst_ref = std::max(worst_ref, e);
                        require(e < a.tol, "reference mismatch " + std::to_string(i));
                        ++compared;
                    }
                }
            }
            x = w.x.col(1);
        }
    }
    std::cout << "random models=" << count << " solves=" << count * 3 << " predicted=" << hits
              << " active=" << active << " fallback=" << miss << " max_residual=" << worst
              << " ref_converged=" << base_ok << " ref_compared=" << compared
              << " max_ref_diff=" << worst_ref << '\n';
    require(hits > 0 && compared > 0, "insufficient prediction coverage");
    if (TINYMPC_MAX_ACTIVE >= 4 && count >= 50) {
        require(hits > count && active > 0, "insufficient active-set coverage");
    }
}
} // namespace
int main(int argc, char **argv) try {
    std::cout << std::setprecision(10);
    check_band();
    check_fallback();
    check_key();
    check_dense();
    auto saved_rng = rng;
    check_preview();
    check_switching();
    check_input_response();
    check_expansion();
    check_adaptive_policy();
    check_zero();
    rng = saved_rng;
    check_random(argc > 1 ? std::stoi(argv[1]) : 120);
    return 0;
} catch (const std::exception &e) {
    std::cerr << "FAIL: " << e.what() << std::endl;
    return 1;
}
