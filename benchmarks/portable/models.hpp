#pragma once
#include <tinympc/tiny_api.hpp>
#include <tinympc/portable_solver.hpp>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <string>

namespace quad {
#define NSTATES 12
#define NINPUTS 4
#define NTOTAL 301
#include "problem_data/quadrotor_20hz_params.hpp"
#include "trajectory_data/quadrotor_20hz_y_axis_line.hpp"
#undef NTOTAL
#undef NINPUTS
#undef NSTATES
} // namespace quad
namespace rocket {
#define NSTATES 6
#define NINPUTS 3
#include "problem_data/rocket_landing_params_20hz.hpp"
#undef NINPUTS
#undef NSTATES
} // namespace rocket

namespace bench {
using V = tinyVector;
using M = tinyMatrix;
using Row = Eigen::Matrix<tinytype, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
inline void require(bool ok, const std::string &msg) {
    if (!ok) throw std::runtime_error(msg);
}

struct Solver {
    TinySolver *p = nullptr;
    ~Solver() {
        if (p) {
            delete p->work;
            delete p->settings;
            delete p->cache;
            delete p->solution;
            delete p;
        }
    }
    Solver() = default;
    Solver(const Solver &) = delete;
    Solver &operator=(const Solver &) = delete;
};

struct Model {
    std::string id;
    int n, m, N, count, cap = 1000;
    double rho = 1, tol = 1e-3;
    M A, B;
    V f, Q, R, x0;
    M xl, xh, ul, uh;
    Model(std::string name, int nx, int nu, int horizon, int steps)
        : id(std::move(name)), n(nx), m(nu), N(horizon), count(steps), A(M::Zero(n, n)),
          B(M::Zero(n, m)), f(V::Zero(n)), Q(V::Ones(n)), R(V::Ones(m)), x0(V::Zero(n)),
          xl(M::Constant(n, N, -10)), xh(-xl), ul(M::Constant(m, N - 1, -1)), uh(-ul) {}

    void make(Solver &obj) const {
        require(!tiny_setup(&obj.p, A, B, f, Q.asDiagonal(), R.asDiagonal(), rho, n, m, N, 0), "setup");
        auto *s = obj.p;
        require(!tiny_set_bound_constraints(s, xl, xh, ul, uh), "bounds");
        auto &opt = *s->settings;
        opt.max_iter = cap;
        opt.abs_pri_tol = opt.abs_dua_tol = tol;
        if (id == "linear" || id == "tv_linear" || id == "future_linear") {
            M C(1, 2);
            C << 0.12, 1;
            V b = V::Constant(1, 0.32);
            if (id == "linear") {
                opt.en_state_linear = 1;
                require(!tiny_set_linear_constraints(s, C, b, M(0, 1), V(0)), "linear");
            } else {
                opt.en_tv_state_linear = 1;
                require(!tiny_set_tv_linear_constraints(s, C.replicate(N, 1), b.replicate(1, N), M(0, 1),
                                                        M(0, N - 1)),
                        "tv linear");
            }
        }
        if (id == "rocket_soc") {
            V cx = V::Constant(1, 0.5), cu = V::Constant(1, 0.25);
            Eigen::VectorXi start = Eigen::VectorXi::Zero(1), dim = Eigen::VectorXi::Constant(1, 3);
            require(!tiny_set_cone_constraints(s, start, dim, cx, start, dim, cu), "cone");
            opt.en_state_soc = opt.en_input_soc = 1;
        }
        if (id == "adaptive") opt.adaptive_rho = 1;
    }

    void input(TinySolver *s, const V &state, int k) const {
        auto &w = *s->work;
        require(!tiny_set_x0(s, state), "x0");
        if (id == "hover" || id == "near" || id == "steady")
            w.Xref.row(2).setConstant(2);
        else if (id == "cartpole")
            w.Xref.row(0).setConstant(1);
        else if (id == "tracking") {
            w.Xref = Eigen::Map<const M>(quad::Xref_data + k * n, n, N);
            w.y.setZero();
            w.g.setZero();
        } else if (id == "rocket_soc") {
            for (int j = 0; j < N; ++j)
                w.Xref.col(j) = (1. - double(j + k) / 99.) * (x0 / 1.1);
            w.Uref.row(2).setConstant(10);
        } else if (id == "equilibrium") {
            w.Xref.setZero();
        } else if (id == "integrator" || id == "linear" || id == "tv_linear" || id == "future_linear" ||
                   id == "adaptive") {
            for (int j = 0; j < N; ++j) {
                double a = 0.06 * (j + k);
                w.Xref(0, j) = 0.8 * std::sin(a);
                w.Xref(1, j) = 0.48 * std::cos(a);
                if (id == "tv_linear" || id == "future_linear") {
                    w.tv_Alin_x(j, 0) = 0.12 + 0.025 * std::cos(a);
                    w.tv_blin_x(0, j) = 0.32 + 0.05 * std::sin(a);
                    if (id == "future_linear" && !j) w.tv_blin_x(0, j) = 10;
                }
            }
        } else {
            for (int j = 0; j < N; ++j) {
                for (int i = 0; i < n; ++i)
                    w.Xref(i, j) = 0.42 * std::sin(0.11 * (j + k) + 0.44 * i);
                if (j < N - 1)
                    for (int i = 0; i < m; ++i)
                        w.Uref(i, j) = 0.04 * std::cos(0.083 * (j + k) + 0.12 * i);
            }
        }
    }
};

inline Model quad_model(std::string name) {
    Model a(name, 12, 4, 10, name == "tracking" ? 291 : 100);
    a.rho = quad::rho_value;
    a.cap = 100;
    a.A = Eigen::Map<Row>(quad::Adyn_data, a.n, a.n);
    a.B = Eigen::Map<Row>(quad::Bdyn_data, a.n, a.m);
    a.Q = Eigen::Map<V>(quad::Q_data, a.n);
    a.R = Eigen::Map<V>(quad::R_data, a.m);
    a.xl.setConstant(-5);
    a.xh.setConstant(5);
    a.ul.setConstant(-0.5);
    a.uh.setConstant(0.5);
    a.x0 << 0, 1, 0, 0.2, 0, 0, 0.1, 0, 0, 0, 0, 0;
    if (name == "near") {
        a.x0 *= 0.1;
        a.x0[2] = 1.8;
    }
    if (name == "steady") {
        a.x0.setZero();
        a.x0[2] = 2;
    }
    if (name == "tracking") a.x0 = Eigen::Map<V>(quad::Xref_data, a.n);
    return a;
}

inline Model pole() {
    Model a("cartpole", 4, 1, 10, 390);
    a.cap = 100;
    a.A << 1, .01, 0, 0, 0, 1, .039, 0, 0, 0, 1.002, .01, 0, 0, .458, 1.002;
    a.B << 0, .02, 0, .067;
    a.Q << 10, 1, 10, 1;
    a.x0[0] = .5;
    a.xl.setConstant(-1e17);
    a.xh.setConstant(1e17);
    a.ul.setConstant(-1e17);
    a.uh.setConstant(1e17);
    return a;
}

inline Model integrator(std::string id) {
    Model a(id, 2, 1, id == "adaptive" ? 32 : 16, id == "adaptive" ? 35 : 100);
    a.A << 1, .1, 0, 1;
    a.B << .005, .1;
    a.Q << 10, 1;
    a.R << .2;
    a.x0 << .2, -.05;
    if (id == "equilibrium") a.x0.setZero();
    a.ul.setConstant(-.75);
    a.uh.setConstant(.75);
    return a;
}

inline Model affine(std::string id, int n, int m, int N, double bound, int count = 64) {
    Model a(id, n, m, N, count);
    for (int i = 0; i < n; ++i) {
        a.A(i, i) = .85 + .05 * std::cos(i * .67);
        a.A(i, (i + 1) % n) += .033;
        a.Q[i] = .6 + .35 * (i % 5);
        a.x0[i] = .21 * std::sin(.37 * i);
        a.f[i] = .008 * std::cos(.7 * i);
        for (int j = 0; j < m; ++j)
            a.B(i, j) = .25 * std::sin((i + 1) * (j + 1) * 1.7) / std::sqrt(double(n));
    }
    for (int j = 0; j < m; ++j)
        a.R[j] = .18 + .07 * j;
    a.ul.setConstant(-bound);
    a.uh.setConstant(bound);
    return a;
}

inline Model rocket_model() {
    Model a("rocket_soc", 6, 3, 10, 90);
    a.cap = 100;
    a.rho = rocket::rho_value;
    a.A = Eigen::Map<Row>(rocket::Adyn_data, a.n, a.n);
    a.B = Eigen::Map<Row>(rocket::Bdyn_data, a.n, a.m);
    a.Q = Eigen::Map<V>(rocket::Q_data, a.n);
    a.R = Eigen::Map<V>(rocket::R_data, a.m);
    a.f = Eigen::Map<V>(rocket::fdyn_data, a.n);
    V lo(6), hi(6);
    lo << -5, -5, -.5, -10, -10, -20;
    hi << 5, 5, 100, 10, 10, 20;
    a.xl = lo.replicate(1, a.N);
    a.xh = hi.replicate(1, a.N);
    a.ul.setConstant(-10);
    a.uh.setConstant(105);
    a.x0 << 4, 2, 20, -3, 2, -4.5;
    a.x0 *= 1.1;
    return a;
}

inline std::vector<Model> suite() {
    return {integrator("equilibrium"),
            pole(),
            quad_model("hover"),
            quad_model("near"),
            quad_model("steady"),
            quad_model("tracking"),
            integrator("integrator"),
            affine("affine5", 5, 2, 17, 3),
            affine("affine9", 9, 3, 25, 3),
            affine("affine20", 20, 5, 40, 3, 40),
            affine("saturated", 6, 3, 22, 0.14, 40),
            integrator("linear"),
            integrator("tv_linear"),
            integrator("future_linear"),
            rocket_model(),
            integrator("adaptive")};
}
} // namespace bench
