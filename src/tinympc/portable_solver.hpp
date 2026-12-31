#pragma once
// Private implementation. No additions to TinySolver, its public structs or C API.
// See benchmarks/portable/NOTES.md for the elimination and the acceptance test.
#include "admm.hpp"
#include "rho_benchmark.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <limits>
#include <utility>
#include <vector>

#ifndef TINYMPC_MAX_ACTIVE
#define TINYMPC_MAX_ACTIVE 32
#endif

namespace tiny_portable {
using Real = tinytype;
using Mat = tinyMatrix;
using Vec = tinyVector;
using Idx = Eigen::Index;
using Read = Eigen::Map<const Vec>;

// These controls exist only in the differential test binary.
#ifdef TINYMPC_AB_TEST
inline thread_local bool enabled = true;
inline thread_local bool accepted = false;
inline thread_local bool suffix_seed = false;
inline thread_local int last_passes = 0;
inline thread_local int last_rank = 0;
inline thread_local int builds = 0;
inline thread_local int last_misses = 0;
#else
inline constexpr bool enabled = true;
#endif

template <class T> inline bool same(const T &a, const T &b) {
    return a.rows() == b.rows() && a.cols() == b.cols() &&
           (!a.size() || !std::memcmp(a.data(), b.data(), a.size() * sizeof(Real)));
}

// All products operate on dynamic column-major blocks. The diagonal
// splitting below is selected from the matrix, not from its dimensions.
using Write = Eigen::Map<Vec>;
// A blocked reduction leaves independent accumulators for the compiler.
// All tails are handled, including vectors shorter than a block.
inline Real inner(const Real *a, const Real *b, int n) {
    int j = 0;
    Real sum = 0;
    if (n >= 8) {
        Real s0 = 0, s1 = 0, s2 = 0, s3 = 0;
        for (; j <= n - 4; j += 4) {
            s0 += a[j] * b[j];
            s1 += a[j + 1] * b[j + 1];
            s2 += a[j + 2] * b[j + 2];
            s3 += a[j + 3] * b[j + 3];
        }
        sum = (s0 + s1) + (s2 + s3);
    }
    for (; j < n; ++j)
        sum += a[j] * b[j];
    return sum;
}
template <int sign = 1>
inline void rows(Real *out, const Real *a, const Real *v, int n, int m, const Real *shift) {
    // Apply the transpose of a column-major n by m matrix.
    for (int j = 0; j < m; ++j, a += n)
        out[j] = (shift ? shift[j] : 0) + sign * inner(a, v, n);
}
template <int sign = 1> inline void add_columns(Real *out, const Real *a, const Real *v, int n, int m) {
    int j = 0;
    for (; j <= m - 4; j += 4, a += 4 * n) {
        const Real t0 = sign * v[j], t1 = sign * v[j + 1], t2 = sign * v[j + 2], t3 = sign * v[j + 3];
        for (int k = 0; k < n; ++k)
            out[k] += a[k] * t0 + a[k + n] * t1 + a[k + 2 * n] * t2 + a[k + 3 * n] * t3;
    }
    for (; j <= m - 2; j += 2, a += 2 * n) {
        const Real t0 = sign * v[j], t1 = sign * v[j + 1];
        for (int k = 0; k < n; ++k)
            out[k] += a[k] * t0 + a[k + n] * t1;
    }
    if (j < m) {
        const Real t = sign * v[j];
        for (int k = 0; k < n; ++k)
            out[k] += a[k] * t;
    }
}

// Packed symmetric matrix, row i contains entries 0 through i.
// Shared by the control pivots and the active-constraint system.
inline Idx triangular(Idx n) { return n * (n + 1) / 2; }
inline void apply_inverse(const Real *a, const Real *v, Real *out, int n) {
    for (int j = 0; j < n; ++j, a += j) {
        const Real t = v[j];
        Real sum = 0;
        for (int k = 0; k < j; ++k) {
            sum += a[k] * v[k];
            out[k] += a[k] * t;
        }
        out[j] = sum + a[j] * t;
    }
}

struct Transition {
    struct Entry {
        int i, j;
        Real value;
    };
    std::vector<Entry> off;
    Vec diag;
    bool sparse = false, unit = false;
    void build(const Mat &a) {
        const int n = int(a.rows());
        int count = 0;
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                count += (i != j && a(i, j) != 0);
        sparse = count <= 2 * n;
        off.clear();
        if (!sparse) {
            diag.resize(0);
            return;
        }
        diag = a.diagonal();
        unit = (diag.array() == Real(1)).all();
        off.reserve(count);
        for (int j = 0; j < n; ++j)
            for (int i = 0; i < n; ++i)
                if (i != j && a(i, j) != 0) off.push_back({i, j, a(i, j)});
    }
    template <bool transpose> void apply(Real *dst, const Mat &a, const Real *x, const Real *offset) const {
        const int n = int(a.rows());
        if (sparse) {
            if (unit && !offset)
                std::copy_n(x, n, dst);
            else
                for (int k = 0; k < n; ++k)
                    dst[k] = diag[k] * x[k] + (offset ? offset[k] : 0);
            for (const auto &v : off)
                dst[transpose ? v.j : v.i] += v.value * x[transpose ? v.i : v.j];
        } else if (transpose) {
            rows(dst, a.data(), x, n, n, offset);
        } else {
            if (offset)
                Write(dst, n) = Read(offset, n);
            else
                Write(dst, n).setZero();
            Write(dst, n).noalias() += a * Read(x, n);
        }
    }
};

// A factorization of the *implemented* fixed-point equations, including
// TinyMPC's actual, finitely iterated Riccati cache. Do not recompute an
// idealized DARE or silently substitute a different terminal cost.
struct Policy {
    int n = 0, m = 0, N = 0;
    Idx ns = 0, size = 0;
    Real sx = 0, su = 0;
    Mat A, B, Ft, K, M, P;
    Vec f, ap, bp, Q, R;
    // Contiguous gains and elimination blocks. Affine offsets need storage
    // only in systems with a nonzero dynamics or cost shift.
    Mat gain, control, bias;
    bool affine = false;
    const Real *feedback(int i) const { return gain.data() + i * gain.rows(); }
    Transition dyn;
    bool exactF = false;
    Mat KT, MT, Einv;
    Mat refX, refU;
    Vec terminal, h, next, t;
    Mat ff, response;
    bool valid = false;

    bool matches(const TinyWorkspace &w, const TinyCache &c, Real ax, Real au) const {
        return valid && n == w.nx && m == w.nu && N == w.N && sx == ax && su == au && same(A, w.Adyn) &&
               same(B, w.Bdyn) && same(f, w.fdyn) && same(Ft, c.AmBKt) && same(K, c.Kinf) &&
               same(M, c.Quu_inv) && same(P, c.Pinf) && same(ap, c.APf) && same(bp, c.BPf) &&
               same(Q, w.Q) && same(R, w.R);
    }

    bool build(const TinyWorkspace &w, const TinyCache &c, Real ax, Real au) {
        valid = false;
        extrapolated = false;
        n = w.nx;
        m = w.nu;
        N = w.N;
        ns = Idx(n) * N;
        size = ns + Idx(m) * (N - 1);
        sx = ax;
        su = au;
        A = w.Adyn;
        B = w.Bdyn;
        f = w.fdyn;
        ap = c.APf;
        bp = c.BPf;
        Q = w.Q;
        R = w.R;
        if (!A.allFinite() || !B.allFinite() || !f.allFinite() || !c.AmBKt.allFinite() ||
            !c.Kinf.allFinite() || !c.Quu_inv.allFinite() || !c.Pinf.allFinite() || !ap.allFinite() ||
            !bp.allFinite() || !Q.allFinite() || !R.allFinite() || (Q.array() < 0).any() ||
            (R.array() <= 0).any())
            return false;
        dyn.build(A);
        exactF = ((A - B * c.Kinf).transpose() - c.AmBKt).isZero(0);
        affine = !(ap.isZero(0) && bp.isZero(0) && f.isZero(0));
        gain.resize(Idx(n) * m, N - 1);
        control.resize(triangular(m), N - 1);
        bias.resize(m, affine ? N - 1 : 0);
        h.resize(n);
        next.resize(n);
        t.resize(m);
        response.resize(0, 0);
        terminal.resize(n);
        preview = Preview{};
        extrapolated = false;
        refX.resize(0, 0);
        refU.resize(0, 0);
        // Reuse the future cache slots for the factorization. Only the
        // incoming matrices are authoritative until valid becomes true.
        // In particular C, Z and Y need no independent heap allocations.
        KT = c.Kinf.transpose();
        auto &Y = KT;
        auto &L = MT;
        auto &C = P;
        auto &Z = Ft;
        L.resize(m, m);
        Z.resize(n, n);
        // Symmetric control Schur complement. G = M^{-1} K.
        // The transpose identities avoid both a second gain and products
        // of two dense n-by-n blocks for a sparse transition.
        Mat R0 = c.Quu_inv.partialPivLu().solve(Mat::Identity(m, m));
        if (!R0.allFinite()) return false;
        // Only invert the control step as a certificate when the actual
        // cached inverse is numerically reversible. Otherwise verify by
        // applying the incoming Riccati map in its forward direction.
        if (exactF) {
            const Real defect = (c.Quu_inv * R0 - Mat::Identity(m, m)).cwiseAbs().maxCoeff();
            exactF = std::isfinite(defect) && defect < 256 * m * std::numeric_limits<Real>::epsilon();
        }
        Einv = R0.transpose();

        Mat Gt = KT * R0;
        C.noalias() = Gt * c.Kinf;
        C.diagonal().array() -= sx;
        R0.diagonal().array() -= su;
        Mat S = -sx * Mat::Identity(n, n);
        Vec &sf = next;
        Vec &shift = terminal;
        shift.noalias() = ap + KT * bp;
        h.setZero();
        for (int i = N - 2; i >= 0; --i) {
            Eigen::Map<Mat> U(gain.col(i).data(), n, m);
            // X = S B, Y = A' X + G'.
            for (int j = 0; j < m; ++j) {
                Real *x = next.data();
                rows(x, S.data(), B.data() + j * n, n, n, nullptr);
                dyn.apply<true>(Y.data() + j * n, A, x, Gt.data() + j * n);
                for (int k = 0; k <= j; ++k)
                    L(k, j) = L(j, k) = R0(k, j) + inner(B.data() + n * k, x, n);
            }
            // Symmetric principal pivot transform, producing -H^{-1}.
            const Real min_pivot =
                std::numeric_limits<Real>::epsilon() * m * std::max(Real(1), L.cwiseAbs().maxCoeff());
            for (int j = 0; j < m; ++j) {
                Real *column = L.data() + j * m;
                if (!(column[j] > min_pivot)) return false;
                const Real inv = 1 / column[j];
                column[j] = -1;
                for (int k = 0; k < m; ++k) {
                    if (k == j) continue;
                    Real *target = L.data() + k * m;
                    const Real coef = target[j] * inv;
                    target[j] = 0;
                    for (int l = 0; l < m; ++l)
                        target[l] -= coef * column[l];
                }
                for (int k = 0; k < m; ++k)
                    column[k] *= inv;
            }
            for (int j = 0; j < m; ++j) {
                Real *dst = control.col(i).data() + triangular(j);
                for (int k = 0; k <= j; ++k)
                    L(j, k) = dst[k] = L(k, j);
            }
            U.setZero();
            for (int j = 0; j < m; ++j)
                add_columns(U.data() + j * n, Y.data(), L.data() + j * m, n, m);
            if (!U.allFinite() || !L.allFinite()) return false;
            if (affine) {
                // Fold the constant affine terms through the elimination once.
                // Store only the control bias, not both shifted costs.
                rows(sf.data(), S.data(), f.data(), n, n, h.data());
                rows(t.data(), B.data(), sf.data(), n, m, bp.data());
                rows(bias.col(i).data(), L.data(), t.data(), m, m, nullptr);
                if (i) {
                    dyn.apply<true>(h.data(), A, sf.data(), shift.data());
                    add_columns(h.data(), U.data(), t.data(), n, m);
                }
            }
            if (!i) break;
            // C + A' S A + U' Y'. S should be symmetric, explicitly
            // mirror one triangle to prevent skew from unstable dynamics.
            if (dyn.sparse) {
                for (int j = 0; j < n; ++j) {
                    Real *z = Z.data() + n * j;
                    const Real *s = S.data() + n * j;
                    const Real d = dyn.diag[j];
                    for (int k = 0; k < n; ++k)
                        z[k] = s[k] * d;
                }
                for (const auto &v : dyn.off) {
                    Real *z = Z.data() + n * v.j;
                    const Real *s = S.data() + n * v.i;
                    for (int k = 0; k < n; ++k)
                        z[k] += s[k] * v.value;
                }
                for (int j = 0; j < n; ++j)
                    dyn.apply<true>(S.data() + j * n, A, Z.data() + j * n, C.data() + j * n);
            } else {
                Z.noalias() = S * A;
                S.noalias() = C + A.transpose() * Z;
            }
            for (int j = 0; j < n; ++j) {
                Real *dst = S.data() + n * j;
                for (int k = 0; k < m; ++k) {
                    const Real *src = U.data() + n * k;
                    const Real v = Y(j, k);
                    for (int l = 0; l <= j; ++l)
                        dst[l] += v * src[l];
                }
                for (int k = 0; k < j; ++k)
                    S(j, k) = dst[k];
            }
        }
        Ft = c.AmBKt;
        P = c.Pinf;
        K = c.Kinf;
        M = c.Quu_inv;
        KT = K.transpose();
        MT = M.transpose();
        ff.resize(m, N - 1);
        valid = true;
        return true;
    }

    // For F' = A' - K' B' the adjoint gain equals the transpose of the
    // feedback (up to roundoff). One gain serves both passes. The final
    // uneliminated sweep always uses the actual F', K, M and both offsets.
    void backward(const Real *q, const Real *r, Mat &out, bool nominal, int last = -1) {
        if (last < 0) last = N - 1;
        const int end = std::min(last, N - 2);
        if (last == N - 1)
            h = Read(q + ns - n, n);
        else {
            h.setZero();
            out.rightCols(N - 2 - last).setZero();
        }
        Real *cur = h.data(), *prev = next.data(), *rt = t.data();
        for (int i = end; i >= 0; --i) {

            rows(rt, B.data(), cur, n, m, r + i * m);
            apply_inverse(control.col(i).data(), rt, out.data() + i * m, m);
            if (nominal && affine) out.col(i) += bias.col(i);
            if (!i) break;
            dyn.apply<true>(prev, A, cur, q + i * n);
            add_columns(prev, feedback(i), rt, n, m);
            std::swap(cur, prev);
        }
    }

    void rollout(const Mat &control, Real *x, Real *u, bool nominal) const {
        for (int i = 0; i < N - 1; ++i, x += n, u += m) {
            rows(u, feedback(i), x, n, m, control.data() + i * m);
            dyn.apply<false>(x + n, A, x, nominal && affine ? f.data() : nullptr);
            add_columns(x + n, B.data(), u, n, m);
        }
    }

    // A sliding reference often has only a few independent modes. Fit an
    // affine interpolation of the feedforward term on boundary samples.
    // The samples are hints, never a cache key. The inverse sweep still
    // uses every state and input reference, including the interior.
    struct Mode {
        Vec sample, effect;
        Idx pivot;
    };
    struct Preview {
        std::vector<Mode> basis;
        Vec v, coeff, anchor, base;
        bool disabled = false;
        void observe(const Mat &x, const Mat &u) {
            const int n = int(x.rows()), m = int(u.rows());
            v.resize(2 * (n + m));
            v.head(n) = x.col(0);
            v.segment(n, n) = x.col(x.cols() - 1);
            v.segment(2 * n, m) = u.col(0);
            v.tail(m) = u.col(u.cols() - 1);
        }
        void start(const Mat &x, const Mat &u, const Mat &ff) {
            observe(x, u);
            anchor = v;
            base = Read(ff.data(), ff.size());
            coeff.resize(6);
        }
        bool predict(const Mat &x, const Mat &u, Mat &ff) {
            observe(x, u);
            v -= anchor;
            int k = 0;
            for (const auto &b : basis) {
                coeff[k] = v[b.pivot];
                v.noalias() -= coeff[k++] * b.sample;
            }
            if (v.cwiseAbs().maxCoeff() > Real(1e-10) || !k) return false;
            Write result(ff.data(), ff.size());
            result = base;
            k = 0;
            for (const auto &b : basis)
                result.noalias() += coeff[k++] * b.effect;
            return true;
        }
        // Once an affine model has been checked we only need its
        // interpolation nodes. Unexpected interior changes are rejected
        // by the independent optimality residual and retried exactly.
        bool trained = false;
        // The interpolation needs just the pivot entries of each sample.
        // Pack the lower triangle and drop all unused boundary components.
        void compact() {
            v.resize(triangular(Idx(basis.size())));
            Idx cursor = 0;
            for (Idx k = 0; k < Idx(basis.size()); ++k) {
                const auto j = basis[k].pivot;
                v[cursor++] = anchor[j];
                for (Idx l = 0; l < k; ++l)
                    v[cursor++] = basis[l].sample[j];
            }
            anchor.resize(0);
            for (auto &b : basis)
                b.sample.resize(0);
            trained = true;
        }
        void interpolate(const TinyWorkspace &w, Mat &ff) {
            Idx cursor = 0;
            const int n = w.nx, m = w.nu;
            int k = 0;
            for (const auto &b : basis) {
                const auto j = b.pivot;
                Real y;
                if (j < n)
                    y = w.Xref.data()[j];
                else if (j < 2 * n)
                    y = w.Xref.data()[j + n * (w.N - 2)];
                else if (j < 2 * n + m)
                    y = w.Uref.data()[j - 2 * n];
                else
                    y = w.Uref.data()[j - 2 * n + m * (w.N - 3)];
                y -= v[cursor++];
                for (int l = 0; l < k; ++l)
                    y -= coeff[l] * v[cursor++];
                coeff[k++] = y;
            }
            Write result(ff.data(), ff.size());
            result = base;
            k = 0;
            for (const auto &b : basis)
                result.noalias() += coeff[k++] * b.effect;
        }
        void extend(const Mat &ff) {
            Idx pivot;
            const Real norm = v.cwiseAbs().maxCoeff(&pivot);
            if (norm < Real(1e-8)) return;
            if (int(basis.size()) == coeff.size()) {
                *this = Preview{};
                disabled = true;
                return;
            }
            Vec effect = Read(ff.data(), ff.size()) - base;
            int j = 0;
            for (const auto &b : basis)
                effect.noalias() -= coeff[j++] * b.effect;
            const Real scale = Real(1) / v[pivot];
            effect *= scale;
            basis.push_back({v * scale, std::move(effect), pivot});
        }
    } preview;
    bool extrapolated = false;
    void refresh(TinyWorkspace &w, bool interpolate) {
        const bool shift = interpolate && !preview.disabled && refX.size() && N > 2 &&
                           std::memcmp(refX.data() + n, w.Xref.data(), sizeof(Real) * n * (N - 1)) == 0 &&
                           std::memcmp(refU.data() + m, w.Uref.data(), sizeof(Real) * m * (N - 2)) == 0;
        const bool rolling = interpolate && !preview.disabled && (preview.anchor.size() || shift);
        if (rolling) {
            // After the first overlap, use only the boundary samples for
            // interpolation. The inverse check sees the entire new reference.
            if (!preview.anchor.size()) preview.start(refX, refU, ff);
            refX.resize(0, 0);
            refU.resize(0, 0);
        } else {
            refX = w.Xref;
            refU = w.Uref;
        }
        rows<-1>(terminal.data(), P.data(), w.Xref.data() + ns - n, n, n, nullptr);
        extrapolated = rolling && preview.predict(w.Xref, w.Uref, ff);
        if (extrapolated) preview.compact();
        if (!extrapolated) {
            // q,r are scratch until the first Riccati sweep. Reuse them
            // for the physical tracking costs when refreshing the preview.
            for (int i = 0; i < N - 1; ++i) {
                for (int k = 0; k < n; ++k)
                    w.q(k, i) = -w.Xref(k, i) * Q[k];
                for (int k = 0; k < m; ++k)
                    w.r(k, i) = -w.Uref(k, i) * R[k];
            }
            w.q.col(N - 1) = terminal;
            backward(w.q.data(), w.r.data(), ff, true);
            if (rolling) preview.extend(ff);
        }
    }
    void prepare(TinyWorkspace &w, bool interpolate) {
        if (preview.trained && interpolate) {
            preview.interpolate(w, ff);
            extrapolated = true;
        } else if (!same(refX, w.Xref) || !same(refU, w.Uref) || preview.trained) {
            if (!interpolate && (preview.trained || preview.anchor.size())) preview = Preview{};
            refresh(w, interpolate);
        }
    }
    void exact_preview(TinyWorkspace &w) {
        preview = Preview{};
        preview.disabled = true;
        refresh(w, false);
    }

    // When many input limits bind, a block at a time is cheaper than
    // repeatedly propagating unit vectors. D maps feedforward increments
    // to inputs in the closed loop. Build D diag(L) D' in place. Process
    // stages backwards, storing each block of D just long enough to
    // update the trailing triangle. No second dense matrix is needed.
    void assemble_inputs(Mat &J) {
        const int length = m * (N - 1);
        J.setZero(length, length);
        for (int i = N - 2; i >= 0; --i) {
            const int start = i * m;
            const auto *L = control.col(i).data();
            for (int j = 0; j < m; ++j) {
                Real *current = h.data(), *future = next.data();
                std::copy_n(B.data() + j * n, n, current);
                for (int k = i + 1; k < N - 1; ++k) {
                    Real *z = J.col(start + j).data() + k * m;
                    rows(z, feedback(k), current, n, m, nullptr);
                    if (k == N - 2) break;
                    dyn.apply<false>(future, A, current, nullptr);
                    add_columns(future, B.data(), z, n, m);
                    std::swap(current, future);
                }
            }
            for (int j = start + m; j < length; ++j) {
                Real *col = J.col(j).data();
                for (int k = 0; k < m; ++k)
                    t[k] = J(j, start + k);
                apply_inverse(L, t.data(), col + start, m);
                for (int k = 0; k < m; ++k) {
                    const Real scale = col[start + k];
                    const Real *src = J.col(start + k).data();
                    for (int l = j; l < length; ++l)
                        col[l] += src[l] * scale;
                    J(j, start + k) = scale;
                }
            }
            for (int j = 0; j < m; ++j)
                for (int k = 0; k <= j; ++k)
                    J(start + j, start + k) = L[triangular(j) + k];
        }
        for (int j = 0; j < length; ++j)
            for (int i = 0; i < j; ++i)
                J(i, j) = J(j, i);
    }

    // For a single input face the tail of the backward pass is zero.
    // Start it at the requested unit vector. Store the feedforward
    // variation in the result itself, then overwrite it from left to
    // right with the control response, keeping only two state vectors.
    void control_impulse(Vec &out, int step, int component) {
        out.resize(size - ns);
        Real *cur = h.data(), *prev = next.data(), *rt = t.data();
        Real *u = out.data();
        const Real *v = control.col(step).data();
        std::copy_n(v + triangular(component), component + 1, u + step * m);
        for (int j = component + 1; j < m; ++j)
            u[step * m + j] = v[triangular(j) + component];
        if (step) std::copy_n(feedback(step) + Idx(component) * n, n, cur);
        for (int i = step - 1; i >= 0; --i) {
            rows(rt, B.data(), cur, n, m, nullptr);
            apply_inverse(control.col(i).data(), rt, u + i * m, m);
            if (!i) break;
            dyn.apply<true>(prev, A, cur, nullptr);
            add_columns(prev, feedback(i), rt, n, m);
            std::swap(cur, prev);
        }
        std::fill_n(cur, n, Real(0));
        for (int i = 0; i < N - 1; ++i, u += m) {
            if (i) rows(u, feedback(i), cur, n, m, i <= step ? u : nullptr);
            if (i == N - 2) break;
            dyn.apply<false>(prev, A, cur, nullptr);
            add_columns(prev, B.data(), u, n, m);
            std::swap(cur, prev);
        }
    }

    void impulse(const Vec &normal, Vec &out, int last) {
        if (response.cols() != N - 1) response.resize(m, N - 1);
        backward(normal.data(), normal.data() + ns, response, false, last);
        out.resize(size);
        out.head(n).setZero();
        rollout(response, out.data(), out.data() + ns, false);
    }

    // Inverse optimality check. Given the exact dynamics rollout v, choose
    // the prior input slack that makes the original backward step reproduce
    // v. Its distance from v is the actual ADMM dual residual, in original
    // units. No second rollout is needed.
    // Recover the previous control slacks. Accumulate the adjoint in the
    // original variables so that this residual is independent of the
    // interpolated feedforward data.
    bool recover(TinyWorkspace &w, Mat &prior, Real rho, Real tol) {
        const Real *x = w.x.data(), *u = w.u.data();
        const int last = N - 1;
        Real *pT = w.p.data() + ns - n;
        if (preview.trained) {
            rows<-1>(pT, P.data(), w.Xref.data() + ns - n, n, n, nullptr);
            for (int j = 0; j < n; ++j)
                pT[j] -= rho * x[ns - n + j];
        } else {
            Write(pT, n) = terminal - rho * Read(x + ns - n, n);
        }
        const Real invrho = 1 / rho;
        Real *qT = w.q.data() + ns - n;
        for (int j = 0; j < n; ++j)
            qT[j] = -Q[j] * w.Xref(j, last) - rho * x[ns - n + j];
        for (int i = last - 1; i >= 0; --i) {
            Real *p = w.p.data() + n * i, *d = w.d.data() + m * i, *r = w.r.data() + m * i;
            Real *q = w.q.data() + i * n, *z = prior.data() + i * m;
            const Real *xc = x + i * n, *uc = u + i * m;
            const Real *xr = w.Xref.data() + i * n;
            for (int k = 0; k < m; ++k)
                d[k] = -uc[k] - inner(KT.data() + k * n, xc, n);
            if (dyn.sparse) {
                for (int k = 0; k < n; ++k) {
                    q[k] = -xr[k] * Q[k] - rho * xc[k];
                    p[k] = q[k] + ap[k] + dyn.diag[k] * p[k + n];
                }
                for (const auto &a : dyn.off)
                    p[a.j] += a.value * p[n + a.i];
            } else {
                for (int k = 0; k < n; ++k) {
                    q[k] = -xr[k] * Q[k] - rho * xc[k];
                    p[k] = q[k] + ap[k] + inner(A.data() + n * k, p + n, n);
                }
            }
            for (int j = 0; j < m; ++j) {
                const Real t0 = inner(Einv.data() + j * m, d, m) - bp[j];
                r[j] = t0 - inner(B.data() + j * n, p + n, n);
                z[j] = (-R[j] * w.Uref(j, i) - r[j]) * invrho;
                t[j] = t0;
            }
            add_columns<-1>(p, KT.data(), t.data(), n, m);
        }
        unsigned bad = 0;
        for (Idx j = 0; j < size - ns; ++j)
            bad |= !(std::abs(prior.data()[j] - u[j]) < tol);
        return !bad;
    }

    void check_pass(TinyWorkspace &w) {
        const int last = N - 1;
        for (int i = last - 1; i >= 0; --i) {
            Real *p = w.p.data() + i * n;
            const Real *r = w.r.data() + i * m;
            rows(t.data(), B.data(), p + n, n, m, r);
            if (exactF) {
                dyn.apply<true>(p, A, p + n, w.q.data() + i * n);
                add_columns<-1>(p, KT.data(), t.data(), n, m);
            } else {
                Write(p, n) = Read(w.q.data() + i * n, n);
                Write(p, n).noalias() += Ft * Read(p + n, n);
                add_columns<-1>(p, KT.data(), r, n, m);
            }
            for (int k = 0; k < m; ++k)
                t[k] += bp[k];
            rows(w.d.data() + i * m, MT.data(), t.data(), m, m, nullptr);
            for (int k = 0; k < n; ++k)
                p[k] += ap[k];
        }
        Real *x = w.x.data(), *u = w.u.data();
        for (int i = 0; i < last; ++i, x += n, u += m) {
            rows(u, KT.data(), x, n, m, w.d.data() + i * m);
            for (int k = 0; k < m; ++k)
                u[k] = -u[k];
            dyn.apply<false>(x + n, A, x, f.data());
            add_columns(x + n, B.data(), u, n, m);
        }
    }
};

// A face is a_i' z <= b_i, except a lower box limit which uses a negative
// signed multiplier and the same response column as its upper limit.
enum Family : unsigned char { Box, Linear, TimeLinear };
// Warm starts only need the identity of a face. The bound and normal
// are read again on every solve, including time-varying constraints.
struct Hint {
    Family kind = Box;
    bool state = false;
    signed char sign = 1;
    int step = 0, component = 0;
    Hint() = default;
    Hint(Family family, bool is_state, int knot, int row, int orientation)
        : kind(family), state(is_state), sign(static_cast<signed char>(orientation)), step(knot),
          component(row) {}
};

struct Face : Hint {
    using Hint::Hint;
    Face() = default;
    Face(const Hint &hint) : Hint(hint) {}
    int column = -1;
    Idx offset = 0;
    const Real *a = nullptr; // only valid within one prediction
    Idx stride = 0;
    Real bound = 0;
    int len = 1;
    template <class Vector> Real dot(const Vector &v, Idx skipped = 0) const {
        if (!a) return v[offset - skipped];
        Real d = 0;
        for (Idx k = 0; k < len; ++k)
            d += v[offset - skipped + k] * a[k * stride];
        return d;
    }
    bool init(const TinyWorkspace &w, const TinySettings &s, const Policy &p) {
        len = state ? p.n : p.m;
        if (step < 0 || step >= (state ? p.N : p.N - 1) || component < 0) return false;
        offset = (state ? 0 : p.ns) + step * len;
        if (kind == Box) {
            if (!(state ? s.en_state_bound : s.en_input_bound) || component >= len) return false;
            const Mat &val = state ? (sign > 0 ? w.x_max : w.x_min) : (sign > 0 ? w.u_max : w.u_min);
            bound = val(component, step);
            offset += component;
            len = 1;
            a = nullptr;
            stride = 0;
        } else {
            const bool tv = kind == TimeLinear;
            const bool on = tv ? (state ? s.en_tv_state_linear : s.en_tv_input_linear)
                               : (state ? s.en_state_linear : s.en_input_linear);
            if (!on) return false;
            const int count = tv ? (state ? w.numtvStateLinear : w.numtvInputLinear)
                                 : (state ? w.numStateLinear : w.numInputLinear);
            if (component >= count) return false;
            const Mat &A = tv ? (state ? w.tv_Alin_x : w.tv_Alin_u) : (state ? w.Alin_x : w.Alin_u);
            stride = A.rows();
            a = A.data() + (tv ? step * Idx(count) : 0) + component;
            bound = tv ? (state ? w.tv_blin_x : w.tv_blin_u)(component, step)
                       : (state ? w.blin_x : w.blin_u)[component];
        }
        return std::isfinite(bound);
    }
    void add(Real *dst, Real coeff) const {
        if (!a)
            dst[0] += coeff;
        else
            for (Idx k = 0; k < len; ++k)
                dst[k] += coeff * a[k * stride];
    }
};

struct Constraints {
    const TinyWorkspace &w;
    const TinySettings &s;
    const Policy &p;
    Real tol;
    // Find the most violated remaining face. A nonfinite candidate is
    // rejected separately. Infinite box bounds simply cannot be violated.
    bool worst(const Vec &z, Face &hit, Real &violation, int start = 0) const {
        violation = tol;
        for (int part = start; part < 2; ++part) {
            const bool state = part == 0;
            const Idx off = state ? 0 : p.ns;
            const int dim = state ? p.n : p.m;
            const int knots = state ? p.N : p.N - 1;
            if (state ? s.en_state_bound : s.en_input_bound) {
                const Real *hi = (state ? w.x_max : w.u_max).data();
                const Real *lo = (state ? w.x_min : w.u_min).data();
                Idx index = -1;
                int sign = 1;
                for (Idx k = 0; k < Idx(dim) * knots; ++k) {
                    const Real v = z[off + k];
                    if (v - hi[k] > violation) {
                        violation = v - hi[k];
                        index = k;
                        sign = 1;
                    }
                    if (lo[k] - v > violation) {
                        violation = lo[k] - v;
                        index = k;
                        sign = -1;
                    }
                }
                if (index >= 0) hit = Face{Box, state, int(index / dim), int(index % dim), sign};
            }
            for (Family family : {Linear, TimeLinear}) {
                const bool tv = family == TimeLinear;
                if (!(tv ? (state ? s.en_tv_state_linear : s.en_tv_input_linear)
                         : (state ? s.en_state_linear : s.en_input_linear)))
                    continue;
                const int count = tv ? (state ? w.numtvStateLinear : w.numtvInputLinear)
                                     : (state ? w.numStateLinear : w.numInputLinear);
                for (int i = int(state); i < knots; ++i)
                    for (int j = 0; j < count; ++j) {
                        Face f{family, state, i, j, 1};
                        if (!f.init(w, s, p)) return false;
                        const Real d = f.dot(z) - f.bound;
                        if (!std::isfinite(d)) return false;
                        if (d > violation) {
                            violation = d;
                            hit = f;
                        }
                    }
            }
        }
        return violation == tol || hit.init(w, s, p);
    }
};

struct Direction {
    std::uint64_t generation = 0;
    Idx offset = -1;
    Vec normal, result;
    bool match(const Face &f) const {
        if (offset != f.offset) return false;
        if (!f.a) return !normal.size();
        if (normal.size() != f.len) return false;
        for (Idx k = 0; k < f.len; ++k)
            if (normal[k] != f.a[k * f.stride]) return false;
        return true;
    }
};

// Limit cached directions and active-set changes, not the problem dimensions.
// A rank-deficient, cycling or oversized working set falls back to ADMM.
struct ActiveSet {
    Policy policy;
    Vec free, trial, lambda;
    std::vector<Direction> columns;
    std::vector<Face> basis;
    std::vector<Hint> previous;
    int cursor = 0;

    // At input-only faces the Schur matrix needs only control rows of a
    // response. Recover state rows by the original dynamics after the last
    // input pivot. If a state limit activates, expand the cached directions.
    bool compact = false;
    Mat input_map;
    Read direction(const Face &f) const {
        if (input_map.size()) return Read(input_map.col(f.column).data(), input_map.rows());
        return Read(columns[f.column].result.data(), columns[f.column].result.size());
    }
    std::uint64_t tag(const Face &f) const {
        return input_map.size() ? std::uint64_t(f.column) + 1 : columns[f.column].generation;
    }
    Real contraction(const Face &face, const Read &values) const {
        return face.dot(values, compact ? policy.ns : 0);
    }
    void states(Vec &z, bool nominal) const {
        const auto &p = policy;
        Real *x = z.data(), *u = x + p.ns;
        if (nominal)
            z.head(p.n) = free.head(p.n);
        else
            z.head(p.n).setZero();
        for (int i = 0; i < p.N - 1; ++i, x += p.n, u += p.m) {
            p.dyn.apply<false>(x + p.n, p.A, x, nominal && p.affine ? p.f.data() : nullptr);
            add_columns(x + p.n, p.B.data(), u, p.n, p.m);
        }
    }
    void expand() {
        if (!compact) return;
        compact = false;
        if (input_map.size()) {
            for (auto &f : basis) {
                columns.emplace_back();
                auto &c = columns.back();
                c.offset = f.offset;
                c.generation = tag(f);
                c.result = input_map.col(f.column);
                f.column = int(columns.size()) - 1;
            }
            input_map.resize(0, 0);
        }
        for (auto &c : columns) {
            if (c.offset < 0) continue;
            Vec full(policy.size);
            full.tail(c.result.size()) = c.result;
            states(full, false);
            full.swap(c.result);
        }
    }

    bool attach(Face &f, int budget) {
        if (f.state || (input_map.size() && f.a)) expand();
        if (input_map.size()) {
            f.column = int(f.offset - policy.ns);
            for (const auto &b : basis)
                if (b.column == f.column) return false;
            basis.push_back(f);
            return true;
        }
        int idx = 0;
        for (; idx < int(columns.size()); ++idx)
            if (columns[idx].match(f)) break;
        if (idx < int(columns.size())) {
            for (const Face &b : basis)
                if (b.column == idx) return false;
        } else {
            if (idx < budget) {
                if (idx == int(columns.capacity())) columns.reserve(std::min(budget, std::max(4, 2 * idx)));
                columns.emplace_back();
            } else {
                bool found = false;
                for (int k = 0; k < budget && !found; ++k) {
                    idx = cursor % budget;
                    cursor = (idx + 1) % budget;
                    found = true;
                    for (const Face &b : basis)
                        if (b.column == idx) {
                            found = false;
                            break;
                        }
                }
                if (!found) return false;
            }
            Direction &col = columns[idx];
            col.generation = ++generation;
            col.offset = f.offset;
            if (!f.a) col.normal.resize(0);
            if (compact && !f.a) {
                policy.control_impulse(col.result, f.step, f.component);
            } else {
                auto &normal = trial;
                normal.setZero(policy.size);
                f.add(normal.data() + f.offset, 1);
                if (f.a) col.normal = normal.segment(f.offset, f.len);
                if (compact) {
                    policy.impulse(normal, normal, f.step);
                    col.result = normal.tail(policy.size - policy.ns);
                } else
                    policy.impulse(normal, col.result, f.step);
            }
#ifdef TINYMPC_AB_TEST
            ++last_misses;
#endif
            if (!col.result.allFinite()) {
                col.offset = -1;
                return false;
            }
        }
        f.column = idx;
        basis.push_back(f);
        return true;
    }

    // Apply a symmetric inverse. The condensed control map is symmetric
    // because both passes use the same feedback and symmetric pivots.
    // Only the lower triangle of the inverse is stored, column by column.
    Vec inverse, left, pivot_col, rhs;
    int rank = 0;
    void reserve_rank(int k, int budget) {
        if (left.size() >= k) return;
        int cap = std::min(budget, std::max({k, 4, 2 * int(left.size())}));
        order.resize(cap);
        Vec tmp(triangular(cap));
        if (rank) tmp.head(triangular(rank)) = inverse.head(triangular(rank));
        inverse.swap(tmp);
        left.resize(cap);
        pivot_col.resize(cap);
        rhs.resize(cap);
        if (lambda.size() < cap) lambda.conservativeResize(cap);
    }

    bool border() {
        const int k = rank;
        const Face &f = basis[k];
        const auto d = direction(f);
        const Real diag = -contraction(f, d);
        for (int j = 0; j < k; ++j)
            left[j] = -contraction(basis[j], d);
        auto *a = inverse.data();
        Real *v = pivot_col.data();
        apply_inverse(a, left.data(), v, k);
        const Real update = inner(left.data(), v, k), pivot = diag - update;
        const Real floor =
            (k + 1) * std::numeric_limits<Real>::epsilon() * (std::abs(diag) + std::abs(update));
        if (!(pivot > floor) || !std::isfinite(pivot)) return false;
        const Real alpha = 1 / pivot;
        Real *bottom = a + triangular(k);
        for (int j = 0; j < k; ++j, a += j) {
            bottom[j] = -alpha * v[j];
            for (int l = 0; l <= j; ++l)
                a[l] -= v[l] * bottom[j];
        }
        bottom[k] = alpha;
        ++updates;
        order[k] = tag(f);
        ++rank;
        return true;
    }

    // Retain the inverse for common active rows even when the stage order
    // changes. A response slot can be evicted. Match unique generations,
    // never just its index. Refactor periodically to bound roundoff drift.
    std::vector<std::uint64_t> order;
    std::uint64_t generation = 0;
    int updates = 0;
    bool downdate(int i, bool refresh = false) {
        const int k = --rank;
        Real *a = inverse.data(), *b = a + triangular(k);
        if (i != k) {
            std::swap(order[i], order[k]);
            Real *row = a + triangular(i);
            for (int j = 0; j < i; ++j)
                std::swap(b[j], row[j]);
            std::swap(row[i], b[k]);
            for (int j = i + 1; j < k; ++j)
                std::swap(b[j], a[triangular(j) + i]);
        }
        if (!(b[k] > 0) || !std::isfinite(b[k])) return false;
        const Real r = 1 / b[k];
        if (refresh) {
            if (i != k) std::swap(lambda[i], lambda[k]);
            const Real scale = lambda[k] * r;
            for (int j = 0; j < k; ++j)
                lambda[j] -= b[j] * scale;
        }
        for (int j = 0; j < k; ++j, a += j) {
            const Real v = b[j] * r;
            for (int l = 0; l <= j; ++l)
                a[l] -= b[l] * v;
        }
        ++updates;
        return true;
    }

    bool remove(int index, bool refresh = false) {
        if (!downdate(index, refresh)) return false;
        if (index != rank) std::swap(basis[index], basis.back());
        basis.pop_back();
        return true;
    }

    void align_basis(int budget) {
        reserve_rank(int(basis.size()), budget);
        if (updates >= 64) {
            rank = 0;
            updates = 0;
        }
        for (int i = 0; i < rank;) {
            int j = i;
            while (j < int(basis.size()) && tag(basis[j]) != order[i])
                ++j;
            if (j == int(basis.size())) {
                if (!downdate(i)) {
                    rank = 0;
                    return;
                }
            } else {
                if (i != j) std::swap(basis[i], basis[j]);
                ++i;
            }
        }
    }

    bool solve_basis() {
        const int k = int(basis.size());
        if (!k) {
            trial = free;
            return true;
        }
        while (rank < k)
            if (!border()) return false;
        for (int j = 0; j < k; ++j)
            rhs[j] = basis[j].dot(free) - basis[j].bound;
        apply_inverse(inverse.data(), rhs.data(), lambda.data(), k);
        if (!lambda.head(k).allFinite()) return false;
        return true;
    }

    // A violated face may lie in the span of the existing normals. Move
    // along its dual direction until a multiplier reaches zero, then swap
    // the blocking row out. An absent blocking row leaves the stock fallback.
    bool insert(Face &hit, int budget, bool &current) {
        if (rank == budget && rank < policy.size - policy.ns) return false;
        const Real defect = hit.dot(trial) - hit.bound;
        if (!attach(hit, budget + 1)) return false;
        if (rank < budget) {
            reserve_rank(rank + 1, budget);
            if (border()) {
                // One new multiplier is given by the signed constraint
                // defect divided by the scalar complement. No second
                // dense solve is needed for the remaining multipliers.
                const int k = rank - 1;
                const Real next = defect * inverse[triangular(k) + k];
                if (!std::isfinite(next)) return false;
                for (int j = 0; j < k; ++j)
                    lambda[j] -= next * pivot_col[j];
                lambda[k] = next;
                current = true;
                return true;
            }
        }
        if (!rank) return false;
        if (rank == budget) {
            const auto d = direction(hit);
            for (int j = 0; j < rank; ++j)
                left[j] = -contraction(basis[j], d);
            apply_inverse(inverse.data(), left.data(), pivot_col.data(), rank);
        }
        Real ratio = std::numeric_limits<Real>::infinity();
        int blocker = -1;
        for (int i = 0; i < rank; ++i) {
            const Real slope = basis[i].sign * hit.sign * pivot_col[i];
            if (slope <= std::numeric_limits<Real>::epsilon()) continue;
            const Real value = basis[i].sign * lambda[i] / slope;
            if (value < ratio) {
                ratio = value;
                blocker = i;
            }
        }
        if (blocker < 0) return false;
        basis.pop_back();
        if (!remove(blocker)) return false;
        basis.push_back(hit);
        return true;
    }

    bool correct(const Constraints &cons, Face &hit, Real &violation) {
        const Idx len = compact ? policy.size - policy.ns : policy.size;
        trial.resize(policy.size);
        trial.tail(len) = free.tail(len);
        for (int j = 0; j < int(basis.size()); ++j)
            trial.tail(len).noalias() += lambda[j] * direction(basis[j]);
        if (compact) {
            if (!cons.worst(trial, hit, violation, 1)) return false;
            if (violation > cons.tol) return true;
            states(trial, true);
        }
        return trial.allFinite() && cons.worst(trial, hit, violation);
    }

    bool implicit_seed = false;
    static bool interior(const Real *a, Idx n, bool bounded, const Mat &lo, const Mat &hi) {
        unsigned bad = 0;
        if (bounded) {
            const Real *l = lo.data(), *h = hi.data();
            for (Idx k = 0; k < n; ++k)
                bad |= !(a[k] <= h[k]) | !(a[k] >= l[k]) | !std::isfinite(a[k]);
        } else {
            for (Idx k = 0; k < n; ++k)
                bad |= !std::isfinite(a[k]);
        }
        return !bad;
    }

    struct Limit {
        Face face;
        Real bound, slope;
    };
    std::vector<Limit> lower, upper;
    Vec slopes;

    // Some linear state limits become independent input limits once x_i
    // is known. For a fully constrained prefix, each input is then fixed
    // causally. Use the free feedback after the prefix. A reverse sweep
    // recovers the original state/input multipliers and checks their signs.
    // The normal can vary by knot. A coupled or partly constrained stage
    // simply goes to the general active set.
    bool causal(const Constraints &cons, int budget, Real *force, bool all_tight = false) {
        const auto &w = cons.w;
        const auto &s = cons.s;
        auto &p = policy;
        const int n = p.n, m = p.m, N = p.N;
        if (!(s.en_state_linear || s.en_tv_state_linear) || !p.exactF || s.en_state_soc || s.en_input_soc ||
            s.en_input_linear || s.en_tv_input_linear)
            return false;
        trial.resize(p.size);
        trial.head(n) = free.head(n);
        Real *x0 = trial.data(), *u0 = x0 + p.ns;
        lower.resize(m);
        upper.resize(m);
        slopes.resize(budget);
        const Real inf = std::numeric_limits<Real>::infinity();
        for (int i = 0; i < N - 1; ++i) {
            Real *x = x0 + i * n, *u = u0 + i * m;
            rows(u, p.feedback(i), x, n, m, p.ff.data() + i * m);
            p.dyn.apply<false>(x + n, p.A, x, p.f.data());
            for (int j = 0; j < m; ++j) {
                lower[j].bound = s.en_input_bound ? w.u_min(j, i) : -inf;
                upper[j].bound = s.en_input_bound ? w.u_max(j, i) : inf;
                lower[j].slope = upper[j].slope = 1;
                lower[j].face = Face{Box, false, i, j, -1};
                upper[j].face = Face{Box, false, i, j, 1};
            }
            for (Family family : {Linear, TimeLinear}) {
                const bool tv = family == TimeLinear;
                if (!(tv ? s.en_tv_state_linear : s.en_state_linear)) continue;
                const int num = tv ? w.numtvStateLinear : w.numStateLinear;
                for (int j = 0; j < num; ++j) {
                    Face a{family, true, i + 1, j, 1};
                    if (!a.init(w, s, p)) return false;
                    int pivot = -1;
                    Real scale = 0;
                    for (int l = 0; l < m; ++l) {
                        Real d = 0;
                        for (int k = 0; k < n; ++k)
                            d += a.a[k * a.stride] * p.B(k, l);
                        if (d != 0) {
                            if (pivot >= 0) return false;
                            pivot = l;
                            scale = d;
                        }
                    }
                    if (pivot < 0) continue;
                    Real b = (a.bound - a.dot(trial)) / scale;
                    Limit &lim = scale > 0 ? upper[pivot] : lower[pivot];
                    if (scale > 0 ? b < lim.bound : b > lim.bound) lim = Limit{a, b, scale};
                }
            }
            int at = 0;
            for (int j = 0; j < m; ++j) {
                if (upper[j].bound < lower[j].bound) return false;
                if (!all_tight && u[j] > lower[j].bound && u[j] < upper[j].bound) continue;
                const auto &row = upper[j].bound - u[j] <= u[j] - lower[j].bound ? upper[j] : lower[j];
                if (!std::isfinite(row.bound)) return false;
                if (int(basis.size()) >= budget) return false;
                auto a = row.face;
                if (a.kind == Box && !a.init(w, s, p)) return false;
                slopes[basis.size()] = row.slope;
                basis.push_back(a);
                u[j] = row.bound;
                ++at;
            }
            add_columns(x + n, p.B.data(), u, n, m);
            if (!at) {
                if (!i) return false;
                for (int k = i + 1; k < N - 1; ++k) {
                    x += n;
                    u += m;
                    rows(u, p.feedback(k), x, n, m, p.ff.data() + k * m);
                    p.dyn.apply<false>(x + n, p.A, x, p.f.data());
                    add_columns(x + n, p.B.data(), u, n, m);
                }
                break;
            }
            if (at != m) return false;
        }
        Face hit;
        Real violation;
        if (!trial.allFinite() || !cons.worst(trial, hit, violation) || violation > cons.tol) return false;
        if (lambda.size() < budget) lambda.resize(budget);
        const int active = int(basis.size());
        Real *cur = p.h.data(), *prev = p.next.data(), *t = p.t.data();

        for (int j = 0; j < n; ++j)
            cur[j] = p.terminal[j] - p.sx * x0[p.ns - n + j];
        for (int i = N - 2; i >= 0; --i) {
            Real *x = x0 + i * n, *u = u0 + i * m;
            rows(t, p.KT.data(), x, n, m, u);
            rows(force, p.Einv.data(), t, m, m, p.bp.data());
            const Real *z = force;
            if (i * m < active) {
                for (int j = 0; j < m; ++j) {
                    const int k = i * m + j;
                    const auto &a = basis[k];
                    lambda[k] =
                        (p.su * u[j] + p.R[j] * w.Uref(j, i) - z[j] - inner(p.B.data() + j * n, cur, n)) /
                        slopes[k];
                    if (!(lambda[k] * a.sign >= 0) || !std::isfinite(lambda[k])) return false;
                    if (a.state) a.add(cur, lambda[k]);
                }
            }
            if (!i) break;
            p.dyn.apply<true>(prev, p.A, cur, p.ap.data());
            add_columns(prev, p.KT.data(), z, n, m);
            for (int j = 0; j < n; ++j)
                prev[j] += -p.Q[j] * w.Xref(j, i) - p.sx * x[j];
            std::swap(prev, cur);
        }
#ifdef TINYMPC_AB_TEST
        ++last_passes;
#endif
        return true;
    }

    bool candidate(TinySolver *solver) {
        auto &w = *solver->work;
        const auto &s = *solver->settings;
        const auto &c = *solver->cache;
        const Real sx = c.rho * (1 + (s.en_state_linear != 0) + (s.en_tv_state_linear != 0) +
                                 (s.en_state_soc && w.numStateCones > 0));
        const Real su = c.rho * (1 + (s.en_input_linear != 0) + (s.en_tv_input_linear != 0) +
                                 (s.en_input_soc && w.numInputCones > 0));
        if (!policy.matches(w, c, sx, su)) {
            // Do not retain a large working set when switching models.
            if (policy.n) *this = ActiveSet{};
            compact = true;
#ifdef TINYMPC_AB_TEST
            ++builds;
#endif
            if (!policy.build(w, c, sx, su)) return false;
        }
        const bool box = !s.en_state_linear && !s.en_input_linear && !s.en_tv_state_linear &&
                         !s.en_tv_input_linear && !s.en_state_soc && !s.en_input_soc;
        const bool inverse = box && policy.exactF && s.abs_pri_tol >= 1e-9 && s.abs_dua_tol >= 1e-9;
        policy.prepare(w, inverse && previous.empty());
        implicit_seed = false;
        basis.clear();
        if (inverse) {
            // With only box constraints the legacy warm start reads v,z,g,y
            // and x0. Reuse its x,u outputs, retaining x0 exactly. Fall
            // back to a separate free trajectory only for active bounds.
            policy.rollout(policy.ff, w.x.data(), w.u.data(), true);
            if (interior(w.u.data(), w.u.size(), s.en_input_bound, w.u_min, w.u_max) &&
                interior(w.x.data(), w.x.size(), s.en_state_bound, w.x_min, w.x_max)) {
                implicit_seed = true;
                return true;
            }
            free.resize(policy.size);
            free.head(policy.ns) = Read(w.x.data(), policy.ns);
            free.tail(w.u.size()) = Read(w.u.data(), w.u.size());
        } else {
            free.resize(policy.size);
            free.head(policy.n) = w.x.col(0);
            policy.rollout(policy.ff, free.data(), free.data() + policy.ns, true);
            if (box && interior(free.data() + policy.ns, w.u.size(), s.en_input_bound, w.u_min, w.u_max) &&
                interior(free.data(), policy.ns, s.en_state_bound, w.x_min, w.x_max)) {
                trial = free;
                return true;
            }
        }
        if (policy.extrapolated) {
            policy.exact_preview(w);
            return candidate(solver);
        }
        if (!free.allFinite()) return false;
        const Real eps = std::numeric_limits<Real>::epsilon();
        const Real tol = std::min(s.abs_pri_tol / Real(16), std::max(Real(1e-10), Real(16) * eps));
        Constraints cons{w, s, policy, tol};
        Face hit;
        Real violation = 0;
        if (!cons.worst(free, hit, violation)) return false;
        if (violation == tol) {
            trial = free;
            return true;
        }
        const int budget =
            int(std::min<Idx>(std::min<int>(TINYMPC_MAX_ACTIVE, s.max_iter - 1), policy.size - policy.ns));
        if (budget <= 0) return false;
        // Estimate the capacity from the current violations. Never
        // preallocate a direction solely because the horizon is long.
        if (box && !hit.state && s.en_input_bound && columns.empty() && !input_map.size() && compact) {
            int count = 0;
            const auto *z = free.data() + policy.ns;
            for (Idx i = 0; i < w.u.size(); ++i)
                count += int((z[i] > w.u_max.data()[i]) | (z[i] < w.u_min.data()[i]));
            if (count > 3) {
                const auto need = int(std::min<Idx>(budget, Idx(count) + (Idx(count) + 3) / 4));
                const Idx len = w.u.size();
                if (3 * Idx(count) >= len && 2 * len <= 3 * Idx(budget)) {
                    policy.assemble_inputs(input_map);
                    generation = len;
#ifdef TINYMPC_AB_TEST
                    last_misses += int(len);
#endif
                } else
                    columns.reserve(std::min<Idx>(budget, 2 * Idx(need)));
                basis.reserve(need);
                reserve_rank(need, budget);
            }
        }
        if (causal(cons, budget, solver->work->d.data())) return true;
        if ((s.en_state_linear || s.en_tv_state_linear) && budget >= w.u.size() &&
            (previous.empty() || previous.size() >= std::size_t(w.u.size() - w.nu))) {
            // A later hard limit can make an earlier input active even
            // when the free feedback lies just inside the interval.
            basis.clear();
            if (causal(cons, budget, solver->work->d.data(), true)) return true;
        }
        basis.clear();
        // A hint only. Re-read normals and bounds on every solve. The saved
        // working set has no solver pointers or links to user memory.
        if (w.iter > 0 && !previous.empty() && int(previous.size()) <= budget) {
            const Real d0 = (w.x.col(0) - w.vnew.col(0)).cwiseAbs().maxCoeff();
            const Real d1 = (w.x.col(0) - w.vnew.col(1)).cwiseAbs().maxCoeff();
            const bool shift = d1 < d0;
            for (Face f : previous) {
                // A state at step one becomes the fixed initial state.
                if (shift && --f.step < int(f.state)) continue;
                if (!f.init(w, s, policy) || !attach(f, budget)) {
                    basis.clear();
                    break;
                }
            }
        }
        if (!basis.empty() && (s.en_state_linear || s.en_tv_state_linear)) {
            for (Face f : previous) {
                if (f.state && f.step == policy.N - 1 && f.kind != Box && int(basis.size()) < budget &&
                    f.init(w, s, policy))
                    attach(f, budget);
            }
        }
        bool warm = !basis.empty();
        if (!warm && !attach(hit, budget)) return false;
        const int limit = int(std::min<long long>(s.max_iter - 1, 2LL * budget + 2));
        align_basis(budget);
        bool current = false;
        for (int pass = 0; pass < limit; ++pass) {
#ifdef TINYMPC_AB_TEST
            ++last_passes;
#endif
            if (!current && !solve_basis()) {
                // A shifted set can become dependent. Restart once with
                // only the original most violated face in the working set.
                if (!warm) return false;
                warm = false;
                basis.clear();
                rank = 0;
                if (!cons.worst(free, hit, violation) || !attach(hit, budget)) return false;
                continue;
            }
            current = false;
            int bad = -1;
            Real wrong = 0;
            for (int j = 0; j < int(basis.size()); ++j) {
                const Real v = -basis[j].sign * lambda[j];
                if (v > wrong) {
                    bad = j;
                    wrong = v;
                }
            }
            if (bad >= 0) {
                if (!remove(bad, true)) return false;
                current = true;
                continue;
            }
            if (!correct(cons, hit, violation)) return false;
            if (violation == tol) return true;
            if (!insert(hit, budget, current)) return false;
        }
        return false;
    }

    void remember() { previous.assign(basis.begin(), basis.end()); }
};

inline bool near(const Mat &a, const Mat &b, Real tol) {
    return a.allFinite() && (a - b).cwiseAbs().maxCoeff() < tol;
}

struct Predictor {
    ActiveSet problem;
    bool constraints_verified(const TinyWorkspace &w, const TinySettings &s,
                              const TinySolution &sol) const {
        for (int pass = 0; pass < 2; ++pass) {
            const bool state = !pass;
            const auto &z = state ? sol.x : sol.u;
            for (Family family : {Linear, TimeLinear}) {
                const bool tv = family == TimeLinear;
                if (!(tv ? (state ? s.en_tv_state_linear : s.en_tv_input_linear)
                         : (state ? s.en_state_linear : s.en_input_linear)))
                    continue;
                const int count = tv ? (state ? w.numtvStateLinear : w.numtvInputLinear)
                                     : (state ? w.numStateLinear : w.numInputLinear);
                for (int i = 0; i < z.cols(); ++i)
                    for (int j = 0; j < count; ++j) {
                        Face f{family, state, i, j, 1};
                        if (!f.init(w, s, problem.policy)) return false;
                        Real sum = 0;
                        for (int k = 0; k < z.rows(); ++k)
                            sum += z(k, i) * f.a[f.stride * k];
                        if (!(sum - f.bound < s.abs_pri_tol / 2)) return false;
                    }
            }
            if (!(state ? s.en_state_soc : s.en_input_soc)) continue;
            const auto &offset = state ? w.Acx : w.Acu;
            const auto &length = state ? w.qcx : w.qcu;
            const auto &mu = state ? w.cx : w.cu;
            for (int k = 0; k < offset.size(); ++k)
                for (int t = 0; t < z.cols(); ++t) {
                    const int start = offset[k], d = length[k] - 1;
                    const Real violation = z.col(t).segment(start, d).norm() - mu[k] * z(start + d, t);
                    if (!(violation < s.abs_pri_tol)) return false;
                }
        }
        return true;
    }

    bool free_check(TinySolver *solver) {
        auto &w = *solver->work;
        auto &p = problem.policy;
        const auto &s = *solver->settings;
        const Real rho = solver->cache->rho;
        const Real tol = std::min({Real(1e-9), s.abs_pri_tol / 8, s.abs_dua_tol / (4 * rho)});
        if (!p.recover(w, solver->solution->u, rho, tol)) {
            if (p.extrapolated) return false;
            problem.trial.resize(p.size);
            problem.trial.head(p.ns) = Read(w.x.data(), p.ns);
            problem.trial.tail(w.u.size()) = Read(w.u.data(), w.u.size());
            return explicit_check(solver);
        }
        w.v = w.x;
        w.z = solver->solution->u;
        w.g.setZero();
        w.y.setZero();
        w.vnew = w.x;
        w.znew = w.u;
        // Both projections are identities. All differences but z-znew
        // vanish by equality of the stored arrays. Evaluate the remaining
        // difference explicitly in the original units.
        w.iter = 1;
        w.primal_residual_input = w.primal_residual_state = w.dual_residual_state = 0;
        w.dual_residual_input = rho * (w.z - w.znew).cwiseAbs().maxCoeff();
        if (!(w.dual_residual_input < s.abs_dua_tol)) return false;
        w.status = 1;
        auto &sol = *solver->solution;
        sol.solved = sol.iter = 1;
        sol.x = w.x;
        sol.u = w.u;
        return true;
    }

    // Project one linear family in the same row order as update_slack.
    // All vectors are views into the existing workspace. Avoid a temporary
    // allocation and copy of every row on every knot.
    static void linear_projection(const Mat &a, const Real *b, int count, Mat &arg, bool tv) {
        const int stride = int(a.rows()), n = int(arg.rows());
        for (int i = 0; i < arg.cols(); ++i) {
            Real *v = arg.data() + n * i;
            const int start = tv ? i * count : 0;
            for (int j = 0; j < count; ++j) {
                const Real *row = a.data() + start + j;
                Real dot = 0;
                for (int k = 0; k < n; ++k)
                    dot += row[k * stride] * v[k];
                if (dot > b[start + j]) {
                    Real norm = 0;
                    for (int k = 0; k < n; ++k)
                        norm += row[k * stride] * row[k * stride];
                    const Real d = (dot - b[start + j]) / norm;
                    for (int k = 0; k < n; ++k)
                        v[k] -= row[k * stride] * d;
                }
            }
        }
    }
    // Add the predicted normal forces to a cost, a projection argument,
    // or the scaled duals. No solver-owned pointers are retained.
    void normals(TinySolver *solver, int dest) const {
        auto &w = *solver->work;
        auto &sol = *solver->solution;
        const Real rho = solver->cache->rho;
        for (int j = 0; j < int(problem.basis.size()); ++j) {
            const Face &a = problem.basis[j];
            Mat *out;
            if (dest == 0)
                out = a.state ? &w.q : &w.r;
            else if (dest == 1)
                out = a.state ? (a.kind == Box      ? &sol.x
                                 : a.kind == Linear ? &w.vlnew
                                                    : &w.vlnew_tv)
                              : (a.kind == Box      ? &sol.u
                                 : a.kind == Linear ? &w.zlnew
                                                    : &w.zlnew_tv);
            else
                out = a.state ? (a.kind == Box      ? &w.g
                                 : a.kind == Linear ? &w.gl
                                                    : &w.gl_tv)
                              : (a.kind == Box      ? &w.y
                                 : a.kind == Linear ? &w.yl
                                                    : &w.yl_tv);
            a.add(out->data() + (a.offset - (a.state ? 0 : problem.policy.ns)),
                  dest == 0 ? problem.lambda[j] : problem.lambda[j] / rho);
        }
    }
    void seed(TinySolver *solver) {
        auto &w = *solver->work;
        const auto &s = *solver->settings;
        const auto &p = problem.policy;
        w.v = Eigen::Map<const Mat>(problem.trial.data(), p.n, p.N);
        w.z = Eigen::Map<const Mat>(problem.trial.data() + p.ns, p.m, p.N - 1);
        w.vnew = w.v;
        w.znew = w.z;
        w.g.setZero();
        w.y.setZero();
        if (s.en_state_linear) w.gl.setZero();
        if (s.en_input_linear) w.yl.setZero();
        if (s.en_tv_state_linear) w.gl_tv.setZero();
        if (s.en_tv_input_linear) w.yl_tv.setZero();
        normals(solver, 2);
    }
    bool project(TinySolver *solver, Real tol) {
        const auto &s = *solver->settings;
        auto &w = *solver->work;
        auto &sol = *solver->solution;
        sol.x = w.x;
        sol.u = w.u;
        if (s.en_state_linear) w.vlnew = w.x;
        if (s.en_input_linear) w.zlnew = w.u;
        if (s.en_tv_state_linear) w.vlnew_tv = w.x;
        if (s.en_tv_input_linear) w.zlnew_tv = w.u;
        normals(solver, 1);
        if (s.en_state_bound) sol.x = w.x_max.cwiseMin(w.x_min.cwiseMax(sol.x));
        if (s.en_input_bound) sol.u = w.u_max.cwiseMin(w.u_min.cwiseMax(sol.u));
        if (!near(sol.x, w.x, tol) || !near(sol.u, w.u, tol)) return false;
        if (s.en_state_linear) {
            linear_projection(w.Alin_x, w.blin_x.data(), w.numStateLinear, w.vlnew, false);
            if (!near(w.vlnew, w.x, tol)) return false;
        }
        if (s.en_input_linear) {
            linear_projection(w.Alin_u, w.blin_u.data(), w.numInputLinear, w.zlnew, false);
            if (!near(w.zlnew, w.u, tol)) return false;
        }
        if (s.en_tv_state_linear) {
            linear_projection(w.tv_Alin_x, w.tv_blin_x.data(), w.numtvStateLinear, w.vlnew_tv, true);
            if (!near(w.vlnew_tv, w.x, tol)) return false;
        }
        if (s.en_tv_input_linear) {
            linear_projection(w.tv_Alin_u, w.tv_blin_u.data(), w.numtvInputLinear, w.zlnew_tv, true);
            if (!near(w.zlnew_tv, w.u, tol)) return false;
        }
        for (int pass = 0; pass < 2; ++pass) {
            bool state = !pass;
            if (!(state ? s.en_state_soc : s.en_input_soc)) continue;
            auto &out = state ? w.vcnew : w.zcnew;
            const auto &raw = state ? w.x : w.u;
            const auto &offset = state ? w.Acx : w.Acu;
            const auto &length = state ? w.qcx : w.qcu;
            const auto &mu = state ? w.cx : w.cu;
            if (offset.size() == 0) continue;
            out = raw;
            for (int i = 0; i < out.cols(); ++i)
                for (int j = 0; j < offset.size(); ++j) {
                    auto seg = out.col(i).segment(offset[j], length[j]);
                    seg = project_soc(seg, mu[j]);
                }
            if (!near(out, raw, tol)) return false;
        }
        return constraints_verified(w, s, sol);
    }
    // q,r,p,d are overwritten before any read by the original algorithm.
    // Project into the solution and auxiliary arrays, also overwritten by
    // that algorithm. Only an enabled non-box family needs a copy of the
    // corresponding primal variables. Reuse the no-longer-needed free path.
    bool explicit_check(TinySolver *solver) {
        auto &w = *solver->work;
        const auto &s = *solver->settings;
        auto &p = problem.policy;
        auto &sol = *solver->solution;
        problem.implicit_seed = false;
        const Idx nu = p.size - p.ns;
        const auto &v = problem.trial;
        const bool save_x = s.en_state_linear || s.en_tv_state_linear || s.en_state_soc;
        const bool save_u = s.en_input_linear || s.en_tv_input_linear || s.en_input_soc;
        if (save_x) problem.free.head(p.ns) = Read(w.x.data(), p.ns);
        if (save_u) problem.free.tail(nu) = Read(w.u.data(), nu);
        const int T = p.N - 1;
        w.q = -(w.Xref.array().colwise() * p.Q.array());
        w.q.col(T) = p.terminal;
        Write(w.q.data(), p.ns) -= p.sx * v.head(p.ns);
        w.r = -(w.Uref.array().colwise() * p.R.array());
        Write(w.r.data(), nu) -= p.su * v.tail(nu);
        normals(solver, 0);
        w.p.col(T) = w.q.col(T);
        w.q.col(T).array() -= w.Xref.col(T).array() * w.Q.array() + p.terminal.array();
#ifdef TINYMPC_ORIGINAL_SWEEP
        backward_pass_grad(solver);
        forward_pass(solver);
#else
        p.check_pass(w);
#endif
        const Real tol =
            std::min({Real(1e-8), s.abs_pri_tol / 4, s.abs_dua_tol / (4 * solver->cache->rho)});
        const bool ok = w.x.allFinite() && w.u.allFinite() &&
                        (Read(w.x.data(), p.ns) - v.head(p.ns)).cwiseAbs().maxCoeff() < tol &&
                        (Read(w.u.data(), nu) - v.tail(nu)).cwiseAbs().maxCoeff() < tol &&
                        project(solver, tol);
        if (!ok) {
            if (save_x) Write(w.x.data(), p.ns) = problem.free.head(p.ns);
            if (save_u) Write(w.u.data(), nu) = problem.free.tail(nu);
            return false;
        }
        w.v = Eigen::Map<const Mat>(v.data(), p.n, p.N);
        w.z = Eigen::Map<const Mat>(v.data() + p.ns, p.m, T);
        w.vnew = sol.x;
        w.znew = sol.u;
        w.g = w.x - sol.x;
        w.y = w.u - sol.u;
        if (s.en_state_soc && w.numStateCones > 0) w.gc = w.x - w.vcnew;
        if (s.en_input_soc && w.numInputCones > 0) w.yc = w.u - w.zcnew;
        if (s.en_state_linear) w.gl = w.x - w.vlnew;
        if (s.en_input_linear) w.yl = w.u - w.zlnew;
        if (s.en_tv_state_linear) w.gl_tv = w.x - w.vlnew_tv;
        if (s.en_tv_input_linear) w.yl_tv = w.u - w.zlnew_tv;
        normals(solver, 2);
        w.iter = 1;
        if (!termination_condition(solver)) return false;
        w.status = sol.solved = sol.iter = 1;
        return true;
    }

    bool certify(TinySolver *solver) {
        return problem.implicit_seed ? free_check(solver) : explicit_check(solver);
    }

    bool attempt(TinySolver *solver, bool suffix = false) {
        if (suffix) {
            // At a prescribed x0 the first row of a state inequality is a
            // constant. It changes only p0, which is never used in d or x.
            // Use the reachable suffix only to initialize the original
            // solver. Never certify this as a feasible prediction.
            if (problem.candidate(solver)) {
                seed(solver);
                auto &w = *solver->work;
                w.x = w.v;
                w.u = w.z;
                problem.remember();
#ifdef TINYMPC_AB_TEST
                suffix_seed = true;
#endif
            } else {
                problem.previous.clear();
                problem.rank = 0;
            }
            problem.basis.clear();
            return false;
        }
        bool ok = problem.candidate(solver) && certify(solver);
        if (!ok && problem.policy.extrapolated) {
            problem.policy.exact_preview(*solver->work);
            ok = problem.candidate(solver) && certify(solver);
        }
        if (!ok) {
            problem.previous.clear();
            problem.basis.clear();
            problem.rank = 0;
            return false;
        }
        problem.remember();
        for (auto &f : problem.basis)
            f.a = nullptr;
#ifdef TINYMPC_AB_TEST
        accepted = true;
        last_rank = int(problem.basis.size());
#endif
        return true;
    }
};

inline Predictor &local() {
#if defined(TINYMPC_SINGLE_THREADED) || defined(ARDUINO)
    static Predictor predictor;
#else
    static thread_local Predictor predictor;
#endif
    return predictor;
}

// x_0 is measured, not a decision variable. Trying to pivot an already
// violated constraint on it creates a zero response column. Preserve the
// original solver's behavior for such problems.
inline bool initial_feasible(const TinyWorkspace &w, const TinySettings &s) {
    const auto x = w.x.col(0);
    if (s.en_state_bound &&
        ((x.array() > w.x_max.col(0).array()).any() || (x.array() < w.x_min.col(0).array()).any()))
        return false;
    if (s.en_state_linear)
        for (int k = 0; k < w.numStateLinear; ++k)
            if (w.Alin_x.row(k).dot(x) > w.blin_x[k]) return false;
    if (s.en_tv_state_linear)
        for (int k = 0; k < w.numtvStateLinear; ++k)
            if (w.tv_Alin_x.row(k).dot(x) > w.tv_blin_x(k, 0)) return false;
    return true;
}

// For a homogeneous unconstrained optimum the entire Riccati map, including
// any enabled box projection, maps zero to zero. Check this algebraically.
inline bool homogeneous(TinySolver *solver) {
    auto &w = *solver->work;
    const auto &s = *solver->settings;
    const auto &c = *solver->cache;
    if (s.en_state_linear || s.en_input_linear || s.en_tv_state_linear || s.en_tv_input_linear ||
        s.en_state_soc || s.en_input_soc || w.x(0, 0) != 0)
        return false;
    auto zero = [](const Real *a, Idx n) {
        unsigned bad = 0;
        for (Idx j = 0; j < n; ++j)
            bad |= a[j] != 0;
        return !bad;
    };
    auto inside = [](const Mat &lo, const Mat &hi) {
        for (Idx j = 0; j < lo.size(); ++j)
            if (!(lo.data()[j] <= 0 && hi.data()[j] >= 0)) return false;
        return true;
    };
    if (!zero(w.x.data(), w.nx) || !zero(w.fdyn.data(), w.nx) || !zero(c.APf.data(), w.nx) ||
        !zero(c.BPf.data(), w.nu) || (s.en_state_bound && !inside(w.x_min, w.x_max)) ||
        (s.en_input_bound && !inside(w.u_min, w.u_max)))
        return false;
    // Use the actual zero costs as a witness for both references. These
    // buffers are scratch even on a miss. A signed zero may just miss.
    w.q.setZero();
    w.r.setZero();
    if (!same(w.q, w.Xref) || !same(w.r, w.Uref)) return false;
    if (!w.Adyn.allFinite() || !w.Bdyn.allFinite() || !c.Kinf.allFinite() || !c.Pinf.allFinite() ||
        !c.AmBKt.allFinite() || !c.Quu_inv.allFinite() || !w.Q.allFinite() || !w.R.allFinite())
        return false;
    w.x.setZero();
    w.u.setZero();
    w.v.setZero();
    w.z.setZero();
    w.vnew.setZero();
    w.znew.setZero();
    w.y.setZero();
    w.g.setZero();
    w.p.setZero();
    w.d.setZero();
    w.status = w.iter = 1;
    auto &sol = *solver->solution;
    sol.x.setZero();
    sol.u.setZero();
    sol.solved = sol.iter = 1;
    // Exactly the residuals of the identity projection above.
    w.primal_residual_state = w.dual_residual_state = 0;
    w.primal_residual_input = w.dual_residual_input = 0;
#ifdef TINYMPC_AB_TEST
    accepted = true;
#endif
    return true;
}

inline bool try_solve(TinySolver *solver) {
#ifdef TINYMPC_AB_TEST
    accepted = suffix_seed = false;
    last_rank = last_passes = last_misses = 0;
    if (!enabled) return false;
#endif
    const auto &s = *solver->settings;
    const auto &w = *solver->work;
    // A rho change also changes the implemented terminal cost. Leave the
    // adaptive iteration schedule intact, even when a fixed-rho warm start
    // could pass before the first update.
    if (s.adaptive_rho || s.check_termination != 1 || s.max_iter <= 1 || !(solver->cache->rho > 0) ||
        !std::isfinite(solver->cache->rho) || !(s.abs_pri_tol > 0) || !(s.abs_dua_tol > 0) || w.nx <= 0 ||
        w.nu <= 0 || w.N < 2)
        return false;
    if (homogeneous(solver)) return true;
    if (!initial_feasible(w, s)) {
        if (s.en_state_bound && ((w.x.col(0).array() > w.x_max.col(0).array()).any() ||
                                 (w.x.col(0).array() < w.x_min.col(0).array()).any()))
            return false;
        if (s.en_state_soc || s.en_input_soc) return false;
        return local().attempt(solver, true);
    }
    return local().attempt(solver);
}
// Evaluate the legacy adaptive-rho normalization in stage order. This is
// deliberately the upstream convention: the affine shift and references are
// absent here, q is the stage diagonal times the current iterate, and the
// terminal P block is Pinf. No horizon-sized dense A or P is formed.
inline void stagewise_rho(RhoAdapter &adapter, TinySolver *solver, RhoBenchmarkResult &result) {
    const auto &w = *solver->work;
    const auto &c = *solver->cache;
    const int last = w.N - 1;
    Real rp = 0, rd = 0, np = 0, nd = 0;
    Mat &ax = adapter.Ax_vector;
    Mat &aty = adapter.ATy_vector;
    Mat &px = adapter.Px_vector;
    ax.resize(w.nx, 1);
    aty.resize(w.nx, 1);
    px.resize(w.nx, 1);
    auto primal = [&](Real a, Real z) {
        rp = std::max(rp, std::abs(a - z));
        np = std::max({np, std::abs(a), std::abs(z)});
    };
    auto dual = [&](Real p, Real q, Real y) {
        rd = std::max(rd, std::abs(p + q + y));
        nd = std::max({nd, std::abs(p), std::abs(q), std::abs(y)});
    };
    for (int i = 0; i < last; ++i) {
        ax.col(0).noalias() = w.Adyn * w.x.col(i);
        ax.col(0).noalias() += w.Bdyn * w.u.col(i);
        aty.col(0).noalias() = w.Adyn.transpose() * w.g.col(i + 1);
        for (int j = 0; j < w.nx; ++j) {
            primal(ax(j, 0) - w.x(j, i + 1), w.vnew(j, i + 1));
            const Real q = w.Q[j] * w.x(j, i);
            dual(q, q, aty(j, 0) - (i ? w.g(j, i) : 0));
        }
        for (int j = 0; j < w.nu; ++j) {
            primal(w.u(j, i), w.znew(j, i));
            const Real r = w.R[j] * w.u(j, i);
            dual(r, r, w.y(j, i) + w.Bdyn.col(j).dot(w.g.col(i + 1)));
        }
    }
    px.col(0).noalias() = c.Pinf * w.x.col(last);
    for (int j = 0; j < w.nx; ++j)
        dual(px(j, 0), w.Q[j] * w.x(j, last), last ? -w.g(j, last) : 0);
    result.time_us = 0;
    result.initial_rho = c.rho;
    result.pri_res = rp;
    result.dual_res = rd;
    result.final_rho = predict_rho(&adapter, rp, rd, np, nd, c.rho);
}
} // namespace tiny_portable
