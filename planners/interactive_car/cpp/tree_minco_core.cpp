// Self-contained C++17 core for Tree-MINCO forward/adjoint evaluation,
// risk-sensitive TreeTrajectoryObjective (Expected + Envelope-Theorem CVaR + ALM),
// and a native two-loop L-BFGS solver with safeguarded strong-Wolfe line search.
//
// Zero external dependencies (pure C++17 STL). Compiled to libtree_minco_core.so
// via g++ -O3 -march=native -shared -fPIC -std=c++17 and called via Python ctypes.

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <limits>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

inline double softplus(double x) {
    if (x > 20.0) return x;
    if (x < -20.0) return std::exp(x);
    return std::log1p(std::exp(x));
}

inline double sigmoid(double x) {
    if (x >= 0.0) {
        double e = std::exp(-x);
        return 1.0 / (1.0 + e);
    } else {
        double e = std::exp(x);
        return e / (1.0 + e);
    }
}

inline double smooth_pos(double u, double beta) {
    double x = beta * u;
    if (x >= 0.0) {
        return u + std::log1p(std::exp(-x)) / beta;
    } else {
        return std::log1p(std::exp(x)) / beta;
    }
}

inline double smooth_pos_deriv(double u, double beta) {
    double x = std::max(-60.0, std::min(60.0, beta * u));
    return sigmoid(x);
}

inline void smooth_hinge_and_grad(double v, double& pen, double& dpen) {
    if (v <= 0.0) {
        pen = 0.0;
        dpen = 0.0;
    } else {
        double v2 = v * v;
        pen = v2 + v2 * v;
        dpen = 2.0 * v + 3.0 * v2;
    }
}

// Evaluate polynomial derivative basis b[0..5] for order in 0..4.
inline void poly_basis(double t, int order, double b[6]) {
    b[0] = b[1] = b[2] = b[3] = b[4] = b[5] = 0.0;
    if (order == 0) {
        double t2 = t * t;
        double t3 = t2 * t;
        b[0] = 1.0;
        b[1] = t;
        b[2] = t2;
        b[3] = t3;
        b[4] = t2 * t2;
        b[5] = t3 * t2;
    } else if (order == 1) {
        double t2 = t * t;
        double t3 = t2 * t;
        b[1] = 1.0;
        b[2] = 2.0 * t;
        b[3] = 3.0 * t2;
        b[4] = 4.0 * t3;
        b[5] = 5.0 * t2 * t2;
    } else if (order == 2) {
        double t2 = t * t;
        b[2] = 2.0;
        b[3] = 6.0 * t;
        b[4] = 12.0 * t2;
        b[5] = 20.0 * t2 * t;
    } else if (order == 3) {
        b[3] = 6.0;
        b[4] = 24.0 * t;
        b[5] = 60.0 * t * t;
    } else if (order == 4) {
        b[4] = 24.0;
        b[5] = 120.0 * t;
    }
}

// Small dense partial-pivoting LU factorization (size n = 6*M, typically 12).
struct DenseLU {
    int n = 0;
    std::vector<double> lu;  // row-major n x n
    std::vector<int> piv;

    void factorize(int size, const std::vector<double>& A) {
        n = size;
        lu = A;
        piv.resize(n);
        for (int i = 0; i < n; ++i) piv[i] = i;

        for (int k = 0; k < n; ++k) {
            int max_row = k;
            double max_val = std::abs(lu[k * n + k]);
            for (int i = k + 1; i < n; ++i) {
                double v = std::abs(lu[i * n + k]);
                if (v > max_val) {
                    max_val = v;
                    max_row = i;
                }
            }
            if (max_row != k) {
                std::swap(piv[k], piv[max_row]);
                for (int j = 0; j < n; ++j) {
                    std::swap(lu[k * n + j], lu[max_row * n + j]);
                }
            }
            double diag = lu[k * n + k];
            double inv_diag = (std::abs(diag) > 1e-18) ? (1.0 / diag) : 0.0;
            for (int i = k + 1; i < n; ++i) {
                double factor = lu[i * n + k] * inv_diag;
                lu[i * n + k] = factor;
                for (int j = k + 1; j < n; ++j) {
                    lu[i * n + j] -= factor * lu[k * n + j];
                }
            }
        }
    }

    // Solve A * X = B where B is [n, D] (row-major), result written to X [n, D].
    void solve(int D, const double* B, double* X) const {
        // Apply row permutation: Y[i] = B[piv[i]]
        for (int i = 0; i < n; ++i) {
            int pi = piv[i];
            for (int d = 0; d < D; ++d) X[i * D + d] = B[pi * D + d];
        }
        // Forward substitution L * Z = Y
        for (int i = 1; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                double lij = lu[i * n + j];
                if (lij != 0.0) {
                    for (int d = 0; d < D; ++d) X[i * D + d] -= lij * X[j * D + d];
                }
            }
        }
        // Backward substitution U * X = Z
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) {
                double uij = lu[i * n + j];
                if (uij != 0.0) {
                    for (int d = 0; d < D; ++d) X[i * D + d] -= uij * X[j * D + d];
                }
            }
            double inv_u = 1.0 / lu[i * n + i];
            for (int d = 0; d < D; ++d) X[i * D + d] *= inv_u;
        }
    }

    // Solve A^T * X = B where B is [n, D] (row-major), result written to X [n, D].
    // Since P * A = L * U => A = P^T * L * U => A^T = U^T * L^T * P.
    void solve_transpose(int D, const double* B, double* X) const {
        std::vector<double> tmp(n * D);
        std::memcpy(tmp.data(), B, static_cast<size_t>(n * D) * sizeof(double));
        // Forward substitution U^T * Y = B
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < i; ++j) {
                double uji = lu[j * n + i];
                if (uji != 0.0) {
                    for (int d = 0; d < D; ++d) tmp[i * D + d] -= uji * tmp[j * D + d];
                }
            }
            double inv_u = 1.0 / lu[i * n + i];
            for (int d = 0; d < D; ++d) tmp[i * D + d] *= inv_u;
        }
        // Backward substitution L^T * Z = Y
        for (int i = n - 1; i >= 0; --i) {
            for (int j = i + 1; j < n; ++j) {
                double lji = lu[j * n + i];
                if (lji != 0.0) {
                    for (int d = 0; d < D; ++d) tmp[i * D + d] -= lji * tmp[j * D + d];
                }
            }
        }
        // Apply P^T: X[piv[i]] = Z[i]
        for (int i = 0; i < n; ++i) {
            int pi = piv[i];
            for (int d = 0; d < D; ++d) X[pi * D + d] = tmp[i * D + d];
        }
    }
};

void build_minco_lu(int M, double piece_dur, DenseLU& out_lu) {
    int n = 6 * M;
    std::vector<double> A(n * n, 0.0);
    A[0 * n + 0] = 1.0;
    A[1 * n + 1] = 1.0;
    A[2 * n + 2] = 2.0;
    double b[6];
    for (int i = 0; i < M - 1; ++i) {
        int r = 3 + 6 * i;
        int cl = 6 * i;
        int cr = 6 * (i + 1);
        poly_basis(piece_dur, 0, b);
        for (int k = 0; k < 6; ++k) A[(r + 0) * n + (cl + k)] = b[k];
        A[(r + 1) * n + (cr + 0)] = 1.0;

        poly_basis(piece_dur, 1, b);
        for (int k = 0; k < 6; ++k) A[(r + 2) * n + (cl + k)] = b[k];
        A[(r + 2) * n + (cr + 1)] = -1.0;

        poly_basis(piece_dur, 2, b);
        for (int k = 0; k < 6; ++k) A[(r + 3) * n + (cl + k)] = b[k];
        A[(r + 3) * n + (cr + 2)] = -2.0;

        poly_basis(piece_dur, 3, b);
        for (int k = 0; k < 6; ++k) A[(r + 4) * n + (cl + k)] = b[k];
        A[(r + 4) * n + (cr + 3)] = -6.0;

        poly_basis(piece_dur, 4, b);
        for (int k = 0; k < 6; ++k) A[(r + 5) * n + (cl + k)] = b[k];
        A[(r + 5) * n + (cr + 4)] = -24.0;
    }
    int r_end = 6 * M - 3;
    int c_last = 6 * (M - 1);
    for (int ord = 0; ord < 3; ++ord) {
        poly_basis(piece_dur, ord, b);
        for (int k = 0; k < 6; ++k) A[(r_end + ord) * n + (c_last + k)] = b[k];
    }
    out_lu.factorize(n, A);
}

// Compute exact jerk energy and optionally add (scale * dE/dc) to grad_c.
double minco_jerk_energy(int M, int D, double T, const double* coeffs, double grad_scale, double* grad_c) {
    double T2 = T * T;
    double T3 = T2 * T;
    double T4 = T3 * T;
    double T5 = T4 * T;
    double energy = 0.0;
    for (int i = 0; i < M; ++i) {
        const double* c3 = coeffs + (i * 6 + 3) * D;
        const double* c4 = coeffs + (i * 6 + 4) * D;
        const double* c5 = coeffs + (i * 6 + 5) * D;
        double c33 = 0.0, c34 = 0.0, c35 = 0.0, c44 = 0.0, c45 = 0.0, c55 = 0.0;
        for (int d = 0; d < D; ++d) {
            c33 += c3[d] * c3[d];
            c34 += c3[d] * c4[d];
            c35 += c3[d] * c5[d];
            c44 += c4[d] * c4[d];
            c45 += c4[d] * c5[d];
            c55 += c5[d] * c5[d];
        }
        energy += 36.0 * T * c33 + 144.0 * T2 * c34 + 240.0 * T3 * c35
                + 192.0 * T3 * c44 + 720.0 * T4 * c45 + 720.0 * T5 * c55;
        if (grad_c != nullptr && grad_scale != 0.0) {
            double* g3 = grad_c + (i * 6 + 3) * D;
            double* g4 = grad_c + (i * 6 + 4) * D;
            double* g5 = grad_c + (i * 6 + 5) * D;
            for (int d = 0; d < D; ++d) {
                g3[d] += grad_scale * (72.0 * T * c3[d] + 144.0 * T2 * c4[d] + 240.0 * T3 * c5[d]);
                g4[d] += grad_scale * (144.0 * T2 * c3[d] + 384.0 * T3 * c4[d] + 720.0 * T4 * c5[d]);
                g5[d] += grad_scale * (240.0 * T3 * c3[d] + 720.0 * T4 * c4[d] + 1440.0 * T5 * c5[d]);
            }
        }
    }
    return energy;
}

// Polyline projection for a single 2D point onto polyline[R, 2].
inline void project_point_polyline(
    double px, double py,
    const double* poly, int R,
    double& proj_x, double& proj_y,
    double& tan_x, double& tan_y,
    double& nrm_x, double& nrm_y,
    double& signed_lat
) {
    double best_d2 = std::numeric_limits<double>::infinity();
    proj_x = poly[0];
    proj_y = poly[1];
    tan_x = 1.0;
    tan_y = 0.0;
    for (int i = 0; i < R - 1; ++i) {
        double ax = poly[2 * i], ay = poly[2 * i + 1];
        double bx = poly[2 * (i + 1)], by = poly[2 * (i + 1) + 1];
        double vx = bx - ax, vy = by - ay;
        double len2 = vx * vx + vy * vy;
        double t = 0.0;
        if (len2 > 1e-12) {
            t = ((px - ax) * vx + (py - ay) * vy) / len2;
            if (t < 0.0) t = 0.0;
            else if (t > 1.0) t = 1.0;
        }
        double cx = ax + t * vx;
        double cy = ay + t * vy;
        double dx = px - cx, dy = py - cy;
        double d2 = dx * dx + dy * dy;
        if (d2 < best_d2) {
            best_d2 = d2;
            proj_x = cx;
            proj_y = cy;
            double len = std::sqrt(std::max(len2, 1e-12));
            tan_x = vx / len;
            tan_y = vy / len;
        }
    }
    nrm_x = -tan_y;
    nrm_y = tan_x;
    signed_lat = (px - proj_x) * nrm_x + (py - proj_y) * nrm_y;
}

// Safeguarded Newton-bisection solver for smooth Rockafellar-Uryasev CVaR (Envelope Theorem).
void solve_smooth_cvar(
    const double* r, const double* p, int K,
    double alpha, double beta,
    double& cvar_val, double& eta_star,
    double* d_cvar_dr
) {
    double target = 1.0 - alpha;
    double inv_tail = 1.0 / target;
    double p_sum = 0.0;
    for (int k = 0; k < K; ++k) p_sum += p[k];
    if (K == 0 || p_sum <= 1e-12) {
        cvar_val = 0.0;
        eta_star = 0.0;
        for (int k = 0; k < K; ++k) d_cvar_dr[k] = 0.0;
        return;
    }
    double eff_target = std::min(target, 0.999999 * p_sum);
    double r_min = r[0], r_max = r[0], r_mean = 0.0;
    for (int k = 0; k < K; ++k) {
        if (r[k] < r_min) r_min = r[k];
        if (r[k] > r_max) r_max = r[k];
        r_mean += p[k] * r[k];
    }
    double margin = 40.0 / std::max(beta, 1e-6);
    double lo = r_min - margin;
    double hi = r_max + margin;
    double eta = r_mean / p_sum;

    for (int it = 0; it < 85; ++it) {
        double g = -eff_target;
        double dg = 0.0;
        for (int k = 0; k < K; ++k) {
            double s = smooth_pos_deriv(r[k] - eta, beta);
            g += p[k] * s;
            dg -= beta * p[k] * s * (1.0 - s);
        }
        if (std::abs(g) < 1e-13) break;
        if (g > 0.0) lo = eta;
        else hi = eta;
        double cand = 0.5 * (lo + hi);
        if (dg < -1e-15) {
            double n_cand = eta - g / dg;
            if (n_cand > lo && n_cand < hi) cand = n_cand;
        }
        eta = cand;
    }

    eta_star = eta;
    double sum_phi = 0.0;
    for (int k = 0; k < K; ++k) {
        double u = r[k] - eta;
        sum_phi += p[k] * smooth_pos(u, beta);
        d_cvar_dr[k] = inv_tail * p[k] * smooth_pos_deriv(u, beta);
    }
    cvar_val = eta + inv_tail * sum_phi;
}

// Flat problem description passed across C ABI.
struct EdgeMeta {
    int parent_idx;   // -1 for root
    int is_internal;  // 0 or 1
    int is_leaf;      // 0 or 1
    int Mp;
    int Mt;
    int N;
    int z_offset;
    int num_vars;
    double duration_s;
    double path_scale_m;
    DenseLU path_lu;
    DenseLU time_lu;
    std::vector<double> rel_times;
    std::vector<double> quad_w;
    std::vector<int> scen_list;
};

struct DynEdgeScen {
    int M = 0;  // number of actor circles
    const double* centers = nullptr;  // [M * N * 2]
    const double* radii = nullptr;    // [M * N]
    const uint8_t* valid = nullptr;   // [M * N]
};

struct TreeProblemContext {
    int E = 0;
    int S = 0;
    int num_vars = 0;
    double wheelbase = 2.7;
    double veh_width = 1.9;
    double max_speed = 15.0;
    double min_accel = -5.0;
    double max_accel = 2.5;
    double max_steer = 0.55;
    double max_steer_rate = 0.5;
    double max_lat_accel = 3.0;
    double max_jerk = 4.0;
    double tangent_norm_eps = 1e-3;
    double target_speed = 4.0;

    // Weights
    double w_ref = 1.5;
    double w_progress = 2.0;
    double w_geom_smooth = 0.02;
    double w_time_smooth = 0.1;
    double w_comfort_accel = 0.4;
    double w_comfort_lat = 0.8;
    double w_comfort_jerk = 0.2;
    double w_comfort_sr = 1.5;
    double w_obstacle = 150.0;
    double w_lane = 120.0;
    double w_terminal = 2.0;
    double w_kinematic = 100.0;
    double w_monotonicity = 250.0;

    // Risk & clearances
    double cvar_alpha = 0.8;
    double lambda_risk = 1.0;
    double cvar_beta = 8.0;
    double w_feas = 0.6;
    double residual_mass = 0.0;
    double residual_speed_w = 0.25;
    double obs_clearance = 0.85;
    double dyn_obs_clearance = 1.0;
    double lane_clearance = 0.55;

    // ALM
    double alm_rho = 0.0;
    double alm_obs_scale = 1.0;
    const double* alm_kin_lambda = nullptr;  // flattened [sum(N_e) * 11]
    std::vector<int> alm_edge_offsets;       // sample offset per edge

    // Root head PVA
    double root_path_head[6];  // [3, 2]
    double root_time_head[3];  // [3, 1]

    // Ego covering circles
    int C = 3;
    const double* ego_circle_offsets = nullptr;
    double ego_circle_radius = 1.23;

    // Route & corridor
    const double* route_poly = nullptr;
    int R = 0;
    const double* corr_poly = nullptr;
    int K_corr = 0;
    double corr_hw_left = 3.5;
    double corr_hw_right = 3.5;

    // Static circles: [N_stat, 3] = (x, y, r)
    const double* static_circles = nullptr;
    int N_stat = 0;

    // Scenario probs & edge paths
    const double* scen_probs = nullptr;  // [S]
    std::vector<std::vector<int>> scen_edge_paths;

    // Edges & per-(edge, scen) dynamic obstacles
    std::vector<EdgeMeta> edges;
    std::vector<DynEdgeScen> dyn_table;  // indexed by e * S + s

    // Evaluate objective and exact gradient dJ/dZ.
    double eval_and_grad(const double* Z, double* grad_Z) const {
        const double eps2 = tangent_norm_eps * tangent_norm_eps;
        const double L = wheelbase;

        // Per-edge forward storage
        struct EdgeFwd {
            std::vector<double> path_c;  // [Mp*6*2]
            std::vector<double> time_c;  // [Mt*6]
            std::vector<double> s, s_dot, s_ddot, s_dddot;
            std::vector<double> pos, ps, pss, psss, p4;  // [N*2]
            std::vector<double> sq_norm, sigma, sigma3, cross12, cross13, dot12;
            std::vector<double> speed, curvature, steering, accel_lon, accel_lat, sr;
            std::vector<double> jerk_vec;  // [N*2]
            double geom_energy = 0.0;
            double time_energy = 0.0;
            double tail_p[2], tail_ps[2], tail_sig, tail_kap, tail_sd, tail_sdd;
            double gamma_end;
            std::vector<double> alpha;
        };
        std::vector<EdgeFwd> fwd(E);

        // 1) Top-down forward pass across all tree edges.
        for (int e = 0; e < E; ++e) {
            const EdgeMeta& em = edges[e];
            EdgeFwd& ef = fwd[e];
            const double* blk = Z + em.z_offset;
            const int i_q_end = 2 * (em.Mp - 1);
            const int i_pend = i_q_end;
            const int i_psend = i_q_end + 2;
            const int i_alpha = i_q_end + 4;
            const int i_gamma = i_alpha + em.Mt;
            const int i_kap = i_gamma + 1;
            const int i_sdd = i_gamma + 2;

            const double* p_end = blk + i_pend;
            const double* ps_end = blk + i_psend;
            ef.alpha.assign(blk + i_alpha, blk + i_alpha + em.Mt);
            ef.gamma_end = blk[i_gamma];
            double s_dot_end = softplus(ef.gamma_end);
            double sig_end = std::sqrt(ps_end[0] * ps_end[0] + ps_end[1] * ps_end[1] + eps2);
            double kap_end = em.is_internal ? blk[i_kap] : 0.0;
            double sdd_end = em.is_internal ? blk[i_sdd] : 0.0;
            double pss_end[2] = {
                em.is_internal ? (sig_end * kap_end * (-ps_end[1])) : 0.0,
                em.is_internal ? (sig_end * kap_end * (ps_end[0])) : 0.0
            };

            double path_head[6];
            double time_head[3];
            if (em.parent_idx < 0) {
                std::memcpy(path_head, root_path_head, 6 * sizeof(double));
                std::memcpy(time_head, root_time_head, 3 * sizeof(double));
            } else {
                const EdgeFwd& pf = fwd[em.parent_idx];
                double Sc = em.path_scale_m;
                double sig_p = pf.tail_sig;
                path_head[0] = pf.tail_p[0];
                path_head[1] = pf.tail_p[1];
                path_head[2] = (Sc / sig_p) * pf.tail_ps[0];
                path_head[3] = (Sc / sig_p) * pf.tail_ps[1];
                double c_pss = (Sc * Sc / sig_p) * pf.tail_kap;
                path_head[4] = c_pss * (-pf.tail_ps[1]);
                path_head[5] = c_pss * (pf.tail_ps[0]);
                time_head[0] = 0.0;
                time_head[1] = (sig_p / Sc) * pf.tail_sd;
                time_head[2] = (sig_p / Sc) * pf.tail_sdd;
            }

            // Assemble path RHS [6*Mp, 2]
            int np = 6 * em.Mp;
            std::vector<double> rhs_p(np * 2, 0.0);
            for (int r = 0; r < 3; ++r) {
                rhs_p[2 * r + 0] = path_head[2 * r + 0];
                rhs_p[2 * r + 1] = path_head[2 * r + 1];
            }
            for (int i = 0; i < em.Mp - 1; ++i) {
                int r = 3 + 6 * i;
                rhs_p[2 * r + 0] = blk[2 * i + 0];
                rhs_p[2 * r + 1] = blk[2 * i + 1];
                rhs_p[2 * (r + 1) + 0] = blk[2 * i + 0];
                rhs_p[2 * (r + 1) + 1] = blk[2 * i + 1];
            }
            rhs_p[2 * (np - 3) + 0] = p_end[0];
            rhs_p[2 * (np - 3) + 1] = p_end[1];
            rhs_p[2 * (np - 2) + 0] = ps_end[0];
            rhs_p[2 * (np - 2) + 1] = ps_end[1];
            rhs_p[2 * (np - 1) + 0] = pss_end[0];
            rhs_p[2 * (np - 1) + 1] = pss_end[1];

            ef.path_c.resize(np * 2);
            em.path_lu.solve(2, rhs_p.data(), ef.path_c.data());
            double path_piece_dur = 1.0 / em.Mp;
            ef.geom_energy = minco_jerk_energy(em.Mp, 2, path_piece_dur, ef.path_c.data(), 0.0, nullptr);

            // Compute MonotonicKnotMap forward for s_knots
            int nt = 6 * em.Mt;
            std::vector<double> rhs_t(nt, 0.0);
            rhs_t[0] = time_head[0];
            rhs_t[1] = time_head[1];
            rhs_t[2] = time_head[2];
            if (em.Mt > 1) {
                double max_a = ef.alpha[0];
                for (int i = 1; i < em.Mt; ++i) if (ef.alpha[i] > max_a) max_a = ef.alpha[i];
                std::vector<double> w(em.Mt);
                double sum_w = 0.0;
                for (int i = 0; i < em.Mt; ++i) {
                    w[i] = std::exp(ef.alpha[i] - max_a);
                    sum_w += w[i];
                }
                double min_step = 0.05;
                double slack = 1.0 - em.Mt * min_step;
                double cum = 0.0;
                for (int i = 0; i < em.Mt - 1; ++i) {
                    cum += min_step + slack * (w[i] / sum_w);
                    int r = 3 + 6 * i;
                    rhs_t[r] = cum;
                    rhs_t[r + 1] = cum;
                }
            }
            rhs_t[nt - 3] = 1.0;
            rhs_t[nt - 2] = s_dot_end;
            rhs_t[nt - 1] = sdd_end;

            ef.time_c.resize(nt);
            em.time_lu.solve(1, rhs_t.data(), ef.time_c.data());
            double time_piece_dur = em.duration_s / em.Mt;
            ef.time_energy = minco_jerk_energy(em.Mt, 1, time_piece_dur, ef.time_c.data(), 0.0, nullptr);

            // Evaluate s(t) and p(s(t)) at N sample times
            int N = em.N;
            ef.s.resize(N); ef.s_dot.resize(N); ef.s_ddot.resize(N); ef.s_dddot.resize(N);
            ef.pos.resize(2 * N); ef.ps.resize(2 * N); ef.pss.resize(2 * N);
            ef.psss.resize(2 * N); ef.p4.resize(2 * N);
            ef.sq_norm.resize(N); ef.sigma.resize(N); ef.sigma3.resize(N);
            ef.cross12.resize(N); ef.cross13.resize(N); ef.dot12.resize(N);
            ef.speed.resize(N); ef.curvature.resize(N); ef.steering.resize(N);
            ef.accel_lon.resize(N); ef.accel_lat.resize(N); ef.sr.resize(N);
            ef.jerk_vec.resize(2 * N);

            double b0[6], b1[6], b2[6], b3[6], b4[6];
            for (int k = 0; k < N; ++k) {
                double t_rel = em.rel_times[k];
                int tidx = static_cast<int>(std::floor(t_rel / time_piece_dur));
                if (tidx < 0) tidx = 0;
                if (tidx >= em.Mt) tidx = em.Mt - 1;
                double t_loc = t_rel - tidx * time_piece_dur;
                if (t_loc < 0.0) t_loc = 0.0;
                const double* tc = ef.time_c.data() + 6 * tidx;
                poly_basis(t_loc, 0, b0);
                poly_basis(t_loc, 1, b1);
                poly_basis(t_loc, 2, b2);
                poly_basis(t_loc, 3, b3);
                double sv = 0.0, sd = 0.0, sdd = 0.0, sddd = 0.0;
                for (int j = 0; j < 6; ++j) {
                    sv += b0[j] * tc[j];
                    sd += b1[j] * tc[j];
                    sdd += b2[j] * tc[j];
                    sddd += b3[j] * tc[j];
                }
                ef.s[k] = sv;
                ef.s_dot[k] = sd;
                ef.s_ddot[k] = sdd;
                ef.s_dddot[k] = sddd;

                double sc = std::max(0.0, std::min(1.0, sv));
                int pidx = static_cast<int>(std::floor(sc / path_piece_dur));
                if (pidx < 0) pidx = 0;
                if (pidx >= em.Mp) pidx = em.Mp - 1;
                double s_loc = sc - pidx * path_piece_dur;
                if (s_loc < 0.0) s_loc = 0.0;
                const double* pc = ef.path_c.data() + 12 * pidx;
                poly_basis(s_loc, 0, b0);
                poly_basis(s_loc, 1, b1);
                poly_basis(s_loc, 2, b2);
                poly_basis(s_loc, 3, b3);
                poly_basis(s_loc, 4, b4);

                double p0x = 0, p0y = 0, p1x = 0, p1y = 0, p2x = 0, p2y = 0, p3x = 0, p3y = 0, p4x = 0, p4y = 0;
                for (int j = 0; j < 6; ++j) {
                    double cx = pc[2 * j], cy = pc[2 * j + 1];
                    p0x += b0[j] * cx; p0y += b0[j] * cy;
                    p1x += b1[j] * cx; p1y += b1[j] * cy;
                    p2x += b2[j] * cx; p2y += b2[j] * cy;
                    p3x += b3[j] * cx; p3y += b3[j] * cy;
                    p4x += b4[j] * cx; p4y += b4[j] * cy;
                }
                ef.pos[2 * k] = p0x; ef.pos[2 * k + 1] = p0y;
                ef.ps[2 * k] = p1x; ef.ps[2 * k + 1] = p1y;
                ef.pss[2 * k] = p2x; ef.pss[2 * k + 1] = p2y;
                ef.psss[2 * k] = p3x; ef.psss[2 * k + 1] = p3y;
                ef.p4[2 * k] = p4x; ef.p4[2 * k + 1] = p4y;

                double sq = p1x * p1x + p1y * p1y + eps2;
                double sig = std::sqrt(sq);
                double sig3 = sig * sq;
                double cr12 = p1x * p2y - p1y * p2x;
                double cr13 = p1x * p3y - p1y * p3x;
                double dt12 = p1x * p2x + p1y * p2y;
                double kap = cr12 / sig3;
                double Lk = L * kap;
                double steer = std::atan(Lk);
                double sd2 = sd * sd;
                double sd3 = sd2 * sd;
                double alon = (dt12 / sig) * sd2 + sig * sdd;
                double alat = (cr12 / sig) * sd2;
                double jx = p3x * sd3 + 3.0 * p2x * sd * sdd + p1x * sddd;
                double jy = p3y * sd3 + 3.0 * p2y * sd * sdd + p1y * sddd;
                double ks = cr13 / sig3 - 3.0 * kap * (dt12 / sq);
                double srate = (L / (1.0 + Lk * Lk)) * ks * sd;

                ef.sq_norm[k] = sq;
                ef.sigma[k] = sig;
                ef.sigma3[k] = sig3;
                ef.cross12[k] = cr12;
                ef.cross13[k] = cr13;
                ef.dot12[k] = dt12;
                ef.speed[k] = sig * sd;
                ef.curvature[k] = kap;
                ef.steering[k] = steer;
                ef.accel_lon[k] = alon;
                ef.accel_lat[k] = alat;
                ef.jerk_vec[2 * k] = jx;
                ef.jerk_vec[2 * k + 1] = jy;
                ef.sr[k] = srate;
            }
            ef.tail_p[0] = p_end[0]; ef.tail_p[1] = p_end[1];
            ef.tail_ps[0] = ps_end[0]; ef.tail_ps[1] = ps_end[1];
            ef.tail_sig = sig_end;
            ef.tail_kap = kap_end;
            ef.tail_sd = s_dot_end;
            ef.tail_sdd = sdd_end;
        }

        // 2) Evaluate shared per-edge non-risk & base-risk terms + gradients.
        struct EdgeGrads {
            std::vector<double> nr_pos, nr_ps, nr_sdot, nr_v, nr_a, nr_ay, nr_jvec, nr_sr;
            std::vector<double> rk_pos, rk_ps, rk_v, rk_a, rk_ay, rk_jvec, rk_delta, rk_sr;
            double geom_w = 0.0;
            double time_w = 0.0;
        };
        std::vector<EdgeGrads> eg(E);
        std::vector<double> edge_nr_cost(E, 0.0);
        std::vector<double> edge_rk_cost(E, 0.0);
        std::vector<double> edge_probs(E, 0.0);

        for (int e = 0; e < E; ++e) {
            const EdgeMeta& em = edges[e];
            const EdgeFwd& ef = fwd[e];
            EdgeGrads& g = eg[e];
            int N = em.N;
            g.nr_pos.assign(2 * N, 0.0); g.nr_ps.assign(2 * N, 0.0);
            g.nr_sdot.assign(N, 0.0); g.nr_v.assign(N, 0.0);
            g.nr_a.assign(N, 0.0); g.nr_ay.assign(N, 0.0);
            g.nr_jvec.assign(2 * N, 0.0); g.nr_sr.assign(N, 0.0);

            g.rk_pos.assign(2 * N, 0.0); g.rk_ps.assign(2 * N, 0.0);
            g.rk_v.assign(N, 0.0); g.rk_a.assign(N, 0.0);
            g.rk_ay.assign(N, 0.0); g.rk_jvec.assign(2 * N, 0.0);
            g.rk_delta.assign(N, 0.0); g.rk_sr.assign(N, 0.0);

            double p_e = 0.0;
            for (int s_idx : em.scen_list) p_e += scen_probs[s_idx];
            edge_probs[e] = p_e;

            double nr_c = 0.0;
            double rk_c = 0.0;

            double geom_inv = 1.0 / std::max(em.path_scale_m * em.path_scale_m, 1.0);
            g.geom_w = w_geom_smooth * geom_inv;
            g.time_w = w_time_smooth;
            nr_c += g.geom_w * ef.geom_energy + g.time_w * ef.time_energy;

            double min_tan = 0.25 * em.path_scale_m;
            double a_min_b = 0.90 * min_accel;
            double a_max_b = 0.90 * max_accel;
            double d_b = 0.92 * max_steer;
            double ay_b = 0.92 * max_lat_accel;
            double sr_b = 0.78 * max_steer_rate;
            double j_b = 0.75 * max_jerk;
            double half_w = 0.5 * veh_width + lane_clearance;
            double max_left = corr_hw_left - half_w;
            double max_right = corr_hw_right - half_w;

            for (int k = 0; k < N; ++k) {
                double qw = em.quad_w[k];
                double px = ef.pos[2 * k], py = ef.pos[2 * k + 1];
                double psx = ef.ps[2 * k], psy = ef.ps[2 * k + 1];
                double sig = ef.sigma[k], sig3 = ef.sigma3[k];
                double thx = psx / sig, thy = psy / sig;

                // J_ref
                if (w_ref > 0.0 && R >= 2) {
                    double prx, pry, tx, ty, nx, ny, slat;
                    project_point_polyline(px, py, route_poly, R, prx, pry, tx, ty, nx, ny, slat);
                    double dx = px - prx, dy = py - pry;
                    nr_c += w_ref * qw * (dx * dx + dy * dy);
                    g.nr_pos[2 * k] += 2.0 * w_ref * qw * dx;
                    g.nr_pos[2 * k + 1] += 2.0 * w_ref * qw * dy;
                }
                // J_progress
                double verr = ef.speed[k] - target_speed;
                nr_c += w_progress * qw * verr * verr;
                g.nr_v[k] += 2.0 * w_progress * qw * verr;

                // J_comfort
                nr_c += w_comfort_accel * qw * ef.accel_lon[k] * ef.accel_lon[k];
                g.nr_a[k] += 2.0 * w_comfort_accel * qw * ef.accel_lon[k];

                nr_c += w_comfort_lat * qw * ef.accel_lat[k] * ef.accel_lat[k];
                g.nr_ay[k] += 2.0 * w_comfort_lat * qw * ef.accel_lat[k];

                double jx = ef.jerk_vec[2 * k], jy = ef.jerk_vec[2 * k + 1];
                nr_c += w_comfort_jerk * qw * (jx * jx + jy * jy);
                g.nr_jvec[2 * k] += 2.0 * w_comfort_jerk * qw * jx;
                g.nr_jvec[2 * k + 1] += 2.0 * w_comfort_jerk * qw * jy;

                nr_c += w_comfort_sr * qw * ef.sr[k] * ef.sr[k];
                g.nr_sr[k] += 2.0 * w_comfort_sr * qw * ef.sr[k];

                // J_monotonicity
                double pm, dpm, pt, dpt;
                smooth_hinge_and_grad(-ef.s_dot[k], pm, dpm);
                smooth_hinge_and_grad(min_tan - sig, pt, dpt);
                nr_c += w_monotonicity * qw * (pm + pt);
                g.nr_sdot[k] -= w_monotonicity * qw * dpm;
                if (dpt > 0.0) {
                    double fac = -w_monotonicity * qw * dpt / sig;
                    g.nr_ps[2 * k] += fac * psx;
                    g.nr_ps[2 * k + 1] += fac * psy;
                }

                // Static obstacles
                if (w_obstacle > 0.0 && N_stat > 0) {
                    for (int ci = 0; ci < C; ++ci) {
                        double doff = ego_circle_offsets[ci];
                        double cex = px + doff * thx;
                        double cey = py + doff * thy;
                        double gcex = 0.0, gcey = 0.0;
                        for (int oi = 0; oi < N_stat; ++oi) {
                            double ox = static_circles[3 * oi + 0];
                            double oy = static_circles[3 * oi + 1];
                            double orad = static_circles[3 * oi + 2];
                            double dx = cex - ox, dy = cey - oy;
                            double dist = std::sqrt(dx * dx + dy * dy + 1e-10);
                            double sr_obs = ego_circle_radius + orad + obs_clearance;
                            double pen, dpen;
                            smooth_hinge_and_grad(sr_obs - dist, pen, dpen);
                            if (pen > 0.0) {
                                rk_c += w_obstacle * qw * pen;
                                double sc = -(w_obstacle * qw * dpen) / dist;
                                gcex += sc * dx;
                                gcey += sc * dy;
                            }
                        }
                        if (gcex != 0.0 || gcey != 0.0) {
                            g.rk_pos[2 * k] += gcex;
                            g.rk_pos[2 * k + 1] += gcey;
                            double gdot = gcex * psx + gcey * psy;
                            g.rk_ps[2 * k] += doff * (gcex / sig - (gdot / sig3) * psx);
                            g.rk_ps[2 * k + 1] += doff * (gcey / sig - (gdot / sig3) * psy);
                        }
                    }
                }

                // Lane corridor
                if (w_lane > 0.0 && K_corr >= 2) {
                    for (int ci = 0; ci < C; ++ci) {
                        double doff = ego_circle_offsets[ci];
                        double cex = px + doff * thx;
                        double cey = py + doff * thy;
                        double prx, pry, tx, ty, nx, ny, slat;
                        project_point_polyline(cex, cey, corr_poly, K_corr, prx, pry, tx, ty, nx, ny, slat);
                        double pl, dpl, pr, dpr;
                        smooth_hinge_and_grad(slat - max_left, pl, dpl);
                        smooth_hinge_and_grad(-slat - max_right, pr, dpr);
                        if (pl > 0.0 || pr > 0.0) {
                            rk_c += w_lane * qw * (pl + pr);
                            double glat = w_lane * qw * (dpl - dpr);
                            double gpx = glat * nx, gpy = glat * ny;
                            g.rk_pos[2 * k] += gpx;
                            g.rk_pos[2 * k + 1] += gpy;
                            double gdot = gpx * psx + gpy * psy;
                            g.rk_ps[2 * k] += doff * (gpx / sig - (gdot / sig3) * psx);
                            g.rk_ps[2 * k + 1] += doff * (gpy / sig - (gdot / sig3) * psy);
                        }
                    }
                }

                // Kinematic bounds
                if (w_kinematic > 0.0) {
                    double p1, dp1, p2, dp2;
                    smooth_hinge_and_grad(-ef.speed[k], p1, dp1);
                    smooth_hinge_and_grad(ef.speed[k] - max_speed, p2, dp2);
                    rk_c += w_kinematic * qw * (p1 + p2);
                    g.rk_v[k] += w_kinematic * qw * (-dp1 + dp2);

                    smooth_hinge_and_grad(a_min_b - ef.accel_lon[k], p1, dp1);
                    smooth_hinge_and_grad(ef.accel_lon[k] - a_max_b, p2, dp2);
                    rk_c += w_kinematic * qw * (p1 + p2);
                    g.rk_a[k] += w_kinematic * qw * (-dp1 + dp2);

                    smooth_hinge_and_grad(-ef.steering[k] - d_b, p1, dp1);
                    smooth_hinge_and_grad(ef.steering[k] - d_b, p2, dp2);
                    rk_c += w_kinematic * qw * (p1 + p2);
                    g.rk_delta[k] += w_kinematic * qw * (-dp1 + dp2);

                    smooth_hinge_and_grad(-ef.accel_lat[k] - ay_b, p1, dp1);
                    smooth_hinge_and_grad(ef.accel_lat[k] - ay_b, p2, dp2);
                    rk_c += w_kinematic * qw * (p1 + p2);
                    g.rk_ay[k] += w_kinematic * qw * (-dp1 + dp2);

                    smooth_hinge_and_grad(-ef.sr[k] - sr_b, p1, dp1);
                    smooth_hinge_and_grad(ef.sr[k] - sr_b, p2, dp2);
                    rk_c += w_kinematic * qw * (p1 + p2);
                    g.rk_sr[k] += w_kinematic * qw * (-dp1 + dp2);

                    double jnorm = std::sqrt(jx * jx + jy * jy + 1e-8);
                    smooth_hinge_and_grad(jnorm - j_b, p1, dp1);
                    if (p1 > 0.0) {
                        rk_c += w_kinematic * qw * p1;
                        double fac = (w_kinematic * qw * dp1) / jnorm;
                        g.rk_jvec[2 * k] += fac * jx;
                        g.rk_jvec[2 * k + 1] += fac * jy;
                    }
                }
            }

            // Leaf terminal cost
            if (em.is_leaf && w_terminal > 0.0 && R >= 2) {
                int k = N - 1;
                double px = ef.pos[2 * k], py = ef.pos[2 * k + 1];
                double psx = ef.ps[2 * k], psy = ef.ps[2 * k + 1];
                double sig = ef.sigma[k];
                double prx, pry, tx, ty, nx, ny, slat;
                project_point_polyline(px, py, route_poly, R, prx, pry, tx, ty, nx, ny, slat);
                double dpx = px - prx, dpy = py - pry;
                nr_c += w_terminal * (dpx * dpx + dpy * dpy);
                g.nr_pos[2 * k] += 2.0 * w_terminal * dpx;
                g.nr_pos[2 * k + 1] += 2.0 * w_terminal * dpy;

                double dot_align = (psx * tx + psy * ty) / sig;
                nr_c += w_terminal * (1.0 - dot_align);
                double r_dot_ps = tx * psx + ty * psy;
                double sig3 = sig * sig * sig;
                g.nr_ps[2 * k] -= w_terminal * (tx / sig - (r_dot_ps / sig3) * psx);
                g.nr_ps[2 * k + 1] -= w_terminal * (ty / sig - (r_dot_ps / sig3) * psy);
            }

            edge_nr_cost[e] = nr_c;
            edge_rk_cost[e] = rk_c;
        }

        // 3) Scenario-specific dynamic obstacle risks & gradients.
        const double w_obs_eff = w_obstacle * alm_obs_scale;
        std::vector<double> dyn_cost(E * S, 0.0);
        std::vector<std::vector<double>> dyn_gpos(E * S);
        std::vector<std::vector<double>> dyn_gps(E * S);
        std::vector<double> scen_risk(S, 0.0);
        double expected_cost = 0.0;

        for (int e = 0; e < E; ++e) {
            expected_cost += edge_probs[e] * (edge_nr_cost[e] + edge_rk_cost[e]);
        }

        for (int s = 0; s < S; ++s) {
            double s_rk = 0.0;
            for (int e : scen_edge_paths[s]) {
                const EdgeMeta& em = edges[e];
                const EdgeFwd& ef = fwd[e];
                const DynEdgeScen& ds = dyn_table[e * S + s];
                double d_c = 0.0;
                if (w_obs_eff > 0.0 && ds.M > 0) {
                    int N = em.N;
                    std::vector<double> gp(2 * N, 0.0);
                    std::vector<double> gps(2 * N, 0.0);
                    for (int k = 0; k < N; ++k) {
                        double qw = em.quad_w[k];
                        double px = ef.pos[2 * k], py = ef.pos[2 * k + 1];
                        double psx = ef.ps[2 * k], psy = ef.ps[2 * k + 1];
                        double sig = ef.sigma[k], sig3 = ef.sigma3[k];
                        double thx = psx / sig, thy = psy / sig;
                        double sum_gx = 0.0, sum_gy = 0.0;
                        double w_gx = 0.0, w_gy = 0.0;
                        for (int ci = 0; ci < C; ++ci) {
                            double doff = ego_circle_offsets[ci];
                            double cex = px + doff * thx;
                            double cey = py + doff * thy;
                            double gcex = 0.0, gcey = 0.0;
                            for (int m = 0; m < ds.M; ++m) {
                                int idx = m * N + k;
                                if (!ds.valid[idx]) continue;
                                double ox = ds.centers[2 * idx + 0];
                                double oy = ds.centers[2 * idx + 1];
                                double orad = ds.radii[idx];
                                double dx = cex - ox, dy = cey - oy;
                                double dist = std::sqrt(dx * dx + dy * dy + 1e-10);
                                double sr_obs = ego_circle_radius + orad + dyn_obs_clearance;
                                double pen, dpen;
                                smooth_hinge_and_grad(sr_obs - dist, pen, dpen);
                                if (pen > 0.0) {
                                    d_c += w_obs_eff * qw * pen;
                                    double sc = -(w_obs_eff * qw * dpen) / dist;
                                    gcex += sc * dx;
                                    gcey += sc * dy;
                                }
                            }
                            sum_gx += gcex;
                            sum_gy += gcey;
                            w_gx += doff * gcex;
                            w_gy += doff * gcey;
                        }
                        if (sum_gx != 0.0 || sum_gy != 0.0) {
                            gp[2 * k] = sum_gx;
                            gp[2 * k + 1] = sum_gy;
                            double wg_dot = w_gx * psx + w_gy * psy;
                            gps[2 * k] = w_gx / sig - (wg_dot / sig3) * psx;
                            gps[2 * k + 1] = w_gy / sig - (wg_dot / sig3) * psy;
                        }
                    }
                    dyn_gpos[e * S + s] = std::move(gp);
                    dyn_gps[e * S + s] = std::move(gps);
                }
                dyn_cost[e * S + s] = d_c;
                expected_cost += scen_probs[s] * d_c;
                s_rk += edge_rk_cost[e] + d_c;
            }
            scen_risk[s] = s_rk;
        }

        // 4) Residual mass risk on root edge (index 0)
        double r_res_unit = 0.0;
        {
            const EdgeMeta& rm = edges[0];
            const EdgeFwd& rf = fwd[0];
            for (int k = 0; k < rm.N; ++k) {
                r_res_unit += residual_speed_w * rm.quad_w[k] * rf.speed[k] * rf.speed[k];
            }
        }
        double residual_risk_direct = residual_mass * r_res_unit;

        // 5) Envelope-Theorem smooth CVaR
        int K_cvar = (residual_mass > 0.0) ? (S + 1) : S;
        std::vector<double> cvar_r(K_cvar), cvar_p(K_cvar), d_cvar_dr(K_cvar);
        for (int s = 0; s < S; ++s) {
            cvar_r[s] = scen_risk[s];
            cvar_p[s] = scen_probs[s];
        }
        if (residual_mass > 0.0) {
            cvar_r[S] = r_res_unit;
            cvar_p[S] = residual_mass;
        }
        double cvar_val = 0.0, eta_star = 0.0;
        solve_smooth_cvar(cvar_r.data(), cvar_p.data(), K_cvar, cvar_alpha, cvar_beta, cvar_val, eta_star, d_cvar_dr.data());

        std::vector<double> dJ_dRs(S);
        for (int s = 0; s < S; ++s) dJ_dRs[s] = lambda_risk * d_cvar_dr[s];
        double dJ_dR_res = residual_mass + ((residual_mass > 0.0) ? (lambda_risk * d_cvar_dr[S]) : 0.0);

        double feas_barrier = 0.0;
        for (int s = 0; s < S; ++s) feas_barrier += w_feas * scen_risk[s];

        // 6) Optional ALM kinematic cost & bottom-up pullback across edges.
        double alm_total = 0.0;
        std::memset(grad_Z, 0, static_cast<size_t>(num_vars) * sizeof(double));

        struct ChildTailAcc {
            double p[2] = {0.0, 0.0};
            double ps[2] = {0.0, 0.0};
            double kappa = 0.0;
            double sdot = 0.0;
            double sddot = 0.0;
        };
        std::vector<ChildTailAcc> child_acc(E);

        // Reverse BFS order guarantees children are processed before parents!
        for (int e = E - 1; e >= 0; --e) {
            const EdgeMeta& em = edges[e];
            const EdgeFwd& ef = fwd[e];
            const EdgeGrads& g = eg[e];
            int N = em.N;

            double p_e = edge_probs[e];
            double cvar_w_e = 0.0;
            for (int s_idx : em.scen_list) cvar_w_e += dJ_dRs[s_idx];
            double feas_w_e = w_feas * static_cast<double>(em.scen_list.size());
            double total_rk_w = p_e + cvar_w_e + feas_w_e;

            std::vector<double> g_p0(2 * N, 0.0), g_p1(2 * N, 0.0), g_p2(2 * N, 0.0), g_p3(2 * N, 0.0);
            std::vector<double> g_s(N, 0.0), g_s1(N, 0.0), g_s2(N, 0.0), g_s3(N, 0.0);

            double alm_a_min = 0.95 * min_accel;
            double alm_a_max = 0.95 * max_accel;
            double alm_d_b = 0.95 * max_steer;
            double alm_ay_b = 0.95 * max_lat_accel;
            double alm_sr_b = 0.80 * max_steer_rate;
            double alm_j_b = 0.72 * max_jerk;
            double alm_j_fd_b = 0.88 * max_jerk;

            // Precompute discrete longitudinal FD jerk ALM gradients on this edge (cols 11..12).
            std::vector<double> alm_fd_ga(N, 0.0);
            if (alm_rho > 0.0 && alm_kin_lambda != nullptr && N >= 2) {
                for (int k = 0; k < N - 1; ++k) {
                    const double* lam = alm_kin_lambda + (alm_edge_offsets[e] + k) * 13;
                    double dt = std::max(em.rel_times[k + 1] - em.rel_times[k], 1e-6);
                    double fd_j = (ef.accel_lon[k + 1] - ef.accel_lon[k]) / dt;
                    double sh11 = (fd_j - alm_j_fd_b) + lam[11] / alm_rho;
                    double sh12 = (-fd_j - alm_j_fd_b) + lam[12] / alm_rho;
                    double p11 = (sh11 > 0.0) ? sh11 : 0.0;
                    double p12 = (sh12 > 0.0) ? sh12 : 0.0;
                    if (p11 > 0.0 || p12 > 0.0) {
                        alm_total += 0.5 * alm_rho * dt * (p11 * p11 + p12 * p12);
                        double da_pair = alm_rho * (p11 - p12);
                        alm_fd_ga[k + 1] += da_pair;
                        alm_fd_ga[k] -= da_pair;
                    }
                }
            }

            for (int k = 0; k < N; ++k) {
                double gp0x = p_e * g.nr_pos[2 * k] + total_rk_w * g.rk_pos[2 * k];
                double gp0y = p_e * g.nr_pos[2 * k + 1] + total_rk_w * g.rk_pos[2 * k + 1];
                double gp1x = p_e * g.nr_ps[2 * k] + total_rk_w * g.rk_ps[2 * k];
                double gp1y = p_e * g.nr_ps[2 * k + 1] + total_rk_w * g.rk_ps[2 * k + 1];
                double gs1_k = p_e * g.nr_sdot[k];
                double gv = p_e * g.nr_v[k] + total_rk_w * g.rk_v[k];
                double ga = p_e * g.nr_a[k] + total_rk_w * g.rk_a[k] + alm_fd_ga[k];
                double gay = p_e * g.nr_ay[k] + total_rk_w * g.rk_ay[k];
                double gjx = p_e * g.nr_jvec[2 * k] + total_rk_w * g.rk_jvec[2 * k];
                double gjy = p_e * g.nr_jvec[2 * k + 1] + total_rk_w * g.rk_jvec[2 * k + 1];
                double gdelta = total_rk_w * g.rk_delta[k];
                double gsr = p_e * g.nr_sr[k] + total_rk_w * g.rk_sr[k];

                // Dynamic obstacle gradients
                for (int s_idx : em.scen_list) {
                    const auto& dgp = dyn_gpos[e * S + s_idx];
                    if (!dgp.empty()) {
                        double w_dyn = scen_probs[s_idx] + dJ_dRs[s_idx] + w_feas;
                        gp0x += w_dyn * dgp[2 * k];
                        gp0y += w_dyn * dgp[2 * k + 1];
                        const auto& dgps = dyn_gps[e * S + s_idx];
                        gp1x += w_dyn * dgps[2 * k];
                        gp1y += w_dyn * dgps[2 * k + 1];
                    }
                }

                // Residual speed risk gradient on root edge
                if (e == 0 && dJ_dR_res > 0.0) {
                    gv += dJ_dR_res * (2.0 * residual_speed_w * em.quad_w[k] * ef.speed[k]);
                }

                // Optional ALM kinematic constraints (cols 0..10)
                if (alm_rho > 0.0 && alm_kin_lambda != nullptr) {
                    const double* lam = alm_kin_lambda + (alm_edge_offsets[e] + k) * 13;
                    double qw = em.quad_w[k];
                    double jx = ef.jerk_vec[2 * k], jy = ef.jerk_vec[2 * k + 1];
                    double jn = std::sqrt(jx * jx + jy * jy + 1e-8);
                    double gv_arr[11] = {
                        -ef.speed[k],
                        ef.speed[k] - max_speed,
                        alm_a_min - ef.accel_lon[k],
                        ef.accel_lon[k] - alm_a_max,
                        -ef.steering[k] - alm_d_b,
                        ef.steering[k] - alm_d_b,
                        -ef.accel_lat[k] - alm_ay_b,
                        ef.accel_lat[k] - alm_ay_b,
                        -ef.sr[k] - alm_sr_b,
                        ef.sr[k] - alm_sr_b,
                        jn - alm_j_b
                    };
                    double dg[11];
                    for (int j = 0; j < 11; ++j) {
                        double sh = gv_arr[j] + lam[j] / alm_rho;
                        if (sh > 0.0) {
                            alm_total += 0.5 * alm_rho * qw * sh * sh;
                            dg[j] = alm_rho * qw * sh;
                        } else {
                            dg[j] = 0.0;
                        }
                    }
                    gv += -dg[0] + dg[1];
                    ga += -dg[2] + dg[3];
                    gdelta += -dg[4] + dg[5];
                    gay += -dg[6] + dg[7];
                    gsr += -dg[8] + dg[9];
                    if (dg[10] > 0.0) {
                        gjx += (dg[10] / jn) * jx;
                        gjy += (dg[10] / jn) * jy;
                    }
                }

                // Chain rule from physical kinematics to (p0, p1, p2, p3) & (s, s1, s2, s3)
                double p1x = ef.ps[2 * k], p1y = ef.ps[2 * k + 1];
                double p2x = ef.pss[2 * k], p2y = ef.pss[2 * k + 1];
                double p3x = ef.psss[2 * k], p3y = ef.psss[2 * k + 1];
                double sd = ef.s_dot[k], sdd = ef.s_ddot[k], sddd = ef.s_dddot[k];
                double sq = ef.sq_norm[k], sig = ef.sigma[k], sig3 = ef.sigma3[k];
                double cr12 = ef.cross12[k], cr13 = ef.cross13[k], dt12 = ef.dot12[k];
                double kap = ef.curvature[k];
                double Lk = L * kap;
                double denomL = 1.0 + Lk * Lk;
                double ks = cr13 / sig3 - 3.0 * kap * (dt12 / sq);

                double g_sigma = 0.0, g_sq = 0.0, g_cr12 = 0.0, g_cr13 = 0.0, g_dt12 = 0.0;
                double g_kap = 0.0, g_ks = 0.0;
                double gp2x = 0.0, gp2y = 0.0, gp3x = 0.0, gp3y = 0.0;
                double gs2_k = 0.0, gs3_k = 0.0;

                if (gsr != 0.0) {
                    double fac = L / denomL;
                    g_ks += gsr * fac * sd;
                    gs1_k += gsr * fac * ks;
                    g_kap += gsr * (-2.0 * L * L * L * kap / (denomL * denomL)) * ks * sd;
                }
                if (gdelta != 0.0) {
                    g_kap += gdelta * (L / denomL);
                }
                if (gjx != 0.0 || gjy != 0.0) {
                    double sd2 = sd * sd, sd3 = sd2 * sd;
                    gp3x += gjx * sd3; gp3y += gjy * sd3;
                    gp2x += gjx * (3.0 * sd * sdd); gp2y += gjy * (3.0 * sd * sdd);
                    gp1x += gjx * sddd; gp1y += gjy * sddd;
                    gs1_k += gjx * (3.0 * p3x * sd2 + 3.0 * p2x * sdd) + gjy * (3.0 * p3y * sd2 + 3.0 * p2y * sdd);
                    gs2_k += gjx * (3.0 * p2x * sd) + gjy * (3.0 * p2y * sd);
                    gs3_k += gjx * p1x + gjy * p1y;
                }
                if (gay != 0.0) {
                    double sd2 = sd * sd;
                    g_cr12 += gay * sd2 / sig;
                    g_sigma -= gay * cr12 * sd2 / sq;
                    gs1_k += gay * 2.0 * (cr12 / sig) * sd;
                }
                if (ga != 0.0) {
                    double sd2 = sd * sd;
                    g_dt12 += ga * sd2 / sig;
                    g_sigma += ga * (sdd - (dt12 / sq) * sd2);
                    gs1_k += ga * 2.0 * (dt12 / sig) * sd;
                    gs2_k += ga * sig;
                }
                if (gv != 0.0) {
                    g_sigma += gv * sd;
                    gs1_k += gv * sig;
                }

                g_cr13 += g_ks / sig3;
                g_sigma += g_ks * (-3.0 * cr13 / (sq * sq));
                g_kap += g_ks * (-3.0 * dt12 / sq);
                g_dt12 += g_ks * (-3.0 * kap / sq);
                g_sq += g_ks * (3.0 * kap * dt12 / (sq * sq));

                g_cr12 += g_kap / sig3;
                g_sigma += g_kap * (-3.0 * cr12 / (sq * sq));

                gp1x += g_cr13 * p3y; gp1y -= g_cr13 * p3x;
                gp3x -= g_cr13 * p1y; gp3y += g_cr13 * p1x;

                gp1x += g_cr12 * p2y; gp1y -= g_cr12 * p2x;
                gp2x -= g_cr12 * p1y; gp2y += g_cr12 * p1x;

                gp1x += g_dt12 * p2x; gp1y += g_dt12 * p2y;
                gp2x += g_dt12 * p1x; gp2y += g_dt12 * p1y;

                g_sq += g_sigma / (2.0 * sig);
                gp1x += 2.0 * g_sq * p1x;
                gp1y += 2.0 * g_sq * p1y;

                g_p0[2 * k] = gp0x; g_p0[2 * k + 1] = gp0y;
                g_p1[2 * k] = gp1x; g_p1[2 * k + 1] = gp1y;
                g_p2[2 * k] = gp2x; g_p2[2 * k + 1] = gp2y;
                g_p3[2 * k] = gp3x; g_p3[2 * k + 1] = gp3y;

                double sv = ef.s[k];
                if (sv > 0.0 && sv < 1.0) {
                    g_s[k] = gp0x * p1x + gp0y * p1y
                           + gp1x * p2x + gp1y * p2y
                           + gp2x * p3x + gp2y * p3y
                           + gp3x * ef.p4[2 * k] + gp3y * ef.p4[2 * k + 1];
                }
                g_s1[k] = gs1_k;
                g_s2[k] = gs2_k;
                g_s3[k] = gs3_k;
            }

            // Pullback eval grads into polynomial coefficients g_path_c [6*Mp, 2] & g_time_c [6*Mt, 1]
            int np = 6 * em.Mp;
            int nt = 6 * em.Mt;
            std::vector<double> g_path_c(np * 2, 0.0);
            std::vector<double> g_time_c(nt, 0.0);
            double path_piece_dur = 1.0 / em.Mp;
            double time_piece_dur = em.duration_s / em.Mt;

            double b0[6], b1[6], b2[6], b3[6];
            for (int k = 0; k < N; ++k) {
                double sc = std::max(0.0, std::min(1.0, ef.s[k]));
                int pidx = static_cast<int>(std::floor(sc / path_piece_dur));
                if (pidx < 0) pidx = 0;
                if (pidx >= em.Mp) pidx = em.Mp - 1;
                double s_loc = std::max(0.0, sc - pidx * path_piece_dur);
                poly_basis(s_loc, 0, b0);
                poly_basis(s_loc, 1, b1);
                poly_basis(s_loc, 2, b2);
                poly_basis(s_loc, 3, b3);
                double* gpc = g_path_c.data() + 12 * pidx;
                for (int j = 0; j < 6; ++j) {
                    gpc[2 * j + 0] += b0[j] * g_p0[2 * k] + b1[j] * g_p1[2 * k] + b2[j] * g_p2[2 * k] + b3[j] * g_p3[2 * k];
                    gpc[2 * j + 1] += b0[j] * g_p0[2 * k + 1] + b1[j] * g_p1[2 * k + 1] + b2[j] * g_p2[2 * k + 1] + b3[j] * g_p3[2 * k + 1];
                }

                double t_rel = em.rel_times[k];
                int tidx = static_cast<int>(std::floor(t_rel / time_piece_dur));
                if (tidx < 0) tidx = 0;
                if (tidx >= em.Mt) tidx = em.Mt - 1;
                double t_loc = std::max(0.0, t_rel - tidx * time_piece_dur);
                poly_basis(t_loc, 0, b0);
                poly_basis(t_loc, 1, b1);
                poly_basis(t_loc, 2, b2);
                poly_basis(t_loc, 3, b3);
                double* gtc = g_time_c.data() + 6 * tidx;
                for (int j = 0; j < 6; ++j) {
                    gtc[j] += b0[j] * g_s[k] + b1[j] * g_s1[k] + b2[j] * g_s2[k] + b3[j] * g_s3[k];
                }
            }

            minco_jerk_energy(em.Mp, 2, path_piece_dur, ef.path_c.data(), p_e * g.geom_w, g_path_c.data());
            minco_jerk_energy(em.Mt, 1, time_piece_dur, ef.time_c.data(), p_e * g.time_w, g_time_c.data());

            // Solve transposed MINCO adjoint: A^T * G_b = g_c
            std::vector<double> g_path_b(np * 2);
            std::vector<double> g_time_b(nt);
            em.path_lu.solve_transpose(2, g_path_c.data(), g_path_b.data());
            em.time_lu.solve_transpose(1, g_time_c.data(), g_time_b.data());

            // Assemble edge gradient block
            double* blk_g = grad_Z + em.z_offset;
            const int i_q_end = 2 * (em.Mp - 1);
            const int i_pend = i_q_end;
            const int i_psend = i_q_end + 2;
            const int i_alpha = i_q_end + 4;
            const int i_gamma = i_alpha + em.Mt;
            const int i_kap = i_gamma + 1;
            const int i_sdd = i_gamma + 2;

            for (int i = 0; i < em.Mp - 1; ++i) {
                int r = 3 + 6 * i;
                blk_g[2 * i + 0] = g_path_b[2 * r + 0] + g_path_b[2 * (r + 1) + 0];
                blk_g[2 * i + 1] = g_path_b[2 * r + 1] + g_path_b[2 * (r + 1) + 1];
            }

            double g_pend[2] = {g_path_b[2 * (np - 3)], g_path_b[2 * (np - 3) + 1]};
            double g_psend[2] = {g_path_b[2 * (np - 2)], g_path_b[2 * (np - 2) + 1]};
            double g_pssend[2] = {g_path_b[2 * (np - 1)], g_path_b[2 * (np - 1) + 1]};
            double g_sdot_end = g_time_b[nt - 2];
            double g_sddot_end = g_time_b[nt - 1];
            double g_kappa_end = 0.0;

            if (em.is_internal) {
                double psx = ef.tail_ps[0], psy = ef.tail_ps[1];
                double sig_e = ef.tail_sig, kap_e = ef.tail_kap;
                double dot_perp = g_pssend[0] * (-psy) + g_pssend[1] * psx;
                g_kappa_end += sig_e * dot_perp;
                g_psend[0] += (kap_e * dot_perp / sig_e) * psx + sig_e * kap_e * g_pssend[1];
                g_psend[1] += (kap_e * dot_perp / sig_e) * psy - sig_e * kap_e * g_pssend[0];
            }

            // Add incoming gradients from children of this internal edge
            const ChildTailAcc& ca = child_acc[e];
            g_pend[0] += ca.p[0]; g_pend[1] += ca.p[1];
            g_psend[0] += ca.ps[0]; g_psend[1] += ca.ps[1];
            g_kappa_end += ca.kappa;
            g_sdot_end += ca.sdot;
            g_sddot_end += ca.sddot;

            blk_g[i_pend] = g_pend[0];
            blk_g[i_pend + 1] = g_pend[1];
            blk_g[i_psend] = g_psend[0];
            blk_g[i_psend + 1] = g_psend[1];

            // MonotonicKnotMap pullback for alpha
            if (em.Mt > 1) {
                std::vector<double> g_knots(em.Mt - 1);
                for (int i = 0; i < em.Mt - 1; ++i) {
                    int r = 3 + 6 * i;
                    g_knots[i] = g_time_b[r] + g_time_b[r + 1];
                }
                std::vector<double> g_deltas(em.Mt, 0.0);
                double running = 0.0;
                for (int i = em.Mt - 2; i >= 0; --i) {
                    running += g_knots[i];
                    g_deltas[i] = running;
                }
                double max_a = ef.alpha[0];
                for (int i = 1; i < em.Mt; ++i) if (ef.alpha[i] > max_a) max_a = ef.alpha[i];
                std::vector<double> w(em.Mt);
                double sum_w = 0.0;
                for (int i = 0; i < em.Mt; ++i) {
                    w[i] = std::exp(ef.alpha[i] - max_a);
                    sum_w += w[i];
                }
                double slack = 1.0 - em.Mt * 0.05;
                double dot_wg = 0.0;
                for (int i = 0; i < em.Mt; ++i) {
                    w[i] /= sum_w;
                    dot_wg += w[i] * (slack * g_deltas[i]);
                }
                for (int i = 0; i < em.Mt; ++i) {
                    blk_g[i_alpha + i] = w[i] * (slack * g_deltas[i] - dot_wg);
                }
            }

            blk_g[i_gamma] = g_sdot_end * sigmoid(ef.gamma_end);
            if (em.is_internal) {
                blk_g[i_kap] = g_kappa_end;
                blk_g[i_sdd] = g_sddot_end;
            }

            // Propagate head-PVA gradients upward to parent edge!
            if (em.parent_idx >= 0) {
                const EdgeFwd& pf = fwd[em.parent_idx];
                ChildTailAcc& pa = child_acc[em.parent_idx];
                double Sc = em.path_scale_m;
                double sig = pf.tail_sig;
                double sig2 = sig * sig;
                double psx = pf.tail_ps[0], psy = pf.tail_ps[1];
                double kap = pf.tail_kap;
                double sd = pf.tail_sd, sdd = pf.tail_sdd;

                double g_psh[2] = {g_path_b[2], g_path_b[3]};
                double g_pssh[2] = {g_path_b[4], g_path_b[5]};
                double g_sdh = g_time_b[1];
                double g_sddh = g_time_b[2];

                pa.p[0] += g_path_b[0];
                pa.p[1] += g_path_b[1];

                double gpsx = (Sc / sig) * g_psh[0];
                double gpsy = (Sc / sig) * g_psh[1];
                double gsig = -(Sc / sig2) * (g_psh[0] * psx + g_psh[1] * psy);

                double dot_perp = g_pssh[0] * (-psy) + g_pssh[1] * psx;
                double sc2_sig = (Sc * Sc) / sig;
                pa.kappa += sc2_sig * dot_perp;
                gsig -= ((Sc * Sc) / sig2) * kap * dot_perp;
                gpsx += sc2_sig * kap * g_pssh[1];
                gpsy -= sc2_sig * kap * g_pssh[0];

                pa.sdot += (sig / Sc) * g_sdh;
                pa.sddot += (sig / Sc) * g_sddh;
                gsig += (sd / Sc) * g_sdh + (sdd / Sc) * g_sddh;

                gpsx += (gsig / sig) * psx;
                gpsy += (gsig / sig) * psy;
                pa.ps[0] += gpsx;
                pa.ps[1] += gpsy;
            }
        }

        return expected_cost + lambda_risk * cvar_val + residual_risk_direct + feas_barrier + alm_total;
    }
};

// Build context from flat C ABI arrays.
TreeProblemContext build_context(
    int E, int S, int num_vars,
    const double* scalars,       // 31 scalar parameters
    const double* root_path_head,// [6]
    const double* root_time_head,// [3]
    int C, const double* ego_offsets, double ego_radius,
    int R, const double* route_poly,
    int K_corr, const double* corr_poly, double corr_hw_l, double corr_hw_r,
    int N_stat, const double* static_circles,
    const double* scen_probs,
    const int* scen_path_offsets, const int* scen_path_edges,
    const int* edge_ints,        // [E * 8]: parent, is_int, is_leaf, Mp, Mt, N, z_off, n_vars
    const double* edge_doubles,  // [E * 2]: dur, scale
    const double* all_rel_times,
    const double* all_quad_w,
    const int* dyn_M,            // [E * S]
    const int* dyn_offsets,      // [E * S] (circle offset into flat dyn arrays)
    const double* dyn_centers,
    const double* dyn_radii,
    const uint8_t* dyn_valid,
    double alm_rho, double alm_obs_scale, const double* alm_kin_lambda
) {
    TreeProblemContext ctx;
    ctx.E = E;
    ctx.S = S;
    ctx.num_vars = num_vars;

    ctx.wheelbase = scalars[0];
    ctx.veh_width = scalars[1];
    ctx.max_speed = scalars[2];
    ctx.min_accel = scalars[3];
    ctx.max_accel = scalars[4];
    ctx.max_steer = scalars[5];
    ctx.max_steer_rate = scalars[6];
    ctx.max_lat_accel = scalars[7];
    ctx.max_jerk = scalars[8];
    ctx.tangent_norm_eps = scalars[9];
    ctx.target_speed = scalars[10];

    ctx.w_ref = scalars[11];
    ctx.w_progress = scalars[12];
    ctx.w_geom_smooth = scalars[13];
    ctx.w_time_smooth = scalars[14];
    ctx.w_comfort_accel = scalars[15];
    ctx.w_comfort_lat = scalars[16];
    ctx.w_comfort_jerk = scalars[17];
    ctx.w_comfort_sr = scalars[18];
    ctx.w_obstacle = scalars[19];
    ctx.w_lane = scalars[20];
    ctx.w_terminal = scalars[21];
    ctx.w_kinematic = scalars[22];
    ctx.w_monotonicity = scalars[23];

    ctx.cvar_alpha = scalars[24];
    ctx.lambda_risk = scalars[25];
    ctx.cvar_beta = scalars[26];
    ctx.w_feas = scalars[27];
    ctx.residual_mass = scalars[28];
    ctx.residual_speed_w = scalars[29];
    ctx.obs_clearance = scalars[30];
    ctx.dyn_obs_clearance = scalars[31];
    ctx.lane_clearance = scalars[32];

    ctx.alm_rho = alm_rho;
    ctx.alm_obs_scale = alm_obs_scale;
    ctx.alm_kin_lambda = alm_kin_lambda;

    std::memcpy(ctx.root_path_head, root_path_head, 6 * sizeof(double));
    std::memcpy(ctx.root_time_head, root_time_head, 3 * sizeof(double));

    ctx.C = C;
    ctx.ego_circle_offsets = ego_offsets;
    ctx.ego_circle_radius = ego_radius;

    ctx.R = R;
    ctx.route_poly = route_poly;
    ctx.K_corr = K_corr;
    ctx.corr_poly = corr_poly;
    ctx.corr_hw_left = corr_hw_l;
    ctx.corr_hw_right = corr_hw_r;

    ctx.N_stat = N_stat;
    ctx.static_circles = static_circles;
    ctx.scen_probs = scen_probs;

    ctx.edges.resize(E);
    ctx.alm_edge_offsets.resize(E);
    int sample_off = 0;
    for (int e = 0; e < E; ++e) {
        EdgeMeta& em = ctx.edges[e];
        em.parent_idx = edge_ints[8 * e + 0];
        em.is_internal = edge_ints[8 * e + 1];
        em.is_leaf = edge_ints[8 * e + 2];
        em.Mp = edge_ints[8 * e + 3];
        em.Mt = edge_ints[8 * e + 4];
        em.N = edge_ints[8 * e + 5];
        em.z_offset = edge_ints[8 * e + 6];
        em.num_vars = edge_ints[8 * e + 7];
        em.duration_s = edge_doubles[2 * e + 0];
        em.path_scale_m = edge_doubles[2 * e + 1];

        build_minco_lu(em.Mp, 1.0 / em.Mp, em.path_lu);
        build_minco_lu(em.Mt, em.duration_s / em.Mt, em.time_lu);

        em.rel_times.assign(all_rel_times + sample_off, all_rel_times + sample_off + em.N);
        em.quad_w.assign(all_quad_w + sample_off, all_quad_w + sample_off + em.N);
        ctx.alm_edge_offsets[e] = sample_off;
        sample_off += em.N;
    }

    ctx.scen_edge_paths.resize(S);
    for (int s = 0; s < S; ++s) {
        int a = scen_path_offsets[s];
        int b = scen_path_offsets[s + 1];
        for (int k = a; k < b; ++k) {
            int e = scen_path_edges[k];
            ctx.scen_edge_paths[s].push_back(e);
            ctx.edges[e].scen_list.push_back(s);
        }
    }

    ctx.dyn_table.resize(E * S);
    for (int e = 0; e < E; ++e) {
        int N = ctx.edges[e].N;
        for (int s = 0; s < S; ++s) {
            int idx = e * S + s;
            int m = dyn_M[idx];
            ctx.dyn_table[idx].M = m;
            if (m > 0) {
                int flat_c_off = dyn_offsets[idx];
                ctx.dyn_table[idx].centers = dyn_centers + static_cast<size_t>(flat_c_off) * 2;
                ctx.dyn_table[idx].radii = dyn_radii + flat_c_off;
                ctx.dyn_table[idx].valid = dyn_valid + flat_c_off;
            }
        }
    }
    return ctx;
}

// Self-contained two-loop L-BFGS solver with Armijo-Wolfe backtracking line search.
// Status codes: 0 = CONVERGED, 1 = MAX_ITER_OR_EVAL, 2 = TIMEOUT, 3 = INVALID
int run_cpp_lbfgs(
    const TreeProblemContext& ctx,
    const double* x0,
    const double* scales,
    int max_iters,
    int max_evals,
    int max_cor,
    double ftol,
    double gtol,
    double timeout_ms,
    double* x_out,
    double* out_stats  // [5]: obj, grad_norm, iters, fevals, elapsed_ms
) {
    auto t0 = std::chrono::steady_clock::now();
    const int n = ctx.num_vars;

    // Center around x0 for large world coordinates (matches SciPyLBFGSBackend).
    double max_scaled_x0 = 0.0;
    for (int i = 0; i < n; ++i) {
        double v = std::abs(x0[i] / scales[i]);
        if (v > max_scaled_x0) max_scaled_x0 = v;
    }
    const bool use_offset = (max_scaled_x0 > 50.0);
    std::vector<double> origin(n, 0.0);
    std::vector<double> u(n, 0.0);
    for (int i = 0; i < n; ++i) {
        if (use_offset) {
            origin[i] = x0[i];
            u[i] = 0.0;
        } else {
            origin[i] = 0.0;
            u[i] = x0[i] / scales[i];
        }
    }

    std::vector<double> z(n), g_raw(n), g(n), best_z(x0, x0 + n);
    double best_f = std::numeric_limits<double>::infinity();
    double best_gnorm = std::numeric_limits<double>::infinity();
    int fevals = 0;
    bool timed_out = false;
    bool invalid = false;

    auto eval_u = [&](const std::vector<double>& u_in, double& f_out, std::vector<double>& g_out) -> bool {
        if (timeout_ms > 0.0) {
            double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (el > timeout_ms) {
                timed_out = true;
                return false;
            }
        }
        if (fevals >= max_evals) return false;
        for (int i = 0; i < n; ++i) z[i] = origin[i] + u_in[i] * scales[i];
        double f = ctx.eval_and_grad(z.data(), g_raw.data());
        ++fevals;
        if (!std::isfinite(f)) {
            invalid = true;
            return false;
        }
        double gn_raw = 0.0;
        for (int i = 0; i < n; ++i) {
            if (!std::isfinite(g_raw[i])) {
                invalid = true;
                return false;
            }
            g_out[i] = g_raw[i] * scales[i];
            double ag = std::abs(g_raw[i]);
            if (ag > gn_raw) gn_raw = ag;
        }
        f_out = f;
        if (f < best_f) {
            best_f = f;
            best_gnorm = gn_raw;
            best_z = z;
        }
        return true;
    };

    double f = 0.0;
    if (!eval_u(u, f, g)) {
        double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        std::memcpy(x_out, best_z.data(), static_cast<size_t>(n) * sizeof(double));
        out_stats[0] = best_f; out_stats[1] = best_gnorm; out_stats[2] = 0; out_stats[3] = fevals; out_stats[4] = el;
        return timed_out ? 2 : 3;
    }

    // Ring buffer for L-BFGS history (s_k, y_k, rho_k)
    const int m = std::max(1, max_cor);
    std::vector<std::vector<double>> S_hist(m, std::vector<double>(n, 0.0));
    std::vector<std::vector<double>> Y_hist(m, std::vector<double>(n, 0.0));
    std::vector<double> rho_hist(m, 0.0);
    std::vector<double> alpha_buf(m, 0.0);
    int hist_count = 0;
    int hist_head = 0;

    std::vector<double> d(n), u_new(n), g_new(n), s_vec(n), y_vec(n);
    int iters = 0;
    int status = 1;  // MAX_ITER_OR_EVAL

    const double c1 = 1e-4;
    const double c2 = 0.9;

    for (int it = 0; it < max_iters; ++it) {
        double g_inf = 0.0;
        for (int i = 0; i < n; ++i) g_inf = std::max(g_inf, std::abs(g[i]));
        if (g_inf <= gtol) {
            status = 0;
            break;
        }

        // Two-loop L-BFGS direction
        std::vector<double> q = g;
        for (int j = hist_count - 1; j >= 0; --j) {
            int idx = (hist_head - hist_count + j + m) % m;
            double dot_sq = 0.0;
            for (int i = 0; i < n; ++i) dot_sq += S_hist[idx][i] * q[i];
            double a = rho_hist[idx] * dot_sq;
            alpha_buf[j] = a;
            for (int i = 0; i < n; ++i) q[i] -= a * Y_hist[idx][i];
        }
        double gamma = 1.0;
        if (hist_count > 0) {
            int last = (hist_head - 1 + m) % m;
            double sy = 0.0, yy = 0.0;
            for (int i = 0; i < n; ++i) {
                sy += S_hist[last][i] * Y_hist[last][i];
                yy += Y_hist[last][i] * Y_hist[last][i];
            }
            if (yy > 1e-20 && sy > 0.0) gamma = sy / yy;
        } else {
            double g_l2 = 0.0;
            for (int i = 0; i < n; ++i) g_l2 += g[i] * g[i];
            g_l2 = std::sqrt(g_l2);
            if (g_l2 > 1.0) gamma = 1.0 / g_l2;
        }
        for (int i = 0; i < n; ++i) d[i] = gamma * q[i];
        for (int j = 0; j < hist_count; ++j) {
            int idx = (hist_head - hist_count + j + m) % m;
            double dot_yd = 0.0;
            for (int i = 0; i < n; ++i) dot_yd += Y_hist[idx][i] * d[i];
            double beta_l = rho_hist[idx] * dot_yd;
            double diff = alpha_buf[j] - beta_l;
            for (int i = 0; i < n; ++i) d[i] += S_hist[idx][i] * diff;
        }
        double dg = 0.0;
        for (int i = 0; i < n; ++i) {
            d[i] = -d[i];
            dg += d[i] * g[i];
        }
        // Reset to steepest descent if not a descent direction
        if (dg >= 0.0) {
            hist_count = 0;
            double g_l2 = 0.0;
            for (int i = 0; i < n; ++i) g_l2 += g[i] * g[i];
            double sc = (g_l2 > 1.0) ? (1.0 / std::sqrt(g_l2)) : 1.0;
            dg = 0.0;
            for (int i = 0; i < n; ++i) {
                d[i] = -sc * g[i];
                dg += d[i] * g[i];
            }
        }

        // Safeguarded Lewis-Overton / Wolfe backtracking line search with best-Armijo tracking
        double stp = 1.0;
        double stp_lo = 0.0;
        double stp_hi = std::numeric_limits<double>::infinity();
        double f_new = f;
        bool ls_ok = false;
        bool has_armijo = false;
        double armijo_f = f;
        std::vector<double> armijo_u, armijo_g;

        for (int ls = 0; ls < 24; ++ls) {
            for (int i = 0; i < n; ++i) u_new[i] = u[i] + stp * d[i];
            if (!eval_u(u_new, f_new, g_new)) break;
            if (f_new > f + c1 * stp * dg) {
                stp_hi = stp;
                stp = 0.5 * (stp_lo + stp_hi);
            } else {
                if (!has_armijo || f_new < armijo_f) {
                    has_armijo = true;
                    armijo_f = f_new;
                    armijo_u = u_new;
                    armijo_g = g_new;
                }
                double dg_new = 0.0;
                for (int i = 0; i < n; ++i) dg_new += d[i] * g_new[i];
                if (dg_new < c2 * dg) {
                    stp_lo = stp;
                    if (std::isfinite(stp_hi)) stp = 0.5 * (stp_lo + stp_hi);
                    else stp = std::min(stp * 2.0, 20.0);
                } else {
                    ls_ok = true;
                    break;
                }
            }
            if (stp < 1e-13) break;
        }

        if (timed_out || invalid || fevals >= max_evals) {
            if (timed_out) status = 2;
            else if (invalid) status = 3;
            break;
        }
        if (!ls_ok) {
            if (has_armijo) {
                f_new = armijo_f;
                u_new = std::move(armijo_u);
                g_new = std::move(armijo_g);
                ls_ok = true;
            } else if (f_new < f) {
                ls_ok = true;
            } else if (hist_count > 0) {
                // Reset history once and retry next iteration.
                hist_count = 0;
                continue;
            } else {
                status = 0;
                break;
            }
        }

        ++iters;
        double f_prev = f;
        double sy = 0.0;
        for (int i = 0; i < n; ++i) {
            s_vec[i] = u_new[i] - u[i];
            y_vec[i] = g_new[i] - g[i];
            sy += s_vec[i] * y_vec[i];
        }
        u = u_new;
        g = g_new;
        f = f_new;

        if (sy > 1e-14) {
            S_hist[hist_head] = s_vec;
            Y_hist[hist_head] = y_vec;
            rho_hist[hist_head] = 1.0 / sy;
            hist_head = (hist_head + 1) % m;
            if (hist_count < m) ++hist_count;
        }

        double rel_f = std::abs(f_prev - f) / std::max({std::abs(f_prev), std::abs(f), 1.0});
        if (rel_f <= ftol) {
            status = 0;
            break;
        }
    }

    double el = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::memcpy(x_out, best_z.data(), static_cast<size_t>(n) * sizeof(double));
    out_stats[0] = best_f;
    out_stats[1] = best_gnorm;
    out_stats[2] = static_cast<double>(iters);
    out_stats[3] = static_cast<double>(fevals);
    out_stats[4] = el;
    return status;
}

}  // namespace

extern "C" {

double tree_minco_eval_and_grad(
    int E, int S, int num_vars,
    const double* scalars,
    const double* root_path_head,
    const double* root_time_head,
    int C, const double* ego_offsets, double ego_radius,
    int R, const double* route_poly,
    int K_corr, const double* corr_poly, double corr_hw_l, double corr_hw_r,
    int N_stat, const double* static_circles,
    const double* scen_probs,
    const int* scen_path_offsets, const int* scen_path_edges,
    const int* edge_ints, const double* edge_doubles,
    const double* all_rel_times, const double* all_quad_w,
    const int* dyn_M, const int* dyn_offsets,
    const double* dyn_centers, const double* dyn_radii, const uint8_t* dyn_valid,
    double alm_rho, double alm_obs_scale, const double* alm_kin_lambda,
    const double* Z, double* grad_Z_out
) {
    TreeProblemContext ctx = build_context(
        E, S, num_vars, scalars, root_path_head, root_time_head,
        C, ego_offsets, ego_radius, R, route_poly, K_corr, corr_poly, corr_hw_l, corr_hw_r,
        N_stat, static_circles, scen_probs, scen_path_offsets, scen_path_edges,
        edge_ints, edge_doubles, all_rel_times, all_quad_w,
        dyn_M, dyn_offsets, dyn_centers, dyn_radii, dyn_valid,
        alm_rho, alm_obs_scale, alm_kin_lambda
    );
    return ctx.eval_and_grad(Z, grad_Z_out);
}

int tree_minco_solve_lbfgs(
    int E, int S, int num_vars,
    const double* scalars,
    const double* root_path_head,
    const double* root_time_head,
    int C, const double* ego_offsets, double ego_radius,
    int R, const double* route_poly,
    int K_corr, const double* corr_poly, double corr_hw_l, double corr_hw_r,
    int N_stat, const double* static_circles,
    const double* scen_probs,
    const int* scen_path_offsets, const int* scen_path_edges,
    const int* edge_ints, const double* edge_doubles,
    const double* all_rel_times, const double* all_quad_w,
    const int* dyn_M, const int* dyn_offsets,
    const double* dyn_centers, const double* dyn_radii, const uint8_t* dyn_valid,
    double alm_rho, double alm_obs_scale, const double* alm_kin_lambda,
    const double* x0, const double* scales,
    int max_iters, int max_evals, int max_cor,
    double ftol, double gtol, double timeout_ms,
    double* x_out, double* out_stats
) {
    TreeProblemContext ctx = build_context(
        E, S, num_vars, scalars, root_path_head, root_time_head,
        C, ego_offsets, ego_radius, R, route_poly, K_corr, corr_poly, corr_hw_l, corr_hw_r,
        N_stat, static_circles, scen_probs, scen_path_offsets, scen_path_edges,
        edge_ints, edge_doubles, all_rel_times, all_quad_w,
        dyn_M, dyn_offsets, dyn_centers, dyn_radii, dyn_valid,
        alm_rho, alm_obs_scale, alm_kin_lambda
    );
    return run_cpp_lbfgs(
        ctx, x0, scales, max_iters, max_evals, max_cor,
        ftol, gtol, timeout_ms, x_out, out_stats
    );
}

// ============================================================================
// C++17 Exact SafetyVerifier Core (OBB SAT + 4-corner corridor + 2D TTC + §9.3)
// ============================================================================

namespace {

inline double wrap_angle_cpp(double a) {
    double r = std::fmod(a + kPi, 2.0 * kPi);
    if (r < 0.0) r += 2.0 * kPi;
    return r - kPi;
}

inline double point_to_seg_dist_cpp(double px, double py, double ax, double ay, double bx, double by) {
    double abx = bx - ax, aby = by - ay;
    double len2 = abx * abx + aby * aby;
    if (len2 <= 1e-12) return std::hypot(px - ax, py - ay);
    double t = ((px - ax) * abx + (py - ay) * aby) / len2;
    if (t < 0.0) t = 0.0;
    else if (t > 1.0) t = 1.0;
    return std::hypot(px - (ax + t * abx), py - (ay + t * aby));
}

struct OBB2D {
    double cx, cy, hdg, len, wid;
    double cos_h, sin_h, br;
    double corners[4][2];

    void init(double cx_, double cy_, double hdg_, double len_, double wid_) {
        cx = cx_; cy = cy_; hdg = hdg_; len = len_; wid = wid_;
        cos_h = std::cos(hdg);
        sin_h = std::sin(hdg);
        br = 0.5 * std::hypot(len, wid);
        double hl = 0.5 * len, hw = 0.5 * wid;
        double hlc = hl * cos_h, hls = hl * sin_h;
        double hws = hw * sin_h, hwc = hw * cos_h;
        corners[0][0] = cx + hlc - hws; corners[0][1] = cy + hls + hwc;
        corners[1][0] = cx - hlc - hws; corners[1][1] = cy - hls + hwc;
        corners[2][0] = cx - hlc + hws; corners[2][1] = cy - hls - hwc;
        corners[3][0] = cx + hlc + hws; corners[3][1] = cy + hls - hwc;
    }
};

double obb_signed_distance_cpp(const OBB2D& a, const OBB2D& b) {
    const double axes[4][2] = {
        {a.cos_h, a.sin_h},
        {-a.sin_h, a.cos_h},
        {b.cos_h, b.sin_h},
        {-b.sin_h, b.cos_h}
    };
    double max_sep = -std::numeric_limits<double>::infinity();
    bool separated = false;
    for (int k = 0; k < 4; ++k) {
        double ax = axes[k][0], ay = axes[k][1];
        double pa0 = a.corners[0][0] * ax + a.corners[0][1] * ay;
        double pa1 = a.corners[1][0] * ax + a.corners[1][1] * ay;
        double pa2 = a.corners[2][0] * ax + a.corners[2][1] * ay;
        double pa3 = a.corners[3][0] * ax + a.corners[3][1] * ay;
        double min_a = std::min({pa0, pa1, pa2, pa3});
        double max_a = std::max({pa0, pa1, pa2, pa3});

        double pb0 = b.corners[0][0] * ax + b.corners[0][1] * ay;
        double pb1 = b.corners[1][0] * ax + b.corners[1][1] * ay;
        double pb2 = b.corners[2][0] * ax + b.corners[2][1] * ay;
        double pb3 = b.corners[3][0] * ax + b.corners[3][1] * ay;
        double min_b = std::min({pb0, pb1, pb2, pb3});
        double max_b = std::max({pb0, pb1, pb2, pb3});

        double gap = std::max(min_b - max_a, min_a - max_b);
        if (gap > 0.0) separated = true;
        if (gap > max_sep) max_sep = gap;
    }
    if (!separated) return max_sep;

    double min_d = std::numeric_limits<double>::infinity();
    for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j) {
            int jn = (j + 1) & 3;
            double d1 = point_to_seg_dist_cpp(
                a.corners[i][0], a.corners[i][1],
                b.corners[j][0], b.corners[j][1],
                b.corners[jn][0], b.corners[jn][1]
            );
            if (d1 < min_d) min_d = d1;
            double d2 = point_to_seg_dist_cpp(
                b.corners[i][0], b.corners[i][1],
                a.corners[j][0], a.corners[j][1],
                a.corners[jn][0], a.corners[jn][1]
            );
            if (d2 < min_d) min_d = d2;
        }
    }
    return min_d;
}

inline double compute_ttc_2d_cpp(
    double ex, double ey, double evx, double evy,
    double ox, double oy, double ovx, double ovy,
    double comb_r, double max_ttc
) {
    double dpx = ox - ex, dpy = oy - ey;
    double dvx = ovx - evx, dvy = ovy - evy;
    double R = std::max(0.0, comb_r);
    double c = dpx * dpx + dpy * dpy - R * R;
    if (c <= 0.0) return 0.0;
    double a = dvx * dvx + dvy * dvy;
    double b = 2.0 * (dpx * dvx + dpy * dvy);
    if (a <= 1e-12 || b >= 0.0) return -1.0;
    double disc = b * b - 4.0 * a * c;
    if (disc < 0.0) return -1.0;
    double t_hit = (-b - std::sqrt(disc)) / (2.0 * a);
    if (t_hit >= 0.0 && t_hit <= max_ttc) return t_hit;
    return -1.0;
}

}  // namespace

void safety_verify_core(
    int T_in,
    const double* ts_in,          // [T_in]
    const double* states_in,      // [T_in * 6]
    const double* cfg_scalars,    // [18]: veh_len, veh_wid, center_off, min_obs_clr, unc_sig_inf,
                                  //       max_sub_dt, max_sp_step, max_hdg_step, lead_lat_thr, max_ttc,
                                  //       d0, tau, b_e, b_l, d_unc_scale, corr_hw_l, corr_hw_r, unused
    int K_corr, const double* corr_poly,  // [K_corr * 2]
    int N_stat, const double* stat_boxes, // [N_stat * 5]: cx, cy, hdg, len, wid
    int N_scen,
    const int* scen_actor_offsets,  // [N_scen + 1]
    const int* actor_pt_offsets,    // [N_actors + 1]
    const double* actor_dims,       // [N_actors * 2]: len, wid
    const double* actor_ts,         // [total_pts]
    const double* actor_pos,        // [total_pts * 2]
    const double* actor_vel,        // [total_pts * 2]
    const double* actor_hdg,        // [total_pts] (unwrapped!)
    const double* actor_sig,        // [total_pts]
    // Outputs:
    double* out_global,             // [4]: min_lane_clr, stat_min_clr, stat_worst_idx, stat_worst_t
    int* out_resample_meta,         // [1]: num_eval_samples
    double* out_max_eval_dt,        // [1]: max_eval_dt
    double* out_scen_metrics,       // [N_scen * 4]: min_clr, worst_t, min_ttc (-1 if none), min_dyn_margin
    int* out_scen_worst_actor       // [N_scen]: actor index local to scenario (-1 if none)
) {
    const double veh_len = cfg_scalars[0];
    const double veh_wid = cfg_scalars[1];
    const double center_off = cfg_scalars[2];
    const double min_obs_clr = cfg_scalars[3];
    const double unc_inf = cfg_scalars[4];
    const double max_sub_dt = std::max(cfg_scalars[5], 1e-6);
    const double max_sp_step = std::max(cfg_scalars[6], 1e-6);
    const double max_hdg_step = std::max(cfg_scalars[7], 1e-6);
    const double lead_lat_thr = cfg_scalars[8];
    const double max_ttc = cfg_scalars[9];
    const double d0 = cfg_scalars[10];
    const double tau_r = cfg_scalars[11];
    const double b_e = cfg_scalars[12];
    const double b_l = cfg_scalars[13];
    const double d_unc_sc = cfg_scalars[14];
    const double corr_hw_l = cfg_scalars[15];
    const double corr_hw_r = cfg_scalars[16];

    // 1) Adaptive dense resampling matching _resample_ego_trajectory exactly.
    std::vector<double> ev_t;
    std::vector<double> ev_x, ev_y, ev_v, ev_psi;
    ev_t.reserve(T_in * 4);
    ev_x.reserve(T_in * 4); ev_y.reserve(T_in * 4);
    ev_v.reserve(T_in * 4); ev_psi.reserve(T_in * 4);

    double max_eval_dt = 0.0;
    ev_t.push_back(ts_in[0]);
    ev_x.push_back(states_in[0]);
    ev_y.push_back(states_in[1]);
    ev_v.push_back(states_in[2]);
    ev_psi.push_back(states_in[3]);

    for (int i = 0; i < T_in - 1; ++i) {
        const double* s0 = states_in + 6 * i;
        const double* s1 = states_in + 6 * (i + 1);
        double dt = ts_in[i + 1] - ts_in[i];
        double ds = std::hypot(s1[0] - s0[0], s1[1] - s0[1]);
        double dpsi = wrap_angle_cpp(s1[3] - s0[3]);
        int n_sub = std::max({
            1,
            static_cast<int>(std::ceil(dt / max_sub_dt)),
            static_cast<int>(std::ceil(ds / max_sp_step)),
            static_cast<int>(std::ceil(std::abs(dpsi) / max_hdg_step))
        });
        if (dt / n_sub > max_eval_dt) max_eval_dt = dt / n_sub;
        for (int j = 1; j <= n_sub; ++j) {
            double alpha = static_cast<double>(j) / n_sub;
            ev_t.push_back(ts_in[i] + alpha * dt);
            ev_x.push_back((1.0 - alpha) * s0[0] + alpha * s1[0]);
            ev_y.push_back((1.0 - alpha) * s0[1] + alpha * s1[1]);
            ev_v.push_back((1.0 - alpha) * s0[2] + alpha * s1[2]);
            ev_psi.push_back(wrap_angle_cpp(s0[3] + alpha * dpsi));
        }
    }

    const int T_ev = static_cast<int>(ev_t.size());
    out_resample_meta[0] = T_ev;
    out_max_eval_dt[0] = max_eval_dt;

    // Build ego OBBs + AABB envelope
    std::vector<OBB2D> ego_boxes(T_ev);
    double xmin = std::numeric_limits<double>::infinity();
    double xmax = -std::numeric_limits<double>::infinity();
    double ymin = std::numeric_limits<double>::infinity();
    double ymax = -std::numeric_limits<double>::infinity();
    for (int k = 0; k < T_ev; ++k) {
        double c = std::cos(ev_psi[k]), s = std::sin(ev_psi[k]);
        ego_boxes[k].init(ev_x[k] + center_off * c, ev_y[k] + center_off * s, ev_psi[k], veh_len, veh_wid);
        if (ev_x[k] < xmin) xmin = ev_x[k];
        if (ev_x[k] > xmax) xmax = ev_x[k];
        if (ev_y[k] < ymin) ymin = ev_y[k];
        if (ev_y[k] > ymax) ymax = ev_y[k];
    }

    // 2) Exact 4-corner corridor clearance (crop long corridor safely with +-15m margin)
    double min_lane_clr = std::numeric_limits<double>::infinity();
    if (K_corr >= 2 && corr_poly != nullptr) {
        int c_lo = 0, c_hi = K_corr;
        if (K_corr > 40) {
            int first = -1, last = -1;
            for (int i = 0; i < K_corr; ++i) {
                double px = corr_poly[2 * i], py = corr_poly[2 * i + 1];
                if (px >= xmin - 15.0 && px <= xmax + 15.0 && py >= ymin - 15.0 && py <= ymax + 15.0) {
                    if (first < 0) first = i;
                    last = i;
                }
            }
            if (first >= 0 && last > first) {
                c_lo = std::max(0, first - 2);
                c_hi = std::min(K_corr, last + 3);
            }
        }
        const double* c_ptr = corr_poly + 2 * c_lo;
        const int c_len = c_hi - c_lo;
        for (int k = 0; k < T_ev; ++k) {
            for (int ci = 0; ci < 4; ++ci) {
                double prx, pry, tx, ty, nx, ny, slat;
                project_point_polyline(
                    ego_boxes[k].corners[ci][0], ego_boxes[k].corners[ci][1],
                    c_ptr, c_len, prx, pry, tx, ty, nx, ny, slat
                );
                double m = std::min(corr_hw_l - slat, corr_hw_r + slat);
                if (m < min_lane_clr) min_lane_clr = m;
            }
        }
    }

    // 3) Exact static obstacle OBB SAT clearance
    double stat_min_clr = std::numeric_limits<double>::infinity();
    int stat_worst_idx = -1;
    double stat_worst_t = 0.0;
    for (int oi = 0; oi < N_stat; ++oi) {
        OBB2D sb;
        sb.init(
            stat_boxes[5 * oi + 0], stat_boxes[5 * oi + 1],
            stat_boxes[5 * oi + 2], stat_boxes[5 * oi + 3], stat_boxes[5 * oi + 4]
        );
        for (int k = 0; k < T_ev; ++k) {
            double cdist = std::hypot(sb.cx - ego_boxes[k].cx, sb.cy - ego_boxes[k].cy);
            double lb = cdist - ego_boxes[k].br - sb.br;
            if (lb > stat_min_clr && lb > min_obs_clr + 0.25) continue;
            double d = obb_signed_distance_cpp(ego_boxes[k], sb);
            if (d < stat_min_clr) {
                stat_min_clr = d;
                stat_worst_idx = oi;
                stat_worst_t = ev_t[k];
            }
        }
    }
    out_global[0] = min_lane_clr;
    out_global[1] = stat_min_clr;
    out_global[2] = static_cast<double>(stat_worst_idx);
    out_global[3] = stat_worst_t;

    // 4) Per-scenario dynamic obstacle verification (exact OBB SAT + 2D TTC + §9.3)
    const double aabb_xmin = xmin - 22.0, aabb_xmax = xmax + 22.0;
    const double aabb_ymin = ymin - 22.0, aabb_ymax = ymax + 22.0;

    for (int s = 0; s < N_scen; ++s) {
        double sc_min_clr = stat_min_clr;
        int sc_worst_act = -1;
        double sc_worst_t = stat_worst_t;
        double sc_min_ttc = -1.0;
        double sc_min_dyn = std::numeric_limits<double>::infinity();

        int a_start = scen_actor_offsets[s];
        int a_end = scen_actor_offsets[s + 1];

        // Collect AABB-active actors in this scenario
        std::vector<int> active_a;
        for (int a = a_start; a < a_end; ++a) {
            int p0 = actor_pt_offsets[a], p1 = actor_pt_offsets[a + 1];
            bool near = false;
            for (int p = p0; p < p1; ++p) {
                double ax = actor_pos[2 * p], ay = actor_pos[2 * p + 1];
                if (ax >= aabb_xmin && ax <= aabb_xmax && ay >= aabb_ymin && ay <= aabb_ymax) {
                    near = true;
                    break;
                }
            }
            if (near) active_a.push_back(a);
        }

        for (int a : active_a) {
            const int p0 = actor_pt_offsets[a];
            const int p1 = actor_pt_offsets[a + 1];
            const int n_pts = p1 - p0;
            if (n_pts <= 0) continue;
            const double t_first = actor_ts[p0];
            const double t_last = actor_ts[p1 - 1];
            const double exo_len = actor_dims[2 * a + 0];
            const double exo_wid = actor_dims[2 * a + 1];

            int ptr = p0;
            for (int k = 0; k < T_ev; ++k) {
                double tk = ev_t[k];
                if (tk < t_first - 1e-6 || tk > t_last + 1e-6) continue;
                while (ptr + 1 < p1 - 1 && actor_ts[ptr + 1] <= tk) ++ptr;
                double ox, oy, ovx, ovy, ohdg, osig;
                if (n_pts == 1 || tk >= t_last) {
                    int idx = p1 - 1;
                    ox = actor_pos[2 * idx]; oy = actor_pos[2 * idx + 1];
                    ovx = actor_vel[2 * idx]; ovy = actor_vel[2 * idx + 1];
                    ohdg = wrap_angle_cpp(actor_hdg[idx]);
                    osig = actor_sig[idx];
                } else if (tk <= t_first) {
                    ox = actor_pos[2 * p0]; oy = actor_pos[2 * p0 + 1];
                    ovx = actor_vel[2 * p0]; ovy = actor_vel[2 * p0 + 1];
                    ohdg = wrap_angle_cpp(actor_hdg[p0]);
                    osig = actor_sig[p0];
                } else {
                    double dt_a = std::max(actor_ts[ptr + 1] - actor_ts[ptr], 1e-9);
                    double al = std::max(0.0, std::min(1.0, (tk - actor_ts[ptr]) / dt_a));
                    double om = 1.0 - al;
                    ox = om * actor_pos[2 * ptr] + al * actor_pos[2 * (ptr + 1)];
                    oy = om * actor_pos[2 * ptr + 1] + al * actor_pos[2 * (ptr + 1) + 1];
                    ovx = om * actor_vel[2 * ptr] + al * actor_vel[2 * (ptr + 1)];
                    ovy = om * actor_vel[2 * ptr + 1] + al * actor_vel[2 * (ptr + 1) + 1];
                    ohdg = wrap_angle_cpp(om * actor_hdg[ptr] + al * actor_hdg[ptr + 1]);
                    osig = om * actor_sig[ptr] + al * actor_sig[ptr + 1];
                }

                double inflate = 2.0 * unc_inf * osig;
                double cdist = std::hypot(ox - ego_boxes[k].cx, oy - ego_boxes[k].cy);
                double comb_br = ego_boxes[k].br + 0.5 * std::hypot(exo_len + inflate, exo_wid + inflate);
                double broad_lb = cdist - comb_br;
                if (cdist > comb_br + 18.0) {
                    if (broad_lb < sc_min_clr) {
                        sc_min_clr = broad_lb;
                        sc_worst_act = a - a_start;
                        sc_worst_t = tk;
                    }
                    continue;
                }
                if (broad_lb <= sc_min_clr || broad_lb <= min_obs_clr + 0.25) {
                    OBB2D eb;
                    eb.init(ox, oy, ohdg, exo_len + inflate, exo_wid + inflate);
                    double clr = obb_signed_distance_cpp(ego_boxes[k], eb);
                    if (clr < sc_min_clr) {
                        sc_min_clr = clr;
                        sc_worst_act = a - a_start;
                        sc_worst_t = tk;
                    }
                }

                double evx = ev_v[k] * ego_boxes[k].cos_h;
                double evy = ev_v[k] * ego_boxes[k].sin_h;
                double comb_r = 0.5 * (veh_wid + exo_wid) + unc_inf * osig;
                double ttc = compute_ttc_2d_cpp(
                    ego_boxes[k].cx, ego_boxes[k].cy, evx, evy,
                    ox, oy, ovx, ovy, comb_r, max_ttc
                );
                if (ttc >= 0.0 && (sc_min_ttc < 0.0 || ttc < sc_min_ttc)) {
                    sc_min_ttc = ttc;
                }

                double relx = ox - ego_boxes[k].cx, rely = oy - ego_boxes[k].cy;
                double lon = relx * ego_boxes[k].cos_h + rely * ego_boxes[k].sin_h;
                double lat = std::abs(-relx * ego_boxes[k].sin_h + rely * ego_boxes[k].cos_h);
                if (lon > 0.0 && lat <= lead_lat_thr) {
                    double b_gap = lon - 0.5 * (veh_len + exo_len);
                    double v_e = std::max(0.0, ev_v[k]);
                    double v_l = std::max(0.0, ovx * ego_boxes[k].cos_h + ovy * ego_boxes[k].sin_h);
                    double bdiff = v_e * tau_r + (v_e * v_e) / (2.0 * b_e) - (v_l * v_l) / (2.0 * b_l);
                    double d_safe = d0 + std::max(0.0, bdiff) + d_unc_sc * std::max(0.0, osig);
                    double margin = b_gap - d_safe;
                    if (margin < sc_min_dyn) sc_min_dyn = margin;
                }
            }
        }

        out_scen_metrics[4 * s + 0] = sc_min_clr;
        out_scen_metrics[4 * s + 1] = sc_worst_t;
        out_scen_metrics[4 * s + 2] = sc_min_ttc;
        out_scen_metrics[4 * s + 3] = sc_min_dyn;
        out_scen_worst_actor[s] = sc_worst_act;
    }
}

}  // extern "C"
