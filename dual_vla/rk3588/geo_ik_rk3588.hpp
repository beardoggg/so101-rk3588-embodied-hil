// Pure C++17 Native On-Board Geo-IK Solver for SO-ARM101 on RK3588 (Zero External Library Dependencies).
//
// Uses locked kinematics & camera calibration exported in `so101_kinematics_const.hpp`:
//   - Exact 5-DoF forward kinematics & analytical geometric Jacobian
//   - Pinhole top_cam 2D->3D ray-plane unprojection & oriented yaw mapping
//   - 5x5 Cholesky damped Levenberg-Marquardt 5-DoF IK with multi-seed / multi-tilt search
//   - Smooth 20 Hz collision-avoiding pick & place skill trajectory planning
#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "so101_kinematics_const.hpp"

namespace geo_ik {

constexpr double kPi = 3.14159265358979323846;

using Vec3 = std::array<double, 3>;
using Quat = std::array<double, 4>;  // [w, x, y, z]
using Mat3 = std::array<double, 9>;  // row-major 3x3
using Vec5 = std::array<double, 5>;
using Vec6 = std::array<double, 6>;

struct EePose {
  Vec3 pos;
  Mat3 rot;  // columns: X_ee (approach), Y_ee, Z_ee (jaw closing)
};

struct FkJacResult {
  Vec3 pos;
  Mat3 rot;
  double jacp[3][5];
  double jacr[3][5];
};

struct IkSolveResult {
  bool ok = false;
  Vec5 q = {0.0, 0.0, 0.0, 0.0, 0.0};
  double pos_err_m = 1e9;
  double ori_err_rad = 1e9;
};

struct RobustIkResult {
  bool ok = false;
  Vec5 q = {0.0, 0.0, 0.0, 0.0, 0.0};
  double tilt_deg = 0.0;
  bool used_closing_yaw = false;
  double closing_yaw_rad = 0.0;
};

struct GeoIkPlanResult {
  bool ok = false;
  std::vector<float> traj_flat;  // [num_steps * 6] float32 radians
  int num_steps = 0;
  double tx = 0.0;
  double ty = 0.0;
  double plane_z = 0.0;
  double yaw_deg = 0.0;
  std::string err_msg;
};

// ---------- Basic 3D Math Helpers ----------
inline double dot3(const Vec3& a, const Vec3& b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

inline Vec3 cross3(const Vec3& a, const Vec3& b) {
  return {
      a[1] * b[2] - a[2] * b[1],
      a[2] * b[0] - a[0] * b[2],
      a[0] * b[1] - a[1] * b[0],
  };
}

inline double norm3(const Vec3& a) {
  return std::sqrt(dot3(a, a));
}

inline Vec3 add3(const Vec3& a, const Vec3& b) {
  return {a[0] + b[0], a[1] + b[1], a[2] + b[2]};
}

inline Vec3 sub3(const Vec3& a, const Vec3& b) {
  return {a[0] - b[0], a[1] - b[1], a[2] - b[2]};
}

inline Vec3 scale3(const Vec3& a, double s) {
  return {a[0] * s, a[1] * s, a[2] * s};
}

inline Quat quat_mul(const Quat& a, const Quat& b) {
  return {
      a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3],
      a[0] * b[1] + a[1] * b[0] + a[2] * b[3] - a[3] * b[2],
      a[0] * b[2] - a[1] * b[3] + a[2] * b[0] + a[3] * b[1],
      a[0] * b[3] + a[1] * b[2] - a[2] * b[1] + a[3] * b[0],
  };
}

inline Vec3 quat_rot(const Quat& q, const Vec3& v) {
  Vec3 qv = {q[1], q[2], q[3]};
  Vec3 t = scale3(cross3(qv, v), 2.0);
  return add3(add3(v, scale3(t, q[0])), cross3(qv, t));
}

inline Mat3 quat_to_mat3(const Quat& q) {
  double w = q[0], x = q[1], y = q[2], z = q[3];
  return {
      1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z),       2.0 * (x * z + w * y),
      2.0 * (x * y + w * z),       1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x),
      2.0 * (x * z - w * y),       2.0 * (y * z + w * x),       1.0 - 2.0 * (x * x + y * y),
  };
}

inline Vec3 mat3_col(const Mat3& m, int c) {
  return {m[0 * 3 + c], m[1 * 3 + c], m[2 * 3 + c]};
}

inline Vec3 mat3_mul_vec(const Mat3& m, const Vec3& v) {
  return {
      m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
      m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
      m[6] * v[0] + m[7] * v[1] + m[8] * v[2],
  };
}

inline double clamp_d(double v, double lo, double hi) {
  return std::max(lo, std::min(hi, v));
}

inline Vec5 clamp_q5(const Vec5& q) {
  Vec5 out;
  for (int i = 0; i < 5; ++i) {
    out[i] = clamp_d(q[i], so101_kin::kJointMin[i], so101_kin::kJointMax[i]);
  }
  return out;
}

// ---------- Exact 5-DoF Forward Kinematics & Analytical Geometric Jacobian ----------
inline FkJacResult fk_and_jac_so101(const Vec5& q5) {
  Vec3 p = {0.0, 0.0, 0.0};
  Quat q = {1.0, 0.0, 0.0, 0.0};
  Vec3 j_anchors[5];
  Vec3 j_axes[5];

  for (int i = 0; i < so101_kin::kNumChainLinks; ++i) {
    const auto& lnk = so101_kin::kArmChain[i];
    Vec3 p0 = add3(p, quat_rot(q, lnk.body_pos));
    Quat q0 = quat_mul(q, lnk.body_quat);
    if (lnk.arm_joint_idx >= 0) {
      int k = lnk.arm_joint_idx;
      double ang = q5[k] - lnk.jnt_qpos0;
      double half = 0.5 * ang;
      double ca = std::cos(half);
      double sa = std::sin(half);
      Vec3 anchor_w = add3(p0, quat_rot(q0, lnk.jnt_pos));
      Quat q_rot = {ca, sa * lnk.jnt_axis[0], sa * lnk.jnt_axis[1], sa * lnk.jnt_axis[2]};
      q = quat_mul(q0, q_rot);
      p = sub3(anchor_w, quat_rot(q, lnk.jnt_pos));
      j_anchors[k] = anchor_w;
      j_axes[k] = quat_rot(q, lnk.jnt_axis);
    } else {
      p = p0;
      q = q0;
    }
  }

  FkJacResult res{};
  res.pos = add3(p, quat_rot(q, so101_kin::kEeSitePos));
  Quat ee_q = quat_mul(q, so101_kin::kEeSiteQuat);
  res.rot = quat_to_mat3(ee_q);

  for (int k = 0; k < 5; ++k) {
    Vec3 dp = cross3(j_axes[k], sub3(res.pos, j_anchors[k]));
    res.jacp[0][k] = dp[0];
    res.jacp[1][k] = dp[1];
    res.jacp[2][k] = dp[2];
    res.jacr[0][k] = j_axes[k][0];
    res.jacr[1][k] = j_axes[k][1];
    res.jacr[2][k] = j_axes[k][2];
  }
  return res;
}

inline EePose fk_so101(const Vec5& q5) {
  FkJacResult r = fk_and_jac_so101(q5);
  return {r.pos, r.rot};
}

// ---------- Locked `top_cam` Ray-Plane Unprojection & Image-Angle Mapping ----------
inline bool unproject_top_cam_uv_to_world_xy(double u_512, double v_512, double plane_z,
                                             double& out_x, double& out_y) {
  const double fovy_rad = so101_kin::kTopCamFovyDeg * (kPi / 180.0);
  const double f_px = 0.5 * static_cast<double>(so101_kin::kTopCamHeight) / std::tan(0.5 * fovy_rad);
  const double dx_c = (u_512 - 0.5 * static_cast<double>(so101_kin::kTopCamWidth)) / f_px;
  const double dy_c = (0.5 * static_cast<double>(so101_kin::kTopCamHeight) - v_512) / f_px;
  Vec3 ray_c = {dx_c, dy_c, -1.0};
  Vec3 ray_w = mat3_mul_vec(so101_kin::kTopCamXmat, ray_c);
  double n = std::max(norm3(ray_w), 1e-9);
  ray_w = scale3(ray_w, 1.0 / n);
  if (std::fabs(ray_w[2]) < 1e-6) return false;
  double t = (plane_z - so101_kin::kTopCamPos[2]) / ray_w[2];
  out_x = so101_kin::kTopCamPos[0] + t * ray_w[0];
  out_y = so101_kin::kTopCamPos[1] + t * ray_w[1];
  return true;
}

inline double image_angle_to_world_yaw(double u_512, double v_512, double angle_deg, double plane_z) {
  double ang = angle_deg * (kPi / 180.0);
  double x0 = 0.0, y0 = 0.0, x1 = 0.0, y1 = 0.0;
  unproject_top_cam_uv_to_world_xy(u_512, v_512, plane_z, x0, y0);
  unproject_top_cam_uv_to_world_xy(u_512 + 20.0 * std::cos(ang), v_512 + 20.0 * std::sin(ang), plane_z, x1, y1);
  return std::atan2(y1 - y0, x1 - x0);
}

inline double choose_topdown_jaw_yaw(double tx, double ty, double cube_yaw) {
  double phi = std::atan2(ty - so101_kin::kShoulderXY[1], tx - so101_kin::kShoulderXY[0]);
  double pref = phi - 0.5 * kPi;
  double best_c = cube_yaw;
  double best_d = 1e9;
  for (int k = 0; k < 4; ++k) {
    double c = cube_yaw + static_cast<double>(k) * (0.5 * kPi);
    double d = std::fabs(std::atan2(std::sin(c - pref), std::cos(c - pref)));
    if (d < best_d) {
      best_d = d;
      best_c = c;
    }
  }
  return best_c;
}

// ---------- Fast 5x5 SPD Cholesky Solver for Damped Least-Squares LM Step ----------
// Exact identity: J^T (J J^T + lambda^2 I_6)^-1 e == (J^T J + lambda^2 I_5)^-1 J^T e
inline bool solve_spd_5x5(const double A[5][5], const double b[5], Vec5& x) {
  double L[5][5] = {};
  for (int i = 0; i < 5; ++i) {
    for (int j = 0; j <= i; ++j) {
      double s = A[i][j];
      for (int k = 0; k < j; ++k) s -= L[i][k] * L[j][k];
      if (i == j) {
        if (s <= 1e-18) return false;
        L[i][j] = std::sqrt(s);
      } else {
        L[i][j] = s / L[j][j];
      }
    }
  }
  double y[5] = {};
  for (int i = 0; i < 5; ++i) {
    double s = b[i];
    for (int k = 0; k < i; ++k) s -= L[i][k] * y[k];
    y[i] = s / L[i][i];
  }
  for (int i = 4; i >= 0; --i) {
    double s = y[i];
    for (int k = i + 1; k < 5; ++k) s -= L[k][i] * x[k];
    x[i] = s / L[i][i];
  }
  return true;
}

// ---------- Damped LM 5-DoF IK ----------
inline IkSolveResult solve_arm_pose(const Vec3& pos_world,
                                    const Vec5* q_seed,
                                    double tilt_deg,
                                    bool has_closing_yaw,
                                    double closing_yaw_rad,
                                    bool apply_jaw_center_offset = true,
                                    int max_iters = 220,
                                    double pos_tol_m = 0.0022,
                                    double ori_tol_rad = 0.07) {
  Vec3 pos_des = pos_world;
  double phi = std::atan2(pos_des[1] - so101_kin::kShoulderXY[1], pos_des[0] - so101_kin::kShoulderXY[0]);
  double tilt = tilt_deg * (kPi / 180.0);
  Vec3 a_des = {std::cos(phi) * std::sin(tilt), std::sin(phi) * std::sin(tilt), -std::cos(tilt)};
  a_des = scale3(a_des, 1.0 / std::max(norm3(a_des), 1e-12));

  bool use_z_des = false;
  Vec3 z_des = {0.0, 0.0, 0.0};
  if (has_closing_yaw) {
    Vec3 zd = {std::cos(closing_yaw_rad), std::sin(closing_yaw_rad), 0.0};
    zd = sub3(zd, scale3(a_des, dot3(zd, a_des)));
    double nz = norm3(zd);
    if (nz > 1e-6) {
      z_des = scale3(zd, 1.0 / nz);
      use_z_des = true;
      if (apply_jaw_center_offset) {
        pos_des = add3(pos_des, scale3(z_des, so101_kin::kJawZEeOffset));
      }
    }
  }

  constexpr double kRollGuess = -0.5 * kPi;
  std::vector<Vec5> seeds;
  seeds.reserve(6);
  if (q_seed != nullptr) {
    seeds.push_back(*q_seed);
  }
  seeds.push_back({phi, -0.55, 0.75, 1.10, kRollGuess});
  seeds.push_back({phi, -1.10, 0.90, 1.30, kRollGuess});
  seeds.push_back({phi,  0.15, 0.65, 0.85, kRollGuess});
  seeds.push_back({phi, -0.25, 0.45, 1.25, 0.0});
  seeds.push_back({phi,  0.45, -0.30, 1.35, kRollGuess});

  IkSolveResult best;
  best.q = seeds[0];
  constexpr double kLambda2 = 0.018 * 0.018;
  constexpr double kRotW = 0.30;

  for (const auto& seed : seeds) {
    Vec5 q = clamp_q5(seed);
    bool has_valid = false;
    IkSolveResult valid_best;
    int polish_left = 0;
    for (int it = 0; it < max_iters; ++it) {
      FkJacResult fk = fk_and_jac_so101(q);
      Vec3 e_pos = sub3(pos_des, fk.pos);
      Vec3 cur_ax = mat3_col(fk.rot, 0);
      double dot_ax = clamp_d(dot3(cur_ax, a_des), -1.0, 1.0);
      double o_err = std::acos(dot_ax);

      Vec3 e_rot;
      bool ori_ok = false;
      if (use_z_des) {
        Vec3 e_tilt = cross3(cur_ax, a_des);
        if (dot_ax < 0.0) e_tilt = {0.0, 1.0, 0.0};
        Vec3 cur_z = mat3_col(fk.rot, 2);
        double yaw_err = dot3(cross3(cur_z, z_des), a_des);
        if (dot3(cur_z, z_des) < -0.5) {
          double sgn = (std::fabs(yaw_err) > 1e-4) ? (yaw_err > 0.0 ? 1.0 : -1.0) : 1.0;
          yaw_err = sgn;
        }
        e_rot = add3(e_tilt, scale3(a_des, 0.55 * yaw_err));
        double z_ang = std::acos(clamp_d(dot3(cur_z, z_des), -1.0, 1.0));
        ori_ok = (o_err <= ori_tol_rad) && (z_ang <= 0.14);
      } else {
        e_rot = cross3(cur_ax, a_des);
        if (dot_ax < 0.0) e_rot = {0.0, 1.0, 0.0};
        ori_ok = (o_err <= ori_tol_rad);
      }

      double p_err = norm3(e_pos);
      if (p_err <= pos_tol_m && ori_ok) {
        if (!has_valid || (p_err < valid_best.pos_err_m && o_err <= 0.055)) {
          valid_best = {true, q, p_err, o_err};
          if (!has_valid) polish_left = 20;
          has_valid = true;
        }
        if (p_err <= 0.00075) {
          return valid_best;
        }
      }
      if (has_valid) {
        if (polish_left <= 0) return valid_best;
        --polish_left;
      }
      if (p_err + 0.05 * o_err < best.pos_err_m + 0.05 * best.ori_err_rad) {
        best = {false, q, p_err, o_err};
      }

      // Build 6x5 J and 6x1 err -> normal equations (J^T J + lambda^2 I_5) dq = J^T err
      // During post-convergence polish, tighten position to <0.8 mm while keeping jaws upright.
      const double rot_w = has_valid ? 0.14 : kRotW;
      double J[6][5];
      double err[6] = {e_pos[0], e_pos[1], e_pos[2], rot_w * e_rot[0], rot_w * e_rot[1], rot_w * e_rot[2]};
      for (int c = 0; c < 5; ++c) {
        J[0][c] = fk.jacp[0][c];
        J[1][c] = fk.jacp[1][c];
        J[2][c] = fk.jacp[2][c];
        J[3][c] = rot_w * fk.jacr[0][c];
        J[4][c] = rot_w * fk.jacr[1][c];
        J[5][c] = rot_w * fk.jacr[2][c];
      }
      double A[5][5];
      double rhs[5];
      for (int i = 0; i < 5; ++i) {
        double rs = 0.0;
        for (int r = 0; r < 6; ++r) rs += J[r][i] * err[r];
        rhs[i] = rs;
        for (int j = 0; j <= i; ++j) {
          double s = 0.0;
          for (int r = 0; r < 6; ++r) s += J[r][i] * J[r][j];
          if (i == j) s += kLambda2;
          A[i][j] = s;
          A[j][i] = s;
        }
      }

      Vec5 dq = {0, 0, 0, 0, 0};
      if (!solve_spd_5x5(A, rhs, dq)) break;

      double step = 0.0;
      for (int i = 0; i < 5; ++i) step = std::max(step, std::fabs(dq[i]));
      if (step > 0.16) {
        double sc = 0.16 / step;
        for (int i = 0; i < 5; ++i) dq[i] *= sc;
      }
      for (int i = 0; i < 5; ++i) q[i] += dq[i];
      q = clamp_q5(q);
    }
    if (has_valid) return valid_best;
  }
  return best;
}

// ---------- Multi-Seed / Multi-Tilt Robust IK ----------
inline RobustIkResult solve_robust_ik(const Vec3& target_xyz,
                                      const std::vector<Vec5>& q_seeds,
                                      const std::vector<double>& tilts,
                                      bool has_closing_yaw,
                                      double closing_yaw_rad,
                                      bool allow_free_yaw_fallback = false) {
  double pan_tgt = clamp_d(
      std::atan2(target_xyz[1] - so101_kin::kShoulderXY[1], target_xyz[0] - so101_kin::kShoulderXY[0]),
      -1.5, 1.5);
  Vec5 q_pan = {pan_tgt, -1.05, 0.95, 1.25, 0.0};
  Vec5 q_pan_near = {pan_tgt, -1.35, 1.25, 1.15, 0.0};

  // Seed pointer list: nullptr (default seeds only), q_pan, q_pan_near, user q_seeds...
  std::vector<const Vec5*> all_seeds;
  all_seeds.reserve(3 + q_seeds.size());
  all_seeds.push_back(nullptr);
  all_seeds.push_back(&q_pan);
  all_seeds.push_back(&q_pan_near);
  for (const auto& qs : q_seeds) all_seeds.push_back(&qs);

  std::vector<std::pair<bool, double>> yaw_cands;
  yaw_cands.push_back({has_closing_yaw, closing_yaw_rad});
  if (allow_free_yaw_fallback && has_closing_yaw) {
    yaw_cands.push_back({false, 0.0});
  }

  for (const auto& yc : yaw_cands) {
    for (double tc : tilts) {
      for (const Vec5* qs : all_seeds) {
        IkSolveResult r = solve_arm_pose(target_xyz, qs, tc, yc.first, yc.second);
        if (r.ok) {
          return {true, r.q, tc, yc.first, yc.second};
        }
      }
    }
  }
  return {false, {0, 0, 0, 0, 0}, tilts.empty() ? 0.0 : tilts[0], has_closing_yaw, closing_yaw_rad};
}

// ---------- Smooth Cosine Resampling & Cartesian 5-DoF Interpolation ----------
inline std::vector<Vec5> cosine_joint_seg(const Vec5& qa, const Vec5& qb,
                                          double max_vel_rad_s = 1.35, int min_steps = 6) {
  double max_dq = 0.0;
  for (int i = 0; i < 5; ++i) max_dq = std::max(max_dq, std::fabs(qb[i] - qa[i]));
  if (max_dq < 1e-4) return {qb};
  int n = std::max(min_steps, static_cast<int>(std::ceil(max_dq / (std::max(max_vel_rad_s, 0.2) * so101_kin::kControlDtS))));
  std::vector<Vec5> out;
  out.reserve(static_cast<size_t>(n));
  for (int i = 0; i < n; ++i) {
    double u = (n > 1) ? (static_cast<double>(i) / static_cast<double>(n - 1)) : 1.0;
    double w = 0.5 * (1.0 - std::cos(kPi * u));
    Vec5 q;
    for (int j = 0; j < 5; ++j) q[j] = qa[j] + w * (qb[j] - qa[j]);
    out.push_back(q);
  }
  return out;
}

inline std::vector<Vec5> resample_waypoints_cosine(const std::vector<Vec5>& wps,
                                                   double max_joint_vel_rad_s,
                                                   double control_dt_s,
                                                   double max_joint_acc_rad_s2 = 5.0) {
  if (wps.size() <= 1) return wps;
  size_t m = wps.size() - 1;
  std::vector<double> seg_max_delta(m, 0.0);
  std::vector<double> cum_s(m + 1, 0.0);
  for (size_t i = 0; i < m; ++i) {
    double d = 0.0;
    for (int j = 0; j < 5; ++j) d = std::max(d, std::fabs(wps[i + 1][j] - wps[i][j]));
    seg_max_delta[i] = d;
    cum_s[i + 1] = cum_s[i] + d;
  }
  double total_s = cum_s.back();
  if (total_s < 1e-8) return {wps[0]};

  double vel_dur = (kPi / 2.0) * total_s / std::max(max_joint_vel_rad_s, 0.05);
  double acc_dur = std::sqrt(0.5 * (kPi * kPi) * total_s / std::max(max_joint_acc_rad_s2, 0.2));
  double min_dur = std::max(vel_dur, acc_dur);
  int num_steps = std::max(2, static_cast<int>(std::ceil(min_dur / std::max(control_dt_s, 1e-3))));

  std::vector<Vec5> out;
  out.reserve(static_cast<size_t>(num_steps + 1));
  out.push_back(wps[0]);
  for (int step_idx = 1; step_idx <= num_steps; ++step_idx) {
    double alpha = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(step_idx) / static_cast<double>(num_steps)));
    double s_query = alpha * total_s;
    auto it = std::upper_bound(cum_s.begin(), cum_s.end(), s_query);
    int seg_idx = static_cast<int>(it - cum_s.begin()) - 1;
    seg_idx = std::max(0, std::min(seg_idx, static_cast<int>(m) - 1));
    double ds = seg_max_delta[static_cast<size_t>(seg_idx)];
    double local_u = (ds > 1e-12) ? ((s_query - cum_s[static_cast<size_t>(seg_idx)]) / ds) : 0.0;
    local_u = clamp_d(local_u, 0.0, 1.0);
    Vec5 q;
    for (int j = 0; j < 5; ++j) {
      q[j] = (1.0 - local_u) * wps[static_cast<size_t>(seg_idx)][j] +
             local_u * wps[static_cast<size_t>(seg_idx) + 1][j];
    }
    out.push_back(q);
  }
  return out;
}

inline bool interpolate_cartesian_5dof(const Vec3& p_start, const Vec3& p_end,
                                       const Vec5& q_start,
                                       double tilt_start, double tilt_end,
                                       bool has_closing_yaw, double closing_yaw_rad,
                                       int n_knots, double max_joint_vel,
                                       std::vector<Vec5>& out_seg) {
  std::vector<Vec5> wps;
  wps.reserve(static_cast<size_t>(n_knots + 1));
  wps.push_back(q_start);
  Vec5 q_prev = q_start;
  for (int k = 1; k <= n_knots; ++k) {
    double alpha = static_cast<double>(k) / static_cast<double>(n_knots);
    Vec3 p = {
        (1.0 - alpha) * p_start[0] + alpha * p_end[0],
        (1.0 - alpha) * p_start[1] + alpha * p_end[1],
        (1.0 - alpha) * p_start[2] + alpha * p_end[2],
    };
    double tilt = (1.0 - alpha) * tilt_start + alpha * tilt_end;
    IkSolveResult r = solve_arm_pose(p, &q_prev, tilt, has_closing_yaw, closing_yaw_rad, true);
    if (!r.ok) return false;
    wps.push_back(r.q);
    q_prev = r.q;
  }
  out_seg = resample_waypoints_cosine(wps, max_joint_vel, so101_kin::kControlDtS);
  return true;
}

inline void append_arm_segment(std::vector<float>& traj_flat, const std::vector<Vec5>& seg,
                               double grip_rad, size_t start_idx = 0) {
  for (size_t i = start_idx; i < seg.size(); ++i) {
    for (int j = 0; j < 5; ++j) traj_flat.push_back(static_cast<float>(seg[i][j]));
    traj_flat.push_back(static_cast<float>(grip_rad));
  }
}

inline void append_single_pose(std::vector<float>& traj_flat, const Vec5& q_arm, double grip_rad) {
  for (int j = 0; j < 5; ++j) traj_flat.push_back(static_cast<float>(q_arm[j]));
  traj_flat.push_back(static_cast<float>(grip_rad));
}

inline void append_gripper_ramp(std::vector<float>& traj_flat, const Vec5& q_arm,
                                double g_start, double g_end, int n_steps, int hold_steps) {
  for (int k = 1; k <= n_steps; ++k) {
    double a = 0.5 * (1.0 - std::cos(kPi * static_cast<double>(k) / static_cast<double>(n_steps)));
    double g = (1.0 - a) * g_start + a * g_end;
    append_single_pose(traj_flat, q_arm, g);
  }
  for (int h = 0; h < hold_steps; ++h) {
    append_single_pose(traj_flat, q_arm, g_end);
  }
}

inline double get_support_base_z(const std::string& support_container) {
  if (support_container == "blue bowl") return so101_kin::kSupportBaseBowl;
  if (support_container == "white plate") return so101_kin::kSupportBasePlate;
  if (support_container == "cardboard box") return so101_kin::kSupportBaseBox;
  return so101_kin::kSupportBaseTable;
}

// ---------- Full Atomic Skill Trajectory Planner ----------
inline GeoIkPlanResult plan_geo_ik_skill_trajectory_single(const float q_curr_6d[6],
                                                           const std::string& skill_op,
                                                           const std::string& target_label,
                                                           double u_512,
                                                           double v_512,
                                                           double rect_angle_deg,
                                                           const std::string& support_container,
                                                           int dwell_steps = 5) {
  GeoIkPlanResult res;
  Vec5 q_curr_arm = {q_curr_6d[0], q_curr_6d[1], q_curr_6d[2], q_curr_6d[3], q_curr_6d[4]};
  EePose ee_curr = fk_so101(q_curr_arm);

  if (skill_op == "pick") {
    double base_z = get_support_base_z(support_container);
    double plane_z = base_z + so101_kin::kCubeCentroidZOffset;
    double tx = 0.0, ty = 0.0;
    if (!unproject_top_cam_uv_to_world_xy(u_512, v_512, plane_z, tx, ty)) {
      res.err_msg = "unproject failed";
      return res;
    }
    tx = clamp_d(tx, 0.095, 0.275);
    ty = clamp_d(ty, -0.205, 0.205);
    double world_yaw = image_angle_to_world_yaw(u_512, v_512, rect_angle_deg, plane_z);
    double pick_yaw = choose_topdown_jaw_yaw(tx, ty, world_yaw);

    bool is_box = (support_container == "cardboard box");
    double r_tgt = std::hypot(tx - so101_kin::kShoulderXY[0], ty - so101_kin::kShoulderXY[1]);
    double z_pre = is_box ? so101_kin::kZBoxHover : so101_kin::kZBowlHover;
    double z_grasp = so101_kin::kZGrasp + base_z;
    double z_lift = is_box
                        ? so101_kin::kZPickBoxLift
                        : ((support_container != "table") ? so101_kin::kZPickBowlLift : so101_kin::kZPickLift);

    double tilt_pre_pref = is_box ? so101_kin::kBoxHoverTiltDeg
                                  : (r_tgt < 0.145 ? 0.0 : so101_kin::kBowlHoverTiltDeg);
    RobustIkResult ik_pre = solve_robust_ik(
        {tx, ty, z_pre}, {q_curr_arm},
        {tilt_pre_pref, 0.0, 8.0, 15.0, 22.0, -8.0, 28.0},
        true, pick_yaw, true);
    if (!ik_pre.ok) {
      res.err_msg = "pick pre_grasp IK failed";
      return res;
    }

    RobustIkResult ik_g = solve_robust_ik(
        {tx, ty, z_grasp}, {ik_pre.q, q_curr_arm},
        {0.0, 6.0, 12.0, -6.0, 18.0, -12.0, 24.0},
        true, pick_yaw, true);
    if (!ik_g.ok) {
      res.err_msg = "pick grasp IK failed";
      return res;
    }

    double tilt_lift_pref = is_box ? so101_kin::kBoxHoverTiltDeg
                                   : (r_tgt < 0.145 ? 0.0 : so101_kin::kPickLiftTiltDeg);
    RobustIkResult ik_l = solve_robust_ik(
        {tx, ty, z_lift}, {ik_pre.q, ik_g.q},
        {tilt_lift_pref, 10.0, 0.0, 18.0, -8.0, 24.0},
        true, pick_yaw, true);
    if (!ik_l.ok) {
      res.err_msg = "pick lift IK failed";
      return res;
    }

    std::vector<float> traj;
    traj.reserve(80 * 6);
    double dist_xy = std::hypot(tx - ee_curr.pos[0], ty - ee_curr.pos[1]);
    Vec5 q_cursor = q_curr_arm;

    // High transit clearance if far and currently low
    if (dist_xy > 0.055 && ee_curr.pos[2] < 0.105) {
      Vec5 q_up = q_cursor;
      q_up[1] = std::min(q_up[1], -1.10);
      q_up[2] = clamp_d(q_up[2], 0.55, 0.90);
      auto seg_up = cosine_joint_seg(q_cursor, q_up, 1.4, 8);
      append_arm_segment(traj, seg_up, so101_kin::kGripOpen, 0);
      q_cursor = q_up;
    }

    // Midpoint transit over 5.4 cm cardboard box when crossing tabletop
    if (dist_xy > 0.080) {
      double mx = 0.5 * (ee_curr.pos[0] + tx);
      double my = 0.5 * (ee_curr.pos[1] + ty);
      IkSolveResult ik_m = solve_arm_pose({mx, my, 0.125}, &q_cursor, 14.0, true, pick_yaw);
      if (ik_m.ok) {
        auto seg_m = cosine_joint_seg(q_cursor, ik_m.q, 1.45, 8);
        append_arm_segment(traj, seg_m, so101_kin::kGripOpen, traj.empty() ? 0 : 1);
        q_cursor = ik_m.q;
      }
    }

    auto seg_to_pre = cosine_joint_seg(q_cursor, ik_pre.q, 1.35, 8);
    append_arm_segment(traj, seg_to_pre, so101_kin::kGripOpen, traj.empty() ? 0 : 1);

    // Vertical descent PRE -> GRASP
    std::vector<Vec5> seg_desc;
    if (!interpolate_cartesian_5dof({tx, ty, z_pre}, {tx, ty, z_grasp}, ik_pre.q,
                                    ik_pre.tilt_deg, ik_g.tilt_deg, true, pick_yaw, 7, 0.90, seg_desc)) {
      seg_desc = cosine_joint_seg(ik_pre.q, ik_g.q, 0.90, 10);
    }
    append_arm_segment(traj, seg_desc, so101_kin::kGripOpen, 1);
    Vec5 q_grasp_actual = seg_desc.back();

    // Gripper close ramp + mandatory 5-frame steady dwell before lifting
    append_gripper_ramp(traj, q_grasp_actual, so101_kin::kGripOpen, so101_kin::kGripClose, 6, dwell_steps);

    // Vertical lift GRASP -> SAFE_TRANSIT_REGION + 8-step steady hold
    std::vector<Vec5> seg_lift;
    if (!interpolate_cartesian_5dof({tx, ty, z_grasp}, {tx, ty, z_lift}, q_grasp_actual,
                                    ik_g.tilt_deg, ik_l.tilt_deg, true, pick_yaw, 8, 1.0, seg_lift)) {
      seg_lift = cosine_joint_seg(q_grasp_actual, ik_l.q, 1.0, 10);
    }
    append_arm_segment(traj, seg_lift, so101_kin::kGripClose, 1);
    Vec5 q_lift_actual = seg_lift.back();
    for (int h = 0; h < 8; ++h) {
      append_single_pose(traj, q_lift_actual, so101_kin::kGripClose);
    }

    res.ok = true;
    res.num_steps = static_cast<int>(traj.size() / 6);
    res.traj_flat = std::move(traj);
    res.tx = tx;
    res.ty = ty;
    res.plane_z = plane_z;
    res.yaw_deg = pick_yaw * (180.0 / kPi);
    return res;
  }

  // `place` skill
  bool is_box = (target_label == "cardboard box");
  bool is_table = (target_label == "table");
  bool is_plate = (target_label == "white plate");
  double plane_z = is_box ? so101_kin::kBoxCentroidZOffset
                          : (is_table ? 0.002 : (is_plate ? so101_kin::kPlateCentroidZOffset
                                                          : so101_kin::kBowlCentroidZOffset));
  double tx = 0.0, ty = 0.0;
  if (!unproject_top_cam_uv_to_world_xy(u_512, v_512, plane_z, tx, ty)) {
    res.err_msg = "unproject failed";
    return res;
  }
  tx = clamp_d(tx, 0.100, 0.270);
  ty = clamp_d(ty, -0.195, 0.195);
  double place_yaw = choose_topdown_jaw_yaw(tx, ty, 0.0);

  double z_pre = is_box ? so101_kin::kZBoxHover : std::max(so101_kin::kZBowlHover, 0.090);
  double tilt_pre_pref = is_box ? so101_kin::kBoxHoverTiltDeg : so101_kin::kBowlHoverTiltDeg;
  double z_place = is_box ? so101_kin::kZBoxPlace : (is_table ? so101_kin::kZTablePlace : so101_kin::kZBowlPlace);

  RobustIkResult ik_pre = solve_robust_ik(
      {tx, ty, z_pre}, {q_curr_arm},
      {tilt_pre_pref, 15.0, 0.0, 8.0, 22.0, 30.0, -8.0},
      true, place_yaw, true);
  if (!ik_pre.ok) {
    res.err_msg = "place pre_place IK failed";
    return res;
  }

  RobustIkResult ik_p = solve_robust_ik(
      {tx, ty, z_place}, {ik_pre.q, q_curr_arm},
      {0.0, 6.0, 12.0, 18.0, -6.0, 24.0},
      ik_pre.used_closing_yaw, ik_pre.closing_yaw_rad, true);
  if (!ik_p.ok) {
    res.err_msg = "place IK failed";
    return res;
  }

  double z_ret = std::max(z_pre, is_box ? 0.118 : 0.092);
  RobustIkResult ik_r = solve_robust_ik(
      {tx, ty, z_ret}, {ik_pre.q, ik_p.q},
      {ik_pre.tilt_deg, 15.0, 0.0, 22.0, 30.0},
      false, 0.0, true);
  Vec5 q_retreat = ik_r.ok ? ik_r.q : ik_pre.q;
  double tilt_ret = ik_r.ok ? ik_r.tilt_deg : ik_pre.tilt_deg;

  std::vector<float> traj;
  traj.reserve(80 * 6);
  Vec5 q_cursor = q_curr_arm;
  double dist_xy = std::hypot(tx - ee_curr.pos[0], ty - ee_curr.pos[1]);
  if (dist_xy > 0.055) {
    double mx = 0.5 * (ee_curr.pos[0] + tx);
    double my = 0.5 * (ee_curr.pos[1] + ty);
    IkSolveResult ik_m = solve_arm_pose({mx, my, 0.130}, nullptr, 16.0, false, 0.0);
    if (ik_m.ok) {
      auto seg_m = cosine_joint_seg(q_cursor, ik_m.q, 1.25, 8);
      append_arm_segment(traj, seg_m, so101_kin::kGripClose, 0);
      q_cursor = ik_m.q;
    }
  }

  auto seg_to_pre = cosine_joint_seg(q_cursor, ik_pre.q, 1.25, 8);
  append_arm_segment(traj, seg_to_pre, so101_kin::kGripClose, traj.empty() ? 0 : 1);

  std::vector<Vec5> seg_desc;
  if (!interpolate_cartesian_5dof({tx, ty, z_pre}, {tx, ty, z_place}, ik_pre.q,
                                  ik_pre.tilt_deg, ik_p.tilt_deg,
                                  ik_pre.used_closing_yaw, ik_pre.closing_yaw_rad,
                                  8, 0.80, seg_desc)) {
    seg_desc = cosine_joint_seg(ik_pre.q, ik_p.q, 0.80, 10);
  }
  append_arm_segment(traj, seg_desc, so101_kin::kGripClose, 1);
  Vec5 q_place_actual = seg_desc.back();
  for (int h = 0; h < 2; ++h) {
    append_single_pose(traj, q_place_actual, so101_kin::kGripClose);
  }

  append_gripper_ramp(traj, q_place_actual, so101_kin::kGripClose, so101_kin::kGripOpen, 6, 2);

  std::vector<Vec5> seg_ret;
  if (!interpolate_cartesian_5dof({tx, ty, z_place}, {tx, ty, z_ret}, q_place_actual,
                                  ik_p.tilt_deg, tilt_ret, false, 0.0, 6, 1.10, seg_ret)) {
    seg_ret = cosine_joint_seg(q_place_actual, q_retreat, 1.10, 8);
  }
  append_arm_segment(traj, seg_ret, so101_kin::kGripOpen, 1);
  Vec5 q_ret_actual = seg_ret.back();
  for (int h = 0; h < 8; ++h) {
    append_single_pose(traj, q_ret_actual, so101_kin::kGripOpen);
  }

  res.ok = true;
  res.num_steps = static_cast<int>(traj.size() / 6);
  res.traj_flat = std::move(traj);
  res.tx = tx;
  res.ty = ty;
  res.plane_z = plane_z;
  res.yaw_deg = place_yaw * (180.0 / kPi);
  return res;
}

// Top-level entry with subtle radial nudge fallback if target sits right on 5-DoF reach boundary
inline GeoIkPlanResult plan_geo_ik_skill_trajectory(const float q_curr_6d[6],
                                                    const std::string& skill_op,
                                                    const std::string& target_label,
                                                    double u_512,
                                                    double v_512,
                                                    double rect_angle_deg,
                                                    const std::string& support_container,
                                                    int dwell_steps = 5) {
  GeoIkPlanResult first = plan_geo_ik_skill_trajectory_single(
      q_curr_6d, skill_op, target_label, u_512, v_512, rect_angle_deg, support_container, dwell_steps);
  if (first.ok) return first;

  // Subtle image-space radial nudge toward workspace center (256, 256)
  double du = 256.0 - u_512;
  double dv = 256.0 - v_512;
  double n = std::max(std::hypot(du, dv), 1.0);
  const double nudges[4] = {12.0, -12.0, 24.0, -24.0};
  for (double step_px : nudges) {
    double cu = clamp_d(u_512 + step_px * du / n, 40.0, 472.0);
    double cv = clamp_d(v_512 + step_px * dv / n, 40.0, 472.0);
    GeoIkPlanResult alt = plan_geo_ik_skill_trajectory_single(
        q_curr_6d, skill_op, target_label, cu, cv, rect_angle_deg, support_container, dwell_steps);
    if (alt.ok) return alt;
  }
  return first;
}

}  // namespace geo_ik
