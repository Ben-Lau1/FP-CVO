#include "detail/fp_kernel_sum_ablation_20261023/ablation.hpp"
#include "detail/endpoint_evidence_gpu_full_kitti_20261010/mode.hpp"
// Phase-0 probe for a per-query normalized conditional surface kernel.
// One pose and one likelihood-derived objective are optimized; GCVO/GICP
// estimates are never fused, selected, averaged, or used as fallback outputs.
#define main surface_factor_probe_base_main
#include "detail/surface_factor_probe.cpp"
#undef main

#include <small_gicp/registration/reduction_omp.hpp>
#include <small_gicp/registration/registration.hpp>
#include <Eigen/Eigenvalues>
#include <chrono>
#include <unordered_map>
#ifdef GCVO_SPLIT_BUDGET_20261008
#include "detail/split_budget_adapter_20261008.hpp"
#if !defined(GCVO_FPN_THREE_DIMENSIONAL_SYSTEM) || defined(GCVO_GPU_FUSED_SYSTEM)
#error "split budget reference requires the frozen three-dimensional CPU backend"
#endif
#endif
#ifdef GCVO_FP_EXACT_PROFILE_20261007
#include "detail/fp_exact_profile_native_20261007.hpp"
#if !defined(GCVO_FPN_THREE_DIMENSIONAL_SYSTEM) || defined(GCVO_GPU_FUSED_SYSTEM)
#error "exact finite disc is an isolated three-dimensional CPU reference"
#endif
#endif
#if defined(GCVO_FRESH_AUXILIARY_FULL_OWNER_PROMOTION_20261006) && \
    !defined(GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006)
#error "FULL owner promotion preservation requires the isolated verified fresh-auxiliary solver"
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
#include "detail/fresh_auxiliary_normal_20261006.hpp"
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || \
    !defined(GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006) || \
    !defined(GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006) || \
    defined(GCVO_SUPPORT_SAFE_EAGER_ANCHOR_20261006) || defined(GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006) || \
    defined(GCVO_LAGGED_NATIVE_NORMAL_20261006) || defined(GCVO_TANGENT_CURVATURE_SOLVER_20261006)
#error "fresh auxiliary solver requires isolated lazy FULL ownership and verified mixed-normal backend"
#endif
#endif
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
#include "detail/tangent_curvature_solver_20261006.hpp"
#if !defined(GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006) || !defined(GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006) || \
    !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || defined(GCVO_MRFPN_COMMON_DIRECTION_SCALE) || \
    defined(GCVO_MRFPN_FORWARD_ONLY) || defined(GCVO_MRFPN_REVERSE_ONLY)
#error "tangent mixture proposal requires the original symmetric deferred native-H solver"
#endif
#endif
#ifdef GCVO_PROFILE_NATIVE_SOLVE_NVTX_20261006
#include "detail/native_solve_nvtx_20261006.hpp"
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
#include "detail/support_safe_radius_solver_20261006.hpp"
#if !defined(GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006) || !defined(GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006) || \
    !defined(GCVO_REUSE_ACCEPTED_SYSTEM) || !defined(GCVO_GPU_DEVICE_POSE) || !defined(GCVO_GPU_BIDIRECTIONAL_BATCH)
#error "support-safe controller requires original accepted-full intrinsic scale-warm path"
#endif
#endif
#if defined(GCVO_SUPPORT_SAFE_EAGER_ANCHOR_20261006) && !defined(GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006)
#error "eager anchor ownership requires the verified support-safe original-normal controller"
#endif
#if defined(GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006) && \
    (!defined(GCVO_SUPPORT_SAFE_EAGER_ANCHOR_20261006) || !defined(GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006))
#error "deferred certificates require verified private retention and the original eager anchor policy"
#endif
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
#include "detail/native_radius_fine_trace_20261006.hpp"
#if !defined(GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006) || !defined(GCVO_REUSE_ACCEPTED_SYSTEM)
#error "native radius trace requires the isolated original-normal scale-warm solver"
#endif
#endif
#ifdef GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006
#include "detail/rejected_displacement_radius_20261006.hpp"
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || !defined(GCVO_COARSE_DENSE_CORRECTOR_20261005) || \
    defined(GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005) || defined(GCVO_TRUST_SCORE_BROYDEN) || \
    defined(GCVO_TRUST_NORMAL_FLOW) || defined(GCVO_TRUST_SCORE_SR1) || defined(GCVO_TRUST_SECANT_CALIBRATION) || \
    defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
    defined(GCVO_LAGGED_NATIVE_NORMAL_20261006) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_AFFINE_ANCHORED_SOLVER_20261006)
#error "step-relative rejection is an isolated original-normal scale-warm solver"
#endif
#endif
#if defined(GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006) && !defined(GCVO_LAGGED_NATIVE_NORMAL_20261006)
#error "certificate-only normal scheduling needs the isolated lagged-native solver"
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
#include "detail/lagged_native_normal_20261006.hpp"
#if !defined(GCVO_GPU_NATIVE_SCORE_ONLY_20261005) || !defined(GCVO_COARSE_DENSE_CORRECTOR_20261005) || \
    !defined(GCVO_COARSE_MOMENT_AGGREGATION_20261005) || !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || \
    !defined(GCVO_REUSE_ACCEPTED_SYSTEM) || !defined(GCVO_GPU_BIDIRECTIONAL_BATCH) || \
    !defined(GCVO_GPU_DEVICE_POSE) || defined(GCVO_TRUST_SCORE_BROYDEN) || defined(GCVO_TRUST_NORMAL_FLOW) || \
    defined(GCVO_TRUST_SCORE_SR1) || defined(GCVO_TRUST_SECANT_CALIBRATION) || \
    defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
    defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
    defined(GCVO_MRFPN_COMMON_DIRECTION_SCALE) || defined(GCVO_MRFPN_FORWARD_ONLY) || \
    defined(GCVO_MRFPN_REVERSE_ONLY) || defined(GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005)
#error "lagged native normal is an isolated measured-score intrinsic solver"
#endif
#endif
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
#include "detail/fine_radius_handoff_20261005.hpp"
#if !defined(GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004) || !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || \
    defined(GCVO_TRUST_SCORE_SR1) || defined(GCVO_TRUST_SCORE_BROYDEN) || defined(GCVO_TRUST_NORMAL_FLOW) || \
    defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
#error "fine radius handoff is isolated original-normal, within-pair intrinsic continuation"
#endif
#endif
#ifdef GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005
#include "detail/capture_rejection_interpolation_20261005.hpp"
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || defined(GCVO_TRUST_SCORE_SR1) || \
    defined(GCVO_TRUST_SCORE_BROYDEN) || defined(GCVO_TRUST_NORMAL_FLOW) || \
    defined(GCVO_TRUST_SECANT_CALIBRATION) || defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL)
#error "rejection interpolation is an isolated original-normal capture proposal"
#endif
#endif
#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
#include <cstring>
#include <memory>
#endif
#ifdef GCVO_SAMPLING_TERMINAL_CONSISTENCY_20261003
#include "detail/sampling_terminal_consistency_20261003.hpp"
#endif
#ifdef GCVO_TRUST_SCORE_SR1
#include "detail/secant_normal_model.hpp"
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || defined(GCVO_TRUST_SECANT_CALIBRATION)
#error "score SR1 needs the intrinsic trust region without scalar calibration"
#endif
#endif
#if defined(GCVO_TRUST_SCORE_SR1_STOP_AUDIT) && !defined(GCVO_TRUST_SCORE_SR1)
#error "score stop audit requires the score-SR1 proposal"
#endif
#ifdef GCVO_TRUST_SCORE_BROYDEN
#include "detail/score_broyden_model.hpp"
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || defined(GCVO_TRUST_SCORE_SR1) || \
    defined(GCVO_TRUST_SECANT_CALIBRATION) || defined(GCVO_TRUST_NORMAL_FLOW) || \
    defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_GPU_ENERGY_TRIAL)
#error "score Broyden is an independent intrinsic normal-score proposal experiment"
#endif
#endif
#ifdef GCVO_MOMENT_NATIVE_SCORE_20261005
#include "detail/moment_native_score_policy_20261005.hpp"
#if !defined(GCVO_TRUST_SCORE_BROYDEN) || !defined(GCVO_COARSE_DENSE_CORRECTOR_20261005) || \
    !defined(GCVO_COARSE_MOMENT_AGGREGATION_20261005) || !defined(GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004)
#error "moment native score is an isolated runtime-gated same-target moment-warm experiment"
#endif
#endif
#ifdef GCVO_MOMENT_SCORE_RESPONSE_TRACE_20261005
#include "detail/moment_score_response_trace_20261005.hpp"
#if !defined(GCVO_MOMENT_NATIVE_SCORE_20261005) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
#error "diagnostic score trace requires already computed full native systems"
#endif
#endif
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
#include "detail/moment_stop_cone_20261005.hpp"
#if !defined(GCVO_MOMENT_NATIVE_SCORE_20261005) || defined(GCVO_MOMENT_SCORE_RESPONSE_TRACE_20261005)
#error "moment stop cone requires the isolated native-score solver, without diagnostic trace"
#endif
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
#include "detail/normal_flow_compression.hpp"
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
#include "detail/coupled_normal_flow_model.hpp"
#endif
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || defined(GCVO_TRUST_SCORE_SR1) || \
    defined(GCVO_TRUST_SECANT_CALIBRATION) || defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
    defined(GCVO_GPU_ENERGY_TRIAL)
#error "normal-flow compression is an independent intrinsic-normal proposal experiment"
#endif
#endif
#ifdef GCVO_GPU_EXACT_KNN
#include "engine/gpu_exact_knn_backend.hpp"
#include <atomic>
#if !defined(GCVO_FPN_POSE_CACHE) || !defined(GCVO_PARALLEL_QUERIES)
#error "GPU KNN V3 path requires the frozen pose cache and parallel query reduction"
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
#error "GPU KNN and certified CPU KNN are mutually exclusive experiments"
#endif
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || !defined(GCVO_REUSE_ACCEPTED_SYSTEM) || \
    !defined(GCVO_GPU_DEVICE_POSE) || !defined(GCVO_GPU_BIDIRECTIONAL_BATCH) || \
    defined(GCVO_TRUST_SCORE_BROYDEN) || defined(GCVO_TRUST_NORMAL_FLOW) || \
    defined(GCVO_TRUST_SCORE_SR1) || defined(GCVO_TRUST_SECANT_CALIBRATION)
#error "cached trial normals preserve the original intrinsic trust-region trajectory only"
#endif
#endif
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
#include <map>
#endif

#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
#if !defined(GCVO_FPN_INTRINSIC_TRUST_REGION) || !defined(GCVO_REUSE_ACCEPTED_SYSTEM) || \
    !defined(GCVO_GPU_DEVICE_POSE) || !defined(GCVO_GPU_BIDIRECTIONAL_BATCH) || \
    defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_TRUST_SCORE_BROYDEN) || \
    defined(GCVO_TRUST_NORMAL_FLOW) || defined(GCVO_TRUST_SCORE_SR1) || \
    defined(GCVO_TRUST_SECANT_CALIBRATION) || defined(GCVO_MRFPN_COMMON_DIRECTION_SCALE) || \
    defined(GCVO_MRFPN_FORWARD_ONLY) || defined(GCVO_MRFPN_REVERSE_ONLY)
#error "device trial transaction preserves only the original symmetric intrinsic trust trajectory"
#endif
#endif

namespace {

constexpr double kChiSquare99HalfEnergy = 5.672433365;
#ifdef GCVO_MRFPN_ISOTROPIC_PRECISION
// Diagnostic: replace the anisotropic covariance precision with a scalar
// (trace/3) precision, keeping the same scale.
template <typename Covariance>
inline Eigen::Matrix3d scalar_precision_from_trace(const Covariance& covariance) {
  const double trace = covariance.template block<3, 3>(0, 0).trace();
  if (!(trace > 0.0)) return Eigen::Matrix3d::Zero();
  return (3.0 / trace) * Eigen::Matrix3d::Identity();
}
#endif
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
std::map<const small_gicp::PointCloud*,std::vector<double>> diagnostic_query_masses;
// Runtime intensity of the multiplicity-mass normalisation.  The extent-aware
// capture schedule turns it on only when the default coarse resolution
// degenerates; while it is false the accumulation below is arithmetically
// identical (unit masses) to the frozen path.
bool diagnostic_query_mass_enabled = false;
#ifdef GCVO_MRFPN_TRIM_QUERY_FRACTION
// Only the explicitly named capture-only diagnostic turns this off before
// the fine endpoint. Existing trim variants retain their original behavior.
bool diagnostic_query_trim_enabled = true;
double diagnostic_query_trim_fraction = GCVO_MRFPN_TRIM_QUERY_FRACTION;
#endif
template<class Raw,class Tree>
void register_diagnostic_mass(const small_gicp::PointCloud& cloud,const Raw& raw,const Tree& tree){
  auto& weights=diagnostic_query_masses[&cloud];weights.assign(cloud.size(),0.);
  for(const auto& point:raw){std::size_t index;double distance;tree.knn_search(point,1,&index,&distance);weights[index]+=1.;}
#ifdef GCVO_DIAGNOSTIC_CAPPED_MASS
  auto sorted=weights;std::sort(sorted.begin(),sorted.end());
  double cap=std::max(1.,sorted[sorted.size()/2]);
  for(auto& weight:weights)weight=std::min(weight,cap);
#endif
}
#endif

struct ConditionalSurfaceKernelFactor {
  struct Setting {
    int neighbors = 4;
    double temperature = 1.0;
  };

  explicit ConditionalSurfaceKernelFactor(const Setting& value)
      : setting(value), source_index(std::numeric_limits<std::size_t>::max()) {}

  template <typename TargetPointCloud, typename SourcePointCloud,
            typename TargetTree, typename CorrespondenceRejector>
  bool linearize(
      const TargetPointCloud& target,
      const SourcePointCloud& source,
      const TargetTree& target_tree,
      const Eigen::Isometry3d& transform,
      std::size_t source_index_value,
      const CorrespondenceRejector& rejector,
      Eigen::Matrix<double, 6, 6>* hessian,
      Eigen::Matrix<double, 6, 1>* gradient,
      double* error_value) {
    source_index = source_index_value;
    target_indices.clear();
    precisions.clear();
    const Eigen::Vector4d transformed =
        transform * small_gicp::traits::point(source, source_index);
    std::vector<std::size_t> indices(setting.neighbors);
    std::vector<double> squared_distances(setting.neighbors);
    const std::size_t count = target_tree.knn_search(
        transformed, setting.neighbors, indices.data(), squared_distances.data());
    std::vector<double> component_errors;
    std::vector<Eigen::Matrix<double, 4, 6>> jacobians;
    component_errors.reserve(count);
    jacobians.reserve(count);
    target_indices.reserve(count);
    precisions.reserve(count);

    for (std::size_t candidate = 0; candidate < count; ++candidate) {
      const std::size_t target_index = indices[candidate];
      if (rejector(target, source, transform, target_index, source_index,
                   squared_distances[candidate]))
        continue;
      const Eigen::Matrix4d covariance =
          small_gicp::traits::cov(target, target_index) +
          transform.matrix() *
              small_gicp::traits::cov(source, source_index) *
              transform.matrix().transpose();
      Eigen::Matrix4d precision = Eigen::Matrix4d::Zero();
      precision.block<3, 3>(0, 0) =
#ifdef GCVO_MRFPN_ISOTROPIC_PRECISION
          scalar_precision_from_trace(covariance);
#else
          covariance.block<3, 3>(0, 0).inverse();
#endif
      if (!precision.allFinite()) continue;
      const Eigen::Vector4d residual =
          small_gicp::traits::point(target, target_index) - transformed;
      Eigen::Matrix<double, 4, 6> jacobian =
          Eigen::Matrix<double, 4, 6>::Zero();
      jacobian.block<3, 3>(0, 0) =
          transform.linear() * small_gicp::skew(
                                   small_gicp::traits::point(source, source_index)
                                       .template head<3>());
      jacobian.block<3, 3>(0, 3) = -transform.linear();
      const double component_error =
          0.5 * residual.transpose() * precision * residual;
      if (!std::isfinite(component_error)) continue;
      target_indices.push_back(target_index);
      precisions.push_back(precision);
      component_errors.push_back(component_error);
      jacobians.push_back(jacobian);
    }
    if (target_indices.empty()) return false;

    const double minimum =
        *std::min_element(component_errors.begin(), component_errors.end());
    std::vector<double> posterior(component_errors.size());
    double partition = 0.0;
    for (std::size_t i = 0; i < component_errors.size(); ++i) {
      posterior[i] = std::exp(
          -(component_errors[i] - minimum) / setting.temperature);
      partition += posterior[i];
    }
    for (double& probability : posterior) probability /= partition;

    hessian->setZero();
    gradient->setZero();
    for (std::size_t i = 0; i < posterior.size(); ++i) {
      const Eigen::Vector4d residual =
          small_gicp::traits::point(target, target_indices[i]) - transformed;
      hessian->noalias() += posterior[i] * jacobians[i].transpose() *
                            precisions[i] * jacobians[i];
      gradient->noalias() += posterior[i] * jacobians[i].transpose() *
                             precisions[i] * residual;
    }
    *error_value = minimum - setting.temperature * std::log(
        partition / static_cast<double>(component_errors.size()));
    return true;
  }

  template <typename TargetPointCloud, typename SourcePointCloud>
  double error(const TargetPointCloud& target,
               const SourcePointCloud& source,
               const Eigen::Isometry3d& transform) const {
    if (target_indices.empty()) return 0.0;
    const Eigen::Vector4d transformed =
        transform * small_gicp::traits::point(source, source_index);
    double minimum = std::numeric_limits<double>::infinity();
    std::vector<double> components(target_indices.size());
    for (std::size_t i = 0; i < target_indices.size(); ++i) {
      const Eigen::Vector4d residual =
          small_gicp::traits::point(target, target_indices[i]) - transformed;
      components[i] = 0.5 * residual.transpose() * precisions[i] * residual;
      minimum = std::min(minimum, components[i]);
    }
    double partition = 0.0;
    for (double component : components)
      partition += std::exp(-(component - minimum) / setting.temperature);
    return minimum - setting.temperature * std::log(
        partition / static_cast<double>(components.size()));
  }

  bool inlier() const { return !target_indices.empty(); }

  Setting setting;
  std::size_t source_index;
  std::vector<std::size_t> target_indices;
  std::vector<Eigen::Matrix4d> precisions;
};

Run align_conditional(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const Eigen::Matrix4d& initial,
    double maximum_correspondence_distance,
    int neighbors,
    double temperature) {
  using Registration = small_gicp::Registration<
      ConditionalSurfaceKernelFactor, small_gicp::ParallelReductionOMP>;
  Registration registration;
  registration.point_factor.neighbors = neighbors;
  registration.point_factor.temperature = temperature;
  registration.rejector.max_dist_sq = maximum_correspondence_distance *
                                       maximum_correspondence_distance;
  registration.reduction.num_threads = 8;
  registration.optimizer.max_iterations = 20;
  Eigen::Isometry3d initial_isometry = Eigen::Isometry3d::Identity();
  initial_isometry.matrix() = initial;
  const auto result = registration.align(
      fixed, moving, fixed_tree, initial_isometry);
  return {result.T_target_source.matrix(), result.converged,
          static_cast<int>(result.iterations), result.num_inliers,
          result.error};
}

struct ConditionalSystem {
  Eigen::Matrix<double, 6, 6> hessian =
      Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  double error = 0.0;
  std::size_t queries = 0;
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  Eigen::Matrix<double,6,6> tangent_covariance=Eigen::Matrix<double,6,6>::Zero();
  bool tangent_available=false;
#endif
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
  // Expected squared point displacement induced by a tangent increment.
  // Unlike an identity LM shift, this metric gives rotation and translation
  // the same physical unit without changing the registration objective.
  Eigen::Matrix<double, 6, 6> motion_metric =
      Eigen::Matrix<double, 6, 6>::Zero();
#endif
};

#ifdef GCVO_GPU_EXACT_KNN
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
#if !defined(GCVO_GPU_FUSED_SYSTEM) || !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005)
#error "hybrid coarse frontend requires its fused GPU API"
#endif
struct CoarseAggregationInputs {
  fpn_gpu::CoarseAggregationSide fixed;
  fpn_gpu::CoarseAggregationSide moving;
};
#endif
struct GpuKnnPair {
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
  GpuKnnPair(const small_gicp::PointCloud& fixed_queries,
             const small_gicp::PointCloud& moving_queries,
             const CoarseAggregationInputs& candidates, int neighbors)
      : fused(fixed_queries, moving_queries, candidates.fixed, candidates.moving, neighbors) {}
#endif
  GpuKnnPair(const small_gicp::PointCloud& fixed_cloud,
             const small_gicp::PointCloud& moving_cloud,
             const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
             const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
             std::size_t fixed_queries, std::size_t moving_queries,
             int neighbors)
#ifdef GCVO_GPU_FUSED_SYSTEM
      : fused(fixed_cloud, moving_cloud, fixed_tree, moving_tree, neighbors) {}

  fpn_gpu::V3PoseSystem fused;
#else
      : fixed(fixed_tree, moving_queries, neighbors + 1),
        moving(moving_tree, fixed_queries, neighbors + 1) {}

  fpn_gpu::ExactKnnTree fixed;
  fpn_gpu::ExactKnnTree moving;
#endif
  std::atomic<std::size_t> queries{0};
  std::atomic<std::size_t> cpu_fallbacks{0};
  std::atomic<std::size_t> cpu_disagreements{0};
#ifdef GCVO_GPU_BLOCK_VALIDATE
  std::size_t block_validation_directions = 0;
  double block_validation_hessian_abs = 0.0;
  double block_validation_gradient_abs = 0.0;
  double block_validation_error_abs = 0.0;
#endif
#ifdef GCVO_GPU_DUAL_VALIDATE
  std::size_t dual_validation_systems = 0;
  double dual_validation_hessian_abs = 0.0;
  double dual_validation_gradient_abs = 0.0;
  double dual_validation_error_abs = 0.0;
#endif
};

#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
// Ownership ends at the current two-frame request. A reused buffer is NEVER
// an accepted support: the unchanged certificate/exact search still runs at
// every new pose. Identity and exact byte fingerprints guard input mutation.
struct WithinPairGpuContexts {
  using Cloud=small_gicp::PointCloud;
  using Tree=small_gicp::KdTree<Cloud>;
  struct Entry {
    const Cloud* fixed;const Cloud* moving;const Tree* ft;const Tree* mt;
    int neighbors;std::uint64_t fixed_hash,moving_hash;
    std::unique_ptr<GpuKnnPair> context;
  };
  std::vector<Entry> entries;
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
  fine_radius_handoff_20261005::Cache fine_radius_cache;
#endif
  static std::uint64_t fingerprint(const Cloud& cloud) {
    std::uint64_t value=1469598103934665603ULL;
    const auto add=[&](double x) {
      std::uint64_t bits;std::memcpy(&bits,&x,sizeof(bits));
      for(int byte=0;byte<8;++byte) {value^=(bits>>(8*byte))&255u;value*=1099511628211ULL;}
    };
    for(std::size_t i=0;i<cloud.size();++i) {
      for(int a=0;a<4;++a)add(cloud.point(i)[a]);
      for(int a=0;a<16;++a)add(cloud.cov(i).data()[a]);
    }
    return value;
  }
  GpuKnnPair& get(const Cloud& f,const Cloud& m,const Tree& ft,const Tree& mt,int neighbors) {
    const auto fh=fingerprint(f),mh=fingerprint(m);
    for(auto& e:entries) {
      if(e.fixed==&f && e.moving==&m && e.ft==&ft && e.mt==&mt && e.neighbors==neighbors &&
         e.fixed_hash==fh && e.moving_hash==mh)return *e.context;
    }
    entries.push_back({&f,&m,&ft,&mt,neighbors,fh,mh,
        std::make_unique<GpuKnnPair>(f,m,ft,mt,f.size(),m.size(),neighbors)});
    return *entries.back().context;
  }
};
static thread_local WithinPairGpuContexts* within_pair_gpu_contexts=nullptr;
struct ScopedWithinPairGpuContexts {
  WithinPairGpuContexts pool;
  WithinPairGpuContexts* previous;
  ScopedWithinPairGpuContexts():previous(within_pair_gpu_contexts) {within_pair_gpu_contexts=&pool;}
  ~ScopedWithinPairGpuContexts() {within_pair_gpu_contexts=previous;}
};
#endif

std::size_t gpu_knn_search_checked(
    const small_gicp::PointCloud& target,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    const Eigen::Vector4d& query,
    const fpn_gpu::KnnBatch& batch,
    std::size_t query_index,
    int neighbors,
    GpuKnnPair* diagnostics,
    std::vector<std::size_t>* indices,
    std::vector<double>* squared_distances) {
  diagnostics->queries.fetch_add(1, std::memory_order_relaxed);
  const std::size_t count = std::min<std::size_t>(neighbors, target.size());
  const std::size_t stride = static_cast<std::size_t>(batch.neighbors);
  const std::size_t offset = query_index * stride;
  bool fallback = count == 0 || batch.neighbors != neighbors + 1;
  std::array<std::pair<double, std::size_t>, 64> candidates{};
  if (!fallback) {
    for (std::size_t item = 0; item < count; ++item) {
      const std::uint32_t index = batch.indices[offset + item];
      if (index >= target.size()) {
        fallback = true;
        break;
      }
      // The CPU distance is retained for the frozen radius/support test.
      candidates[item] = {(target.point(index) - query).squaredNorm(), index};
    }
  }
  if (!fallback) {
    std::stable_sort(candidates.begin(), candidates.begin() + count,
                     [](const auto& left, const auto& right) {
                       return left.first < right.first;
                     });
    const double boundary = candidates[count - 1].first;
    const double next = batch.squared_distances[offset + count];
    const double tie_tolerance = 1.0e-10 *
        (1.0 + std::max(boundary, next));
    if (std::isfinite(next) && next - boundary <= tie_tolerance)
      fallback = true;
    for (std::size_t item = 1; item < count; ++item)
      if (candidates[item].first - candidates[item - 1].first <=
          1.0e-10 * (1.0 + candidates[item].first))
        fallback = true;
  }
#ifdef GCVO_GPU_KNN_VALIDATE
  std::array<std::size_t, 64> oracle_indices{};
  std::array<double, 64> oracle_distances{};
  const std::size_t oracle_count = tree.knn_search(
      query, neighbors, oracle_indices.data(), oracle_distances.data());
  bool disagrees = oracle_count != count;
  if (!disagrees && !fallback)
    for (std::size_t item = 0; item < count; ++item)
      disagrees |= candidates[item].second != oracle_indices[item];
  if (disagrees) {
    diagnostics->cpu_disagreements.fetch_add(1, std::memory_order_relaxed);
    fallback = true;
  }
  if (fallback) {
    diagnostics->cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
    std::copy(oracle_indices.begin(), oracle_indices.begin() + oracle_count,
              indices->begin());
    std::copy(oracle_distances.begin(), oracle_distances.begin() + oracle_count,
              squared_distances->begin());
    return oracle_count;
  }
#else
  if (fallback) {
    diagnostics->cpu_fallbacks.fetch_add(1, std::memory_order_relaxed);
    return tree.knn_search(query, neighbors, indices->data(),
                           squared_distances->data());
  }
#endif
  for (std::size_t item = 0; item < count; ++item) {
    (*indices)[item] = candidates[item].second;
    (*squared_distances)[item] = candidates[item].first;
  }
  return count;
}
#endif

struct AxialCovariance {
  Eigen::Vector3d normal = Eigen::Vector3d::UnitZ();
  double normal_variance = 0.0;
  double tangent_variance = 0.0;
  bool valid = false;
};

#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
using ConditionalCovariance = Eigen::Matrix3d;
using ConditionalJacobian = Eigen::Matrix<double, 3, 6>;
using ConditionalResidual = Eigen::Vector3d;
#else
using ConditionalCovariance = Eigen::Matrix4d;
using ConditionalJacobian = Eigen::Matrix<double, 4, 6>;
using ConditionalResidual = Eigen::Vector4d;
#endif

#ifdef GCVO_FPN_ANALYTIC_PRECISION
std::unordered_map<const small_gicp::PointCloud*,
                   const std::vector<AxialCovariance>*>
    axial_covariance_registry;

void register_axial_covariances(
    const small_gicp::PointCloud& cloud,
    const std::vector<AxialCovariance>& descriptors) {
  if (descriptors.size() != cloud.size())
    throw std::invalid_argument("axial covariance descriptor size mismatch");
  axial_covariance_registry[&cloud] = &descriptors;
}

const std::vector<AxialCovariance>* find_axial_covariances(
    const small_gicp::PointCloud& cloud) {
  const auto found = axial_covariance_registry.find(&cloud);
  return found == axial_covariance_registry.end() ? nullptr : found->second;
}
#endif

#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
Eigen::Matrix<double, 6, 6> intrinsic_motion_metric(
    const small_gicp::PointCloud& moving) {
  Eigen::Matrix<double, 6, 6> metric =
      Eigen::Matrix<double, 6, 6>::Zero();
  for (std::size_t index = 0; index < moving.size(); ++index) {
    Eigen::Matrix<double, 3, 6> jacobian;
    jacobian.block<3, 3>(0, 0) =
        small_gicp::skew(moving.point(index).head<3>());
    jacobian.block<3, 3>(0, 3) = -Eigen::Matrix3d::Identity();
    metric.noalias() += jacobian.transpose() * jacobian;
  }
  if (moving.size() > 0)
    metric /= static_cast<double>(moving.size());
  if (unified_ablation::config().isotropic_metric) {
    double radius_squared = 0.0;
    for (std::size_t i = 0; i < moving.size(); ++i)
      radius_squared += moving.point(i).head<3>().squaredNorm();
    const double ell_squared = 2.0 * radius_squared /
        (3.0 * static_cast<double>(std::max<std::size_t>(1, moving.size())));
    metric.setZero();
    metric.block<3,3>(0,0) = ell_squared * Eigen::Matrix3d::Identity();
    metric.block<3,3>(3,3) = Eigen::Matrix3d::Identity();
  }
  return metric;
}
#endif

// A pose evaluation uses every transformed moving point, rotated covariance,
// and pose Jacobian in several candidate pairs and in both query directions.
// Keep these pose-only quantities together so optimized FPN targets can build
// them once per objective evaluation.  The default path remains untouched.
struct TransformedMovingCache {
  std::vector<Eigen::Vector4d> points;
  std::vector<ConditionalCovariance> covariances;
  std::vector<ConditionalJacobian> jacobians;
#ifdef GCVO_FPN_ANALYTIC_PRECISION
  std::vector<AxialCovariance> axial_covariances;
#endif

  TransformedMovingCache(const small_gicp::PointCloud& moving,
                         const Eigen::Isometry3d& transform)
      : points(moving.size()),
        covariances(moving.size()),
        jacobians(moving.size(), ConditionalJacobian::Zero()) {
#ifdef GCVO_FPN_ANALYTIC_PRECISION
    const std::vector<AxialCovariance>* source_axial =
        find_axial_covariances(moving);
    if (source_axial) axial_covariances.resize(moving.size());
#endif
#ifdef GCVO_PARALLEL_QUERIES
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t index = 0; index < moving.size(); ++index) {
      points[index] = transform * moving.point(index);
#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
      covariances[index] =
          transform.linear() * moving.cov(index).block<3, 3>(0, 0) *
          transform.linear().transpose();
#else
      covariances[index] = transform.matrix() * moving.cov(index) *
                           transform.matrix().transpose();
#endif
      jacobians[index].template block<3, 3>(0, 0) =
          transform.linear() *
          small_gicp::skew(moving.point(index).head<3>());
      jacobians[index].template block<3, 3>(0, 3) = -transform.linear();
#ifdef GCVO_FPN_ANALYTIC_PRECISION
      if (source_axial) {
        axial_covariances[index] = (*source_axial)[index];
        axial_covariances[index].normal =
            transform.linear() * axial_covariances[index].normal;
      }
#endif
    }
  }
};

#ifdef GCVO_FPN_ANALYTIC_PRECISION
bool analytic_axial_precision(
    const std::vector<AxialCovariance>* fixed_axial,
    const TransformedMovingCache* moving_cache,
    std::size_t fixed_index,
    std::size_t moving_index,
    double bandwidth_squared,
    Eigen::Matrix3d* precision) {
  if (!fixed_axial || !moving_cache ||
      moving_cache->axial_covariances.empty())
    return false;
  const AxialCovariance& fixed = (*fixed_axial)[fixed_index];
  const AxialCovariance& moving =
      moving_cache->axial_covariances[moving_index];
  if (!fixed.valid || !moving.valid) return false;

  const double isotropic = fixed.tangent_variance +
                           moving.tangent_variance + bandwidth_squared;
  const double fixed_delta =
      fixed.normal_variance - fixed.tangent_variance;
  const double moving_delta =
      moving.normal_variance - moving.tangent_variance;
  if (!(isotropic > 0.0)) return false;

  const Eigen::Vector3d first = fixed.normal;
  Eigen::Vector3d second = moving.normal;
  double cosine = std::clamp(first.dot(second), -1.0, 1.0);
  Eigen::Vector3d tangent = second - cosine * first;
  const double sine = tangent.norm();
  const double inverse_isotropic = 1.0 / isotropic;
  if (sine < 1.0e-10) {
    const double axial = isotropic + fixed_delta + moving_delta;
    if (!(axial > 0.0)) return false;
    *precision = inverse_isotropic * Eigen::Matrix3d::Identity() +
                 (1.0 / axial - inverse_isotropic) *
                     first * first.transpose();
    return precision->allFinite();
  }

  tangent /= sine;
  const Eigen::Vector3d binormal = first.cross(tangent);
  const double covariance_00 = isotropic + fixed_delta +
                               moving_delta * cosine * cosine;
  const double covariance_01 = moving_delta * cosine * sine;
  const double covariance_11 = isotropic + moving_delta * sine * sine;
  const double determinant =
      covariance_00 * covariance_11 - covariance_01 * covariance_01;
  if (!(determinant > 0.0)) return false;
  const double precision_00 = covariance_11 / determinant;
  const double precision_01 = -covariance_01 / determinant;
  const double precision_11 = covariance_00 / determinant;
  *precision =
      precision_00 * first * first.transpose() +
      precision_01 * (first * tangent.transpose() +
                      tangent * first.transpose()) +
      precision_11 * tangent * tangent.transpose() +
      inverse_isotropic * binormal * binormal.transpose();
  return precision->allFinite();
}
#endif

#ifdef GCVO_FPN_REUSE_QUERY_WORKSPACE
struct ConditionalQueryWorkspace {
  std::vector<double> errors;
  std::vector<double> posterior;
  std::vector<ConditionalJacobian> jacobians;
  std::vector<ConditionalCovariance> precisions;
  std::vector<Eigen::Matrix<double, 6, 6>> component_hessians;
  std::vector<Eigen::Matrix<double, 6, 1>> component_gradients;

  void reset(std::size_t capacity) {
    errors.clear();
    posterior.clear();
    jacobians.clear();
    precisions.clear();
    component_hessians.clear();
    component_gradients.clear();
    errors.reserve(capacity);
    posterior.reserve(capacity);
    jacobians.reserve(capacity);
    precisions.reserve(capacity);
    component_hessians.reserve(capacity);
    component_gradients.reserve(capacity);
  }
};

ConditionalQueryWorkspace& conditional_query_workspace() {
  static thread_local ConditionalQueryWorkspace workspace;
  return workspace;
}
#endif

#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
struct StreamingPosteriorSystem {
  explicit StreamingPosteriorSystem(double temperature_value,
                                    double outlier_energy)
      : temperature(temperature_value),
        has_outlier(std::isfinite(outlier_energy)),
        minimum(outlier_energy),
        partition(has_outlier ? 1.0 : 0.0) {}

  void add(double error,
           const Eigen::Matrix<double, 6, 6>& component_hessian,
           const Eigen::Matrix<double, 6, 1>& component_gradient,
           bool need_second_moment) {
    double weight = 1.0;
    if (error < minimum) {
      const double scale = std::isfinite(minimum)
          ? std::exp(-(minimum - error) / temperature)
          : 0.0;
      partition *= scale;
      weighted_hessian *= scale;
      weighted_gradient *= scale;
      weighted_gradient_second_moment *= scale;
      minimum = error;
    } else {
      weight = std::exp(-(error - minimum) / temperature);
    }
    partition += weight;
    weighted_hessian.noalias() += weight * component_hessian;
    weighted_gradient.noalias() += weight * component_gradient;
    if (need_second_moment)
      weighted_gradient_second_moment.noalias() +=
          weight * component_gradient * component_gradient.transpose();
    ++components;
  }

  void write(bool posterior_curvature,
             bool rotation_information_weighting,
             ConditionalSystem* system) const {
    if (components == 0 || !(partition > 0.0)) return;
    Eigen::Matrix<double, 6, 6> local_hessian =
        weighted_hessian / partition;
    const Eigen::Matrix<double, 6, 1> mean_gradient =
        weighted_gradient / partition;
    const Eigen::Matrix<double, 6, 6> gradient_second_moment =
        weighted_gradient_second_moment / partition;
    const Eigen::Matrix<double, 6, 6> missing_information =
        (gradient_second_moment -
         mean_gradient * mean_gradient.transpose()) /
        temperature;
    if (posterior_curvature)
      local_hessian.noalias() -= missing_information;
    double information_weight = 1.0;
    if (rotation_information_weighting) {
      const double complete = local_hessian.block<3, 3>(0, 0).trace();
      const double missing =
          (gradient_second_moment - mean_gradient * mean_gradient.transpose())
              .block<3, 3>(0, 0).trace() /
          temperature;
      if (complete > 0.0)
        information_weight =
            std::clamp((complete - missing) / complete, 0.0, 1.0);
    }
    system->hessian.noalias() += information_weight * local_hessian;
    system->gradient.noalias() += information_weight * mean_gradient;
    system->error += information_weight *
        (minimum - temperature * std::log(
            partition /
            static_cast<double>(components + (has_outlier ? 1 : 0))));
    ++system->queries;
  }

  double temperature;
  bool has_outlier;
  double minimum;
  double partition;
  std::size_t components = 0;
  Eigen::Matrix<double, 6, 6> weighted_hessian =
      Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 1> weighted_gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> weighted_gradient_second_moment =
      Eigen::Matrix<double, 6, 6>::Zero();
};
#endif

Eigen::Vector3d rotated_covariance_energy_gradient(
    const Eigen::Isometry3d& transform,
    const Eigen::Matrix4d& moving_covariance,
    const Eigen::Matrix4d& precision,
    const Eigen::Vector4d& residual) {
  const Eigen::Vector3d whitened =
      precision.block<3, 3>(0, 0) * residual.head<3>();
  const Eigen::Matrix3d local_covariance =
      moving_covariance.block<3, 3>(0, 0);
  Eigen::Vector3d gradient;
  for (int axis = 0; axis < 3; ++axis) {
    const Eigen::Vector3d basis = Eigen::Vector3d::Unit(axis);
    const Eigen::Matrix3d generator = small_gicp::skew(basis);
    const Eigen::Matrix3d covariance_derivative =
        transform.linear() *
        (generator * local_covariance - local_covariance * generator) *
        transform.linear().transpose();
    gradient(axis) =
        -0.5 * whitened.dot(covariance_derivative * whitened);
  }
  return gradient;
}

struct NormalizedCovarianceRotationTerms {
  Eigen::Vector3d gradient = Eigen::Vector3d::Zero();
  Eigen::Matrix3d information = Eigen::Matrix3d::Zero();
};

NormalizedCovarianceRotationTerms normalized_covariance_rotation_terms(
    const Eigen::Isometry3d& transform,
    const Eigen::Matrix3d& moving_covariance,
    const Eigen::Matrix3d& precision,
    const Eigen::Vector3d& residual) {
  NormalizedCovarianceRotationTerms result;
  const Eigen::Vector3d whitened = precision * residual;
  std::array<Eigen::Matrix3d, 3> derivatives;
  for (int axis = 0; axis < 3; ++axis) {
    const Eigen::Matrix3d generator =
        small_gicp::skew(Eigen::Vector3d::Unit(axis));
    derivatives[axis] = transform.linear() *
        (generator * moving_covariance - moving_covariance * generator) *
        transform.linear().transpose();
    result.gradient(axis) = 0.5 * (
        (precision * derivatives[axis]).trace() -
        whitened.dot(derivatives[axis] * whitened));
  }
  for (int row = 0; row < 3; ++row)
    for (int column = 0; column < 3; ++column)
      result.information(row, column) = 0.5 *
          (precision * derivatives[row] *
           precision * derivatives[column]).trace();
  return result;
}

void accumulate_query(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const Eigen::Isometry3d& transform,
    std::size_t fixed_index,
    const std::vector<std::size_t>& moving_indices,
    double temperature,
    double bandwidth_squared,
    double radial_scale_squared,
    double outlier_energy,
    ConditionalSystem* system,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr,
    double feature_length = 0.05,
    bool posterior_curvature = false,
    bool rotated_covariance_gradient = false,
    double compact_support_squared =
        std::numeric_limits<double>::infinity(),
    bool rotation_information_weighting = false,
    std::size_t compact_support_exempt_candidates = 0,
    const TransformedMovingCache* moving_cache = nullptr,
    const std::vector<AxialCovariance>* fixed_axial = nullptr,
    bool normalized_covariance_score = false,
    const small_gicp::PointCloud* responsibility_fixed = nullptr,
    const small_gicp::PointCloud* responsibility_moving = nullptr) {
  if (moving_indices.empty()) return;
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
  StreamingPosteriorSystem streaming(temperature, outlier_energy);
#elif defined(GCVO_FPN_REUSE_QUERY_WORKSPACE)
  ConditionalQueryWorkspace& workspace = conditional_query_workspace();
  workspace.reset(moving_indices.size());
  auto& errors = workspace.errors;
  auto& jacobians = workspace.jacobians;
  auto& precisions = workspace.precisions;
  auto& component_hessians = workspace.component_hessians;
  auto& component_gradients = workspace.component_gradients;
#else
  std::vector<double> errors;
  std::vector<ConditionalJacobian> jacobians;
  std::vector<ConditionalCovariance> precisions;
  std::vector<Eigen::Matrix<double, 6, 1>> component_gradients;
  errors.reserve(moving_indices.size());
  jacobians.reserve(moving_indices.size());
  precisions.reserve(moving_indices.size());
  component_gradients.reserve(moving_indices.size());
#endif
  for (std::size_t candidate_rank = 0;
       candidate_rank < moving_indices.size(); ++candidate_rank) {
    const std::size_t moving_index = moving_indices[candidate_rank];
    const Eigen::Vector4d transformed = moving_cache
        ? moving_cache->points[moving_index]
        : transform * moving.point(moving_index);
#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
    const ConditionalResidual residual =
        fixed.point(fixed_index).head<3>() - transformed.head<3>();
    ConditionalCovariance covariance =
        fixed.cov(fixed_index).block<3, 3>(0, 0) +
        (moving_cache
             ? moving_cache->covariances[moving_index]
             : transform.linear() *
                   moving.cov(moving_index).block<3, 3>(0, 0) *
                   transform.linear().transpose());
#else
    const ConditionalResidual residual = fixed.point(fixed_index) - transformed;
    ConditionalCovariance covariance =
        fixed.cov(fixed_index) +
        (moving_cache
             ? moving_cache->covariances[moving_index]
             : transform.matrix() * moving.cov(moving_index) *
                   transform.matrix().transpose());
#endif
    covariance.block<3, 3>(0, 0).diagonal().array() += bandwidth_squared;
    ConditionalCovariance precision = ConditionalCovariance::Zero();
#ifdef GCVO_FPN_ANALYTIC_PRECISION
    Eigen::Matrix3d analytic_precision;
    if (analytic_axial_precision(fixed_axial, moving_cache, fixed_index,
                                 moving_index, bandwidth_squared,
                                 &analytic_precision))
      precision.block<3, 3>(0, 0) = analytic_precision;
    else
#endif
      precision.block<3, 3>(0, 0) =
#ifdef GCVO_MRFPN_ISOTROPIC_PRECISION
          scalar_precision_from_trace(covariance);
#else
          covariance.block<3, 3>(0, 0).inverse();
#endif
    if (!precision.allFinite()) continue;
#ifdef GCVO_MRFPN_NORMAL_RESIDUAL
    // Prototype (2026-09-22): constrain only along the dominant precision
    // direction (the local surface normal) so that the tangential sampling
    // offset between two real scans cannot drag the pose.
    {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> normal_solver(
          precision.block<3, 3>(0, 0));
      const Eigen::Vector3d normal = normal_solver.eigenvectors().col(2);
      const double lambda = normal_solver.eigenvalues()(2);
      precision.block<3, 3>(0, 0) = lambda * normal * normal.transpose();
    }
#endif
    const ConditionalCovariance covariance_precision = precision;
    ConditionalJacobian jacobian = moving_cache
        ? moving_cache->jacobians[moving_index]
        : ConditionalJacobian::Zero();
    if (!moving_cache) {
      jacobian.block<3, 3>(0, 0) =
          transform.linear() *
          small_gicp::skew(moving.point(moving_index).head<3>());
      jacobian.block<3, 3>(0, 3) = -transform.linear();
    }
    double error = 0.5 * residual.dot(precision * residual);
#ifdef GCVO_FP_EXACT_PROFILE_20261007
    const bool fp_profile_applied = fpcvo_fp_20261007::active(bandwidth_squared);
    Eigen::Vector3d fp_force = Eigen::Vector3d::Zero();
    if (fp_profile_applied) {
      const auto& descriptor = fpcvo_fp_20261007::descriptor(moving, moving_index);
      const auto profile = fpcvo_fp_20261007::candidate_profile(
          residual, covariance, transform.linear()*descriptor.normal, descriptor.radius);
      error = profile.energy;
      fp_force = profile.force;
      precision = profile.hessian;
    }
#endif
#ifdef GCVO_SPLIT_BUDGET_20261008
    split_budget_20261008::Profile split_profile;
    if (split_budget_20261008::enabled()) {
      split_profile = split_budget_20261008::candidate(
          fixed,moving,fixed_index,moving_index,transform,residual,bandwidth_squared);
      error = split_profile.energy;
    }
#endif
    if (responsibility_fixed && responsibility_moving) {
      Eigen::Matrix3d responsibility_covariance =
          responsibility_fixed->cov(fixed_index).block<3, 3>(0, 0) +
          transform.linear() *
              responsibility_moving->cov(moving_index).block<3, 3>(0, 0) *
              transform.linear().transpose();
      responsibility_covariance.diagonal().array() += bandwidth_squared;
      const Eigen::Matrix3d responsibility_precision =
          responsibility_covariance.inverse();
      if (!responsibility_precision.allFinite()) continue;
      error = 0.5 * residual.head<3>().dot(
          responsibility_precision * residual.head<3>());
    }
    if (normalized_covariance_score) {
      const double determinant =
          covariance.block<3, 3>(0, 0).determinant();
      if (!(determinant > 0.0) || !std::isfinite(determinant)) continue;
      error += 0.5 * std::log(determinant);
    }
    if (std::isfinite(compact_support_squared) &&
        candidate_rank >= compact_support_exempt_candidates) {
      const double radial_squared = residual.head<3>().squaredNorm();
      if (!(radial_squared < compact_support_squared)) continue;
      const double remaining = compact_support_squared - radial_squared;
      error -= 2.0 * std::log(remaining / compact_support_squared);
      precision.block<3, 3>(0, 0).diagonal().array() += 4.0 / remaining;
    }
    if (fixed_features && moving_features) {
#ifdef GCVO_RGB_PACKED_FEATURE_DISTANCE
      const auto fixed_rgb = static_cast<std::uint32_t>(
          std::llround((*fixed_features)[fixed_index]));
      const auto moving_rgb = static_cast<std::uint32_t>(
          std::llround((*moving_features)[moving_index]));
      const double red = (static_cast<double>((fixed_rgb >> 16) & 255u) -
                          static_cast<double>((moving_rgb >> 16) & 255u)) /
                         255.0;
      const double green = (static_cast<double>((fixed_rgb >> 8) & 255u) -
                            static_cast<double>((moving_rgb >> 8) & 255u)) /
                           255.0;
      const double blue = (static_cast<double>(fixed_rgb & 255u) -
                           static_cast<double>(moving_rgb & 255u)) /
                          255.0;
      error += 0.5 * (red * red + green * green + blue * blue) /
               (feature_length * feature_length);
#else
      const double feature_residual =
          (*fixed_features)[fixed_index] - (*moving_features)[moving_index];
      error += 0.5 * feature_residual * feature_residual /
               (feature_length * feature_length);
#endif
    }
    if (radial_scale_squared > 0.0) {
      const double radial_squared = residual.head<3>().squaredNorm();
      error += 2.0 * std::log1p(radial_squared / radial_scale_squared);
      precision.block<3, 3>(0, 0).diagonal().array() +=
          4.0 / (radial_scale_squared + radial_squared);
    }
    if (!std::isfinite(error)) continue;
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
    Eigen::Matrix<double, 6, 6> component_hessian =
        jacobian.transpose() * precision * jacobian;
#else
    errors.push_back(error);
#ifndef GCVO_FPN_CACHE_COMPONENT_SYSTEM
    precisions.push_back(precision);
    jacobians.push_back(jacobian);
#endif
#endif
    Eigen::Matrix<double, 6, 1> component_gradient =
        jacobian.transpose() * precision * residual;
#ifdef GCVO_FP_EXACT_PROFILE_20261007
    if (fp_profile_applied) component_gradient = jacobian.transpose()*fp_force;
#endif
#ifdef GCVO_SPLIT_BUDGET_20261008
    if (split_budget_20261008::enabled())
      component_gradient = split_budget_20261008::pose_gradient(
          split_profile,transform,moving.point(moving_index).head<3>());
#endif
    if (normalized_covariance_score) {
      const NormalizedCovarianceRotationTerms terms =
          normalized_covariance_rotation_terms(
              transform, moving.cov(moving_index).block<3, 3>(0, 0),
              covariance_precision.block<3, 3>(0, 0), residual.head<3>());
      component_gradient.head<3>() += terms.gradient;
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
      component_hessian.block<3, 3>(0, 0) += terms.information;
#endif
    } else if (rotated_covariance_gradient) {
#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
      Eigen::Matrix4d covariance_precision4 = Eigen::Matrix4d::Zero();
      covariance_precision4.block<3, 3>(0, 0) = covariance_precision;
      Eigen::Vector4d residual4 = Eigen::Vector4d::Zero();
      residual4.head<3>() = residual;
      component_gradient.head<3>() += rotated_covariance_energy_gradient(
          transform, moving.cov(moving_index), covariance_precision4,
          residual4);
#else
      component_gradient.head<3>() += rotated_covariance_energy_gradient(
          transform, moving.cov(moving_index), covariance_precision, residual);
#endif
    }
#if !defined(GCVO_FPN_STREAMING_POSTERIOR_SYSTEM) && \
    defined(GCVO_FPN_CACHE_COMPONENT_SYSTEM)
    Eigen::Matrix<double, 6, 6> cached_hessian =
        jacobian.transpose() * precision * jacobian;
    if (normalized_covariance_score) {
      const NormalizedCovarianceRotationTerms terms =
          normalized_covariance_rotation_terms(
              transform, moving.cov(moving_index).block<3, 3>(0, 0),
              covariance_precision.block<3, 3>(0, 0), residual.head<3>());
      cached_hessian.block<3, 3>(0, 0) += terms.information;
    }
    component_hessians.push_back(cached_hessian);
#endif
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
    streaming.add(error, component_hessian, component_gradient,
                  posterior_curvature || rotation_information_weighting);
#else
    component_gradients.push_back(component_gradient);
#endif
  }
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
  streaming.write(posterior_curvature, rotation_information_weighting, system);
  return;
#else
  if (errors.empty()) return;
  double minimum = *std::min_element(errors.begin(), errors.end());
  const bool has_outlier = std::isfinite(outlier_energy);
  if (has_outlier) minimum = std::min(minimum, outlier_energy);
#ifdef GCVO_FPN_REUSE_QUERY_WORKSPACE
  auto& posterior = workspace.posterior;
  posterior.resize(errors.size());
#else
  std::vector<double> posterior(errors.size());
#endif
  double partition = has_outlier
                         ? std::exp(-(outlier_energy - minimum) / temperature)
                         : 0.0;
  for (std::size_t i = 0; i < errors.size(); ++i) {
    posterior[i] = std::exp(-(errors[i] - minimum) / temperature);
    partition += posterior[i];
  }
  for (double& probability : posterior) probability /= partition;
  Eigen::Matrix<double, 6, 1> mean_gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> gradient_second_moment =
      Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 6> local_hessian =
      Eigen::Matrix<double, 6, 6>::Zero();
  for (std::size_t i = 0; i < posterior.size(); ++i) {
#ifdef GCVO_FPN_CACHE_COMPONENT_SYSTEM
    local_hessian.noalias() += posterior[i] * component_hessians[i];
#else
    local_hessian.noalias() +=
        posterior[i] * jacobians[i].transpose() * precisions[i] *
        jacobians[i];
#endif
    mean_gradient.noalias() += posterior[i] * component_gradients[i];
    if (posterior_curvature || rotation_information_weighting)
      gradient_second_moment.noalias() +=
          posterior[i] * component_gradients[i] *
          component_gradients[i].transpose();
  }
  const Eigen::Matrix<double, 6, 6> missing_information =
      (gradient_second_moment - mean_gradient * mean_gradient.transpose()) /
      temperature;
  if (posterior_curvature)
    local_hessian.noalias() -= missing_information;
  double information_weight = 1.0;
  if (rotation_information_weighting) {
    const double complete = local_hessian.block<3, 3>(0, 0).trace();
    const double missing =
        (gradient_second_moment - mean_gradient * mean_gradient.transpose())
            .block<3, 3>(0, 0).trace() / temperature;
    if (complete > 0.0)
      information_weight = std::clamp((complete - missing) / complete, 0.0, 1.0);
  }
  system->hessian.noalias() += information_weight * local_hessian;
  system->gradient.noalias() += information_weight * mean_gradient;
  system->error += information_weight *
      (minimum - temperature * std::log(
          partition / static_cast<double>(errors.size() + (has_outlier ? 1 : 0))));
  ++system->queries;
#endif
}

void accumulate_moving_query(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const Eigen::Isometry3d& transform,
    std::size_t moving_index,
    const std::vector<std::size_t>& fixed_indices,
    double temperature,
    double bandwidth_squared,
    double radial_scale_squared,
    double outlier_energy,
    ConditionalSystem* system,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr,
    double feature_length = 0.05,
    bool posterior_curvature = false,
    bool rotated_covariance_gradient = false,
    double compact_support_squared =
        std::numeric_limits<double>::infinity(),
    bool rotation_information_weighting = false,
    std::size_t compact_support_exempt_candidates = 0,
    const TransformedMovingCache* moving_cache = nullptr,
    const std::vector<AxialCovariance>* fixed_axial = nullptr,
    bool normalized_covariance_score = false,
    const small_gicp::PointCloud* responsibility_fixed = nullptr,
    const small_gicp::PointCloud* responsibility_moving = nullptr) {
  if (fixed_indices.empty()) return;
  const Eigen::Vector4d transformed = moving_cache
      ? moving_cache->points[moving_index]
      : transform * moving.point(moving_index);
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
  StreamingPosteriorSystem streaming(temperature, outlier_energy);
#elif defined(GCVO_FPN_REUSE_QUERY_WORKSPACE)
  ConditionalQueryWorkspace& workspace = conditional_query_workspace();
  workspace.reset(fixed_indices.size());
  auto& errors = workspace.errors;
  auto& jacobians = workspace.jacobians;
  auto& precisions = workspace.precisions;
  auto& component_hessians = workspace.component_hessians;
  auto& component_gradients = workspace.component_gradients;
#else
  std::vector<double> errors;
  std::vector<ConditionalJacobian> jacobians;
  std::vector<ConditionalCovariance> precisions;
  std::vector<Eigen::Matrix<double, 6, 1>> component_gradients;
  errors.reserve(fixed_indices.size());
  jacobians.reserve(fixed_indices.size());
  precisions.reserve(fixed_indices.size());
  component_gradients.reserve(fixed_indices.size());
#endif
  for (std::size_t candidate_rank = 0;
       candidate_rank < fixed_indices.size(); ++candidate_rank) {
    const std::size_t fixed_index = fixed_indices[candidate_rank];
#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
    const ConditionalResidual residual =
        fixed.point(fixed_index).head<3>() - transformed.head<3>();
    ConditionalCovariance covariance =
        fixed.cov(fixed_index).block<3, 3>(0, 0) +
        (moving_cache
             ? moving_cache->covariances[moving_index]
             : transform.linear() *
                   moving.cov(moving_index).block<3, 3>(0, 0) *
                   transform.linear().transpose());
#else
    const ConditionalResidual residual = fixed.point(fixed_index) - transformed;
    ConditionalCovariance covariance =
        fixed.cov(fixed_index) +
        (moving_cache
             ? moving_cache->covariances[moving_index]
             : transform.matrix() * moving.cov(moving_index) *
                   transform.matrix().transpose());
#endif
    covariance.block<3, 3>(0, 0).diagonal().array() += bandwidth_squared;
    ConditionalCovariance precision = ConditionalCovariance::Zero();
#ifdef GCVO_FPN_ANALYTIC_PRECISION
    Eigen::Matrix3d analytic_precision;
    if (analytic_axial_precision(fixed_axial, moving_cache, fixed_index,
                                 moving_index, bandwidth_squared,
                                 &analytic_precision))
      precision.block<3, 3>(0, 0) = analytic_precision;
    else
#endif
      precision.block<3, 3>(0, 0) =
#ifdef GCVO_MRFPN_ISOTROPIC_PRECISION
          scalar_precision_from_trace(covariance);
#else
          covariance.block<3, 3>(0, 0).inverse();
#endif
    if (!precision.allFinite()) continue;
#ifdef GCVO_MRFPN_NORMAL_RESIDUAL
    // Prototype (2026-09-22): constrain only along the dominant precision
    // direction (the local surface normal) so that the tangential sampling
    // offset between two real scans cannot drag the pose.
    {
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> normal_solver(
          precision.block<3, 3>(0, 0));
      const Eigen::Vector3d normal = normal_solver.eigenvectors().col(2);
      const double lambda = normal_solver.eigenvalues()(2);
      precision.block<3, 3>(0, 0) = lambda * normal * normal.transpose();
    }
#endif
    const ConditionalCovariance covariance_precision = precision;
    ConditionalJacobian jacobian = moving_cache
        ? moving_cache->jacobians[moving_index]
        : ConditionalJacobian::Zero();
    if (!moving_cache) {
      jacobian.block<3, 3>(0, 0) =
          transform.linear() *
          small_gicp::skew(moving.point(moving_index).head<3>());
      jacobian.block<3, 3>(0, 3) = -transform.linear();
    }
    double error = 0.5 * residual.dot(precision * residual);
#ifdef GCVO_FP_EXACT_PROFILE_20261007
    const bool fp_profile_applied = fpcvo_fp_20261007::active(bandwidth_squared);
    Eigen::Vector3d fp_force = Eigen::Vector3d::Zero();
    if (fp_profile_applied) {
      const auto& descriptor = fpcvo_fp_20261007::descriptor(fixed, fixed_index);
      const auto profile = fpcvo_fp_20261007::candidate_profile(
          residual, covariance, descriptor.normal, descriptor.radius);
      error = profile.energy;
      fp_force = profile.force;
      precision = profile.hessian;
    }
#endif
#ifdef GCVO_SPLIT_BUDGET_20261008
    split_budget_20261008::Profile split_profile;
    if (split_budget_20261008::enabled()) {
      split_profile = split_budget_20261008::candidate(
          fixed,moving,fixed_index,moving_index,transform,residual,bandwidth_squared);
      error = split_profile.energy;
    }
#endif
    if (responsibility_fixed && responsibility_moving) {
      Eigen::Matrix3d responsibility_covariance =
          responsibility_fixed->cov(fixed_index).block<3, 3>(0, 0) +
          transform.linear() *
              responsibility_moving->cov(moving_index).block<3, 3>(0, 0) *
              transform.linear().transpose();
      responsibility_covariance.diagonal().array() += bandwidth_squared;
      const Eigen::Matrix3d responsibility_precision =
          responsibility_covariance.inverse();
      if (!responsibility_precision.allFinite()) continue;
      error = 0.5 * residual.head<3>().dot(
          responsibility_precision * residual.head<3>());
    }
    if (normalized_covariance_score) {
      const double determinant =
          covariance.block<3, 3>(0, 0).determinant();
      if (!(determinant > 0.0) || !std::isfinite(determinant)) continue;
      error += 0.5 * std::log(determinant);
    }
    if (std::isfinite(compact_support_squared) &&
        candidate_rank >= compact_support_exempt_candidates) {
      const double radial_squared = residual.head<3>().squaredNorm();
      if (!(radial_squared < compact_support_squared)) continue;
      const double remaining = compact_support_squared - radial_squared;
      error -= 2.0 * std::log(remaining / compact_support_squared);
      precision.block<3, 3>(0, 0).diagonal().array() += 4.0 / remaining;
    }
    if (fixed_features && moving_features) {
#ifdef GCVO_RGB_PACKED_FEATURE_DISTANCE
      const auto fixed_rgb = static_cast<std::uint32_t>(
          std::llround((*fixed_features)[fixed_index]));
      const auto moving_rgb = static_cast<std::uint32_t>(
          std::llround((*moving_features)[moving_index]));
      const double red = (static_cast<double>((fixed_rgb >> 16) & 255u) -
                          static_cast<double>((moving_rgb >> 16) & 255u)) /
                         255.0;
      const double green = (static_cast<double>((fixed_rgb >> 8) & 255u) -
                            static_cast<double>((moving_rgb >> 8) & 255u)) /
                           255.0;
      const double blue = (static_cast<double>(fixed_rgb & 255u) -
                           static_cast<double>(moving_rgb & 255u)) /
                          255.0;
      error += 0.5 * (red * red + green * green + blue * blue) /
               (feature_length * feature_length);
#else
      const double feature_residual =
          (*fixed_features)[fixed_index] - (*moving_features)[moving_index];
      error += 0.5 * feature_residual * feature_residual /
               (feature_length * feature_length);
#endif
    }
    if (radial_scale_squared > 0.0) {
      const double radial_squared = residual.head<3>().squaredNorm();
      error += 2.0 * std::log1p(radial_squared / radial_scale_squared);
      precision.block<3, 3>(0, 0).diagonal().array() +=
          4.0 / (radial_scale_squared + radial_squared);
    }
    if (!std::isfinite(error)) continue;
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
    Eigen::Matrix<double, 6, 6> component_hessian =
        jacobian.transpose() * precision * jacobian;
#else
    errors.push_back(error);
#ifndef GCVO_FPN_CACHE_COMPONENT_SYSTEM
    precisions.push_back(precision);
    jacobians.push_back(jacobian);
#endif
#endif
    Eigen::Matrix<double, 6, 1> component_gradient =
        jacobian.transpose() * precision * residual;
#ifdef GCVO_FP_EXACT_PROFILE_20261007
    if (fp_profile_applied) component_gradient = jacobian.transpose()*fp_force;
#endif
#ifdef GCVO_SPLIT_BUDGET_20261008
    if (split_budget_20261008::enabled())
      component_gradient = split_budget_20261008::pose_gradient(
          split_profile,transform,moving.point(moving_index).head<3>());
#endif
    if (normalized_covariance_score) {
      const NormalizedCovarianceRotationTerms terms =
          normalized_covariance_rotation_terms(
              transform, moving.cov(moving_index).block<3, 3>(0, 0),
              covariance_precision.block<3, 3>(0, 0), residual.head<3>());
      component_gradient.head<3>() += terms.gradient;
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
      component_hessian.block<3, 3>(0, 0) += terms.information;
#endif
    } else if (rotated_covariance_gradient) {
#ifdef GCVO_FPN_THREE_DIMENSIONAL_SYSTEM
      Eigen::Matrix4d covariance_precision4 = Eigen::Matrix4d::Zero();
      covariance_precision4.block<3, 3>(0, 0) = covariance_precision;
      Eigen::Vector4d residual4 = Eigen::Vector4d::Zero();
      residual4.head<3>() = residual;
      component_gradient.head<3>() += rotated_covariance_energy_gradient(
          transform, moving.cov(moving_index), covariance_precision4,
          residual4);
#else
      component_gradient.head<3>() += rotated_covariance_energy_gradient(
          transform, moving.cov(moving_index), covariance_precision, residual);
#endif
    }
#if !defined(GCVO_FPN_STREAMING_POSTERIOR_SYSTEM) && \
    defined(GCVO_FPN_CACHE_COMPONENT_SYSTEM)
    Eigen::Matrix<double, 6, 6> cached_hessian =
        jacobian.transpose() * precision * jacobian;
    if (normalized_covariance_score) {
      const NormalizedCovarianceRotationTerms terms =
          normalized_covariance_rotation_terms(
              transform, moving.cov(moving_index).block<3, 3>(0, 0),
              covariance_precision.block<3, 3>(0, 0), residual.head<3>());
      cached_hessian.block<3, 3>(0, 0) += terms.information;
    }
    component_hessians.push_back(cached_hessian);
#endif
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
    streaming.add(error, component_hessian, component_gradient,
                  posterior_curvature || rotation_information_weighting);
#else
    component_gradients.push_back(component_gradient);
#endif
  }
#ifdef GCVO_FPN_STREAMING_POSTERIOR_SYSTEM
  streaming.write(posterior_curvature, rotation_information_weighting, system);
  return;
#else
  if (errors.empty()) return;
  double minimum = *std::min_element(errors.begin(), errors.end());
  const bool has_outlier = std::isfinite(outlier_energy);
  if (has_outlier) minimum = std::min(minimum, outlier_energy);
#ifdef GCVO_FPN_REUSE_QUERY_WORKSPACE
  auto& posterior = workspace.posterior;
  posterior.resize(errors.size());
#else
  std::vector<double> posterior(errors.size());
#endif
  double partition = has_outlier
                         ? std::exp(-(outlier_energy - minimum) / temperature)
                         : 0.0;
  for (std::size_t i = 0; i < errors.size(); ++i) {
    posterior[i] = std::exp(-(errors[i] - minimum) / temperature);
    partition += posterior[i];
  }
  Eigen::Matrix<double, 6, 1> mean_gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> gradient_second_moment =
      Eigen::Matrix<double, 6, 6>::Zero();
  Eigen::Matrix<double, 6, 6> local_hessian =
      Eigen::Matrix<double, 6, 6>::Zero();
  for (std::size_t i = 0; i < posterior.size(); ++i) {
    posterior[i] /= partition;
#ifdef GCVO_FPN_CACHE_COMPONENT_SYSTEM
    local_hessian.noalias() += posterior[i] * component_hessians[i];
#else
    local_hessian.noalias() +=
        posterior[i] * jacobians[i].transpose() * precisions[i] *
        jacobians[i];
#endif
    mean_gradient.noalias() += posterior[i] * component_gradients[i];
    if (posterior_curvature || rotation_information_weighting)
      gradient_second_moment.noalias() +=
          posterior[i] * component_gradients[i] *
          component_gradients[i].transpose();
  }
  const Eigen::Matrix<double, 6, 6> missing_information =
      (gradient_second_moment - mean_gradient * mean_gradient.transpose()) /
      temperature;
  if (posterior_curvature)
    local_hessian.noalias() -= missing_information;
  double information_weight = 1.0;
  if (rotation_information_weighting) {
    const double complete = local_hessian.block<3, 3>(0, 0).trace();
    const double missing =
        (gradient_second_moment - mean_gradient * mean_gradient.transpose())
            .block<3, 3>(0, 0).trace() / temperature;
    if (complete > 0.0)
      information_weight = std::clamp((complete - missing) / complete, 0.0, 1.0);
  }
  system->hessian.noalias() += information_weight * local_hessian;
  system->gradient.noalias() += information_weight * mean_gradient;
  system->error += information_weight *
      (minimum - temperature * std::log(
          partition / static_cast<double>(errors.size() + (has_outlier ? 1 : 0))));
  ++system->queries;
#endif
}

#ifdef GCVO_SPEED_PROFILE_SOLVER
struct SolverSpeedBreakdown {
  double pose_cache_seconds = 0.0;
  double forward_seconds = 0.0;
  double reverse_seconds = 0.0;
  double system_other_seconds = 0.0;
  double trust_step_seconds = 0.0;
  double sampled_search_seconds = 0.0;
  double sampled_accumulate_seconds = 0.0;
#ifdef GCVO_GPU_FUSED_SYSTEM
  double gpu_query_prepare_seconds = 0.0;
  double gpu_evaluate_wall_seconds = 0.0;
  double gpu_result_convert_seconds = 0.0;
  double gpu_direction_reduce_seconds = 0.0;
#endif
  std::size_t sampled_queries = 0;
  std::size_t sampled_candidates = 0;
  std::size_t systems = 0;
};

struct SolverQueryTiming {
  double search_seconds = 0.0;
  double accumulate_seconds = 0.0;
  std::size_t candidates = 0;
  bool sampled = false;
};

SolverSpeedBreakdown* active_solver_speed_breakdown = nullptr;

struct ScopedSolverSpeedBreakdown {
  explicit ScopedSolverSpeedBreakdown(SolverSpeedBreakdown* current)
      : previous(active_solver_speed_breakdown) {
    active_solver_speed_breakdown = current;
  }
  ~ScopedSolverSpeedBreakdown() {
    active_solver_speed_breakdown = previous;
  }
  SolverSpeedBreakdown* previous;
};
#endif

#ifdef GCVO_CERTIFIED_KNN_REUSE
struct CertifiedKnnEntry {
  Eigen::Vector3d query = Eigen::Vector3d::Zero();
  double kth_distance = 0.0;
  double outside_lower_bound = std::numeric_limits<double>::infinity();
  std::size_t count = 0;
  bool valid = false;
  bool reused = false;
};

struct CertifiedKnnDirectionCache {
  int neighbors = 0;
  std::vector<CertifiedKnnEntry> entries;
  std::vector<std::size_t> indices;

  void prepare(std::size_t queries, int k) {
    neighbors = k;
    entries.resize(queries);
    indices.resize(queries * static_cast<std::size_t>(k));
  }
};

struct CertifiedKnnPairCache {
  CertifiedKnnDirectionCache forward;
  CertifiedKnnDirectionCache reverse;
};

struct CertifiedKnnStats {
  std::size_t queries = 0;
  std::size_t reused = 0;
};

CertifiedKnnStats* active_certified_knn_stats = nullptr;

struct ScopedCertifiedKnnStats {
  explicit ScopedCertifiedKnnStats(CertifiedKnnStats* current)
      : previous(active_certified_knn_stats) {
    active_certified_knn_stats = current;
  }
  ~ScopedCertifiedKnnStats() { active_certified_knn_stats = previous; }
  CertifiedKnnStats* previous;
};

std::size_t certified_knn_search(
    const small_gicp::PointCloud& target,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    const Eigen::Vector4d& query,
    int neighbors,
    std::size_t query_index,
    const CertifiedKnnDirectionCache* previous,
    CertifiedKnnDirectionCache* next,
    std::vector<std::size_t>* indices,
    std::vector<double>* squared_distances) {
  // The cache never supplies observations from an additional frame: every
  // index remains in this pair's target cloud, and every pose recomputes its
  // own distances, kernel values and posterior moments.
  bool reused = false;
  double outside_lower_bound = std::numeric_limits<double>::infinity();
  std::size_t count = 0;
  if (previous && previous->neighbors == neighbors &&
      query_index < previous->entries.size() && neighbors <= 128) {
    const CertifiedKnnEntry& prior = previous->entries[query_index];
    if (prior.valid && prior.count > 0) {
      const double displacement =
          (query.head<3>() - prior.query).norm();
      const double gap = prior.outside_lower_bound - prior.kth_distance;
      const double safety = 1.0e-9 *
          (1.0 + prior.outside_lower_bound + prior.kth_distance + displacement);
      if (gap > 2.0 * displacement + safety) {
        std::array<std::pair<double, std::size_t>, 128> candidates;
        const std::size_t offset = query_index *
            static_cast<std::size_t>(neighbors);
        for (std::size_t item = 0; item < prior.count; ++item) {
          const std::size_t index = previous->indices[offset + item];
          const double distance =
              (target.point(index) - query).squaredNorm();
          candidates[item] = {distance, index};
        }
        std::sort(candidates.begin(), candidates.begin() + prior.count);
        bool tied = false;
        for (std::size_t item = 1; item < prior.count; ++item)
          tied |= candidates[item].first - candidates[item - 1].first <=
              1.0e-12 * (1.0 + candidates[item].first);
        if (!tied) {
          count = prior.count;
          for (std::size_t item = 0; item < count; ++item) {
            (*squared_distances)[item] = candidates[item].first;
            (*indices)[item] = candidates[item].second;
          }
          outside_lower_bound = std::max(
              0.0, prior.outside_lower_bound - displacement);
          reused = true;
        }
      }
    }
  }
  if (!reused) {
    const std::size_t requested = next
        ? static_cast<std::size_t>(neighbors + 1)
        : static_cast<std::size_t>(neighbors);
    const std::size_t found = tree.knn_search(
        query, requested, indices->data(), squared_distances->data());
    count = std::min(found, static_cast<std::size_t>(neighbors));
    if (found > count)
      outside_lower_bound = std::sqrt(
          std::max(0.0, (*squared_distances)[count]));
  }
  if (next) {
    CertifiedKnnEntry& entry = next->entries[query_index];
    entry.query = query.head<3>();
    entry.kth_distance = count > 0
        ? std::sqrt(std::max(0.0, (*squared_distances)[count - 1]))
        : 0.0;
    entry.outside_lower_bound = outside_lower_bound;
    entry.count = count;
    entry.valid = true;
    entry.reused = reused;
    const std::size_t offset = query_index *
        static_cast<std::size_t>(neighbors);
    for (std::size_t item = 0; item < count; ++item)
      next->indices[offset + item] = (*indices)[item];
  }
  return count;
}
#endif

ConditionalSystem conditional_direction(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Isometry3d& transform,
    double maximum_correspondence_distance,
    int neighbors,
    double temperature,
    double bandwidth_squared,
    double radial_scale_squared,
    double outlier_energy,
    bool query_moving,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr,
    double feature_length = 0.05,
    bool posterior_curvature = false,
    bool rotated_covariance_gradient = false,
    double compact_support_squared =
        std::numeric_limits<double>::infinity(),
    bool rotation_information_weighting = false,
    std::size_t compact_support_exempt_candidates = 0,
    const TransformedMovingCache* moving_cache = nullptr,
    const std::vector<AxialCovariance>* fixed_axial = nullptr,
    bool normalized_covariance_score = false,
    const small_gicp::PointCloud* responsibility_fixed = nullptr,
    const small_gicp::PointCloud* responsibility_moving = nullptr
#ifdef GCVO_CERTIFIED_KNN_REUSE
    , const CertifiedKnnDirectionCache* previous_neighbors = nullptr
    , CertifiedKnnDirectionCache* next_neighbors = nullptr
#endif
#ifdef GCVO_GPU_EXACT_KNN
    , GpuKnnPair* gpu_pair = nullptr
#endif
    ) {
#if defined(GCVO_SPEED_PROFILE_SOLVER) && defined(GCVO_GPU_FUSED_SYSTEM)
  const auto gpu_direction_started = std::chrono::steady_clock::now();
#endif
  ConditionalSystem system;
#ifdef GCVO_FP_EXACT_PROFILE_20261007
  if (fpcvo_fp_20261007::active(bandwidth_squared)) {
    fpcvo_fp_20261007::prepare(fixed,fixed_tree);
    fpcvo_fp_20261007::prepare(moving,moving_tree);
  }
#endif
#ifdef GCVO_SPLIT_BUDGET_20261008
  if (split_budget_20261008::enabled()) {
    if (fixed_features || moving_features || posterior_curvature ||
        rotated_covariance_gradient || normalized_covariance_score ||
        responsibility_fixed || responsibility_moving || radial_scale_squared > 0. ||
        std::isfinite(compact_support_squared))
      throw std::invalid_argument("split ablation supports only the frozen KITTI objective");
    split_budget_20261008::prepare(fixed,fixed_tree);
    split_budget_20261008::prepare(moving,moving_tree);
  }
#endif
  const double maximum_squared =
      maximum_correspondence_distance * maximum_correspondence_distance;
  std::vector<std::size_t> indices(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
      + 1
#endif
      );
  std::vector<double> squared_distances(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
      + 1
#endif
      );
#ifdef GCVO_CERTIFIED_KNN_REUSE
  if (next_neighbors)
    next_neighbors->prepare(query_moving ? moving.size() : fixed.size(),
                            neighbors);
#endif
#if defined(GCVO_PARALLEL_QUERIES) && !defined(GCVO_GPU_FUSED_SYSTEM)
  std::vector<ConditionalSystem> query_systems(query_moving ? moving.size() : fixed.size());
#endif
#if defined(GCVO_SPEED_PROFILE_SOLVER) && !defined(GCVO_GPU_FUSED_SYSTEM)
  std::vector<SolverQueryTiming> query_timings(
      query_moving ? moving.size() : fixed.size());
#endif
#ifdef GCVO_GPU_EXACT_KNN
  if (!gpu_pair
#ifndef GCVO_GPU_DEVICE_POSE
      || !moving_cache
#endif
      )
    throw std::invalid_argument("GPU KNN needs a stage context and pose cache");
  std::vector<Eigen::Vector4d> reverse_queries;
#ifndef GCVO_GPU_FUSED_SYSTEM
  const fpn_gpu::KnnBatch* gpu_batch = nullptr;
#endif
  if (query_moving) {
#ifndef GCVO_GPU_FUSED_SYSTEM
    gpu_batch = &gpu_pair->fixed.search(moving_cache->points, neighbors + 1);
#endif
  } else {
#ifndef GCVO_GPU_DEVICE_POSE
    const Eigen::Isometry3d inverse_for_gpu = transform.inverse();
    reverse_queries.resize(fixed.size());
#pragma omp parallel for schedule(static)
    for (std::size_t fixed_index = 0; fixed_index < fixed.size(); ++fixed_index)
      reverse_queries[fixed_index] = inverse_for_gpu * fixed.point(fixed_index);
#endif
#ifndef GCVO_GPU_FUSED_SYSTEM
    gpu_batch = &gpu_pair->moving.search(reverse_queries, neighbors + 1);
#endif
  }
#ifdef GCVO_GPU_FUSED_SYSTEM
  if (fixed_features || moving_features || posterior_curvature ||
      rotated_covariance_gradient || rotation_information_weighting ||
      normalized_covariance_score || responsibility_fixed ||
      responsibility_moving)
    throw std::invalid_argument("fused V3 backend does not cover this score variant");
  fpn_gpu::V3KernelParameters parameters;
  const auto& ablation_parameters=unified_ablation::config();
  parameters.endpoint_evidence_mode=1;
  parameters.ablation_flags=ablation_parameters.kernel_flags;
  parameters.direct_score_enabled=true;
  parameters.direct_steps=ablation_parameters.shared_steps;
  parameters.direct_initialization=ablation_parameters.shared_initialization;
  parameters.direct_temperature=ablation_parameters.shared_temperature;
  parameters.direct_damping=ablation_parameters.shared_damping;
  parameters.direct_tolerance=ablation_parameters.shared_tolerance;
  if(neighbors>32 || radial_scale_squared!=0. || !std::isinf(compact_support_squared))
    throw std::invalid_argument("Unsupported unified ablation score configuration");

  parameters.neighbors = neighbors;
  parameters.maximum_squared = maximum_squared;
  parameters.temperature = temperature;
  parameters.bandwidth_squared = bandwidth_squared;
  parameters.radial_scale_squared = radial_scale_squared;
  parameters.outlier_energy = outlier_energy;
  parameters.compact_support_squared = compact_support_squared;
  parameters.compact_support_exempt_candidates =
      compact_support_exempt_candidates;
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
  const std::vector<double>* query_masses = diagnostic_query_mass_enabled
      ? &diagnostic_query_masses.at(query_moving ? &moving : &fixed)
      : nullptr;
  double valid_query_mass = 0.0;
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const auto gpu_evaluate_started = std::chrono::steady_clock::now();
#endif
  const std::vector<fpn_gpu::GpuQuerySystem>* gpu_systems = nullptr;
#ifdef GCVO_GPU_BLOCK_REDUCTION
  fpn_gpu::GpuBlockBatch gpu_blocks;
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    !defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
  if (query_masses) {
#ifdef GCVO_GPU_DEVICE_POSE
    gpu_systems = &gpu_pair->fused.evaluate_prepared(query_moving, parameters);
#else
    gpu_systems = &gpu_pair->fused.evaluate(
        query_moving,
        query_moving ? moving_cache->points : reverse_queries,
        parameters);
#endif
  } else
#endif
  {
#ifdef GCVO_GPU_DEVICE_POSE
    gpu_blocks = gpu_pair->fused.evaluate_reduced_prepared(
        query_moving, parameters);
#else
    gpu_blocks = gpu_pair->fused.evaluate_reduced(
        query_moving,
        query_moving ? moving_cache->points : reverse_queries,
        parameters);
#endif
  }
#else
  gpu_systems = &gpu_pair->fused.evaluate(
      query_moving,
      query_moving ? moving_cache->points : reverse_queries,
      parameters);
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const auto gpu_evaluate_done = std::chrono::steady_clock::now();
#endif
  const std::size_t query_count = query_moving ? moving.size() : fixed.size();
#ifdef GCVO_GPU_BLOCK_REDUCTION
  if (!gpu_systems) {
    for (std::size_t index = 0; index < gpu_blocks.count; ++index) {
      const auto& values = gpu_blocks.blocks[index].values;
      for (int row = 0; row < 6; ++row) {
        system.gradient(row) += values[36 + row];
        for (int column = 0; column < 6; ++column)
          system.hessian(row, column) += values[row * 6 + column];
      }
      system.error += values[42];
      system.queries += static_cast<std::size_t>(values[43]);
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
      if (query_masses) valid_query_mass += values[44];
#endif
    }
  }
#endif
  if (gpu_systems) {
    for (std::size_t index = 0; index < query_count; ++index) {
      const auto& gpu = (*gpu_systems)[index];
      if (!gpu.valid) continue;
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
      if (query_masses) {
        // Extent-aware frozen V3 weighs each whole query by its represented
        // raw-sample count. Unit mass changes the sparse-object estimator.
        ConditionalSystem query;
        for (int row = 0; row < 6; ++row) {
          query.gradient(row) = gpu.gradient[row];
          for (int column = 0; column < 6; ++column)
            query.hessian(row, column) = gpu.hessian[row * 6 + column];
        }
        query.error = gpu.error;
        const double mass = (*query_masses)[index];
        valid_query_mass += mass;
        system.hessian += mass * query.hessian;
        system.gradient += mass * query.gradient;
        system.error += mass * query.error;
        ++system.queries;
        continue;
      }
#endif
      for (int row = 0; row < 6; ++row) {
        system.gradient(row) += gpu.gradient[row];
        for (int column = 0; column < 6; ++column)
          system.hessian(row, column) += gpu.hessian[row * 6 + column];
      }
      system.error += gpu.error;
      ++system.queries;
    }
  }
  gpu_pair->queries.fetch_add(query_count, std::memory_order_relaxed);
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const auto gpu_conversion_done = std::chrono::steady_clock::now();
  if (active_solver_speed_breakdown) {
    auto seconds = [](auto first, auto last) {
      return std::chrono::duration<double>(last - first).count();
    };
    auto& speed = *active_solver_speed_breakdown;
    speed.gpu_query_prepare_seconds +=
        seconds(gpu_direction_started, gpu_evaluate_started);
    speed.gpu_evaluate_wall_seconds +=
        seconds(gpu_evaluate_started, gpu_evaluate_done);
    speed.gpu_direction_reduce_seconds +=
        seconds(gpu_evaluate_done, gpu_conversion_done);
  }
#endif
  if (system.queries > 0) {
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
    const double scale = query_masses
        ? 1.0 / std::max(valid_query_mass, 1e-30)
        : 1.0 / static_cast<double>(system.queries);
#else
    const double scale = 1.0 / static_cast<double>(system.queries);
#endif
    system.hessian *= scale;
    system.gradient *= scale;
    system.error *= scale;
  }
#ifdef GCVO_GPU_BLOCK_VALIDATE
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
  if (!query_masses) {
#endif
  ConditionalSystem oracle;
  const auto& full = gpu_pair->fused.download_last_query_systems();
  for (std::size_t index = 0; index < query_count; ++index) {
    const auto& gpu = full[index];
    if (!gpu.valid) continue;
    for (int row = 0; row < 6; ++row) {
      oracle.gradient(row) += gpu.gradient[row];
      for (int column = 0; column < 6; ++column)
        oracle.hessian(row, column) += gpu.hessian[row * 6 + column];
    }
    oracle.error += gpu.error;
    ++oracle.queries;
  }
  if (oracle.queries != system.queries)
    throw std::runtime_error("GPU block reduction changed matched-query count");
  if (oracle.queries > 0) {
    const double scale = 1.0 / static_cast<double>(oracle.queries);
    oracle.hessian *= scale;
    oracle.gradient *= scale;
    oracle.error *= scale;
  }
  const double hessian_abs =
      (oracle.hessian - system.hessian).cwiseAbs().maxCoeff();
  const double gradient_abs =
      (oracle.gradient - system.gradient).cwiseAbs().maxCoeff();
  const double error_abs = std::abs(oracle.error - system.error);
  gpu_pair->block_validation_hessian_abs =
      std::max(gpu_pair->block_validation_hessian_abs, hessian_abs);
  gpu_pair->block_validation_gradient_abs =
      std::max(gpu_pair->block_validation_gradient_abs, gradient_abs);
  gpu_pair->block_validation_error_abs =
      std::max(gpu_pair->block_validation_error_abs, error_abs);
  ++gpu_pair->block_validation_directions;
  if (!std::isfinite(hessian_abs + gradient_abs + error_abs) ||
      hessian_abs > 1e-10 * (1.0 + oracle.hessian.cwiseAbs().maxCoeff()) ||
      gradient_abs > 1e-10 * (1.0 + oracle.gradient.cwiseAbs().maxCoeff()) ||
      error_abs > 1e-10 * (1.0 + std::abs(oracle.error)))
    throw std::runtime_error("GPU block reduction exceeded numerical tolerance");
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
  }
#endif
#endif
  return system;
#endif  // GCVO_GPU_FUSED_SYSTEM
#endif  // GCVO_GPU_EXACT_KNN
#ifndef GCVO_GPU_FUSED_SYSTEM
  if (query_moving) {
#ifdef GCVO_PARALLEL_QUERIES
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t moving_index = 0; moving_index < moving.size();
         ++moving_index) {
#ifdef GCVO_PARALLEL_QUERIES
      auto& system = query_systems[moving_index];
#ifdef GCVO_FPN_REUSE_QUERY_WORKSPACE
      static thread_local std::vector<std::size_t> indices;
      static thread_local std::vector<double> squared_distances;
      static thread_local std::vector<std::size_t> accepted;
      indices.resize(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      squared_distances.resize(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      accepted.clear();
#else
      std::vector<std::size_t> indices(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      std::vector<double> squared_distances(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
#endif
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
      const bool speed_sampled = active_solver_speed_breakdown &&
          ((moving_index & 63u) == 0u);
      const auto speed_search_started = speed_sampled
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
#endif
      const Eigen::Vector4d query = moving_cache
          ? moving_cache->points[moving_index]
          : transform * moving.point(moving_index);
      const std::size_t count =
#ifdef GCVO_GPU_EXACT_KNN
          gpu_knn_search_checked(fixed, fixed_tree, query, *gpu_batch,
                                 moving_index, neighbors, gpu_pair,
                                 &indices, &squared_distances);
#elif defined(GCVO_CERTIFIED_KNN_REUSE)
          certified_knn_search(fixed, fixed_tree, query, neighbors,
                               moving_index, previous_neighbors, next_neighbors,
                               &indices, &squared_distances);
#else
          fixed_tree.knn_search(
              query, neighbors, indices.data(), squared_distances.data());
#endif
#ifndef GCVO_FPN_REUSE_QUERY_WORKSPACE
      std::vector<std::size_t> accepted;
#endif
      accepted.reserve(count);
      for (std::size_t i = 0; i < count; ++i)
        if (squared_distances[i] <= maximum_squared)
          accepted.push_back(indices[i]);
#ifdef GCVO_SPEED_PROFILE_SOLVER
      const auto speed_search_done = speed_sampled
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
#endif
      accumulate_moving_query(fixed, moving, transform, moving_index,
                              accepted, temperature, bandwidth_squared,
                              radial_scale_squared, outlier_energy, &system,
                              fixed_features, moving_features, feature_length,
                              posterior_curvature,
                              rotated_covariance_gradient,
                              compact_support_squared,
                              rotation_information_weighting,
                              compact_support_exempt_candidates,
                              moving_cache, fixed_axial,
                              normalized_covariance_score,
                              responsibility_fixed, responsibility_moving);
#ifdef GCVO_SPEED_PROFILE_SOLVER
      if (speed_sampled) {
        SolverQueryTiming& timing = query_timings[moving_index];
        const auto speed_accumulate_done = std::chrono::steady_clock::now();
        timing.search_seconds = std::chrono::duration<double>(
            speed_search_done - speed_search_started).count();
        timing.accumulate_seconds = std::chrono::duration<double>(
            speed_accumulate_done - speed_search_done).count();
        timing.candidates = accepted.size();
        timing.sampled = true;
      }
#endif
    }
  } else {
    const Eigen::Isometry3d inverse = transform.inverse();
#ifdef GCVO_PARALLEL_QUERIES
#pragma omp parallel for schedule(static)
#endif
    for (std::size_t fixed_index = 0; fixed_index < fixed.size(); ++fixed_index) {
#ifdef GCVO_PARALLEL_QUERIES
      auto& system = query_systems[fixed_index];
#ifdef GCVO_FPN_REUSE_QUERY_WORKSPACE
      static thread_local std::vector<std::size_t> indices;
      static thread_local std::vector<double> squared_distances;
      static thread_local std::vector<std::size_t> accepted;
      indices.resize(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      squared_distances.resize(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      accepted.clear();
#else
      std::vector<std::size_t> indices(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
      std::vector<double> squared_distances(neighbors
#ifdef GCVO_CERTIFIED_KNN_REUSE
          + 1
#endif
          );
#endif
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
      const bool speed_sampled = active_solver_speed_breakdown &&
          ((fixed_index & 63u) == 0u);
      const auto speed_search_started = speed_sampled
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
#endif
      const Eigen::Vector4d query = inverse * fixed.point(fixed_index);
      const std::size_t count =
#ifdef GCVO_GPU_EXACT_KNN
          gpu_knn_search_checked(moving, moving_tree, query, *gpu_batch,
                                 fixed_index, neighbors, gpu_pair,
                                 &indices, &squared_distances);
#elif defined(GCVO_CERTIFIED_KNN_REUSE)
          certified_knn_search(moving, moving_tree, query, neighbors,
                               fixed_index, previous_neighbors, next_neighbors,
                               &indices, &squared_distances);
#else
          moving_tree.knn_search(
              query, neighbors, indices.data(), squared_distances.data());
#endif
#ifndef GCVO_FPN_REUSE_QUERY_WORKSPACE
      std::vector<std::size_t> accepted;
#endif
      accepted.reserve(count);
      for (std::size_t i = 0; i < count; ++i)
        if (squared_distances[i] <= maximum_squared)
          accepted.push_back(indices[i]);
#ifdef GCVO_SPEED_PROFILE_SOLVER
      const auto speed_search_done = speed_sampled
          ? std::chrono::steady_clock::now()
          : std::chrono::steady_clock::time_point{};
#endif
      accumulate_query(fixed, moving, transform, fixed_index, accepted,
                       temperature, bandwidth_squared, radial_scale_squared,
                       outlier_energy, &system, fixed_features,
                       moving_features, feature_length,
                       posterior_curvature,
                       rotated_covariance_gradient,
                       compact_support_squared,
                       rotation_information_weighting,
                       compact_support_exempt_candidates,
                       moving_cache, fixed_axial,
                       normalized_covariance_score,
                       responsibility_fixed, responsibility_moving);
#ifdef GCVO_SPEED_PROFILE_SOLVER
      if (speed_sampled) {
        SolverQueryTiming& timing = query_timings[fixed_index];
        const auto speed_accumulate_done = std::chrono::steady_clock::now();
        timing.search_seconds = std::chrono::duration<double>(
            speed_search_done - speed_search_started).count();
        timing.accumulate_seconds = std::chrono::duration<double>(
            speed_accumulate_done - speed_search_done).count();
        timing.candidates = accepted.size();
        timing.sampled = true;
      }
#endif
    }
  }
#endif  // GCVO_GPU_FUSED_SYSTEM
#ifndef GCVO_GPU_FUSED_SYSTEM
#ifdef GCVO_CERTIFIED_KNN_REUSE
  if (active_certified_knn_stats && next_neighbors) {
    for (const CertifiedKnnEntry& entry : next_neighbors->entries) {
      ++active_certified_knn_stats->queries;
      active_certified_knn_stats->reused += entry.reused;
    }
  }
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  if (active_solver_speed_breakdown) {
    for (const SolverQueryTiming& timing : query_timings) {
      if (!timing.sampled) continue;
      active_solver_speed_breakdown->sampled_search_seconds +=
          timing.search_seconds;
      active_solver_speed_breakdown->sampled_accumulate_seconds +=
          timing.accumulate_seconds;
      active_solver_speed_breakdown->sampled_candidates += timing.candidates;
      ++active_solver_speed_breakdown->sampled_queries;
    }
  }
#endif
#ifdef GCVO_PARALLEL_QUERIES
  // Fixed query order keeps the reduction independent of thread scheduling.
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
  // Two literally separate reductions: the unit-mass branch below is the
  // frozen accumulation, so disabling the multiplicity mass reproduces the
  // frozen arithmetic bit for bit (no fused multiply-add contraction).
  if (diagnostic_query_mass_enabled) {
    double diagnostic_mass=0.;std::size_t diagnostic_index=0;
    const auto& diagnostic_weights=
        diagnostic_query_masses.at(query_moving?&moving:&fixed);
#ifdef GCVO_MRFPN_TRIM_QUERY_FRACTION
    // Robust reduction for partial overlap: keep the best
    // (1 - fraction) of the per-query soft-min energies at the current pose.
    // Queries whose best candidate is a spurious partner carry the largest
    // energies and are the ones that pull a partial-overlap alignment away
    // from the true basin.
    std::vector<double> trim_energies;
    trim_energies.reserve(query_systems.size());
    if (diagnostic_query_trim_enabled)
      for (const auto& query : query_systems)
        if (query.queries) trim_energies.push_back(query.error);
    double trim_threshold = std::numeric_limits<double>::infinity();
    if (!trim_energies.empty()) {
      const double keep_fraction = 1.0 - diagnostic_query_trim_fraction;
      std::size_t keep = static_cast<std::size_t>(
          std::floor(keep_fraction * static_cast<double>(trim_energies.size())));
      keep = std::min(std::max<std::size_t>(keep, 1), trim_energies.size());
      std::nth_element(trim_energies.begin(),
                       trim_energies.begin() + (keep - 1),
                       trim_energies.end());
      trim_threshold = trim_energies[keep - 1];
    }
#endif
    for (const auto& query : query_systems) {
      double weight=diagnostic_weights[diagnostic_index++];
#ifdef GCVO_MRFPN_TRIM_QUERY_FRACTION
      if (diagnostic_query_trim_enabled && query.queries &&
          query.error > trim_threshold) weight = 0.0;
#endif
      if(query.queries)diagnostic_mass+=weight;
      system.hessian += weight*query.hessian;
      system.gradient += weight*query.gradient;
      system.error += weight*query.error;
      system.queries += query.queries;
    }
    if (system.queries > 0) {
      const double scale=1./std::max(diagnostic_mass,1e-30);
      system.hessian *= scale;
      system.gradient *= scale;
      system.error *= scale;
    }
    return system;
  }
#endif
  for (const auto& query : query_systems) {
    system.hessian += query.hessian;
    system.gradient += query.gradient;
    system.error += query.error;
    system.queries += query.queries;
  }
#endif
  if (system.queries > 0) {
    const double scale = 1.0 / static_cast<double>(system.queries);
    system.hessian *= scale;
    system.gradient *= scale;
    system.error *= scale;
  }
  return system;
#endif  // GCVO_GPU_FUSED_SYSTEM
}

ConditionalSystem bilateral_system(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Isometry3d& transform,
    double maximum_correspondence_distance,
    int neighbors,
    double temperature,
    double bandwidth_squared,
    double radial_scale_squared,
    double outlier_energy,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr,
    double feature_length = 0.05,
    bool posterior_curvature = false,
    bool rotated_covariance_gradient = false,
    double compact_support_squared =
        std::numeric_limits<double>::infinity(),
    bool rotation_information_weighting = false,
    std::size_t compact_support_exempt_candidates = 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
    , const Eigen::Matrix<double, 6, 6>* motion_metric = nullptr
#endif
    , bool normalized_covariance_score = false
    , const small_gicp::PointCloud* responsibility_fixed = nullptr
    , const small_gicp::PointCloud* responsibility_moving = nullptr
#ifdef GCVO_CERTIFIED_KNN_REUSE
    , const CertifiedKnnPairCache* previous_neighbors = nullptr
    , CertifiedKnnPairCache* next_neighbors = nullptr
#endif
#ifdef GCVO_GPU_EXACT_KNN
    , GpuKnnPair* gpu_pair = nullptr
#endif
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
    , bool fixed_support_inner = false
#endif
#if defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
    , bool energy_only_trial = false
    , bool last_exact_support = false
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    , const double* trial_current_error = nullptr
    , bool* trial_normals_available = nullptr
#endif
    ) {
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const auto speed_system_started = std::chrono::steady_clock::now();
#endif
#ifdef GCVO_FPN_POSE_CACHE
#ifndef GCVO_GPU_DEVICE_POSE
  const TransformedMovingCache moving_cache(moving, transform);
  const TransformedMovingCache* moving_cache_pointer = &moving_cache;
#else
  const TransformedMovingCache* moving_cache_pointer = nullptr;
#endif
#else
  const TransformedMovingCache* moving_cache_pointer = nullptr;
#endif
#ifdef GCVO_FPN_ANALYTIC_PRECISION
  const std::vector<AxialCovariance>* fixed_axial =
      find_axial_covariances(fixed);
#else
  const std::vector<AxialCovariance>* fixed_axial = nullptr;
#endif
#ifdef GCVO_GPU_FUSED_SYSTEM
  if (!gpu_pair)
    throw std::invalid_argument("fused V3 system needs a stage context");
#ifdef GCVO_GPU_DEVICE_POSE
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  if (!last_exact_support)
#endif
  gpu_pair->fused.set_pose_device(transform);
#else
  gpu_pair->fused.set_pose(moving_cache.points,
                           moving_cache.covariances,
                           moving_cache.jacobians);
#endif
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const auto speed_pose_cache_done = std::chrono::steady_clock::now();
  std::chrono::steady_clock::time_point speed_forward_done;
  std::chrono::steady_clock::time_point speed_reverse_done;
#endif
  ConditionalSystem forward;
  ConditionalSystem reverse;
#ifdef GCVO_GPU_BIDIRECTIONAL_BATCH
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    !defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
  // The compact GPU block sum assumes unit query mass. The frozen
  // extent-aware schedule uses raw-sample multiplicity instead, so evaluate
  // its two directions separately and retain the original ordered weighted
  // reduction until a mass-aware GPU reducer is validated.
  if (!diagnostic_query_mass_enabled) {
#else
  {
#endif
  if (fixed_features || moving_features || posterior_curvature ||
      rotated_covariance_gradient || rotation_information_weighting ||
      normalized_covariance_score || responsibility_fixed ||
      responsibility_moving)
    throw std::invalid_argument("bidirectional V3 backend does not cover this score variant");
  fpn_gpu::V3KernelParameters parameters;
  const auto& ablation_parameters=unified_ablation::config();
  parameters.endpoint_evidence_mode=1;
  parameters.ablation_flags=ablation_parameters.kernel_flags;
  parameters.direct_score_enabled=true;
  parameters.direct_steps=ablation_parameters.shared_steps;
  parameters.direct_initialization=ablation_parameters.shared_initialization;
  parameters.direct_temperature=ablation_parameters.shared_temperature;
  parameters.direct_damping=ablation_parameters.shared_damping;
  parameters.direct_tolerance=ablation_parameters.shared_tolerance;
  if(neighbors>32 || radial_scale_squared!=0. || !std::isinf(compact_support_squared))
    throw std::invalid_argument("Unsupported unified ablation score configuration");

  parameters.neighbors = neighbors;
  parameters.maximum_squared = maximum_correspondence_distance *
                               maximum_correspondence_distance;
  parameters.temperature = temperature;
  parameters.bandwidth_squared = bandwidth_squared;
  parameters.radial_scale_squared = radial_scale_squared;
  parameters.outlier_energy = outlier_energy;
  parameters.compact_support_squared = compact_support_squared;
  parameters.compact_support_exempt_candidates =
      compact_support_exempt_candidates;
  auto evaluate_ablation_directions = [&]() -> fpn_gpu::GpuBidirectionalBatch {
    const int direction=unified_ablation::config().direction;
    if(direction==0) return gpu_pair->fused.evaluate_both_reduced_prepared(parameters);
    fpn_gpu::GpuBidirectionalBatch batch;
    if(direction==1) batch.forward=gpu_pair->fused.evaluate_reduced_prepared(true,parameters);
    else batch.reverse=gpu_pair->fused.evaluate_reduced_prepared(false,parameters);
    return batch;
  };
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  fpn_gpu::GpuTangentCurvatureBatch20261006 tangent_batch;
  const bool request_tangent=tangent_curvature_solver_20261006::active;
  const auto gpu_both=request_tangent ?
      (tangent_batch=gpu_pair->fused.evaluate_both_tangent_curvature_prepared(parameters)).measured :
      evaluate_ablation_directions();
#else
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
  const auto gpu_both = fixed_support_inner
      ? gpu_pair->fused.evaluate_both_fixed_support_prepared(parameters)
      : evaluate_ablation_directions();
#elif defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
  const auto gpu_both = trial_current_error
      ? gpu_pair->fused.evaluate_both_trial_transaction_prepared(
          parameters, *trial_current_error,
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
          diagnostic_query_mass_enabled
#else
          false
#endif
          )
      : evaluate_ablation_directions();
  if (trial_normals_available) *trial_normals_available = gpu_both.normals_available;
#elif defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
  const auto gpu_both = last_exact_support
      ? gpu_pair->fused.complete_last_cached_trial_prepared(parameters, transform)
      : energy_only_trial
          ? gpu_pair->fused.evaluate_both_cached_trial_energy_prepared(parameters)
          : evaluate_ablation_directions();
#elif defined(GCVO_GPU_ENERGY_TRIAL)
  const auto gpu_both = last_exact_support
      ? gpu_pair->fused.evaluate_both_last_exact_support_prepared(parameters)
      : energy_only_trial
          ? gpu_pair->fused.evaluate_both_energy_only_prepared(parameters)
          : evaluate_ablation_directions();
#else
  const auto gpu_both =
#ifdef GCVO_GPU_GROUPED_ONLY_BODY_20261005
      gpu_pair->fused.evaluate_both_blocks_only_prepared(parameters);
#elif defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004)
      gpu_pair->fused.evaluate_both_totals_only_prepared(parameters);
#elif defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004)
      gpu_pair->fused.evaluate_both_summed_prepared(parameters);
#else
      evaluate_ablation_directions();
#endif
#endif
#endif  // independent tangent FULL/auxiliary view
  auto summarize_blocks = [](const fpn_gpu::GpuBlockBatch& batch) {
    ConditionalSystem system;
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
    double valid_query_mass = 0.0;
#endif
    for (std::size_t index = 0; index < batch.count; ++index) {
      const auto& values = batch.blocks[index].values;
      for (int row = 0; row < 6; ++row) {
        system.gradient(row) += values[36 + row];
        for (int column = 0; column < 6; ++column)
          system.hessian(row, column) += values[row * 6 + column];
      }
      system.error += values[42];
      system.queries += static_cast<std::size_t>(values[43]);
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
      if (diagnostic_query_mass_enabled) valid_query_mass += values[44];
#endif
    }
    if (system.queries > 0) {
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
      const double scale = diagnostic_query_mass_enabled
          ? 1.0 / std::max(valid_query_mass, 1e-30)
          : 1.0 / static_cast<double>(system.queries);
#else
      const double scale = 1.0 / static_cast<double>(system.queries);
#endif
      system.hessian *= scale;
      system.gradient *= scale;
      system.error *= scale;
    }
    return system;
  };
  forward = summarize_blocks(gpu_both.forward);
#ifdef GCVO_SPEED_PROFILE_SOLVER
  speed_forward_done = std::chrono::steady_clock::now();
#endif
  reverse = summarize_blocks(gpu_both.reverse);
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  if(request_tangent && tangent_batch.auxiliary_available) {
    auto summarize_covariance=[](ConditionalSystem& system,const fpn_gpu::GpuTangentCovarianceSide20261006& side) {
      for(std::size_t i=0;i<side.count;++i) {
        int field=0;
        for(int r=0;r<6;++r)for(int c=0;c<=r;++c) {
          const double value=side.blocks[i].covariance[field++];
          system.tangent_covariance(r,c)+=value;
          if(c!=r)system.tangent_covariance(c,r)+=value;
        }
      }
      if(system.queries)system.tangent_covariance/=static_cast<double>(system.queries);
      system.tangent_available=system.tangent_covariance.allFinite();
    };
    summarize_covariance(forward,tangent_batch.forward);summarize_covariance(reverse,tangent_batch.reverse);
  }
#endif
#ifdef GCVO_GPU_DUAL_VALIDATE
  const ConditionalSystem serial_forward = summarize_blocks(
      gpu_pair->fused.evaluate_reduced_prepared(true, parameters));
  const ConditionalSystem serial_reverse = summarize_blocks(
      gpu_pair->fused.evaluate_reduced_prepared(false, parameters));
  auto verify_direction = [&](const ConditionalSystem& dual,
                              const ConditionalSystem& serial) {
    if (dual.queries != serial.queries)
      throw std::runtime_error("GPU dual streams changed query count");
    const double hessian_abs =
        (dual.hessian - serial.hessian).cwiseAbs().maxCoeff();
    const double gradient_abs =
        (dual.gradient - serial.gradient).cwiseAbs().maxCoeff();
    const double error_abs = std::abs(dual.error - serial.error);
    gpu_pair->dual_validation_hessian_abs =
        std::max(gpu_pair->dual_validation_hessian_abs, hessian_abs);
    gpu_pair->dual_validation_gradient_abs =
        std::max(gpu_pair->dual_validation_gradient_abs, gradient_abs);
    gpu_pair->dual_validation_error_abs =
        std::max(gpu_pair->dual_validation_error_abs, error_abs);
    if (!std::isfinite(hessian_abs + gradient_abs + error_abs) ||
        hessian_abs > 1e-10 * (1.0 + serial.hessian.cwiseAbs().maxCoeff()) ||
        gradient_abs > 1e-10 * (1.0 + serial.gradient.cwiseAbs().maxCoeff()) ||
        error_abs > 1e-10 * (1.0 + std::abs(serial.error)))
      throw std::runtime_error("GPU dual streams changed conditional system");
  };
  verify_direction(forward, serial_forward);
  verify_direction(reverse, serial_reverse);
  ++gpu_pair->dual_validation_systems;
#endif
  gpu_pair->queries.fetch_add(fixed.size() + moving.size(),
                              std::memory_order_relaxed);
#ifdef GCVO_SPEED_PROFILE_SOLVER
  speed_reverse_done = std::chrono::steady_clock::now();
#endif
  }
#if defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
    !defined(GCVO_GPU_MASS_BLOCK_REDUCTION)
  else
#endif
#endif  // GCVO_GPU_BIDIRECTIONAL_BATCH
#if !defined(GCVO_GPU_BIDIRECTIONAL_BATCH) || \
    (defined(GCVO_DIAGNOSTIC_QUERY_MASS) && \
     !defined(GCVO_GPU_MASS_BLOCK_REDUCTION))
  {
  forward = conditional_direction(
      fixed, moving, fixed_tree, moving_tree, transform,
      maximum_correspondence_distance, neighbors, temperature,
      bandwidth_squared, radial_scale_squared, outlier_energy, true,
      fixed_features, moving_features, feature_length, posterior_curvature,
      rotated_covariance_gradient, compact_support_squared,
      rotation_information_weighting, compact_support_exempt_candidates,
      moving_cache_pointer, fixed_axial, normalized_covariance_score,
      responsibility_fixed, responsibility_moving
#ifdef GCVO_CERTIFIED_KNN_REUSE
      , previous_neighbors ? &previous_neighbors->forward : nullptr
      , next_neighbors ? &next_neighbors->forward : nullptr
#endif
#ifdef GCVO_GPU_EXACT_KNN
      , gpu_pair
#endif
      );
#ifdef GCVO_SPEED_PROFILE_SOLVER
  speed_forward_done = std::chrono::steady_clock::now();
#endif
  reverse = conditional_direction(
      fixed, moving, fixed_tree, moving_tree, transform,
      maximum_correspondence_distance, neighbors, temperature,
      bandwidth_squared, radial_scale_squared, outlier_energy, false,
      fixed_features, moving_features, feature_length, posterior_curvature,
      rotated_covariance_gradient, compact_support_squared,
      rotation_information_weighting, compact_support_exempt_candidates,
      moving_cache_pointer, fixed_axial, normalized_covariance_score,
      responsibility_fixed, responsibility_moving
#ifdef GCVO_CERTIFIED_KNN_REUSE
      , previous_neighbors ? &previous_neighbors->reverse : nullptr
      , next_neighbors ? &next_neighbors->reverse : nullptr
#endif
#ifdef GCVO_GPU_EXACT_KNN
      , gpu_pair
#endif
      );
#ifdef GCVO_SPEED_PROFILE_SOLVER
  speed_reverse_done = std::chrono::steady_clock::now();
#endif
  }
#endif
  ConditionalSystem result;
#ifdef GCVO_MRFPN_COMMON_DIRECTION_SCALE
  // Both directions are already normalized by their own matched-query count.
  // Re-scale them to a common geometric-mean normalization so that a
  // difference in the two matched-query counts cannot differentially dilute
  // the two directions (support/visibility asymmetry).
  {
    const double forward_count =
        static_cast<double>(std::max<std::size_t>(1, forward.queries));
    const double reverse_count =
        static_cast<double>(std::max<std::size_t>(1, reverse.queries));
    const double forward_scale = std::sqrt(reverse_count / forward_count);
    const double reverse_scale = 1.0 / forward_scale;
    result.hessian = 0.5 * (forward_scale * forward.hessian +
                            reverse_scale * reverse.hessian);
    result.gradient = 0.5 * (forward_scale * forward.gradient +
                             reverse_scale * reverse.gradient);
    result.error = 0.5 * (forward_scale * forward.error +
                          reverse_scale * reverse.error);
  }
#else
#ifdef GCVO_MRFPN_FORWARD_ONLY
  result.hessian = forward.hessian;
  result.gradient = forward.gradient;
  result.error = forward.error;
#elif defined(GCVO_MRFPN_REVERSE_ONLY)
  result.hessian = reverse.hessian;
  result.gradient = reverse.gradient;
  result.error = reverse.error;
#else
  result.hessian = 0.5 * (forward.hessian + reverse.hessian);
  result.gradient = 0.5 * (forward.gradient + reverse.gradient);
  result.error = 0.5 * (forward.error + reverse.error);
#endif
#endif
  result.queries = forward.queries + reverse.queries;
  if(unified_ablation::config().direction==1) {
    result.hessian=forward.hessian;result.gradient=forward.gradient;
    result.error=forward.error;result.queries=forward.queries;
  } else if(unified_ablation::config().direction==2) {
    result.hessian=reverse.hessian;result.gradient=reverse.gradient;
    result.error=reverse.error;result.queries=reverse.queries;
  }
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  result.tangent_available=forward.tangent_available && reverse.tangent_available;
  if(result.tangent_available)result.tangent_covariance=.5*(forward.tangent_covariance+reverse.tangent_covariance);
#endif
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
  result.motion_metric = motion_metric
      ? *motion_metric
      : intrinsic_motion_metric(moving);
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  if (active_solver_speed_breakdown) {
    const auto speed_system_done = std::chrono::steady_clock::now();
    auto seconds = [](auto first, auto last) {
      return std::chrono::duration<double>(last - first).count();
    };
    SolverSpeedBreakdown& speed = *active_solver_speed_breakdown;
    speed.pose_cache_seconds += seconds(speed_system_started, speed_pose_cache_done);
    speed.forward_seconds += seconds(speed_pose_cache_done, speed_forward_done);
    speed.reverse_seconds += seconds(speed_forward_done, speed_reverse_done);
    speed.system_other_seconds += seconds(speed_reverse_done, speed_system_done);
    ++speed.systems;
  }
#endif
  return result;
}

#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
// This adapter returns an auxiliary proposal, NEVER a measured native H owner.
ConditionalSystem bilateral_fresh_auxiliary_20261006(
    GpuKnnPair& pair,const Eigen::Isometry3d& pose,
    const fpn_gpu::V3KernelParameters& p,const Eigen::Matrix<double,6,6>& metric,
    std::size_t input_queries) {
  pair.fused.set_pose_device(pose);
  const auto batch=pair.fused.evaluate_both_float_bidirectional_block_prepared(p);
  auto summarize=[](const fpn_gpu::GpuBlockBatch& b) {
    ConditionalSystem s;
    for(std::size_t i=0;i<b.count;++i) {
      const auto& v=b.blocks[i].values;
      for(int r=0;r<6;++r) {
        for(int c=0;c<6;++c)s.hessian(r,c)+=v[6*r+c];
        s.gradient[r]+=v[36+r];
      }
      s.error+=v[42];s.queries+=static_cast<std::size_t>(v[43]);
    }
    if(s.queries) {
      const double scale=1./static_cast<double>(s.queries);
      s.hessian*=scale;s.gradient*=scale;s.error*=scale;
    }
    return s;
  };
  const auto f=summarize(batch.forward),r=summarize(batch.reverse);
  ConditionalSystem s;
  s.hessian=.5*(f.hessian+r.hessian);s.gradient=.5*(f.gradient+r.gradient);
  s.error=.5*(f.error+r.error);s.queries=f.queries+r.queries;s.motion_metric=metric;
  pair.queries.fetch_add(input_queries,std::memory_order_relaxed);
  return s;
}
#endif

#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
// Explicit score type: this adapter DOES NOT advertise an uncomputed H.
struct NativeScoreState20261006 {
  Eigen::Matrix<double,6,1> gradient=Eigen::Matrix<double,6,1>::Zero();
  double error=0.;std::size_t queries=0;
};
NativeScoreState20261006 bilateral_native_score_20261006(
    GpuKnnPair& pair,const Eigen::Isometry3d& pose,
    const fpn_gpu::V3KernelParameters& parameters,std::size_t input_queries) {
  pair.fused.set_pose_device(pose);
  const auto batch=pair.fused.evaluate_both_native_score_prepared(parameters);
  auto summarize=[](const std::vector<fpn_gpu::GpuNativeScoreBlock20261005>& blocks) {
    NativeScoreState20261006 result;
    for(const auto& v:blocks) {
      for(int r=0;r<6;++r)result.gradient[r]+=v.gradient[r];
      result.error+=v.error;result.queries+=static_cast<std::size_t>(v.valid_queries);
    }
    if(result.queries) {
      const double scale=1./static_cast<double>(result.queries);
      result.gradient*=scale;result.error*=scale;
    }
    return result;
  };
  const auto f=summarize(batch.forward),r=summarize(batch.reverse);
  NativeScoreState20261006 result;
  result.gradient=.5*(f.gradient+r.gradient);result.error=.5*(f.error+r.error);
  result.queries=f.queries+r.queries;
  pair.queries.fetch_add(input_queries,std::memory_order_relaxed);
  return result;
}
#endif

#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
struct IntrinsicTrustRegionStep {
  Eigen::Matrix<double, 6, 1> delta =
      Eigen::Matrix<double, 6, 1>::Zero();
  double predicted_reduction = 0.0;
  double metric_norm = 0.0;
  double multiplier = 0.0;
  bool boundary = false;
  bool valid = false;
};

IntrinsicTrustRegionStep solve_intrinsic_trust_region(
    const Eigen::Matrix<double, 6, 6>& input_hessian,
    const Eigen::Matrix<double, 6, 1>& gradient,
    const Eigen::Matrix<double, 6, 6>& input_metric,
    double radius) {
  using Matrix6 = Eigen::Matrix<double, 6, 6>;
  using Vector6 = Eigen::Matrix<double, 6, 1>;
  IntrinsicTrustRegionStep result;
  if (!(radius > 0.0) || !std::isfinite(radius)) return result;

  const Matrix6 hessian = 0.5 * (input_hessian + input_hessian.transpose());
  Matrix6 metric = 0.5 * (input_metric + input_metric.transpose());
  const double metric_scale = std::max(metric.trace() / 6.0, 1.0);
  metric.diagonal().array() += 1.0e-12 * metric_scale;
  if (!hessian.allFinite() || !gradient.allFinite() || !metric.allFinite())
    return result;

  Eigen::GeneralizedSelfAdjointEigenSolver<Matrix6> decomposition(
      hessian, metric);
  if (decomposition.info() != Eigen::Success) return result;
  const Vector6 eigenvalues = decomposition.eigenvalues();
  const Matrix6 eigenvectors = decomposition.eigenvectors();
  const Vector6 projected_gradient = eigenvectors.transpose() * gradient;
  const double spectral_scale = std::max(
      1.0, eigenvalues.cwiseAbs().maxCoeff());
  const double spectral_tolerance = 1.0e-12 * spectral_scale;
  const double gradient_tolerance =
      1.0e-12 * std::max(1.0, projected_gradient.norm());

  auto coordinates = [&](double multiplier, bool* singular) {
    Vector6 values = Vector6::Zero();
    *singular = false;
    for (int index = 0; index < 6; ++index) {
      const double denominator = eigenvalues[index] + multiplier;
      if (std::abs(denominator) <= spectral_tolerance) {
        if (std::abs(projected_gradient[index]) > gradient_tolerance)
          *singular = true;
        continue;
      }
      values[index] = -projected_gradient[index] / denominator;
    }
    return values;
  };

  if (eigenvalues[0] > spectral_tolerance) {
    bool singular = false;
    const Vector6 unconstrained = coordinates(0.0, &singular);
    if (!singular && unconstrained.norm() <= radius) {
      result.delta = eigenvectors * unconstrained;
      result.metric_norm = unconstrained.norm();
      result.predicted_reduction =
          -gradient.dot(result.delta) -
          0.5 * result.delta.dot(hessian * result.delta);
      result.valid = result.delta.allFinite() &&
                     result.predicted_reduction > 0.0;
      return result;
    }
  }

  const double lower = std::max(0.0, -eigenvalues[0]);
  bool lower_singular = false;
  Vector6 lower_coordinates = coordinates(lower, &lower_singular);
  const double lower_norm = lower_singular
      ? std::numeric_limits<double>::infinity()
      : lower_coordinates.norm();

  // The trust-region hard case: the gradient is orthogonal to the most
  // negative eigenspace, so the regular part does not reach the boundary.
  if (lower > 0.0 && !lower_singular && lower_norm <= radius) {
    int hard_index = 0;
    while (hard_index < 6 &&
           std::abs(eigenvalues[hard_index] + lower) > spectral_tolerance)
      ++hard_index;
    if (hard_index < 6) {
      lower_coordinates[hard_index] +=
          std::sqrt(std::max(0.0,
              radius * radius - lower_norm * lower_norm));
      result.delta = eigenvectors * lower_coordinates;
      result.metric_norm = radius;
      result.multiplier = lower;
      result.boundary = true;
      result.predicted_reduction =
          -gradient.dot(result.delta) -
          0.5 * result.delta.dot(hessian * result.delta);
      result.valid = result.delta.allFinite() &&
                     result.predicted_reduction > 0.0;
      return result;
    }
  }

  double upper = lower + std::max(1.0e-9, 1.0e-6 * spectral_scale);
  for (int expansion = 0; expansion < 80; ++expansion) {
    bool singular = false;
    const Vector6 values = coordinates(upper, &singular);
    if (!singular && values.norm() <= radius) break;
    upper = lower + 2.0 * (upper - lower);
  }
  bool upper_singular = false;
  Vector6 upper_coordinates = coordinates(upper, &upper_singular);
  if (upper_singular || upper_coordinates.norm() > radius) return result;

  double left = lower;
  double right = upper;
  for (int iteration = 0; iteration < 80; ++iteration) {
    const double middle = 0.5 * (left + right);
    bool singular = false;
    const Vector6 values = coordinates(middle, &singular);
    if (singular || values.norm() > radius)
      left = middle;
    else {
      right = middle;
      upper_coordinates = values;
    }
  }
  result.delta = eigenvectors * upper_coordinates;
  result.metric_norm = upper_coordinates.norm();
  result.multiplier = right;
  result.boundary = true;
  result.predicted_reduction =
      -gradient.dot(result.delta) -
      0.5 * result.delta.dot(hessian * result.delta);
  result.valid = result.delta.allFinite() &&
                 result.predicted_reduction > 0.0;
  return result;
}
#endif

#if defined(GCVO_SOLVER_NEIGHBOR_TRACE) && \
    defined(GCVO_FPN_INTRINSIC_TRUST_REGION)
struct SolverNeighborTrace {
  std::size_t sampled = 0;
  std::size_t certified = 0;
  std::size_t stable_membership = 0;
};

SolverNeighborTrace trace_solver_neighbor_direction(
    const small_gicp::PointCloud& query_cloud,
    const small_gicp::KdTree<small_gicp::PointCloud>& target_tree,
    const Eigen::Matrix4d& current,
    const Eigen::Matrix4d& trial,
    int neighbors) {
  SolverNeighborTrace result;
  if (neighbors <= 0 || neighbors >= 64) return result;
  constexpr std::size_t kStride = 64;
  for (std::size_t query_index = 0; query_index < query_cloud.size();
       query_index += kStride) {
    const Eigen::Vector4d point = query_cloud.point(query_index);
    const Eigen::Vector4d previous = current * point;
    const Eigen::Vector4d proposed = trial * point;
    std::array<std::size_t, 64> previous_ids{};
    std::array<std::size_t, 64> proposed_ids{};
    std::array<double, 64> previous_distances{};
    std::array<double, 64> proposed_distances{};
    const std::size_t previous_found = target_tree.knn_search(
        previous, neighbors + 1, previous_ids.data(),
        previous_distances.data());
    const std::size_t proposed_found = target_tree.knn_search(
        proposed, neighbors, proposed_ids.data(),
        proposed_distances.data());
    if (previous_found <= static_cast<std::size_t>(neighbors) ||
        proposed_found < static_cast<std::size_t>(neighbors)) continue;
    ++result.sampled;
    const double displacement =
        (previous.head<3>() - proposed.head<3>()).norm();
    const double inside = std::sqrt(std::max(
        0.0, previous_distances[neighbors - 1]));
    const double outside = std::sqrt(std::max(
        0.0, previous_distances[neighbors]));
    const double safety = 1.0e-9 *
        (1.0 + inside + outside + displacement);
    if (outside - inside > 2.0 * displacement + safety)
      ++result.certified;
    std::sort(previous_ids.begin(), previous_ids.begin() + neighbors);
    std::sort(proposed_ids.begin(), proposed_ids.begin() + neighbors);
    if (std::equal(previous_ids.begin(),
                   previous_ids.begin() + neighbors,
                   proposed_ids.begin()))
      ++result.stable_membership;
  }
  return result;
}
#endif

Run align_bilateral_conditional(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    double maximum_correspondence_distance,
    int neighbors,
    double temperature,
    double bandwidth_squared,
    double radial_scale_squared,
    double outlier_energy,
    int maximum_iterations,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr,
    double feature_length = 0.05,
    bool posterior_curvature = false,
    bool rotated_covariance_gradient = false,
    double compact_support_squared =
        std::numeric_limits<double>::infinity(),
    double rotation_tolerance = 0.1 * M_PI / 180.0,
    double translation_tolerance = 1.0e-3,
    std::size_t compact_support_exempt_candidates = 0
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
    , const CoarseAggregationInputs* coarse_aggregation = nullptr
#endif
    ) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
#ifdef GCVO_CONVERGENCE_TRACE
  // Diagnostic-only trace. The four calls for each resident pair are the
  // four frozen pyramid stages; this counter does not enter the estimator.
  static thread_local std::size_t convergence_stage_counter = 0;
  const std::size_t convergence_stage = convergence_stage_counter++ % 4;
  const auto convergence_started = std::chrono::steady_clock::now();
  int convergence_accepted = 0;
#endif
#ifdef GCVO_SOLVER_DIRECTIONAL_AUDIT
  static thread_local std::size_t directional_audit_stage_number = 0;
  const std::size_t directional_audit_stage =
      directional_audit_stage_number++;
  bool directional_rejection_audited = false;
#endif
#if defined(GCVO_SOLVER_NEIGHBOR_TRACE) && \
    defined(GCVO_FPN_INTRINSIC_TRUST_REGION)
  static thread_local std::size_t trace_stage_number = 0;
  const std::size_t trace_stage = trace_stage_number++;
  std::cerr << "SOLVER_NEIGHBOR_STAGE " << trace_stage << ' '
            << neighbors << ' ' << fixed.size() << ' ' << moving.size()
            << '\n';
#endif
#ifdef GCVO_DIAGNOSTIC_COMPLETE_SCORE
  rotated_covariance_gradient = true;
#endif
#if defined(GCVO_FPN_POSTERIOR_PROFILE_TRUST_REGION) && \
    !defined(GCVO_FPN_PROFILE_ENDPOINT_ONLY)
  posterior_curvature = true;
#endif
  transform.matrix() = initial;
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
  const Eigen::Matrix<double, 6, 6> motion_metric =
      intrinsic_motion_metric(moving);
#endif
#ifdef GCVO_INTRINSIC_ENDPOINT_TOLERANCE
  // This runner's finite-radius stages use radius=14*intrinsic_scale.
  // Require both translation and RMS rotational point displacement < 0.01s.
  if (std::isfinite(maximum_correspondence_distance)) {
    const char* stop_text=std::getenv("FP_SINGLE_STOP_SCALE");
    const double stop_scale=stop_text?std::stod(stop_text):1.;
    if(!std::isfinite(stop_scale) || stop_scale<=0.)throw std::invalid_argument("Invalid stopping scale");
    translation_tolerance = maximum_correspondence_distance / 1400.0 * stop_scale;
    std::cout<<std::setprecision(17)<<"SINGLE_STOP_SCALE "<<stop_scale<<' '<<translation_tolerance<<'\n';
    double squared_radius = 0.0;
    for (std::size_t i = 0; i < moving.size(); ++i)
      squared_radius += moving.point(i).head<3>().squaredNorm();
    const double rms_radius = std::sqrt(squared_radius / std::max<std::size_t>(1, moving.size()));
    rotation_tolerance = translation_tolerance / std::max(rms_radius, translation_tolerance);
  }
#endif
#ifdef GCVO_GPU_EXACT_KNN
  const auto gpu_setup_started = std::chrono::steady_clock::now();
#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
  std::unique_ptr<GpuKnnPair> local_gpu_context;
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
  // One coarse call per request: keep the hybrid in its own local owner.
  // It NEVER enters the dense-cloud reuse pool, so role/moment keys cannot alias.
  if (coarse_aggregation)
    local_gpu_context=std::make_unique<GpuKnnPair>(fixed,moving,*coarse_aggregation,neighbors);
  else
#endif
  if(!within_pair_gpu_contexts)
    local_gpu_context=std::make_unique<GpuKnnPair>(fixed,moving,fixed_tree,moving_tree,
                                                fixed.size(),moving.size(),neighbors);
  GpuKnnPair& gpu_knn_pair=
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
      coarse_aggregation ? *local_gpu_context :
#endif
      within_pair_gpu_contexts
      ? within_pair_gpu_contexts->get(fixed,moving,fixed_tree,moving_tree,neighbors)
      : *local_gpu_context;
  gpu_knn_pair.queries=0;gpu_knn_pair.cpu_fallbacks=0;gpu_knn_pair.cpu_disagreements=0;
#else
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
#error "coarse aggregation requires the accepted within-pair context frontend"
#endif
  GpuKnnPair gpu_knn_pair(fixed, moving, fixed_tree, moving_tree,
                          fixed.size(), moving.size(), neighbors);
#endif
#if defined(GCVO_GPU_MASS_BLOCK_REDUCTION) && \
    defined(GCVO_DIAGNOSTIC_QUERY_MASS)
  if (diagnostic_query_mass_enabled)
    gpu_knn_pair.fused.set_query_masses(
        diagnostic_query_masses.at(&fixed),
        diagnostic_query_masses.at(&moving));
#endif
#if defined(GCVO_GPU_FUSED_SYSTEM) && defined(GCVO_SPEED_PROFILE_SOLVER)
  gpu_knn_pair.fused.enable_timing();
#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
  const auto gpu_stage_timing_start=gpu_knn_pair.fused.timing();
#endif
#endif
  const double gpu_setup_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - gpu_setup_started).count();
  std::cerr << "GPU_KNN_SETUP_SECONDS " << std::setprecision(17)
            << gpu_setup_seconds << '\n';
#endif
  double lambda = 1.0e-3;
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
  double trust_radius = 0.0;
  bool trust_radius_initialized = false;
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
  const auto fine_radius_policy = fine_radius_handoff_20261005::parse(std::getenv("FPCVO_FINE_RADIUS_POLICY"));
  const bool fine_radius_eligible = within_pair_gpu_contexts && neighbors == 4 &&
      bandwidth_squared == 0.0 && std::isfinite(maximum_correspondence_distance) &&
      !fixed_features && !moving_features
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
      && !diagnostic_query_mass_enabled
#endif
      ;
  const fine_radius_handoff_20261005::Signature fine_radius_signature{
      &gpu_knn_pair,
      {maximum_correspondence_distance, temperature, bandwidth_squared, radial_scale_squared,
       outlier_energy, compact_support_squared, feature_length, rotation_tolerance, translation_tolerance,
       static_cast<double>(neighbors), static_cast<double>(compact_support_exempt_candidates)},
      {posterior_curvature, rotated_covariance_gradient,
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
       diagnostic_query_mass_enabled
#else
       false
#endif
      }};
  const bool fine_radius_hit = fine_radius_eligible &&
      within_pair_gpu_contexts->fine_radius_cache.matches(fine_radius_signature, initial.data());
  const double fine_radius_cached = fine_radius_hit ? within_pair_gpu_contexts->fine_radius_cache.radius : 0.0;
  double fine_radius_native_initial=0.0, fine_radius_chosen_initial=0.0;
#endif
#ifdef GCVO_TRUST_SCORE_BROYDEN
  fpn_solver::ScoreBroydenModel score_broyden;
  int broyden_proposals = 0, broyden_accepted = 0, broyden_native_stop = 0;
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
  const bool preserve_native_stop=moment_stop_cone_20261005::parse(
      std::getenv("FPCVO_MOMENT_STOP_CONE"))==moment_stop_cone_20261005::Policy::preserve_native;
  int cone_attempts=0,cone_limited=0,cone_invalid=0,cone_small=0,cone_used=0,cone_accepted=0;
#endif
#ifdef GCVO_MOMENT_NATIVE_SCORE_20261005
  const bool broyden_scope=moment_native_score_20261005::eligible(
      moment_native_score_20261005::parse(std::getenv("FPCVO_MOMENT_NATIVE_SCORE")),
      neighbors,temperature,radial_scale_squared,compact_support_squared,
      fixed_features || moving_features,
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
      diagnostic_query_mass_enabled
#else
      false
#endif
      );
#else
  const bool broyden_scope=neighbors>=16 && radial_scale_squared==0. && std::isinf(compact_support_squared);
#endif
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
  // The original normal-step field is observed only at accepted poses from
  // this pair/scale. This is not an alternative objective or an expert output.
  bool normal_flow_ready = false;
  fpn_solver::FlowVector6 flow_previous_normal = fpn_solver::FlowVector6::Zero();
  fpn_solver::FlowVector6 flow_previous_displacement = fpn_solver::FlowVector6::Zero();
  int flow_proposals = 0;
  int flow_accepted = 0;
  int flow_fidelity_rejections = 0;
  int flow_modeled_steps = 0;
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
  fpn_solver::CoupledNormalFlowModel coupled_flow;
  bool flow_observation_pending = false;
  int flow_virtual_extra_steps = 0;
#endif
#endif
#ifdef GCVO_TRUST_SCORE_SR1
  // Memory is within this one pair/scale, never another input frame. The
  // right-trivialized score change is a local secant approximation, not a
  // transported exact Riemannian Hessian or covariance-gradient claim.
  bool score_secant_ready = false;
  fpn_solver::Vector6 score_secant_step = fpn_solver::Vector6::Zero();
  fpn_solver::Vector6 score_secant_change = fpn_solver::Vector6::Zero();
  int score_sr1_corrections = 0;
#endif
#ifdef GCVO_TRUST_SECANT_CALIBRATION
  // Experimental scalar secant correction for the coarse local model. It
  // changes only proposed steps; the exact V3 objective still accepts them.
  double secant_curvature_scale = 1.0;
#endif
#endif
  std::cerr << "ABLATION_HOST_STAGE " << neighbors << ' '
            << unified_ablation::config().gn_solver << ' '
            << unified_ablation::config().direction << ' '
            << unified_ablation::config().pooled_directions << ' '
            << unified_ablation::config().unit_query_masses << ' '
            << diagnostic_query_mass_enabled << ' '
            << unified_ablation::config().isotropic_metric << ' '
            << unified_ablation::config().shared_steps << '\n';
  int iterations = 0;
  bool converged = false;
  ConditionalSystem current;
#ifdef GCVO_CONVERGENCE_TRACE
  auto emit_convergence = [&](int outer_iteration) {
    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - convergence_started).count();
    std::cerr << "SOLVER_CONVERGENCE " << std::setprecision(17)
              << convergence_stage << ' ' << outer_iteration << ' '
              << convergence_accepted << ' ' << elapsed << ' '
              << current.error;
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 4; ++column)
        std::cerr << ' ' << transform.matrix()(row, column);
    std::cerr << '\n';
  };
#endif
#ifdef GCVO_PROFILE_SOLVER_STATS
  int system_evaluations = 0;
  int trial_evaluations = 0;
  int rejected_trials = 0;
  int accepted_trials = 0;
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  int cached_trial_normal_completions = 0;
#endif
#endif
#ifdef GCVO_PROFILE_SOLVE
  const auto solve_started = std::chrono::steady_clock::now();
#endif
#ifdef GCVO_PROFILE_NATIVE_SOLVE_NVTX_20261006
  native_solve_nvtx_20261006::Scope native_stage_range(neighbors);
#endif
#ifdef GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006
  const bool displacement_radius_enabled=rejected_displacement_radius_20261006::enabled();
  int displacement_radius_shortenings=0;
  if(displacement_radius_enabled)std::cerr<<"REJECTED_DISPLACEMENT_RADIUS active\n";
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
  const bool support_enabled=support_safe_radius_solver_20261006::enabled(displacement_radius_enabled);
  const bool support_eligible=support_enabled && !coarse_aggregation && temperature==1. &&
      radial_scale_squared==0. && std::isinf(compact_support_squared) && compact_support_squared>0. &&
      compact_support_exempt_candidates==0 && !fixed_features && !moving_features &&
      !posterior_curvature && !rotated_covariance_gradient &&
      ((neighbors==4 && bandwidth_squared==0. && std::isfinite(maximum_correspondence_distance)) ||
       ((neighbors==16 || neighbors==32) && std::isinf(maximum_correspondence_distance)));
  fpn_gpu::V3KernelParameters support_parameters;
  support_parameters.neighbors=neighbors;
  support_parameters.maximum_squared=maximum_correspondence_distance*maximum_correspondence_distance;
  support_parameters.temperature=temperature;support_parameters.bandwidth_squared=bandwidth_squared;
  support_parameters.radial_scale_squared=radial_scale_squared;support_parameters.outlier_energy=outlier_energy;
  support_parameters.compact_support_squared=compact_support_squared;
  support_parameters.compact_support_exempt_candidates=compact_support_exempt_candidates;
  bool support_anchor_resident=false,support_known=false;double support_radius=0.;
  int support_captures=0,support_hits=0,support_misses=0,support_shortenings=0;
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
  std::uint64_t support_generation=0;int support_consumptions=0;
  auto retain_support=[&]() {
    support_generation=gpu_knn_pair.fused.retain_last_support_safe_anchor(support_parameters);
    if(!support_generation)throw std::runtime_error("zero private accepted support generation");
    support_known=false;support_anchor_resident=true;++support_captures;
  };
#endif
  auto support_small=[&](const Eigen::Matrix<double,6,1>& d) {
    return d.head<3>().norm()<rotation_tolerance && d.tail<3>().norm()<translation_tolerance;
  };
  auto capture_support=[&]() {
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
    support_radius=gpu_knn_pair.fused.capture_retained_support_safe_radius(
        support_parameters,motion_metric,support_generation).radius;
    support_known=true;++support_consumptions;
#else
    support_radius=gpu_knn_pair.fused.capture_last_support_safe_radius(support_parameters,motion_metric).radius;
    support_known=true;++support_captures;
#endif
  };
  if(support_eligible)std::cerr<<"SUPPORT_SAFE_RADIUS active "<<neighbors<<'\n';
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
  const bool fresh_enabled=fresh_auxiliary_normal_20261006::enabled() && support_eligible;
  bool fresh_current_full=true;
  int fresh_full=0,fresh_aux=0,fresh_refresh=0,fresh_full_trials=0,fresh_stops=0;
  if(fresh_enabled)std::cerr<<"FRESH_AUXILIARY_NORMAL active "<<neighbors<<'\n';
  auto refresh_fresh_current=[&]() {
    const auto previous=current;
    current=bilateral_system(fixed,moving,fixed_tree,moving_tree,transform,
        maximum_correspondence_distance,neighbors,temperature,bandwidth_squared,
        radial_scale_squared,outlier_energy,fixed_features,moving_features,feature_length,
        posterior_curvature,rotated_covariance_gradient,compact_support_squared,false,
        compact_support_exempt_candidates,&motion_metric,false,nullptr,nullptr,&gpu_knn_pair);
    if(current.queries!=previous.queries || std::abs(current.error-previous.error)>1e-12 ||
        (current.gradient-previous.gradient).cwiseAbs().maxCoeff()>1e-12)
      throw std::runtime_error("fresh auxiliary original FULL score/count mismatch");
    fresh_current_full=true;support_anchor_resident=true;
    ++fresh_full;++fresh_refresh;
#ifdef GCVO_PROFILE_SOLVER_STATS
    ++system_evaluations;
#endif
  };
#endif
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  const bool tangent_enabled=tangent_curvature_solver_20261006::enabled();
  const bool tangent_eligible=tangent_enabled && support_eligible;
  tangent_curvature_solver_20261006::Scope tangent_scope(tangent_eligible);
  int tangent_used=0,tangent_accepted=0,tangent_stop_guards=0,tangent_unavailable=0,tangent_invalid=0;
  if(tangent_eligible)std::cerr<<"TANGENT_CURVATURE active "<<neighbors<<'\n';
#endif
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
  native_radius_fine_trace_20261006::Scope native_radius_trace(
      displacement_radius_enabled && neighbors==4 && std::isfinite(maximum_correspondence_distance),
      fixed,moving,maximum_correspondence_distance,temperature,bandwidth_squared,outlier_energy);
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  SolverSpeedBreakdown solver_speed_breakdown;
  ScopedSolverSpeedBreakdown solver_speed_scope(&solver_speed_breakdown);
  const auto breakdown_started = std::chrono::steady_clock::now();
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
  CertifiedKnnPairCache current_neighbor_cache;
  CertifiedKnnPairCache trial_neighbor_cache;
  CertifiedKnnStats certified_knn_stats;
  ScopedCertifiedKnnStats certified_knn_scope(&certified_knn_stats);
#endif
#ifdef GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005
  const bool interpolate_rejections = capture_rejection_interpolation_20261005::enabled() &&
      neighbors >= 16 && radial_scale_squared == 0.0 &&
      std::isinf(compact_support_squared);
  int interpolated_rejections = 0;
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
  const bool lagged_enabled=lagged_native_normal_20261006::eligible(
      lagged_native_normal_20261006::parse(std::getenv("FPCVO_LAGGED_NATIVE_NORMAL")),
      neighbors,temperature,radial_scale_squared,compact_support_squared,
      fixed_features || moving_features,
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
      diagnostic_query_mass_enabled,
#else
      false,
#endif
      posterior_curvature,rotated_covariance_gradient);
  bool lagged_current_fresh=true,lagged_refresh_pending=false;
  int lagged_full=0,lagged_scores=0,lagged_refreshes=0,lagged_accepted=0,lagged_stops=0,lagged_full_trials=0;
#ifdef GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006
  int lagged_small_refreshes=0,lagged_poor_refreshes=0,lagged_invalid_refreshes=0,lagged_exit_refreshes=0;
#endif
  auto refresh_lagged_current=[&]() {
    current=bilateral_system(fixed,moving,fixed_tree,moving_tree,transform,
        maximum_correspondence_distance,neighbors,temperature,bandwidth_squared,
        radial_scale_squared,outlier_energy,fixed_features,moving_features,feature_length,
        posterior_curvature,rotated_covariance_gradient,compact_support_squared,false,
        compact_support_exempt_candidates,&motion_metric,false,nullptr,nullptr,&gpu_knn_pair);
    lagged_current_fresh=true;lagged_refresh_pending=false;
    ++lagged_full;++lagged_refreshes;
#ifdef GCVO_PROFILE_SOLVER_STATS
    ++system_evaluations;
#endif
  };
  auto evaluate_lagged_score=[&](const Eigen::Isometry3d& pose) {
    fpn_gpu::V3KernelParameters p;
    p.neighbors=neighbors;p.maximum_squared=maximum_correspondence_distance*maximum_correspondence_distance;
    p.temperature=temperature;p.bandwidth_squared=bandwidth_squared;
    p.radial_scale_squared=radial_scale_squared;p.outlier_energy=outlier_energy;
    p.compact_support_squared=compact_support_squared;
    p.compact_support_exempt_candidates=compact_support_exempt_candidates;
    const auto score=bilateral_native_score_20261006(gpu_knn_pair,pose,p,fixed.size()+moving.size());
    ConditionalSystem result;
    // H is explicitly the previous measured preconditioner, NOT score API data.
    result.hessian=current.hessian;result.motion_metric=motion_metric;
    result.gradient=score.gradient;result.error=score.error;result.queries=score.queries;
    ++lagged_scores;return result;
  };
#endif
  if (unified_ablation::config().gn_solver) {
    // Adapted GN: fixed numerical regularization and Armijo objective search.
    // It never consumes or changes a trust radius or a reduction ratio.
    std::string gn_stop = "iteration_limit";
    auto evaluate_gn = [&](const Eigen::Isometry3d& pose) {
      ++system_evaluations;
      return bilateral_system(fixed, moving, fixed_tree, moving_tree, pose,
          maximum_correspondence_distance, neighbors, temperature, bandwidth_squared,
          radial_scale_squared, outlier_energy, fixed_features, moving_features,
          feature_length, posterior_curvature, rotated_covariance_gradient,
          compact_support_squared, false, compact_support_exempt_candidates,
          &motion_metric, false, nullptr, nullptr, &gpu_knn_pair);
    };
    current = evaluate_gn(transform);
    for (; iterations < maximum_iterations && !converged; ++iterations) {
      if (!current.hessian.allFinite() || !current.gradient.allFinite() ||
          !std::isfinite(current.error) || !current.queries) {
        gn_stop = "invalid_system";
        break;
      }
      const double regularizer = 1e-9 * std::max(1.0, current.hessian.trace()/6.0);
      const Eigen::Matrix<double,6,1> direction =
          (current.hessian + regularizer * Eigen::Matrix<double,6,6>::Identity())
              .ldlt().solve(-current.gradient);
      const double slope = current.gradient.dot(direction);
      if (!direction.allFinite() || !std::isfinite(slope) || slope > 0.0) {
        gn_stop = "invalid_direction";
        break;
      }
      bool gn_accepted = false;
      double alpha = 1.0;
      for (int search = 0; search < 10; ++search, alpha *= 0.5) {
        const Eigen::Isometry3d candidate = transform * small_gicp::se3_exp(alpha * direction);
        const auto trial = evaluate_gn(candidate);
        ++trial_evaluations;
        if (std::isfinite(trial.error) && trial.hessian.allFinite() &&
            trial.gradient.allFinite() && trial.queries > 0 &&
            trial.error <= current.error + 1e-4 * alpha * slope) {
          current = trial;
          transform = candidate;
          ++accepted_trials;
          gn_accepted = true;
          converged=(alpha*direction).head<3>().norm()<rotation_tolerance &&
                    (alpha*direction).tail<3>().norm()<translation_tolerance;
          if(converged)gn_stop="accepted_physical_step";
          break;
        }
        ++rejected_trials;
      }
      if (!gn_accepted) {
        gn_stop = "line_search_failed";
        break;
      }
    }
    std::cerr << "ABLATION_GN_STOP " << neighbors << ' ' << gn_stop << '\n';
  } else {
  for (; iterations < maximum_iterations && !converged; ++iterations) {
#ifdef GCVO_REUSE_ACCEPTED_SYSTEM
    if (iterations == 0) {
#endif
    current = bilateral_system(
        fixed, moving, fixed_tree, moving_tree, transform,
        maximum_correspondence_distance, neighbors, temperature,
        bandwidth_squared, radial_scale_squared, outlier_energy,
        fixed_features, moving_features, feature_length, posterior_curvature,
        rotated_covariance_gradient, compact_support_squared, false,
        compact_support_exempt_candidates
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
        , &motion_metric
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
        , false, nullptr, nullptr, nullptr, &current_neighbor_cache
#endif
#ifdef GCVO_GPU_EXACT_KNN
        , false, nullptr, nullptr, &gpu_knn_pair
#endif
        );
#ifdef GCVO_CONVERGENCE_TRACE
    emit_convergence(0);
#endif
#ifdef GCVO_PROFILE_SOLVER_STATS
    ++system_evaluations;
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
    if(lagged_enabled)++lagged_full;
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
    if(fresh_enabled)++fresh_full;
#endif
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
    native_radius_trace.initial(transform,current);
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
    support_anchor_resident=support_eligible;
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
    if(support_eligible)retain_support();
#elif defined(GCVO_SUPPORT_SAFE_EAGER_ANCHOR_20261006)
    if(support_eligible)capture_support();
#endif
#endif
#ifdef GCVO_REUSE_ACCEPTED_SYSTEM
    }
#endif
    bool accepted = false;
    for (int inner = 0; inner < 10; ++inner) {
#ifdef GCVO_SPEED_PROFILE_SOLVER
      const auto speed_step_started = std::chrono::steady_clock::now();
#endif
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      if (!trust_radius_initialized) {
        const Eigen::Matrix<double, 6, 1> legacy =
            (current.hessian +
             lambda * Eigen::Matrix<double, 6, 6>::Identity())
                .ldlt()
                .solve(-current.gradient);
        const double legacy_norm_squared =
            legacy.dot(current.motion_metric * legacy);
        trust_radius = std::max(
            std::sqrt(std::max(0.0, legacy_norm_squared)),
            translation_tolerance);
        trust_radius_initialized = std::isfinite(trust_radius);
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
        if (fine_radius_eligible) {
          fine_radius_native_initial=trust_radius;
          trust_radius=within_pair_gpu_contexts->fine_radius_cache.select(
              fine_radius_policy,fine_radius_signature,initial.data(),trust_radius);
          fine_radius_chosen_initial=trust_radius;
        }
#endif
      }
#ifdef GCVO_TRUST_SCORE_SR1
      Eigen::Matrix<double, 6, 6> model_hessian = current.hessian;
      if (neighbors >= 16 && score_secant_ready) {
        const auto score_model = fpn_solver::secant_normal_model(
            current.hessian, current.motion_metric, score_secant_step,
            score_secant_change);
        model_hessian = score_model.matrix;
        score_sr1_corrections += score_model.corrected;
      }
#elif defined(GCVO_TRUST_SECANT_CALIBRATION)
      const Eigen::Matrix<double, 6, 6> model_hessian =
          neighbors >= 32 ? secant_curvature_scale * current.hessian
                          : current.hessian;
#else
      const Eigen::Matrix<double, 6, 6>& model_hessian = current.hessian;
#endif
#ifdef GCVO_TRUST_SCORE_SR1_STOP_AUDIT
      const double proposal_trust_radius = trust_radius;
#endif
      IntrinsicTrustRegionStep trust_step =
          solve_intrinsic_trust_region(
              model_hessian, current.gradient, current.motion_metric,
              trust_radius);
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
      bool used_tangent=false;
      if(tangent_eligible && trust_step.valid) {
        if(support_small(trust_step.delta))++tangent_stop_guards;
        else if(!current.tangent_available)++tangent_unavailable;
        else {
          const Eigen::Matrix<double,6,6> B=current.hessian-current.tangent_covariance;
          const auto proposal=solve_intrinsic_trust_region(B,current.gradient,current.motion_metric,trust_radius);
          if(proposal.valid && proposal.delta.allFinite() && !support_small(proposal.delta)) {
            trust_step=proposal;used_tangent=true;++tangent_used;
          }else ++tangent_invalid;
        }
      }
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
      if(lagged_enabled && lagged_native_normal_20261006::refresh(
          lagged_current_fresh,lagged_refresh_pending,trust_step.valid,
          trust_step.delta.head<3>().norm(),trust_step.delta.tail<3>().norm(),
          rotation_tolerance,translation_tolerance)) {
#ifdef GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006
        if(lagged_refresh_pending)++lagged_poor_refreshes;
        else if(!trust_step.valid || !trust_step.delta.allFinite())++lagged_invalid_refreshes;
        else ++lagged_small_refreshes;
#endif
        refresh_lagged_current();
        trust_step=solve_intrinsic_trust_region(current.hessian,current.gradient,
                                               current.motion_metric,trust_radius);
      }
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
      if(fresh_enabled && fresh_auxiliary_normal_20261006::refresh(
          fresh_current_full,trust_step.valid,trust_step.delta.head<3>().norm(),
          trust_step.delta.tail<3>().norm(),rotation_tolerance,translation_tolerance)) {
        refresh_fresh_current();
        trust_step=solve_intrinsic_trust_region(current.hessian,current.gradient,current.motion_metric,trust_radius);
      }
#endif
      if (!trust_step.valid) break;
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
#ifndef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
      if(support_eligible && support_anchor_resident && !support_known && support_small(trust_step.delta))
        capture_support();
#endif
#endif
#ifdef GCVO_MOMENT_SCORE_RESPONSE_TRACE_20261005
      const Eigen::Matrix<double,6,1> trace_native_delta=trust_step.delta;
      const double trace_radius=trust_radius;
#endif
#ifdef GCVO_TRUST_SCORE_BROYDEN
      bool used_broyden = false;
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
      bool used_stop_cone=false;
#endif
      if (broyden_scope && inner == 0) {
        const bool native_small = trust_step.delta.head<3>().norm() < rotation_tolerance &&
                                  trust_step.delta.tail<3>().norm() < translation_tolerance;
        if (native_small) {
          ++broyden_native_stop;
        } else {
          auto proposal = score_broyden.propose(current.gradient, trust_radius);
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
          // Only limit a modeled accelerated proposal. Original native H/g,
          // measured energy acceptance and native-small stopping are intact.
          bool proposal_limited=false;
          if (preserve_native_stop && proposal.valid) {
            ++cone_attempts;
            const auto protected_step=moment_stop_cone_20261005::limit(
                current.gradient,current.hessian,current.motion_metric,
                score_broyden.normalized_matrix(),proposal.delta,trust_radius,
                rotation_tolerance,translation_tolerance);
            if (!protected_step.valid) {
              ++cone_invalid;proposal.valid=false;
            } else {
              proposal_limited=protected_step.limited;
              cone_limited+=proposal_limited;
              proposal.delta=protected_step.delta;
              proposal.predicted_reduction=protected_step.prediction;
              proposal.metric_norm=protected_step.metric_norm;
              proposal.boundary=proposal.boundary && !proposal_limited;
              if (proposal.delta.head<3>().norm()<rotation_tolerance &&
                  proposal.delta.tail<3>().norm()<translation_tolerance)++cone_small;
            }
          }
#endif
          // Do not manufacture convergence with a smaller approximate step.
          if (proposal.valid &&
              !(proposal.delta.head<3>().norm() < rotation_tolerance &&
                proposal.delta.tail<3>().norm() < translation_tolerance)) {
            trust_step.delta = proposal.delta;
            trust_step.predicted_reduction = proposal.predicted_reduction;
            trust_step.metric_norm = proposal.metric_norm;
            trust_step.boundary = proposal.boundary;
            used_broyden = true;
            ++broyden_proposals;
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
            used_stop_cone=preserve_native_stop && proposal_limited;
            cone_used+=used_stop_cone;
#endif
          }
        }
      }
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
      Eigen::Matrix<double, 6, 1> delta = trust_step.delta;
      fpn_solver::NormalFlowProposal flow;
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
      if (inner == 0 && flow_observation_pending) {
        if (!trust_step.boundary)
          coupled_flow.observe(current.motion_metric, flow_previous_displacement,
                               trust_step.delta - flow_previous_normal);
        flow_observation_pending = false;
      }
      if (inner == 0 && normal_flow_ready && !trust_step.boundary) {
        flow = coupled_flow.compose(
            trust_step.delta, current.hessian, current.motion_metric, trust_radius,
            rotation_tolerance, translation_tolerance,
            std::min(4, maximum_iterations - iterations));
#else
      if (neighbors >= 16 && inner == 0 && normal_flow_ready && !trust_step.boundary) {
        flow = fpn_solver::compose_normal_flow(
            trust_step.delta, flow_previous_normal, flow_previous_displacement,
            current.hessian, current.motion_metric, trust_radius,
            rotation_tolerance, translation_tolerance);
#endif
        if (flow.modeled_steps >= 2) {
          delta = flow.delta;
          ++flow_proposals;
        }
      }
#else
      const Eigen::Matrix<double, 6, 1> delta = trust_step.delta;
#endif
#else
      const Eigen::Matrix<double, 6, 1> delta =
          (current.hessian +
           lambda * Eigen::Matrix<double, 6, 6>::Identity())
              .ldlt()
              .solve(-current.gradient);
#endif
      if (!delta.allFinite()) break;
      Eigen::Isometry3d candidate =
          transform * small_gicp::se3_exp(delta);
#ifdef GCVO_TRUST_NORMAL_FLOW
      if (flow.modeled_steps >= 2) candidate = transform * flow.increment;
#endif
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
      Eigen::Matrix<double, 6, 1> inner_delta =
          Eigen::Matrix<double, 6, 1>::Zero();
      double trial_predicted_reduction = trust_step.predicted_reduction;
      bool trial_boundary = trust_step.boundary;
      // Only the wide Gaussian capture scale uses this local model. Its
      // exact current top-K is held for one inexpensive nonlinear correction;
      // the final proposal below is still evaluated with dynamic exact KNN.
      if (neighbors >= 32 && inner == 0 && !trust_step.boundary &&
          std::isinf(maximum_correspondence_distance) &&
          std::isinf(compact_support_squared) &&
          radial_scale_squared == 0.0 &&
          trust_step.metric_norm > 0.01 &&
          trust_step.metric_norm < trust_radius) {
        const ConditionalSystem fixed_support = bilateral_system(
            fixed, moving, fixed_tree, moving_tree, candidate,
            maximum_correspondence_distance, neighbors, temperature,
            bandwidth_squared, radial_scale_squared, outlier_energy,
            fixed_features, moving_features, feature_length,
            posterior_curvature, rotated_covariance_gradient,
            compact_support_squared, false,
            compact_support_exempt_candidates, &motion_metric,
            false, nullptr, nullptr, &gpu_knn_pair, true);
        const double correction_radius = std::min(
            trust_step.metric_norm,
            trust_radius - trust_step.metric_norm);
        const IntrinsicTrustRegionStep correction =
            solve_intrinsic_trust_region(
                fixed_support.hessian, fixed_support.gradient,
                fixed_support.motion_metric, correction_radius);
        if (correction.valid && correction.delta.allFinite() &&
            correction.predicted_reduction > 0.0) {
          inner_delta = correction.delta;
          candidate = candidate * small_gicp::se3_exp(inner_delta);
          trial_predicted_reduction += correction.predicted_reduction;
          trial_boundary = correction.boundary &&
              trust_step.metric_norm + correction.metric_norm >=
                  0.99 * trust_radius;
        }
      }
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
      solver_speed_breakdown.trust_step_seconds +=
          std::chrono::duration<double>(
              std::chrono::steady_clock::now() - speed_step_started).count();
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
      bool trial_normals_available = true;
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
      // A full-H-certified small trial will need a full EXIT normal if
      // accepted. Request that once now, rather than score then full at the
      // identical candidate. No other proposals/refresh thresholds change.
      const bool lagged_trial_full=lagged_enabled && lagged_native_normal_20261006::small(
          lagged_current_fresh,delta.head<3>().norm(),delta.tail<3>().norm(),
          rotation_tolerance,translation_tolerance);
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
      const bool fresh_trial_full=fresh_enabled && fresh_auxiliary_normal_20261006::certified(
          fresh_current_full,delta.head<3>().norm(),delta.tail<3>().norm(),
          rotation_tolerance,translation_tolerance);
#endif
      const ConditionalSystem trial =
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
          fresh_enabled && !fresh_trial_full ? bilateral_fresh_auxiliary_20261006(
              gpu_knn_pair,candidate,support_parameters,motion_metric,fixed.size()+moving.size()) :
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
          lagged_enabled && !lagged_trial_full ? evaluate_lagged_score(candidate) :
#endif
          bilateral_system(
          fixed, moving, fixed_tree, moving_tree, candidate,
          maximum_correspondence_distance, neighbors, temperature,
          bandwidth_squared, radial_scale_squared, outlier_energy,
          fixed_features, moving_features, feature_length,
          posterior_curvature, rotated_covariance_gradient,
          compact_support_squared, false,
          compact_support_exempt_candidates
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
          , &motion_metric
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
          , false, nullptr, nullptr, &current_neighbor_cache,
          &trial_neighbor_cache
#endif
#ifdef GCVO_GPU_EXACT_KNN
          , false, nullptr, nullptr, &gpu_knn_pair
#endif
#if defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
          , true, false
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
          , &current.error, &trial_normals_available
#endif
          );
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
#ifndef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
      support_anchor_resident=false;
#endif
#endif
#ifdef GCVO_PROFILE_SOLVER_STATS
      ++system_evaluations;
      ++trial_evaluations;
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
      if(lagged_trial_full) {++lagged_full;++lagged_full_trials;}
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
      if(fresh_enabled) {
        if(fresh_trial_full){++fresh_full;++fresh_full_trials;}else ++fresh_aux;
      }
#endif
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      const double actual_reduction = current.error - trial.error;
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
      native_radius_trace.full(candidate,trial);
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
      if (flow.modeled_steps >= 2) {
        const auto measured_next = solve_intrinsic_trust_region(
            trial.hessian, trial.gradient, trial.motion_metric, trust_radius);
        const fpn_solver::FlowVector6 field_error =
            measured_next.delta - flow.predicted_next_normal;
        const double error_squared = field_error.dot(current.motion_metric * field_error);
        const double reference_squared = trust_step.delta.dot(
            current.motion_metric * trust_step.delta);
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
        constexpr double field_relative_tolerance = 0.005;
        // A trial is an observation of the same normal-step field, not an
        // estimated expert pose. Use its measured response even if the trial
        // subsequently fails fidelity/energy acceptance; the state stays put.
        if (measured_next.valid && !measured_next.boundary)
          coupled_flow.observe(current.motion_metric, delta,
                               measured_next.delta - trust_step.delta);
#else
        constexpr double field_relative_tolerance = 0.05;
#endif
        const bool fidelity = measured_next.valid && !measured_next.boundary &&
            std::isfinite(error_squared) && error_squared <=
                field_relative_tolerance * field_relative_tolerance * reference_squared;
        if (!fidelity) {
          // A poor flow prediction does not imply the original trust radius
          // was wrong. Drop the predictor and retry the original normal step.
          normal_flow_ready = false;
          ++flow_fidelity_rejections;
#ifdef GCVO_PROFILE_SOLVER_STATS
          ++rejected_trials;
#endif
          continue;
        }
      }
#endif
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
      const double reduction_ratio =
          actual_reduction / trial_predicted_reduction;
#elif defined(GCVO_TRUST_NORMAL_FLOW)
      const double reduction_ratio = actual_reduction /
          (flow.modeled_steps >= 2 ? flow.predicted_reduction : trust_step.predicted_reduction);
#else
      const double reduction_ratio =
          actual_reduction / trust_step.predicted_reduction;
#endif
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
      native_radius_trace.trial(delta,trust_step.boundary,
          delta.head<3>().norm()<rotation_tolerance && delta.tail<3>().norm()<translation_tolerance,
          trust_radius,trust_step.predicted_reduction,actual_reduction,reduction_ratio);
#endif
#ifdef GCVO_MOMENT_SCORE_RESPONSE_TRACE_20261005
      if (broyden_scope)
        moment_score_trace_20261005::write(std::cerr,neighbors,inner,used_broyden,score_broyden.updates(),
            actual_reduction>=0. && reduction_ratio>=0.,current.error,trial.error,
            trust_step.predicted_reduction,trace_radius,trace_native_delta,delta,
            current.gradient,trial.gradient,current.hessian,trial.hessian,current.motion_metric,
            score_broyden.normalized_matrix());
#endif
#ifdef GCVO_SOLVER_NEIGHBOR_TRACE
      const Eigen::Matrix4d previous_pose = transform.matrix();
      const Eigen::Matrix4d proposed_pose = candidate.matrix();
      const SolverNeighborTrace forward_neighbors =
          trace_solver_neighbor_direction(
              moving, fixed_tree, previous_pose, proposed_pose, neighbors);
      const SolverNeighborTrace reverse_neighbors =
          trace_solver_neighbor_direction(
              fixed, moving_tree, previous_pose.inverse(),
              proposed_pose.inverse(), neighbors);
      std::cerr << "SOLVER_NEIGHBOR_TRIAL " << std::setprecision(17)
                << trace_stage << ' ' << iterations << ' ' << inner << ' '
                << (actual_reduction >= 0.0 && reduction_ratio >= 0.0) << ' '
                << trust_step.boundary << ' ' << trust_radius << ' '
                << trust_step.metric_norm << ' ' << reduction_ratio << ' '
                << forward_neighbors.sampled << ' '
                << forward_neighbors.certified << ' '
                << forward_neighbors.stable_membership << ' '
                << reverse_neighbors.sampled << ' '
                << reverse_neighbors.certified << ' '
                << reverse_neighbors.stable_membership << '\n';
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
      if(lagged_enabled)
        lagged_refresh_pending=!std::isfinite(reduction_ratio) || reduction_ratio<0.25 || actual_reduction<0.;
#endif
      if (!std::isfinite(reduction_ratio) || reduction_ratio < 0.25) {
#ifdef GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006
        const double old_radius=trust_radius;
        trust_radius=displacement_radius_enabled ? rejected_displacement_radius_20261006::radius(
            old_radius,trust_step.metric_norm,actual_reduction,trust_step.boundary) : .25*old_radius;
        displacement_radius_shortenings+=trust_radius<.25*old_radius;
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
        if(support_eligible && actual_reduction<0. && support_small(delta)) {
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
          if(support_anchor_resident && !support_known)capture_support();
#endif
          if(support_known)++support_hits;else ++support_misses;
          const double selected=support_safe_radius_solver_20261006::select(
              trust_radius,support_known?support_radius:0.,true,actual_reduction);
          support_shortenings+=selected<trust_radius;trust_radius=selected;
        }
#endif
#else
#ifdef GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005
        const double original_radius = trust_radius*0.25;
        if (interpolate_rejections && actual_reduction < 0.0) {
          trust_radius = capture_rejection_interpolation_20261005::radius(
              trust_radius, trust_step.metric_norm, current.error, trial.error,
              current.gradient.dot(delta));
          interpolated_rejections += trust_radius < original_radius;
        } else trust_radius = original_radius;
#else
        trust_radius *= 0.25;
#endif
#endif
      }
      else if (reduction_ratio > 0.75 &&
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
               trial_boundary)
#else
               trust_step.boundary)
#endif
        trust_radius *= 2.0;
      if (actual_reduction >= 0.0 && reduction_ratio >= 0.0) {
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
        tangent_accepted+=used_tangent;
#endif
#ifdef GCVO_TRUST_SCORE_BROYDEN
        if (broyden_scope) {
          score_broyden.observe(current.hessian, current.motion_metric, delta,
                               trial.gradient - current.gradient);
          broyden_accepted += used_broyden;
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
          cone_accepted+=used_stop_cone;
#endif
        }
#endif
#else
      if (trial.error <= current.error) {
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
        {
#else
        if (neighbors >= 16) {
#endif
          flow_previous_normal = trust_step.delta;
          flow_previous_displacement = delta;
          normal_flow_ready = !trust_step.boundary;
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
          // Consume this accepted secant once, at the next native normal
          // evaluation. Never fit a clipped trust-boundary step as the field.
          flow_observation_pending = normal_flow_ready && flow.modeled_steps < 2;
#endif
          if (flow.modeled_steps >= 2) {
            ++flow_accepted;
            flow_modeled_steps += flow.modeled_steps;
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
            // Preserve the original finite normal-iteration cap: modeled
            // updates are charged, although their GPU evaluations are skipped.
            iterations += flow.modeled_steps - 1;
            flow_virtual_extra_steps += flow.modeled_steps - 1;
#endif
          }
        }
#endif
#ifdef GCVO_TRUST_SCORE_SR1
#ifdef GCVO_TRUST_SCORE_SR1_STOP_AUDIT
        if (neighbors >= 16 && delta.head<3>().norm() < rotation_tolerance &&
            delta.tail<3>().norm() < translation_tolerance) {
          const auto normal_check = solve_intrinsic_trust_region(
              current.hessian, current.gradient, current.motion_metric,
              proposal_trust_radius);
          const bool normal_small = normal_check.valid &&
              normal_check.delta.head<3>().norm() < rotation_tolerance &&
              normal_check.delta.tail<3>().norm() < translation_tolerance;
          std::cerr << "SCORE_SR1_STOP_AUDIT " << std::setprecision(17)
                    << neighbors << ' ' << normal_small << ' '
                    << delta.head<3>().norm() << ' ' << delta.tail<3>().norm() << ' '
                    << normal_check.delta.head<3>().norm() << ' '
                    << normal_check.delta.tail<3>().norm() << ' '
                    << rotation_tolerance << ' ' << translation_tolerance << '\n';
        }
#endif
        if (neighbors >= 16) {
          score_secant_step = delta;
          score_secant_change = trial.gradient - current.gradient;
          score_secant_ready = true;
        }
#endif
#if defined(GCVO_FPN_INTRINSIC_TRUST_REGION) && \
    defined(GCVO_TRUST_SECANT_CALIBRATION)
        // Along the accepted displacement, fit the curvature of a scalar
        // quadratic to the true objective change. The next solve uses this
        // as a guarded model calibration; no GT or online branch choice is
        // involved. Ignore tiny or non-positive-curvature secants, where
        // subtraction error or a nonconvex direction makes the ratio noisy.
        if (neighbors >= 32 && trust_step.metric_norm > 0.01) {
          const double nominal_curvature =
              delta.dot(current.hessian * delta);
          const double observed_curvature = 2.0 *
              (trial.error - current.error - current.gradient.dot(delta));
          if (std::isfinite(nominal_curvature) &&
              std::isfinite(observed_curvature) &&
              nominal_curvature > 1.0e-14 && observed_curvature > 0.0) {
            const double measured_scale = std::clamp(
                observed_curvature / nominal_curvature, 0.4, 1.5);
            secant_curvature_scale =
                0.5 * secant_curvature_scale + 0.5 * measured_scale;
          }
        }
#endif
#if defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
        const ConditionalSystem accepted_full =
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
            (neighbors < 16 || neighbors > 64 ||
             !std::isinf(compact_support_squared)) ? trial :
#endif
            bilateral_system(
            fixed, moving, fixed_tree, moving_tree, candidate,
            maximum_correspondence_distance, neighbors, temperature,
            bandwidth_squared, radial_scale_squared, outlier_energy,
            fixed_features, moving_features, feature_length,
            posterior_curvature, rotated_covariance_gradient,
            compact_support_squared, false,
            compact_support_exempt_candidates, &motion_metric,
            false, nullptr, nullptr, &gpu_knn_pair, false, true);
        if (accepted_full.queries != trial.queries ||
            std::abs(accepted_full.error - trial.error) > 1.0e-11)
          throw std::runtime_error(
              "energy-only trial disagreed with accepted full objective");
#if defined(GCVO_PROFILE_SOLVER_STATS) && defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
        if (neighbors >= 16 && neighbors <= 64 && std::isinf(compact_support_squared))
          ++cached_trial_normal_completions;
#endif
#if defined(GCVO_PROFILE_SOLVER_STATS) && !defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
        ++system_evaluations;
#endif
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
        if (!trial_normals_available)
          throw std::runtime_error("CPU accepted a trial without its required exact normals");
#endif
        transform = candidate;
#if defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
        current = accepted_full;
#else
        current = trial;
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
        support_known=false;support_anchor_resident=support_eligible;
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
        if(fresh_enabled)support_anchor_resident=fresh_trial_full;
#endif
        if(support_eligible && support_anchor_resident && !support_small(delta)) {
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
          retain_support();
#elif defined(GCVO_SUPPORT_SAFE_EAGER_ANCHOR_20261006)
          capture_support();
#else
          const auto next=solve_intrinsic_trust_region(current.hessian,current.gradient,current.motion_metric,trust_radius);
          if(next.valid && support_small(next.delta))capture_support();
#endif
        }
#endif
#if defined(GCVO_GPU_EXACT_KNN) && defined(GCVO_GPU_CERTIFIED_REUSE)
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
#ifdef GCVO_FRESH_AUXILIARY_FULL_OWNER_PROMOTION_20261006
        // Build manifest verifies BOTH expanded caches at every eligible K;
        // exact search already finalized them. Do not invalidate a genuine
        // FULL result owner through the otherwise empty promotion wrapper.
        if(!fresh_enabled)
#else
        // Typed B cannot claim FULL promotion. Its original expanded exact
        // searches already finalized the witness anchors at all eligible K.
        if(!fresh_enabled || fresh_trial_full)
#endif
#endif
        if(unified_ablation::config().direction==0) gpu_knn_pair.fused.promote_last_neighbors();
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
#ifndef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
        support_anchor_resident=false;
#endif
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
        std::swap(current_neighbor_cache, trial_neighbor_cache);
#endif
#ifndef GCVO_FPN_INTRINSIC_TRUST_REGION
        lambda /= 10.0;
#endif
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
        converged =
            delta.head<3>().norm() + inner_delta.head<3>().norm() <
                rotation_tolerance &&
            delta.tail<3>().norm() + inner_delta.tail<3>().norm() <
                translation_tolerance;
#else
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
        converged = trust_step.delta.head<3>().norm() < rotation_tolerance &&
                    trust_step.delta.tail<3>().norm() < translation_tolerance;
#else
        converged = delta.head<3>().norm() < rotation_tolerance &&
                    delta.tail<3>().norm() < translation_tolerance;
#endif
#endif
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
        if(fresh_enabled) {
          if(converged && !fresh_auxiliary_normal_20261006::certified(
              fresh_current_full,delta.head<3>().norm(),delta.tail<3>().norm(),
              rotation_tolerance,translation_tolerance))
            throw std::runtime_error("auxiliary matrix attempted original FULL stopping");
          fresh_stops+=converged;fresh_current_full=fresh_trial_full;
        }
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
        if(lagged_enabled) {
          converged=converged && lagged_native_normal_20261006::small(
              lagged_current_fresh,delta.head<3>().norm(),delta.tail<3>().norm(),
              rotation_tolerance,translation_tolerance);
          lagged_stops+=converged;++lagged_accepted;
          lagged_current_fresh=lagged_trial_full;
        }
#endif
        accepted = true;
#ifdef GCVO_PROFILE_SOLVER_STATS
        ++accepted_trials;
#endif
#ifdef GCVO_CONVERGENCE_TRACE
        ++convergence_accepted;
        emit_convergence(iterations + 1);
#endif
        break;
      }
#ifdef GCVO_SOLVER_DIRECTIONAL_AUDIT
      if (!directional_rejection_audited &&
          trust_step.metric_norm > 1.0e-8 &&
          trust_step.metric_norm < 0.005) {
        const Eigen::Matrix<double, 6, 1> direction =
            delta / trust_step.metric_norm;
        const double epsilon = std::min(1.0e-5,
                                        0.1 * trust_step.metric_norm);
        auto probe = [&](double signed_epsilon) {
          const Eigen::Isometry3d pose =
              transform * small_gicp::se3_exp(signed_epsilon * direction);
          return bilateral_system(
              fixed, moving, fixed_tree, moving_tree, pose,
              maximum_correspondence_distance, neighbors, temperature,
              bandwidth_squared, radial_scale_squared, outlier_energy,
              fixed_features, moving_features, feature_length,
              posterior_curvature, rotated_covariance_gradient,
              compact_support_squared, false,
              compact_support_exempt_candidates, &motion_metric,
              false, nullptr, nullptr, &gpu_knn_pair);
        };
        const ConditionalSystem plus = probe(epsilon);
        const ConditionalSystem minus = probe(-epsilon);
        const ConditionalSystem plus_small = probe(0.25 * epsilon);
        const ConditionalSystem minus_small = probe(-0.25 * epsilon);
        const double fd = (plus.error - minus.error) / (2.0 * epsilon);
        const double fd_small =
            (plus_small.error - minus_small.error) / (0.5 * epsilon);
        std::cerr << "SOLVER_DIRECTIONAL_AUDIT " << std::setprecision(17)
                  << directional_audit_stage << ' ' << neighbors << ' '
                  << trust_step.metric_norm << ' ' << reduction_ratio << ' '
                  << current.gradient.dot(direction) << ' ' << fd << ' '
                  << fd_small << ' '
                  << (trial.error - current.error) /
                         trust_step.metric_norm << ' '
                  << current.queries << ' ' << trial.queries << ' '
                  << plus.queries << ' ' << minus.queries << ' '
                  << plus_small.queries << ' ' << minus_small.queries
                  << '\n';
        directional_rejection_audited = true;
      }
#endif
#ifdef GCVO_PROFILE_SOLVER_STATS
      ++rejected_trials;
#endif
#ifndef GCVO_FPN_INTRINSIC_TRUST_REGION
      lambda *= 10.0;
#endif
    }
    if (!accepted) break;
  }
  }
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
  if(fresh_enabled && !fresh_current_full)refresh_fresh_current();
  if(fresh_enabled) {
    if(!fresh_current_full || fresh_stops!=static_cast<int>(converged))
      throw std::runtime_error("fresh auxiliary final native normal/certificate missing");
    std::cerr<<"FRESH_AUXILIARY_STATS "<<neighbors<<' '<<fresh_full<<' '<<fresh_aux<<' '
        <<fresh_refresh<<' '<<fresh_full_trials<<' '<<fresh_stops<<' '<<converged<<'\n';
  }
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
  // The original terminal consumes final_normal after this call. Restore its
  // true current-pose H/g, even after an accepted full-H-certified small step.
  // This refresh is charged to the original native timer/evaluation counter.
  if(lagged_enabled && !lagged_current_fresh) {
    refresh_lagged_current();
#ifdef GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006
    ++lagged_exit_refreshes;
#endif
  }
  if(lagged_enabled)
    std::cerr<<"SOLVER_LAGGED_NATIVE_NORMAL "<<neighbors<<' '<<lagged_full<<' '<<lagged_scores
             <<' '<<lagged_refreshes<<' '<<lagged_accepted<<' '<<lagged_stops<<' '<<converged
             <<' '<<lagged_full_trials<<'\n';
#ifdef GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006
  if(lagged_enabled)
    std::cerr<<"SOLVER_LAGGED_REFRESH_REASONS "<<neighbors<<' '<<lagged_small_refreshes
             <<' '<<lagged_poor_refreshes<<' '<<lagged_invalid_refreshes<<' '<<lagged_exit_refreshes<<'\n';
#endif
#endif
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
  if (fine_radius_eligible) {
    within_pair_gpu_contexts->fine_radius_cache.store(
        fine_radius_signature,transform.matrix().data(),trust_radius,
        converged && trust_radius_initialized && current.hessian.allFinite() && current.gradient.allFinite());
  }
#endif
#ifdef GCVO_TRUST_SCORE_SR1
  std::cerr << "SOLVER_SCORE_SR1 " << neighbors << ' '
            << score_sr1_corrections << '\n';
#endif
#ifdef GCVO_TRUST_SCORE_BROYDEN
  std::cerr << "SOLVER_SCORE_BROYDEN " << neighbors << ' ' << broyden_proposals
            << ' ' << broyden_accepted << ' ' << score_broyden.updates()
            << ' ' << broyden_native_stop << '\n';
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
  if (preserve_native_stop)
    std::cerr<<"SOLVER_MOMENT_STOP_CONE "<<neighbors<<' '<<cone_attempts<<' '<<cone_limited
             <<' '<<cone_invalid<<' '<<cone_small<<' '<<cone_used<<' '<<cone_accepted<<'\n';
#endif
#endif
#ifdef GCVO_TRUST_NORMAL_FLOW
  std::cerr << "SOLVER_NORMAL_FLOW " << neighbors << ' ' << flow_proposals << ' '
            << flow_accepted << ' ' << flow_fidelity_rejections << ' '
            << flow_modeled_steps << '\n';
#ifdef GCVO_TRUST_COUPLED_NORMAL_FLOW
  std::cerr << "SOLVER_COUPLED_FLOW " << neighbors << ' ' << coupled_flow.updates()
            << ' ' << flow_virtual_extra_steps << '\n';
#endif
#endif
#ifdef GCVO_CERTIFIED_KNN_REUSE
  std::cerr << "CERTIFIED_KNN_REUSE " << certified_knn_stats.reused << ' '
            << certified_knn_stats.queries << '\n';
#endif
#ifdef GCVO_GPU_EXACT_KNN
#ifdef GCVO_GPU_FUSED_SYSTEM
  std::cerr << "GPU_FUSED_SYSTEM_QUERIES "
            << gpu_knn_pair.queries.load() << '\n';
#ifdef GCVO_GPU_BLOCK_VALIDATE
  std::cerr << "GPU_BLOCK_VALIDATE " << std::setprecision(17)
            << gpu_knn_pair.block_validation_directions << ' '
            << gpu_knn_pair.block_validation_hessian_abs << ' '
            << gpu_knn_pair.block_validation_gradient_abs << ' '
            << gpu_knn_pair.block_validation_error_abs << '\n';
#endif
#ifdef GCVO_GPU_DUAL_VALIDATE
  std::cerr << "GPU_DUAL_VALIDATE " << std::setprecision(17)
            << gpu_knn_pair.dual_validation_systems << ' '
            << gpu_knn_pair.dual_validation_hessian_abs << ' '
            << gpu_knn_pair.dual_validation_gradient_abs << ' '
            << gpu_knn_pair.dual_validation_error_abs << '\n';
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  auto gpu_timing = gpu_knn_pair.fused.timing();
#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
  gpu_timing.pose_prepare_upload_seconds-=gpu_stage_timing_start.pose_prepare_upload_seconds;
  gpu_timing.query_upload_seconds-=gpu_stage_timing_start.query_upload_seconds;
  gpu_timing.knn_kernel_seconds-=gpu_stage_timing_start.knn_kernel_seconds;
  gpu_timing.posterior_kernel_seconds-=gpu_stage_timing_start.posterior_kernel_seconds;
  gpu_timing.reduction_kernel_seconds-=gpu_stage_timing_start.reduction_kernel_seconds;
  gpu_timing.system_download_seconds-=gpu_stage_timing_start.system_download_seconds;
  gpu_timing.directional_evaluations-=gpu_stage_timing_start.directional_evaluations;
  gpu_timing.dual_evaluation_wall_seconds-=gpu_stage_timing_start.dual_evaluation_wall_seconds;
  gpu_timing.bidirectional_evaluations-=gpu_stage_timing_start.bidirectional_evaluations;
#endif
  std::cerr << "GPU_FUSED_TIMING " << std::setprecision(17)
            << gpu_timing.pose_prepare_upload_seconds << ' '
            << gpu_timing.query_upload_seconds << ' '
            << gpu_timing.knn_kernel_seconds << ' '
            << gpu_timing.posterior_kernel_seconds << ' '
            << gpu_timing.reduction_kernel_seconds << ' '
            << gpu_timing.system_download_seconds << ' '
            << gpu_timing.directional_evaluations << ' '
            << gpu_timing.dual_evaluation_wall_seconds << ' '
            << gpu_timing.bidirectional_evaluations << '\n';
  std::cerr << "GPU_HOST_TIMING " << std::setprecision(17)
            << solver_speed_breakdown.gpu_query_prepare_seconds << ' '
            << solver_speed_breakdown.gpu_evaluate_wall_seconds << ' '
            << solver_speed_breakdown.gpu_result_convert_seconds << ' '
            << solver_speed_breakdown.gpu_direction_reduce_seconds << '\n';
#endif
#else
  std::cerr << "GPU_KNN_STATUS " << gpu_knn_pair.queries.load() << ' '
            << gpu_knn_pair.cpu_fallbacks.load() << ' '
            << gpu_knn_pair.cpu_disagreements.load() << '\n';
#endif
#endif
#ifdef GCVO_SPEED_PROFILE_SOLVER
  const double breakdown_total = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - breakdown_started).count();
  std::cerr << "SOLVER_BREAKDOWN " << std::setprecision(17)
            << breakdown_total << ' ' << solver_speed_breakdown.systems << ' '
            << solver_speed_breakdown.pose_cache_seconds << ' '
            << solver_speed_breakdown.forward_seconds << ' '
            << solver_speed_breakdown.reverse_seconds << ' '
            << solver_speed_breakdown.system_other_seconds << ' '
            << solver_speed_breakdown.trust_step_seconds << ' '
            << solver_speed_breakdown.sampled_search_seconds << ' '
            << solver_speed_breakdown.sampled_accumulate_seconds << ' '
            << solver_speed_breakdown.sampled_queries << ' '
            << solver_speed_breakdown.sampled_candidates << '\n';
#endif
#ifdef GCVO_REJECTED_DISPLACEMENT_RADIUS_20261006
  if(displacement_radius_enabled)std::cerr<<"REJECTED_DISPLACEMENT_STATS "<<neighbors<<' '
      <<displacement_radius_shortenings<<'\n';
#endif
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
  if(tangent_eligible)std::cerr<<"TANGENT_CURVATURE_STATS "<<neighbors<<' '<<tangent_used<<' '
      <<tangent_accepted<<' '<<tangent_stop_guards<<' '<<tangent_unavailable<<' '<<tangent_invalid<<'\n';
#endif
#ifdef GCVO_SUPPORT_SAFE_RADIUS_SOLVER_20261006
  if(support_eligible)std::cerr<<"SUPPORT_SAFE_STATS "<<neighbors<<' '<<support_captures<<' '
      <<support_hits<<' '<<support_misses<<' '<<support_shortenings<<'\n';
#ifdef GCVO_SUPPORT_SAFE_DEFERRED_SOLVER_20261006
  if(support_eligible)std::cerr<<"SUPPORT_SAFE_DEFERRED_STATS "<<neighbors<<' '
      <<support_captures<<' '<<support_consumptions<<'\n';
#endif
#endif
#ifdef GCVO_NATIVE_RADIUS_FINE_TRACE_20261006
  native_radius_trace.end(converged);
#endif
#ifdef GCVO_PROFILE_NATIVE_SOLVE_NVTX_20261006
  native_stage_range.finish();
#endif
#ifdef GCVO_PROFILE_SOLVE
  std::cerr << "SOLVE_SECONDS " << std::chrono::duration<double>(
      std::chrono::steady_clock::now() - solve_started).count() << '\n';
#endif
#ifdef GCVO_PROFILE_SOLVER_STATS
#ifdef GCVO_FINE_RADIUS_HANDOFF_20261005
  if (fine_radius_eligible && fine_radius_policy != fine_radius_handoff_20261005::Policy::unchanged)
    std::cerr << "FINE_RADIUS_HANDOFF " << fine_radius_handoff_20261005::name(fine_radius_policy)
              << ' ' << fine_radius_hit << ' ' << std::setprecision(17)
              << fine_radius_native_initial << ' ' << fine_radius_chosen_initial
              << ' ' << fine_radius_cached << ' ' << trust_radius << '\n';
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  std::cerr << "CACHED_TRIAL_NORMAL_COMPLETIONS " << cached_trial_normal_completions << '\n';
#endif
#ifdef GCVO_CAPTURE_REJECTION_INTERPOLATION_20261005
  std::cerr << "CAPTURE_REJECTION_INTERPOLATION " << neighbors << ' '
            << interpolate_rejections << ' ' << interpolated_rejections << '\n';
#endif
  std::cerr << "SOLVER_STATS " << iterations << ' '
            << system_evaluations << ' ' << trial_evaluations << ' '
            << accepted_trials << ' ' << rejected_trials
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
            << ' ' << trust_radius
#else
            << ' ' << lambda
#endif
            << '\n';
#endif
#ifdef GCVO_SAMPLING_TERMINAL_CONSISTENCY_20261003
  sampling_terminal_consistency::final_normal = {
      current.hessian, current.gradient, transform.matrix(),
      current.hessian.allFinite() && current.gradient.allFinite()};
#endif
  return {transform.matrix(), converged, iterations, current.queries,
          current.error};
}

Eigen::Isometry3d interpolate_transform(const Eigen::Matrix4d& first,
                                        const Eigen::Matrix4d& second,
                                        double alpha) {
  Eigen::Quaterniond q_first(first.block<3, 3>(0, 0));
  Eigen::Quaterniond q_second(second.block<3, 3>(0, 0));
  if (q_first.dot(q_second) < 0.0) q_second.coeffs() *= -1.0;
  Eigen::Isometry3d result = Eigen::Isometry3d::Identity();
  result.linear() = q_first.slerp(alpha, q_second).normalized()
                        .toRotationMatrix();
  result.translation() =
      (1.0 - alpha) * first.block<3, 1>(0, 3) +
      alpha * second.block<3, 1>(0, 3);
  return result;
}

void print_path_diagnostic(
    const char* name,
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    const Eigen::Matrix4d& terminal,
    double maximum_correspondence_distance,
    double radial_scale_squared,
    double outlier_energy) {
  for (int step = 0; step <= 10; ++step) {
    const double alpha = static_cast<double>(step) / 10.0;
    const Eigen::Isometry3d transform =
        interpolate_transform(initial, terminal, alpha);
    const ConditionalSystem forward = conditional_direction(
        fixed, moving, fixed_tree, moving_tree, transform,
        maximum_correspondence_distance, 4, 1.0, 0.0,
        radial_scale_squared, outlier_energy, true);
    const ConditionalSystem reverse = conditional_direction(
        fixed, moving, fixed_tree, moving_tree, transform,
        maximum_correspondence_distance, 4, 1.0, 0.0,
        radial_scale_squared, outlier_energy, false);
    const ConditionalSystem joint = bilateral_system(
        fixed, moving, fixed_tree, moving_tree, transform,
        maximum_correspondence_distance, 4, 1.0, 0.0,
        radial_scale_squared, outlier_energy);
    const Eigen::Matrix<double, 6, 1> delta =
        (joint.hessian +
         1.0e-3 * Eigen::Matrix<double, 6, 6>::Identity())
            .ldlt()
            .solve(-joint.gradient);
    std::cout << "DIAG " << name << ' ' << alpha << ' ' << forward.error << ' '
              << reverse.error << ' ' << joint.error << ' '
              << forward.queries << ' ' << reverse.queries << ' '
              << delta.head<3>().norm() << ' '
              << delta.tail<3>().transpose() << '\n';
  }
}

}  // namespace

#ifndef GCVO_CONDITIONAL_SURFACE_KERNEL_NO_MAIN
int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const auto fixed_raw = load_kitti(args.fixed_path);
    const auto moving_raw = load_kitti(args.moving_path);
    const double intrinsic_scale = std::sqrt(
        median_nearest_neighbor_distance(fixed_raw) *
        median_nearest_neighbor_distance(moving_raw));
    const double voxel_resolution = 7.0 * intrinsic_scale;
    const double correspondence_distance = 14.0 * intrinsic_scale;
    auto [fixed_base, fixed_tree] = small_gicp::preprocess_points(
        xyz_points(*fixed_raw), voxel_resolution, 10, 8);
    auto [moving_base, moving_tree] = small_gicp::preprocess_points(
        xyz_points(*moving_raw), voxel_resolution, 10, 8);
    const small_gicp::PointCloud fixed = *fixed_base;
    const small_gicp::PointCloud moving = *moving_base;
    const Eigen::Matrix4d initial = make_initial(args);

    std::cout << std::setprecision(17);
    std::cout << "META " << intrinsic_scale << ' ' << voxel_resolution << ' '
              << correspondence_distance << ' ' << fixed.size() << ' '
              << moving.size() << " 1\n";

    const Run gicp_forward = align(
        fixed, moving, *fixed_tree, initial, correspondence_distance,
        small_gicp::RegistrationSetting::GICP);
    const Run gicp_reverse_native = align(
        moving, fixed, *moving_tree, initial.inverse(),
        correspondence_distance, small_gicp::RegistrationSetting::GICP);
    const Eigen::Matrix4d gicp_reverse =
        gicp_reverse_native.transform.inverse();
    const Eigen::Matrix4d gicp_symmetric =
        pose_midpoint(gicp_forward.transform, gicp_reverse);
    std::cout << "RUN GICP FORWARD " << gicp_forward.converged << ' '
              << gicp_forward.iterations << ' ' << gicp_forward.inliers << ' '
              << gicp_forward.error << '\n';
    std::cout << "RUN GICP REVERSE " << gicp_reverse_native.converged << ' '
              << gicp_reverse_native.iterations << ' '
              << gicp_reverse_native.inliers << ' '
              << gicp_reverse_native.error << '\n';
    print_transform("POSE GICP FORWARD", gicp_forward.transform);
    print_transform("POSE GICP REVERSE", gicp_reverse);
    print_transform("POSE GICP SYMMETRIC", gicp_symmetric);
    print_path_diagnostic(
        "LEGACY_PATH",
        fixed, moving, *fixed_tree, *moving_tree, initial,
        gicp_forward.transform, correspondence_distance,
        0.0,
        std::numeric_limits<double>::infinity());
    print_path_diagnostic(
        "COMPLETE_PATH",
        fixed, moving, *fixed_tree, *moving_tree, initial,
        gicp_forward.transform, std::numeric_limits<double>::infinity(),
        0.0,
        std::numeric_limits<double>::infinity());
    print_path_diagnostic(
        "CENSORED_PATH",
        fixed, moving, *fixed_tree, *moving_tree, initial,
        gicp_forward.transform, std::numeric_limits<double>::infinity(),
        0.0,
        kChiSquare99HalfEnergy);
    print_path_diagnostic(
        "HEAVY_TAIL_PATH",
        fixed, moving, *fixed_tree, *moving_tree, initial,
        gicp_forward.transform, std::numeric_limits<double>::infinity(),
        correspondence_distance * correspondence_distance,
        kChiSquare99HalfEnergy);

    const std::array<int, 3> neighbor_counts = {1, 4, 8};
    for (int neighbors : neighbor_counts) {
      const std::string name = "CSK_K" + std::to_string(neighbors);
      const Run forward = align_conditional(
          fixed, moving, *fixed_tree, initial, correspondence_distance,
          neighbors, 1.0);
      const Run reverse_native = align_conditional(
          moving, fixed, *moving_tree, initial.inverse(),
          correspondence_distance, neighbors, 1.0);
      const Eigen::Matrix4d reverse = reverse_native.transform.inverse();
      const Eigen::Matrix4d symmetric =
          pose_midpoint(forward.transform, reverse);
      std::cout << "RUN " << name << " FORWARD " << forward.converged << ' '
                << forward.iterations << ' ' << forward.inliers << ' '
                << forward.error << '\n';
      std::cout << "RUN " << name << " REVERSE "
                << reverse_native.converged << ' '
                << reverse_native.iterations << ' '
                << reverse_native.inliers << ' ' << reverse_native.error
                << '\n';
      print_transform("POSE " + name + " FORWARD", forward.transform);
      print_transform("POSE " + name + " REVERSE", reverse);
      print_transform("POSE " + name + " SYMMETRIC", symmetric);
    }
    const Run bilateral = align_bilateral_conditional(
        fixed, moving, *fixed_tree, *moving_tree, initial,
        correspondence_distance, 4, 1.0, 0.0,
        0.0,
        std::numeric_limits<double>::infinity(), 20);
    std::cout << "RUN BCSK_K4 JOINT " << bilateral.converged << ' '
              << bilateral.iterations << ' ' << bilateral.inliers << ' '
              << bilateral.error << '\n';
    print_transform("POSE BCSK_K4 JOINT", bilateral.transform);
    const Run complete_support = align_bilateral_conditional(
        fixed, moving, *fixed_tree, *moving_tree, initial,
        std::numeric_limits<double>::infinity(), 4, 1.0, 0.0,
        0.0,
        std::numeric_limits<double>::infinity(), 20);
    std::cout << "RUN BCSK_COMPLETE_K4 JOINT " << complete_support.converged
              << ' ' << complete_support.iterations << ' '
              << complete_support.inliers << ' ' << complete_support.error
              << '\n';
    print_transform("POSE BCSK_COMPLETE_K4 JOINT",
                    complete_support.transform);
    const Run censored = align_bilateral_conditional(
        fixed, moving, *fixed_tree, *moving_tree, initial,
        std::numeric_limits<double>::infinity(), 4, 1.0, 0.0,
        0.0,
        kChiSquare99HalfEnergy, 20);
    std::cout << "RUN BCSK_CENSORED_K4 JOINT " << censored.converged << ' '
              << censored.iterations << ' ' << censored.inliers << ' '
              << censored.error << '\n';
    print_transform("POSE BCSK_CENSORED_K4 JOINT", censored.transform);
    const Run heavy_tail = align_bilateral_conditional(
        fixed, moving, *fixed_tree, *moving_tree, initial,
        std::numeric_limits<double>::infinity(), 4, 1.0, 0.0,
        correspondence_distance * correspondence_distance,
        kChiSquare99HalfEnergy, 20);
    std::cout << "RUN BCSK_HEAVY_TAIL_K4 JOINT " << heavy_tail.converged << ' '
              << heavy_tail.iterations << ' ' << heavy_tail.inliers << ' '
              << heavy_tail.error << '\n';
    print_transform("POSE BCSK_HEAVY_TAIL_K4 JOINT",
                    heavy_tail.transform);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "conditional_surface_kernel_probe: " << error.what() << '\n';
    return 2;
  }
}
#endif
