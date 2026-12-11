#pragma once

#include <small_gicp/ann/kdtree.hpp>
#include <small_gicp/points/point_cloud.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace fpn_gpu {

class V3PoseSystem;

struct KnnBatch {
  std::vector<std::uint32_t> indices;
  std::vector<double> squared_distances;
  std::size_t query_count = 0;
  int neighbors = 0;
};

// The tree is built by the unchanged CPU V3 preprocessing. Only its exact
// point order and node structure are mirrored onto one GPU. This context is
// owned by one two-frame, one-scale solve and never shares frame history.
class ExactKnnTree {
 public:
  ExactKnnTree(const small_gicp::KdTree<small_gicp::PointCloud>& tree,
               std::size_t maximum_queries, int maximum_neighbors);
  ~ExactKnnTree();
  ExactKnnTree(const ExactKnnTree&) = delete;
  ExactKnnTree& operator=(const ExactKnnTree&) = delete;

  const KnnBatch& search(const std::vector<Eigen::Vector4d>& queries,
                         int neighbors);
  // Explicit opt-in: first K entries are an exact unordered set and the final
  // K+1 witness stays exact. Caller must prove its objective is exchangeable;
  // rank-dependent component terms are incompatible. Off by default.
  void allow_exchangeable_prefix(bool enabled);

 private:
  friend class V3PoseSystem;
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

struct GpuQuerySystem {
  double hessian[36]{};  // Row-major 6x6.
  double gradient[6]{};
  double error = 0.0;
  int valid = 0;
  int shared_iterations=0,shared_converged=0;
  double shared_update=0.;
};

struct GpuBlockSystem {
  // Hessian, gradient, energy, and matched-query count, in that order.
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
  // Experimental extent-aware variant also stores valid query mass.
  double values[45]{};
#else
  double values[44]{};
#endif
};

struct GpuBlockBatch {
  const GpuBlockSystem* blocks = nullptr;
  std::size_t count = 0;
};

struct GpuBidirectionalBatch {
  GpuBlockBatch forward;
  GpuBlockBatch reverse;
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  bool normals_available = true;
#endif
};

#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
// Auxiliary force covariance, lower-row-packed. Never a measured native H.
struct GpuTangentCovarianceBlock20261006 {
  double covariance[21]{};
  double valid_queries=0., unavailable_queries=0.;
};
struct GpuTangentCovarianceSide20261006 {
  const GpuTangentCovarianceBlock20261006* blocks=nullptr;
  std::size_t count=0;
};
struct GpuTangentCurvatureBatch20261006 {
  GpuBidirectionalBatch measured;
  GpuTangentCovarianceSide20261006 forward,reverse;
  bool auxiliary_available=false;
};
#endif

#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
// Distinct view: E/g/counts are native FP64, the H slots contain only a
// proposal preconditioner. Never implicitly convert this into a FULL batch.
struct GpuFloatProposalNormalBatch20261006 {
  GpuBlockBatch forward, reverse;
};
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
// Auxiliary B with FP32 reverse rank accumulation. Never a native FULL view.
// Unsafe forward contraction is exact per-query; unsafe reverse history
// returns a complete original FULL recomputation, explicitly marked.
struct GpuFloatProposalRankFoldBatch20261006 {
  GpuBlockBatch forward,reverse;
  bool original_full_fallback=false;
};
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
// Reverse B stays FP32 through the original32-query sum tree. Only proposal
// blocks are exposed; an omitted reverse query normal is never native H.
struct GpuFloatReverseBlockBatch20261006 {
  GpuBlockBatch forward,reverse;
  bool original_full_fallback=false;
};
#endif
#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
// Auxiliary block normals only. Test-only counters are zero in production;
// no per-query payload or native FULL ownership is exposed by this type.
struct GpuFloatBidirectionalBlockBatch20261006 {
  GpuBlockBatch forward,reverse;
  bool original_full_fallback=false;
  std::uint32_t forward_float_blocks=0,forward_full_blocks=0;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  bool used_pose_guard_ticket=false;
#endif
};
#endif

#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
// Same logical32-query auxiliary blocks, two independent warps per packet.
// Distinct view; never an ordinary FULL or measured-H batch.
struct GpuFloatTwoWarpPacketBatch20261006 {
  GpuBlockBatch forward,reverse;
  bool original_full_fallback=false;
  std::uint32_t forward_float_blocks=0,forward_full_blocks=0;
  bool used_pose_guard_ticket=false;
};
#endif

#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
// An owned, explicitly Hessian-free value. Never alias a normal-equation
// batch or make an omitted H look like a measured zero matrix.
struct GpuNativeScoreBlock20261005 {
  double gradient[6]{};
  double error=0., valid_queries=0., valid_mass=0.;
};
struct GpuNativeScoreBatch20261005 {
  std::vector<GpuNativeScoreBlock20261005> forward, reverse;
};
#endif

#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
// Original auxiliary B with an exactly equivalent IEEE bit-domain guard.
// Distinct view: never implicitly exposes proposal normals as native FULL H.
struct GpuFloatBitDomainGuardBatch20261006 {
  GpuBlockBatch forward,reverse;
  bool original_full_fallback=false;
  std::uint32_t forward_float_blocks=0,forward_full_blocks=0;
  bool used_pose_guard_ticket=false;
};
#endif

struct V3KernelParameters {
  unsigned ablation_flags=0;
  int direct_initialization=0;
  double direct_tolerance=1e-6;
  bool direct_score_enabled=false;
  int direct_steps=1;
  double direct_temperature=1.,direct_damping=1.;
  double* shared_weight_output=nullptr;
  int endpoint_evidence_mode = 0;
  int neighbors = 4;
  double maximum_squared = 0.0;
  double temperature = 1.0;
  double bandwidth_squared = 0.0;
  double radial_scale_squared = 0.0;
  double outlier_energy = 0.0;
  double compact_support_squared = 0.0;
  std::size_t compact_support_exempt_candidates = 0;
};

#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
// Owned conservative support radius, never a normal-equation/result payload.
struct GpuSupportSafeRadius20261006 {
  double radius=0.;
  std::uint64_t forward_queries=0,reverse_queries=0,uncertifiable_queries=0,refined_queries=0;
};
#endif

struct V3GpuTiming {
  double pose_prepare_upload_seconds = 0.0;
  double query_upload_seconds = 0.0;
  double knn_kernel_seconds = 0.0;
  double posterior_kernel_seconds = 0.0;
  double reduction_kernel_seconds = 0.0;
  double system_download_seconds = 0.0;
  double dual_evaluation_wall_seconds = 0.0;
  std::size_t directional_evaluations = 0;
  std::size_t bidirectional_evaluations = 0;
};

#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
// Owned proposal-only sufficient moments at a VERIFIED current full request.
// Never an original Hessian/gradient payload or a prediction of future target.
struct GpuAnchoredAffineMoments20261006 {
  std::array<double,90> precision{};
  std::array<double,12> force{};
  std::size_t forward_queries=0,reverse_queries=0;
};
#ifdef GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006
// Actual nonsymmetric native-force differential, NOT a scalar Hessian.
struct GpuAnchoredAffineResponse20261006 {
  std::array<double,36> force_response{};
  std::size_t forward_queries=0,reverse_queries=0;
};
#endif
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
// Independent context-owned support epoch, never an ordinary normal result.
struct GpuAffineSupportAnchor20261006 {
  std::uint64_t epoch=0;
  std::size_t forward_queries=0,reverse_queries=0;
};
struct GpuAffineSupportEvent20261006 {
  double energy_change=0.;std::array<double,6> force_change{};
  std::uint64_t changed_queries=0,union_components=0;
  GpuAffineSupportAnchor20261006 anchor{};
};
#endif
#endif

#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
// Independent owned value, NEVER an ordinary Hessian/query-system payload.
struct GpuCoarseEventFields20261005 {
  double energy=0.;
  double gradient[6]{};
  double force_response[36]{};  // nonsymmetric actual force differential
  std::uint64_t changed_queries=0,union_components=0;
  bool response_present=false;
};
#endif

// Experimental fused exact-KNN + candidate-kernel + posterior evaluator.
// The returned per-query systems are reduced by the unchanged CPU V3 code;
// this interface cannot select a pose or alter the trust-region trajectory.
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
struct CoarseAggregationSide {
  const small_gicp::PointCloud* cloud = nullptr;
  const small_gicp::KdTree<small_gicp::PointCloud>* tree = nullptr;
  std::vector<double> scatter6;
  std::vector<double> log_mass;
};
#endif

class V3PoseSystem {
 public:
  V3PoseSystem(const small_gicp::PointCloud& fixed,
               const small_gicp::PointCloud& moving,
               const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
               const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
               int maximum_neighbors);
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  // Dense query clouds and independent moment-matched candidate clouds.
  // This constructor supports the bidirectional device-prepared API only.
  V3PoseSystem(const small_gicp::PointCloud& fixed_queries,
               const small_gicp::PointCloud& moving_queries,
               const CoarseAggregationSide& fixed_candidates,
               const CoarseAggregationSide& moving_candidates,
               int maximum_neighbors);
  // Validation only: download the ordered K+1 rows of a successful hybrid
  // evaluation. Never called by the solver or a speed capture.
  KnnBatch audit_coarse_neighbors(bool query_moving) const;
#endif
  ~V3PoseSystem();
  V3PoseSystem(const V3PoseSystem&) = delete;
  V3PoseSystem& operator=(const V3PoseSystem&) = delete;

  void set_pose(const std::vector<Eigen::Vector4d>& transformed_points,
                const std::vector<Eigen::Matrix3d>& transformed_covariances,
                const std::vector<Eigen::Matrix<double, 3, 6>>& jacobians);
  void set_pose_device(const Eigen::Isometry3d& transform);
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  GpuCoarseEventFields20261005 capture_coarse_event_anchor(const V3KernelParameters& parameters);
  GpuCoarseEventFields20261005 evaluate_coarse_support_event(const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
  void set_query_masses(const std::vector<double>& fixed_masses,
                        const std::vector<double>& moving_masses);
#endif
  const std::vector<GpuQuerySystem>& evaluate(
      bool query_moving,
      const std::vector<Eigen::Vector4d>& queries,
      const V3KernelParameters& parameters);
  const std::vector<GpuQuerySystem>& evaluate_prepared(
      bool query_moving, const V3KernelParameters& parameters);
  GpuBlockBatch evaluate_reduced(
      bool query_moving,
      const std::vector<Eigen::Vector4d>& queries,
      const V3KernelParameters& parameters);
  GpuBlockBatch evaluate_reduced_prepared(
      bool query_moving, const V3KernelParameters& parameters);
  GpuBidirectionalBatch evaluate_both_reduced_prepared(
      const V3KernelParameters& parameters);
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
  // Actual original FULL plus separate auxiliary C; no Hessian substitution.
  GpuTangentCurvatureBatch20261006 evaluate_both_tangent_curvature_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
  GpuFloatProposalNormalBatch20261006 evaluate_both_float_proposal_normal_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
  GpuFloatProposalRankFoldBatch20261006 evaluate_both_float_proposal_rankfold_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
  GpuFloatReverseBlockBatch20261006 evaluate_both_float_reverse_block_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
  GpuFloatBidirectionalBlockBatch20261006 evaluate_both_float_bidirectional_block_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
  GpuFloatTwoWarpPacketBatch20261006 evaluate_both_float_two_warp_packet_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
  GpuFloatBitDomainGuardBatch20261006 evaluate_both_float_bit_domain_guard_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  // Explicit ORIGINAL dense FULL; only exact same-R pair inverses may reuse.
  GpuBidirectionalBatch evaluate_both_fixed_rotation_precision_prepared(const V3KernelParameters& parameters);
  // Validation only, not used by registration or required to produce FULL.
  std::array<std::uint64_t,4> audit_fixed_rotation_precision_counts() const;
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  // Matching successful ORIGINAL dense/full request; capture BEFORE promotion.
  GpuSupportSafeRadius20261006 capture_last_support_safe_radius(
      const V3KernelParameters& parameters,const Eigen::Matrix<double,6,6>& original_motion_metric);
#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
  std::uint64_t retain_last_support_safe_anchor(const V3KernelParameters& parameters);
  GpuSupportSafeRadius20261006 capture_retained_support_safe_radius(
      const V3KernelParameters& parameters,const Eigen::Matrix<double,6,6>& metric,
      std::uint64_t generation);
#endif
#endif
#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
  // Requires the matching successful ORIGINAL full/body Gaussian request.
  // Reuses its resident geometry/support. Initial prototype repeats pair
  // inverse/posterior arithmetic, which MUST be timed (not free/fused work).
  GpuAnchoredAffineMoments20261006 capture_last_affine_moments(
      const V3KernelParameters& parameters);
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  // Explicit original FULL request also retains its own Gaussian components.
  // Subsequent capture reuses them; ordinary methods/defaults remain unchanged.
  GpuBidirectionalBatch evaluate_both_affine_table_prepared(const V3KernelParameters& parameters);
#ifdef GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006
  GpuAnchoredAffineResponse20261006 capture_last_affine_response(const V3KernelParameters& parameters);
#ifdef GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006
  // Separate finite denseK4/BW0 API: current IDs and radius mask held locally.
  // Does NOT relax the original unbounded method or differentiate switches.
  GpuAnchoredAffineResponse20261006 capture_last_affine_active_response(const V3KernelParameters& parameters);
#endif
#endif
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
  // Copies current ORIGINAL support IDs only; table/normals are not replaced.
  GpuAffineSupportAnchor20261006 capture_last_affine_support(const V3KernelParameters& parameters);
  // Exact dynamic-minus-frozen-support correction at the CURRENT body pose.
  // Event-only KNN invalidates ordinary normal/table hits and promotion.
  GpuAffineSupportEvent20261006 evaluate_affine_support_event(
      const V3KernelParameters& parameters,const GpuAffineSupportAnchor20261006& anchor);
#endif
#endif
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
  // Original dynamic support, covariance, posterior, native g and energy.
  // No scalar-energy-gradient or Hessian claim. Per-query normal downloads
  // reject until another full request, and cache keys distinguish this mode.
  GpuNativeScoreBatch20261005 evaluate_both_native_score_prepared(
      const V3KernelParameters& parameters);
#endif
  // Opt-in solver-only GROUPED result: preserve every original 32-query
  // block and host fold; omit only the unused per-query diagnostic writes.
  // Download/reduction of the omitted query payload explicitly rejects.
  GpuBidirectionalBatch evaluate_both_blocks_only_prepared(
      const V3KernelParameters& parameters);
  // Explicit ordered-total request: one 45-field block per direction. The
  // ordinary reduced/full APIs keep their original 32-query block grouping.
  // Only an opt-in backend implements this request; otherwise it rejects it.
  GpuBidirectionalBatch evaluate_both_summed_prepared(
      const V3KernelParameters& parameters);
  // Solver-only ordered totals: all per-query normals are computed and
  // folded, but their diagnostic payload is not retained. Until another
  // full/grouped evaluation, per-query download/reduction explicitly rejects.
  GpuBidirectionalBatch evaluate_both_totals_only_prepared(
      const V3KernelParameters& parameters);
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  // Original exact trial objective, conservative GPU rejection certificate,
  // and necessary normals in one download/synchronization transaction.
  GpuBidirectionalBatch evaluate_both_trial_transaction_prepared(
      const V3KernelParameters& parameters, double current_error,
      bool normalize_by_mass);
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  // Exact trial objective; eligible coarse components remain resident at
  // this very pose. Fine/rank-dependent domains still compute the full system.
  GpuBidirectionalBatch evaluate_both_cached_trial_energy_prepared(
      const V3KernelParameters& parameters);
  // Consume the immediately preceding trial. No pose preparation, search or
  // component reconstruction. Pose, parameters and query masses must match.
  GpuBidirectionalBatch complete_last_cached_trial_prepared(
      const V3KernelParameters& parameters, const Eigen::Isometry3d& expected_pose);
#endif
#ifdef GCVO_GPU_ENERGY_TRIAL
  // Trial acceptance only needs the exact dynamic-top-K objective value.
  GpuBidirectionalBatch evaluate_both_energy_only_prepared(
      const V3KernelParameters& parameters);
  // After acceptance, compute derivatives with the exact candidate support
  // just searched at this identical pose; no second neighbor search.
  GpuBidirectionalBatch evaluate_both_last_exact_support_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
  // Inner local model: reuse the most recent exact top-K IDs, recomputing
  // kernels/posterior at the new pose without another neighbor search.
  // A caller must still accept or reject with the dynamic top-K objective.
  GpuBidirectionalBatch evaluate_both_fixed_support_prepared(
      const V3KernelParameters& parameters);
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
  // Called after objective acceptance for the original K+1 gap cache.
  // The separate enlarged-cache implementation refreshes a failed certificate
  // immediately at an exact trial search, including a rejected trial. This
  // remains a within-pair search anchor, not an additional pose estimate.
  void promote_last_neighbors();
#endif
  // Validation-only full download after evaluate_reduced, with no relaunch.
  const std::vector<GpuQuerySystem>& download_last_query_systems();
  void enable_timing();
  V3GpuTiming timing() const;

 private:
#ifdef GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006
  GpuAnchoredAffineResponse20261006 capture_affine_response_impl(
      const V3KernelParameters& parameters,bool active_set);
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  GpuCoarseEventFields20261005 coarse_event_prepared(const V3KernelParameters& parameters,bool capture);
#endif
  void launch_query_system(bool query_moving,
                           const std::vector<Eigen::Vector4d>* queries,
                           const V3KernelParameters& parameters);
  GpuBlockBatch reduce_last_query_system(bool query_moving);
  GpuBidirectionalBatch evaluate_both_reduced_prepared_impl(
      const V3KernelParameters& parameters, bool fixed_support,
      bool energy_only = false, bool cached_components = false,
      double current_error = 0.0, bool normalize_by_mass = false,
      bool summed = false, bool totals_only = false
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
      , bool native_score_only = false
#endif
      );
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace fpn_gpu
