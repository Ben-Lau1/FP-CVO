#include <atomic>
#include "engine/gpu_exact_knn_backend.hpp"
#include "detail/gpu_exact_knn_kernel.cuh"
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
#if !defined(GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006) || !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || \
    defined(GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006) || defined(GCVO_GPU_FIXED_ROTATION_PRECISION_20261006) || \
    defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006) || defined(GCVO_GPU_NATIVE_SCORE_ONLY_20261005) || \
    defined(GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004) || defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || \
    defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || defined(GCVO_GPU_POINT_COV_SOA_20261004) || \
    defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || defined(GCVO_GPU_ROUNDED_WORK_STATS) || \
    defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS) || defined(GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004) || \
    defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
    defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_RECIPROCAL_COMPONENTS)
#error "tangent covariance requires the independent original retained dense FP64 backend"
#endif
#include "detail/tangent_curvature_stream_20261006.hpp"
#endif
#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || \
    !defined(GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006) || \
    defined(GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006) || \
    defined(GCVO_GPU_FLOAT_DIRECT_AUX_SHUFFLE_20261006) || \
    defined(GCVO_GPU_FLOAT_SINGLE_STORE_FOLD_20261006) || \
    defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006)
#error "bit-domain guard requires original32-thread two-sided pose-guard backend only"
#endif
#include "detail/float_bit_domain_guard_20261006.hpp"
#endif
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || \
    !defined(GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006) || \
    defined(GCVO_GPU_FLOAT_DIRECT_AUX_SHUFFLE_20261006) || \
    defined(GCVO_GPU_FLOAT_SINGLE_STORE_FOLD_20261006) || \
    defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006)
#error "two-warp packet requires original verified arithmetic and pose guard only"
#endif
#include "detail/float_two_warp_packet_20261006.hpp"
#endif
#ifdef GCVO_GPU_FLOAT_SINGLE_STORE_FOLD_20261006
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || \
    !defined(GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006) || \
    defined(GCVO_GPU_FLOAT_DIRECT_AUX_SHUFFLE_20261006) || \
    defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006)
#error "single-store auxiliary fold requires the verified native CUDA tree, not another shuffle experiment"
#endif
#endif
#ifdef GCVO_GPU_FLOAT_DIRECT_AUX_SHUFFLE_20261006
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || \
    !defined(GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006) || \
    defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006)
#error "direct auxiliary shuffle requires the separate verified two-sided pose-guard backend"
#endif
#endif
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
#if !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) || !defined(GCVO_GPU_DUAL_STREAM) || \
    !defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH)
#error "pose-prepared guard requires the independent two-sided packed dual backend"
#endif
#include "detail/float_pose_guard_ticket_20261006.hpp"
#endif
#if defined(GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006) && !defined(GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006)
#error "float rank fold requires the independently typed original-force proposal backend"
#endif
#ifdef GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006
#if !defined(GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006) || !defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) || \
    defined(GCVO_GPU_ORDERED_FINAL_REDUCTION) || defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH)
#error "packed rank-fold guard requires the original grouped dual packed download offsets"
#endif
#endif
#if defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006) && \
    (!defined(GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006) || !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004))
#error "rank-fold warp join requires the separately typed packed-guard fused backend"
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
#if !defined(GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006) || \
    !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || defined(GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006)
#error "reverse proposal block fold requires original packed-guard rank fold, not the rejected join"
#endif
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
#if defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006) && !defined(GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006)
#error "two-sided auxiliary block fold requires the independently verified reverse block backend"
#endif
#if defined(GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006) && !defined(GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006)
#error "forward block audit is a dedicated two-sided test backend only"
#endif
#if !defined(GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006) || !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    defined(GCVO_GPU_FIXED_ROTATION_PRECISION_20261006) || defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006) || \
    defined(GCVO_GPU_NATIVE_SCORE_ONLY_20261005) || defined(GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004) || \
    defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL)
#error "float proposal requires original retained dense full Gaussian backend, not another experiment"
#endif
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
#if !defined(GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006) || !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006) || defined(GCVO_GPU_NATIVE_SCORE_ONLY_20261005)
#error "fixed-rotation primitive requires original retained/full dense backend only"
#endif
#include "detail/gpu_fixed_rotation_precision_20261006.cuh"
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
#if !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || \
    !defined(GCVO_GPU_CERTIFIED_REUSE) || !defined(GCVO_GPU_DUAL_STREAM) || \
    !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || !defined(GCVO_GPU_HEAP_KNN) || \
    defined(GCVO_GPU_NATIVE_SCORE_ONLY_20261005) || defined(GCVO_GPU_ANCHORED_AFFINE_20261006) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || \
    defined(GCVO_GPU_SEARCH_SEED_BOUND) || defined(GCVO_GPU_BRUTE_SMALL) || defined(GCVO_GPU_SORT_SMALL_K)
#error "support-safe radius requires the ordinary native dense body/full heap path"
#endif
#include "detail/support_safe_radius_math_20261006.hpp"
#endif
#if defined(GCVO_GPU_SUPPORT_SAFE_STATUS_TEST_20261006) && !defined(GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006)
#error "support-safe status injection requires its dedicated test backend"
#endif
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
#if !defined(GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006) || defined(GCVO_GPU_COARSE_EVENT_RESPONSE_20261005)
#error "affine support events require owned table/response, not the old full response capture"
#endif
#include "detail/gpu_affine_support_events_20261006.cuh"
#endif
#if defined(GCVO_GPU_AFFINE_SUPPORT_STATUS_TEST_20261006) && !defined(GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006)
#error "affine support status injection is a dedicated event test backend only"
#endif
#if defined(GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006) && \
    (!defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006) || !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004))
#error "owned table reuse requires the original full request key and table ownership"
#endif
#if defined(GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006) && !defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006)
#error "owned component response requires the verified original component table"
#endif
#if defined(GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006) && !defined(GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006)
#error "finite active response requires the original owned complete component response"
#endif
#if defined(GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006) && !defined(GCVO_GPU_ANCHORED_AFFINE_20261006)
#error "owned affine component table requires verified anchored affine interface"
#endif
#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
#if !defined(GCVO_GPU_DUAL_STREAM) || !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || \
    !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
    !defined(GCVO_GPU_CERTIFIED_REUSE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH)
#error "affine capture requires ordinary resident dense/hybrid original body requests"
#endif
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
#if !defined(GCVO_GPU_DUAL_STREAM) || !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || \
    !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || \
    defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
    defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
    defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004) || \
    defined(GCVO_GPU_SKIP_IDENTICAL_POSE_20261004)
#error "coarse event response requires the ordinary resident dense/hybrid body contexts"
#endif
#include "detail/coarse_event_resident_20261005.cuh"
#endif
#if defined(GCVO_GPU_COARSE_EVENT_TEST_STATUS_20261005) && !defined(GCVO_GPU_COARSE_EVENT_RESPONSE_20261005)
#error "event device-status injection is a test-only resident event build"
#endif
#if defined(GCVO_GPU_EVENT_RANK_RESPONSE_20261005) && !defined(GCVO_GPU_COARSE_EVENT_RESPONSE_20261005)
#error "rank response is an exact-algebra replacement of the resident event response only"
#endif
#if defined(GCVO_GPU_EVENT_WARP_RESPONSE_20261005) && !defined(GCVO_GPU_EVENT_RANK_RESPONSE_20261005)
#error "component-parallel response requires independently checked complete rank geometry"
#endif
#if defined(GCVO_GPU_EVENT_EXACT_SUPPORT_REUSE_20261005) && \
    (!defined(GCVO_GPU_COARSE_EVENT_RESPONSE_20261005) || !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004))
#error "event support reuse requires the validated original identical request key"
#endif
#if defined(GCVO_GPU_COARSE_NATIVE_K8_20261005) && \
    (!defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || \
     !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_FINE_RANK4_20261005) || \
     defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || \
     defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || \
     defined(GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004) || \
     defined(GCVO_GPU_FUSED_GAUSSIAN_20261004))
#error "native K8 specialization covers only the original coarse moment evaluator"
#endif
#if defined(GCVO_GPU_FINE_RANK4_20261005) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
     defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
     defined(GCVO_GPU_POINT_COV_SOA_20261004) || defined(GCVO_GPU_BODY_QUERY_VALIDATE) || \
     defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004))
#error "fine rank4 covers the accepted native/full-payload fused body route only"
#endif
#if defined(GCVO_GPU_FINE_SERIAL4_20261005) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || defined(GCVO_GPU_FINE_RANK4_20261005) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
     defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
     defined(GCVO_GPU_FUSED_GAUSSIAN_20261004) || defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) || \
     defined(GCVO_GPU_COARSE_NATIVE_K8_20261005) || defined(GCVO_GPU_FINE_QUERY_VALIDATE))
#error "serial K4 specialization covers only the original full native fused body evaluator"
#endif
#ifdef GCVO_GPU_FINE_SERIAL4_20261005
#include "detail/fine_serial4_policy_20261005.hpp"
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
#if !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
    !defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005) || !defined(GCVO_GPU_MASS_BLOCK_REDUCTION) || \
    !defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || \
    !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
    defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || \
    defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_FIELD_SCATTER) || \
    defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
    defined(GCVO_GPU_FINE_RANK4_20261005) || defined(GCVO_GPU_FINE_SERIAL4_20261005) || \
    defined(GCVO_GPU_FUSED_GAUSSIAN_20261004) || defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) || \
    defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || \
    defined(GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004) || defined(GCVO_GPU_BODY_QUERY_VALIDATE) || \
    defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004) || defined(GCVO_GPU_ORDERED_FINAL_REDUCTION)
#error "native score request currently covers only original fused serial grouped dense/hybrid kernels"
#endif
#endif
#if defined(GCVO_GPU_EXPANDED_COARSE_CACHE_20261005) && \
    (!defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || \
     !defined(GCVO_GPU_EXPANDED_CACHE) || !defined(GCVO_GPU_REFRESH_TAIL_FUSED) || \
     !defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_WARM_WARP_MERGE) || \
     defined(GCVO_GPU_QUEUED_REFRESH_20261004) || defined(GCVO_GPU_EXPANDED_WARP_REFRESH))
#error "K8/K12 expanded cache covers the accepted coarse ordered refresh path only"
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
#if !defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_CERTIFIED_REUSE) || \
    !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
    defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || defined(GCVO_GPU_POINT_COV_SOA_20261004) || \
    defined(GCVO_GPU_BODY_QUERY_VALIDATE) || defined(GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005)
#error "coarse aggregation requires the accepted fused body evaluator, without experimental component/query layouts"
#endif
#endif
#if defined(GCVO_GPU_REGISTER_WARM_MERGE_20261005) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_WARM_WARP_MERGE) || \
     !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     defined(GCVO_GPU_BATCHED_LEAF_WARM_20261005) || defined(GCVO_GPU_COLD_WINDOW_SEED_20261005) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004))
#error "register merge covers only the accepted native ordered warm evaluator"
#endif
#if defined(GCVO_GPU_WARM_BOUND_AUDIT_20261005) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_WARM_WARP_MERGE) || \
     defined(GCVO_GPU_BATCHED_LEAF_WARM_20261005) || defined(GCVO_GPU_COLD_WINDOW_SEED_20261005))
#error "warm bound audit observes the original ordered warm search only"
#endif
#if defined(GCVO_GPU_BATCHED_LEAF_WARM_20261005) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_REFRESH_TAIL_FUSED) || \
     !defined(GCVO_GPU_SEEDED_BALL_REFRESH) || defined(GCVO_GPU_COLD_WINDOW_SEED_20261005) || \
     defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || defined(GCVO_GPU_SUBGROUP_COLD_20261004) || \
     defined(GCVO_GPU_BOUNDED_GRID_20261004) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || \
     defined(GCVO_GPU_QUEUED_REFRESH_20261004) || defined(GCVO_GPU_SHALLOW_STACK_20261004) || \
     defined(GCVO_GPU_EARLY_BOX_20261004) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "batched leaves cover the certified original coarse ordered warm route only"
#endif
#if defined(GCVO_GPU_COLD_WINDOW_SEED_20261005) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_REFRESH_TAIL_FUSED) || \
     !defined(GCVO_GPU_SEEDED_BALL_REFRESH) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
     defined(GCVO_GPU_SUBGROUP_COLD_20261004) || defined(GCVO_GPU_BOUNDED_GRID_20261004) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_QUEUED_REFRESH_20261004) || \
     defined(GCVO_GPU_COMPACT_NATIVE_HEAP_20261004) || defined(GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004) || \
     defined(GCVO_GPU_SHALLOW_STACK_20261004) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "cold-window bootstrap covers the original native cold/ordered warm route only"
#endif
#if defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
     !defined(GCVO_GPU_LAZY_WORLD_POSE_20261004) || \
     defined(GCVO_GPU_ORDERED_FINAL_REDUCTION) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004))
#error "requested final fold requires the plain dense fused evaluator and original public grouping"
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
// Migrate the existing exact graph route to the accepted dense serial/fused
// evaluator. Only temperature becomes a fresh device input: all support and
// other kernel arguments remain in the graph key. No approximate system reuse.
#if !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
    !defined(GCVO_GPU_LAZY_WORLD_POSE_20261004) || \
    defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004) || \
    defined(GCVO_GPU_POINT_COV_SOA_20261004) || \
    defined(GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004) || \
    defined(GCVO_GPU_QUEUED_REFRESH_20261004) || \
    defined(GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004)
#error "temperature graphs cover only the accepted plain dense fused evaluator"
#endif
#define GCVO_GPU_SOLVER_CUDA_GRAPH 1
#endif
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
#if !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
    defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004) || \
    defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004) || \
    defined(GCVO_GPU_PREPARED_INTEGER_PRECISION_20261004) || \
    defined(GCVO_GPU_INTEGER_COFACTOR_FMA_20261004) || \
    defined(GCVO_GPU_EXACT_SYMMETRIC_INVERSE_20261004) || \
    defined(GCVO_GPU_HARDWARE_SEED_INVERSE_20261004)
#error "input-domain certificate requires the original inverse and serial fused body route"
#endif
#endif
#ifdef GCVO_GPU_NATIVE_TABLE_EXP_20261004
// Previously positive FP64 scalar prototype, now an isolated dense migration.
// Do not substitute the separately rejected mixed-tail polynomial.
#include "detail/gpu_table_exp.cuh"
#endif
#if defined(GCVO_GPU_POINT_COV_SOA_20261004) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_LAZY_WORLD_POSE_20261004) || \
     defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) || \
     defined(GCVO_GPU_HOIST_QUERY_BODY_20261004))
#error "point/covariance layout covers only the native fused serial body route"
#endif
#if defined(GCVO_GPU_SHARED_COLD_DISTANCE_20261004) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_REFRESH_TAIL_FUSED) || \
     !defined(GCVO_GPU_FUSED_COLD_QUERY_THREADS) || GCVO_GPU_FUSED_COLD_QUERY_THREADS!=32 || \
     defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA) || \
     defined(GCVO_GPU_SUBGROUP_COLD_20261004) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
     defined(GCVO_GPU_BOUNDED_GRID_20261004))
#error "shared cold distances require the original one-warp ordered cold wrapper"
#endif
#if defined(GCVO_GPU_QUEUED_REFRESH_20261004) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_EXPANDED_CACHE) || \
     defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_BOUNDED_GRID_20261004) || \
     defined(GCVO_GPU_SUBGROUP_COLD_20261004) || defined(GCVO_GPU_SHALLOW_STACK_20261004) || \
     defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004) || \
     defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE))
#error "fused failed-row queue covers the original ordered full-certificate refresh only"
#endif
#if defined(GCVO_GPU_COMPACT_SYSTEM_SOA_20261004) && !defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004)
#error "field-major query payload requires the compact-system API lifecycle"
#endif
#if defined(GCVO_GPU_UNIQUE_SYSTEM_REDUCE_20261004) && !defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004)
#error "unique Hessian reduction requires the explicitly mirrored body payload"
#endif
#if defined(GCVO_GPU_DENSE_COMPONENT_SOA_20261004) && !defined(GCVO_GPU_BODY_COMPONENT_SOA)
#error "dense component scheduling requires the existing audited SoA evaluator"
#endif
#if defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM) || \
     defined(GCVO_GPU_BODY_QUERY_VALIDATE) || defined(GCVO_GPU_ENERGY_TRIAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
     defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_PAIR_PIPELINE) || \
     defined(GCVO_GPU_BODY_FIELD_SCATTER) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
     defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "compact internal systems currently cover the plain serial body dual evaluator"
#endif
#if defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM) || \
     !defined(GCVO_GPU_MASS_BLOCK_REDUCTION) || !defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) || \
     !defined(GCVO_GPU_SYMMETRIC_HESSIAN) || \
     defined(GCVO_GPU_BODY_QUERY_VALIDATE) || defined(GCVO_GPU_ENERGY_TRIAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
     defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_PAIR_PIPELINE) || \
     defined(GCVO_GPU_BODY_FIELD_SCATTER) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
     defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
     (defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)) || \
     defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) || defined(GCVO_GPU_HOIST_QUERY_BODY_20261004) || \
     defined(GCVO_GPU_ROUNDED_WORK_STATS) || defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS))
#error "register block folding covers only the native serial body dual route"
#endif
#if defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) && \
    (!defined(GCVO_GPU_DUAL_STREAM) || defined(GCVO_GPU_ENERGY_TRIAL) || \
     defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || \
     defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
     (defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)))
#error "identical-system cache requires the plain full dual evaluator"
#endif
#if defined(GCVO_GPU_SKIP_IDENTICAL_POSE_20261004) && !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004)
#error "pose preparation reuse requires the audited single-result cache lifecycle"
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) && \
    (!defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004) || \
     !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004))
#error "totals-only payload omission requires the plain requested-total register fold"
#endif
#if defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004) || \
     defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004) || \
     defined(GCVO_GPU_ORDERED_FINAL_REDUCTION) || \
     defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004))
#error "grouped-only omission requires the original grouped native register fold"
#endif
#if defined(GCVO_GPU_BODY_NOALIAS_20261004) && !defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004)
#error "body no-alias experiment is limited to the audited totals-only native route"
#endif
#if defined(GCVO_GPU_FUSED_GAUSSIAN_20261004) && \
    (!defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || \
     !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || defined(GCVO_GPU_FINE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION))
#error "fused Gaussian specialization requires the original complete native force-reuse fold"
#endif
#if defined(GCVO_GPU_UNIQUE_FINAL_FOLD_20261004) && !defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004)
#error "unique final totals require native mirrored body blocks"
#endif
#if defined(GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004) && !defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004)
#error "small CPU totals require the audited native totals-only route"
#endif
#if defined(GCVO_GPU_TEMPERATURE_COMPONENT_AUDIT_20261004) && !defined(GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004)
#error "temperature component audit needs the existing bitwise request audit"
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
#include <set>
#if defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
#error "identical-request audit currently covers plain full-system requests only"
#endif
#endif
// POSTERIOR_SERIAL_GUARD_BEGIN
#if defined(GCVO_GPU_SERIAL_LARGE_POSTERIOR) && \
    (!defined(GCVO_GPU_DUAL_STREAM) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS))
#error "Large posterior event scheduling requires the plain dual-stream evaluator"
#endif
// POSTERIOR_SERIAL_GUARD_END
// FIELD_SCATTER_TOP_BEGIN
#ifdef GCVO_GPU_BODY_FIELD_SCATTER
#include "detail/gpu_field_reduce_scatter.cuh"
#endif
// FIELD_SCATTER_TOP_END
// HALF_SCATTER_TOP_BEGIN
#ifdef GCVO_GPU_BODY_HALF_SCATTER
#include "detail/gpu_half_field_scatter.cuh"
#endif
// HALF_SCATTER_TOP_END
// ROUNDED_WORK_INCLUDE_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
#include "detail/gpu_rounded_work_observer.cuh"
#endif
// ROUNDED_WORK_INCLUDE_END
#if defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED) || defined(GCVO_GPU_WARM_WARP_CAPPED) || defined(GCVO_GPU_WARM_WARP_CAPACITIES) || defined(GCVO_GPU_WARM_WARP_MERGE)
namespace fpn_gpu {
#include "detail/gpu_warm_warp_topk.cuh"
#include "detail/gpu_warm_warp_native_replay.cuh"
#ifdef GCVO_GPU_WARM_WARP_CAPACITIES
#include "detail/gpu_warm_warp_capacities.cuh"
#endif
#ifdef GCVO_GPU_WARM_WARP_MERGE
#include "detail/gpu_warm_warp_merge.cuh"
#ifdef GCVO_GPU_KD_ORDERED_POINTS
#include "detail/gpu_ordered_native_points.cuh"
#include "detail/gpu_ordered_warm_merge.cuh"
#endif
#endif
#ifdef GCVO_GPU_WARM_WARP_MASKED
#include "detail/gpu_warm_warp_masked.cuh"
#endif
#ifdef GCVO_GPU_WARM_WARP_CAPPED
#include "detail/gpu_warm_warp_capped.cuh"
#endif
}
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
#include "detail/gpu_trial_energy_gate.cuh"
#endif
#ifdef GCVO_GPU_PARALLEL_TRIAL_GATE
#include <cfenv>
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE
#include "detail/gpu_expanded_neighbor_cache.cuh"
#endif
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
#if !defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_EXPANDED_CACHE) || \
    !defined(GCVO_GPU_FULL_POSITIVE_SORT) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || \
    defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH)
#error "spatial partner observer requires the original full ordered cache route"
#endif
#include "detail/gpu_neighbor_cache_audit_20261005.cuh"
#endif
#ifdef GCVO_GPU_FINALIZE_NATIVE_FUSED
#include "detail/gpu_finalize_native_fused.cuh"
#endif
#ifdef GCVO_GPU_REFRESH_TAIL_FUSED
#ifdef GCVO_GPU_COMPACT_NATIVE_HEAP_20261004
#if !defined(GCVO_GPU_KD_ORDERED_POINTS) || defined(GCVO_GPU_SHARED_COLD_DISTANCE_20261004) || \
    defined(GCVO_GPU_SUBGROUP_COLD_20261004) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
    defined(GCVO_GPU_BOUNDED_GRID_20261004) || defined(GCVO_GPU_PACKED_ORDERED_HEAP_20261004) || \
    defined(GCVO_GPU_FP32_DISTANCE_REJECT_20261004) || defined(GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004)
#error "compact payload covers the certified original ordered cold query only"
#endif
#endif
#ifdef GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004
#if !defined(GCVO_GPU_KD_ORDERED_POINTS) || defined(GCVO_GPU_SHARED_COLD_DISTANCE_20261004) || \
    defined(GCVO_GPU_SUBGROUP_COLD_20261004) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
    defined(GCVO_GPU_BOUNDED_GRID_20261004) || defined(GCVO_GPU_PACKED_ORDERED_HEAP_20261004) || \
    defined(GCVO_GPU_FP32_DISTANCE_REJECT_20261004)
#error "packed interval sieve covers the original ordered cold native refresh only"
#endif
#endif
#include "detail/gpu_refresh_tail_fused.cuh"
#ifdef GCVO_GPU_KD_ORDERED_POINTS
#include "detail/gpu_ordered_refresh.cuh"
#ifdef GCVO_GPU_BATCHED_LEAF_WARM_20261005
#include "detail/gpu_batched_leaf_warm_20261005.cuh"
#endif
#ifdef GCVO_GPU_COLD_WINDOW_SEED_20261005
#include "detail/gpu_cold_window_seed_20261005.cuh"
#endif
#ifdef GCVO_GPU_SUBGROUP_COLD_20261004
#include "detail/gpu_subgroup_cold_20261004.cuh"
#endif
#ifdef GCVO_GPU_BOUNDED_GRID_20261004
#include "detail/gpu_grid_refresh_20261004.cuh"
#endif
#ifdef GCVO_GPU_KD_QUERY_REFRESH_20261004
#include "detail/gpu_kd_query_refresh_20261004.cuh"
#endif
#endif
#endif
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
#include "detail/gpu_prepared_seed_refresh.cuh"
#endif
#ifdef GCVO_GPU_SEEDED_BALL_REFRESH
#include "detail/gpu_seeded_ball_refresh.cuh"
#endif
#ifdef GCVO_GPU_TREE_SEEDED_BALL_REFRESH
#include "detail/gpu_tree_seeded_ball.cuh"
#endif
#ifdef GCVO_GPU_TREE_BALL_WARP_REFRESH
#include "detail/gpu_tree_ball_warp.cuh"
#endif
#ifdef GCVO_GPU_BODY_FUSED_NORMAL_FOLD
#include "detail/gpu_body_normal_fold.cuh"
#endif
#ifdef GCVO_GPU_WEIGHTED_REVERSE_NORMAL
#include "detail/gpu_weighted_reverse_normal.cuh"
#endif
#ifdef GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS
#include "detail/gpu_bidirectional_base_work.cuh"
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
#include "detail/gpu_reciprocal_component_map.cuh"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#ifdef GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST
#include <cstdlib>
#endif
#if defined(GCVO_GPU_GRID_STATS) || defined(GCVO_GPU_BODY_QUERY_VALIDATE) || \
    defined(GCVO_GPU_EXPANDED_CACHE_STATS) || defined(GCVO_GPU_SEEDED_REFRESH_STATS) || \
    defined(GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS) || defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS) || defined(GCVO_GPU_KD_ORDERED_POINTS)
#include <iomanip>
#include <iostream>
#endif
#include <limits>
#include <stdexcept>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#if defined(GCVO_GPU_LAZY_WORLD_POSE_20261004) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM))
#error "lazy world pose requires the exact body-frame dual evaluator"
#endif

#if defined(GCVO_GPU_SUBGROUP_COLD_20261004) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
     defined(GCVO_GPU_BOUNDED_GRID_20261004) || defined(GCVO_GPU_PREPARED_SEED_REFRESH))
#error "cooperative cold heap requires the unchanged ordered warm-refresh backend"
#endif

#if defined(GCVO_GPU_KD_ORDERED_POINTS) && \
    (!defined(GCVO_GPU_FULL_POSITIVE_SORT) || !defined(GCVO_GPU_REFRESH_TAIL_FUSED) || \
     !defined(GCVO_GPU_WARM_WARP_MERGE) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || \
     (defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)))
#error "KD-order layout requires the frozen full-positive fused refresh path"
#endif

#if defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || !defined(GCVO_GPU_DUAL_STREAM))
#error "KD query scheduling requires ordered fused refresh and dual streams"
#endif

#if defined(GCVO_GPU_BOUNDED_GRID_20261004) && \
    (!defined(GCVO_GPU_KD_ORDERED_POINTS) || defined(GCVO_GPU_KD_QUERY_REFRESH_20261004) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH))
#error "bounded grid requires the unchanged ordered refresh/replay backend"
#endif

#if defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN) && \
    !defined(GCVO_GPU_SYMMETRIC_HESSIAN)
#error "local-block Hessian requires symmetric 21-entry accumulation"
#endif
#if defined(GCVO_GPU_BODY_QUERY_MOMENTS) && \
    (defined(GCVO_GPU_COARSE_COMPONENT_TILE) || \
     defined(GCVO_GPU_POSTERIOR_CURVATURE) || \
     defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
     defined(GCVO_GPU_ENERGY_TRIAL))
#error "body query moments preserve the frozen component normal model only"
#endif
#if defined(GCVO_GPU_BODY_QUERY_VALIDATE) && !defined(GCVO_GPU_BODY_QUERY_MOMENTS)
#error "body-system oracle requires body query moments"
#endif
#if defined(GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS) && \
    (!defined(GCVO_GPU_BODY_QUERY_VALIDATE) || !defined(GCVO_GPU_DUAL_STREAM) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "support-overlap work counts are diagnostic-only on synchronized dual-stream oracles"
#endif
#if defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS) && \
    (!defined(GCVO_GPU_BODY_QUERY_VALIDATE) || !defined(GCVO_GPU_DUAL_STREAM) || \
     defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
     defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_COMPONENT_WARP) || \
     defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "zero-weight counts are diagnostic-only on the original serial body oracle"
#endif
// ROUNDED_WORK_GUARD_BEGIN
#if defined(GCVO_GPU_ROUNDED_WORK_STATS) && \
    (!defined(GCVO_GPU_BODY_QUERY_VALIDATE) || !defined(GCVO_GPU_DUAL_STREAM) || \
     defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
     defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || \
     defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || \
     defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH) || \
     defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION))
#error "rounded-work counts require the original serial body oracle, without alternate dispatch"
#endif
// ROUNDED_WORK_GUARD_END
#if defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) && \
    (!defined(GCVO_GPU_CERTIFIED_VALIDATE) || !defined(GCVO_GPU_BODY_QUERY_VALIDATE) || \
     !defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || !defined(GCVO_GPU_EXPANDED_CACHE_STATS) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE) || \
     defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "interval proof statistics are observation-only on the original full-sort world oracle"
#endif
#if defined(GCVO_GPU_INTERVAL_CACHE_PREFIX) && \
    (!defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || !defined(GCVO_GPU_EXPANDED_CACHE) || \
     defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || \
     defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE) || defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "interval prefix preserves only the original full-order certificate and native fallback"
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) && \
    (!defined(GCVO_GPU_CERTIFIED_VALIDATE) || !defined(GCVO_GPU_BODY_QUERY_VALIDATE) || \
     !defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || !defined(GCVO_GPU_EXPANDED_CACHE_STATS) || \
     defined(GCVO_GPU_INTERVAL_CACHE_PREFIX) || defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) || \
     defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE) || \
     defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "prefix stability observation requires the original full-sort native/world oracle"
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_CACHE) && \
    (!defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || !defined(GCVO_GPU_EXPANDED_CACHE) || \
     defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_INTERVAL_CACHE_PREFIX) || \
     defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || \
     defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE) || defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "stable prefix requires the unchanged original full-sort fallback and outside certificate"
#endif
#if defined(GCVO_GPU_PREFIX_SQUARED_CERTIFICATE) && !defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
#error "squared certificate is an execution-only variant of the exact stable prefix"
#endif
#if defined(GCVO_GPU_PREFIX_SINGLEPASS) && \
    (!defined(GCVO_GPU_PREFIX_STABILITY_CACHE) || !defined(GCVO_GPU_PREFIX_SQUARED_CERTIFICATE))
#error "single-pass prefix preserves the squared witness and original full fallback"
#endif
#if defined(GCVO_GPU_PREFIX_POSITIVE_SORT) && !defined(GCVO_GPU_PREFIX_SINGLEPASS)
#error "positive-bit comparisons only specialize the single-pass exact-order target"
#endif
#if defined(GCVO_GPU_FULL_POSITIVE_SORT) && \
    (!defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || !defined(GCVO_GPU_EXPANDED_CACHE) || \
     defined(GCVO_GPU_PREFIX_STABILITY_CACHE) || defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || \
     defined(GCVO_GPU_INTERVAL_CACHE_PREFIX) || defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) || \
     defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE) || \
     (defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)))
#error "full positive sort preserves the original complete-sort execution without prefix metadata"
#endif
#if defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
     defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_COMPONENT_WARP) || \
     defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD))
#error "weighted reverse normals apply only to original rank-serial body moments"
#endif
#if defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) && !defined(GCVO_GPU_BODY_QUERY_MOMENTS)
#error "precision-residual reuse requires the body-moment evaluator"
#endif
#if defined(GCVO_GPU_FINE_PRECISION_RESIDUAL) && !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL)
#error "fine-only force reuse requires precision-residual reuse"
#endif
#if defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) && !defined(GCVO_GPU_EXPANDED_CACHE)
#error "adaptive candidate sorting requires the certified enlarged cache"
#endif
#if defined(GCVO_GPU_LANE0_GAP_CERTIFICATE) && !defined(GCVO_GPU_EXPANDED_CACHE)
#error "warp-scalar gap evaluation requires the certified enlarged cache"
#endif
#if defined(GCVO_GPU_FINE_INSERTION_CACHE_SORT) && \
    (!defined(GCVO_GPU_EXPANDED_FINE_CACHE) || !defined(GCVO_GPU_ADAPTIVE_CACHE_SORT))
#error "fine insertion reuse requires certified fine and adaptive enlarged caches"
#endif
#if defined(GCVO_GPU_HOIST_TEMPERATURE) && !defined(GCVO_GPU_BODY_QUERY_MOMENTS)
#error "temperature reciprocal hoisting requires the body-moment evaluator"
#endif
#if defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL))
#error "Gaussian specialization requires the unchanged body normal model and force reuse"
#endif
#if defined(GCVO_GPU_BODY_COMPONENT_WARP) && !defined(GCVO_GPU_BODY_QUERY_MOMENTS)
#error "parallel body components require the body-moment evaluator"
#endif
// PAIR_PIPELINE_GUARD_BEGIN
#if defined(GCVO_GPU_BODY_PAIR_PIPELINE) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_FINE_PRECISION_RESIDUAL) || \
     !defined(GCVO_GPU_HOIST_TEMPERATURE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
     defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
     defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_COMPONENT_WARP) || \
     defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || \
     defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS))
#error "pair pipeline preserves the standalone native body evaluator only"
#endif
// PAIR_PIPELINE_GUARD_END
// FIELD_SCATTER_GUARD_BEGIN
#if defined(GCVO_GPU_BODY_FIELD_SCATTER) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     !defined(GCVO_GPU_HOIST_TEMPERATURE) || defined(GCVO_GPU_FINE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
     defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_COMPONENT_WARP) || \
     defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || \
     defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || \
     defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_ZERO_WEIGHT_WORK_STATS) || \
     defined(GCVO_GPU_ROUNDED_WORK_STATS) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "field scatter requires the standalone original component/normal model"
#endif
// FIELD_SCATTER_GUARD_END
// HALF_SCATTER_GUARD_BEGIN
#if defined(GCVO_GPU_BODY_HALF_SCATTER) && \
    (!defined(GCVO_GPU_BODY_FIELD_SCATTER) || !defined(GCVO_GPU_BODY_FIELD_SCATTER_REVERSE_ONLY))
#error "half scatter specializes only the existing reverse-only K16 evaluator"
#endif
// HALF_SCATTER_GUARD_END
#if defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     !defined(GCVO_GPU_HOIST_TEMPERATURE) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
     defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_BODY_COMPONENT_WARP))
#error "native-rank tile requires the original coarse body evaluator, not another posterior backend"
#endif
#if defined(GCVO_GPU_NATIVE_RANK_PARALLEL_SCHEDULE) && !defined(GCVO_GPU_BODY_NATIVE_RANK_TILE)
#error "parallel prefix schedule requires the unchanged native-rank normal fold"
#endif
#if defined(GCVO_GPU_NATIVE_RANK_COMPACT_TILE) && !defined(GCVO_GPU_NATIVE_RANK_PARALLEL_SCHEDULE)
#error "direction-specific compact tile is a separate exact prefix-schedule candidate"
#endif
#if defined(GCVO_GPU_NATIVE_RANK_TENSOR_FIELDS) && \
    (!defined(GCVO_GPU_NATIVE_RANK_PARALLEL_SCHEDULE) || defined(GCVO_GPU_NATIVE_RANK_COMPACT_TILE))
#error "structured reverse normals require plain prefix schedule, not the slim-layout candidate"
#endif
#if defined(GCVO_GPU_NATIVE_RANK_REGISTERS) && \
    (!defined(GCVO_GPU_NATIVE_RANK_PARALLEL_SCHEDULE) || \
     !defined(GCVO_GPU_NATIVE_RANK_GROUP_WIDTH) || GCVO_GPU_NATIVE_RANK_GROUP_WIDTH != 8 || \
     defined(GCVO_GPU_NATIVE_RANK_TENSOR_FIELDS) || defined(GCVO_GPU_NATIVE_RANK_COMPACT_TILE))
#error "register transpose is a separate width8 expanded-normal prefix candidate"
#endif
#if defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) && !defined(GCVO_GPU_BODY_QUERY_MOMENTS)
#error "streamed body normals require the unchanged body-moment evaluator"
#endif
#if defined(GCVO_GPU_BODY_COMPONENT_CACHE) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM) || \
     !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || defined(GCVO_GPU_BODY_COMPONENT_WARP))
#error "component table requires dual-stream body moments and precision-residual reuse"
#endif
#if defined(GCVO_GPU_BODY_COMPONENT_CACHE_DISPATCH) && !defined(GCVO_GPU_BODY_COMPONENT_CACHE)
#error "component-table work dispatch requires the component table backend"
#endif
#if defined(GCVO_GPU_RECIPROCAL_COMPONENTS) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM) || \
     !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "reciprocal components require independent dual-stream body/force backend"
#endif
#if defined(GCVO_GPU_RECIPROCAL_COMPONENT_MAP) && !defined(GCVO_GPU_RECIPROCAL_COMPONENTS)
#error "parallel reciprocal map requires shared component evaluation"
#endif
#if defined(GCVO_GPU_BODY_COMPONENT_SOA) && \
    (!defined(GCVO_GPU_BODY_QUERY_MOMENTS) || !defined(GCVO_GPU_DUAL_STREAM) || \
     !defined(GCVO_GPU_REUSE_PRECISION_RESIDUAL) || \
     defined(GCVO_GPU_BODY_COMPONENT_CACHE) || defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "independent SoA components require original dual-stream body/force model"
#endif
#if defined(GCVO_GPU_CACHED_TRIAL_NORMALS) && \
    (!defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_ENERGY_TRIAL) || \
     defined(GCVO_GPU_FIXED_SUPPORT_INNER))
#error "cached trial normals require independent SoA components, not legacy energy/inner trials"
#endif
#if defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) && \
    (!defined(GCVO_GPU_BODY_COMPONENT_SOA) || !defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) || \
     !defined(GCVO_GPU_MASS_BLOCK_REDUCTION) || defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || \
     defined(GCVO_GPU_ENERGY_TRIAL) || defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
     defined(GCVO_GPU_SOLVER_CUDA_GRAPH))
#error "device trial transaction requires independent SoA and packed original mass block reduction"
#endif
#if defined(GCVO_GPU_BODY_COMPONENT_CACHE_SMALL_ONLY) && !defined(GCVO_GPU_BODY_COMPONENT_CACHE_DISPATCH)
#error "small-query component tables require input-work dispatch"
#endif
#if defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) && !defined(GCVO_GPU_DUAL_STREAM)
#error "packed status download requires dual streams"
#endif
#if defined(GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST) && !defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD)
#error "failure injection is a test-only packed-download backend"
#endif
#if defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && \
    (!defined(GCVO_GPU_PACKED_SOLVER_DOWNLOAD) || !defined(GCVO_GPU_EXPANDED_FINE_CACHE) || \
     defined(GCVO_GPU_FIXED_SUPPORT_INNER) || defined(GCVO_GPU_ENERGY_TRIAL) || \
     defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN) || defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
     (defined(GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST) && \
      !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)))
#error "solver graphs require packed dual-stream, pose-buffer-only, expanded-cache evaluations"
#endif
#if defined(GCVO_GPU_EXPANDED_FINE_CACHE) && !defined(GCVO_GPU_EXPANDED_CACHE)
#error "fine candidate cache requires the certified enlarged cache"
#endif
#if defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || defined(GCVO_GPU_QUERY_SPATIAL_ORDER))
#error "compact refresh needs the enlarged cache and original per-query traversal"
#endif
#if defined(GCVO_GPU_SEEDED_BALL_REFRESH) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || defined(GCVO_GPU_EXPANDED_WARP_REFRESH))
#error "seeded ball refresh requires the original enlarged-cache traversal"
#endif
#if defined(GCVO_GPU_TREE_SEEDED_BALL_REFRESH) && !defined(GCVO_GPU_SEEDED_BALL_REFRESH)
#error "tree-seeded initial search requires the certified all-point ball scan"
#endif
#if defined(GCVO_GPU_WARM_LARGE_SEEDED_BALL) && \
    (!defined(GCVO_GPU_SEEDED_BALL_REFRESH) || defined(GCVO_GPU_TREE_SEEDED_BALL_REFRESH))
#error "large warm ball refresh requires the existing warm-only complete-point scan"
#endif
#if defined(GCVO_GPU_SKIP_EMPTY_PROMOTION_SYNC) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || !defined(GCVO_GPU_DUAL_STREAM))
#error "empty promotion bypass requires the already-finalized expanded dual-stream cache"
#endif
#if defined(GCVO_GPU_EXPANDED_CACHE) && \
    (!defined(GCVO_GPU_CERTIFIED_REUSE) || !defined(GCVO_GPU_HEAP_KNN) || \
     defined(GCVO_GPU_RADIUS_PRUNE) || defined(GCVO_GPU_SEARCH_SEED_BOUND) || \
     defined(GCVO_GPU_FINE_GRID_CERTIFICATE) || \
     (defined(GCVO_GPU_WARP_KNN) && !defined(GCVO_GPU_EXPANDED_WARP_REFRESH)) || \
     defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA) || \
     defined(GCVO_GPU_BRUTE_SMALL))
#error "expanded cache needs unpruned global heap search and its own certificate"
#endif
#if defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || defined(GCVO_GPU_EXPANDED_WARP_REFRESH) || \
     defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) || defined(GCVO_GPU_QUERY_SPATIAL_ORDER))
#error "cached refresh radius requires the original enlarged-cache heap traversal"
#endif
#if defined(GCVO_GPU_WARM_HEAP_REFRESH) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || !defined(GCVO_GPU_BOX_PRUNE) || \
     defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || defined(GCVO_GPU_EXPANDED_SEARCH_WORK_STATS) || \
     defined(GCVO_GPU_EXPANDED_WARP_REFRESH) || defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || defined(GCVO_GPU_SHARED_KNN) || \
     defined(GCVO_GPU_SHARED_KNN_SOA))
#error "warm heap refresh requires the original local-array boxed expanded search"
#endif
#if defined(GCVO_GPU_WARM_HEAP_ROLLED_LOOPS) && !defined(GCVO_GPU_WARM_HEAP_REFRESH)
#error "bounded-loop layout requires the same complete warm-heap algorithm"
#endif
#if defined(GCVO_GPU_WARM_HEAP_DISTANCE_INDEX) && \
    (!defined(GCVO_GPU_WARM_HEAP_REFRESH) || defined(GCVO_GPU_WARM_HEAP_ROLLED_LOOPS))
#error "exact distance index is a separate full-warm-heap execution candidate"
#endif
#if defined(GCVO_GPU_WARM_HEAP_DEFERRED_TIES) && \
    (!defined(GCVO_GPU_WARM_HEAP_REFRESH) || defined(GCVO_GPU_WARM_HEAP_ROLLED_LOOPS) || \
     defined(GCVO_GPU_WARM_HEAP_DISTANCE_INDEX))
#error "final-witness tie certificate is a separate full-warm-heap candidate"
#endif
#if defined(GCVO_GPU_WARM_HEAP_SEED_BITMAP) && \
    (!defined(GCVO_GPU_WARM_HEAP_REFRESH) || defined(GCVO_GPU_WARM_HEAP_ROLLED_LOOPS) || \
     defined(GCVO_GPU_WARM_HEAP_DISTANCE_INDEX) || defined(GCVO_GPU_WARM_HEAP_DEFERRED_TIES))
#error "direct seed-ID bitmap is a separate exact full-warm-heap candidate"
#endif
#if defined(GCVO_GPU_WARM_WARP_TOPK) && defined(GCVO_GPU_WARM_WARP_MASKED)
#error "cooperative and mask-aware launches are separate execution candidates"
#endif
#if defined(GCVO_GPU_WARM_WARP_CAPPED) && \
    (defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED))
#error "bounded cooperative launch is a separate execution candidate"
#endif
#if defined(GCVO_GPU_WARM_WARP_CAPACITIES) && \
    (defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED) || \
     defined(GCVO_GPU_WARM_WARP_CAPPED))
#error "all-capacity cooperative search is a separate execution candidate"
#endif
#if defined(GCVO_GPU_WARM_WARP_MERGE) && \
    (defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED) || \
     defined(GCVO_GPU_WARM_WARP_CAPPED) || defined(GCVO_GPU_WARM_WARP_CAPACITIES))
#error "exact sorted merge is a separate all-capacity execution candidate"
#endif
#if defined(GCVO_GPU_FINALIZE_NATIVE_FUSED) && \
    (!defined(GCVO_GPU_WARM_WARP_MERGE) || !defined(GCVO_GPU_HEAP_KNN) || \
     defined(GCVO_GPU_FINE_GRID_CERTIFICATE) || defined(GCVO_GPU_BRUTE_SMALL) || \
     defined(GCVO_GPU_WARP_KNN) || defined(GCVO_GPU_SORT_SMALL_K) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || \
     (defined(GCVO_GPU_SOLVER_CUDA_GRAPH) && !defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004)))
#error "fused finalization requires the original independent native heap tail"
#endif
#if defined(GCVO_GPU_REFRESH_TAIL_FUSED) && \
    (!defined(GCVO_GPU_FINALIZE_NATIVE_FUSED) || !defined(GCVO_GPU_WARM_WARP_MERGE))
#error "whole query refresh fusion requires the original merge and native-tail model"
#endif
#if (defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED) || \
     defined(GCVO_GPU_WARM_WARP_CAPPED) || defined(GCVO_GPU_WARM_WARP_CAPACITIES) || \
     defined(GCVO_GPU_WARM_WARP_MERGE)) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || !defined(GCVO_GPU_CERTIFIED_REUSE) || \
     !defined(GCVO_GPU_BOX_PRUNE) || defined(GCVO_GPU_WARM_HEAP_REFRESH) || \
     defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || defined(GCVO_GPU_SEARCH_SEED_BOUND) || \
     defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA) || \
     defined(GCVO_GPU_EXPANDED_SEARCH_WORK_STATS) || defined(GCVO_GPU_RADIUS_PRUNE) || \
     defined(GCVO_GPU_EXPANDED_WARP_REFRESH))
#error "cooperative warm top-K requires the original single-query replay flags"
#endif
#if defined(GCVO_GPU_EXPANDED_SEARCH_WORK_STATS) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || defined(GCVO_GPU_EXPANDED_WARP_REFRESH) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH))
#error "diagnostic search counters require the original expanded-cache heap traversal"
#endif
#if defined(GCVO_GPU_EXPANDED_WARP_REFRESH) && \
    (!defined(GCVO_GPU_EXPANDED_CACHE) || !defined(GCVO_GPU_WARP_KNN) || \
     !defined(GCVO_GPU_WARP_ONLY_COARSE) || !defined(GCVO_GPU_WARP_SHARED_KNN) || \
     defined(GCVO_GPU_QUERY_SPATIAL_ORDER) || defined(GCVO_GPU_COMPACT_EXPANDED_REFRESH))
#error "warp refresh requires an unpruned expanded cache and coarse shared warp traversal"
#endif
#if defined(GCVO_GPU_FINE_GRID_CERTIFICATE) && \
    !defined(GCVO_GPU_CERTIFIED_REUSE)
#error "fine-grid certificate requires a per-query exact-search mask"
#endif
#if defined(GCVO_GPU_COARSE_COMPONENT_TILE) && \
    (!defined(GCVO_GPU_SYMMETRIC_HESSIAN) || \
     defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN) || \
     defined(GCVO_GPU_POSTERIOR_CURVATURE) || \
     defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
     defined(GCVO_GPU_ENERGY_TRIAL))
#error "component tile implements the frozen symmetric component model only"
#endif
#if defined(GCVO_GPU_PREPARED_SEED_REFRESH) && \
    (!defined(GCVO_GPU_REFRESH_TAIL_FUSED) || !defined(GCVO_GPU_SEEDED_BALL_REFRESH) || \
     !defined(GCVO_GPU_ADAPTIVE_CACHE_SORT) || defined(GCVO_GPU_EXPANDED_REFRESH_BOUND) || \
     defined(GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE))
#error "prepared seed bridge requires the audited exact full-refresh/certificate path"
#endif

namespace fpn_gpu {
namespace {

void check(cudaError_t status, const char* operation) {
  if (status != cudaSuccess)
    throw std::runtime_error(std::string(operation) + ": " +
                             cudaGetErrorString(status));
}

template <typename T>
void allocate(T** pointer, std::size_t count, const char* operation) {
  check(cudaMalloc(pointer, count * sizeof(T)), operation);
}

#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
std::vector<std::uint32_t> spatial_query_order(
    const small_gicp::PointCloud& cloud) {
  std::array<double, 3> lower{
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity(),
      std::numeric_limits<double>::infinity()};
  std::array<double, 3> upper{
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity(),
      -std::numeric_limits<double>::infinity()};
  for (std::size_t index = 0; index < cloud.size(); ++index) {
    const auto& point = cloud.point(index);
    for (int axis = 0; axis < 3; ++axis) {
      if (!std::isfinite(point(axis)))
        throw std::invalid_argument("non-finite GPU query coordinate");
      lower[axis] = std::min(lower[axis], point(axis));
      upper[axis] = std::max(upper[axis], point(axis));
    }
  }
  std::vector<std::pair<std::uint32_t, std::uint32_t>> keyed(cloud.size());
  for (std::size_t index = 0; index < cloud.size(); ++index) {
    const auto& point = cloud.point(index);
    std::uint32_t quantized[3]{};
    for (int axis = 0; axis < 3; ++axis) {
      const double span = upper[axis] - lower[axis];
      if (span > 0.0)
        quantized[axis] = static_cast<std::uint32_t>(std::clamp(
            (point(axis) - lower[axis]) / span * 1023.0, 0.0, 1023.0));
    }
    std::uint32_t key = 0;
    for (int bit = 0; bit < 10; ++bit)
      for (int axis = 0; axis < 3; ++axis)
        key |= ((quantized[axis] >> bit) & 1u) << (3 * bit + axis);
    keyed[index] = {key, static_cast<std::uint32_t>(index)};
  }
  std::sort(keyed.begin(), keyed.end());
  std::vector<std::uint32_t> order(keyed.size());
  for (std::size_t index = 0; index < keyed.size(); ++index)
    order[index] = keyed[index].second;
  return order;
}
#endif

}  // namespace

#ifdef GCVO_GPU_CERTIFIED_REUSE
namespace {

// A K+1 gap at an earlier exact search certifies the identity of the new
// top K whenever the query displacement is less than half that gap. The
// stored base search remains unchanged across further certified steps.
__global__ void certify_cached_neighbors_kernel(
    const double4* old_queries, const double4* new_queries,
    const std::uint32_t* old_indices, const double* old_distances,
    const double4* points, int query_count, int neighbors,
    std::uint32_t* new_indices, double* new_distances,
    std::uint8_t* reuse_mask) {
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  if (query >= query_count) return;
  reuse_mask[query] = 0;
  const int k = neighbors - 1;
  const int base = query * neighbors;
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
  // The final slot is scratch only for a query that will run exact search.
  // The search kernel overwrites it with the true K+1 result before return.
  new_distances[base + k] = DBL_MAX;
#endif
  if (k <= 0 || old_indices[base + k] == kInvalidNode) return;
  const double old_k = sqrt(old_distances[base + k - 1]);
  const double old_next = sqrt(old_distances[base + k]);
  if (!isfinite(old_k) || !isfinite(old_next)) return;
  const double4 previous = old_queries[query];
  const double4 current = new_queries[query];
  const double dx = previous.x - current.x;
  const double dy = previous.y - current.y;
  const double dz = previous.z - current.z;
  const double dw = previous.w - current.w;
  const double displacement = sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
  // All previous K+1 points lie within this radius at the new query by the
  // triangle inequality. The small outward margin protects double rounding.
  // Pruning uses strict >, so exact-distance ties remain in the search.
  const double radius = old_next + displacement;
  const double padded_radius = radius + 1.0e-7 + 1.0e-12 * radius;
  new_distances[base + k] =
      nextafter(padded_radius * padded_radius, INFINITY);
#endif
  const double safety = 1.0e-8 + 1.0e-12 * (old_k + old_next);
  if (!(old_next - old_k > 2.0 * displacement + safety)) return;

  // Recompute every distance at this pose and restore the exact ordered
  // top-K. The rare new-distance tie falls back to the original KD search.
  for (int slot = 0; slot < k; ++slot) {
    new_indices[base + slot] = kInvalidNode;
    new_distances[base + slot] = DBL_MAX;
  }
  int filled = 0;
  for (int slot = 0; slot < k; ++slot) {
    const std::uint32_t point_index = old_indices[base + slot];
    if (point_index == kInvalidNode) return;
    const double4 point = points[point_index];
    const double px = point.x - current.x;
    const double py = point.y - current.y;
    const double pz = point.z - current.z;
    const double pw = point.w - current.w;
    const double distance = px * px + py * py + pz * pz + pw * pw;
    int location = filled;
    while (location > 0 && distance < new_distances[base + location - 1]) {
      new_distances[base + location] =
          new_distances[base + location - 1];
      new_indices[base + location] = new_indices[base + location - 1];
      --location;
    }
    new_distances[base + location] = distance;
    new_indices[base + location] = point_index;
    ++filled;
  }
  for (int slot = 1; slot < k; ++slot)
    if (new_distances[base + slot] == new_distances[base + slot - 1])
      return;
  new_indices[base + k] = kInvalidNode;
  new_distances[base + k] = DBL_MAX;
  reuse_mask[query] = 1;
}

__global__ void promote_full_searches_kernel(
    const double4* new_queries, const std::uint32_t* new_indices,
    const double* new_distances, const std::uint8_t* reuse_mask,
    int query_count, int neighbors, double4* old_queries,
    std::uint32_t* old_indices, double* old_distances) {
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  if (query >= query_count || reuse_mask[query]) return;
  old_queries[query] = new_queries[query];
  const int base = query * neighbors;
  for (int slot = 0; slot < neighbors; ++slot) {
    old_indices[base + slot] = new_indices[base + slot];
    old_distances[base + slot] = new_distances[base + slot];
  }
}

#ifdef GCVO_GPU_CERTIFIED_VALIDATE
__global__ void compare_cached_neighbors_kernel(
    const std::uint32_t* proposed_indices, const double* proposed_distances,
    const std::uint32_t* oracle_indices, const double* oracle_distances,
    int query_count, int neighbors, int* mismatch_count
#ifdef GCVO_GPU_EXPANDED_CACHE
    , bool include_next
#endif
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
    , bool exchangeable
#endif
    ) {
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  if (query >= query_count) return;
  const int base = query * neighbors;
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
  if (exchangeable && neighbors > 1 &&
      oracle_indices[base + neighbors - 2] != kInvalidNode) {
    const int k = neighbors - 1;
    for (int slot = 0; slot < k; ++slot) {
      int found = -1, matches = 0, inverse_matches = 0;
      for (int other = 0; other < k; ++other) {
        if (proposed_indices[base + slot] == oracle_indices[base + other]) {
          found = other;
          ++matches;
        }
        inverse_matches += oracle_indices[base + slot] == proposed_indices[base + other];
      }
      if (matches != 1 || inverse_matches != 1 ||
          fabs(proposed_distances[base + slot] - oracle_distances[base + found]) > 1e-11) {
        atomicAdd(mismatch_count, 1);
        return;
      }
    }
    if (proposed_indices[base + k] != oracle_indices[base + k] ||
        fabs(proposed_distances[base + k] - oracle_distances[base + k]) > 1e-11)
      atomicAdd(mismatch_count, 1);
    return;
  }
#endif
  for (int slot = 0; slot <
#ifdef GCVO_GPU_EXPANDED_CACHE
       (include_next ? neighbors : neighbors - 1);
#else
       neighbors - 1;
#endif
       ++slot) {
    if (proposed_indices[base + slot] != oracle_indices[base + slot] ||
        fabs(proposed_distances[base + slot] -
             oracle_distances[base + slot]) > 1.0e-11) {
      atomicAdd(mismatch_count, 1);
      return;
    }
  }
}
#endif

}  // namespace
#endif

struct ExactKnnTree::Impl {
  GpuNode* nodes = nullptr;
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
  const std::uint32_t* cache_partner_ids=nullptr;  // owned by paired context
  std::uint32_t* partner_proposed_ids=nullptr;
  double* partner_proposed_distances=nullptr;
  std::uint8_t* partner_proposed_mask=nullptr;
  unsigned long long* partner_statistics=nullptr;
#endif
#ifdef GCVO_GPU_COMPACT_NATIVE_HEAP_20261004
  bool compact_heap_certified = false;
#endif
#ifdef GCVO_GPU_COLD_WINDOW_SEED_20261005
  bool cold_window_input_certified = false;
#endif
#ifdef GCVO_GPU_BATCHED_LEAF_WARM_20261005
  bool batched_leaf_input_certified = false;
#endif
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  bool failure_zero_confirmed = false;
  std::uint64_t failure_resets = 0, failure_reset_skips = 0;
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
#error "confirmed status reuse must not change captured graph state"
#endif
#endif
#ifdef GCVO_GPU_SHALLOW_STACK_20261004
  bool shallow_stack_certified = false;
#endif
  GpuBoundingBox* boxes = nullptr;
  std::uint32_t* point_indices = nullptr;
#ifdef GCVO_GPU_KD_QUERY_REFRESH_20261004
  const std::uint32_t* refresh_query_order = nullptr;  // Owned by the paired V3 context.
#endif
  double4* points = nullptr;
#ifdef GCVO_GPU_BOUNDED_GRID_20261004
  bounded_grid_20261004::Cell* bounded_cells = nullptr;
  std::uint32_t* bounded_ids = nullptr;
  double4* bounded_points = nullptr;
  std::uint32_t bounded_table_mask = 0;
  double bounded_cell_size = 0.0;
#endif
#ifdef GCVO_GPU_KD_ORDERED_POINTS
  // Static copy in tree traversal order; public point IDs stay unchanged.
  double4* ordered_points = nullptr;
#ifdef GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004
  packed_distance_bounds_20261004::Point* ordered_distance_bounds = nullptr;
#endif
#endif
  double4* queries = nullptr;
  std::uint32_t* result_indices = nullptr;
  double* result_distances = nullptr;
  int* failure_count = nullptr;
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
  bool exchangeable_prefix = false;
#endif
#ifdef GCVO_GPU_FINE_GRID_CERTIFICATE
  GpuGridCell* grid_cells = nullptr;
  std::uint32_t* grid_indices = nullptr;
  std::uint32_t grid_table_mask = 0;
  double grid_cell_size = 0.5;
#ifdef GCVO_GPU_GRID_STATS
  int* grid_attempted_count = nullptr;
  int* grid_certified_count = nullptr;
#endif
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
  double4* cached_queries = nullptr;
  std::uint32_t* cached_indices = nullptr;
  double* cached_distances = nullptr;
  std::uint8_t* reuse_mask = nullptr;
  bool cache_ready = false;
#ifdef GCVO_GPU_EXPANDED_CACHE
  int expanded_stride = 0;
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
  std::uint32_t* queued_refresh_rows = nullptr;
  int queued_refresh_maximum_blocks = 1;
#endif
#ifdef GCVO_GPU_WARM_WARP_CAPPED
  int warm_cooperative_maximum_blocks = 1;
#endif
  std::uint32_t* expanded_indices = nullptr;
  double* expanded_distances = nullptr;
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
  std::uint32_t* prepared_seed_indices = nullptr;
  double* prepared_seed_distances = nullptr;
  std::uint8_t* prepared_seed_ready = nullptr;
#endif
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
  unsigned long long* expanded_search_work = nullptr;
#endif
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
  double* expanded_refresh_bounds = nullptr;
#endif
#ifdef GCVO_GPU_SEEDED_BALL_REFRESH
  std::uint8_t* refresh_skip_mask = nullptr;
  int seeded_point_count = 0;
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
  unsigned long long* seeded_statistics = nullptr;
#endif
#endif
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
  std::uint32_t* expanded_failed_queries = nullptr;
  unsigned int* expanded_failed_count = nullptr;
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
  unsigned long long* expanded_statistics = nullptr;
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
  unsigned long long* interval_statistics = nullptr;
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
  cached_prefix_stability::State* prefix_states = nullptr;
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
  unsigned long long* prefix_statistics = nullptr;
#endif
#endif
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
  std::uint32_t* oracle_indices = nullptr;
  double* oracle_distances = nullptr;
  int* mismatch_count = nullptr;
#endif
#endif
  std::size_t maximum_queries = 0;
  int maximum_neighbors = 0;
#ifdef GCVO_GPU_BRUTE_SMALL
  // Isolated small-cloud experiment: one synthetic leaf enumerates every
  // point exactly. The regular KD tree remains available for larger clouds.
  GpuNode* brute_root = nullptr;
  std::uint32_t* brute_indices = nullptr;
#endif
  std::vector<double4> host_queries;
  KnnBatch batch;

  void search_device(const std::vector<Eigen::Vector4d>& input,
                     int neighbors,
                     cudaEvent_t kernel_start = nullptr,
                     cudaEvent_t kernel_stop = nullptr,
                     double* upload_seconds = nullptr) {
    if (input.size() > maximum_queries || neighbors <= 0 ||
        neighbors > maximum_neighbors)
      throw std::invalid_argument("GPU query exceeds the stage buffer");
    if (input.empty()) return;
    for (std::size_t index = 0; index < input.size(); ++index) {
      const auto& query = input[index];
      host_queries[index] =
          make_double4(query.x(), query.y(), query.z(), query.w());
    }
    const auto upload_started = std::chrono::steady_clock::now();
    check(cudaMemcpy(queries, host_queries.data(),
                     input.size() * sizeof(double4),
                     cudaMemcpyHostToDevice), "GPU pose-query upload");
    if (upload_seconds)
      *upload_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - upload_started).count();
    search_prepared_device(queries, input.size(), neighbors,
                           kernel_start, kernel_stop);
  }

  void search_prepared_device(const double4* prepared_queries,
                              std::size_t query_count, int neighbors,
                              cudaEvent_t kernel_start = nullptr,
                              cudaEvent_t kernel_stop = nullptr,
                              cudaStream_t stream = nullptr,
                              double maximum_squared =
                                  std::numeric_limits<double>::infinity()
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
                              , const std::uint32_t* query_order = nullptr
#endif
                              ) {
    if (query_count > maximum_queries || neighbors <= 0 ||
        neighbors > maximum_neighbors || prepared_queries == nullptr)
      throw std::invalid_argument("invalid prepared GPU query batch");
    batch.query_count = query_count;
    batch.neighbors = neighbors;
    if (query_count == 0) return;
#ifdef GCVO_GPU_FINALIZE_NATIVE_FUSED
    bool expanded_tail_completed = false;
#endif
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
    // Only a synchronized host check can certify the preceding device value.
    // Any queued search immediately consumes that certificate, including an
    // exception before its result is checked. Failed/unchecked calls reset.
    if (!failure_zero_confirmed) {
      check(cudaMemsetAsync(failure_count, 0, sizeof(int), stream),
            "GPU traversal failure reset");
      ++failure_resets;
    } else ++failure_reset_skips;
    failure_zero_confirmed = false;
#else
    check(cudaMemsetAsync(failure_count, 0,
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
                         2 * sizeof(int),
#else
                         sizeof(int),
#endif
                         stream),
          "GPU traversal failure reset");
#endif
    if (kernel_start)
      check(cudaEventRecord(kernel_start, stream), "GPU KNN timer start");
#ifdef GCVO_GPU_CERTIFIED_REUSE
#ifdef GCVO_GPU_EXPANDED_CACHE
    if (expanded_stride > 0) {
      if (cache_ready) {
        const int blocks = static_cast<int>((query_count + 7) / 8);
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
#define GCVO_EXPANDED_CERTIFY_NAMESPACE prepared_seed_refresh
#define GCVO_PREPARED_CERT_ARGUMENT \
    , seeded_point_count, prepared_seed_indices, prepared_seed_distances, prepared_seed_ready
#else
#define GCVO_EXPANDED_CERTIFY_NAMESPACE expanded_cache
#define GCVO_PREPARED_CERT_ARGUMENT
#endif
#define GCVO_EXPANDED_CERTIFY(SLOTS) \
        GCVO_EXPANDED_CERTIFY_NAMESPACE::certify_kernel<SLOTS><<<blocks, 256, 0, stream>>>( \
            cached_queries, prepared_queries, expanded_indices, expanded_distances, \
            points, static_cast<int>(query_count), neighbors, expanded_stride, \
            result_indices, result_distances, reuse_mask GCVO_PREPARED_CERT_ARGUMENT \
            GCVO_EXPANDED_BOUND_ARGUMENT GCVO_EXPANDED_EXCHANGEABLE_ARGUMENT GCVO_EXPANDED_STATS_ARGUMENT \
            GCVO_EXPANDED_INTERVAL_STATS_ARGUMENT GCVO_PREFIX_STABILITY_ARGUMENT GCVO_QUEUED_CERT_ARGUMENT)
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
#define GCVO_QUEUED_CERT_ARGUMENT , queued_refresh_rows, reinterpret_cast<unsigned int*>(failure_count + 1)
#else
#define GCVO_QUEUED_CERT_ARGUMENT
#endif
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
#define GCVO_EXPANDED_BOUND_ARGUMENT , expanded_refresh_bounds
#else
#define GCVO_EXPANDED_BOUND_ARGUMENT
#endif
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
#define GCVO_EXPANDED_EXCHANGEABLE_ARGUMENT , exchangeable_prefix
#else
#define GCVO_EXPANDED_EXCHANGEABLE_ARGUMENT
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
#define GCVO_EXPANDED_STATS_ARGUMENT , expanded_statistics
#else
#define GCVO_EXPANDED_STATS_ARGUMENT
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
#define GCVO_EXPANDED_INTERVAL_STATS_ARGUMENT , interval_statistics
#else
#define GCVO_EXPANDED_INTERVAL_STATS_ARGUMENT
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
#define GCVO_PREFIX_STABILITY_ARGUMENT , prefix_states, prefix_statistics
#elif defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
#define GCVO_PREFIX_STABILITY_ARGUMENT , prefix_states
#else
#define GCVO_PREFIX_STABILITY_ARGUMENT
#endif
        if (expanded_stride == 9) {
          expanded_cache::certify_small_kernel<8><<<
              static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
              cached_queries, prepared_queries, expanded_indices, expanded_distances,
              points, static_cast<int>(query_count), neighbors, expanded_stride,
              result_indices, result_distances, reuse_mask GCVO_EXPANDED_STATS_ARGUMENT GCVO_QUEUED_CERT_ARGUMENT);
        } else if (expanded_stride <= 33) { GCVO_EXPANDED_CERTIFY(1); }
        else if (expanded_stride <= 65) { GCVO_EXPANDED_CERTIFY(2); }
        else { GCVO_EXPANDED_CERTIFY(4); }
#undef GCVO_EXPANDED_CERTIFY
#undef GCVO_EXPANDED_BOUND_ARGUMENT
#undef GCVO_EXPANDED_EXCHANGEABLE_ARGUMENT
#undef GCVO_EXPANDED_STATS_ARGUMENT
#undef GCVO_EXPANDED_INTERVAL_STATS_ARGUMENT
#undef GCVO_PREFIX_STABILITY_ARGUMENT
#undef GCVO_EXPANDED_CERTIFY_NAMESPACE
#undef GCVO_PREPARED_CERT_ARGUMENT
#undef GCVO_QUEUED_CERT_ARGUMENT
        check(cudaGetLastError(), "GPU expanded neighbor certificate launch");
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
        if(cache_partner_ids && expanded_stride>=33 && expanded_stride<=129) {
#define GCVO_OBSERVE_PARTNER(SLOTS) \
          neighbor_cache_audit_20261005::observe_kernel<SLOTS><<<blocks,256,0,stream>>>( \
              cache_partner_ids,cached_queries,prepared_queries,expanded_indices,expanded_distances, \
              points,seeded_point_count,static_cast<int>(query_count),neighbors,expanded_stride,reuse_mask, \
              partner_proposed_ids,partner_proposed_distances,partner_proposed_mask,partner_statistics)
          if(expanded_stride<=33){GCVO_OBSERVE_PARTNER(1);}
          else if(expanded_stride<=65){GCVO_OBSERVE_PARTNER(2);}
          else {GCVO_OBSERVE_PARTNER(4);}
#undef GCVO_OBSERVE_PARTNER
          check(cudaGetLastError(),"GPU spatial partner opportunity observer");
        }
#endif
      } else {
        check(cudaMemsetAsync(reuse_mask, 0, query_count, stream),
              "GPU expanded neighbor mask reset");
      }
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
#define GCVO_EXPANDED_ORDER_ARGUMENT , query_order
#else
#define GCVO_EXPANDED_ORDER_ARGUMENT
#endif
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
      check(cudaMemsetAsync(expanded_failed_count, 0, sizeof(unsigned int), stream),
            "GPU compact refresh count reset");
      expanded_cache::compact_failed_queries_kernel<<<
          static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
              reuse_mask, static_cast<int>(query_count), expanded_failed_queries,
              expanded_failed_count);
      check(cudaGetLastError(), "GPU failed-query compaction launch");
#define GCVO_EXPANDED_COMPACT_ARGUMENT , expanded_failed_queries, expanded_failed_count
#else
#define GCVO_EXPANDED_COMPACT_ARGUMENT
#endif
      const std::uint8_t* expanded_native_skip_mask = reuse_mask;
#ifdef GCVO_GPU_GRID_COLD_ONLY_20261004
      if(!cache_ready && bounded_cells) {
        grid_refresh_20261004::cold_attempt_kernel<<<static_cast<int>((query_count+3)/4),128,0,stream>>>(
            bounded_cells,bounded_table_mask,bounded_ids,bounded_points,bounded_cell_size,
            points,seeded_point_count,prepared_queries,static_cast<int>(query_count),expanded_stride,
            expanded_indices,expanded_distances,refresh_skip_mask);
        check(cudaGetLastError(),"GPU exact cold grid attempt");
        expanded_native_skip_mask=refresh_skip_mask;
      }
#endif
#ifdef GCVO_GPU_SEEDED_BALL_REFRESH
      if (
#ifndef GCVO_GPU_TREE_SEEDED_BALL_REFRESH
          cache_ready && expanded_stride >= 33 && expanded_stride <=
#ifdef GCVO_GPU_WARM_LARGE_SEEDED_BALL
              129 &&
#else
              65 &&
#endif
          seeded_point_count >= 1024 && seeded_point_count <= 8192
#else
          expanded_stride >= 33 && expanded_stride <= 129 &&
          seeded_point_count >= 1024 && seeded_point_count <= 16384
#endif
          ) {
#if defined(GCVO_GPU_TREE_SEEDED_BALL_REFRESH) && !defined(GCVO_GPU_TREE_BALL_FUSED_SEED)
        if (!cache_ready) {
          tree_seeded_ball::initialize_kernel<256><<<
              static_cast<int>(query_count), 128, 0, stream>>>(
                  nodes, point_indices, points, seeded_point_count, prepared_queries,
                  static_cast<int>(query_count), expanded_stride, expanded_indices, reuse_mask);
          check(cudaGetLastError(), "GPU tree-seeded initial witness launch");
        }
#endif
#ifdef GCVO_GPU_TREE_BALL_WARP_REFRESH
        tree_ball_warp::refresh_kernel<256, 4><<<
            static_cast<int>((query_count + 3) / 4), 128, 0, stream>>>(
                nodes, boxes, point_indices,
#else
        seeded_ball_refresh::refresh_kernel<256><<<
            static_cast<int>(query_count), 128, 0, stream>>>(
#endif
                points, seeded_point_count, prepared_queries,
                static_cast<int>(query_count), expanded_stride,
                expanded_indices, expanded_distances, reuse_mask, refresh_skip_mask
#ifdef GCVO_GPU_TREE_BALL_WARP_REFRESH
#ifdef GCVO_GPU_TREE_BALL_FUSED_SEED
                , !cache_ready
#else
                , false
#endif
#endif
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
                , seeded_statistics
#endif
                );
        check(cudaGetLastError(), "GPU seeded ball refresh launch");
        expanded_native_skip_mask = refresh_skip_mask;
      }
#endif
#ifdef GCVO_GPU_EXPANDED_WARP_REFRESH
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      do { if (neighbors >= 16) { \
        exact_knn_warp_kernel<CAPACITY><<< \
            static_cast<int>((query_count + GCVO_GPU_WARP_QUERIES_PER_BLOCK - 1) / \
                GCVO_GPU_WARP_QUERIES_PER_BLOCK), \
            32 * GCVO_GPU_WARP_QUERIES_PER_BLOCK, 0, stream>>>( \
                nodes, boxes, point_indices, points, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, \
                expanded_indices, expanded_distances, failure_count, reuse_mask); \
      } else { \
        exact_knn_heap_kernel<CAPACITY><<< \
            static_cast<int>((query_count + GCVO_GPU_HEAP_QUERY_THREADS - 1) / \
                GCVO_GPU_HEAP_QUERY_THREADS), GCVO_GPU_HEAP_QUERY_THREADS, 0, stream>>>( \
                nodes, boxes, point_indices, points, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, \
                expanded_indices, expanded_distances, failure_count, reuse_mask); \
      } } while (0)
#else
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
#define GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY) , kUseHeapHole, (CAPACITY == 129)
#define GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT \
    , (cache_ready && expanded_stride == 129 ? expanded_refresh_bounds : nullptr)
#else
#ifdef GCVO_GPU_WARM_HEAP_REFRESH
#define GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY) , kUseHeapHole, false, (CAPACITY == 129)
#else
#define GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY)
#endif
#define GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT
#endif
#ifdef GCVO_GPU_WARM_HEAP_REFRESH
#define GCVO_EXPANDED_WARM_HEAP_ARGUMENT , seeded_point_count, cache_ready
#else
#define GCVO_EXPANDED_WARM_HEAP_ARGUMENT
#endif
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
#define GCVO_EXPANDED_WORK_ARGUMENT \
    , (expanded_search_work ? expanded_search_work + (cache_ready ? 15 : 0) : nullptr)
#else
#define GCVO_EXPANDED_WORK_ARGUMENT
#endif
#ifdef GCVO_GPU_REFRESH_TAIL_FUSED
#ifdef GCVO_GPU_KD_ORDERED_POINTS
#ifdef GCVO_GPU_SUBGROUP_COLD_20261004
#define GCVO_WHOLE_COLD_REFRESH_NAMESPACE subgroup_cold_20261004
#define GCVO_REFRESH_QUERY_ARGUMENT
#elif defined(GCVO_GPU_KD_QUERY_REFRESH_20261004)
#define GCVO_WHOLE_COLD_REFRESH_NAMESPACE kd_query_refresh_20261004
#define GCVO_REFRESH_QUERY_ARGUMENT , refresh_query_order
#else
#define GCVO_WHOLE_COLD_REFRESH_NAMESPACE ordered_refresh
#define GCVO_REFRESH_QUERY_ARGUMENT
#endif
#define GCVO_ORDERED_POINT_ARGUMENT , ordered_points
#else
#define GCVO_WHOLE_COLD_REFRESH_NAMESPACE refresh_tail_fused
#define GCVO_ORDERED_POINT_ARGUMENT
#define GCVO_REFRESH_QUERY_ARGUMENT
#endif
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
#define GCVO_WHOLE_WARM_REFRESH_NAMESPACE prepared_seed_refresh
#define GCVO_PREPARED_REFRESH_ARGUMENT \
    , prepared_seed_indices, prepared_seed_distances, prepared_seed_ready
#else
#if defined(GCVO_GPU_KD_COLD_QUERY_REFRESH_20261004) || defined(GCVO_GPU_SUBGROUP_COLD_20261004)
#define GCVO_WHOLE_WARM_REFRESH_NAMESPACE ordered_refresh
#else
#define GCVO_WHOLE_WARM_REFRESH_NAMESPACE GCVO_WHOLE_COLD_REFRESH_NAMESPACE
#endif
#define GCVO_PREPARED_REFRESH_ARGUMENT
#endif
#ifdef GCVO_GPU_KD_COLD_QUERY_REFRESH_20261004
#define GCVO_REFRESH_WARM_QUERY_ARGUMENT
#else
#define GCVO_REFRESH_WARM_QUERY_ARGUMENT GCVO_REFRESH_QUERY_ARGUMENT
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
#define GCVO_WHOLE_REFRESH_STATS , expanded_statistics
#else
#define GCVO_WHOLE_REFRESH_STATS
#endif
#ifdef GCVO_GPU_SUBGROUP_COLD_20261004
#define GCVO_FUSED_COLD_THREADS subgroup_cold_20261004::kThreads
#define GCVO_FUSED_COLD_QUERIES subgroup_cold_20261004::kQueries
#elif defined(GCVO_GPU_FUSED_COLD_QUERY_THREADS)
static_assert(GCVO_GPU_FUSED_COLD_QUERY_THREADS == 32,
              "cold-only launch experiment uses one whole warp per block");
#define GCVO_FUSED_COLD_THREADS GCVO_GPU_FUSED_COLD_QUERY_THREADS
#else
#define GCVO_FUSED_COLD_THREADS GCVO_GPU_HEAP_QUERY_THREADS
#endif
#ifndef GCVO_FUSED_COLD_QUERIES
#define GCVO_FUSED_COLD_QUERIES GCVO_FUSED_COLD_THREADS
#endif
#if defined(GCVO_GPU_BOUNDED_GRID_20261004) && !defined(GCVO_GPU_GRID_COLD_ONLY_20261004)
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      do { if (cache_ready) { \
        grid_refresh_20261004::kernel<CAPACITY,kUseHeapHole,4,true><<< \
            static_cast<int>((query_count+3)/4),128,0,stream>>>( \
                nodes,boxes,point_indices,points,ordered_points,seeded_point_count, \
                prepared_queries,cached_queries,static_cast<int>(query_count),neighbors,expanded_stride, \
                maximum_squared,expanded_indices,expanded_distances,result_indices,result_distances, \
                failure_count,reuse_mask,expanded_native_skip_mask,bounded_cells,bounded_table_mask, \
                bounded_ids,bounded_points,bounded_cell_size GCVO_WHOLE_REFRESH_STATS); \
      } else { \
        grid_refresh_20261004::kernel<CAPACITY,kUseHeapHole,4,false><<< \
            static_cast<int>((query_count+3)/4),128,0,stream>>>( \
                nodes,boxes,point_indices,points,ordered_points,seeded_point_count, \
                prepared_queries,cached_queries,static_cast<int>(query_count),neighbors,expanded_stride, \
                maximum_squared,expanded_indices,expanded_distances,result_indices,result_distances, \
                failure_count,reuse_mask,expanded_native_skip_mask,bounded_cells,bounded_table_mask, \
                bounded_ids,bounded_points,bounded_cell_size GCVO_WHOLE_REFRESH_STATS); \
      } } while (0)
#else
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
#define GCVO_ORDERED_WARM_BLOCKS std::min(static_cast<int>((query_count+3)/4),queued_refresh_maximum_blocks)
#define GCVO_ORDERED_WARM_QUEUE_ARGUMENT , queued_refresh_rows, reinterpret_cast<const unsigned int*>(failure_count + 1)
#else
#define GCVO_ORDERED_WARM_BLOCKS static_cast<int>((query_count+3)/4)
#define GCVO_ORDERED_WARM_QUEUE_ARGUMENT
#endif
#ifdef GCVO_GPU_COMPACT_NATIVE_HEAP_20261004
#define GCVO_PACKED_COLD_BOUNDS_ARGUMENT , compact_heap_certified
#elif defined(GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004)
#define GCVO_PACKED_COLD_BOUNDS_ARGUMENT , ordered_distance_bounds
#else
#define GCVO_PACKED_COLD_BOUNDS_ARGUMENT
#endif
#define GCVO_ORIGINAL_COLD_REFRESH(CAPACITY, STACK_ARGUMENT) \
        GCVO_WHOLE_COLD_REFRESH_NAMESPACE::cold_kernel<CAPACITY, kUseHeapHole STACK_ARGUMENT><<< \
            static_cast<int>((query_count + GCVO_FUSED_COLD_QUERIES - 1) / \
                GCVO_FUSED_COLD_QUERIES), GCVO_FUSED_COLD_THREADS, 0, stream>>>( \
                nodes, boxes, point_indices, points GCVO_ORDERED_POINT_ARGUMENT, prepared_queries, cached_queries, \
                static_cast<int>(query_count), neighbors, expanded_stride, maximum_squared, \
                expanded_indices, expanded_distances, result_indices, result_distances, \
                failure_count, reuse_mask, expanded_native_skip_mask GCVO_REFRESH_QUERY_ARGUMENT GCVO_WHOLE_REFRESH_STATS GCVO_PACKED_COLD_BOUNDS_ARGUMENT)
#ifdef GCVO_GPU_COLD_WINDOW_SEED_20261005
#define GCVO_SELECT_COLD_REFRESH(CAPACITY, STACK_ARGUMENT) \
      do { if(cold_window_input_certified) { \
        cold_window_seed_20261005::cold_kernel<CAPACITY,kUseHeapHole,4><<< \
            static_cast<int>((query_count+3)/4),128,0,stream>>>( \
                nodes,boxes,point_indices,points,ordered_points,seeded_point_count, \
                prepared_queries,cached_queries,static_cast<int>(query_count),neighbors,expanded_stride, \
                maximum_squared,expanded_indices,expanded_distances,result_indices,result_distances, \
                failure_count,reuse_mask,expanded_native_skip_mask,true GCVO_WHOLE_REFRESH_STATS); \
      } else {GCVO_ORIGINAL_COLD_REFRESH(CAPACITY, STACK_ARGUMENT);} } while(0)
#else
#define GCVO_SELECT_COLD_REFRESH(CAPACITY, STACK_ARGUMENT) GCVO_ORIGINAL_COLD_REFRESH(CAPACITY, STACK_ARGUMENT)
#endif
#define GCVO_ORIGINAL_WARM_REFRESH(CAPACITY, STACK_ARGUMENT) \
        GCVO_WHOLE_WARM_REFRESH_NAMESPACE::warm_kernel<CAPACITY, kUseHeapHole, 4 STACK_ARGUMENT><<< \
            GCVO_ORDERED_WARM_BLOCKS, 128, 0, stream>>>( \
                nodes, boxes, point_indices, points GCVO_ORDERED_POINT_ARGUMENT, seeded_point_count, prepared_queries, \
                cached_queries, static_cast<int>(query_count), neighbors, expanded_stride, \
                maximum_squared, expanded_indices, expanded_distances, result_indices, \
                result_distances, failure_count, reuse_mask, expanded_native_skip_mask \
                GCVO_REFRESH_WARM_QUERY_ARGUMENT \
                GCVO_PREPARED_REFRESH_ARGUMENT \
                GCVO_WHOLE_REFRESH_STATS GCVO_ORDERED_WARM_QUEUE_ARGUMENT)
#ifdef GCVO_GPU_BATCHED_LEAF_WARM_20261005
#define GCVO_SELECT_WARM_REFRESH(CAPACITY, STACK_ARGUMENT) \
      do { if constexpr(CAPACITY>=33) { \
        if(batched_leaf_input_certified) { \
          batched_leaf_warm_20261005::warm_kernel<CAPACITY,kUseHeapHole,4><<< \
              static_cast<int>((query_count+3)/4),128,0,stream>>>( \
                  nodes,boxes,point_indices,points,ordered_points,seeded_point_count, \
                  prepared_queries,cached_queries,static_cast<int>(query_count),neighbors,expanded_stride, \
                  maximum_squared,expanded_indices,expanded_distances,result_indices,result_distances, \
                  failure_count,reuse_mask,expanded_native_skip_mask GCVO_WHOLE_REFRESH_STATS); \
        } else {GCVO_ORIGINAL_WARM_REFRESH(CAPACITY, STACK_ARGUMENT);} \
      } else {GCVO_ORIGINAL_WARM_REFRESH(CAPACITY, STACK_ARGUMENT);} } while(0)
#else
#define GCVO_SELECT_WARM_REFRESH(CAPACITY, STACK_ARGUMENT) GCVO_ORIGINAL_WARM_REFRESH(CAPACITY, STACK_ARGUMENT)
#endif
#define GCVO_REFRESH_EXPANDED_STACK(CAPACITY, STACK_ARGUMENT) \
      do { if (cache_ready) { \
        GCVO_SELECT_WARM_REFRESH(CAPACITY, STACK_ARGUMENT); \
      } else { \
        GCVO_SELECT_COLD_REFRESH(CAPACITY, STACK_ARGUMENT); \
      } } while (0)
#ifdef GCVO_GPU_SHALLOW_STACK_20261004
#if !defined(GCVO_GPU_KD_ORDERED_POINTS) || defined(GCVO_GPU_PREPARED_SEED_REFRESH) || defined(GCVO_GPU_SUBGROUP_COLD_20261004)
#error "bounded stack requires the original ordered refresh wrappers"
#endif
#define GCVO_SHALLOW_STACK_ARGUMENT , 16
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      do { if (shallow_stack_certified) { \
        GCVO_REFRESH_EXPANDED_STACK(CAPACITY, GCVO_SHALLOW_STACK_ARGUMENT); \
      } else { GCVO_REFRESH_EXPANDED_STACK(CAPACITY, ); } } while (0)
#else
#define GCVO_REFRESH_EXPANDED(CAPACITY) GCVO_REFRESH_EXPANDED_STACK(CAPACITY, )
#endif
#endif
#elif defined(GCVO_GPU_WARM_WARP_CAPACITIES) || defined(GCVO_GPU_WARM_WARP_MERGE)
#ifdef GCVO_GPU_WARM_WARP_MERGE
#define GCVO_CAPACITY_REFRESH_NAMESPACE warm_warp_merge
#else
#define GCVO_CAPACITY_REFRESH_NAMESPACE warm_warp_capacities
#endif
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      do { if (cache_ready) { \
        GCVO_CAPACITY_REFRESH_NAMESPACE::refresh_kernel<CAPACITY, kUseHeapHole, 4><<< \
            static_cast<int>((query_count + 3) / 4), 128, 0, stream>>>( \
                nodes, boxes, point_indices, points, seeded_point_count, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, expanded_indices, \
                expanded_distances, failure_count, expanded_native_skip_mask); \
      } else { \
        exact_knn_heap_kernel<CAPACITY GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY)><<< \
            static_cast<int>((query_count + GCVO_GPU_HEAP_QUERY_THREADS - 1) / \
                GCVO_GPU_HEAP_QUERY_THREADS), GCVO_GPU_HEAP_QUERY_THREADS, 0, stream>>>( \
                nodes, boxes, point_indices, points, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, \
                expanded_indices, expanded_distances, failure_count, expanded_native_skip_mask \
                GCVO_EXPANDED_ORDER_ARGUMENT GCVO_EXPANDED_COMPACT_ARGUMENT \
                GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT GCVO_EXPANDED_WORK_ARGUMENT \
                GCVO_EXPANDED_WARM_HEAP_ARGUMENT); \
      } } while (0)
#elif defined(GCVO_GPU_WARM_WARP_TOPK) || defined(GCVO_GPU_WARM_WARP_MASKED) || defined(GCVO_GPU_WARM_WARP_CAPPED)
#ifdef GCVO_GPU_WARM_WARP_CAPPED
#define GCVO_WARM_REFRESH_NAMESPACE warm_warp_capped
#define GCVO_WARM_REFRESH_QUERIES 4
#define GCVO_WARM_REFRESH_BLOCKS std::min( \
    static_cast<int>((query_count + 3) / 4), warm_cooperative_maximum_blocks)
#elif defined(GCVO_GPU_WARM_WARP_MASKED)
#define GCVO_WARM_REFRESH_NAMESPACE warm_warp_masked
#define GCVO_WARM_REFRESH_QUERIES 128
#else
#define GCVO_WARM_REFRESH_NAMESPACE warm_warp_topk
#define GCVO_WARM_REFRESH_QUERIES 4
#endif
#ifndef GCVO_WARM_REFRESH_BLOCKS
#define GCVO_WARM_REFRESH_BLOCKS static_cast<int>( \
    (query_count + GCVO_WARM_REFRESH_QUERIES - 1) / GCVO_WARM_REFRESH_QUERIES)
#endif
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      do { if ((CAPACITY) == 129 && cache_ready) { \
        GCVO_WARM_REFRESH_NAMESPACE::refresh_kernel<kUseHeapHole, 4><<< \
            GCVO_WARM_REFRESH_BLOCKS, 128, 0, stream>>>( \
                nodes, boxes, point_indices, points, seeded_point_count, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, expanded_indices, \
                expanded_distances, failure_count, expanded_native_skip_mask); \
      } else { \
        exact_knn_heap_kernel<CAPACITY GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY)><<< \
            static_cast<int>((query_count + GCVO_GPU_HEAP_QUERY_THREADS - 1) / \
                GCVO_GPU_HEAP_QUERY_THREADS), GCVO_GPU_HEAP_QUERY_THREADS, 0, stream>>>( \
                nodes, boxes, point_indices, points, prepared_queries, \
                static_cast<int>(query_count), expanded_stride, DBL_MAX, \
                expanded_indices, expanded_distances, failure_count, expanded_native_skip_mask \
                GCVO_EXPANDED_ORDER_ARGUMENT GCVO_EXPANDED_COMPACT_ARGUMENT \
                GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT GCVO_EXPANDED_WORK_ARGUMENT \
                GCVO_EXPANDED_WARM_HEAP_ARGUMENT); \
      } } while (0)
#else
#define GCVO_REFRESH_EXPANDED(CAPACITY) \
      exact_knn_heap_kernel<CAPACITY GCVO_EXPANDED_BOUND_TEMPLATE(CAPACITY)><<< \
          static_cast<int>((query_count + GCVO_GPU_HEAP_QUERY_THREADS - 1) / \
              GCVO_GPU_HEAP_QUERY_THREADS), GCVO_GPU_HEAP_QUERY_THREADS, 0, stream>>>( \
              nodes, boxes, point_indices, points, prepared_queries, \
              static_cast<int>(query_count), expanded_stride, DBL_MAX, \
              expanded_indices, expanded_distances, failure_count, expanded_native_skip_mask \
              GCVO_EXPANDED_ORDER_ARGUMENT GCVO_EXPANDED_COMPACT_ARGUMENT \
              GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT GCVO_EXPANDED_WORK_ARGUMENT \
              GCVO_EXPANDED_WARM_HEAP_ARGUMENT)
#endif
#endif
      if (expanded_stride == 9) { GCVO_REFRESH_EXPANDED(9); }
#ifdef GCVO_GPU_EXPANDED_COARSE_CACHE_20261005
      else if (expanded_stride == 17) { GCVO_REFRESH_EXPANDED(17); }
      else if (expanded_stride == 25) { GCVO_REFRESH_EXPANDED(25); }
#endif
      else if (expanded_stride <= 33) { GCVO_REFRESH_EXPANDED(33); }
#ifdef GCVO_GPU_COMPACT_COARSE_HALO_20261004
      else if (expanded_stride == 41) { GCVO_REFRESH_EXPANDED(41); }
#endif
      else if (expanded_stride <= 65) { GCVO_REFRESH_EXPANDED(65); }
      else { GCVO_REFRESH_EXPANDED(129); }
#undef GCVO_REFRESH_EXPANDED
#ifdef GCVO_REFRESH_EXPANDED_STACK
#undef GCVO_REFRESH_EXPANDED_STACK
#undef GCVO_ORIGINAL_COLD_REFRESH
#undef GCVO_SELECT_COLD_REFRESH
#undef GCVO_ORIGINAL_WARM_REFRESH
#undef GCVO_SELECT_WARM_REFRESH
#endif
#ifdef GCVO_PACKED_COLD_BOUNDS_ARGUMENT
#undef GCVO_PACKED_COLD_BOUNDS_ARGUMENT
#endif
#ifdef GCVO_SHALLOW_STACK_ARGUMENT
#undef GCVO_SHALLOW_STACK_ARGUMENT
#endif
#ifdef GCVO_GPU_REFRESH_TAIL_FUSED
#undef GCVO_WHOLE_WARM_REFRESH_NAMESPACE
#undef GCVO_WHOLE_COLD_REFRESH_NAMESPACE
#undef GCVO_ORDERED_POINT_ARGUMENT
#undef GCVO_REFRESH_QUERY_ARGUMENT
#undef GCVO_REFRESH_WARM_QUERY_ARGUMENT
#undef GCVO_PREPARED_REFRESH_ARGUMENT
#endif
#ifdef GCVO_WHOLE_REFRESH_STATS
#undef GCVO_WHOLE_REFRESH_STATS
#endif
#ifdef GCVO_CAPACITY_REFRESH_NAMESPACE
#undef GCVO_CAPACITY_REFRESH_NAMESPACE
#endif
#ifdef GCVO_WARM_REFRESH_NAMESPACE
#undef GCVO_WARM_REFRESH_NAMESPACE
#undef GCVO_WARM_REFRESH_QUERIES
#undef GCVO_WARM_REFRESH_BLOCKS
#endif
#undef GCVO_EXPANDED_ORDER_ARGUMENT
#undef GCVO_EXPANDED_COMPACT_ARGUMENT
#undef GCVO_EXPANDED_BOUND_TEMPLATE
#undef GCVO_EXPANDED_BOUND_REFRESH_ARGUMENT
#undef GCVO_EXPANDED_WORK_ARGUMENT
#undef GCVO_EXPANDED_WARM_HEAP_ARGUMENT
      check(cudaGetLastError(), "GPU expanded exact search launch");
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
      if(cache_ready && cache_partner_ids && expanded_stride>=33 && expanded_stride<=129) {
        neighbor_cache_audit_20261005::compare_kernel<<<static_cast<int>((query_count+127)/128),128,0,stream>>>(
            partner_proposed_mask,partner_proposed_ids,partner_proposed_distances,result_indices,result_distances,
            static_cast<int>(query_count),neighbors,partner_statistics);
        check(cudaGetLastError(),"GPU spatial partner independent complete-result check");
      }
#endif
#ifdef GCVO_GPU_REFRESH_TAIL_FUSED
      expanded_tail_completed = true;
#elif defined(GCVO_GPU_FINALIZE_NATIVE_FUSED)
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
#define GCVO_FUSED_FINALIZE_STATS , expanded_statistics
#else
#define GCVO_FUSED_FINALIZE_STATS
#endif
#define GCVO_FUSED_FINALIZE(CAPACITY) \
      finalize_native_fused::kernel<CAPACITY, kUseHeapHole><<< \
          static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>( \
              nodes, boxes, point_indices, points, prepared_queries, cached_queries, \
              expanded_indices, expanded_distances, static_cast<int>(query_count), \
              neighbors, expanded_stride, maximum_squared, result_indices, \
              result_distances, reuse_mask, failure_count GCVO_FUSED_FINALIZE_STATS)
      if (neighbors <= 5) { GCVO_FUSED_FINALIZE(5); }
      else if (neighbors <= 17) { GCVO_FUSED_FINALIZE(17); }
      else if (neighbors <= 33) { GCVO_FUSED_FINALIZE(33); }
      else { GCVO_FUSED_FINALIZE(65); }
#undef GCVO_FUSED_FINALIZE
#undef GCVO_FUSED_FINALIZE_STATS
      expanded_tail_completed = true;
#else
      expanded_cache::finalize_refresh_kernel<<<
          static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
              prepared_queries, cached_queries, expanded_indices, expanded_distances,
              static_cast<int>(query_count), neighbors, expanded_stride,
              result_indices, result_distances, reuse_mask
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
              , expanded_statistics
#endif
              );
#endif
      check(cudaGetLastError(), "GPU expanded cache refresh finalization");
      cache_ready = true;
    } else
#endif
    if (cache_ready) {
      certify_cached_neighbors_kernel<<<
          static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
              cached_queries, prepared_queries, cached_indices,
              cached_distances, points, static_cast<int>(query_count),
              neighbors, result_indices, result_distances, reuse_mask);
      check(cudaGetLastError(), "GPU neighbor certificate launch");
    } else {
      check(cudaMemsetAsync(reuse_mask, 0, query_count, stream),
            "GPU neighbor certificate reset");
    }
#endif
#ifdef GCVO_GPU_FINE_GRID_CERTIFICATE
    if (grid_cells && neighbors <= 5) {
      fine_grid_certificate_kernel<<<
          static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
              grid_cells, grid_table_mask, grid_indices, points,
              prepared_queries, static_cast<int>(query_count), neighbors,
              grid_cell_size, result_indices, result_distances, reuse_mask
#ifdef GCVO_GPU_GRID_STATS
              , grid_attempted_count, grid_certified_count
#endif
              );
      check(cudaGetLastError(), "GPU fine-grid certificate launch");
    }
#endif
#ifdef GCVO_GPU_BRUTE_SMALL
    const GpuNode* search_nodes = brute_root ? brute_root : nodes;
    const GpuBoundingBox* search_boxes = brute_root ? nullptr : boxes;
    const std::uint32_t* search_indices =
        brute_root ? brute_indices : point_indices;
#else
    const GpuNode* search_nodes = nodes;
    const GpuBoundingBox* search_boxes = boxes;
    const std::uint32_t* search_indices = point_indices;
#endif
#ifdef GCVO_GPU_FINALIZE_NATIVE_FUSED
    if (!expanded_tail_completed) {
#endif
    launch_exact_knn_kernel(
        search_nodes, search_boxes, search_indices, points, prepared_queries,
        static_cast<int>(query_count), neighbors,
        result_indices, result_distances, failure_count,
#ifdef GCVO_GPU_CERTIFIED_REUSE
        reuse_mask,
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
        cache_ready ? result_distances : nullptr,
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
        query_order,
#endif
        stream,
        maximum_squared);
    check(cudaGetLastError(), "GPU exact-KNN launch");
#ifdef GCVO_GPU_FINALIZE_NATIVE_FUSED
    }
#endif
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
    check(cudaMemsetAsync(mismatch_count, 0, sizeof(int), stream),
          "GPU neighbor validation reset");
    // Heap-hole candidates are audited against the original swap heap,
    // not another invocation of the candidate search implementation.
    launch_exact_knn_kernel<true>(
        search_nodes, search_boxes, search_indices, points, prepared_queries,
        static_cast<int>(query_count), neighbors,
        oracle_indices, oracle_distances, failure_count, nullptr,
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
        nullptr,
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
        query_order,
#endif
        stream, maximum_squared);
    check(cudaGetLastError(), "GPU neighbor validation oracle launch");
    compare_cached_neighbors_kernel<<<
        static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
            result_indices, result_distances, oracle_indices,
            oracle_distances, static_cast<int>(query_count), neighbors,
            mismatch_count
#ifdef GCVO_GPU_EXPANDED_CACHE
            , expanded_stride > 0
#endif
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
            , exchangeable_prefix
#endif
            );
    check(cudaGetLastError(), "GPU neighbor validation comparison launch");
#endif
    if (kernel_stop)
      check(cudaEventRecord(kernel_stop, stream), "GPU KNN timer stop");
  }

#ifdef GCVO_GPU_CERTIFIED_REUSE
  void promote_last_search(const double4* prepared_queries,
                           std::size_t query_count, int neighbors,
                           cudaStream_t stream) {
#ifdef GCVO_GPU_EXPANDED_CACHE
    // The enlarged cache is already refreshed on exact trial evaluation.
    // Fine-stage K+1 caches retain their original acceptance-only promotion.
    if (expanded_stride > 0) return;
#endif
    promote_full_searches_kernel<<<
        static_cast<int>((query_count + 127) / 128), 128, 0, stream>>>(
            prepared_queries, result_indices, result_distances, reuse_mask,
            static_cast<int>(query_count), neighbors,
            cached_queries, cached_indices, cached_distances);
    check(cudaGetLastError(), "GPU neighbor cache promotion");
    cache_ready = true;
  }
#endif

  ~Impl() {
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
    if(partner_statistics) {
      unsigned long long values[6]{};
      const auto status=cudaMemcpy(values,partner_statistics,sizeof(values),cudaMemcpyDeviceToHost);
      if(status==cudaSuccess) {
        std::cerr<<"NEIGHBOR_CACHE_AUDIT "<<expanded_stride<<' '<<maximum_queries;
        for(auto value:values)std::cerr<<' '<<value;std::cerr<<'\n';
      }else std::cerr<<"NEIGHBOR_CACHE_AUDIT_FAILED "<<cudaGetErrorString(status)<<'\n';
    }
    cudaFree(partner_proposed_ids);cudaFree(partner_proposed_distances);
    cudaFree(partner_proposed_mask);cudaFree(partner_statistics);
#endif
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
    std::cerr << "CONFIRMED_ZERO_STATUS " << failure_resets << ' '
              << failure_reset_skips << '\n';
#endif
#ifdef GCVO_GPU_FINE_GRID_CERTIFICATE
#ifdef GCVO_GPU_GRID_STATS
    if (grid_cells) {
      int attempted = 0, certified = 0;
      const cudaError_t attempted_status = cudaMemcpy(
          &attempted, grid_attempted_count, sizeof(int), cudaMemcpyDeviceToHost);
      const cudaError_t certified_status = cudaMemcpy(
          &certified, grid_certified_count, sizeof(int), cudaMemcpyDeviceToHost);
      if (attempted_status == cudaSuccess &&
          certified_status == cudaSuccess)
        std::cerr << "FINE_GRID_CERTIFICATE_STATS " << attempted << ' '
                  << certified << '\n';
      else
        std::cerr << "FINE_GRID_CERTIFICATE_STATS_ERROR\n";
    }
    cudaFree(grid_attempted_count);
    cudaFree(grid_certified_count);
#endif
    cudaFree(grid_cells);
    cudaFree(grid_indices);
#endif
#ifdef GCVO_GPU_BRUTE_SMALL
    cudaFree(brute_root);
    cudaFree(brute_indices);
#endif
    cudaFree(nodes);
    cudaFree(boxes);
    cudaFree(point_indices);
    cudaFree(points);
#ifdef GCVO_GPU_BOUNDED_GRID_20261004
    cudaFree(bounded_cells);
    cudaFree(bounded_ids);
    cudaFree(bounded_points);
#endif
#ifdef GCVO_GPU_KD_ORDERED_POINTS
    cudaFree(ordered_points);
#ifdef GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004
    cudaFree(ordered_distance_bounds);
#endif
#endif
    cudaFree(queries);
    cudaFree(result_indices);
    cudaFree(result_distances);
    cudaFree(failure_count);
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    cudaFree(queued_refresh_rows);
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
#ifdef GCVO_GPU_EXPANDED_CACHE
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
    cudaFree(expanded_failed_queries);
    cudaFree(expanded_failed_count);
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    if (expanded_statistics) {
      unsigned long long counts[4]{};
      const auto status = cudaMemcpy(counts, expanded_statistics, sizeof(counts),
                                     cudaMemcpyDeviceToHost);
      if (status == cudaSuccess)
        std::cerr << "HALO_NEIGHBOR_CACHE_STATS " << expanded_stride - 1 << ' '
                  << maximum_queries << ' ' << counts[0] << ' ' << counts[1]
                  << ' ' << counts[2] << ' ' << counts[3] << '\n';
      cudaFree(expanded_statistics);
    }
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
    if (interval_statistics) {
      unsigned long long counts[8]{};
      const auto status = cudaMemcpy(counts, interval_statistics, sizeof(counts),
                                     cudaMemcpyDeviceToHost);
      if (status == cudaSuccess) {
        std::cerr << "INTERVAL_CACHE_PROOF_STATS " << expanded_stride - 1 << ' '
                  << maximum_queries;
        for (const auto count : counts) std::cerr << ' ' << count;
        std::cerr << '\n';
      } else {
        std::cerr << "INTERVAL_CACHE_PROOF_STATS_ERROR " << cudaGetErrorString(status) << '\n';
      }
      cudaFree(interval_statistics);
    }
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
    if (prefix_statistics) {
      unsigned long long counts[10]{};
      const auto status=cudaMemcpy(counts,prefix_statistics,sizeof(counts),cudaMemcpyDeviceToHost);
      if (status==cudaSuccess) {
        std::cerr << "PREFIX_STABILITY_STATS " << expanded_stride-1 << ' ' << maximum_queries;
        for (const auto count : counts) std::cerr << ' ' << count;
        std::cerr << '\n';
      } else std::cerr << "PREFIX_STABILITY_STATS_ERROR " << cudaGetErrorString(status) << '\n';
    }
    cudaFree(prefix_statistics);
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
    cudaFree(prefix_states);
#endif
    cudaFree(expanded_indices);
    cudaFree(expanded_distances);
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
    cudaFree(prepared_seed_indices);
    cudaFree(prepared_seed_distances);
    cudaFree(prepared_seed_ready);
#endif
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
    if (expanded_search_work) {
      unsigned long long counts[30]{};
      const auto status = cudaMemcpy(counts, expanded_search_work, sizeof(counts),
                                     cudaMemcpyDeviceToHost);
      if (status == cudaSuccess) {
        for (int phase = 0; phase < 2; ++phase) {
          std::cerr << "KNN_SEARCH_WORK_STATS " << expanded_stride << ' '
                    << maximum_queries << ' ' << phase;
          for (int field = 0; field < 15; ++field)
            std::cerr << ' ' << counts[phase * 15 + field];
          std::cerr << '\n';
        }
      } else {
        std::cerr << "KNN_SEARCH_WORK_STATS_FAILED " << cudaGetErrorString(status) << '\n';
      }
      cudaFree(expanded_search_work);
    }
#endif
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
    cudaFree(expanded_refresh_bounds);
#endif
#ifdef GCVO_GPU_SEEDED_BALL_REFRESH
    cudaFree(refresh_skip_mask);
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    if (seeded_statistics) {
      unsigned long long counts[5]{};
      if (cudaMemcpy(counts, seeded_statistics, sizeof(counts), cudaMemcpyDeviceToHost) == cudaSuccess)
        std::cerr << "SEEDED_BALL_REFRESH_STATS " << seeded_point_count << ' '
                  << expanded_stride << ' ' << counts[0] << ' ' << counts[1] << ' '
                  << counts[2] << ' ' << counts[3] << ' ' << counts[4] << '\n';
      cudaFree(seeded_statistics);
    }
#endif
#endif
#endif
    cudaFree(cached_queries);
    cudaFree(cached_indices);
    cudaFree(cached_distances);
    cudaFree(reuse_mask);
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
    cudaFree(oracle_indices);
    cudaFree(oracle_distances);
    cudaFree(mismatch_count);
#endif
#endif
  }
};

ExactKnnTree::ExactKnnTree(
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    std::size_t maximum_queries, int maximum_neighbors)
    : impl_(new Impl) {
  if (tree.points->empty() || maximum_queries == 0 ||
      maximum_neighbors <= 0 || maximum_neighbors > kMaximumNeighbors ||
      tree.points->size() >= kInvalidNode ||
      tree.kdtree.nodes.size() >= kInvalidNode)
    throw std::invalid_argument("invalid GPU KD-tree dimensions");
  Impl& backend = *impl_;
  backend.maximum_queries = maximum_queries;
  backend.maximum_neighbors = maximum_neighbors;
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
  allocate(&backend.partner_proposed_ids,maximum_queries*maximum_neighbors,"GPU partner diagnostic identities");
  allocate(&backend.partner_proposed_distances,maximum_queries*maximum_neighbors,"GPU partner diagnostic distances");
  allocate(&backend.partner_proposed_mask,maximum_queries,"GPU partner diagnostic flags");
  allocate(&backend.partner_statistics,6,"GPU partner diagnostic counters");
  check(cudaMemset(backend.partner_statistics,0,6*sizeof(unsigned long long)),"GPU partner diagnostic reset");
#endif
  std::vector<GpuNode> nodes;
  nodes.reserve(tree.kdtree.nodes.size());
  for (const auto& node : tree.kdtree.nodes) {
    GpuNode exported{};
    exported.left = node.left;
    exported.right = node.right;
    if (node.left == kInvalidNode) {
      exported.first = node.node_type.lr.first;
      exported.last = node.node_type.lr.last;
    } else {
      exported.axis = node.node_type.sub.proj.axis;
      exported.threshold = node.node_type.sub.thresh;
    }
    nodes.push_back(exported);
  }
#ifdef GCVO_GPU_SHALLOW_STACK_20261004
  backend.shallow_stack_certified = shallow_stack_20261004::certified(nodes);
#endif
#if defined(GCVO_GPU_STACKLESS_NATIVE_20261004) || defined(GCVO_GPU_RECOMPUTE_CUT_20261004) || defined(GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004)
#ifndef GCVO_GPU_KD_ORDERED_POINTS
#error "parent-annotated native traversal requires the ordered reference backend"
#endif
  stackless_parent_20261004::annotate(nodes);
#endif
#ifdef GCVO_GPU_TREE_SEEDED_BALL_REFRESH
  // Annotate only internal fields ignored by native traversal. Do not assume
  // contiguous CPU subtree ranges: verify them; unsupported subtrees retain
  // invalid ranges so the cold seed path safely declines them.
  const auto annotate = [&](const auto& self, std::uint32_t current) -> bool {
    auto& node = nodes.at(current);
    if (node.left == kInvalidNode)
      return node.first <= node.last && node.last <= tree.points->size();
    const bool left_ok = self(self, node.left);
    const bool right_ok = self(self, node.right);
    const auto& left = nodes.at(node.left);
    const auto& right = nodes.at(node.right);
    if (!left_ok || !right_ok || left.last != right.first) {
      node.first = node.last = 0;
      return false;
    }
    node.first = left.first;
    node.last = right.last;
    return true;
  };
  annotate(annotate, 0);
#endif
  std::vector<std::uint32_t> indices(tree.kdtree.indices.begin(),
                                     tree.kdtree.indices.end());
  std::vector<double4> points(tree.points->size());
  for (std::size_t index = 0; index < points.size(); ++index) {
    const auto& point = tree.points->point(index);
    points[index] = make_double4(point.x(), point.y(), point.z(), point.w());
  }
#ifdef GCVO_GPU_SUBTREE_RADIUS_BOUND_20261004
  subtree_radius_bound_20261004::annotate(nodes,indices,points);
#endif
#ifdef GCVO_GPU_BOUNDED_GRID_20261004
  {
    // Static index preparation only. No cross-frame correspondence is built
    // here; cell size changes work organization, never accepted neighbors.
    std::vector<double> radii;
    std::size_t sample_ids[129]; double sample_distances[129];
    const int k=std::min<int>(points.size(),
#ifdef GCVO_GPU_GRID_COLD_ONLY_20261004
        2*(maximum_neighbors-1)+1
#else
        maximum_neighbors
#endif
        );
    const std::size_t samples=std::min<std::size_t>(64,points.size());
    for(std::size_t sample=0;sample<samples;++sample) {
      const auto index=sample*points.size()/samples;
      const auto count=tree.knn_search(tree.points->point(index),k,sample_ids,sample_distances);
      if(count==static_cast<std::size_t>(k) && std::isfinite(sample_distances[k-1]) && sample_distances[k-1]>0)
        radii.push_back(std::sqrt(sample_distances[k-1]));
    }
    if(!radii.empty()) {
      std::nth_element(radii.begin(),radii.begin()+radii.size()/2,radii.end());
      const double cell_size=radii[radii.size()/2];
      struct Record {int x,y,z;std::uint32_t id;};
      std::vector<Record> records; records.reserve(points.size());
      bool valid=std::isfinite(cell_size) && cell_size>0;
      for(std::uint32_t i=0;i<points.size() && valid;++i) {
        const double xyz[3]={points[i].x,points[i].y,points[i].z};int cell[3];
        for(int a=0;a<3;++a) {
          const double v=std::floor(xyz[a]/cell_size);
          if(!std::isfinite(v) || v<-2147483645.0 || v>2147483645.0) {valid=false;break;}
          cell[a]=static_cast<int>(v);
        }
        if(valid)records.push_back({cell[0],cell[1],cell[2],i});
      }
      if(valid) {
        std::sort(records.begin(),records.end(),[](const Record& a,const Record& b) {
          return std::tie(a.x,a.y,a.z,a.id)<std::tie(b.x,b.y,b.z,b.id);
        });
        std::size_t table_size=1;while(table_size<2*points.size())table_size*=2;
        std::vector<bounded_grid_20261004::Cell> cells(table_size);
        std::vector<std::uint32_t> grid_ids(points.size());
        std::vector<double4> grid_points(points.size());
        for(std::size_t first=0;first<records.size();) {
          std::size_t last=first+1;
          while(last<records.size() && records[last].x==records[first].x &&
                records[last].y==records[first].y && records[last].z==records[first].z)++last;
          bounded_grid_20261004::Cell cell{records[first].x,records[first].y,records[first].z,
              static_cast<std::uint32_t>(first),static_cast<std::uint32_t>(last-first)};
          auto slot=bounded_grid_20261004::hash(cell.x,cell.y,cell.z)&static_cast<std::uint32_t>(table_size-1);
          while(cells[slot].count)slot=(slot+1)&static_cast<std::uint32_t>(table_size-1);
          cells[slot]=cell;
          for(auto i=first;i<last;++i) {grid_ids[i]=records[i].id;grid_points[i]=points[records[i].id];}
          first=last;
        }
        allocate(&backend.bounded_cells,cells.size(),"GPU bounded grid cells");
        allocate(&backend.bounded_ids,grid_ids.size(),"GPU bounded grid IDs");
        allocate(&backend.bounded_points,grid_points.size(),"GPU bounded grid coordinates");
        check(cudaMemcpy(backend.bounded_cells,cells.data(),cells.size()*sizeof(cells[0]),cudaMemcpyHostToDevice),"bounded grid cells upload");
        check(cudaMemcpy(backend.bounded_ids,grid_ids.data(),grid_ids.size()*sizeof(grid_ids[0]),cudaMemcpyHostToDevice),"bounded grid IDs upload");
        check(cudaMemcpy(backend.bounded_points,grid_points.data(),grid_points.size()*sizeof(grid_points[0]),cudaMemcpyHostToDevice),"bounded grid points upload");
        backend.bounded_table_mask=static_cast<std::uint32_t>(table_size-1);
        backend.bounded_cell_size=cell_size;
      }
    }
  }
#endif
#ifdef GCVO_GPU_FINE_GRID_CERTIFICATE
  if (maximum_neighbors <= 5) {
    struct GridRecord {
      int x, y, z;
      std::uint32_t index;
    };
    std::vector<GridRecord> records;
    records.reserve(points.size());
    constexpr double cell_size = 0.5;  // Isolated KITTI fine-stage pilot.
    for (std::uint32_t index = 0; index < points.size(); ++index) {
      const double4 point = points[index];
      const double coordinates[3] = {point.x, point.y, point.z};
      int cell[3];
      for (int axis = 0; axis < 3; ++axis) {
        const double scaled = std::floor(coordinates[axis] / cell_size);
        if (!std::isfinite(scaled) ||
            scaled < static_cast<double>(std::numeric_limits<int>::min()) + 2 ||
            scaled > static_cast<double>(std::numeric_limits<int>::max()) - 2)
          throw std::invalid_argument("fine-grid cloud coordinate is invalid");
        cell[axis] = static_cast<int>(scaled);
      }
      records.push_back({cell[0], cell[1], cell[2], index});
    }
    std::sort(records.begin(), records.end(),
              [](const GridRecord& left, const GridRecord& right) {
                return std::tie(left.x, left.y, left.z, left.index) <
                       std::tie(right.x, right.y, right.z, right.index);
              });
    std::size_t table_size = 1;
    while (table_size < 2 * records.size()) table_size *= 2;
    if (table_size > std::numeric_limits<std::uint32_t>::max())
      throw std::invalid_argument("fine-grid hash table exceeds 32-bit range");
    std::vector<GpuGridCell> cells(table_size);
    std::vector<std::uint32_t> grid_indices;
    grid_indices.reserve(records.size());
    for (std::size_t first = 0; first < records.size();) {
      std::size_t last = first + 1;
      while (last < records.size() &&
             records[last].x == records[first].x &&
             records[last].y == records[first].y &&
             records[last].z == records[first].z) ++last;
      GpuGridCell cell{records[first].x, records[first].y,
                       records[first].z,
                       static_cast<std::uint32_t>(first),
                       static_cast<std::uint32_t>(last - first)};
      std::uint32_t slot = grid_hash(cell.x, cell.y, cell.z) &
                           static_cast<std::uint32_t>(table_size - 1);
      while (cells[slot].count != 0)
        slot = (slot + 1) & static_cast<std::uint32_t>(table_size - 1);
      cells[slot] = cell;
      for (std::size_t index = first; index < last; ++index)
        grid_indices.push_back(records[index].index);
      first = last;
    }
    allocate(&backend.grid_cells, cells.size(), "GPU fine-grid cells");
    allocate(&backend.grid_indices, grid_indices.size(),
             "GPU fine-grid point indices");
    check(cudaMemcpy(backend.grid_cells, cells.data(),
                     cells.size() * sizeof(GpuGridCell), cudaMemcpyHostToDevice),
          "GPU fine-grid cell upload");
    check(cudaMemcpy(backend.grid_indices, grid_indices.data(),
                     grid_indices.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice), "GPU fine-grid index upload");
    backend.grid_table_mask = static_cast<std::uint32_t>(table_size - 1);
    backend.grid_cell_size = cell_size;
#ifdef GCVO_GPU_GRID_STATS
    allocate(&backend.grid_attempted_count, 1,
             "GPU fine-grid attempted counter");
    allocate(&backend.grid_certified_count, 1,
             "GPU fine-grid certified counter");
    check(cudaMemset(backend.grid_attempted_count, 0, sizeof(int)),
          "GPU fine-grid attempted counter reset");
    check(cudaMemset(backend.grid_certified_count, 0, sizeof(int)),
          "GPU fine-grid certified counter reset");
#endif
  }
#endif
#ifdef GCVO_GPU_BOX_PRUNE
  const std::vector<GpuBoundingBox> boxes =
      build_tree_boxes(nodes, indices, points);
#endif
  allocate(&backend.nodes, nodes.size(), "GPU KD-tree nodes");
#ifdef GCVO_GPU_BOX_PRUNE
  allocate(&backend.boxes, boxes.size(), "GPU KD-tree boxes");
#endif
  allocate(&backend.point_indices, indices.size(), "GPU KD-tree indices");
  allocate(&backend.points, points.size(), "GPU KD-tree points");
  allocate(&backend.queries, maximum_queries, "GPU query buffer");
  const std::size_t result_capacity = maximum_queries *
      static_cast<std::size_t>(maximum_neighbors);
  allocate(&backend.result_indices, result_capacity, "GPU KNN indices");
  allocate(&backend.result_distances, result_capacity, "GPU KNN distances");
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
  allocate(&backend.failure_count, 2, "GPU traversal status and failed-row count");
  allocate(&backend.queued_refresh_rows, maximum_queries, "GPU failed refresh rows");
#else
  allocate(&backend.failure_count, 1, "GPU traversal failure flag");
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
  allocate(&backend.cached_queries, maximum_queries,
           "GPU neighbor cache queries");
  allocate(&backend.cached_indices, result_capacity,
           "GPU neighbor cache indices");
  allocate(&backend.cached_distances, result_capacity,
           "GPU neighbor cache distances");
  allocate(&backend.reuse_mask, maximum_queries,
           "GPU neighbor cache reuse mask");
#ifdef GCVO_GPU_EXPANDED_CACHE
  const int objective_neighbors = maximum_neighbors - 1;
  if (objective_neighbors == 16 || objective_neighbors == 32 || objective_neighbors == 64
#ifdef GCVO_GPU_EXPANDED_COARSE_CACHE_20261005
      || objective_neighbors == 8 || objective_neighbors == 12
#endif
#ifdef GCVO_GPU_EXPANDED_FINE_CACHE
      || objective_neighbors == 4
#endif
      ) {
#ifdef GCVO_GPU_COMPACT_COARSE_HALO_20261004
    // Only the K32 execution cache changes from 64+1 to 40+1 witnesses.
    // Final K+1, native tie replay and the failed-certificate refresh remain.
    // This is not thinning the measurement model or changing its support.
    backend.expanded_stride = objective_neighbors==32
        ? objective_neighbors+objective_neighbors/4+1 : 2*objective_neighbors+1;
#else
    backend.expanded_stride = 2 * objective_neighbors + 1;
#endif
    const std::size_t expanded_capacity = maximum_queries * backend.expanded_stride;
    allocate(&backend.expanded_indices, expanded_capacity, "GPU enlarged candidate indices");
    allocate(&backend.expanded_distances, expanded_capacity, "GPU enlarged candidate distances");
#ifdef GCVO_GPU_PREPARED_SEED_REFRESH
    if (backend.expanded_stride >= 33) {
      allocate(&backend.prepared_seed_indices, expanded_capacity, "GPU prepared exact seed indices");
      allocate(&backend.prepared_seed_distances, expanded_capacity, "GPU prepared exact seed distances");
      allocate(&backend.prepared_seed_ready, maximum_queries, "GPU prepared exact seed readiness");
      check(cudaMemset(backend.prepared_seed_ready, 0, maximum_queries),
            "GPU prepared exact seed readiness initialization");
    }
#endif
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
    if (backend.expanded_stride == 129) {
      allocate(&backend.expanded_search_work, 30, "GPU diagnostic search work counters");
      check(cudaMemset(backend.expanded_search_work, 0, 30 * sizeof(unsigned long long)),
            "GPU diagnostic search work reset");
    }
#endif
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
    if (backend.expanded_stride == 129)
      allocate(&backend.expanded_refresh_bounds, maximum_queries, "GPU exact refresh upper bounds");
#endif
#ifdef GCVO_GPU_SEEDED_BALL_REFRESH
    backend.seeded_point_count = static_cast<int>(points.size());
    allocate(&backend.refresh_skip_mask, maximum_queries, "GPU seeded refresh native mask");
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    allocate(&backend.seeded_statistics, 5, "GPU seeded refresh statistics");
    check(cudaMemset(backend.seeded_statistics, 0, 5 * sizeof(unsigned long long)),
          "GPU seeded refresh statistics reset");
#endif
#endif
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
    allocate(&backend.expanded_failed_queries, maximum_queries, "GPU compact refresh query IDs");
    allocate(&backend.expanded_failed_count, 1, "GPU compact refresh count");
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    allocate(&backend.expanded_statistics, 4, "GPU enlarged cache counters");
    check(cudaMemset(backend.expanded_statistics, 0, 4 * sizeof(unsigned long long)),
          "GPU enlarged cache counters reset");
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
    if (backend.expanded_stride >= 33) {
      allocate(&backend.interval_statistics, 8, "GPU diagnostic interval proof counters");
      check(cudaMemset(backend.interval_statistics, 0, 8 * sizeof(unsigned long long)),
            "GPU diagnostic interval proof counters reset");
    }
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
    if (backend.expanded_stride>=33) {
      allocate(&backend.prefix_states,maximum_queries,"GPU prefix witness state");
      check(cudaMemset(backend.prefix_states,0,maximum_queries*sizeof(cached_prefix_stability::State)),
            "GPU prefix witness state reset");
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
      allocate(&backend.prefix_statistics,10,"GPU prefix witness diagnostic counters");
      check(cudaMemset(backend.prefix_statistics,0,10*sizeof(unsigned long long)),
            "GPU prefix witness diagnostic counter reset");
#endif
    }
#endif
  }
#endif
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
  allocate(&backend.oracle_indices, result_capacity,
           "GPU neighbor oracle indices");
  allocate(&backend.oracle_distances, result_capacity,
           "GPU neighbor oracle distances");
  allocate(&backend.mismatch_count, 1,
           "GPU neighbor oracle mismatch counter");
#endif
#endif
  check(cudaMemcpy(backend.nodes, nodes.data(), nodes.size() * sizeof(GpuNode),
                   cudaMemcpyHostToDevice), "GPU KD-tree node upload");
#ifdef GCVO_GPU_BOX_PRUNE
  check(cudaMemcpy(backend.boxes, boxes.data(),
                   boxes.size() * sizeof(GpuBoundingBox),
                   cudaMemcpyHostToDevice), "GPU KD-tree box upload");
#endif
  check(cudaMemcpy(backend.point_indices, indices.data(),
                   indices.size() * sizeof(std::uint32_t),
                   cudaMemcpyHostToDevice), "GPU KD-tree index upload");
  check(cudaMemcpy(backend.points, points.data(),
                   points.size() * sizeof(double4),
                   cudaMemcpyHostToDevice), "GPU KD-tree point upload");
#ifdef GCVO_GPU_KD_ORDERED_POINTS
  // One construction-time permutation, never a per-pose operation. Both the
  // extra memory and complete permutation/allocation/upload cost are reported.
  const auto ordered_setup_start = std::chrono::steady_clock::now();
  std::vector<double4> ordered_points(indices.size());
#ifdef GCVO_GPU_COMPACT_NATIVE_HEAP_20261004
  backend.compact_heap_certified = ordered_native_points::compact_heap_certificate_20261004::certified(
      nodes,indices,points.size());
#endif
#ifdef GCVO_GPU_COLD_WINDOW_SEED_20261005
  backend.cold_window_input_certified = cold_window_seed_20261005::certified(nodes,indices,points);
#endif
#ifdef GCVO_GPU_BATCHED_LEAF_WARM_20261005
  backend.batched_leaf_input_certified = cold_window_seed_20261005::certified(nodes,indices,points);
#endif
  for (std::size_t position = 0; position < indices.size(); ++position) {
    if (indices[position] >= points.size())
      throw std::invalid_argument("invalid KD-order point identity");
    std::memcpy(&ordered_points[position], &points[indices[position]], sizeof(double4));
  }
  allocate(&backend.ordered_points, ordered_points.size(), "GPU KD-order coordinates");
  check(cudaMemcpy(backend.ordered_points, ordered_points.data(),
                   ordered_points.size() * sizeof(double4), cudaMemcpyHostToDevice),
        "GPU KD-order coordinate upload");
#ifdef GCVO_GPU_PACKED_DISTANCE_BOUNDS_20261004
  allocate(&backend.ordered_distance_bounds,ordered_points.size(),"GPU packed directed point intervals");
  packed_distance_bounds_20261004::prepare_kernel<<<static_cast<int>((ordered_points.size()+127)/128),128>>>(
      backend.ordered_points,backend.ordered_distance_bounds,static_cast<int>(ordered_points.size()));
  check(cudaGetLastError(),"GPU packed point interval preparation");
  // Static allocation and this preparation remain inside the same original
  // solver setup/timer. Later cold search only reads immutable intervals.
  check(cudaDeviceSynchronize(),"GPU packed point interval preparation completion");
#endif
  const double ordered_setup_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - ordered_setup_start).count();
  std::cerr << "KD_ORDERED_SETUP " << ordered_points.size() << ' '
            << ordered_points.size() * sizeof(double4) << ' '
            << ordered_setup_seconds << '\n';
#endif
#ifdef GCVO_GPU_BRUTE_SMALL
  if (points.size() <= 2048) {
    GpuNode root{};
    root.left = kInvalidNode;
    root.right = kInvalidNode;
    root.first = 0;
    root.last = static_cast<std::uint32_t>(points.size());
    std::vector<std::uint32_t> identity(points.size());
    for (std::size_t index = 0; index < identity.size(); ++index)
      identity[index] = static_cast<std::uint32_t>(index);
    allocate(&backend.brute_root, 1, "GPU small-cloud linear-scan root");
    allocate(&backend.brute_indices, identity.size(),
             "GPU small-cloud linear-scan indices");
    check(cudaMemcpy(backend.brute_root, &root, sizeof(root),
                     cudaMemcpyHostToDevice),
          "GPU small-cloud linear-scan root upload");
    check(cudaMemcpy(backend.brute_indices, identity.data(),
                     identity.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice),
          "GPU small-cloud linear-scan index upload");
  }
#endif
#ifdef GCVO_GPU_WARM_WARP_CAPPED
  if (backend.expanded_stride == 129) {
    int device = 0, multiprocessors = 0, active_blocks = 0;
    check(cudaGetDevice(&device), "GPU bounded warm-query current device");
    check(cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device),
          "GPU bounded warm-query SM count");
    check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks,
          warm_warp_capped::refresh_kernel<kUseHeapHole, 4>, 128, 0),
          "GPU bounded warm-query occupancy capacity");
    if (multiprocessors <= 0 || active_blocks <= 0 ||
        multiprocessors > std::numeric_limits<int>::max() / active_blocks)
      throw std::runtime_error("invalid hardware capacity for bounded warm-query launch");
    backend.warm_cooperative_maximum_blocks = multiprocessors * active_blocks;
  }
#endif
  backend.host_queries.resize(maximum_queries);
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
  if (backend.expanded_stride > 0) {
    int device=0,multiprocessors=0,active_blocks=0;
    check(cudaGetDevice(&device),"GPU queued refresh device");
    check(cudaDeviceGetAttribute(&multiprocessors,cudaDevAttrMultiProcessorCount,device),
          "GPU queued refresh SM count");
    auto capacity=[&](auto retained) {
      check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active_blocks,
          ordered_refresh::warm_kernel<decltype(retained)::value,kUseHeapHole,4>,128,0),
          "GPU queued refresh resident blocks");
    };
    if (backend.expanded_stride==9)capacity(std::integral_constant<int,9>{});
    else if (backend.expanded_stride<=33)capacity(std::integral_constant<int,33>{});
    else if (backend.expanded_stride<=65)capacity(std::integral_constant<int,65>{});
    else capacity(std::integral_constant<int,129>{});
    if (multiprocessors<=0 || active_blocks<=0 ||
        multiprocessors>std::numeric_limits<int>::max()/active_blocks)
      throw std::runtime_error("invalid queued refresh hardware capacity");
    backend.queued_refresh_maximum_blocks=multiprocessors*active_blocks;
  }
#endif
  backend.batch.indices.resize(result_capacity);
  backend.batch.squared_distances.resize(result_capacity);
}

ExactKnnTree::~ExactKnnTree() = default;

void ExactKnnTree::allow_exchangeable_prefix(bool enabled) {
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
  impl_->exchangeable_prefix = enabled;
#else
  if (enabled) throw std::logic_error("exchangeable top-K prefix was not compiled");
#endif
}

const KnnBatch& ExactKnnTree::search(
    const std::vector<Eigen::Vector4d>& queries, int neighbors) {
  Impl& backend = *impl_;
  backend.search_device(queries, neighbors);
  if (queries.empty()) return backend.batch;
  const std::size_t results = queries.size() *
      static_cast<std::size_t>(neighbors);
  check(cudaMemcpy(backend.batch.indices.data(), backend.result_indices,
                   results * sizeof(std::uint32_t), cudaMemcpyDeviceToHost),
        "GPU KNN index download");
  check(cudaMemcpy(backend.batch.squared_distances.data(),
                   backend.result_distances, results * sizeof(double),
                   cudaMemcpyDeviceToHost), "GPU KNN distance download");
  int failures = 0;
  check(cudaMemcpy(&failures, backend.failure_count, sizeof(int),
                   cudaMemcpyDeviceToHost), "GPU traversal check");
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  backend.failure_zero_confirmed = failures == 0;
#endif
  if (failures != 0)
    throw std::runtime_error("GPU exact-KNN traversal stack overflow");
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
  int mismatches = 0;
  check(cudaMemcpy(&mismatches, backend.mismatch_count, sizeof(int),
                   cudaMemcpyDeviceToHost), "GPU public neighbor oracle check");
  if (mismatches)
    throw std::runtime_error("GPU public certified search changed native ordered neighbors");
#endif
  return backend.batch;
}

namespace {

struct GpuPointCovariance {
  double4 point;
  double covariance[9];  // Row-major 3x3.
};
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
#include "detail/gpu_support_safe_radius_20261006.cuh"
#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
#if !defined(GCVO_GPU_SUPPORT_SAFE_PACKET_20261006)
#error "retained support witnesses require the validated pinned packet backend"
#endif
#include "detail/gpu_support_safe_retained_20261006.cuh"
#endif
#endif

#ifdef GCVO_GPU_POINT_COV_SOA_20261004
// A read-only field-major COPY of the original bits, not a component table.
// Keep all nine covariance fields: rotation-rounding asymmetry is preserved.
__device__ __forceinline__ GpuPointCovariance load_point_cov_soa_20261004(
    const GpuPointCovariance* original, const double* fields, int count, int index) {
  if (!fields) return original[index];
  GpuPointCovariance result;
  result.point=make_double4(__ldg(fields+index),__ldg(fields+count+index),
      __ldg(fields+2*count+index),__ldg(fields+3*count+index));
  for (int field=0;field<9;++field)
    result.covariance[field]=__ldg(fields+(field+4)*count+index);
  return result;
}

__device__ __forceinline__ void store_point_cov_soa_20261004(
    double* fields,int count,int index,const GpuPointCovariance& point) {
  if (!fields) return;
  fields[index]=point.point.x;fields[count+index]=point.point.y;
  fields[2*count+index]=point.point.z;fields[3*count+index]=point.point.w;
  for (int field=0;field<9;++field)
    fields[(field+4)*count+index]=point.covariance[field];
}
#endif

struct GpuMovingPose {
  double4 point;
  double covariance[9];  // Row-major 3x3.
  double jacobian[18];   // Row-major 3x6.
};

struct GpuRigidPose {
  double rotation[9];  // Row-major 3x3.
  double translation[3];
};

template <bool PrepareWorld = true, bool PrepareFixedQueries = true, bool PrepareProposalGuards = false>
__global__ void v3_prepare_pose_kernel(
    const GpuPointCovariance* fixed, int fixed_count,
    const GpuPointCovariance* moving, int moving_count,
    GpuRigidPose pose, GpuMovingPose* moving_pose,
    double4* forward_queries, double4* reverse_queries
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
    , GpuPointCovariance* fixed_body
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    , double* fixed_body_fields=nullptr
#endif
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
    , int* forward_proposal_guard=nullptr,int* reverse_proposal_guard=nullptr,
    int forward_guard_ints=1
#endif
    ) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  if constexpr(PrepareProposalGuards)if(index==0) {
    // Only auxiliary ints AFTER original failure status. Both body streams
    // already wait for the pose_event recorded after THIS complete kernel.
    for(int i=0;i<forward_guard_ints;++i)forward_proposal_guard[i]=0;
    *reverse_proposal_guard=0;
  }
#else
  static_assert(!PrepareProposalGuards,"pose guard preparation was not compiled");
#endif
  if (index < moving_count) {
    const GpuPointCovariance original = moving[index];
    GpuMovingPose output{};
    const double point[3] = {
        original.point.x, original.point.y, original.point.z};
    double transformed[3];
    for (int row = 0; row < 3; ++row) {
      transformed[row] = pose.translation[row] * original.point.w;
      for (int column = 0; column < 3; ++column)
        transformed[row] += pose.rotation[row * 3 + column] * point[column];
    }
    output.point = make_double4(
        transformed[0], transformed[1], transformed[2], original.point.w);
    if constexpr (PrepareWorld) {
    double rotated_left[9];
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += pose.rotation[row * 3 + inner] *
                   original.covariance[inner * 3 + column];
        rotated_left[row * 3 + column] = value;
      }
    }
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += rotated_left[row * 3 + inner] *
                   pose.rotation[column * 3 + inner];
        output.covariance[row * 3 + column] = value;
      }
    }
    const double skew[9] = {
        0.0, -point[2], point[1],
        point[2], 0.0, -point[0],
        -point[1], point[0], 0.0};
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += pose.rotation[row * 3 + inner] *
                   skew[inner * 3 + column];
        output.jacobian[row * 6 + column] = value;
        output.jacobian[row * 6 + 3 + column] =
            -pose.rotation[row * 3 + column];
      }
    }
    moving_pose[index] = output;
    }
    forward_queries[index] = output.point;
  }
  if (index < fixed_count) {
    const double4 point = fixed[index].point;
    const double shifted[3] = {
        point.x - pose.translation[0] * point.w,
        point.y - pose.translation[1] * point.w,
        point.z - pose.translation[2] * point.w};
    double inverse[3];
    for (int row = 0; row < 3; ++row) {
      inverse[row] = 0.0;
      for (int column = 0; column < 3; ++column)
        inverse[row] += pose.rotation[column * 3 + row] * shifted[column];
    }
    if constexpr (PrepareFixedQueries)
      reverse_queries[index] = make_double4(inverse[0], inverse[1], inverse[2], point.w);
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
    GpuPointCovariance body{};
    if constexpr (PrepareFixedQueries) body.point = reverse_queries[index];
    else body.point = make_double4(inverse[0], inverse[1], inverse[2], point.w);
    double rotated_left[9];
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += pose.rotation[inner * 3 + row] *
                   fixed[index].covariance[inner * 3 + column];
        rotated_left[row * 3 + column] = value;
      }
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += rotated_left[row * 3 + inner] *
                   pose.rotation[inner * 3 + column];
        body.covariance[row * 3 + column] = value;
      }
    fixed_body[index] = body;
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    store_point_cov_soa_20261004(fixed_body_fields,fixed_count,index,body);
#endif
#endif
  }
}

#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
__global__ void coarse_rotate_scatter_20261005(
    const double* scatter, int count, GpuRigidPose pose, double* body_scatter) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count) return;
  double left[9];
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      double value = 0.0;
      for (int k = 0; k < 3; ++k)
        value += pose.rotation[3*k+r] * scatter[9*i+3*k+c];
      left[3*r+c] = value;
    }
  for (int r = 0; r < 3; ++r)
    for (int c = 0; c < 3; ++c) {
      double value = 0.0;
      for (int k = 0; k < 3; ++k) value += left[3*r+k] * pose.rotation[3*k+c];
      body_scatter[9*i+3*r+c] = value;
    }
}

__device__ double coarse_determinant_20261005(const double* c) {
  return c[0]*(c[4]*c[8]-c[5]*c[7]) - c[1]*(c[3]*c[8]-c[5]*c[6])
       + c[2]*(c[3]*c[7]-c[4]*c[6]);
}
#endif

#ifdef GCVO_GPU_INVERSE_GUARD_COLLECT_20261004
#include "detail/gpu_inverse_guard_collect.cuh"
#endif
#ifdef GCVO_GPU_INTEGER_PRECISION_MUL_20261004
#ifdef GCVO_GPU_INVERSE_GUARD_COLLECT_20261004
#error "select one inverse implementation"
#endif
#include "detail/gpu_integer_precision_mul_20261004.cuh"
#endif
#ifdef GCVO_GPU_PREPARED_INTEGER_PRECISION_20261004
#if defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004) || defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004) || defined(GCVO_GPU_INTEGER_COFACTOR_FMA_20261004)
#error "select one inverse implementation"
#endif
#include "detail/gpu_prepared_precision_mul_20261004.cuh"
#endif
#ifdef GCVO_GPU_INTEGER_COFACTOR_FMA_20261004
#if defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004) || defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004)
#error "select one inverse implementation"
#endif
#include "detail/gpu_integer_cofactor_fma_20261004.cuh"
#endif
#ifdef GCVO_GPU_EXACT_SYMMETRIC_INVERSE_20261004
#if defined(GCVO_GPU_PREPARED_INTEGER_PRECISION_20261004) || \
    defined(GCVO_GPU_INTEGER_COFACTOR_FMA_20261004) || \
    defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004) || \
    defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004)
#error "exact symmetric inverse requires the original native inverse fallback"
#endif
#include "detail/gpu_symmetric_inverse_20261004.cuh"
#endif
#ifdef GCVO_GPU_HARDWARE_SEED_INVERSE_20261004
#if defined(GCVO_GPU_EXACT_SYMMETRIC_INVERSE_20261004) || defined(GCVO_GPU_PREPARED_INTEGER_PRECISION_20261004) || defined(GCVO_GPU_INTEGER_COFACTOR_FMA_20261004) || defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004) || defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004)
#error "hardware reciprocal experiment requires the original native inverse"
#endif
#include "detail/gpu_hardware_seed_reciprocal_20261004.cuh"
#endif
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
#include "detail/gpu_input_bounded_inverse_20261004.cuh"
__device__ bool inverse3(const double covariance[9], double precision[9],bool prepared_bound=false) {
  return input_bounded_inverse_20261004::inverse3(covariance,precision,prepared_bound);
}
#else
__device__ bool inverse3(const double covariance[9], double precision[9]) {
#ifdef GCVO_GPU_EXACT_SYMMETRIC_INVERSE_20261004
  if (symmetric_inverse_20261004::eligible(covariance))
    return symmetric_inverse_20261004::inverse3(covariance,precision);
#endif
#ifdef GCVO_GPU_PREPARED_INTEGER_PRECISION_20261004
  return prepared_precision_mul_20261004::inverse3(covariance,precision);
#elif defined(GCVO_GPU_INTEGER_COFACTOR_FMA_20261004)
  return integer_cofactor_fma_20261004::inverse3(covariance,precision);
#elif defined(GCVO_GPU_INTEGER_PRECISION_MUL_20261004)
  return integer_precision_mul_20261004::inverse3(covariance,precision);
#elif defined(GCVO_GPU_INVERSE_GUARD_COLLECT_20261004)
  return inverse_guard_collect::inverse3(covariance,precision);
#else
  const double a = covariance[0], b = covariance[1], c = covariance[2];
  const double d = covariance[3], e = covariance[4], f = covariance[5];
  const double g = covariance[6], h = covariance[7], i = covariance[8];
  const double c00 = e * i - f * h;
  const double c01 = f * g - d * i;
  const double c02 = d * h - e * g;
  const double determinant = a * c00 + b * c01 + c * c02;
  if (determinant == 0.0 || !isfinite(determinant)) return false;
#ifdef GCVO_GPU_HARDWARE_SEED_INVERSE_20261004
  const double reciprocal = hardware_seed_reciprocal_20261004::reciprocal(determinant);
#else
  const double reciprocal = 1.0 / determinant;
#endif
  precision[0] = c00 * reciprocal;
  precision[1] = (c * h - b * i) * reciprocal;
  precision[2] = (b * f - c * e) * reciprocal;
  precision[3] = c01 * reciprocal;
  precision[4] = (a * i - c * g) * reciprocal;
  precision[5] = (c * d - a * f) * reciprocal;
  precision[6] = c02 * reciprocal;
  precision[7] = (b * g - a * h) * reciprocal;
  precision[8] = (a * e - b * d) * reciprocal;
  for (int element = 0; element < 9; ++element)
    if (!isfinite(precision[element])) return false;
  return true;
#endif
}
#endif  // GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004

#include "detail/endpoint_evidence_gpu_full_kitti_20261010/energy.cuh"
__global__ void v3_query_system_kernel(
    const GpuPointCovariance* fixed,
    const GpuMovingPose* moving_pose,
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
    const GpuPointCovariance* moving_raw,
#endif
    int fixed_count,
    int moving_count,
    const std::uint32_t* candidate_indices,
    const double* candidate_distances,
    int query_count,
    bool query_moving,
    V3KernelParameters parameters,
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
    GpuRigidPose pose,
#endif
    GpuQuerySystem* output
#ifdef GCVO_GPU_ENERGY_TRIAL
    , bool energy_only
#endif
    ) {
  const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (query_index >= query_count) return;
  GpuQuerySystem result{};
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
  // The component Gauss--Newton matrix is symmetric. Accumulate its 21
  // independent entries instead of doing 36 products for every candidate.
  double packed_hessian[21]{};
#endif
#ifdef GCVO_GPU_POSTERIOR_CURVATURE
  // The observed mixture Hessian is the expected component Hessian minus
  // Cov_p(component gradient) / temperature. The base evaluator deliberately
  // omits this term; this guarded solver experiment leaves value/gradient
  // unchanged and tests whether the missing curvature causes tiny steps.
  double gradient_second_moment[21]{};
#endif
  const bool has_outlier = isfinite(parameters.outlier_energy);
  double minimum = has_outlier ? parameters.outlier_energy : INFINITY;
  double partition = has_outlier ? 1.0 : 0.0;
  int components = 0;
  int accepted_rank = 0;
  const int stride = parameters.neighbors + 1;
  const int base = query_index * stride;
  for (int rank = 0; rank < parameters.neighbors; ++rank) {
    const std::uint32_t candidate = candidate_indices[base + rank];
    if (candidate == kInvalidNode ||
        (query_moving ? candidate >= static_cast<std::uint32_t>(fixed_count)
                      : candidate >= static_cast<std::uint32_t>(moving_count)))
      continue;
    if (candidate_distances[base + rank] > parameters.maximum_squared)
      continue;
    const int current_accepted_rank = accepted_rank++;
    const int fixed_index = query_moving ? static_cast<int>(candidate)
                                         : query_index;
    const int moving_index = query_moving ? query_index
                                          : static_cast<int>(candidate);
    const GpuPointCovariance& fixed_point = fixed[fixed_index];
    const GpuMovingPose& moving_point = moving_pose[moving_index];
    const double residual[3] = {
        fixed_point.point.x - moving_point.point.x,
        fixed_point.point.y - moving_point.point.y,
        fixed_point.point.z - moving_point.point.z};
    double covariance[9];
    for (int element = 0; element < 9; ++element)
      covariance[element] = fixed_point.covariance[element] +
                            moving_point.covariance[element];
    covariance[0] += parameters.bandwidth_squared;
    covariance[4] += parameters.bandwidth_squared;
    covariance[8] += parameters.bandwidth_squared;
    double precision[9];
    if (!inverse3(covariance, precision)) continue;
    double whitened[3];
    for (int row = 0; row < 3; ++row)
      whitened[row] = precision[3 * row] * residual[0] +
                      precision[3 * row + 1] * residual[1] +
                      precision[3 * row + 2] * residual[2];
    double component_error = 0.5 *
        (residual[0] * whitened[0] + residual[1] * whitened[1] +
         residual[2] * whitened[2]);
    endpoint_evidence_gpu::Value evidence{};
    if(parameters.endpoint_evidence_mode) {
      evidence=endpoint_evidence_gpu::evaluate(fixed_point.covariance,
          moving_point.covariance,precision,residual,parameters.bandwidth_squared,
          parameters.endpoint_evidence_mode);
      component_error=evidence.energy;
    }
    const double radial_squared = residual[0] * residual[0] +
                                  residual[1] * residual[1] +
                                  residual[2] * residual[2];
    if (isfinite(parameters.compact_support_squared) &&
        current_accepted_rank >=
            static_cast<int>(parameters.compact_support_exempt_candidates)) {
      if (!(radial_squared < parameters.compact_support_squared)) continue;
      const double remaining = parameters.compact_support_squared -
                               radial_squared;
      component_error -= 2.0 * log(remaining /
                                   parameters.compact_support_squared);
      const double diagonal_addition = 4.0 / remaining;
      precision[0] += diagonal_addition;
      precision[4] += diagonal_addition;
      precision[8] += diagonal_addition;
    }
    if (parameters.radial_scale_squared > 0.0) {
      component_error += 2.0 * log1p(radial_squared /
                                     parameters.radial_scale_squared);
      const double diagonal_addition = 4.0 /
          (parameters.radial_scale_squared + radial_squared);
      precision[0] += diagonal_addition;
      precision[4] += diagonal_addition;
      precision[8] += diagonal_addition;
    }
    if (!isfinite(component_error)) continue;
#ifdef GCVO_GPU_ENERGY_TRIAL
    if (energy_only) {
      double weight = 1.0;
      if (component_error < minimum) {
        const double scale = isfinite(minimum)
            ? exp(-(minimum - component_error) / parameters.temperature)
            : 0.0;
        partition *= scale;
        minimum = component_error;
      } else {
        weight = exp(-(component_error - minimum) / parameters.temperature);
      }
      partition += weight;
      ++components;
      continue;
    }
#endif

    double precision_residual[3];
#ifndef GCVO_GPU_LOCAL_BLOCK_HESSIAN
    double precision_jacobian[18];
#endif
    for (int row = 0; row < 3; ++row) {
      precision_residual[row] = 0.0;
      for (int inner = 0; inner < 3; ++inner)
        precision_residual[row] +=
            precision[row * 3 + inner] * residual[inner];
#ifndef GCVO_GPU_LOCAL_BLOCK_HESSIAN
      for (int column = 0; column < 6; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += precision[row * 3 + inner] *
                   moving_point.jacobian[inner * 6 + column];
        precision_jacobian[row * 6 + column] = value;
      }
#endif
    }
    if(parameters.endpoint_evidence_mode)
      for(int axis=0;axis<3;++axis) precision_residual[axis]=evidence.force[axis];
    double component_gradient[6];
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
    double component_hessian[21];
#else
    double component_hessian[36];
#endif
    for (int row = 0; row < 6; ++row) {
      double gradient = 0.0;
      for (int inner = 0; inner < 3; ++inner)
        gradient += moving_point.jacobian[inner * 6 + row] *
                    precision_residual[inner];
      component_gradient[row] = gradient;
#ifndef GCVO_GPU_LOCAL_BLOCK_HESSIAN
      for (int column = 0;
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
           column <= row;
#else
           column < 6;
#endif
           ++column) {
        double hessian = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          hessian += moving_point.jacobian[inner * 6 + row] *
                     precision_jacobian[inner * 6 + column];
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
        component_hessian[row * (row + 1) / 2 + column] = hessian;
#else
        component_hessian[row * 6 + column] = hessian;
#endif
      }
#endif
    }
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
    // With right perturbations, J=[R[y]x, -R].  Form the local precision
    // Q=R^T P R once and use the skew structure for all 21 symmetric entries.
    // This is algebraically the same J^T P J; it avoids 36 independent
    // three-dimensional products per candidate.
    const double4 local_point = moving_raw[moving_index].point;
    const double x = local_point.x;
    const double y = local_point.y;
    const double z = local_point.z;
    double precision_rotation[9];
    double local_precision[9];
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += precision[row * 3 + inner] *
                   pose.rotation[inner * 3 + column];
        precision_rotation[row * 3 + column] = value;
      }
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column) {
        double value = 0.0;
        for (int inner = 0; inner < 3; ++inner)
          value += pose.rotation[inner * 3 + row] *
                   precision_rotation[inner * 3 + column];
        local_precision[row * 3 + column] = value;
      }
    double precision_skew[9];
    for (int row = 0; row < 3; ++row) {
      precision_skew[row * 3] =
          z * local_precision[row * 3 + 1] -
          y * local_precision[row * 3 + 2];
      precision_skew[row * 3 + 1] =
          -z * local_precision[row * 3] +
          x * local_precision[row * 3 + 2];
      precision_skew[row * 3 + 2] =
          y * local_precision[row * 3] -
          x * local_precision[row * 3 + 1];
    }
    for (int row = 0; row < 6; ++row)
      for (int column = 0; column <= row; ++column) {
        double value;
        if (row < 3) {
          value = row == 0
              ? z * precision_skew[3 + column] -
                    y * precision_skew[6 + column]
              : row == 1
                  ? -z * precision_skew[column] +
                        x * precision_skew[6 + column]
                  : y * precision_skew[column] -
                        x * precision_skew[3 + column];
        } else if (column < 3) {
          value = -precision_skew[(row - 3) * 3 + column];
        } else {
          value = local_precision[(row - 3) * 3 + column - 3];
        }
        component_hessian[row * (row + 1) / 2 + column] = value;
      }
#endif
#ifdef GCVO_GPU_EXACT_COVARIANCE_GRADIENT
    if(parameters.endpoint_evidence_mode)
      for(int axis=0;axis<3;++axis) for(int row=0;row<3;++row)
        component_gradient[axis]+=pose.rotation[3*row+axis]*evidence.torque[row];
#endif

    double weight = 1.0;
    if (component_error < minimum) {
      const double scale = isfinite(minimum)
          ? exp(-(minimum - component_error) / parameters.temperature)
          : 0.0;
      partition *= scale;
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
      for (int element = 0; element < 21; ++element)
        packed_hessian[element] *= scale;
#else
      for (int element = 0; element < 36; ++element)
        result.hessian[element] *= scale;
#endif
      for (int element = 0; element < 6; ++element)
        result.gradient[element] *= scale;
#ifdef GCVO_GPU_POSTERIOR_CURVATURE
      for (int element = 0; element < 21; ++element)
        gradient_second_moment[element] *= scale;
#endif
      minimum = component_error;
    } else {
      weight = exp(-(component_error - minimum) / parameters.temperature);
    }
    partition += weight;
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
    for (int element = 0; element < 21; ++element)
      packed_hessian[element] += weight * component_hessian[element];
#else
    for (int element = 0; element < 36; ++element)
      result.hessian[element] += weight * component_hessian[element];
#endif
    for (int element = 0; element < 6; ++element)
      result.gradient[element] += weight * component_gradient[element];
#ifdef GCVO_GPU_POSTERIOR_CURVATURE
    for (int row = 0; row < 6; ++row)
      for (int column = 0; column <= row; ++column)
        gradient_second_moment[row * (row + 1) / 2 + column] +=
            weight * component_gradient[row] * component_gradient[column];
#endif
    ++components;
  }
  if (components > 0 && partition > 0.0) {
    const double reciprocal = 1.0 / partition;
#ifdef GCVO_GPU_SYMMETRIC_HESSIAN
    for (int row = 0; row < 6; ++row) {
      for (int column = 0; column <= row; ++column) {
        const double value =
            packed_hessian[row * (row + 1) / 2 + column] * reciprocal;
        result.hessian[row * 6 + column] = value;
        result.hessian[column * 6 + row] = value;
      }
    }
#else
    for (int element = 0; element < 36; ++element)
      result.hessian[element] *= reciprocal;
#endif
    for (int element = 0; element < 6; ++element)
      result.gradient[element] *= reciprocal;
#ifdef GCVO_GPU_POSTERIOR_CURVATURE
    for (int row = 0; row < 6; ++row) {
      for (int column = 0; column <= row; ++column) {
        const double mean_second =
            gradient_second_moment[row * (row + 1) / 2 + column] * reciprocal;
        const double missing_information =
            (mean_second - result.gradient[row] * result.gradient[column]) /
            parameters.temperature;
        result.hessian[row * 6 + column] -= missing_information;
        if (column != row)
          result.hessian[column * 6 + row] -= missing_information;
      }
    }
#endif
    result.error = minimum - parameters.temperature *
        log(partition / static_cast<double>(components + (has_outlier ? 1 : 0)));
    result.valid = 1;
  }
  output[query_index] = result;
}

#include "detail/fp_kernel_sum_ablation_20261023/shared_kernel.cuh"

#ifdef GCVO_GPU_COARSE_COMPONENT_TILE
// Parallelize independent component evaluations, not the estimator. A warp
// computes 32 consecutive candidates, then one lane per system entry folds
// them in exactly the original rank order, including log-sum-exp rescalings.
// This avoids changing posterior sums to a tree reduction and preserves the
// accepted-rank convention before inverse/compact-support filtering.
struct GpuComponentTileEntry {
  double hessian[21];
  double gradient[6];
  double error;
  int valid;
};

__device__ void v3_tile_component(
    const GpuPointCovariance& fixed_point,
    const GpuMovingPose& moving_point,
    V3KernelParameters parameters, int accepted_rank,
    GpuComponentTileEntry& output) {
  output.valid = 0;
  const double residual[3] = {
      fixed_point.point.x - moving_point.point.x,
      fixed_point.point.y - moving_point.point.y,
      fixed_point.point.z - moving_point.point.z};
  double covariance[9];
  for (int element = 0; element < 9; ++element)
    covariance[element] = fixed_point.covariance[element] +
                          moving_point.covariance[element];
  covariance[0] += parameters.bandwidth_squared;
  covariance[4] += parameters.bandwidth_squared;
  covariance[8] += parameters.bandwidth_squared;
  double precision[9];
  if (!inverse3(covariance, precision)) return;
  double whitened[3];
  for (int row = 0; row < 3; ++row)
    whitened[row] = precision[3 * row] * residual[0] +
                    precision[3 * row + 1] * residual[1] +
                    precision[3 * row + 2] * residual[2];
  double component_error = 0.5 *
      (residual[0] * whitened[0] + residual[1] * whitened[1] +
       residual[2] * whitened[2]);
  const double radial_squared = residual[0] * residual[0] +
                                residual[1] * residual[1] +
                                residual[2] * residual[2];
  if (isfinite(parameters.compact_support_squared) &&
      accepted_rank >=
          static_cast<int>(parameters.compact_support_exempt_candidates)) {
    if (!(radial_squared < parameters.compact_support_squared)) return;
    const double remaining = parameters.compact_support_squared - radial_squared;
    component_error -= 2.0 * log(remaining / parameters.compact_support_squared);
    const double diagonal_addition = 4.0 / remaining;
    precision[0] += diagonal_addition;
    precision[4] += diagonal_addition;
    precision[8] += diagonal_addition;
  }
  if (parameters.radial_scale_squared > 0.0) {
    component_error += 2.0 * log1p(radial_squared / parameters.radial_scale_squared);
    const double diagonal_addition =
        4.0 / (parameters.radial_scale_squared + radial_squared);
    precision[0] += diagonal_addition;
    precision[4] += diagonal_addition;
    precision[8] += diagonal_addition;
  }
  if (!isfinite(component_error)) return;
  double precision_residual[3];
  double precision_jacobian[18];
  for (int row = 0; row < 3; ++row) {
    precision_residual[row] = 0.0;
    for (int inner = 0; inner < 3; ++inner)
      precision_residual[row] += precision[row * 3 + inner] * residual[inner];
    for (int column = 0; column < 6; ++column) {
      double value = 0.0;
      for (int inner = 0; inner < 3; ++inner)
        value += precision[row * 3 + inner] *
                 moving_point.jacobian[inner * 6 + column];
      precision_jacobian[row * 6 + column] = value;
    }
  }
  for (int row = 0; row < 6; ++row) {
    double gradient = 0.0;
    for (int inner = 0; inner < 3; ++inner)
      gradient += moving_point.jacobian[inner * 6 + row] * precision_residual[inner];
    output.gradient[row] = gradient;
    for (int column = 0; column <= row; ++column) {
      double hessian = 0.0;
      for (int inner = 0; inner < 3; ++inner)
        hessian += moving_point.jacobian[inner * 6 + row] *
                   precision_jacobian[inner * 6 + column];
      output.hessian[row * (row + 1) / 2 + column] = hessian;
    }
  }
  output.error = component_error;
  output.valid = 1;
}

constexpr int kComponentTileWarps = 4;
__global__ void v3_tiled_query_system_kernel(
    const GpuPointCovariance* fixed, const GpuMovingPose* moving_pose,
    int fixed_count, int moving_count,
    const std::uint32_t* candidate_indices, const double* candidate_distances,
    int query_count, bool query_moving, V3KernelParameters parameters,
    GpuQuerySystem* output) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x / 32;
  const int query = blockIdx.x * kComponentTileWarps + warp;
  // Each warp exits as a whole; every later warp sync uses all 32 lanes.
  if (query >= query_count) return;
  __shared__ GpuComponentTileEntry tiles[kComponentTileWarps][32];
  const int base = query * (parameters.neighbors + 1);
  // Each lane owns one scalar; candidate reduction stays serial in rank,
  // but the 21 Hessian and six gradient accumulations run cooperatively.
  double accumulated = 0.0;
  const bool has_outlier = isfinite(parameters.outlier_energy);
  double minimum = has_outlier ? parameters.outlier_energy : INFINITY;
  double partition = has_outlier ? 1.0 : 0.0;
#ifndef GCVO_GPU_COARSE_COMPONENT_FLAT_LSE
  int accepted_before = 0;
#endif
  int components = 0;
#ifdef GCVO_GPU_COARSE_COMPONENT_FLAT_LSE
  // Same finite mixture in two passes: first determine its minimum, then
  // evaluate independent exponentials. Scalar moments still fold in rank
  // order. This removes serial running-minimum rescaling but changes floating
  // association; it therefore requires fixed-pose and full-output regression.
  const std::uint32_t candidate = lane < parameters.neighbors
      ? candidate_indices[base + lane] : kInvalidNode;
  const bool accepted = candidate != kInvalidNode &&
      candidate < static_cast<std::uint32_t>(
          query_moving ? fixed_count : moving_count) &&
      !(candidate_distances[base + lane] > parameters.maximum_squared);
  const unsigned int accepted_mask = __ballot_sync(0xffffffff, accepted);
  tiles[warp][lane].valid = 0;
  if (accepted) {
    const int fixed_index = query_moving ? static_cast<int>(candidate) : query;
    const int moving_index = query_moving ? query : static_cast<int>(candidate);
    v3_tile_component(fixed[fixed_index], moving_pose[moving_index], parameters,
                      __popc(accepted_mask & ((1u << lane) - 1u)),
                      tiles[warp][lane]);
  }
  __syncwarp();
  double local_minimum = tiles[warp][lane].valid
      ? fmin(minimum, tiles[warp][lane].error) : minimum;
  for (int offset = 16; offset > 0; offset >>= 1)
    local_minimum = fmin(local_minimum,
                        __shfl_down_sync(0xffffffff, local_minimum, offset));
  minimum = __shfl_sync(0xffffffff, local_minimum, 0);
  const double weight = tiles[warp][lane].valid
      ? exp(-(tiles[warp][lane].error - minimum) / parameters.temperature) : 0.0;
  tiles[warp][lane].error = weight;
  if (lane == 0)
    partition = has_outlier
        ? exp(-(parameters.outlier_energy - minimum) / parameters.temperature) : 0.0;
  __syncwarp();
  for (int offset = 0; offset < parameters.neighbors; ++offset) {
    const GpuComponentTileEntry& entry = tiles[warp][offset];
    if (!entry.valid) continue;
    if (lane == 0) {
      partition += entry.error;
      ++components;
    }
    if (lane < 27) {
      const double value = lane < 21 ? entry.hessian[lane] : entry.gradient[lane - 21];
      accumulated += entry.error * value;
    }
  }
#else
  for (int first = 0; first < parameters.neighbors; first += 32) {
    const int rank = first + lane;
    const std::uint32_t candidate = rank < parameters.neighbors
        ? candidate_indices[base + rank] : kInvalidNode;
    const bool accepted = candidate != kInvalidNode &&
        candidate < static_cast<std::uint32_t>(
            query_moving ? fixed_count : moving_count) &&
        !(candidate_distances[base + rank] > parameters.maximum_squared);
    const unsigned int accepted_mask = __ballot_sync(0xffffffff, accepted);
    const unsigned int earlier_lanes = (1u << lane) - 1u;
    tiles[warp][lane].valid = 0;
    if (accepted) {
      const int fixed_index = query_moving ? static_cast<int>(candidate) : query;
      const int moving_index = query_moving ? query : static_cast<int>(candidate);
      v3_tile_component(fixed[fixed_index], moving_pose[moving_index], parameters,
                        accepted_before + __popc(accepted_mask & earlier_lanes),
                        tiles[warp][lane]);
    }
    __syncwarp();
    for (int offset = 0; offset < min(32, parameters.neighbors - first); ++offset) {
      const GpuComponentTileEntry& entry = tiles[warp][offset];
      if (!entry.valid) continue;
      double scale = 1.0;
      double weight = 1.0;
      int rescale = 0;
      if (lane == 0) {
        if (entry.error < minimum) {
          scale = isfinite(minimum)
              ? exp(-(minimum - entry.error) / parameters.temperature) : 0.0;
          partition *= scale;
          minimum = entry.error;
          rescale = 1;
        } else {
          weight = exp(-(entry.error - minimum) / parameters.temperature);
        }
        partition += weight;
        ++components;
      }
      rescale = __shfl_sync(0xffffffff, rescale, 0);
      scale = __shfl_sync(0xffffffff, scale, 0);
      weight = __shfl_sync(0xffffffff, weight, 0);
      if (lane < 27) {
        if (rescale) accumulated *= scale;
        const double value = lane < 21 ? entry.hessian[lane] : entry.gradient[lane - 21];
        accumulated += weight * value;
      }
    }
    __syncwarp();  // Finish all scalar folds before reusing the shared tile.
    accepted_before += __popc(accepted_mask);
  }
#endif
  const int valid = __shfl_sync(0xffffffff, components > 0 && partition > 0.0, 0);
  double reciprocal = 0.0;
  if (lane == 0 && valid) reciprocal = 1.0 / partition;
  reciprocal = __shfl_sync(0xffffffff, reciprocal, 0);
  const double value = valid ? accumulated * reciprocal : 0.0;
  if (lane < 21) {
    const int row = lane >= 15 ? 5 : lane >= 10 ? 4 : lane >= 6 ? 3 :
                    lane >= 3 ? 2 : lane >= 1 ? 1 : 0;
    const int column = lane - row * (row + 1) / 2;
    output[query].hessian[row * 6 + column] = value;
    if (row != column) output[query].hessian[column * 6 + row] = value;
  } else if (lane < 27) {
    output[query].gradient[lane - 21] = value;
  }
  if (lane == 0) {
    output[query].error = valid ? minimum - parameters.temperature *
        log(partition / static_cast<double>(components + (has_outlier ? 1 : 0))) : 0.0;
    output[query].valid = valid;
  }
}
#endif

#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
#ifdef GCVO_GPU_BOUNDED_LSE_REFERENCE_20261004
#if defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION) || defined(GCVO_GPU_ENERGY_TRIAL) || \
    defined(GCVO_GPU_BODY_COMPONENT_SOA) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
    defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || \
    defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_FIELD_SCATTER)
#error "bounded exponent reference currently covers the plain serial body fold"
#endif
#include "detail/gpu_bounded_lse_reference_20261004.cuh"
#endif
#ifdef GCVO_GPU_BODY_TWO_WARP_BLOCKS_20261004
// A bounded migration of launch geometry to dense inputs. Query ownership,
// the serial candidate fold and downstream query-order reduction stay native.
constexpr int kBodyQueryThreads = 64;
#elif defined(GCVO_GPU_BODY_QUERY_THREADS)
constexpr int kBodyQueryThreads = GCVO_GPU_BODY_QUERY_THREADS;
#else
constexpr int kBodyQueryThreads = 128;
#endif
static_assert(kBodyQueryThreads >= 32 && kBodyQueryThreads <= 256 &&
              kBodyQueryThreads % 32 == 0, "body workers require whole warp blocks");
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
static_assert(kBodyQueryThreads == 32, "register block folding requires original 32-query groups");
#include "detail/gpu_fused_body_reduce_20261004.cuh"
#endif
// Coordinate factorization of the *frozen* component normal equations:
// P_b=R^T P R, r_b=R^T r, J_b=[[y]x,-I]. No new covariance-gradient terms
// are introduced. For a moving query J_b is common to all its components,
// so accumulate E[P_b] and E[P_b r_b], then contract with J_b only once.
__device__ void body_normal_hessian(
    const double precision[9], const double4& point, double hessian[21]) {
  const double x = point.x, y = point.y, z = point.z;
  double precision_skew[9];
  for (int row = 0; row < 3; ++row) {
    precision_skew[row * 3] =
        z * precision[row * 3 + 1] - y * precision[row * 3 + 2];
    precision_skew[row * 3 + 1] =
        -z * precision[row * 3] + x * precision[row * 3 + 2];
    precision_skew[row * 3 + 2] =
        y * precision[row * 3] - x * precision[row * 3 + 1];
  }
  for (int row = 0; row < 6; ++row)
    for (int column = 0; column <= row; ++column) {
      double value;
      if (row < 3) {
        value = row == 0
            ? z * precision_skew[3 + column] - y * precision_skew[6 + column]
            : row == 1
                ? -z * precision_skew[column] + x * precision_skew[6 + column]
                : y * precision_skew[column] - x * precision_skew[3 + column];
      } else if (column < 3) {
        value = -precision_skew[(row - 3) * 3 + column];
      } else {
        value = precision[(row - 3) * 3 + column - 3];
      }
      hessian[row * (row + 1) / 2 + column] = value;
    }
}

__device__ void body_normal_gradient(
    const double vector[3], const double4& point, double gradient[6]) {
  gradient[0] = point.z * vector[1] - point.y * vector[2];
  gradient[1] = -point.z * vector[0] + point.x * vector[2];
  gradient[2] = point.y * vector[0] - point.x * vector[1];
  for (int axis = 0; axis < 3; ++axis) gradient[3 + axis] = -vector[axis];
}

#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
// Only an auxiliary local model. Pair inversion, residual, force, posterior
// and all weighting/reductions stay FP64. The guard is paid by every call.
__device__ __forceinline__ void float_proposal_hessian_20261006(
    const double precision[9],const double4& point,double hessian[21]) {
  bool bounded=fabs(point.x)<=1e4 && fabs(point.y)<=1e4 && fabs(point.z)<=1e4;
  for(int i=0;i<9;++i) {
    const double magnitude=fabs(precision[i]);
    bounded=bounded && magnitude<=1e20 && (magnitude==0. || magnitude>=1e-20);
  }
  if(!bounded){body_normal_hessian(precision,point,hessian);return;}
  const float x=static_cast<float>(point.x),y=static_cast<float>(point.y),z=static_cast<float>(point.z);
  float P[9],PS[9];for(int i=0;i<9;++i)P[i]=static_cast<float>(precision[i]);
  for(int row=0;row<3;++row) {
    PS[3*row]=z*P[3*row+1]-y*P[3*row+2];
    PS[3*row+1]=-z*P[3*row]+x*P[3*row+2];
    PS[3*row+2]=y*P[3*row]-x*P[3*row+1];
  }
  for(int row=0;row<6;++row)for(int col=0;col<=row;++col) {
    float value;
    if(row<3)value=row==0 ? z*PS[3+col]-y*PS[6+col] :
        row==1 ? -z*PS[col]+x*PS[6+col] : y*PS[col]-x*PS[3+col];
    else if(col<3)value=-PS[(row-3)*3+col];
    else value=P[(row-3)*3+col-3];
    hessian[row*(row+1)/2+col]=static_cast<double>(value);
  }
}
#endif

#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
// No per-component float->double conversion or FP64 auxiliary accumulation.
// Unsafe reverse provisional normals never escape: wrapper pays complete FULL.
// Forward's one contraction can instead recompute its whole query exactly.
template<bool BitDomainGuard=false>
__device__ __forceinline__ bool float_proposal_rankfold_hessian_20261006(
    const double precision[9],const double4& point,float hessian[21],int* unsafe) {
  bool bounded=false;
#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
  if constexpr(BitDomainGuard) {
    // Actual ORIGINAL binary64 arguments, never a prevalidated surrogate.
    bounded=detail::float_point_bits_safe_20261006(static_cast<std::uint64_t>(__double_as_longlong(point.x))) &
        detail::float_point_bits_safe_20261006(static_cast<std::uint64_t>(__double_as_longlong(point.y))) &
        detail::float_point_bits_safe_20261006(static_cast<std::uint64_t>(__double_as_longlong(point.z)));
    for(int i=0;i<9;++i)
      bounded=bounded & detail::float_precision_bits_safe_20261006(
          static_cast<std::uint64_t>(__double_as_longlong(precision[i])));
  }else
#else
  static_assert(!BitDomainGuard,"bit-domain guard was not compiled");
#endif
  {
  bounded=fabs(point.x)<=1e4 && fabs(point.y)<=1e4 && fabs(point.z)<=1e4;
  for(int i=0;i<9;++i) {
    const double a=fabs(precision[i]);
    bounded=bounded && a<=1e20 && (a==0. || a>=1e-20);
  }
  }
  if(!bounded){atomicExch(unsafe,1);for(int i=0;i<21;++i)hessian[i]=0.f;return false;}
  const float x=static_cast<float>(point.x),y=static_cast<float>(point.y),z=static_cast<float>(point.z);
  float P[9],PS[9];for(int i=0;i<9;++i)P[i]=static_cast<float>(precision[i]);
  for(int row=0;row<3;++row) {
    PS[3*row]=z*P[3*row+1]-y*P[3*row+2];
    PS[3*row+1]=-z*P[3*row]+x*P[3*row+2];
    PS[3*row+2]=y*P[3*row]-x*P[3*row+1];
  }
  for(int row=0;row<6;++row)for(int col=0;col<=row;++col) {
    float value;
    if(row<3)value=row==0 ? z*PS[3+col]-y*PS[6+col] :
        row==1 ? -z*PS[col]+x*PS[6+col] : y*PS[col]-x*PS[3+col];
    else if(col<3)value=-PS[(row-3)*3+col];
    else value=P[(row-3)*3+col-3];
    hessian[row*(row+1)/2+col]=value;
  }
  return true;
}
#endif

#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
#include "detail/gpu_anchored_affine_capture_20261006.cuh"
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
#include "detail/gpu_affine_component_table_20261006.cuh"
#ifdef GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006
#include "detail/gpu_affine_component_response_20261006.cuh"
#endif
#endif
#endif

#ifdef GCVO_GPU_CERTIFIED_FMA_NORMAL_20261004
#include "detail/gpu_certified_fma_normal_20261004.cuh"
#endif
#ifdef GCVO_GPU_FMA_FIELD_NORMAL_20261004
#if defined(GCVO_GPU_CERTIFIED_FMA_NORMAL_20261004) || defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL)
#error "field-local FMA requires the original standalone normal contraction"
#endif
#include "detail/gpu_fma_field_normal_20261004.cuh"
#endif
#ifdef GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004
#if defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) || defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL) || \
    defined(GCVO_GPU_FMA_FIELD_NORMAL_20261004) || defined(GCVO_GPU_CERTIFIED_FMA_NORMAL_20261004) || \
    defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
#error "deferred normal requires the original standalone full normal evaluator"
#endif
#include "detail/gpu_deferred_native_normal_20261004.cuh"
#endif

#if defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
    defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_FIELD_SCATTER)
struct GpuBodyWarpComponent {
  double precision[9];
  double force[3];
  double error;
  int valid;
};
#endif

#ifdef GCVO_GPU_REUSE_PRECISION_RESIDUAL
#ifdef GCVO_GPU_FINE_RANK4_20261005
#include "detail/gpu_fine_rank4_20261005.cuh"
#endif
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
#include "detail/gpu_compact_system_20261004.cuh"
#endif
template <bool QueryMoving, bool ReusePrecisionResidual = true,
          bool ReadComponentCache = false, bool PlainGaussian = false,
          bool ReadReciprocalComponents = false, bool ReadComponentSoA = false,
          bool EnergyOnly = false, bool ReplaySchedule = false,
          typename OutputSystem = GpuQuerySystem, bool FuseBlock = false,
          bool UnboundedCandidateDistances = false, bool StoreQueryPayload = true,
          bool CoarseMoment = false, int FixedNeighbors = 0, bool NativeScoreOnly = false,
          bool StoreAffineTable = false, bool ReuseFixedRotation = false,
          bool FloatProposalNormal = false, bool FloatProposalRankFold = false,
          bool FloatReverseBlockFold = false, bool FloatForwardBlockFold = false,
          bool TwoWarpPacket = false, bool BitDomainGuard = false,
          bool TangentCurvature = false>
#else
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
#include "detail/gpu_compact_system_20261004.cuh"
#endif
template <bool QueryMoving, bool ReusePrecisionResidual = false,
          bool ReadComponentCache = false, bool PlainGaussian = false,
          bool ReadReciprocalComponents = false, bool ReadComponentSoA = false,
          bool EnergyOnly = false, bool ReplaySchedule = false,
          typename OutputSystem = GpuQuerySystem, bool FuseBlock = false,
          bool UnboundedCandidateDistances = false, bool StoreQueryPayload = true,
          bool CoarseMoment = false, int FixedNeighbors = 0, bool NativeScoreOnly = false,
          bool StoreAffineTable = false, bool ReuseFixedRotation = false,
          bool FloatProposalNormal = false, bool FloatProposalRankFold = false,
          bool FloatReverseBlockFold = false, bool FloatForwardBlockFold = false,
          bool TwoWarpPacket = false, bool BitDomainGuard = false,
          bool TangentCurvature = false>
#endif
#ifdef GCVO_GPU_BODY_NOALIAS_20261004
#define FPN_BODY_NOALIAS_20261004 __restrict__
#else
#define FPN_BODY_NOALIAS_20261004
#endif
__global__ void v3_body_query_system_kernel(
    const GpuPointCovariance* FPN_BODY_NOALIAS_20261004 fixed_body,
    const GpuPointCovariance* FPN_BODY_NOALIAS_20261004 moving_raw,
    int fixed_count, int moving_count,
    const std::uint32_t* FPN_BODY_NOALIAS_20261004 candidate_indices,
    const double* FPN_BODY_NOALIAS_20261004 candidate_distances,
    int query_count, V3KernelParameters parameters,
    OutputSystem* FPN_BODY_NOALIAS_20261004 output
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
    , GpuBlockSystem* FPN_BODY_NOALIAS_20261004 block_output = nullptr,
    const double* FPN_BODY_NOALIAS_20261004 block_query_masses = nullptr,
    const int* FPN_BODY_NOALIAS_20261004 block_failure = nullptr
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    , const double* fixed_body_fields=nullptr, const double* moving_raw_fields=nullptr
#endif
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
    , bool prepared_covariance_bound=false
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    , const double* graph_temperature=nullptr
#endif
// ROUNDED_WORK_ARGUMENT_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
    , unsigned long long* rounded_work_counts = nullptr
#endif
// ROUNDED_WORK_ARGUMENT_END
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
    , unsigned long long* zero_weight_work = nullptr
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
    , const double* candidate_scatter = nullptr, const double* candidate_log_mass = nullptr
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
    , int* proposal_unsafe=nullptr
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
    , double* affine_components=nullptr,double* affine_partitions=nullptr
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
    , const std::uint32_t* previous_precision_ids=nullptr,const double* previous_precision=nullptr,
      std::uint32_t* next_precision_ids=nullptr,double* next_precision=nullptr,
      uint2* precision_counts=nullptr,bool precision_ready=false
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
    , const GpuBodyWarpComponent* component_cache = nullptr
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
    , const double* soa_components = nullptr
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    , double* posterior_schedule = nullptr, double* query_partitions = nullptr,
    const int* normals_required = nullptr
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    , const double* reciprocal_components = nullptr,
    const std::uint32_t* forward_indices = nullptr,
    const double* forward_distances = nullptr
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
    , const long long* reverse_to_forward = nullptr
#endif
#endif
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
    , GpuTangentCovarianceBlock20261006* tangent_blocks=nullptr
#endif
    ) {
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
  // Native/public routes pass null. Captured kernels read the current exact
  // FP64 temperature, uploaded before the graph's forward/reverse fork.
  if (graph_temperature) parameters.temperature=*graph_temperature;
#endif
  int query = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
  if constexpr(TwoWarpPacket) {
    const auto address=detail::float_two_warp_address_20261006(query_count,blockIdx.x,threadIdx.x);
    // Do not narrow a whole padding warp's potentially overflowing index.
    query=address.query_active ? static_cast<int>(address.query) : query_count;
  }
#else
  static_assert(!TwoWarpPacket,"two-warp typed packet was not compiled");
#endif
  const bool query_active = query < query_count;
  if constexpr (!FuseBlock) { if (!query_active) return; }
  static_assert(!ReplaySchedule || (ReadComponentSoA && !EnergyOnly),
                "posterior replay requires retained full component normals");
  static_assert(StoreQueryPayload || (FuseBlock && !EnergyOnly && !ReplaySchedule),
                "payload omission requires complete register-folded normals");
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  if constexpr (ReplaySchedule) {
    if (normals_required && !*normals_required) return;  // leave exact energy payload intact
  }
#endif
  static_assert(!EnergyOnly || ReadComponentSoA,
                "energy-only body trials require an exact retained component table");
  static_assert(FixedNeighbors == 0 || (FixedNeighbors == 8 && CoarseMoment && PlainGaussian) ||
                (FixedNeighbors == 4 && !CoarseMoment && PlainGaussian),
                "fixed rank counts require independently selected native Gaussian K8/K4 paths");
  static_assert(!NativeScoreOnly || (FuseBlock && !StoreQueryPayload && !EnergyOnly &&
      !ReplaySchedule && !ReadComponentCache && !ReadComponentSoA && !ReadReciprocalComponents),
      "native score omits H/payload only through its explicit typed fused request");
#ifndef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
  static_assert(!NativeScoreOnly,"native score request was not compiled");
#endif
  static_assert(!StoreAffineTable || (PlainGaussian && ReusePrecisionResidual && !NativeScoreOnly &&
      !EnergyOnly && !ReplaySchedule && !ReadComponentCache && !ReadComponentSoA && !ReadReciprocalComponents),
      "owned component capture requires an independent original full Gaussian kernel");
  static_assert(!ReuseFixedRotation || (!CoarseMoment && !StoreAffineTable && ReusePrecisionResidual),
      "fixed-rotation primitive covers original dense Gaussian precision only");
  static_assert(!FloatProposalNormal || (!CoarseMoment && !ReuseFixedRotation && !StoreAffineTable &&
      !NativeScoreOnly && !EnergyOnly && !ReplaySchedule && !ReadComponentCache && !ReadComponentSoA &&
      !ReadReciprocalComponents && ReusePrecisionResidual && FuseBlock &&
      (StoreQueryPayload || FloatReverseBlockFold || FloatForwardBlockFold)),
      "float proposal keeps original dense full FP64 force/energy, never native H");
#ifndef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
  static_assert(!FloatProposalNormal,"float proposal was not compiled");
#endif
  static_assert(!FloatProposalRankFold || FloatProposalNormal,"rank fold is an explicit auxiliary proposal only");
#ifndef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
  static_assert(!FloatProposalRankFold,"float rank fold was not compiled");
#endif
  static_assert(!FloatReverseBlockFold || (!QueryMoving && FloatProposalRankFold && !StoreQueryPayload),
      "reverse FP32 block fold exposes only typed auxiliary blocks, not query normals");
#ifndef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
  static_assert(!FloatReverseBlockFold,"reverse FP32 block fold was not compiled");
#endif
  static_assert(!FloatForwardBlockFold || (QueryMoving && FloatProposalRankFold &&
      !FloatReverseBlockFold && !StoreQueryPayload),"forward auxiliary block fold requires its distinct typed request");
  static_assert(!TwoWarpPacket || (FuseBlock && !StoreQueryPayload && FloatProposalRankFold &&
      (FloatReverseBlockFold || FloatForwardBlockFold)),"two-warp scheduling requires the separately typed block proposal");
  static_assert(!BitDomainGuard || (!TwoWarpPacket && FuseBlock && !StoreQueryPayload && FloatProposalRankFold &&
      (FloatReverseBlockFold || FloatForwardBlockFold)),"bit-domain guard requires a separate original32-query typed proposal");
#ifndef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
  static_assert(!BitDomainGuard,"bit-domain typed proposal was not compiled");
#endif
#ifndef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
  static_assert(!FloatForwardBlockFold,"two-sided block fold was not compiled");
#endif
#ifndef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  static_assert(!StoreAffineTable,"owned affine component request was not compiled");
#endif
  OutputSystem result{};
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
  static_assert(!TangentCurvature || (ReusePrecisionResidual && FuseBlock && StoreQueryPayload &&
      !CoarseMoment && !FloatProposalNormal && !ReuseFixedRotation && !StoreAffineTable &&
      !NativeScoreOnly && !EnergyOnly && !ReplaySchedule && !ReadComponentCache &&
      !ReadComponentSoA && !ReadReciprocalComponents && !TwoWarpPacket),
      "tangent covariance retains actual measured FULL, never an auxiliary-H alias");
  detail::TangentCurvatureStream20261006<QueryMoving ? 3 : 6> tangent_stream;
  double tangent_covariance[21]{};
  bool tangent_available=true;
#else
  static_assert(!TangentCurvature,"tangent covariance was not compiled");
#endif
  double packed_hessian[21]{};
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
  float proposal_hessian[21]{};
#endif
  bool forward_query_unsafe=false,forward_block_full=false;
  double precision_moment[9]{};
  double force_moment[3]{};
  const bool has_outlier = isfinite(parameters.outlier_energy);
  double minimum = has_outlier ? parameters.outlier_energy : INFINITY;
  double partition = has_outlier ? 1.0 : 0.0;
  int components = 0;
  int accepted_rank = 0;
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
  unsigned long long zero_weights = 0;
#endif
// ROUNDED_WORK_COUNTERS_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
  unsigned long long rounded_zero = 0, rounded_scalar = 0, rounded_all = 0, rebases = 0;
#endif
// ROUNDED_WORK_COUNTERS_END
  const int component_limit = FixedNeighbors ? FixedNeighbors : parameters.neighbors;
  const int base = query * (component_limit + 1);
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  unsigned precision_hits=0,precision_misses=0;
  const std::size_t precision_slots=static_cast<std::size_t>(query_count)*component_limit;
  if constexpr(ReuseFixedRotation)if(query_active)
    for(int rank=0;rank<component_limit;++rank)
      next_precision_ids[static_cast<std::size_t>(rank)*query_count+query]=kInvalidNode;
#else
  static_assert(!ReuseFixedRotation,"fixed-rotation reuse was not compiled");
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  const std::size_t affine_slots=static_cast<std::size_t>(query_count)*component_limit;
  if constexpr(StoreAffineTable)if(query_active)
    for(int rank=0;rank<component_limit;++rank)
      affine_components[13*affine_slots+static_cast<std::size_t>(rank)*query_count+query]=0.;
#endif
#ifdef GCVO_GPU_HOIST_QUERY_BODY_20261004
  // One side of all components belongs to this same query. Copy its original
  // point/covariance bits once; candidate arithmetic and rank fold stay exact.
  const GpuPointCovariance query_body=QueryMoving ? moving_raw[query] : fixed_body[query];
#endif
#ifdef GCVO_GPU_HOIST_TEMPERATURE
  const double inverse_temperature = 1.0 / parameters.temperature;
#endif
#ifdef GCVO_GPU_BOUNDED_LSE_REFERENCE_20261004
  // Same online log-sum-exp in real arithmetic. Keep a reference until the
  // next term would exceed exp(4), rather than rescale all moments at each
  // strictly smaller energy. Invalid/extreme temperatures retain native
  // minimum tracking. This changes FP64 association, not rank/support/model.
  const double reference_margin = bounded_lse_reference_20261004::margin(parameters.temperature);
#endif
  for (int rank = 0; query_active && rank < component_limit; ++rank) {
    const std::uint32_t candidate = candidate_indices[base + rank];
    if (candidate == kInvalidNode || candidate >= static_cast<std::uint32_t>(
            QueryMoving ? fixed_count : moving_count)) continue;
    // For a +infinity threshold, d > threshold is false for *every* IEEE
    // double d, including NaN and +infinity. IDs and KNN/rank construction
    // still use the unchanged native arrays; only this dead read is elided.
    if constexpr (!UnboundedCandidateDistances)
      if (candidate_distances[base + rank] > parameters.maximum_squared) continue;
    const int current_accepted_rank = accepted_rank++;
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    const auto fixed=load_point_cov_soa_20261004(fixed_body,fixed_body_fields,
        fixed_count,QueryMoving ? static_cast<int>(candidate) : query);
    const auto moving=load_point_cov_soa_20261004(moving_raw,moving_raw_fields,
        moving_count,QueryMoving ? query : static_cast<int>(candidate));
#elif defined(GCVO_GPU_HOIST_QUERY_BODY_20261004)
    const auto& fixed=QueryMoving ? fixed_body[candidate] : query_body;
    const auto& moving=QueryMoving ? query_body : moving_raw[candidate];
#else
    const auto& fixed = fixed_body[QueryMoving ? static_cast<int>(candidate) : query];
    const auto& moving = moving_raw[QueryMoving ? query : static_cast<int>(candidate)];
#endif
    double precision[9];
    double precision_residual[3]{};
    double component_error;
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
    if constexpr (ReadComponentSoA) {
      static_assert(ReusePrecisionResidual, "SoA component normals use original P*r");
      const std::size_t slots = static_cast<std::size_t>(query_count) * parameters.neighbors;
      const std::size_t slot = static_cast<std::size_t>(rank) * query_count + query;
      if (soa_components[13 * slots + slot] == 0.0) continue;
      if constexpr (!EnergyOnly) {
        for (int element = 0; element < 9; ++element)
          precision[element] = soa_components[element * slots + slot];
        for (int row = 0; row < 3; ++row)
          precision_residual[row] = soa_components[(9 + row) * slots + slot];
      }
      component_error = soa_components[12 * slots + slot];
    } else
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    bool loaded_reciprocal = false;
    if constexpr (ReadReciprocalComponents) {
      static_assert(ReusePrecisionResidual, "reciprocal normal uses original P*r");
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
      const long long reciprocal_slot = QueryMoving
          ? static_cast<long long>(rank) * moving_count + query
          : reverse_to_forward[static_cast<std::size_t>(rank) * fixed_count + query];
#else
      int forward_rank = rank;
      const int moving_query = QueryMoving ? query : static_cast<int>(candidate);
      if constexpr (!QueryMoving) {
        forward_rank = -1;
        const int forward_base = moving_query * (parameters.neighbors + 1);
        for (int other = 0; other < parameters.neighbors; ++other) {
          if (forward_indices[forward_base + other] == static_cast<std::uint32_t>(query) &&
              !(forward_distances[forward_base + other] > parameters.maximum_squared)) {
            forward_rank = other;
            break;
          }
        }
      }
      const long long reciprocal_slot = forward_rank < 0 ? -1 :
          static_cast<long long>(forward_rank) * moving_count + moving_query;
#endif
      if (reciprocal_slot >= 0) {
        const std::size_t slots = static_cast<std::size_t>(moving_count) * parameters.neighbors;
        const std::size_t slot = static_cast<std::size_t>(reciprocal_slot);
        if (reciprocal_components[13 * slots + slot] == 0.0) continue;
        for (int element = 0; element < 9; ++element)
          precision[element] = reciprocal_components[element * slots + slot];
        for (int row = 0; row < 3; ++row)
          precision_residual[row] = reciprocal_components[(9 + row) * slots + slot];
        component_error = reciprocal_components[12 * slots + slot];
        loaded_reciprocal = true;
      }
    }
    if (!loaded_reciprocal)
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
    if constexpr (ReadComponentCache) {
      const auto& component = component_cache[query * parameters.neighbors + rank];
      if (!component.valid) continue;
      for (int element = 0; element < 9; ++element)
        precision[element] = component.precision[element];
      for (int row = 0; row < 3; ++row)
        precision_residual[row] = component.force[row];
      component_error = component.error;
    } else
#endif
    {
    const double residual[3] = {
        fixed.point.x - moving.point.x, fixed.point.y - moving.point.y,
        fixed.point.z - moving.point.z};
    double covariance[9];
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
    int cached_rank=-1;
    if constexpr(ReuseFixedRotation) {
      if(precision_ready) {
        if(previous_precision_ids[static_cast<std::size_t>(rank)*query_count+query]==candidate)cached_rank=rank;
        else for(int other=0;other<component_limit;++other)
          if(previous_precision_ids[static_cast<std::size_t>(other)*query_count+query]==candidate){cached_rank=other;break;}
      }
      if(cached_rank>=0) {
        const std::size_t slot=static_cast<std::size_t>(cached_rank)*query_count+query;
        for(int e=0;e<9;++e)precision[e]=previous_precision[e*precision_slots+slot];
        ++precision_hits;
      }else ++precision_misses;
    }
    if constexpr(ReuseFixedRotation) {
      if(cached_rank<0) {
        for(int e=0;e<9;++e)covariance[e]=fixed.covariance[e]+moving.covariance[e];
        covariance[0]+=parameters.bandwidth_squared;covariance[4]+=parameters.bandwidth_squared;
        covariance[8]+=parameters.bandwidth_squared;
        if(!inverse3(covariance,precision))continue;
      }
    }else
#endif
    {
    for (int element = 0; element < 9; ++element)
      covariance[element] = fixed.covariance[element] + moving.covariance[element];
    covariance[0] += parameters.bandwidth_squared;
    covariance[4] += parameters.bandwidth_squared;
    covariance[8] += parameters.bandwidth_squared;
    if (!inverse3(covariance, precision
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
        , prepared_covariance_bound
#endif
        )) continue;
    }
    double whitened[3];
#if defined(GCVO_GPU_FIXED_ROTATION_PRECISION_20261006) || defined(GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006)
    if constexpr((ReuseFixedRotation || FloatProposalNormal) && !QueryMoving) {
      // Match the accepted reverse shader's actual contraction, not a new
      // rounding contract. SASS audit found typed v1/v2 fused the third term
      // of row0 where ordinary uses a rounded multiply then rounded add.
      whitened[0]=__dadd_rn(__fma_rn(precision[0],residual[0],__dmul_rn(precision[1],residual[1])),
          __dmul_rn(precision[2],residual[2]));
      whitened[1]=__dadd_rn(__fma_rn(precision[4],residual[1],__dmul_rn(precision[3],residual[0])),
          __dmul_rn(precision[5],residual[2]));
      whitened[2]=__fma_rn(precision[8],residual[2],
          __dadd_rn(__dmul_rn(precision[6],residual[0]),__dmul_rn(precision[7],residual[1])));
    }else
#endif
    for (int row = 0; row < 3; ++row)
      whitened[row] = precision[3 * row] * residual[0] +
                      precision[3 * row + 1] * residual[1] +
                      precision[3 * row + 2] * residual[2];
    component_error = 0.5 *
        (residual[0] * whitened[0] + residual[1] * whitened[1] +
         residual[2] * whitened[2]);
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
    if constexpr (CoarseMoment) {
      double base_covariance[9];
      for (int e = 0; e < 9; ++e)
        base_covariance[e] = covariance[e] - candidate_scatter[9*candidate+e];
      const double determinant = coarse_determinant_20261005(covariance);
      const double base_determinant = coarse_determinant_20261005(base_covariance);
      const double ratio = determinant / base_determinant;
      if (!(determinant > 0.0) || !(base_determinant > 0.0) ||
          !(ratio > 0.0) || !isfinite(ratio)) continue;
      component_error += 0.5 * log(ratio) - candidate_log_mass[candidate];
    }
#endif
    if constexpr (PlainGaussian) {
      // Selected only when the public parameters disable BOTH non-Gaussian
      // terms. Preserve inverse, energy, rank-serial posterior, masses and
      // normal contraction; merely remove dead generic paths from this
      // separately compiled kernel. The fine endpoint still uses the native
      // general kernel, including all rank-dependent compact-support terms.
      static_assert(ReusePrecisionResidual, "Gaussian normal model reuses P*r");
      if (!isfinite(component_error)) continue;
      for (int row = 0; row < 3; ++row) precision_residual[row] = whitened[row];
    } else {
    bool precision_modified = false;
    const double radial_squared = residual[0] * residual[0] +
                                  residual[1] * residual[1] +
                                  residual[2] * residual[2];
    if (isfinite(parameters.compact_support_squared) &&
        current_accepted_rank >=
            static_cast<int>(parameters.compact_support_exempt_candidates)) {
      if (!(radial_squared < parameters.compact_support_squared)) continue;
      const double remaining = parameters.compact_support_squared - radial_squared;
      component_error -= 2.0 * log(remaining / parameters.compact_support_squared);
      const double addition = 4.0 / remaining;
      precision[0] += addition;
      precision[4] += addition;
      precision[8] += addition;
      if constexpr (ReusePrecisionResidual) precision_modified = true;
    }
    if (parameters.radial_scale_squared > 0.0) {
      component_error += 2.0 * log1p(radial_squared / parameters.radial_scale_squared);
      const double addition = 4.0 / (parameters.radial_scale_squared + radial_squared);
      precision[0] += addition;
      precision[4] += addition;
      precision[8] += addition;
      if constexpr (ReusePrecisionResidual) precision_modified = true;
    }
    if (!isfinite(component_error)) continue;
    if constexpr (ReusePrecisionResidual) {
      if (!precision_modified) {
        for (int row = 0; row < 3; ++row) precision_residual[row] = whitened[row];
      } else {
        for (int row = 0; row < 3; ++row)
          for (int inner = 0; inner < 3; ++inner)
            precision_residual[row] += precision[row * 3 + inner] * residual[inner];
      }
    } else {
      for (int row = 0; row < 3; ++row)
        for (int inner = 0; inner < 3; ++inner)
          precision_residual[row] += precision[row * 3 + inner] * residual[inner];
    }
    }  // General radial/compact component model.
    }
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
    if constexpr(StoreAffineTable) {
      const std::size_t slot=static_cast<std::size_t>(rank)*query_count+query;
      for(int i=0;i<9;++i)affine_components[i*affine_slots+slot]=precision[i];
      for(int i=0;i<3;++i)affine_components[(9+i)*affine_slots+slot]=precision_residual[i];
      affine_components[12*affine_slots+slot]=component_error;
      affine_components[13*affine_slots+slot]=1.;
    }
#endif
#if !defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD) && !defined(GCVO_GPU_WEIGHTED_REVERSE_NORMAL)
    double component_gradient[6];
    double component_hessian[21];
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
    float component_proposal[21];
#endif
#ifndef GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004
    if constexpr (!QueryMoving && !EnergyOnly) {
      body_normal_gradient(precision_residual, moving.point, component_gradient);
      if constexpr (!NativeScoreOnly) {
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
      if constexpr(FloatProposalRankFold)
        float_proposal_rankfold_hessian_20261006<BitDomainGuard>(precision,moving.point,component_proposal,proposal_unsafe);
      else
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
      if constexpr(FloatProposalNormal)
        float_proposal_hessian_20261006(precision,moving.point,component_hessian);
      else
#endif
#ifdef GCVO_GPU_FMA_FIELD_NORMAL_20261004
      fma_field_normal_20261004::hessian(precision,moving.point,component_hessian);
#elif defined(GCVO_GPU_CERTIFIED_FMA_NORMAL_20261004)
      certified_fma_normal_20261004::hessian(precision,moving.point,component_hessian);
#else
      body_normal_hessian(precision, moving.point, component_hessian);
#endif
      }
    }
#endif
#endif
// ROUNDED_WORK_SNAPSHOT_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
    const rounded_work::Snapshot<QueryMoving> before_component(
        minimum, partition, QueryMoving ? precision_moment : packed_hessian,
        QueryMoving ? force_moment : result.gradient);
    if (component_error < minimum) ++rebases;
#endif
// ROUNDED_WORK_SNAPSHOT_END
    double weight = 1.0;
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    double schedule_scale = 1.0;
    if constexpr (ReplaySchedule) {
      const std::size_t slots = static_cast<std::size_t>(query_count) * parameters.neighbors;
      const std::size_t slot = static_cast<std::size_t>(rank) * query_count + query;
      schedule_scale = posterior_schedule[slot];
      weight = posterior_schedule[slots + slot];
      if (schedule_scale != 1.0) {
        if constexpr (QueryMoving) {
          for (int element = 0; element < 9; ++element) precision_moment[element] *= schedule_scale;
          for (int element = 0; element < 3; ++element) force_moment[element] *= schedule_scale;
        } else {
          for (int element = 0; element < 21; ++element) packed_hessian[element] *= schedule_scale;
          for (int element = 0; element < 6; ++element) result.gradient[element] *= schedule_scale;
        }
      }
    } else {
#endif
#ifdef GCVO_GPU_BOUNDED_LSE_REFERENCE_20261004
    if (bounded_lse_reference_20261004::rebase(component_error, minimum, reference_margin)) {
#else
    if (component_error < minimum) {
#endif
      const double scale = isfinite(minimum)
          ?
#ifdef GCVO_GPU_NATIVE_TABLE_EXP_20261004
          table_exp::evaluate(
#else
          exp(
#endif
#ifdef GCVO_GPU_HOIST_TEMPERATURE
              -(minimum - component_error) * inverse_temperature
#else
              -(minimum - component_error) / parameters.temperature
#endif
              ) : 0.0;
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
      schedule_scale = scale;
#endif
      partition *= scale;
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
      if constexpr(TangentCurvature)tangent_stream.rebase(scale);
#endif
      if constexpr (EnergyOnly) {
        // Preserve the scalar native-rank rescaling, not unused normals.
      } else if constexpr (QueryMoving) {
        if constexpr (!NativeScoreOnly)
          for (int element = 0; element < 9; ++element) precision_moment[element] *= scale;
        for (int element = 0; element < 3; ++element) force_moment[element] *= scale;
      } else {
        if constexpr (!NativeScoreOnly) {
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
          if constexpr(FloatProposalRankFold) {
            const float factor=static_cast<float>(scale);
            for(int i=0;i<21;++i)proposal_hessian[i]*=factor;
          }else
#endif
          for (int element = 0; element < 21; ++element) packed_hessian[element] *= scale;
        }
        for (int element = 0; element < 6; ++element) result.gradient[element] *= scale;
      }
      minimum = component_error;
    } else {
      weight =
#ifdef GCVO_GPU_NATIVE_TABLE_EXP_20261004
      table_exp::evaluate(
#else
      exp(
#endif
#ifdef GCVO_GPU_HOIST_TEMPERATURE
          -(component_error - minimum) * inverse_temperature
#else
          -(component_error - minimum) / parameters.temperature
#endif
          );
    }
    partition += weight;
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
    if constexpr(TangentCurvature) {
      if constexpr(QueryMoving)tangent_stream.add(weight,precision_residual);
      else tangent_stream.add(weight,component_gradient);
    }
#endif
#ifdef GCVO_GPU_DEFERRED_NATIVE_NORMAL_20261004
    if constexpr (!QueryMoving && !EnergyOnly) {
      auto component_point=moving.point;
      deferred_native_normal_20261004::retain_after_weight(
          precision,precision_residual,component_point,weight);
      body_normal_gradient(precision_residual,component_point,component_gradient);
      body_normal_hessian(precision,component_point,component_hessian);
    }
#endif
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
    // Observe only. Do NOT elide a multiply, change signed zero, drop a
    // component, change posterior rescaling or use these counts for selection.
    if (weight == 0.0) ++zero_weights;
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    }
    if constexpr (EnergyOnly) {
      const std::size_t slots = static_cast<std::size_t>(query_count) * parameters.neighbors;
      const std::size_t slot = static_cast<std::size_t>(rank) * query_count + query;
      posterior_schedule[slot] = schedule_scale;
      posterior_schedule[slots + slot] = weight;
    }
#endif
    if constexpr (EnergyOnly) {
      // P, P*r and all node identities are already retained at this pose.
    } else if constexpr (QueryMoving) {
      if constexpr (!NativeScoreOnly)
        for (int element = 0; element < 9; ++element)
          precision_moment[element] += weight * precision[element];
      for (int element = 0; element < 3; ++element)
        force_moment[element] += weight * precision_residual[element];
    } else {
#ifdef GCVO_GPU_WEIGHTED_REVERSE_NORMAL
      // Identical real normal model, different FP64 distribution order.
      // Forward's original moments and rank-serial posterior are unchanged.
      // Unsafe arithmetic domains use the original weight-after-normal path.
      weighted_reverse_normal::add(precision, precision_residual, moving.point,
                                   weight, packed_hessian, result.gradient);
#elif defined(GCVO_GPU_BODY_FUSED_NORMAL_FOLD)
      // Keep the same native-rank weight/partition and component arithmetic,
      // but build each normal entry only when it is accumulated. This avoids
      // retaining 27 component entries across the posterior exp/rescaling.
      body_normal_fold::add_hessian(precision, moving.point, weight, packed_hessian);
      body_normal_fold::add_gradient(precision_residual, moving.point, weight, result.gradient);
#else
      if constexpr (!NativeScoreOnly) {
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
        if constexpr(FloatProposalRankFold) {
          const float factor=static_cast<float>(weight);
          for(int i=0;i<21;++i)proposal_hessian[i]+=factor*component_proposal[i];
        }else
#endif
        for (int element = 0; element < 21; ++element)
          packed_hessian[element] += weight * component_hessian[element];
      }
      for (int element = 0; element < 6; ++element)
        result.gradient[element] += weight * component_gradient[element];
#endif
    }
// ROUNDED_WORK_OBSERVE_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
    if (weight == 0.0) ++rounded_zero;
    if (weight > 0.0 && isfinite(weight)) {
      if (before_component.scalar_unchanged(minimum, partition)) ++rounded_scalar;
      if (before_component.all_unchanged(minimum, partition,
            QueryMoving ? precision_moment : packed_hessian,
            QueryMoving ? force_moment : result.gradient)) ++rounded_all;
    }
#endif
// ROUNDED_WORK_OBSERVE_END
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
    if constexpr(ReuseFixedRotation) {
      // Publish AFTER the original component normal/posterior arithmetic.
      // Typed domain forbids radial/compact additions, so these remain all9
      // original base inverse entries, not a posterior/force approximation.
      const std::size_t slot=static_cast<std::size_t>(rank)*query_count+query;
      for(int e=0;e<9;++e)next_precision[e*precision_slots+slot]=precision[e];
      next_precision_ids[slot]=candidate;
    }
#endif
    ++components;
  }
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  if constexpr (EnergyOnly) query_partitions[query] = partition;
  if constexpr (ReplaySchedule) partition = query_partitions[query];
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  if constexpr(StoreAffineTable)if(query_active) {
    const bool valid=components>0 && partition>0.;
    affine_partitions[query]=minimum;
    affine_partitions[query_count+query]=partition;
    affine_partitions[2*query_count+query]=static_cast<double>(valid);
#ifndef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
    for(int rank=0;rank<component_limit;++rank) {
      const std::size_t slot=static_cast<std::size_t>(rank)*query_count+query;
      if(affine_components[13*affine_slots+slot]==1.)
        affine_components[14*affine_slots+slot]=valid ?
            exp(-(affine_components[12*affine_slots+slot]-minimum)/parameters.temperature)/partition : 0.;
    }
#endif
  }
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  if constexpr(ReuseFixedRotation)if(query_active)
    precision_counts[query]=make_uint2(precision_hits,precision_misses);
#endif
  if (components > 0 && partition > 0.0) {
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
    if constexpr(!QueryMoving && FloatProposalRankFold && !FloatReverseBlockFold)
      for(int i=0;i<21;++i)packed_hessian[i]=static_cast<double>(proposal_hessian[i]);
#endif
    const double reciprocal = 1.0 / partition;
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
    if constexpr(FloatReverseBlockFold) {
      const float factor=static_cast<float>(reciprocal);
      for(int i=0;i<21;++i)proposal_hessian[i]*=factor;
    }
#endif
    if constexpr (QueryMoving && !EnergyOnly) {
      if constexpr (!NativeScoreOnly) {
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
      if constexpr(FloatProposalRankFold) {
        if constexpr(FloatForwardBlockFold) {
          forward_query_unsafe=!float_proposal_rankfold_hessian_20261006<BitDomainGuard>(
              precision_moment,moving_raw[query].point,proposal_hessian,proposal_unsafe);
          if(!forward_query_unsafe) {
            const float factor=static_cast<float>(reciprocal);
            for(int i=0;i<21;++i)proposal_hessian[i]*=factor;
          }
        }else {
        float values[21];
        if(float_proposal_rankfold_hessian_20261006<BitDomainGuard>(precision_moment,moving_raw[query].point,values,proposal_unsafe))
          for(int i=0;i<21;++i)packed_hessian[i]=static_cast<double>(values[i]);
        else body_normal_hessian(precision_moment,moving_raw[query].point,packed_hessian);
        }
      }else
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
      if constexpr(FloatProposalNormal)
        float_proposal_hessian_20261006(precision_moment,moving_raw[query].point,packed_hessian);
      else
#endif
#ifdef GCVO_GPU_FMA_FIELD_NORMAL_20261004
      fma_field_normal_20261004::hessian(precision_moment,moving_raw[query].point,packed_hessian);
#elif defined(GCVO_GPU_CERTIFIED_FMA_NORMAL_20261004)
      certified_fma_normal_20261004::hessian(precision_moment,moving_raw[query].point,packed_hessian);
#else
      body_normal_hessian(precision_moment, moving_raw[query].point, packed_hessian);
#endif
      }
      body_normal_gradient(force_moment, moving_raw[query].point, result.gradient);
    }
    if constexpr (!EnergyOnly) {
    if constexpr (!NativeScoreOnly && !FloatReverseBlockFold && !FloatForwardBlockFold) {
    for (int row = 0; row < 6; ++row)
      for (int column = 0; column <= row; ++column) {
        const double value = packed_hessian[row * (row + 1) / 2 + column] * reciprocal;
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
        store_query_hessian_20261004(result, row, column, value);
#else
        result.hessian[row * 6 + column] = value;
        result.hessian[column * 6 + row] = value;
#endif
      }
    }
    for (int element = 0; element < 6; ++element) result.gradient[element] *= reciprocal;
    }
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
    if constexpr(TangentCurvature) {
      if constexpr(QueryMoving) {
        double mean[3],packed[6];
        for(int i=0;i<3;++i)mean[i]=force_moment[i]*reciprocal;
        tangent_available=tangent_stream.finish(partition,mean,packed);
        if(tangent_available) {
          double covariance[9];int index=0;
          for(int r=0;r<3;++r)for(int c=r;c<3;++c)
            covariance[3*r+c]=covariance[3*c+r]=packed[index++];
          body_normal_hessian(covariance,moving_raw[query].point,tangent_covariance);
        }
      }else {
        double packed[21];tangent_available=tangent_stream.finish(partition,result.gradient,packed);
        if(tangent_available) {
          int index=0;
          for(int r=0;r<6;++r)for(int c=r;c<6;++c)
            tangent_covariance[c*(c+1)/2+r]=packed[index++];
        }
      }
      for(double value:tangent_covariance)tangent_available&=isfinite(value);
    }
#endif
    if constexpr (ReplaySchedule) {
      result.error = output[query].error;
    } else {
      result.error = minimum - parameters.temperature *
          log(partition / static_cast<double>(components + (has_outlier ? 1 : 0)));
    }
    result.valid = 1;
  }
  if constexpr(FloatForwardBlockFold) {
    // ALL32 lanes, including padding, participate outside query validity.
    // Any unsafe query restores the COMPLETE original normal of its block.
    forward_block_full=__any_sync(0xffffffff,forward_query_unsafe);
    if(forward_block_full && result.valid) {
      body_normal_hessian(precision_moment,moving_raw[query].point,packed_hessian);
      const double reciprocal=1.0/partition;
      for(int row=0;row<6;++row)for(int column=0;column<=row;++column) {
        const double value=packed_hessian[row*(row+1)/2+column]*reciprocal;
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
        store_query_hessian_20261004(result,row,column,value);
#else
        result.hessian[row*6+column]=value;result.hessian[column*6+row]=value;
#endif
      }
    }
#ifdef GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006
    // Dedicated actual-fault/counter archive only; no production atomic/copy.
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
    if constexpr(TwoWarpPacket) {
      const auto address=detail::float_two_warp_address_20261006(query_count,blockIdx.x,threadIdx.x);
      if(address.write_owner)atomicAdd(proposal_unsafe+(forward_block_full?2:1),1);
    }else
#endif
    if(threadIdx.x==0)atomicAdd(proposal_unsafe+(forward_block_full?2:1),1);
#endif
  }
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
  if constexpr (StoreQueryPayload)
    if (query_active) write_query_system_20261004(output, query_count, query, result);
#else
  if constexpr (StoreQueryPayload)
    if (query_active) output[query] = result;
#endif
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
  if constexpr (FuseBlock) {
#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
    if constexpr(FloatForwardBlockFold) {
      if(forward_block_full)
        fused_body_reduce_20261004::fold<OutputSystem,TwoWarpPacket>(result,query,query_count,block_query_masses,block_output,block_failure);
      else
        fused_body_reduce_20261004::fold_reverse_proposal_20261006<OutputSystem,TwoWarpPacket>(result,proposal_hessian,
            query,query_count,block_query_masses,block_output,block_failure);
    }else
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
    if constexpr(FloatReverseBlockFold)
      fused_body_reduce_20261004::fold_reverse_proposal_20261006<OutputSystem,TwoWarpPacket>(result,proposal_hessian,
          query,query_count,block_query_masses,block_output,block_failure);
    else
#endif
#ifdef GCVO_GPU_FLOAT_RANKFOLD_WARP_JOIN_20261006
    // All32 lanes (including padding queries) already participate in the
    // original full-mask fold. Explicitly join only this typed proposal path.
    if constexpr(FloatProposalRankFold)__syncwarp(0xffffffff);
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
    if constexpr (NativeScoreOnly)
      fused_body_reduce_20261004::fold_native_score(result,query,query_count,
          block_query_masses,block_output,block_failure);
    else
#endif
    fused_body_reduce_20261004::fold(result, query, query_count,
        block_query_masses, block_output, block_failure);
  }
#endif
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
  if constexpr(TangentCurvature) {
    // Every lane participates, including padding and empty native queries.
    // Unavailable arithmetic bars the auxiliary view, not the measured FULL.
    for(int field=0;field<21;++field) {
      double value=result.valid && tangent_available ? tangent_covariance[field] : 0.;
      value=fused_body_reduce_20261004::warp_sum(value);
      if(threadIdx.x==0)tangent_blocks[blockIdx.x].covariance[field]=value;
    }
    const double valid=fused_body_reduce_20261004::warp_sum(result.valid ? 1. : 0.);
    const double unavailable=fused_body_reduce_20261004::warp_sum(
        result.valid && !tangent_available ? 1. : 0.);
    if(threadIdx.x==0) {
      tangent_blocks[blockIdx.x].valid_queries=valid;
      tangent_blocks[blockIdx.x].unavailable_queries=unavailable;
    }
  }
#endif
// ROUNDED_WORK_ACCUMULATE_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
  if (query_active && rounded_work_counts) {
    atomicAdd(rounded_work_counts, 1ULL);
    atomicAdd(rounded_work_counts + 1, static_cast<unsigned long long>(components));
    atomicAdd(rounded_work_counts + 2, rounded_zero);
    atomicAdd(rounded_work_counts + 3, rounded_scalar);
    atomicAdd(rounded_work_counts + 4, rounded_all);
    atomicAdd(rounded_work_counts + 5, rebases);
  }
#endif
// ROUNDED_WORK_ACCUMULATE_END
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
  if (query_active && zero_weight_work) {
    atomicAdd(zero_weight_work, 1ULL);
    atomicAdd(zero_weight_work + 1, static_cast<unsigned long long>(components));
    atomicAdd(zero_weight_work + 2, zero_weights);
  }
#endif
}
#undef FPN_BODY_NOALIAS_20261004

#if defined(GCVO_GPU_BODY_COMPONENT_WARP) || defined(GCVO_GPU_BODY_COMPONENT_CACHE) || \
    defined(GCVO_GPU_RECIPROCAL_COMPONENTS) || defined(GCVO_GPU_BODY_COMPONENT_SOA) || \
    defined(GCVO_GPU_BODY_NATIVE_RANK_TILE) || defined(GCVO_GPU_BODY_PAIR_PIPELINE) || defined(GCVO_GPU_BODY_FIELD_SCATTER)
// Each lane evaluates one coarse candidate. Unlike the older world-coordinate
// tile, moving queries reduce only P and P*r before a single Jacobian contraction.
// The finite mixture and all component formulas are unchanged, but two-pass
// log-sum-exp and tree sums change floating association and require regression.
// PAIR_PIPELINE_INLINE_BEGIN
#ifdef GCVO_GPU_BODY_PAIR_PIPELINE
__forceinline__
#endif
// PAIR_PIPELINE_INLINE_END
__device__ void body_warp_component(
    const GpuPointCovariance& fixed, const GpuPointCovariance& moving,
    const V3KernelParameters& parameters, int accepted_rank,
    GpuBodyWarpComponent& component) {
  component.valid = 0;
  const double residual[3] = {
      fixed.point.x - moving.point.x, fixed.point.y - moving.point.y,
      fixed.point.z - moving.point.z};
  double covariance[9];
  for (int element = 0; element < 9; ++element)
    covariance[element] = fixed.covariance[element] + moving.covariance[element];
  covariance[0] += parameters.bandwidth_squared;
  covariance[4] += parameters.bandwidth_squared;
  covariance[8] += parameters.bandwidth_squared;
  if (!inverse3(covariance, component.precision)) return;
  double whitened[3];
  for (int row = 0; row < 3; ++row)
    whitened[row] = component.precision[3 * row] * residual[0] +
                    component.precision[3 * row + 1] * residual[1] +
                    component.precision[3 * row + 2] * residual[2];
  double error = 0.5 * (residual[0] * whitened[0] +
                       residual[1] * whitened[1] + residual[2] * whitened[2]);
  const double radial_squared = residual[0] * residual[0] +
                                residual[1] * residual[1] + residual[2] * residual[2];
  bool modified = false;
  if (isfinite(parameters.compact_support_squared) && accepted_rank >=
      static_cast<int>(parameters.compact_support_exempt_candidates)) {
    if (!(radial_squared < parameters.compact_support_squared)) return;
    const double remaining = parameters.compact_support_squared - radial_squared;
    error -= 2.0 * log(remaining / parameters.compact_support_squared);
    const double addition = 4.0 / remaining;
    component.precision[0] += addition;
    component.precision[4] += addition;
    component.precision[8] += addition;
    modified = true;
  }
  if (parameters.radial_scale_squared > 0.0) {
    error += 2.0 * log1p(radial_squared / parameters.radial_scale_squared);
    const double addition = 4.0 / (parameters.radial_scale_squared + radial_squared);
    component.precision[0] += addition;
    component.precision[4] += addition;
    component.precision[8] += addition;
    modified = true;
  }
  if (!isfinite(error)) return;
  for (int row = 0; row < 3; ++row) {
    component.force[row] = whitened[row];
    if (modified) {
      component.force[row] = 0.0;
      for (int inner = 0; inner < 3; ++inner)
        component.force[row] += component.precision[row * 3 + inner] * residual[inner];
    }
  }
  component.error = error;
  component.valid = 1;
}
#endif

// PAIR_PIPELINE_INCLUDE_BEGIN
#ifdef GCVO_GPU_BODY_PAIR_PIPELINE
#include "detail/gpu_posterior_pair_pipeline.cuh"
#endif
// PAIR_PIPELINE_INCLUDE_END
// FIELD_SCATTER_INCLUDE_BEGIN
#ifdef GCVO_GPU_BODY_FIELD_SCATTER
#include "detail/gpu_posterior_field_scatter.cuh"
#endif
// FIELD_SCATTER_INCLUDE_END
// HALF_SCATTER_INCLUDE_BEGIN
#ifdef GCVO_GPU_BODY_HALF_SCATTER
#include "detail/gpu_posterior_half_scatter.cuh"
#endif
// HALF_SCATTER_INCLUDE_END
#ifdef GCVO_GPU_BODY_NATIVE_RANK_TILE
#include "detail/gpu_native_rank_tile.cuh"
#endif

#ifdef GCVO_GPU_BODY_COMPONENT_SOA
// Direction-independent scheduling, but NOT shared responsibilities or motion
// estimates. One component per worker; field/rank-major stores coalesce the
// subsequent unchanged serial per-query native-rank posterior fold.
template <bool QueryMoving>
__global__ void v3_direction_component_soa_kernel(
    const GpuPointCovariance* fixed_body, const GpuPointCovariance* moving_raw,
    int fixed_count, int moving_count,
    const std::uint32_t* indices, const double* distances, int query_count,
    V3KernelParameters parameters, double* table) {
  const std::size_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  const std::size_t slots = static_cast<std::size_t>(query_count) * parameters.neighbors;
  if (slot >= slots) return;
  const int query = slot % query_count;
  const int rank = slot / query_count;
  const int support = query * (parameters.neighbors + 1) + rank;
  const auto candidate = indices[support];
  if (candidate >= static_cast<std::uint32_t>(QueryMoving ? fixed_count : moving_count) ||
      distances[support] > parameters.maximum_squared) {
    table[13 * slots + slot] = 0.0;
    return;
  }
  GpuBodyWarpComponent component{};
  body_warp_component(fixed_body[QueryMoving ? static_cast<int>(candidate) : query],
                      moving_raw[QueryMoving ? query : static_cast<int>(candidate)],
                      parameters, rank, component);
  table[13 * slots + slot] = component.valid;
  if (!component.valid) return;
  for (int field = 0; field < 9; ++field)
    table[field * slots + slot] = component.precision[field];
  for (int field = 0; field < 3; ++field)
    table[(9 + field) * slots + slot] = component.force[field];
  table[12 * slots + slot] = component.error;
}
#endif

#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
// Rank/field-major storage makes the forward native-rank query fold coalesced.
// This is a single common-body component table, NOT a joint posterior: reverse
// rows still fold their own exact support in their own original rank order.
__global__ void v3_forward_reciprocal_components_kernel(
    const GpuPointCovariance* fixed_body, const GpuPointCovariance* moving_raw,
    int fixed_count, int moving_count,
    const std::uint32_t* indices, const double* distances,
    V3KernelParameters parameters, double* table) {
  const std::size_t slot = blockIdx.x * blockDim.x + threadIdx.x;
  const std::size_t slots = static_cast<std::size_t>(moving_count) * parameters.neighbors;
  if (slot >= slots) return;
  const int query = slot % moving_count;
  const int rank = slot / moving_count;
  const int support = query * (parameters.neighbors + 1) + rank;
  const auto candidate = indices[support];
  if (candidate >= static_cast<std::uint32_t>(fixed_count) ||
      distances[support] > parameters.maximum_squared) {
    table[13 * slots + slot] = 0.0;
    return;
  }
  GpuBodyWarpComponent component{};
  body_warp_component(fixed_body[candidate], moving_raw[query], parameters, rank, component);
  table[13 * slots + slot] = component.valid;
  if (!component.valid) return;
  for (int field = 0; field < 9; ++field)
    table[field * slots + slot] = component.precision[field];
  for (int field = 0; field < 3; ++field)
    table[(9 + field) * slots + slot] = component.force[field];
  table[12 * slots + slot] = component.error;
}
#endif

#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
// Independent component workers, followed by the unchanged serial, native-
// rank posterior fold. No tree sum or flat log-sum-exp changes association.
// Only rank-independent coarse components may enter this table.
template <bool QueryMoving>
__global__ void v3_body_component_cache_kernel(
    const GpuPointCovariance* fixed_body, const GpuPointCovariance* moving_raw,
    int fixed_count, int moving_count,
    const std::uint32_t* candidate_indices, const double* candidate_distances,
    int query_count, V3KernelParameters parameters, GpuBodyWarpComponent* cache) {
  const int component_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (component_index >= query_count * parameters.neighbors) return;
  GpuBodyWarpComponent component{};
  const int query = component_index / parameters.neighbors;
  const int rank = component_index % parameters.neighbors;
  const int support_index = query * (parameters.neighbors + 1) + rank;
  const std::uint32_t candidate = candidate_indices[support_index];
  if (candidate == kInvalidNode || candidate >= static_cast<std::uint32_t>(
          QueryMoving ? fixed_count : moving_count) ||
      candidate_distances[support_index] > parameters.maximum_squared) {
    cache[component_index].valid = 0;
    return;
  }
  body_warp_component(
      fixed_body[QueryMoving ? static_cast<int>(candidate) : query],
      moving_raw[QueryMoving ? query : static_cast<int>(candidate)],
      parameters, rank, component);
  cache[component_index] = component;
}
#endif

#ifdef GCVO_GPU_BODY_COMPONENT_WARP

__device__ double body_warp_sum(double value) {
  for (int offset = 16; offset > 0; offset >>= 1) {
    const double other = __shfl_down_sync(0xffffffff, value, offset);
#ifdef GCVO_GPU_BODY_ACTIVE_WARP_REDUCTION
    // Only these partial totals can reach lane zero. Keep every lane in the
    // shuffle, but do not issue FP64 adds whose results will be discarded.
    if ((threadIdx.x & 31) < offset) value += other;
#else
    value += other;
#endif
  }
  return value;  // Only lane zero's total is consumed.
}

template <bool QueryMoving>
__global__ void v3_body_warp_query_system_kernel(
    const GpuPointCovariance* fixed_body, const GpuPointCovariance* moving_raw,
    int fixed_count, int moving_count,
    const std::uint32_t* candidate_indices, const double* candidate_distances,
    int query_count, V3KernelParameters parameters, GpuQuerySystem* output) {
  constexpr int warps = 4;
  const int lane = threadIdx.x & 31;
  const int query = blockIdx.x * warps + threadIdx.x / 32;
  if (query >= query_count) return;  // Uniform within each warp.
  const int base = query * (parameters.neighbors + 1);
  const std::uint32_t candidate = lane < parameters.neighbors
      ? candidate_indices[base + lane] : kInvalidNode;
  const bool accepted = candidate != kInvalidNode &&
      candidate < static_cast<std::uint32_t>(QueryMoving ? fixed_count : moving_count) &&
      !(candidate_distances[base + lane] > parameters.maximum_squared);
  const unsigned int accepted_mask = __ballot_sync(0xffffffff, accepted);
  GpuBodyWarpComponent component;
  component.valid = 0;
  if (accepted) {
    body_warp_component(
        fixed_body[QueryMoving ? static_cast<int>(candidate) : query],
        moving_raw[QueryMoving ? query : static_cast<int>(candidate)], parameters,
        __popc(accepted_mask & ((1u << lane) - 1u)), component);
  }
  const bool has_outlier = isfinite(parameters.outlier_energy);
  double minimum = has_outlier ? parameters.outlier_energy : INFINITY;
  if (component.valid) minimum = fmin(minimum, component.error);
  for (int offset = 16; offset > 0; offset >>= 1)
    minimum = fmin(minimum, __shfl_down_sync(0xffffffff, minimum, offset));
  minimum = __shfl_sync(0xffffffff, minimum, 0);
  const double inverse_temperature = 1.0 / parameters.temperature;
  const double weight = component.valid
      ? exp(-(component.error - minimum) * inverse_temperature) : 0.0;
  double partition = body_warp_sum(weight);
  if (lane == 0 && has_outlier)
    partition += exp(-(parameters.outlier_energy - minimum) * inverse_temperature);
  const int components = __popc(__ballot_sync(0xffffffff, component.valid != 0));
  double accumulated_precision[9];
  double accumulated_force[3];
  double accumulated_gradient[6];
  double accumulated_hessian[21];
  if constexpr (QueryMoving) {
    for (int element = 0; element < 9; ++element)
      accumulated_precision[element] = body_warp_sum(
          component.valid ? weight * component.precision[element] : 0.0);
    for (int element = 0; element < 3; ++element)
      accumulated_force[element] = body_warp_sum(
          component.valid ? weight * component.force[element] : 0.0);
  } else {
    double gradient[6]{};
    double hessian[21]{};
    if (component.valid) {
      body_normal_gradient(component.force, moving_raw[candidate].point, gradient);
      body_normal_hessian(component.precision, moving_raw[candidate].point, hessian);
    }
    for (int element = 0; element < 6; ++element)
      accumulated_gradient[element] = body_warp_sum(weight * gradient[element]);
    for (int element = 0; element < 21; ++element)
      accumulated_hessian[element] = body_warp_sum(weight * hessian[element]);
  }
  if (lane == 0) {
    GpuQuerySystem result{};
    if (components > 0 && partition > 0.0) {
      if constexpr (QueryMoving) {
        body_normal_gradient(accumulated_force, moving_raw[query].point,
                             accumulated_gradient);
        body_normal_hessian(accumulated_precision, moving_raw[query].point,
                            accumulated_hessian);
      }
      const double reciprocal = 1.0 / partition;
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column <= row; ++column) {
          const double value = accumulated_hessian[row * (row + 1) / 2 + column] * reciprocal;
          result.hessian[row * 6 + column] = value;
          result.hessian[column * 6 + row] = value;
        }
      for (int element = 0; element < 6; ++element)
        result.gradient[element] = accumulated_gradient[element] * reciprocal;
      result.error = minimum - parameters.temperature *
          log(partition / static_cast<double>(components + (has_outlier ? 1 : 0)));
      result.valid = 1;
    }
    output[query] = result;
  }
}
#endif  // GCVO_GPU_BODY_COMPONENT_WARP
#endif

#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
__global__ void compare_cached_trial_energy_kernel(
    const GpuQuerySystem* reference, const GpuQuerySystem* candidate,
    int count, int* failures, int* first_mismatch) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const auto& ref = reference[index];
  const auto& test = candidate[index];
  if (ref.valid != test.valid || !isfinite(test.error) ||
      fabs(test.error - ref.error) > 1e-9 * (1.0 + fabs(ref.error))) {
    atomicAdd(failures, 1);
    atomicCAS(first_mismatch, -1, index);
  }
}
#endif
__global__ void compare_body_query_systems_kernel(
    const GpuQuerySystem* reference, const GpuQuerySystem* candidate,
    int count, int* failures, int* first_mismatch, double* maximum_discrepancies
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    , const int* normals_required = nullptr
#endif
    ) {
  const int index = blockIdx.x * blockDim.x + threadIdx.x;
  if (index >= count) return;
  const auto& ref = reference[index];
  const auto& test = candidate[index];
  bool mismatch = ref.valid != test.valid || !isfinite(test.error);
  // Relative operator comparison, not a relative test on each nearly-zero
  // entry. Keep rotation/translation groups separate because their units
  // differ. Also record absolute discrepancies; terminal pose gates remain
  // unchanged and are independent of this fixed-pose floating-point audit.
  double gradient_norm[2]{}, gradient_difference[2]{};
  double hessian_norm[4]{}, hessian_difference[4]{};
  double absolute_gradient = 0.0, absolute_hessian = 0.0;
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  const bool compare_normals = !normals_required || *normals_required;
  if (!compare_normals) {
    for (double value : test.gradient) mismatch |= value != 0.0;
    for (double value : test.hessian) mismatch |= value != 0.0;
  }
  if (compare_normals) {
#endif
  for (int component = 0; component < 6; ++component) {
    const int group = component / 3;
    const double difference = fabs(test.gradient[component] - ref.gradient[component]);
    mismatch |= !isfinite(test.gradient[component]);
    gradient_norm[group] = fmax(gradient_norm[group], fabs(ref.gradient[component]));
    gradient_difference[group] = fmax(gradient_difference[group], difference);
    absolute_gradient = fmax(absolute_gradient, difference);
  }
  for (int component = 0; component < 36; ++component) {
    const int group = (component / 6 / 3) * 2 + (component % 6 / 3);
    const double difference = fabs(test.hessian[component] - ref.hessian[component]);
    mismatch |= !isfinite(test.hessian[component]);
    hessian_norm[group] = fmax(hessian_norm[group], fabs(ref.hessian[component]));
    hessian_difference[group] = fmax(hessian_difference[group], difference);
    absolute_hessian = fmax(absolute_hessian, difference);
  }
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  }
#endif
  const double absolute_error = fabs(test.error - ref.error);
  const double relative_error = absolute_error / (1.0 + fabs(ref.error));
  double relative_gradient = 0.0, relative_hessian = 0.0;
  for (int group = 0; group < 2; ++group)
    relative_gradient = fmax(relative_gradient,
        gradient_difference[group] / (1.0 + gradient_norm[group]));
  for (int group = 0; group < 4; ++group)
    relative_hessian = fmax(relative_hessian,
        hessian_difference[group] / (1.0 + hessian_norm[group]));
  const double discrepancies[6] = {
      absolute_error, absolute_gradient, absolute_hessian,
      relative_error, relative_gradient, relative_hessian};
  for (int field = 0; field < 6; ++field)
    if (isfinite(discrepancies[field]))
      atomicMax(reinterpret_cast<unsigned long long*>(maximum_discrepancies + field),
                static_cast<unsigned long long>(__double_as_longlong(discrepancies[field])));
  // Coordinate changes/inverse conditioning and cancellation can amplify
  // double-rounding far beyond one entry's machine epsilon. This explicit
  // 1e-9 operator gate is distinct from, and does not relax, the terminal
  // pose/energy/count gate. Absolute and normalized maxima are always sealed.
  mismatch |= relative_error > 1e-9 || relative_gradient > 1e-9 ||
              relative_hessian > 1e-9;
  if (mismatch) {
    atomicAdd(failures, 1);
    atomicCAS(first_mismatch, -1, index);
  }
}
#endif

// One warp sums one scalar of 32 consecutive query systems. The compact
// block results avoid transferring the full 43-double system per query.
// Summing groups changes floating-point associativity, so this path is an
// explicitly separate accuracy-gated candidate, not the frozen estimator.
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
template <typename InputSystem>
#endif
__global__ void v3_reduce_query_system_kernel(
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
    const InputSystem* input,
#else
    const GpuQuerySystem* input,
#endif
    int query_count, GpuBlockSystem* output
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
    , const double* query_masses
#endif
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
    , const int* traversal_failure = nullptr
#endif
    ) {
  const int lane = threadIdx.x;
  const int logical_component = blockIdx.y * blockDim.y + threadIdx.y;
  int component = logical_component;
#ifdef GCVO_GPU_UNIQUE_SYSTEM_REDUCE_20261004
  if constexpr (std::is_same<InputSystem, GpuCompactQuerySystem20261004>::value) {
    if (logical_component >= 30) return;
    if (logical_component < 21) {
      const int row = logical_component >= 15 ? 5 : logical_component >= 10 ? 4 :
          logical_component >= 6 ? 3 : logical_component >= 3 ? 2 : logical_component >= 1 ? 1 : 0;
      const int column = logical_component - row * (row + 1) / 2;
      component = row * 6 + column;
    } else component = logical_component + 15;
  }
#endif
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
  // All upstream traversal/audit writes are ordered before this reduction
  // in the same stream. Append status after the active block payload; every
  // scalar and its floating-point reduction order remain unchanged.
  if (traversal_failure && blockIdx.x == 0 && component == 0 && lane == 0)
    *reinterpret_cast<int*>(output + gridDim.x) = *traversal_failure;
#endif
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
  if (component >= 45) return;
#else
  if (component >= 44) return;
#endif
  const int query = blockIdx.x * 32 + lane;
  double value = 0.0;
  if (query < query_count &&
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
      query_valid_20261004(input, query_count, query)
#else
      input[query].valid
#endif
      ) {
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
    if (component < 43) value = query_field_20261004(input, query_count, query, component);
    else if (component == 43) value = 1.0;
#else
    if (component < 36) {
      value = input[query].hessian[component];
    }
    else if (component < 42) value = input[query].gradient[component - 36];
    else if (component == 42) value = input[query].error;
    else if (component == 43) value = 1.0;
#endif
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
    const double mass = query_masses ? query_masses[query] : 1.0;
    if (component < 43) value *= mass;
    else if (component == 44) value = mass;
#endif
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    value += __shfl_down_sync(0xffffffff, value, offset);
  if (lane == 0) {
    output[blockIdx.x].values[component] = value;
#ifdef GCVO_GPU_UNIQUE_SYSTEM_REDUCE_20261004
    if constexpr (std::is_same<InputSystem, GpuCompactQuerySystem20261004>::value) {
      // Both original reductions start from the identical native mirrored
      // field. Keep its same mass multiply and shuffle tree, then transport
      // the result to its duplicate slot without doing a second tree sum.
      if (logical_component < 21)
        output[blockIdx.x].values[(component % 6) * 6 + component / 6] = value;
    }
#endif
  }
}

#if defined(GCVO_GPU_ORDERED_FINAL_REDUCTION) || defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004)
#include "detail/gpu_ordered_system_fold_20261004.cuh"
#endif

}  // namespace

#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
// Direct members release the NEW allocations even if the enclosing constructor
// fails. Candidate data are immutable for this context and never cache-alias.
struct CoarseCandidateStorage20261005 {
  GpuPointCovariance* raw = nullptr;
  GpuPointCovariance* body = nullptr;
  double* scatter = nullptr;
  double* body_scatter = nullptr;
  double* log_mass = nullptr;
  std::size_t count = 0;
  ~CoarseCandidateStorage20261005() {
    cudaFree(raw); cudaFree(body); cudaFree(scatter);
    cudaFree(body_scatter); cudaFree(log_mass);
  }
  void upload(const CoarseAggregationSide& side, bool fixed) {
    count = side.cloud->size();
    std::vector<GpuPointCovariance> points(count);
    std::vector<double> full_scatter(9*count);
    for (std::size_t i = 0; i < count; ++i) {
      const auto& p = side.cloud->point(i);
      points[i].point = make_double4(p.x(), p.y(), p.z(), p.w());
      int f = 0;
      for (int r = 0; r < 3; ++r)
        for (int c = r; c < 3; ++c) {
          full_scatter[9*i+3*r+c] = full_scatter[9*i+3*c+r] = side.scatter6[6*i+f++];
        }
      for (int r = 0; r < 3; ++r)
        for (int c = 0; c < 3; ++c) points[i].covariance[3*r+c] = side.cloud->cov(i)(r,c);
    }
    allocate(&raw, count, "GPU coarse candidate cloud");
    allocate(&scatter, 9*count, "GPU coarse candidate scatter");
    allocate(&log_mass, count, "GPU coarse candidate log mass");
    if (fixed) {
      allocate(&body, count, "GPU body coarse fixed candidates");
      allocate(&body_scatter, 9*count, "GPU body coarse fixed scatter");
    }
    check(cudaMemcpy(raw, points.data(), points.size()*sizeof(GpuPointCovariance), cudaMemcpyHostToDevice),
          "GPU coarse candidate upload");
    check(cudaMemcpy(scatter, full_scatter.data(), full_scatter.size()*sizeof(double), cudaMemcpyHostToDevice),
          "GPU coarse scatter upload");
    check(cudaMemcpy(log_mass, side.log_mass.data(), count*sizeof(double), cudaMemcpyHostToDevice),
          "GPU coarse log mass upload");
  }
};
static const CoarseAggregationSide& checked_coarse_side_20261005(const CoarseAggregationSide& side) {
  if (!side.cloud || !side.tree || side.cloud->empty() || side.scatter6.size() != 6*side.cloud->size() ||
      side.log_mass.size() != side.cloud->size() ||
      !std::all_of(side.scatter6.begin(), side.scatter6.end(), [](double x){return std::isfinite(x);}) ||
      !std::all_of(side.log_mass.begin(), side.log_mass.end(), [](double x){return std::isfinite(x) && x >= 0.0;}))
    throw std::invalid_argument("invalid coarse candidate side");
  for (std::size_t i = 0; i < side.cloud->size(); ++i)
    if (!side.cloud->point(i).allFinite() || side.cloud->point(i).w() != 1.0 || !side.cloud->cov(i).allFinite())
      throw std::invalid_argument("invalid coarse candidate point/covariance");
  return side;
}
#endif

#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
// Independent RAII owner; partial allocation failure cannot leak a side or
// leave an ordinary FULL result masquerading as fresh auxiliary covariance.
struct TangentCurvatureStorage20261006 {
  GpuTangentCovarianceBlock20261006* device=nullptr;
  GpuTangentCovarianceBlock20261006* host=nullptr;
  std::size_t count=0;
  explicit TangentCurvatureStorage20261006(std::size_t queries):count((queries+31)/32) {
    try {
      allocate(&device,count,"tangent covariance device blocks");
      check(cudaHostAlloc(&host,count*sizeof(*host),cudaHostAllocDefault),"tangent covariance pinned blocks");
    }catch(...) {cudaFree(device);cudaFreeHost(host);throw;}
  }
  ~TangentCurvatureStorage20261006(){cudaFree(device);cudaFreeHost(host);}
};
#endif

struct V3PoseSystem::Impl {
  const std::uint64_t direct_precision_owner=next_direct_precision_owner();
  std::uint64_t direct_precision_epoch=0;
  Impl(const small_gicp::PointCloud& fixed,
       const small_gicp::PointCloud& moving,
       const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
       const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
       int maximum_neighbors
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
       , const CoarseAggregationSide* fixed_candidates = nullptr,
       const CoarseAggregationSide* moving_candidates = nullptr
#endif
       )
      : fixed_knn(fixed_tree, moving.size(), maximum_neighbors + 1),
        moving_knn(moving_tree, fixed.size(), maximum_neighbors + 1),
        fixed_count(fixed.size()), moving_count(moving.size()) {
    std::vector<GpuPointCovariance> host_fixed(fixed.size());
    for (std::size_t index = 0; index < fixed.size(); ++index) {
      const auto& point = fixed.point(index);
      host_fixed[index].point =
          make_double4(point.x(), point.y(), point.z(), point.w());
      const auto covariance = fixed.cov(index).block<3, 3>(0, 0);
      for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
          host_fixed[index].covariance[row * 3 + column] =
              covariance(row, column);
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
      for(double value:host_fixed[index].covariance)
        inverse_input_bounded&=input_bounded_inverse_20261004::bounded(value,
            input_bounded_inverse_20261004::kInputCovarianceLimit);
#endif
    }
    std::vector<GpuPointCovariance> host_moving_raw(moving.size());
    for (std::size_t index = 0; index < moving.size(); ++index) {
      const auto& point = moving.point(index);
      host_moving_raw[index].point =
          make_double4(point.x(), point.y(), point.z(), point.w());
      const auto covariance = moving.cov(index).block<3, 3>(0, 0);
      for (int row = 0; row < 3; ++row)
        for (int column = 0; column < 3; ++column)
          host_moving_raw[index].covariance[row * 3 + column] =
              covariance(row, column);
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
      for(double value:host_moving_raw[index].covariance)
        inverse_input_bounded&=input_bounded_inverse_20261004::bounded(value,
            input_bounded_inverse_20261004::kInputCovarianceLimit);
#endif
    }
    allocate(&device_fixed, fixed.size(), "GPU fixed cloud");
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
    allocate(&device_fixed_body, fixed.size(), "GPU body-frame fixed cloud");
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    allocate(&device_fixed_body_fields,13*fixed.size(),"GPU fixed body covariance fields");
    allocate(&device_moving_raw_fields,13*moving.size(),"GPU moving raw covariance fields");
    std::vector<double> host_moving_fields(13*moving.size());
    for (std::size_t index=0;index<moving.size();++index) {
      const auto& point=host_moving_raw[index];
      host_moving_fields[index]=point.point.x;host_moving_fields[moving.size()+index]=point.point.y;
      host_moving_fields[2*moving.size()+index]=point.point.z;host_moving_fields[3*moving.size()+index]=point.point.w;
      for (int field=0;field<9;++field)
        host_moving_fields[(field+4)*moving.size()+index]=point.covariance[field];
    }
    check(cudaMemcpy(device_moving_raw_fields,host_moving_fields.data(),host_moving_fields.size()*sizeof(double),
        cudaMemcpyHostToDevice),"GPU moving raw covariance field upload");
#endif
    allocate(&device_moving_raw, moving.size(), "GPU raw moving cloud");
    allocate(&device_moving_pose, moving.size(), "GPU moving pose buffer");
    allocate(&device_forward_queries, moving.size(),
             "GPU forward query buffer");
    allocate(&device_reverse_queries, fixed.size(),
             "GPU reverse query buffer");
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
    const auto upload_partner=[&](const auto& tree,std::size_t count,std::uint32_t** device) {
      const std::vector<std::uint32_t> order(tree.kdtree.indices.begin(),tree.kdtree.indices.end());
      if(order.size()!=count)throw std::invalid_argument("incomplete partner permutation");
      std::vector<std::uint32_t> partners(count);std::vector<std::uint8_t> seen(count,0);
      for(std::size_t p=0;p<count;++p) {
        if(order[p]>=count || seen[order[p]])throw std::invalid_argument("invalid partner permutation");
        seen[order[p]]=1;
        const auto other=p^1u;partners[order[p]]=other<count?order[other]:order[p];
      }
      allocate(device,count,"GPU fixed input-determined spatial partner map");
      check(cudaMemcpy(*device,partners.data(),count*sizeof(std::uint32_t),cudaMemcpyHostToDevice),
            "GPU spatial partner map upload");
    };
    upload_partner(moving_tree,moving.size(),&device_forward_cache_partners);
    upload_partner(fixed_tree,fixed.size(),&device_reverse_cache_partners);
    fixed_knn.impl_->cache_partner_ids=device_forward_cache_partners;
    moving_knn.impl_->cache_partner_ids=device_reverse_cache_partners;
#endif
#ifdef GCVO_GPU_KD_QUERY_REFRESH_20261004
    const auto upload_order = [&](const auto& tree, std::size_t count,
                                  std::uint32_t** device) {
      std::vector<std::uint32_t> order(tree.kdtree.indices.begin(), tree.kdtree.indices.end());
      if (order.size() != count) throw std::invalid_argument("incomplete KD query permutation");
      std::vector<unsigned char> seen(count, 0);
      for (auto index : order) {
        if (index >= count || seen[index]) throw std::invalid_argument("invalid KD query permutation");
        seen[index] = 1;
      }
      allocate(device, count, "GPU KD query permutation");
      check(cudaMemcpy(*device, order.data(), count * sizeof(std::uint32_t),
                       cudaMemcpyHostToDevice), "GPU KD query permutation upload");
    };
    upload_order(moving_tree, moving.size(), &device_forward_refresh_order);
    upload_order(fixed_tree, fixed.size(), &device_reverse_refresh_order);
    fixed_knn.impl_->refresh_query_order = device_forward_refresh_order;
    moving_knn.impl_->refresh_query_order = device_reverse_refresh_order;
#endif
    allocate(&device_query_systems, std::max(fixed.size(), moving.size()),
             "GPU per-query system buffer");
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
    allocate(&device_compact_forward, moving.size(), "GPU compact forward query systems");
    allocate(&device_compact_reverse, fixed.size(), "GPU compact reverse query systems");
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
    if (maximum_neighbors >= 16) {
      allocate(&device_forward_soa, 14 * moving.size() * std::min(maximum_neighbors, 64),
               "GPU independent forward SoA components");
      allocate(&device_reverse_soa, 14 * fixed.size() * std::min(maximum_neighbors, 64),
               "GPU independent reverse SoA components");
    }
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    if (maximum_neighbors >= 16) {
      allocate(&device_forward_schedule, 2 * moving.size() * std::min(maximum_neighbors, 64),
               "GPU exact forward posterior schedule");
      allocate(&device_reverse_schedule, 2 * fixed.size() * std::min(maximum_neighbors, 64),
               "GPU exact reverse posterior schedule");
      allocate(&device_forward_partitions, moving.size(), "GPU forward native partitions");
      allocate(&device_reverse_partitions, fixed.size(), "GPU reverse native partitions");
    }
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    if (maximum_neighbors >= 16)
      allocate(&device_reciprocal_components,
               14 * moving.size() * std::min(maximum_neighbors, 64),
               "GPU rank/field-major reciprocal components");
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
    if (maximum_neighbors >= 16)
      allocate(&device_reciprocal_map, fixed.size() * std::min(maximum_neighbors, 64),
               "GPU rank-major reciprocal component map");
#endif
#ifdef GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS
    base_work_maximum_neighbors = maximum_neighbors;
    allocate(&device_base_work, 4 * (maximum_neighbors + 1),
             "GPU diagnostic reciprocal-support counts");
    check(cudaMemset(device_base_work, 0,
                     4 * (maximum_neighbors + 1) * sizeof(unsigned long long)),
          "GPU diagnostic reciprocal-support reset");
#endif
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
    zero_work_maximum_neighbors = maximum_neighbors;
    allocate(&device_zero_work, 6 * (maximum_neighbors + 1),
             "GPU diagnostic zero-weight counts");
    check(cudaMemset(device_zero_work, 0,
                     6 * (maximum_neighbors + 1) * sizeof(unsigned long long)),
          "GPU diagnostic zero-weight reset");
#endif
// ROUNDED_WORK_ALLOCATE_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
    rounded_maximum_neighbors = maximum_neighbors;
    allocate(&device_rounded_work, 12 * (maximum_neighbors + 1),
             "GPU diagnostic rounded-work counts");
    check(cudaMemset(device_rounded_work, 0,
                     12 * (maximum_neighbors + 1) * sizeof(unsigned long long)),
          "GPU diagnostic rounded-work reset");
#endif
// ROUNDED_WORK_ALLOCATE_END
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
    // Constructor capacity is objective K; the KNN stage adds its K+1
    // witness internally. K=16 therefore also needs a component table.
    if (maximum_neighbors >= 16) {
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE_DISPATCH
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE_SMALL_ONLY
      const int capacity = std::min(maximum_neighbors, 32);
      if (moving.size() < 4096)
        allocate(&device_forward_components, moving.size() * capacity,
                 "GPU small forward component table");
      if (fixed.size() < 4096)
        allocate(&device_reverse_components, fixed.size() * capacity,
                 "GPU small reverse component table");
#else
      const int capacity = std::min(maximum_neighbors, 64);
      if (maximum_neighbors >= 64 || moving.size() < 4096)
        allocate(&device_forward_components, moving.size() * capacity,
                 "GPU dispatched forward component table");
      if (maximum_neighbors >= 64 || fixed.size() < 4096)
        allocate(&device_reverse_components, fixed.size() * capacity,
                 "GPU dispatched reverse component table");
#endif
#else
      allocate(&device_forward_components, moving.size() * 32,
               "GPU forward coarse component table");
      allocate(&device_reverse_components, fixed.size() * 32,
               "GPU reverse coarse component table");
#endif
    }
#endif
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
    allocate(&device_forward_oracle, moving.size(), "GPU forward query oracle");
    allocate(&device_reverse_oracle, fixed.size(), "GPU reverse query oracle");
    allocate(&device_forward_audit_index, 1, "GPU forward mismatch index");
    allocate(&device_reverse_audit_index, 1, "GPU reverse mismatch index");
    allocate(&device_forward_audit_maxima, 6, "GPU forward audit discrepancies");
    allocate(&device_reverse_audit_maxima, 6, "GPU reverse audit discrepancies");
    check(cudaMemset(device_forward_audit_maxima, 0, 6 * sizeof(double)),
          "GPU forward audit maxima reset");
    check(cudaMemset(device_reverse_audit_maxima, 0, 6 * sizeof(double)),
          "GPU reverse audit maxima reset");
#endif
    const std::size_t maximum_blocks =
        (std::max(fixed.size(), moving.size()) + 31) / 32;
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
    const std::size_t allocated_blocks = maximum_blocks + 1;
#else
    const std::size_t allocated_blocks = maximum_blocks;
#endif
    allocate(&device_reduced_systems, allocated_blocks,
             "GPU block-reduced system buffer");
#ifdef GCVO_GPU_DUAL_STREAM
    allocate(&device_query_systems_reverse, fixed.size(),
             "GPU reverse per-query system buffer");
    allocate(&device_reduced_systems_reverse, allocated_blocks,
             "GPU reverse block-reduced system buffer");
    check(cudaHostAlloc(&host_reduced_forward, allocated_blocks *
                        sizeof(GpuBlockSystem), cudaHostAllocDefault),
          "GPU pinned forward system buffer");
    check(cudaHostAlloc(&host_reduced_reverse, allocated_blocks *
                        sizeof(GpuBlockSystem), cudaHostAllocDefault),
          "GPU pinned reverse system buffer");
    check(cudaStreamCreateWithFlags(&forward_stream, cudaStreamNonBlocking),
          "GPU forward evaluation stream");
    check(cudaStreamCreateWithFlags(&reverse_stream, cudaStreamNonBlocking),
          "GPU reverse evaluation stream");
    check(cudaEventCreateWithFlags(&pose_event, cudaEventDisableTiming),
          "GPU pose-ready event");
// POSTERIOR_SERIAL_CREATE_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
    check(cudaEventCreateWithFlags(&posterior_forward_ready, cudaEventDisableTiming),
          "GPU forward-posterior ready event");
#endif
// POSTERIOR_SERIAL_CREATE_END
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    check(cudaEventCreateWithFlags(&trial_reverse_ready, cudaEventDisableTiming),
          "GPU trial reverse energy-ready event");
    check(cudaEventCreateWithFlags(&trial_gate_ready, cudaEventDisableTiming),
          "GPU trial normal requirement-ready event");
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    check(cudaEventCreateWithFlags(&reciprocal_ready_event, cudaEventDisableTiming),
          "GPU reciprocal-component ready event");
#endif
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
    check(cudaEventCreateWithFlags(&graph_fork_event, cudaEventDisableTiming),
          "GPU solver graph fork event");
    check(cudaEventCreateWithFlags(&graph_join_event, cudaEventDisableTiming),
          "GPU solver graph join event");
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    allocate(&device_graph_temperature,1,"GPU graph exact temperature");
    check(cudaHostAlloc(&host_graph_temperature,sizeof(double),cudaHostAllocDefault),
          "GPU pinned graph temperature");
#endif
#endif
#endif
    check(cudaMemcpy(device_fixed, host_fixed.data(),
                     host_fixed.size() * sizeof(GpuPointCovariance),
                     cudaMemcpyHostToDevice), "GPU fixed cloud upload");
    check(cudaMemcpy(device_moving_raw, host_moving_raw.data(),
                     host_moving_raw.size() * sizeof(GpuPointCovariance),
                     cudaMemcpyHostToDevice), "GPU raw moving cloud upload");
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
    const auto fixed_order = spatial_query_order(fixed);
    const auto moving_order = spatial_query_order(moving);
    allocate(&device_reverse_order, fixed_order.size(),
             "GPU reverse query spatial order");
    allocate(&device_forward_order, moving_order.size(),
             "GPU forward query spatial order");
    check(cudaMemcpy(device_reverse_order, fixed_order.data(),
                     fixed_order.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice),
          "GPU reverse query order upload");
    check(cudaMemcpy(device_forward_order, moving_order.data(),
                     moving_order.size() * sizeof(std::uint32_t),
                     cudaMemcpyHostToDevice),
          "GPU forward query order upload");
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
    if (fixed_candidates) {
      if (!moving_candidates) throw std::invalid_argument("coarse aggregation requires both sides");
      coarse_fixed.upload(*fixed_candidates, true);
      coarse_moving.upload(*moving_candidates, false);
      coarse_aggregation = true;
    }
#endif
    host_moving_pose.resize(moving.size());
    query_systems.resize(std::max(fixed.size(), moving.size()));
    reduced_systems.resize(maximum_blocks);
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
    for(const auto* cloud:{&fixed,&moving})for(std::size_t i=0;i<cloud->size();++i)
      support_unit_geometry&=cloud->point(i).allFinite() && cloud->point(i).w()==1.;
    if(!coarse_aggregation) {
      support_forward=std::make_unique<support_safe_radius_20261006::Side>(moving.size());
      support_reverse=std::make_unique<support_safe_radius_20261006::Side>(fixed.size());
    }
#endif
#if defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) && defined(GCVO_GPU_BODY_QUERY_VALIDATE)
    auto report_resources = [](const char* name, auto kernel) {
      cudaFuncAttributes attributes{};
      check(cudaFuncGetAttributes(&attributes, kernel), "Gaussian kernel resources");
      std::cerr << "BODY_GAUSSIAN_KERNEL_RESOURCES " << name << ' '
                << attributes.numRegs << ' ' << attributes.localSizeBytes << ' '
                << attributes.sharedSizeBytes << '\n';
    };
    report_resources("generic_forward", v3_body_query_system_kernel<true, true>);
    report_resources("gaussian_forward", v3_body_query_system_kernel<true, true, false, true>);
    report_resources("generic_reverse", v3_body_query_system_kernel<false, true>);
    report_resources("gaussian_reverse", v3_body_query_system_kernel<false, true, false, true>);
#endif
  }

  ~Impl() {
    report_direct_precision_owner(direct_precision_owner);
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
    std::cerr << "IDENTICAL_REQUEST_AUDIT " << audit_calls << ' '
              << audit_repeated << ' ' << audit_consecutive << ' '
              << audit_keys.size() << ' ' << fixed_count << ' ' << moving_count << '\n';
#ifdef GCVO_GPU_TEMPERATURE_COMPONENT_AUDIT_20261004
    std::cerr << "TEMPERATURE_COMPONENT_AUDIT " << audit_calls << ' '
              << audit_temperature_only_consecutive << ' ' << audit_component_repeated << ' '
              << audit_component_keys.size() << ' ' << fixed_count << ' ' << moving_count << '\n';
#endif
#endif
#ifdef GCVO_GPU_WARM_BOUND_AUDIT_20261005
    unsigned long long queries[2]{},bounds[4]{};
    const auto query_status=cudaMemcpyFromSymbol(queries,warm_bound_audit_20261005::query_counts,sizeof(queries));
    const auto bound_status=cudaMemcpyFromSymbol(bounds,warm_bound_audit_20261005::bound_counts,sizeof(bounds));
    if(query_status==cudaSuccess && bound_status==cudaSuccess) {
      std::cerr<<"WARM_BOUND_AUDIT_CUMULATIVE "<<queries[0]<<' '<<queries[1];
      for(auto value:bounds)std::cerr<<' '<<value;
      std::cerr<<'\n';
    } else std::cerr<<"WARM_BOUND_AUDIT_READ_FAILED\n";
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
    std::cerr << "IDENTICAL_SYSTEM_CACHE " << identical_calls << ' '
              << identical_hits << ' ' << fixed_count << ' ' << moving_count << '\n';
#endif
#ifdef GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006
    std::cerr << "AFFINE_TABLE_IDENTICAL_CACHE " << affine_table_calls << ' '
              << affine_table_hits << ' ' << fixed_count << ' ' << moving_count << '\n';
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
    std::cerr << "IDENTICAL_POSE_PREPARATION " << identical_prepare_calls << ' '
              << identical_prepare_skips << '\n';
#endif
// ROUNDED_WORK_REPORT_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
    std::vector<unsigned long long> rounded_counts(12 * (rounded_maximum_neighbors + 1));
    const auto rounded_status = cudaMemcpy(rounded_counts.data(), device_rounded_work,
        rounded_counts.size() * sizeof(rounded_counts[0]), cudaMemcpyDeviceToHost);
    if (rounded_status != cudaSuccess) {
      std::cerr << "NATIVE_ROUNDED_WORK_DOWNLOAD_FAILED\n";
    } else {
      for (int k = 0; k <= rounded_maximum_neighbors; ++k) {
        for (int moving_query = 0; moving_query < 2; ++moving_query) {
          const int offset = 12 * k + 6 * moving_query;
          if (!rounded_counts[offset]) continue;
          std::cerr << "NATIVE_ROUNDED_WORK " << k << ' ' << moving_query
                    << ' ' << fixed_count << ' ' << moving_count;
          for (int field = 0; field < 6; ++field)
            std::cerr << ' ' << rounded_counts[offset + field];
          std::cerr << '\n';
        }
      }
    }
    cudaFree(device_rounded_work);
#endif
// ROUNDED_WORK_REPORT_END
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
    std::vector<unsigned long long> zero_work(6 * (zero_work_maximum_neighbors + 1));
    const auto zero_status = cudaMemcpy(zero_work.data(), device_zero_work,
                                        zero_work.size() * sizeof(zero_work[0]),
                                        cudaMemcpyDeviceToHost);
    if (zero_status != cudaSuccess) {
      std::cerr << "NATIVE_ZERO_WEIGHT_WORK_DOWNLOAD_FAILED\n";
    } else {
      for (int k = 0; k <= zero_work_maximum_neighbors; ++k) {
        for (int moving_query = 0; moving_query < 2; ++moving_query) {
          const int offset = 6 * k + 3 * moving_query;
          if (!zero_work[offset]) continue;
          std::cerr << "NATIVE_ZERO_WEIGHT_WORK " << k << ' ' << moving_query
                    << ' ' << fixed_count << ' ' << moving_count;
          for (int field = 0; field < 3; ++field)
            std::cerr << ' ' << zero_work[offset + field];
          std::cerr << '\n';
        }
      }
    }
    cudaFree(device_zero_work);
#endif
#if defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) && defined(GCVO_GPU_BODY_QUERY_VALIDATE)
    std::cerr << "BODY_GAUSSIAN_SPECIALIZATION_STATS " << gaussian_evaluations
              << ' ' << generic_body_evaluations << '\n';
#endif
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
    std::cerr << "SOLVER_CUDA_GRAPH_STATS " << graph_captures << ' '
              << graph_replays << ' ' << graph_native_evaluations << '\n';
#endif
    if (solver_graph_execution) cudaGraphExecDestroy(solver_graph_execution);
    if (graph_fork_event) cudaEventDestroy(graph_fork_event);
    if (graph_join_event) cudaEventDestroy(graph_join_event);
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    cudaFree(device_graph_temperature);
    if (host_graph_temperature) cudaFreeHost(host_graph_temperature);
    std::cerr << "DENSE_TEMPERATURE_GRAPH_STATS " << graph_captures << ' '
              << graph_replays << ' ' << graph_native_evaluations << ' '
              << graph_temperature_uploads << '\n';
#endif
#endif
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
    if (!body_audit_failed) {
      std::cerr << "BODY_QUERY_MOMENT_AUDIT_PASS " << body_audit_queries << '\n';
      double forward[6]{}, reverse[6]{};
      const auto forward_status = cudaMemcpy(forward, device_forward_audit_maxima,
                                             sizeof(forward), cudaMemcpyDeviceToHost);
      const auto reverse_status = cudaMemcpy(reverse, device_reverse_audit_maxima,
                                             sizeof(reverse), cudaMemcpyDeviceToHost);
      if (forward_status == cudaSuccess && reverse_status == cudaSuccess) {
        std::cerr << std::setprecision(17) << "BODY_QUERY_MOMENT_AUDIT_MAXIMA";
        for (int field = 0; field < 6; ++field)
          std::cerr << ' ' << std::max(forward[field], reverse[field]);
        std::cerr << '\n';
      }
    }
    cudaFree(device_forward_oracle);
    cudaFree(device_reverse_oracle);
    cudaFree(device_forward_audit_index);
    cudaFree(device_reverse_audit_index);
    cudaFree(device_forward_audit_maxima);
    cudaFree(device_reverse_audit_maxima);
#endif
#ifdef GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS
    std::vector<unsigned long long> work(4 * (base_work_maximum_neighbors + 1));
    const auto work_status = cudaMemcpy(work.data(), device_base_work,
                                        work.size() * sizeof(work[0]),
                                        cudaMemcpyDeviceToHost);
    if (work_status != cudaSuccess) {
      std::cerr << "BIDIRECTIONAL_BASE_WORK_DOWNLOAD_FAILED\n";
    } else {
      for (int k = 0; k <= base_work_maximum_neighbors; ++k) {
        if (!work[4 * k]) continue;
        std::cerr << "BIDIRECTIONAL_BASE_WORK " << k << ' ' << fixed_count
                  << ' ' << moving_count;
        for (int field = 0; field < 4; ++field)
          std::cerr << ' ' << work[4 * k + field];
        std::cerr << '\n';
      }
    }
    cudaFree(device_base_work);
#endif
    if (knn_start) cudaEventDestroy(knn_start);
    if (knn_stop) cudaEventDestroy(knn_stop);
    if (posterior_start) cudaEventDestroy(posterior_start);
    if (posterior_stop) cudaEventDestroy(posterior_stop);
    if (reduction_start) cudaEventDestroy(reduction_start);
    if (reduction_stop) cudaEventDestroy(reduction_stop);
#ifdef GCVO_GPU_DUAL_STREAM
    for (cudaEvent_t event : forward_timing_events)
      if (event) cudaEventDestroy(event);
    for (cudaEvent_t event : reverse_timing_events)
      if (event) cudaEventDestroy(event);
    if (forward_stream) cudaStreamDestroy(forward_stream);
    if (reverse_stream) cudaStreamDestroy(reverse_stream);
    if (pose_event) cudaEventDestroy(pose_event);
// POSTERIOR_SERIAL_DESTROY_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
    if (posterior_forward_ready) cudaEventDestroy(posterior_forward_ready);
#endif
// POSTERIOR_SERIAL_DESTROY_END
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    if (trial_reverse_ready) cudaEventDestroy(trial_reverse_ready);
    if (trial_gate_ready) cudaEventDestroy(trial_gate_ready);
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    if (reciprocal_ready_event) cudaEventDestroy(reciprocal_ready_event);
#endif
    if (host_reduced_forward) cudaFreeHost(host_reduced_forward);
    if (host_reduced_reverse) cudaFreeHost(host_reduced_reverse);
    cudaFree(device_query_systems_reverse);
    cudaFree(device_reduced_systems_reverse);
#endif
    cudaFree(device_fixed);
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
    cudaFree(device_fixed_body_fields);cudaFree(device_moving_raw_fields);
#endif
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
    cudaFree(device_fixed_body);
#endif
    cudaFree(device_moving_raw);
    cudaFree(device_moving_pose);
    cudaFree(device_forward_queries);
    cudaFree(device_reverse_queries);
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
    cudaFree(device_forward_cache_partners);cudaFree(device_reverse_cache_partners);
#endif
#ifdef GCVO_GPU_KD_QUERY_REFRESH_20261004
    cudaFree(device_forward_refresh_order);
    cudaFree(device_reverse_refresh_order);
#endif
    cudaFree(device_query_systems);
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
    cudaFree(device_compact_forward);
    cudaFree(device_compact_reverse);
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
    cudaFree(device_forward_soa);
    cudaFree(device_reverse_soa);
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    cudaFree(device_forward_schedule);
    cudaFree(device_reverse_schedule);
    cudaFree(device_forward_partitions);
    cudaFree(device_reverse_partitions);
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
    cudaFree(device_reciprocal_components);
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
    cudaFree(device_reciprocal_map);
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
    cudaFree(device_forward_components);
    cudaFree(device_reverse_components);
#endif
    cudaFree(device_reduced_systems);
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
    cudaFree(float_rankfold_unsafe);
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
    cudaFree(device_forward_order);
    cudaFree(device_reverse_order);
#endif
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
    cudaFree(device_fixed_masses);
    cudaFree(device_moving_masses);
#endif
  }

  ExactKnnTree fixed_knn;
  ExactKnnTree moving_knn;
  std::size_t fixed_count;
  std::size_t moving_count;
#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
  std::unique_ptr<anchored_affine_capture_20261006::Side> affine_forward,affine_reverse;
  bool affine_unit_queries=true;
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
  std::unique_ptr<affine_support_events_20261006::State> affine_events;
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  std::unique_ptr<affine_component_table_20261006::Table> affine_table_forward,affine_table_reverse;
  bool affine_table_request=false,affine_table_ready=false;
#ifdef GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006
  std::uint64_t affine_table_calls=0,affine_table_hits=0;
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006
  std::unique_ptr<affine_component_response_20261006::Side> affine_response_forward,affine_response_reverse;
#endif
#endif
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  bool coarse_aggregation = false;
  CoarseCandidateStorage20261005 coarse_fixed, coarse_moving;
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  std::unique_ptr<coarse_event_resident_20261005::State> coarse_event;
  bool coarse_event_pose_known=false,coarse_event_unit_queries=true,coarse_event_was_last=false;
#ifdef GCVO_GPU_EVENT_EXACT_SUPPORT_REUSE_20261005
  std::uint64_t event_support_reuses=0,event_support_requests=0;
#endif
#endif
  GpuPointCovariance* device_fixed = nullptr;
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
  std::unique_ptr<TangentCurvatureStorage20261006> tangent_forward,tangent_reverse;
  bool tangent_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
  bool float_proposal_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
  bool float_rankfold_request=false;
  int* float_rankfold_unsafe=nullptr;
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
  bool float_reverse_block_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
  bool float_forward_block_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
  bool float_two_warp_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
  bool float_bit_domain_request=false;
#endif
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  detail::PosePreparedGuardTicket20261006 proposal_guard_ticket;
  bool last_pose_guard_used=false;
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  std::unique_ptr<fixed_rotation_precision_20261006::Side> rotation_forward,rotation_reverse;
  std::array<std::uint64_t,17> rotation_key{};
  bool rotation_request=false,rotation_ready=false,rotation_counts_ready=false;
  std::uint64_t rotation_generation=0;
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  std::unique_ptr<support_safe_radius_20261006::Side> support_forward,support_reverse;
  bool support_unit_geometry=true,support_unit_queries=true,support_capture_failed=false;
#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
  std::array<std::uint64_t,20> support_retained_key{};
  std::uint64_t support_retained_generation=0;bool support_retained_ready=false;
#endif
#endif
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
  GpuPointCovariance* device_fixed_body = nullptr;
#endif
  GpuPointCovariance* device_moving_raw = nullptr;
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
  bool inverse_input_bounded=true;
  bool inverse_pose_bounded=false;
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
  double* device_fixed_body_fields=nullptr;
  double* device_moving_raw_fields=nullptr;
#endif
  GpuMovingPose* device_moving_pose = nullptr;
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  // One result only, owned by this cloud pair. Both pinned host buffers and
  // both device query/support buffers still describe the immediately preceding
  // full evaluation. Any operation that can overwrite them invalidates it.
  std::array<std::uint64_t,12> identical_pose{};
  std::array<std::uint64_t,20> identical_key{};
  bool identical_pose_known=false, identical_ready=false;
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
  bool identical_native_score_only=false;
#endif
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
  bool identical_summed=false;
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  bool identical_totals_only=false, query_payload_omitted=false;
#endif
  std::uint64_t identical_calls=0, identical_hits=0;
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  bool identical_prepared=false;
  std::uint64_t identical_prepare_calls=0, identical_prepare_skips=0;
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
  std::array<std::uint64_t,12> audit_pose{};
  using AuditKey=std::array<std::uint64_t,22>;
  std::set<AuditKey> audit_keys;
  AuditKey audit_last{};
  std::uint64_t audit_mass_epoch=0,audit_calls=0,audit_repeated=0,audit_consecutive=0;
  bool audit_pose_known=false;
#ifdef GCVO_GPU_TEMPERATURE_COMPONENT_AUDIT_20261004
  std::set<AuditKey> audit_component_keys;
  AuditKey audit_component_last{};
  std::uint64_t audit_temperature_only_consecutive=0,audit_component_repeated=0;
#endif
#endif
#ifdef GCVO_GPU_LAZY_WORLD_POSE_20261004
  GpuRigidPose lazy_world_pose{};
  bool world_pose_ready = false;
#endif
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
  GpuRigidPose current_rigid_pose{};
#endif
  double4* device_forward_queries = nullptr;
  double4* device_reverse_queries = nullptr;
#ifdef GCVO_GPU_NEIGHBOR_CACHE_AUDIT_20261005
  std::uint32_t* device_forward_cache_partners=nullptr;
  std::uint32_t* device_reverse_cache_partners=nullptr;
#endif
  GpuQuerySystem* device_query_systems = nullptr;
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
  GpuCompactQuerySystem20261004* device_compact_forward = nullptr;
  GpuCompactQuerySystem20261004* device_compact_reverse = nullptr;
  bool full_forward_needs_expansion = false;
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
  double* device_forward_soa = nullptr;
  double* device_reverse_soa = nullptr;
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  double* device_forward_schedule = nullptr;
  double* device_reverse_schedule = nullptr;
  double* device_forward_partitions = nullptr;
  double* device_reverse_partitions = nullptr;
  cudaEvent_t trial_reverse_ready = nullptr;
  cudaEvent_t trial_gate_ready = nullptr;
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  V3KernelParameters cached_trial_parameters{};
  Eigen::Isometry3d cached_trial_pose = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d prepared_trial_pose = Eigen::Isometry3d::Identity();
  bool cached_trial_ready = false;
  bool cached_trial_normals_pending = false;
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
  double* device_reciprocal_components = nullptr;
  cudaEvent_t reciprocal_ready_event = nullptr;
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
  long long* device_reciprocal_map = nullptr;
#endif
#ifdef GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS
  unsigned long long* device_base_work = nullptr;
  int base_work_maximum_neighbors = 0;
#endif
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
  unsigned long long* device_zero_work = nullptr;
  int zero_work_maximum_neighbors = 0;
#endif
// ROUNDED_WORK_MEMBER_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
  unsigned long long* device_rounded_work = nullptr;
  int rounded_maximum_neighbors = 0;
#endif
// ROUNDED_WORK_MEMBER_END
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
  GpuBodyWarpComponent* device_forward_components = nullptr;
  GpuBodyWarpComponent* device_reverse_components = nullptr;
#endif
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
  GpuQuerySystem* device_forward_oracle = nullptr;
  GpuQuerySystem* device_reverse_oracle = nullptr;
  int* device_forward_audit_index = nullptr;
  int* device_reverse_audit_index = nullptr;
  double* device_forward_audit_maxima = nullptr;
  double* device_reverse_audit_maxima = nullptr;
  std::size_t body_audit_queries = 0;
  bool body_audit_failed = false;
#endif
  GpuBlockSystem* device_reduced_systems = nullptr;
#ifdef GCVO_GPU_KD_QUERY_REFRESH_20261004
  std::uint32_t* device_forward_refresh_order = nullptr;
  std::uint32_t* device_reverse_refresh_order = nullptr;
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
  std::uint32_t* device_forward_order = nullptr;
  std::uint32_t* device_reverse_order = nullptr;
#endif
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
  double* device_fixed_masses = nullptr;
  double* device_moving_masses = nullptr;
#endif
#ifdef GCVO_GPU_DUAL_STREAM
  GpuQuerySystem* device_query_systems_reverse = nullptr;
  GpuBlockSystem* device_reduced_systems_reverse = nullptr;
  GpuBlockSystem* host_reduced_forward = nullptr;
  GpuBlockSystem* host_reduced_reverse = nullptr;
  cudaStream_t forward_stream = nullptr;
  cudaStream_t reverse_stream = nullptr;
  cudaEvent_t pose_event = nullptr;
// POSTERIOR_SERIAL_MEMBER_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
  cudaEvent_t posterior_forward_ready = nullptr;
#endif
// POSTERIOR_SERIAL_MEMBER_END
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
  cudaGraphExec_t solver_graph_execution = nullptr;
  cudaEvent_t graph_fork_event = nullptr;
  cudaEvent_t graph_join_event = nullptr;
  V3KernelParameters graph_parameters{};
  std::size_t graph_captures = 0;
  std::size_t graph_replays = 0;
  std::size_t graph_native_evaluations = 0;
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
  double* device_graph_temperature=nullptr;
  double* host_graph_temperature=nullptr;
  bool graph_temperature_ready=false;
  std::size_t graph_temperature_uploads=0;
  void invalidate_dense_graph() {
    if (solver_graph_execution) {
      check(cudaGraphExecDestroy(solver_graph_execution),"GPU public-lifecycle graph invalidation");
      solver_graph_execution=nullptr;
    }
  }
#endif
#endif
  // Diagnostic-only stage boundaries; absent from production evaluations.
  std::array<cudaEvent_t, 5> forward_timing_events{};
  std::array<cudaEvent_t, 5> reverse_timing_events{};
#endif
  std::vector<GpuMovingPose> host_moving_pose;
  std::vector<GpuQuerySystem> query_systems;
  std::vector<GpuBlockSystem> reduced_systems;
  std::size_t last_query_count = 0;
#ifdef GCVO_GPU_CERTIFIED_REUSE
  int last_neighbor_stride = 0;
  bool last_dual_ready = false;
#endif
#if defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
    defined(GCVO_GPU_ENERGY_TRIAL)
  int exact_support_stride = 0;
  bool exact_support_ready = false;
#endif
#ifdef GCVO_GPU_ENERGY_TRIAL
  Eigen::Isometry3d current_pose = Eigen::Isometry3d::Identity();
  Eigen::Isometry3d exact_support_pose = Eigen::Isometry3d::Identity();
#endif
  bool pose_ready = false;
#if defined(GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION) && defined(GCVO_GPU_BODY_QUERY_VALIDATE)
  std::size_t gaussian_evaluations = 0;
  std::size_t generic_body_evaluations = 0;
#endif
  bool device_pose_ready = false;
  bool timing_enabled = false;
  cudaEvent_t knn_start = nullptr;
  cudaEvent_t knn_stop = nullptr;
  cudaEvent_t posterior_start = nullptr;
  cudaEvent_t posterior_stop = nullptr;
  cudaEvent_t reduction_start = nullptr;
  cudaEvent_t reduction_stop = nullptr;
  V3GpuTiming timing;
};

V3PoseSystem::V3PoseSystem(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    int maximum_neighbors)
    : impl_(new Impl(fixed, moving, fixed_tree, moving_tree,
                     maximum_neighbors)) {}

V3PoseSystem::~V3PoseSystem() = default;

#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
GpuSupportSafeRadius20261006 V3PoseSystem::capture_last_support_safe_radius(
    const V3KernelParameters& parameters,const Eigen::Matrix<double,6,6>& metric) {
  Impl& backend=*impl_;using namespace support_safe_radius_20261006;
  try {
    std::array<std::uint64_t,20> key{};
    std::copy(backend.identical_pose.begin(),backend.identical_pose.end(),key.begin());key[12]=parameters.neighbors;
    const double values[6]={parameters.maximum_squared,parameters.temperature,parameters.bandwidth_squared,
        parameters.radial_scale_squared,parameters.outlier_energy,parameters.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));
    key[19]=parameters.compact_support_exempt_candidates;
    const bool finite=parameters.neighbors==4 && parameters.bandwidth_squared==0. &&
        parameters.maximum_squared>0. && std::isfinite(parameters.maximum_squared);
    const bool unbounded=(parameters.neighbors==16 || parameters.neighbors==32) &&
        parameters.maximum_squared==std::numeric_limits<double>::infinity() &&
        parameters.bandwidth_squared>=0. && std::isfinite(parameters.bandwidth_squared);
    if(!backend.pose_ready || !backend.device_pose_ready || !backend.identical_pose_known ||
        !backend.identical_ready || key!=backend.identical_key || !backend.last_dual_ready ||
        backend.coarse_aggregation || !backend.support_unit_geometry || !backend.support_unit_queries ||
        !backend.support_forward || !backend.support_reverse || parameters.temperature!=1. ||
        parameters.radial_scale_squared!=0. || parameters.compact_support_exempt_candidates!=0 ||
        parameters.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        !std::isfinite(parameters.outlier_energy) || (!finite && !unbounded) ||
        backend.fixed_count<=std::size_t(parameters.neighbors) ||
        backend.moving_count<=std::size_t(parameters.neighbors) ||
        backend.last_neighbor_stride!=parameters.neighbors+1)
      throw std::invalid_argument("support-safe capture requires matching original dense/full Gaussian support");
    Eigen::Matrix3d rotation;
    for(int r=0;r<3;++r)for(int c=0;c<3;++c)
      std::memcpy(&rotation(r,c),&backend.identical_pose[r*3+c],sizeof(double));
    const auto w=support_safe_radius_math_20261006::weights(metric,rotation);
    auto launch=[&](auto direction,Side& side,cudaStream_t stream) {
      constexpr bool forward=decltype(direction)::value;
      auto& knn=*(forward?backend.fixed_knn.impl_:backend.moving_knn.impl_);
      const std::size_t candidates=forward?backend.fixed_count:backend.moving_count;
      const double4* queries=forward?backend.device_forward_queries:backend.device_reverse_queries;
      check(cudaMemsetAsync(side.failure,0,sizeof(int),stream),"support-safe status reset");
      const std::uint32_t* ids=knn.result_indices;const double* distances=knn.result_distances;
      if(finite) {
#ifndef GCVO_GPU_SUPPORT_SAFE_PACKET_20261006
        check(cudaMemcpyAsync(side.ids,ids,side.queries*5*sizeof(std::uint32_t),cudaMemcpyDeviceToDevice,stream),"support-safe private IDs copy");
        check(cudaMemcpyAsync(side.distances,distances,side.queries*5*sizeof(double),cudaMemcpyDeviceToDevice,stream),"support-safe private distances copy");
#endif
        refinement_mask<<<static_cast<int>((side.queries+127)/128),128,0,stream>>>(
            ids,distances,side.mask,side.queries,candidates,parameters.maximum_squared);
        check(cudaGetLastError(),"support-safe refinement mask launch");
        // Original native heap and strict tie ordering; private outputs only.
        launch_exact_knn_kernel(knn.nodes,knn.boxes,knn.point_indices,knn.points,queries,
            static_cast<int>(side.queries),5,side.ids,side.distances,side.failure,side.mask,stream,DBL_MAX);
        check(cudaGetLastError(),"support-safe masked outside witness search");
        ids=side.ids;distances=side.distances;
      }
      support_safe_radius_20261006::reduce<forward><<<static_cast<int>(side.block_count),32,0,stream>>>(
          knn.result_indices,knn.result_distances,ids,distances,finite?side.mask:nullptr,
          backend.device_moving_raw,backend.device_reverse_queries,side.queries,candidates,parameters.neighbors,
          parameters.maximum_squared,w.rotation,w.translation,w.forward_rotation,w.reverse_gram,side.blocks,side.failure);
      check(cudaGetLastError(),"support-safe streaming minima launch");
#ifdef GCVO_GPU_SUPPORT_SAFE_STATUS_TEST_20261006
      const char* fault=std::getenv("FPCVO_SUPPORT_SAFE_TEST_STATUS");
      if(fault && std::strcmp(fault,forward?"forward":"reverse")==0)
        check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"support-safe actual test fault");
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_PACKET_20261006
      check(cudaMemcpyAsync(side.host,side.blocks,side.block_count*sizeof(Block)+sizeof(int),cudaMemcpyDeviceToHost,stream),"support-safe pinned minima and status download");
#else
      check(cudaMemcpyAsync(side.host,side.blocks,side.block_count*sizeof(Block),cudaMemcpyDeviceToHost,stream),"support-safe minima download");
      check(cudaMemcpyAsync(&side.host_failure,side.failure,sizeof(int),cudaMemcpyDeviceToHost,stream),"support-safe status download");
#endif
    };
    launch(std::true_type{},*backend.support_forward,backend.forward_stream);
    launch(std::false_type{},*backend.support_reverse,backend.reverse_stream);
    check(cudaStreamSynchronize(backend.forward_stream),"support-safe forward completion");
    check(cudaStreamSynchronize(backend.reverse_stream),"support-safe reverse completion");
    GpuSupportSafeRadius20261006 out;out.radius=DBL_MAX;
    out.forward_queries=backend.moving_count;out.reverse_queries=backend.fixed_count;
    for(auto* side:{backend.support_forward.get(),backend.support_reverse.get()}) {
#ifdef GCVO_GPU_SUPPORT_SAFE_PACKET_20261006
      std::memcpy(&side->host_failure,side->host+side->block_count,sizeof(int));
#endif
      if(side->host_failure)throw std::runtime_error("support-safe traversal/geometry/status failed");
      for(std::size_t i=0;i<side->block_count;++i) {
        const Block& b=side->host[i];
        if(!std::isfinite(b.radius) || b.radius<0.)throw std::runtime_error("invalid support-safe block minimum");
        out.radius=std::min(out.radius,b.radius);out.uncertifiable_queries+=b.uncertifiable;out.refined_queries+=b.refined;
      }
    }
    return out;
  } catch(...) {
    cudaStreamSynchronize(backend.forward_stream);cudaStreamSynchronize(backend.reverse_stream);
    backend.identical_ready=false;backend.last_dual_ready=false;
    backend.support_capture_failed=true;
#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
    backend.support_retained_ready=false;
#endif
    throw;
  }
}
#endif

#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
std::uint64_t V3PoseSystem::retain_last_support_safe_anchor(const V3KernelParameters& p) {
  Impl& b=*impl_;using namespace support_safe_radius_20261006;
  b.support_retained_ready=false;
  try {
    std::array<std::uint64_t,20> key{};
    std::copy(b.identical_pose.begin(),b.identical_pose.end(),key.begin());key[12]=p.neighbors;
    const double values[6]={p.maximum_squared,p.temperature,p.bandwidth_squared,p.radial_scale_squared,p.outlier_energy,p.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));key[19]=p.compact_support_exempt_candidates;
    const bool finite=p.neighbors==4 && p.bandwidth_squared==0. && p.maximum_squared>0. && std::isfinite(p.maximum_squared);
    const bool unbounded=(p.neighbors==16 || p.neighbors==32) && p.maximum_squared==std::numeric_limits<double>::infinity() &&
        p.bandwidth_squared>=0. && std::isfinite(p.bandwidth_squared);
    if(!b.pose_ready || !b.device_pose_ready || !b.identical_pose_known || !b.identical_ready || key!=b.identical_key ||
        !b.last_dual_ready || b.support_capture_failed || b.coarse_aggregation || !b.support_unit_geometry || !b.support_unit_queries ||
        !b.support_forward || !b.support_reverse || p.temperature!=1. || p.radial_scale_squared!=0. ||
        p.compact_support_exempt_candidates!=0 || p.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        !std::isfinite(p.outlier_energy) || (!finite && !unbounded) || b.fixed_count<=std::size_t(p.neighbors) ||
        b.moving_count<=std::size_t(p.neighbors) || b.last_neighbor_stride!=p.neighbors+1 ||
        b.support_retained_generation==std::numeric_limits<std::uint64_t>::max())
      throw std::invalid_argument("support-safe retention requires matching original dense/full key");
    auto launch=[&](auto direction,Side& side,cudaStream_t stream) {
      constexpr bool forward=decltype(direction)::value;
      auto& knn=*(forward?b.fixed_knn.impl_:b.moving_knn.impl_);
      retain<forward><<<static_cast<int>((side.queries+127)/128),128,0,stream>>>(knn.result_indices,knn.result_distances,
          b.device_moving_raw,forward?b.device_forward_queries:b.device_reverse_queries,side.queries,
          forward?b.fixed_count:b.moving_count,p.neighbors,p.maximum_squared,side.retained,side.retained_queries,side.retained_mask);
      check(cudaGetLastError(),"private retained support pack launch");
    };
    launch(std::true_type{},*b.support_forward,b.forward_stream);
    launch(std::false_type{},*b.support_reverse,b.reverse_stream);
    // Explicitly finish ALL readers before any ordinary pose/result writer.
    check(cudaStreamSynchronize(b.forward_stream),"private retained forward pack completion");
    check(cudaStreamSynchronize(b.reverse_stream),"private retained reverse pack completion");
    b.support_retained_key=key;b.support_retained_ready=true;
    return ++b.support_retained_generation;
  } catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.support_retained_ready=false;b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;throw;
  }
}

GpuSupportSafeRadius20261006 V3PoseSystem::capture_retained_support_safe_radius(
    const V3KernelParameters& p,const Eigen::Matrix<double,6,6>& metric,std::uint64_t generation) {
  Impl& b=*impl_;using namespace support_safe_radius_20261006;
  try {
    auto key=b.support_retained_key;key[12]=p.neighbors;
    const double values[6]={p.maximum_squared,p.temperature,p.bandwidth_squared,p.radial_scale_squared,p.outlier_energy,p.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));key[19]=p.compact_support_exempt_candidates;
    if(!b.support_retained_ready || !generation || generation!=b.support_retained_generation || key!=b.support_retained_key ||
        b.support_capture_failed || !b.support_unit_geometry || !b.support_unit_queries)
      throw std::invalid_argument("stale or invalid private support witness generation/domain");
    Eigen::Matrix3d rotation;
    for(int r=0;r<3;++r)for(int c=0;c<3;++c)std::memcpy(&rotation(r,c),&key[r*3+c],sizeof(double));
    const auto w=support_safe_radius_math_20261006::weights(metric,rotation);
    const bool finite=std::isfinite(p.maximum_squared);
    auto launch=[&](auto direction,Side& side,cudaStream_t stream) {
      constexpr bool forward=decltype(direction)::value;
      auto& knn=*(forward?b.fixed_knn.impl_:b.moving_knn.impl_);
      const std::size_t candidates=forward?b.fixed_count:b.moving_count;
      check(cudaMemsetAsync(side.failure,0,sizeof(int),stream),"retained private status reset");
      if(finite) {
        launch_exact_knn_kernel(knn.nodes,knn.boxes,knn.point_indices,knn.points,side.retained_queries,
            static_cast<int>(side.queries),5,side.ids,side.distances,side.failure,side.retained_mask,stream,DBL_MAX);
        check(cudaGetLastError(),"retained original masked outside search");
      }
      reduce_retained<forward><<<static_cast<int>(side.block_count),32,0,stream>>>(side.retained,side.retained_mask,
          side.ids,side.distances,side.queries,candidates,p.neighbors,p.maximum_squared,
          w.rotation,w.translation,w.forward_rotation,w.reverse_gram,side.blocks,side.failure);
      check(cudaGetLastError(),"retained original radius reduction");
#ifdef GCVO_GPU_SUPPORT_SAFE_STATUS_TEST_20261006
      const char* fault=std::getenv("FPCVO_SUPPORT_SAFE_TEST_STATUS");
      if(fault && std::strcmp(fault,forward?"forward":"reverse")==0)
        check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"retained actual test fault");
#endif
      check(cudaMemcpyAsync(side.host,side.blocks,side.block_count*sizeof(Block)+sizeof(int),cudaMemcpyDeviceToHost,stream),
          "retained pinned minima and status download");
    };
    launch(std::true_type{},*b.support_forward,b.forward_stream);
    launch(std::false_type{},*b.support_reverse,b.reverse_stream);
    check(cudaStreamSynchronize(b.forward_stream),"retained forward completion");
    check(cudaStreamSynchronize(b.reverse_stream),"retained reverse completion");
    GpuSupportSafeRadius20261006 out;out.radius=DBL_MAX;out.forward_queries=b.moving_count;out.reverse_queries=b.fixed_count;
    for(auto* side:{b.support_forward.get(),b.support_reverse.get()}) {
      std::memcpy(&side->host_failure,side->host+side->block_count,sizeof(int));
      if(side->host_failure)throw std::runtime_error("retained support traversal/geometry/status failed");
      for(std::size_t i=0;i<side->block_count;++i) {
        const auto& block=side->host[i];
        if(!std::isfinite(block.radius) || block.radius<0.)throw std::runtime_error("invalid retained block minimum");
        out.radius=std::min(out.radius,block.radius);out.uncertifiable_queries+=block.uncertifiable;out.refined_queries+=block.refined;
      }
    }
    return out;
  } catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.support_retained_ready=false;b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;throw;
  }
}
#endif

#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
V3PoseSystem::V3PoseSystem(
    const small_gicp::PointCloud& fixed_queries,
    const small_gicp::PointCloud& moving_queries,
    const CoarseAggregationSide& fixed_candidates,
    const CoarseAggregationSide& moving_candidates,
    int maximum_neighbors)
    : impl_(new Impl(fixed_queries, moving_queries,
                     *checked_coarse_side_20261005(fixed_candidates).tree,
                     *checked_coarse_side_20261005(moving_candidates).tree,
                     maximum_neighbors, &fixed_candidates, &moving_candidates)) {}

KnnBatch V3PoseSystem::audit_coarse_neighbors(bool query_moving) const {
  const auto& backend = *impl_;
  if (!backend.coarse_aggregation || !backend.last_dual_ready || backend.last_neighbor_stride <= 1)
    throw std::logic_error("no hybrid neighbor batch to audit");
  auto& knn = *(query_moving ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
  int failures = 0;
  check(cudaMemcpy(&failures, knn.failure_count, sizeof(int), cudaMemcpyDeviceToHost), "GPU hybrid audit status");
  if (failures) throw std::runtime_error("cannot audit failed hybrid traversal");
  KnnBatch out;
  out.query_count = query_moving ? backend.moving_count : backend.fixed_count;
  out.neighbors = backend.last_neighbor_stride;
  out.indices.resize(out.query_count*out.neighbors);
  out.squared_distances.resize(out.indices.size());
  check(cudaMemcpy(out.indices.data(), knn.result_indices, out.indices.size()*sizeof(std::uint32_t),
      cudaMemcpyDeviceToHost), "GPU hybrid audit IDs");
  check(cudaMemcpy(out.squared_distances.data(), knn.result_distances, out.indices.size()*sizeof(double),
      cudaMemcpyDeviceToHost), "GPU hybrid audit distances");
  return out;
}
#endif

#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
void V3PoseSystem::set_query_masses(
    const std::vector<double>& fixed_masses,
    const std::vector<double>& moving_masses) {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  backend.proposal_guard_ticket.invalidate();
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  backend.rotation_ready=false;backend.rotation_counts_ready=false;
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  backend.support_unit_queries=false;
#ifdef GCVO_GPU_SUPPORT_SAFE_DEFERRED_20261006
  backend.support_retained_ready=false;
#endif
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event.reset();
#endif
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
  backend.affine_events.reset();
#endif
#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
  // Even a rejected mass-upload attempt must not validate stale affine input.
  backend.affine_unit_queries=false;
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
  backend.invalidate_dense_graph();  // Captured mass pointers must not be stale.
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_ready=false;
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
  ++backend.audit_mass_epoch;
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  backend.cached_trial_ready = false;
#endif
  if (backend.device_fixed_masses || backend.device_moving_masses)
    throw std::logic_error("GPU query masses were already uploaded");
  if (fixed_masses.size() != backend.fixed_count ||
      moving_masses.size() != backend.moving_count ||
      !std::all_of(fixed_masses.begin(), fixed_masses.end(),
                   [](double mass) { return std::isfinite(mass) && mass >= 0.0; }) ||
      !std::all_of(moving_masses.begin(), moving_masses.end(),
                   [](double mass) { return std::isfinite(mass) && mass >= 0.0; }))
    throw std::invalid_argument("invalid GPU query masses");
  allocate(&backend.device_fixed_masses, fixed_masses.size(),
           "GPU fixed query masses");
  allocate(&backend.device_moving_masses, moving_masses.size(),
           "GPU moving query masses");
  check(cudaMemcpy(backend.device_fixed_masses, fixed_masses.data(),
                   fixed_masses.size() * sizeof(double), cudaMemcpyHostToDevice),
        "GPU fixed query mass upload");
  check(cudaMemcpy(backend.device_moving_masses, moving_masses.data(),
                   moving_masses.size() * sizeof(double), cudaMemcpyHostToDevice),
        "GPU moving query mass upload");
#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
  backend.affine_unit_queries=
      std::all_of(fixed_masses.begin(),fixed_masses.end(),[](double m){return m==1.;}) &&
      std::all_of(moving_masses.begin(),moving_masses.end(),[](double m){return m==1.;});
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event_unit_queries=
      std::all_of(fixed_masses.begin(),fixed_masses.end(),[](double m){return m==1.;}) &&
      std::all_of(moving_masses.begin(),moving_masses.end(),[](double m){return m==1.;});
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  backend.support_unit_queries=
      std::all_of(fixed_masses.begin(),fixed_masses.end(),[](double m){return m==1.;}) &&
      std::all_of(moving_masses.begin(),moving_masses.end(),[](double m){return m==1.;});
#endif
}
#endif

void V3PoseSystem::set_pose(
    const std::vector<Eigen::Vector4d>& transformed_points,
    const std::vector<Eigen::Matrix3d>& transformed_covariances,
    const std::vector<Eigen::Matrix<double, 3, 6>>& jacobians) {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  backend.proposal_guard_ticket.invalidate();
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  backend.rotation_ready=false;backend.rotation_counts_ready=false;
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event.reset();
  backend.coarse_event_pose_known=false;
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  if (backend.coarse_aggregation)
    throw std::logic_error("coarse aggregation requires device-prepared bidirectional evaluation");
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
  backend.invalidate_dense_graph();
#endif
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
  backend.inverse_pose_bounded=false;
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_ready=false;
  backend.identical_pose_known=false;
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  backend.identical_prepared=false;
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
  backend.audit_pose_known=false;
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  backend.cached_trial_ready = false;
#endif
  if (transformed_points.size() != backend.moving_count ||
      transformed_covariances.size() != backend.moving_count ||
      jacobians.size() != backend.moving_count)
    throw std::invalid_argument("GPU pose-cache dimensions do not match cloud");
  const auto started = std::chrono::steady_clock::now();
  for (std::size_t index = 0; index < backend.moving_count; ++index) {
    auto& output = backend.host_moving_pose[index];
    const auto& point = transformed_points[index];
    output.point = make_double4(point.x(), point.y(), point.z(), point.w());
    for (int row = 0; row < 3; ++row) {
      for (int column = 0; column < 3; ++column)
        output.covariance[row * 3 + column] =
            transformed_covariances[index](row, column);
      for (int column = 0; column < 6; ++column)
        output.jacobian[row * 6 + column] = jacobians[index](row, column);
    }
  }
  check(cudaMemcpy(backend.device_moving_pose, backend.host_moving_pose.data(),
                   backend.moving_count * sizeof(GpuMovingPose),
                   cudaMemcpyHostToDevice), "GPU transformed pose upload");
  if (backend.timing_enabled)
    backend.timing.pose_prepare_upload_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
  advance_direct_precision_epoch(backend.direct_precision_epoch);
  backend.pose_ready = true;
  backend.device_pose_ready = false;
#ifdef GCVO_GPU_LAZY_WORLD_POSE_20261004
  backend.world_pose_ready = true;
#endif
}

void V3PoseSystem::set_pose_device(const Eigen::Isometry3d& transform) {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  // Never rearm from an old event, skipped prepare or failed launch.
  backend.proposal_guard_ticket.invalidate();backend.last_pose_guard_used=false;
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event_pose_known=false;
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  backend.cached_trial_ready = false;
  backend.prepared_trial_pose = transform;
#endif
#ifdef GCVO_GPU_ENERGY_TRIAL
  backend.current_pose = transform;
#endif
  GpuRigidPose pose{};
  for (int row = 0; row < 3; ++row) {
    pose.translation[row] = transform.translation()(row);
    for (int column = 0; column < 3; ++column)
      pose.rotation[row * 3 + column] = transform.linear()(row, column);
  }
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
  // For each prepared fixed covariance entry: two native 3-term products
  // imply |R^T C R| < 2^68 with input bounds 2^16 / 2^32. Adding the
  // raw moving covariance and bounded bandwidth keeps every |C| < 2^69.
  // This proof does not depend on orthogonality, SPD or the current residual.
  backend.inverse_pose_bounded=backend.inverse_input_bounded;
  for(double value:pose.rotation)
    backend.inverse_pose_bounded&=input_bounded_inverse_20261004::bounded(value,
        input_bounded_inverse_20261004::kRotationLimit);
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  std::array<std::uint64_t,12> pose_bits{};
  std::memcpy(pose_bits.data(),pose.rotation,sizeof(pose.rotation));
  std::memcpy(pose_bits.data()+9,pose.translation,sizeof(pose.translation));
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  const bool identical_preparation=backend.identical_prepared && backend.pose_ready &&
      backend.device_pose_ready && backend.identical_pose_known && pose_bits==backend.identical_pose;
  ++backend.identical_prepare_calls;
#endif
  if(!backend.identical_pose_known || pose_bits!=backend.identical_pose)
    backend.identical_ready=false;
  backend.identical_pose=pose_bits;
  backend.identical_pose_known=true;
  for(double value:pose.rotation)backend.identical_pose_known&=std::isfinite(value);
  for(double value:pose.translation)backend.identical_pose_known&=std::isfinite(value);
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  backend.rotation_counts_ready=false;
  if(!backend.identical_pose_known || !std::equal(pose_bits.begin(),pose_bits.begin()+9,backend.rotation_key.begin()))
    backend.rotation_ready=false;
#endif
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
  std::memcpy(backend.audit_pose.data(),pose.rotation,sizeof(pose.rotation));
  std::memcpy(backend.audit_pose.data()+9,pose.translation,sizeof(pose.translation));
  backend.audit_pose_known=true;
#endif
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
  backend.current_rigid_pose = pose;
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  if(identical_preparation) {
    // Reuse the same queries/covariances and their existing recorded event.
    // Single-direction/custom-query operations disable this before writing.
    ++backend.identical_prepare_skips;
    return;
  }
  backend.identical_prepared=false;
#endif
  const auto started = std::chrono::steady_clock::now();
  const std::size_t maximum = std::max(backend.fixed_count,
                                       backend.moving_count);
#if defined(GCVO_GPU_LAZY_WORLD_POSE_20261004) && !defined(GCVO_GPU_BODY_QUERY_VALIDATE)
  backend.lazy_world_pose = pose;
  backend.world_pose_ready = false;
  v3_prepare_pose_kernel<false,true,
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
      true
#else
      false
#endif
      ><<<static_cast<int>((maximum + 127) / 128), 128>>>(
#else
#ifdef GCVO_GPU_LAZY_WORLD_POSE_20261004
  backend.world_pose_ready = true;
#endif
  v3_prepare_pose_kernel<true,true,
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
      true
#else
      false
#endif
      ><<<static_cast<int>((maximum + 127) / 128), 128>>>(
#endif
      backend.device_fixed, static_cast<int>(backend.fixed_count),
      backend.device_moving_raw, static_cast<int>(backend.moving_count),
      pose, backend.device_moving_pose, backend.device_forward_queries,
      backend.device_reverse_queries
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
      , backend.device_fixed_body
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
      , backend.device_fixed_body_fields
#endif
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
      , reinterpret_cast<int*>(backend.device_reduced_systems+(backend.moving_count+31)/32)+1,
      reinterpret_cast<int*>(backend.device_reduced_systems_reverse+(backend.fixed_count+31)/32)+1,
#ifdef GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006
      3
#else
      1
#endif
#endif
      );
  check(cudaGetLastError(), "GPU V3 pose preparation launch");
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  if (backend.coarse_aggregation) {
    const int count = static_cast<int>(backend.coarse_fixed.count);
    v3_prepare_pose_kernel<false,false><<<(count+127)/128,128>>>(
        backend.coarse_fixed.raw, count, nullptr, 0, pose, nullptr, nullptr, nullptr,
        backend.coarse_fixed.body);
    check(cudaGetLastError(), "GPU coarse candidate pose preparation");
    coarse_rotate_scatter_20261005<<<(count+127)/128,128>>>(
        backend.coarse_fixed.scatter, count, pose, backend.coarse_fixed.body_scatter);
    check(cudaGetLastError(), "GPU coarse scatter rotation");
  }
#endif
#ifdef GCVO_GPU_DUAL_STREAM
  check(cudaEventRecord(backend.pose_event), "GPU V3 pose-ready record");
#endif
  if (backend.timing_enabled) {
    check(cudaDeviceSynchronize(), "GPU V3 pose preparation timer sync");
    backend.timing.pose_prepare_upload_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
  }
  advance_direct_precision_epoch(backend.direct_precision_epoch);
  backend.pose_ready = true;
  backend.device_pose_ready = true;
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event_pose_known=transform.matrix().allFinite();
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  backend.identical_prepared=backend.identical_pose_known;
#endif
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  backend.proposal_guard_ticket.arm();
#endif
}

#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
GpuCoarseEventFields20261005 V3PoseSystem::capture_coarse_event_anchor(const V3KernelParameters& parameters) {
  return coarse_event_prepared(parameters,true);
}

GpuCoarseEventFields20261005 V3PoseSystem::evaluate_coarse_support_event(const V3KernelParameters& parameters) {
  return coarse_event_prepared(parameters,false);
}

GpuCoarseEventFields20261005 V3PoseSystem::coarse_event_prepared(const V3KernelParameters& parameters,bool capture) {
  Impl& backend=*impl_;
  using namespace coarse_event_resident_20261005;
  try {
    if (!backend.pose_ready || !backend.device_pose_ready || !backend.coarse_event_pose_known ||
        !backend.coarse_event_unit_queries || parameters.temperature!=1. ||
        parameters.maximum_squared!=std::numeric_limits<double>::infinity() ||
        parameters.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        parameters.radial_scale_squared!=0. || parameters.compact_support_exempt_candidates!=0 ||
        !(parameters.bandwidth_squared>0.) || !std::isfinite(parameters.bandwidth_squared) ||
        !std::isfinite(parameters.outlier_energy) ||
        parameters.neighbors!=(backend.coarse_aggregation ? 8 : 32))
      throw std::invalid_argument("coarse event requires the ordinary unbounded unit-mass K32/A3_K8 target");
    const int nf=static_cast<int>(backend.fixed_count),nm=static_cast<int>(backend.moving_count);
    const int nfc=static_cast<int>(backend.coarse_aggregation ? backend.coarse_fixed.count : backend.fixed_count);
    const int nmc=static_cast<int>(backend.coarse_aggregation ? backend.coarse_moving.count : backend.moving_count);
    if (nf<=0 || nm<=0 || nfc<parameters.neighbors+1 || nmc<parameters.neighbors+1)
      throw std::invalid_argument("coarse event requires complete K+1 candidate witnesses");
    if (!capture && (!backend.coarse_event || !backend.coarse_event->anchor_ready ||
        !same_parameters(parameters,backend.coarse_event->parameters)))
      throw std::invalid_argument("coarse event has no matching current-pair anchor");
    if (capture && (!backend.coarse_event || backend.coarse_event->parameters.neighbors!=parameters.neighbors)) {
      auto state=std::make_unique<State>();
      state->forward.init(nm,nfc,parameters.neighbors);
      state->reverse.init(nf,nmc,parameters.neighbors);
      backend.coarse_event=std::move(state);
    }
    auto& state=*backend.coarse_event;
    if (capture) { state.anchor_ready=false;state.parameters=parameters; }
    backend.coarse_event_was_last=true;
    bool reuse_original_support=false;
#ifdef GCVO_GPU_EVENT_EXACT_SUPPORT_REUSE_20261005
    std::array<std::uint64_t,20> event_request{};
    std::copy(backend.identical_pose.begin(),backend.identical_pose.end(),event_request.begin());
    event_request[12]=parameters.neighbors;
    const double event_values[6]={parameters.maximum_squared,parameters.temperature,
        parameters.bandwidth_squared,parameters.radial_scale_squared,parameters.outlier_energy,parameters.compact_support_squared};
    for (int i=0;i<6;++i) std::memcpy(&event_request[13+i],&event_values[i],sizeof(double));
    event_request[19]=parameters.compact_support_exempt_candidates;
    reuse_original_support=backend.identical_pose_known && backend.identical_ready && event_request==backend.identical_key;
    ++backend.event_support_requests;
    backend.event_support_reuses+=reuse_original_support;
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
    backend.identical_ready=false;  // KNN buffers will change; never reuse an older normal hit
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
    backend.last_neighbor_stride=parameters.neighbors+1;
    backend.last_dual_ready=true;
#endif
    GpuCoarseEventFields20261005 result{};
    result.response_present=capture;
    auto direction=[&](bool forward,Side& side,cudaStream_t stream) {
      auto& knn=*(forward ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
      check(cudaStreamWaitEvent(stream,backend.pose_event),"event prepared pose wait");
      if (!reuse_original_support)
        knn.search_prepared_device(forward ? backend.device_forward_queries : backend.device_reverse_queries,
            side.queries,parameters.neighbors+1,nullptr,nullptr,stream,parameters.maximum_squared);
      const auto* q=forward ? backend.device_moving_raw : backend.device_fixed_body;
      const auto* c=forward ? (backend.coarse_aggregation ? backend.coarse_fixed.body : backend.device_fixed_body)
                           : (backend.coarse_aggregation ? backend.coarse_moving.raw : backend.device_moving_raw);
      const double* scatter=backend.coarse_aggregation ?
          (forward ? backend.coarse_fixed.body_scatter : backend.coarse_moving.scatter) : nullptr;
      const double* log_mass=backend.coarse_aggregation ?
          (forward ? backend.coarse_fixed.log_mass : backend.coarse_moving.log_mass) : nullptr;
      pack<<<(side.queries+127)/128,128,0,stream>>>(q,side.queries,nullptr,nullptr,side.q.p);
      pack<<<(side.candidates+127)/128,128,0,stream>>>(c,side.candidates,scatter,log_mass,side.c.p);
      compact_ids<<<(side.queries*side.K+127)/128,128,0,stream>>>(knn.result_indices,side.queries,side.K,side.current.p);
      check(cudaGetLastError(),"event resident geometry/support preparation");
      check(cudaMemsetAsync(side.failure.p,0,sizeof(int),stream),"event status clear");
      check(cudaMemsetAsync(side.counts.p,0,2*sizeof(unsigned long long),stream),"event counts clear");
      const int fields=capture ? 43 : 7;
      if (capture) {
        check(cudaMemcpyAsync(side.anchor.p,side.current.p,
            static_cast<std::size_t>(side.queries)*side.K*sizeof(std::uint32_t),cudaMemcpyDeviceToDevice,stream),
            "event immutable anchor support capture");
#ifdef GCVO_GPU_EVENT_WARP_RESPONSE_20261005
        native_force_warp_response_20261005::evaluate_response<<<(side.queries+3)/4,128,0,stream>>>(
#elif defined(GCVO_GPU_EVENT_RANK_RESPONSE_20261005)
        native_force_rank_response_20261005::evaluate_response<<<(side.queries+63)/64,64,0,stream>>>(
#else
        native_force_response_20261005::evaluate_response<<<(side.queries+63)/64,64,0,stream>>>(
#endif
            side.q.p,side.c.p,side.current.p,side.queries,side.candidates,side.K,!forward,
            parameters.bandwidth_squared,parameters.temperature,parameters.outlier_energy,side.out.p,side.failure.p);
        reduce<43><<<(side.queries+31)/32,32,0,stream>>>(side.out.p,side.queries,side.blocks.p);
      } else {
        sparse_support_jump_20261005::evaluate<<<(side.queries+127)/128,128,0,stream>>>(
            side.q.p,side.c.p,side.anchor.p,side.current.p,side.queries,side.candidates,side.K,!forward,
            parameters.bandwidth_squared,parameters.temperature,parameters.outlier_energy,
            side.out.p,side.counts.p,side.failure.p);
        reduce<7><<<(side.queries+31)/32,32,0,stream>>>(side.out.p,side.queries,side.blocks.p);
      }
      check(cudaGetLastError(),"event resident response/jump launch");
#ifdef GCVO_GPU_COARSE_EVENT_TEST_STATUS_20261005
      // Test-only device status fault, NOT linked by any registration driver.
      const char* status_fault=std::getenv("FPCVO_EVENT_TEST_STATUS");
      const char* numerical=forward ? "numerical_forward" : "numerical_reverse";
      const char* traversal=forward ? "traversal_forward" : "traversal_reverse";
      if (status_fault && std::strcmp(status_fault,numerical)==0)
        check(cudaMemsetAsync(side.failure.p,1,sizeof(int),stream),"injected event numerical status");
      if (status_fault && std::strcmp(status_fault,traversal)==0)
        check(cudaMemsetAsync(knn.failure_count,1,sizeof(int),stream),"injected event traversal status");
#endif
      const int blocks=(side.queries+31)/32;
      check(cudaMemcpyAsync(side.host.p,side.blocks.p,
          static_cast<std::size_t>(blocks)*fields*sizeof(double),cudaMemcpyDeviceToHost,stream),"event small block download");
    };
    // Start both original direction streams BEFORE waiting/folding either.
    direction(true,state.forward,backend.forward_stream);
    direction(false,state.reverse,backend.reverse_stream);
    auto finish=[&](bool forward,Side& side,cudaStream_t stream) {
      auto& knn=*(forward ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
      const int fields=capture ? 43 : 7;
      const int blocks=(side.queries+31)/32;
      check(cudaStreamSynchronize(stream),"event direction synchronization");
      int failure=0,traversal=0;
      unsigned long long counts[2]{};
      check(cudaMemcpy(&failure,side.failure.p,sizeof(int),cudaMemcpyDeviceToHost),"event numerical status");
      check(cudaMemcpy(&traversal,knn.failure_count,sizeof(int),cudaMemcpyDeviceToHost),"event traversal status");
      check(cudaMemcpy(counts,side.counts.p,sizeof(counts),cudaMemcpyDeviceToHost),"event unique work counts");
      if (failure || traversal) throw std::runtime_error("coarse event numerical/traversal failure");
      double total[43]{};
      for (int block=0;block<blocks;++block) for (int field=0;field<fields;++field)
        total[field]+=side.host.p[block*fields+field];
      for (int field=0;field<fields;++field)
        if (!std::isfinite(total[field])) throw std::runtime_error("nonfinite coarse event reduction");
      const double factor=.5/side.queries;
      result.energy+=factor*total[0];
      for (int i=0;i<6;++i) result.gradient[i]+=factor*total[1+i];
      if (capture) for (int i=0;i<36;++i) result.force_response[i]+=factor*total[7+i];
      result.changed_queries+=counts[0];result.union_components+=counts[1];
    };
    finish(true,state.forward,backend.forward_stream);
    finish(false,state.reverse,backend.reverse_stream);
    if (capture) state.anchor_ready=true;
    return result;
  } catch (...) {
    cudaStreamSynchronize(backend.forward_stream);cudaStreamSynchronize(backend.reverse_stream);
    backend.coarse_event.reset();
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
    backend.identical_ready=false;
#endif
    throw;
  }
}
#endif

void V3PoseSystem::launch_query_system(
    bool query_moving, const std::vector<Eigen::Vector4d>* queries,
    const V3KernelParameters& parameters) {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  backend.rotation_ready=false;backend.rotation_counts_ready=false;
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  if (backend.coarse_aggregation)
    throw std::logic_error("coarse aggregation supports only bidirectional device-prepared evaluation");
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
  // This public route may change per-tree batch metadata and cached anchors.
  // Rebuild on the next dual request rather than replay a stale host branch.
  backend.invalidate_dense_graph();
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_ready=false;
#endif
#ifdef GCVO_GPU_SKIP_IDENTICAL_POSE_20261004
  backend.identical_prepared=false;
#endif
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  backend.cached_trial_ready = false;
#endif
  const std::size_t query_count =
      query_moving ? backend.moving_count : backend.fixed_count;
  if (!backend.pose_ready || parameters.neighbors <= 0 ||
      !(parameters.temperature > 0.0) ||
      query_count == 0 ||
      (queries ? queries->size() != query_count
               : !backend.device_pose_ready))
    throw std::invalid_argument("invalid GPU V3 query-system request");
  backend.last_query_count = query_count;
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  backend.query_payload_omitted=false;
#endif
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
  backend.full_forward_needs_expansion = false;
#endif
#ifdef GCVO_GPU_LAZY_WORLD_POSE_20261004
  // Public single-direction world-coordinate APIs retain their original
  // behavior. Materialize the unused world payload only if actually needed.
  if (!backend.world_pose_ready) {
    const auto maximum = std::max(backend.fixed_count, backend.moving_count);
    v3_prepare_pose_kernel<true><<<static_cast<int>((maximum + 127) / 128), 128>>>(
        backend.device_fixed, static_cast<int>(backend.fixed_count),
        backend.device_moving_raw, static_cast<int>(backend.moving_count),
        backend.lazy_world_pose, backend.device_moving_pose,
        backend.device_forward_queries, backend.device_reverse_queries,
        backend.device_fixed_body
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
        , backend.device_fixed_body_fields
#endif
        );
    check(cudaGetLastError(), "GPU lazy world-pose materialization launch");
    backend.world_pose_ready = true;
  }
#endif
  ExactKnnTree::Impl& knn = *(query_moving
      ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
  double query_upload_seconds = 0.0;
  if (queries) {
    knn.search_device(*queries, parameters.neighbors + 1,
                      backend.timing_enabled ? backend.knn_start : nullptr,
                      backend.timing_enabled ? backend.knn_stop : nullptr,
                      backend.timing_enabled ? &query_upload_seconds : nullptr);
  } else {
    knn.search_prepared_device(
        query_moving ? backend.device_forward_queries
                     : backend.device_reverse_queries,
        query_count, parameters.neighbors + 1,
        backend.timing_enabled ? backend.knn_start : nullptr,
        backend.timing_enabled ? backend.knn_stop : nullptr
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
        , nullptr, parameters.maximum_squared,
        query_moving ? backend.device_forward_order
                     : backend.device_reverse_order
#endif
        );
  }
  if (backend.timing_enabled)
    check(cudaEventRecord(backend.posterior_start),
          "GPU posterior timer start");
  if(parameters.direct_score_enabled) launch_direct_refined(
      backend.device_fixed, backend.device_moving_pose,
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
      backend.device_moving_raw,
#endif
      static_cast<int>(backend.fixed_count),
      static_cast<int>(backend.moving_count),
      knn.result_indices, knn.result_distances,
      static_cast<int>(query_count), query_moving,
      parameters,
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
      backend.current_rigid_pose,
#endif
      backend.device_query_systems
#ifdef GCVO_GPU_ENERGY_TRIAL
      , false
#endif
      , 0, backend.direct_precision_owner, backend.direct_precision_epoch);
else v3_query_system_kernel<<<static_cast<int>((query_count + 127) / 128), 128>>>(
      backend.device_fixed, backend.device_moving_pose,
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
      backend.device_moving_raw,
#endif
      static_cast<int>(backend.fixed_count),
      static_cast<int>(backend.moving_count),
      knn.result_indices, knn.result_distances,
      static_cast<int>(query_count), query_moving,
      parameters,
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
      backend.current_rigid_pose,
#endif
      backend.device_query_systems
#ifdef GCVO_GPU_ENERGY_TRIAL
      , false
#endif
      );
  check(cudaGetLastError(), "GPU fused V3 system launch");
  if (backend.timing_enabled) {
    check(cudaEventRecord(backend.posterior_stop),
          "GPU posterior timer stop");
    check(cudaEventSynchronize(backend.posterior_stop),
          "GPU posterior timer sync");
    float knn_milliseconds = 0.0f;
    float posterior_milliseconds = 0.0f;
    check(cudaEventElapsedTime(&knn_milliseconds, backend.knn_start,
                               backend.knn_stop), "GPU KNN elapsed timer");
    check(cudaEventElapsedTime(&posterior_milliseconds,
                               backend.posterior_start,
                               backend.posterior_stop),
          "GPU posterior elapsed timer");
    backend.timing.query_upload_seconds += query_upload_seconds;
    backend.timing.knn_kernel_seconds += knn_milliseconds / 1000.0;
    backend.timing.posterior_kernel_seconds +=
        posterior_milliseconds / 1000.0;
    ++backend.timing.directional_evaluations;
  }
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event_was_last=false;
#endif
}

const std::vector<GpuQuerySystem>& V3PoseSystem::evaluate(
    bool query_moving, const std::vector<Eigen::Vector4d>& queries,
    const V3KernelParameters& parameters) {
  launch_query_system(query_moving, &queries, parameters);
  Impl& backend = *impl_;
  const auto download_started = std::chrono::steady_clock::now();
  check(cudaMemcpy(backend.query_systems.data(), backend.device_query_systems,
                   queries.size() * sizeof(GpuQuerySystem),
                   cudaMemcpyDeviceToHost), "GPU V3 system download");
  if (backend.timing_enabled)
    backend.timing.system_download_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - download_started).count();
  ExactKnnTree::Impl& knn = *(query_moving
      ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
  int failures = 0;
  check(cudaMemcpy(&failures, knn.failure_count, sizeof(int),
                   cudaMemcpyDeviceToHost), "GPU V3 KNN traversal check");
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  knn.failure_zero_confirmed = failures == 0;
#endif
  if (failures != 0)
    throw std::runtime_error("GPU V3 KNN traversal stack overflow");
  return backend.query_systems;
}

const std::vector<GpuQuerySystem>& V3PoseSystem::evaluate_prepared(
    bool query_moving, const V3KernelParameters& parameters) {
  launch_query_system(query_moving, nullptr, parameters);
  const auto& systems = download_last_query_systems();
  Impl& backend = *impl_;
  ExactKnnTree::Impl& knn = *(query_moving
      ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
  int failures = 0;
  check(cudaMemcpy(&failures, knn.failure_count, sizeof(int),
                   cudaMemcpyDeviceToHost), "GPU V3 KNN traversal check");
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  knn.failure_zero_confirmed = failures == 0;
#endif
  if (failures != 0)
    throw std::runtime_error("GPU V3 KNN traversal stack overflow");
  return systems;
}

GpuBlockBatch V3PoseSystem::evaluate_reduced(
    bool query_moving, const std::vector<Eigen::Vector4d>& queries,
    const V3KernelParameters& parameters) {
  launch_query_system(query_moving, &queries, parameters);
  return reduce_last_query_system(query_moving);
}

GpuBlockBatch V3PoseSystem::evaluate_reduced_prepared(
    bool query_moving, const V3KernelParameters& parameters) {
  launch_query_system(query_moving, nullptr, parameters);
  return reduce_last_query_system(query_moving);
}

GpuBidirectionalBatch V3PoseSystem::evaluate_both_reduced_prepared(
    const V3KernelParameters& parameters) {
  return evaluate_both_reduced_prepared_impl(parameters, false, false);
}

#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
GpuNativeScoreBatch20261005 V3PoseSystem::evaluate_both_native_score_prepared(
    const V3KernelParameters& parameters) {
  try {
    const auto batch=evaluate_both_reduced_prepared_impl(parameters,false,false,
        false,0.,false,false,true,true);
    GpuNativeScoreBatch20261005 result;
    auto copy=[](const GpuBlockBatch& input,std::vector<GpuNativeScoreBlock20261005>& output) {
      output.resize(input.count);
      for(std::size_t b=0;b<input.count;++b) {
        for(int k=0;k<6;++k)output[b].gradient[k]=input.blocks[b].values[36+k];
        output[b].error=input.blocks[b].values[42];
        output[b].valid_queries=input.blocks[b].values[43];
        output[b].valid_mass=input.blocks[b].values[44];
      }
    };
    copy(batch.forward,result.forward);copy(batch.reverse,result.reverse);
    return result;
  } catch(...) {
    // No failed request may resurrect an older success or diagnostic normal.
    impl_->identical_ready=false;
    impl_->query_payload_omitted=true;
#ifdef GCVO_GPU_CERTIFIED_REUSE
    impl_->last_dual_ready=false;
#endif
    throw;
  }
}
#endif

GpuBidirectionalBatch V3PoseSystem::evaluate_both_blocks_only_prepared(
    const V3KernelParameters& parameters) {
#ifdef GCVO_GPU_GROUPED_ONLY_BODY_20261005
  // No ordered-final kernel, no changed download count or host summation.
  return evaluate_both_reduced_prepared_impl(parameters,false,false,false,0.,false,false,true);
#else
  (void)parameters;
  throw std::logic_error("solver-only grouped backend was not compiled");
#endif
}

#ifdef GCVO_GPU_ANCHORED_AFFINE_20261006
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
GpuBidirectionalBatch V3PoseSystem::evaluate_both_affine_table_prepared(
    const V3KernelParameters& parameters) {
  Impl& backend=*impl_;
#ifdef GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006
  // Only the immediately preceding SUCCESSFUL TABLE request owns these
  // components. The original bitwise pose/parameter key, mode checks and
  // device fault bypass below still decide whether a full result may hit.
  // An ordinary request, support promotion or failed capture cannot regain
  // table ownership from an older normal-only cache entry.
  const bool previous_table_owned=backend.affine_table_ready;
  const auto hits_before=backend.identical_hits;
  ++backend.affine_table_calls;
  backend.affine_table_ready=false;
  if(!previous_table_owned)backend.identical_ready=false;
#else
  backend.affine_table_ready=false;
  backend.identical_ready=false; // an old ordinary result does not own a table
#endif
  try {
    if(!backend.affine_unit_queries || !backend.pose_ready || !backend.device_pose_ready ||
        !backend.identical_pose_known || parameters.temperature!=1. || parameters.neighbors<=0 ||
        parameters.neighbors>32 || !(parameters.maximum_squared>=0.) ||
        !(parameters.bandwidth_squared>=0.) || !std::isfinite(parameters.bandwidth_squared) ||
        parameters.radial_scale_squared!=0. || parameters.compact_support_exempt_candidates!=0 ||
        parameters.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        !std::isfinite(parameters.outlier_energy) || !backend.fixed_count || !backend.moving_count)
      throw std::invalid_argument("owned affine table requires original unit-query Gaussian full request");
    using Table=affine_component_table_20261006::Table;
    if(!backend.affine_table_forward || backend.affine_table_forward->capacity<parameters.neighbors)
      backend.affine_table_forward=std::make_unique<Table>(backend.moving_count,parameters.neighbors);
    if(!backend.affine_table_reverse || backend.affine_table_reverse->capacity<parameters.neighbors)
      backend.affine_table_reverse=std::make_unique<Table>(backend.fixed_count,parameters.neighbors);
    backend.affine_table_request=true;
    auto result=evaluate_both_reduced_prepared(parameters);
#ifdef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
    // An exact immediate TABLE hit retains BOTH raw and materialized state.
    // A newly executed FULL replaces components, so its old pi is unusable.
#ifdef GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006
    if(backend.identical_hits==hits_before)
#endif
    {
      backend.affine_table_forward->posterior_ready=false;
      backend.affine_table_reverse->posterior_ready=false;
    }
#endif
#ifdef GCVO_GPU_AFFINE_TABLE_IDENTICAL_CACHE_20261006
    if(backend.identical_hits!=hits_before) {
      if(!previous_table_owned)throw std::logic_error("normal-only hit cannot own affine components");
      ++backend.affine_table_hits;
    }
#endif
    backend.affine_table_request=false;
    backend.affine_table_ready=true;
    return result;
  }catch(...) {
    cudaStreamSynchronize(backend.forward_stream);cudaStreamSynchronize(backend.reverse_stream);
    backend.affine_table_request=false;backend.affine_table_ready=false;
    backend.affine_table_forward.reset();backend.affine_table_reverse.reset();
    backend.identical_ready=false;backend.query_payload_omitted=true;backend.last_dual_ready=false;
    throw;
  }
}
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_RESPONSE_20261006
#ifdef GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006
GpuAnchoredAffineResponse20261006 V3PoseSystem::capture_last_affine_response(
    const V3KernelParameters& parameters) {return capture_affine_response_impl(parameters,false);}
GpuAnchoredAffineResponse20261006 V3PoseSystem::capture_last_affine_active_response(
    const V3KernelParameters& parameters) {return capture_affine_response_impl(parameters,true);}
GpuAnchoredAffineResponse20261006 V3PoseSystem::capture_affine_response_impl(
    const V3KernelParameters& parameters,bool active_set) {
#else
GpuAnchoredAffineResponse20261006 V3PoseSystem::capture_last_affine_response(
    const V3KernelParameters& parameters) {
#endif
  Impl& backend=*impl_;using namespace affine_component_response_20261006;
  try {
    std::array<std::uint64_t,20> key{};
    std::copy(backend.identical_pose.begin(),backend.identical_pose.end(),key.begin());key[12]=parameters.neighbors;
    const double values[6]={parameters.maximum_squared,parameters.temperature,parameters.bandwidth_squared,
        parameters.radial_scale_squared,parameters.outlier_energy,parameters.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));
    key[19]=parameters.compact_support_exempt_candidates;
    if(!backend.affine_table_ready || !backend.pose_ready || !backend.device_pose_ready ||
        !backend.identical_pose_known || !backend.identical_ready || key!=backend.identical_key ||
        !backend.last_dual_ready || !backend.affine_unit_queries || parameters.temperature!=1. ||
#ifdef GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006
        (active_set ? (backend.coarse_aggregation || parameters.neighbors!=4 || parameters.bandwidth_squared!=0. ||
            !(parameters.maximum_squared>0.) || !std::isfinite(parameters.maximum_squared)) :
            parameters.maximum_squared!=std::numeric_limits<double>::infinity()) ||
#else
        parameters.maximum_squared!=std::numeric_limits<double>::infinity() ||
#endif
        backend.identical_native_score_only)
      throw std::invalid_argument("affine response requires a matching successful original unbounded Gaussian table request");
    if(!backend.affine_response_forward || backend.affine_response_forward->capacity<parameters.neighbors)
      backend.affine_response_forward=std::make_unique<Side>(backend.moving_count,parameters.neighbors);
    if(!backend.affine_response_reverse || backend.affine_response_reverse->capacity<parameters.neighbors)
      backend.affine_response_reverse=std::make_unique<Side>(backend.fixed_count,parameters.neighbors);
    auto launch=[&](auto direction,Side& side,cudaStream_t stream) {
      constexpr bool forward=decltype(direction)::value;
      auto& knn=*(forward ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
      const auto& table=*(forward ? backend.affine_table_forward : backend.affine_table_reverse);
      const bool hybrid=backend.coarse_aggregation;
      const auto* fixed=hybrid && forward ? backend.coarse_fixed.body : backend.device_fixed_body;
      const auto* moving=hybrid && !forward ? backend.coarse_moving.raw : backend.device_moving_raw;
      const double* scatter=hybrid ? (forward ? backend.coarse_fixed.body_scatter : backend.coarse_moving.scatter) : nullptr;
      check(cudaMemsetAsync(side.failure,0,sizeof(int),stream),"affine response numerical status clear");
      const std::size_t slots=static_cast<std::size_t>(side.queries)*parameters.neighbors;
      prepare<forward><<<static_cast<int>((slots+127)/128),128,0,stream>>>(fixed,moving,knn.result_indices,
          side.queries,parameters.neighbors,parameters,scatter,hybrid,table.components,
#ifdef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
          table.partitions,!table.posterior_ready,
#endif
          side.component,side.failure);
      check(cudaGetLastError(),"affine response component preparation");
#if defined(GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006) && defined(GCVO_GPU_AFFINE_STATUS_TEST_20261006)
      const char* posterior_fault=std::getenv("FPCVO_AFFINE_TEST_STATUS");
      if(!table.posterior_ready && posterior_fault &&
          std::strcmp(posterior_fault,forward ? "posterior_forward" : "posterior_reverse")==0)
        check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"affine injected actual lazy posterior status");
#endif
#ifdef GCVO_GPU_AFFINE_RESPONSE_FUSED36_20261006
#ifdef GCVO_GPU_AFFINE_RESPONSE_REFERENCE_TEST_20261006
      // Dedicated non-production timing archive only: both ORIGINAL column
      // and fused reductions share the identical prepared components/context.
      const char* mode=std::getenv("FPCVO_AFFINE_RESPONSE_TEST_MODE");
      if(!mode || (std::strcmp(mode,"columns") && std::strcmp(mode,"fused")))
        throw std::invalid_argument("explicit dedicated affine response timing mode required");
      if(std::strcmp(mode,"columns")==0) {
        reduce<forward><<<dim3(side.blocks,6),32,0,stream>>>(moving,knn.result_indices,side.queries,parameters.neighbors,
            table.components,table.partitions,side.component,side.device,side.failure);
      }else
#endif
      {
      reduce_fused36<forward><<<side.blocks,32,0,stream>>>(moving,knn.result_indices,side.queries,parameters.neighbors,
          table.components,table.partitions,side.component,side.device,side.failure);
      }
#else
      reduce<forward><<<dim3(side.blocks,6),32,0,stream>>>(moving,knn.result_indices,side.queries,parameters.neighbors,
          table.components,table.partitions,side.component,side.device,side.failure);
#endif
      check(cudaGetLastError(),"affine response complete column reduction");
#ifdef GCVO_GPU_AFFINE_STATUS_TEST_20261006
      const char* fault=std::getenv("FPCVO_AFFINE_TEST_STATUS");
      if(fault && std::strcmp(fault,forward ? "response_forward" : "response_reverse")==0)
        check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"affine response injected actual numerical status");
#endif
      check(cudaMemcpyAsync(side.host,side.device,static_cast<std::size_t>(side.blocks)*fields*sizeof(double),
          cudaMemcpyDeviceToHost,stream),"affine owned response block download");
    };
    launch(std::true_type{},*backend.affine_response_forward,backend.forward_stream);
    launch(std::false_type{},*backend.affine_response_reverse,backend.reverse_stream);
    GpuAnchoredAffineResponse20261006 result;
    auto finish=[&](Side& side,cudaStream_t stream,std::size_t& count) {
      check(cudaStreamSynchronize(stream),"affine response stream completion");int failure=0;
      check(cudaMemcpy(&failure,side.failure,sizeof(int),cudaMemcpyDeviceToHost),"affine response actual device status");
      if(failure)throw std::runtime_error("affine response device numerical failure");
      double total[fields]{};
      for(int block=0;block<side.blocks;++block)for(int i=0;i<fields;++i)total[i]+=side.host[fields*block+i];
      for(double v:total)if(!std::isfinite(v))throw std::runtime_error("nonfinite affine response reduction");
#ifdef GCVO_GPU_AFFINE_ACTIVE_RESPONSE_20261006
      if(active_set && total[36]==0.) {
        for(int i=0;i<36;++i)if(total[i]!=0.)throw std::runtime_error("nonzero empty active response");
        count=0;return;
      }
#endif
      if(!(total[36]>0.) || total[36]!=std::floor(total[36]))throw std::runtime_error("invalid affine response query count");
      count=static_cast<std::size_t>(total[36]);const double scale=.5/total[36];
      for(int i=0;i<36;++i)result.force_response[i]+=scale*total[i];
    };
    finish(*backend.affine_response_forward,backend.forward_stream,result.forward_queries);
    finish(*backend.affine_response_reverse,backend.reverse_stream,result.reverse_queries);
#ifdef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
    backend.affine_table_forward->posterior_ready=true;
    backend.affine_table_reverse->posterior_ready=true;
#endif
    return result;
  }catch(...) {
    cudaStreamSynchronize(backend.forward_stream);cudaStreamSynchronize(backend.reverse_stream);
    backend.affine_response_forward.reset();backend.affine_response_reverse.reset();
    backend.affine_table_ready=false;backend.affine_table_request=false;
    backend.affine_table_forward.reset();backend.affine_table_reverse.reset();
    backend.identical_ready=false;backend.query_payload_omitted=true;backend.last_dual_ready=false;
    throw;
  }
}
#endif
#ifdef GCVO_GPU_AFFINE_SUPPORT_EVENTS_20261006
#include "detail/gpu_affine_support_events_methods_20261006.inc"
#endif
GpuAnchoredAffineMoments20261006 V3PoseSystem::capture_last_affine_moments(
    const V3KernelParameters& parameters) {
  Impl& backend=*impl_;using namespace anchored_affine_capture_20261006;
  try {
    std::array<std::uint64_t,20> key{};
    std::copy(backend.identical_pose.begin(),backend.identical_pose.end(),key.begin());key[12]=parameters.neighbors;
    const double values[6]={parameters.maximum_squared,parameters.temperature,parameters.bandwidth_squared,
        parameters.radial_scale_squared,parameters.outlier_energy,parameters.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));
    key[19]=parameters.compact_support_exempt_candidates;
    if(!backend.pose_ready || !backend.device_pose_ready || !backend.identical_pose_known ||
        !backend.identical_ready || key!=backend.identical_key || !backend.last_dual_ready ||
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
        backend.identical_native_score_only ||
#endif
        !backend.affine_unit_queries || parameters.temperature!=1. || parameters.neighbors<=0 ||
        parameters.neighbors>32 || !(parameters.maximum_squared>=0.) ||
        !(parameters.bandwidth_squared>=0.) || !std::isfinite(parameters.bandwidth_squared) ||
        parameters.radial_scale_squared!=0. || parameters.compact_support_exempt_candidates!=0 ||
        parameters.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        !std::isfinite(parameters.outlier_energy))
      throw std::invalid_argument("affine capture requires a matching successful original unit-query Gaussian full request");
    if(backend.fixed_count==0 || backend.moving_count==0)throw std::invalid_argument("affine capture requires nonempty original queries");
    if(!backend.affine_forward)backend.affine_forward=std::make_unique<Side>(backend.moving_count);
    if(!backend.affine_reverse)backend.affine_reverse=std::make_unique<Side>(backend.fixed_count);
    auto launch=[&](auto direction,Side& side,cudaStream_t stream) {
      constexpr bool forward=decltype(direction)::value;
      auto& knn=*(forward ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
      const bool hybrid=backend.coarse_aggregation;
      const auto* fixed=hybrid && forward ? backend.coarse_fixed.body : backend.device_fixed_body;
      const auto* moving=hybrid && !forward ? backend.coarse_moving.raw : backend.device_moving_raw;
      const int nf=hybrid && forward ? backend.coarse_fixed.count : backend.fixed_count;
      const int nm=hybrid && !forward ? backend.coarse_moving.count : backend.moving_count;
      const int nq=forward ? backend.moving_count : backend.fixed_count;
      const double* scatter=hybrid ? (forward ? backend.coarse_fixed.body_scatter : backend.coarse_moving.scatter) : nullptr;
      const double* mass=hybrid ? (forward ? backend.coarse_fixed.log_mass : backend.coarse_moving.log_mass) : nullptr;
      check(cudaMemsetAsync(side.failure,0,sizeof(int),stream),"affine numerical status clear");
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
      if(backend.affine_table_ready) {
        const auto& table=*(forward ? backend.affine_table_forward : backend.affine_table_reverse);
#ifdef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
        if(!table.posterior_ready) {
          const std::size_t slots=static_cast<std::size_t>(nq)*parameters.neighbors;
          affine_component_table_20261006::materialize_posterior<<<static_cast<int>((slots+127)/128),128,0,stream>>>(
              table.components,table.partitions,nq,parameters.neighbors,parameters.temperature,side.failure);
          check(cudaGetLastError(),"owned affine posterior materialization");
#ifdef GCVO_GPU_AFFINE_STATUS_TEST_20261006
          const char* posterior_fault=std::getenv("FPCVO_AFFINE_TEST_STATUS");
          if(posterior_fault && std::strcmp(posterior_fault,forward ? "posterior_forward" : "posterior_reverse")==0)
            check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"affine injected actual moments-first posterior status");
#endif
        }
#endif
        affine_component_table_20261006::reduce<forward><<<dim3(side.blocks,11),32,0,stream>>>(moving,
            knn.result_indices,nq,parameters.neighbors,table.components,table.partitions,side.device,side.failure);
      }else
#endif
        capture<forward><<<side.blocks,32,0,stream>>>(fixed,moving,nf,nm,knn.result_indices,
            knn.result_distances,nq,parameters,scatter,mass,hybrid,side.device,side.failure);
      check(cudaGetLastError(),"affine current-anchor capture launch");
#ifdef GCVO_GPU_AFFINE_STATUS_TEST_20261006
      const char* fault=std::getenv("FPCVO_AFFINE_TEST_STATUS");
      if(fault && std::strcmp(fault,forward ? "forward" : "reverse")==0)
        check(cudaMemsetAsync(side.failure,1,sizeof(int),stream),"affine injected actual device status");
#endif
      check(cudaMemcpyAsync(side.host,side.device,static_cast<std::size_t>(side.blocks)*fields*sizeof(double),cudaMemcpyDeviceToHost,stream),"affine owned block download");
    };
    launch(std::true_type{},*backend.affine_forward,backend.forward_stream);
    launch(std::false_type{},*backend.affine_reverse,backend.reverse_stream);
    GpuAnchoredAffineMoments20261006 result;
    auto finish=[&](Side& side,cudaStream_t stream,std::size_t& count) {
      check(cudaStreamSynchronize(stream),"affine capture stream completion");int failure=0;
      check(cudaMemcpy(&failure,side.failure,sizeof(int),cudaMemcpyDeviceToHost),"affine actual numerical status");
      if(failure)throw std::runtime_error("affine device numerical failure");
      double total[fields]{};
      for(int block=0;block<side.blocks;++block)for(int i=0;i<fields;++i)total[i]+=side.host[fields*block+i];
      for(double v:total)if(!std::isfinite(v))throw std::runtime_error("nonfinite affine moment reduction");
      if(!(total[102]>0.) || total[102]!=std::floor(total[102]))throw std::runtime_error("invalid affine original query count");
      count=static_cast<std::size_t>(total[102]);const double scale=.5/total[102];
      for(int i=0;i<90;++i)result.precision[i]+=scale*total[i];
      for(int i=0;i<12;++i)result.force[i]+=scale*total[90+i];
    };
    finish(*backend.affine_forward,backend.forward_stream,result.forward_queries);
    finish(*backend.affine_reverse,backend.reverse_stream,result.reverse_queries);
#ifdef GCVO_GPU_AFFINE_TABLE_LAZY_POSTERIOR_20261006
    if(backend.affine_table_ready) {
      backend.affine_table_forward->posterior_ready=true;
      backend.affine_table_reverse->posterior_ready=true;
    }
#endif
    return result;
  }catch(...) {
    cudaStreamSynchronize(backend.forward_stream);cudaStreamSynchronize(backend.reverse_stream);
    backend.affine_forward.reset();backend.affine_reverse.reset();
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
    backend.affine_table_ready=false;backend.affine_table_request=false;
    backend.affine_table_forward.reset();backend.affine_table_reverse.reset();
#endif
    backend.identical_ready=false;backend.query_payload_omitted=true;backend.last_dual_ready=false;
    throw;
  }
}
#endif

GpuBidirectionalBatch V3PoseSystem::evaluate_both_summed_prepared(
    const V3KernelParameters& parameters) {
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
  return evaluate_both_reduced_prepared_impl(parameters,false,false,false,0.,false,true);
#else
  (void)parameters;
  throw std::logic_error("explicit ordered-total backend was not compiled");
#endif
}

GpuBidirectionalBatch V3PoseSystem::evaluate_both_totals_only_prepared(
    const V3KernelParameters& parameters) {
#ifdef GCVO_GPU_TOTALS_ONLY_BODY_20261004
  return evaluate_both_reduced_prepared_impl(parameters,false,false,false,0.,false,true,true);
#else
  (void)parameters;
  throw std::logic_error("solver-only totals backend was not compiled");
#endif
}

#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
GpuBidirectionalBatch V3PoseSystem::evaluate_both_trial_transaction_prepared(
    const V3KernelParameters& parameters, double current_error, bool normalize_by_mass) {
#ifdef GCVO_GPU_PARALLEL_TRIAL_GATE
  // gamma_n below encloses nearest-even CPU sequential sums only. A foreign
  // rounding mode must keep the original full evaluator, not assume it.
  if (std::fegetround() != FE_TONEAREST)
    return evaluate_both_reduced_prepared(parameters);
#endif
  if (parameters.neighbors < 16 || parameters.neighbors > 64 ||
      !std::isinf(parameters.compact_support_squared))
    return evaluate_both_reduced_prepared(parameters);
  return evaluate_both_reduced_prepared_impl(
      parameters, false, true, false, current_error, normalize_by_mass);
}
#endif

#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
namespace {
bool same_cached_trial_parameters(const V3KernelParameters& a,
                                  const V3KernelParameters& b) {
  auto same = [](double x, double y) {
    return std::memcmp(&x, &y, sizeof(double)) == 0;
  };
  return a.neighbors == b.neighbors &&
      a.compact_support_exempt_candidates == b.compact_support_exempt_candidates &&
      same(a.maximum_squared, b.maximum_squared) && same(a.temperature, b.temperature) &&
      same(a.bandwidth_squared, b.bandwidth_squared) &&
      same(a.radial_scale_squared, b.radial_scale_squared) &&
      same(a.outlier_energy, b.outlier_energy) &&
      same(a.compact_support_squared, b.compact_support_squared);
}
}

GpuBidirectionalBatch V3PoseSystem::evaluate_both_cached_trial_energy_prepared(
    const V3KernelParameters& parameters) {
  return evaluate_both_reduced_prepared_impl(parameters, false, true);
}

GpuBidirectionalBatch V3PoseSystem::complete_last_cached_trial_prepared(
    const V3KernelParameters& parameters, const Eigen::Isometry3d& expected_pose) {
  Impl& backend = *impl_;
  if (!backend.cached_trial_ready ||
      !same_cached_trial_parameters(parameters, backend.cached_trial_parameters) ||
      (expected_pose.matrix().array() != backend.cached_trial_pose.matrix().array()).any())
    throw std::invalid_argument("cached normals require the immediately preceding identical trial");
  backend.cached_trial_ready = false;  // consume even if execution throws
  if (!backend.cached_trial_normals_pending)
    return {{backend.host_reduced_forward, (backend.moving_count + 31) / 32},
            {backend.host_reduced_reverse, (backend.fixed_count + 31) / 32}};
  return evaluate_both_reduced_prepared_impl(parameters, true, false, true);
}
#endif

#ifdef GCVO_GPU_ENERGY_TRIAL
GpuBidirectionalBatch V3PoseSystem::evaluate_both_energy_only_prepared(
    const V3KernelParameters& parameters) {
  return evaluate_both_reduced_prepared_impl(parameters, false, true);
}

GpuBidirectionalBatch V3PoseSystem::evaluate_both_last_exact_support_prepared(
    const V3KernelParameters& parameters) {
  return evaluate_both_reduced_prepared_impl(parameters, true, false);
}
#endif

#ifdef GCVO_GPU_FIXED_SUPPORT_INNER
GpuBidirectionalBatch V3PoseSystem::evaluate_both_fixed_support_prepared(
    const V3KernelParameters& parameters) {
  return evaluate_both_reduced_prepared_impl(parameters, true, false);
}
#endif

#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
GpuBidirectionalBatch V3PoseSystem::evaluate_both_fixed_rotation_precision_prepared(const V3KernelParameters& p) {
  Impl& b=*impl_;
  try {
    if(!b.pose_ready || !b.device_pose_ready || !b.identical_pose_known ||
        !b.support_unit_geometry || !b.support_unit_queries || b.coarse_aggregation ||
        (p.neighbors!=4 && p.neighbors!=16 && p.neighbors!=32) || p.temperature!=1. ||
        p.radial_scale_squared!=0. || p.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        p.compact_support_exempt_candidates!=0 || !std::isfinite(p.bandwidth_squared) || p.bandwidth_squared<0. ||
        std::isnan(p.maximum_squared) || p.maximum_squared<0. || !std::isfinite(p.outlier_energy))
      throw std::invalid_argument("fixed-rotation reuse requires original dense/unit/full Gaussian domain");
    std::array<std::uint64_t,17> key{};
    std::copy(b.identical_pose.begin(),b.identical_pose.begin()+9,key.begin());key[9]=p.neighbors;
    const double values[6]={p.maximum_squared,p.temperature,p.bandwidth_squared,p.radial_scale_squared,p.outlier_energy,p.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[10+i],values+i,sizeof(double));key[16]=p.compact_support_exempt_candidates;
    b.rotation_ready=b.rotation_ready && key==b.rotation_key;
    b.rotation_key=key;b.rotation_counts_ready=false;b.identical_ready=false;
    auto allocate_side=[&](auto& side,std::size_t n) {
      if(!side || side->capacity<p.neighbors) {
        b.rotation_ready=false;side=std::make_unique<fixed_rotation_precision_20261006::Side>(n,p.neighbors);
      }
    };
    allocate_side(b.rotation_forward,b.moving_count);allocate_side(b.rotation_reverse,b.fixed_count);
    b.rotation_request=true;const auto result=evaluate_both_reduced_prepared_impl(p,false);
    b.rotation_request=false;b.rotation_forward->commit();b.rotation_reverse->commit();
    b.rotation_ready=true;b.rotation_counts_ready=true;++b.rotation_generation;return result;
  }catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.rotation_request=false;b.rotation_ready=false;b.rotation_counts_ready=false;
    b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;
    b.support_retained_ready=false;throw;
  }
}
std::array<std::uint64_t,4> V3PoseSystem::audit_fixed_rotation_precision_counts() const {
  const Impl& b=*impl_;
  if(!b.rotation_counts_ready)throw std::logic_error("no successful current fixed-rotation counts");
  std::array<std::uint64_t,4> result{};int direction=0;
  for(const auto* side:{b.rotation_forward.get(),b.rotation_reverse.get()}) {
    std::vector<uint2> host(side->n);
    check(cudaMemcpy(host.data(),side->counts,host.size()*sizeof(uint2),cudaMemcpyDeviceToHost),"fixed-rotation audit counts");
    for(auto v:host){result[2*direction]+=v.x;result[2*direction+1]+=v.y;}++direction;
  }return result;
}
#endif

#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
GpuTangentCurvatureBatch20261006 V3PoseSystem::evaluate_both_tangent_curvature_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  auto bar_full=[&]() {
    b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;
    b.support_retained_ready=false;
  };
  try {
    if(!b.pose_ready || !b.device_pose_ready || !b.identical_pose_known || b.coarse_aggregation ||
        !b.support_unit_geometry || !b.support_unit_queries ||
        (p.neighbors!=4 && p.neighbors!=16 && p.neighbors!=32) || p.temperature!=1. ||
        p.radial_scale_squared!=0. || p.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        p.compact_support_exempt_candidates!=0 || !std::isfinite(p.bandwidth_squared) || p.bandwidth_squared<0. ||
        std::isnan(p.maximum_squared) || p.maximum_squared<0. || !std::isfinite(p.outlier_energy))
      throw std::invalid_argument("tangent covariance requires original dense unit Gaussian geometry");
    if(!b.tangent_forward)b.tangent_forward=std::make_unique<TangentCurvatureStorage20261006>(b.moving_count);
    if(!b.tangent_reverse)b.tangent_reverse=std::make_unique<TangentCurvatureStorage20261006>(b.fixed_count);
    b.identical_ready=false;b.tangent_request=true;
    const auto result=evaluate_both_reduced_prepared_impl(p,false);
    b.tangent_request=false;
    bool available=true;
    int direction=0;
    for(const auto* side:{b.tangent_forward.get(),b.tangent_reverse.get()}) {
      const auto& measured=direction++ ? result.reverse : result.forward;
      if(side->count!=measured.count)throw std::runtime_error("tangent measured block grouping changed");
      for(std::size_t i=0;i<side->count;++i) {
        const auto& block=side->host[i];
        if(block.valid_queries!=measured.blocks[i].values[43] ||
            !std::isfinite(block.unavailable_queries) || block.unavailable_queries<0. ||
            block.unavailable_queries>block.valid_queries)
          throw std::runtime_error("tangent covariance/native query status mismatch");
        available&=block.unavailable_queries==0.;
        for(double v:block.covariance)available&=std::isfinite(v);
      }
    }
    // A genuine FULL was computed, checked and synchronized above. Publish
    // its ordinary owner, never an auxiliary matrix in the H cache slots.
    b.identical_ready=true;
    return {result,{b.tangent_forward->host,b.tangent_forward->count},
        {b.tangent_reverse->host,b.tangent_reverse->count},available};
  }catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.tangent_request=false;bar_full();throw;
  }
}
#endif

#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
GpuFloatProposalNormalBatch20261006 V3PoseSystem::evaluate_both_float_proposal_normal_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  auto bar_full=[&]() {
    b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;
    b.support_retained_ready=false;
  };
  try {
    if(!b.pose_ready || !b.device_pose_ready || !b.identical_pose_known || b.coarse_aggregation ||
        !b.support_unit_geometry || !b.support_unit_queries ||
        (p.neighbors!=4 && p.neighbors!=16 && p.neighbors!=32) || p.temperature!=1. ||
        p.radial_scale_squared!=0. || p.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        p.compact_support_exempt_candidates!=0 || !std::isfinite(p.bandwidth_squared) || p.bandwidth_squared<0. ||
        std::isnan(p.maximum_squared) || p.maximum_squared<0. || !std::isfinite(p.outlier_energy))
      throw std::invalid_argument("float proposal requires original dense unit Gaussian geometry");
    b.identical_ready=false;b.float_proposal_request=true;
    const auto result=evaluate_both_reduced_prepared_impl(p,false);
    b.float_proposal_request=false;bar_full();
    return {result.forward,result.reverse};
  }catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.float_proposal_request=false;bar_full();throw;
  }
}
#endif

#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
GpuFloatProposalRankFoldBatch20261006 V3PoseSystem::evaluate_both_float_proposal_rankfold_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
  const bool prepared_guard=b.proposal_guard_ticket.consume();b.last_pose_guard_used=false;
#endif
  auto bar_full=[&]() {
    b.identical_ready=false;b.last_dual_ready=false;b.support_capture_failed=true;
    b.support_retained_ready=false;
  };
  try {
    if(!b.pose_ready || !b.device_pose_ready || !b.identical_pose_known || b.coarse_aggregation ||
        !b.support_unit_geometry || !b.support_unit_queries ||
        (p.neighbors!=4 && p.neighbors!=16 && p.neighbors!=32) || p.temperature!=1. ||
        p.radial_scale_squared!=0. || p.compact_support_squared!=std::numeric_limits<double>::infinity() ||
        p.compact_support_exempt_candidates!=0 || !std::isfinite(p.bandwidth_squared) || p.bandwidth_squared<0. ||
        std::isnan(p.maximum_squared) || p.maximum_squared<0. || !std::isfinite(p.outlier_energy))
      throw std::invalid_argument("float rank fold requires original dense unit Gaussian geometry");
#ifdef GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006
    // Both reduced buffers already own one extra block. The original device
    // failure status occupies its first int; the guard owns only the next.
    int* forward_guard=reinterpret_cast<int*>(b.device_reduced_systems+
        (b.moving_count+31)/32)+1;
    int* reverse_guard=reinterpret_cast<int*>(b.device_reduced_systems_reverse+
        (b.fixed_count+31)/32)+1;
    const std::size_t forward_guard_bytes=sizeof(int)
#ifdef GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006
        *(b.float_forward_block_request?3:1)
#endif
        ;
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
    if(!prepared_guard) {
#endif
      check(cudaMemsetAsync(forward_guard,0,forward_guard_bytes,b.forward_stream),"float rank fold forward packed guard reset");
      check(cudaMemsetAsync(reverse_guard,0,sizeof(int),b.reverse_stream),"float rank fold reverse packed guard reset");
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
    }
    b.last_pose_guard_used=prepared_guard;
#endif
#else
    if(!b.float_rankfold_unsafe)
      check(cudaMalloc(&b.float_rankfold_unsafe,2*sizeof(int)),"float rank fold private guard allocation");
    check(cudaMemsetAsync(b.float_rankfold_unsafe,0,sizeof(int),b.forward_stream),"float rank fold forward guard reset");
    check(cudaMemsetAsync(b.float_rankfold_unsafe+1,0,sizeof(int),b.reverse_stream),"float rank fold reverse guard reset");
#endif
    b.identical_ready=false;b.float_rankfold_request=true;
    auto result=evaluate_both_reduced_prepared_impl(p,false);
    b.float_rankfold_request=false;
    int unsafe[2]{};
#ifdef GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006
    // The original implementation has successfully checked device status and
    // synchronized BOTH direction streams. No separate transfer or wait here.
    std::memcpy(unsafe,reinterpret_cast<const char*>(b.host_reduced_forward+
        (b.moving_count+31)/32)+sizeof(int),sizeof(int));
    std::memcpy(unsafe+1,reinterpret_cast<const char*>(b.host_reduced_reverse+
        (b.fixed_count+31)/32)+sizeof(int),sizeof(int));
#else
    check(cudaMemcpy(unsafe,b.float_rankfold_unsafe,sizeof(unsafe),cudaMemcpyDeviceToHost),"float rank fold guard download");
#endif
    // Forward already recomputes its complete original query contraction at
    // the only point where H is formed. Only unsafe reverse rank history
    // requires another complete native request, never a partial rounded H.
    const bool fallback=unsafe[1]!=0;
    if(fallback) {
      // Both directions, all original fields, including safe queries. Never
      // reuse a partially rounded normal as an alleged exact fallback.
      b.identical_ready=false;
      result=evaluate_both_reduced_prepared_impl(p,false);
    }
    bar_full();return {result.forward,result.reverse,fallback};
  }catch(...) {
    cudaStreamSynchronize(b.forward_stream);cudaStreamSynchronize(b.reverse_stream);
    b.float_rankfold_request=false;bar_full();throw;
  }
}
#endif

#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
GpuFloatReverseBlockBatch20261006 V3PoseSystem::evaluate_both_float_reverse_block_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  try {
    b.float_reverse_block_request=true;
    const auto result=evaluate_both_float_proposal_rankfold_prepared(p);
    b.float_reverse_block_request=false;
    return {result.forward,result.reverse,result.original_full_fallback};
  }catch(...) {
    // The original typed wrapper synchronizes and bars FULL ownership even
    // on invalid input/device failure. This request also omits reverse rows.
    b.float_reverse_block_request=false;throw;
  }
}
#endif

#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
GpuFloatBidirectionalBlockBatch20261006 V3PoseSystem::evaluate_both_float_bidirectional_block_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  try {
    b.float_forward_block_request=true;
    const auto result=evaluate_both_float_reverse_block_prepared(p);
    b.float_forward_block_request=false;
    GpuFloatBidirectionalBlockBatch20261006 typed{result.forward,result.reverse,result.original_full_fallback};
#ifdef GCVO_GPU_FLOAT_POSE_PREPARED_GUARD_20261006
    typed.used_pose_guard_ticket=b.last_pose_guard_used;
#endif
#ifdef GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006
    if(!result.original_full_fallback) {
      int counts[2]{};
      std::memcpy(counts,reinterpret_cast<const char*>(b.host_reduced_forward+
          (b.moving_count+31)/32)+2*sizeof(int),sizeof(counts));
      typed.forward_float_blocks=counts[0];typed.forward_full_blocks=counts[1];
    }
#endif
    return typed;
  }catch(...) {b.float_forward_block_request=false;throw;}
}
#endif

#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
GpuFloatTwoWarpPacketBatch20261006 V3PoseSystem::evaluate_both_float_two_warp_packet_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  try {
    b.float_two_warp_request=true;
    const auto result=evaluate_both_float_bidirectional_block_prepared(p);
    b.float_two_warp_request=false;
    return {result.forward,result.reverse,result.original_full_fallback,
        result.forward_float_blocks,result.forward_full_blocks,result.used_pose_guard_ticket};
  }catch(...) {b.float_two_warp_request=false;throw;}
}
#endif

#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
GpuFloatBitDomainGuardBatch20261006 V3PoseSystem::evaluate_both_float_bit_domain_guard_prepared(
    const V3KernelParameters& p) {
  Impl& b=*impl_;
  try {
    b.float_bit_domain_request=true;
    const auto result=evaluate_both_float_bidirectional_block_prepared(p);
    b.float_bit_domain_request=false;
    return {result.forward,result.reverse,result.original_full_fallback,
        result.forward_float_blocks,result.forward_full_blocks,result.used_pose_guard_ticket};
  }catch(...) {b.float_bit_domain_request=false;throw;}
}
#endif

GpuBidirectionalBatch V3PoseSystem::evaluate_both_reduced_prepared_impl(
    const V3KernelParameters& parameters, bool fixed_support,
    bool energy_only, bool cached_components, double current_error, bool normalize_by_mass,
    bool summed, bool totals_only
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
    , bool native_score_only
#endif
    ) {
#ifndef GCVO_GPU_DUAL_STREAM
  (void)parameters;
  (void)fixed_support;
  (void)energy_only;
  (void)cached_components;
  (void)current_error;
  (void)normalize_by_mass;
  (void)summed;
  (void)totals_only;
  throw std::logic_error("bidirectional GPU backend was not compiled");
#else
  Impl& backend = *impl_;
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  if(!backend.rotation_request){backend.rotation_ready=false;backend.rotation_counts_ready=false;}
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
  if(native_score_only && (fixed_support || energy_only || cached_components || summed || !totals_only))
    throw std::logic_error("native score requires its explicit dynamic grouped request");
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
  // Every distinct ordinary/score request supersedes the table mode. Its own
  // cache hit must never implicitly validate a previous component capture.
  if(!backend.affine_table_request)backend.affine_table_ready=false;
#endif
#ifndef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
  if (summed)throw std::logic_error("explicit ordered-total backend was not compiled");
#endif
#if !defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) && !defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  if (totals_only)throw std::logic_error("solver-only totals backend was not compiled");
#endif
#ifndef GCVO_GPU_GROUPED_ONLY_BODY_20261005
  if (totals_only && !summed)
    throw std::logic_error("solver-only payload requires requested totals");
#endif
  if (!backend.pose_ready || !backend.device_pose_ready ||
      parameters.neighbors <= 0 || !(parameters.temperature > 0.0))
    throw std::invalid_argument("invalid bidirectional GPU V3 request");
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
  if (backend.coarse_aggregation &&
      ((parameters.neighbors != 8 && parameters.neighbors != 12) ||
       parameters.temperature != 1.0 || parameters.radial_scale_squared != 0.0 ||
       parameters.maximum_squared != std::numeric_limits<double>::infinity() ||
       parameters.compact_support_squared != std::numeric_limits<double>::infinity() ||
       parameters.compact_support_exempt_candidates != 0 ||
       !(parameters.bandwidth_squared > 0.0) || fixed_support || energy_only || cached_components))
    throw std::invalid_argument("coarse aggregation requires the fixed theta=1 ordinary coarse protocol");
#endif
#ifdef GCVO_GPU_IDENTICAL_REQUEST_AUDIT_20261004
  if(backend.audit_pose_known) {
    Impl::AuditKey key{};
    std::copy(backend.audit_pose.begin(),backend.audit_pose.end(),key.begin());
    key[12]=parameters.neighbors;
    const double values[6]={parameters.maximum_squared,parameters.temperature,parameters.bandwidth_squared,
        parameters.radial_scale_squared,parameters.outlier_energy,parameters.compact_support_squared};
    for(int i=0;i<6;++i)std::memcpy(&key[13+i],&values[i],sizeof(double));
    key[19]=parameters.compact_support_exempt_candidates;
    key[20]=backend.audit_mass_epoch;
    key[21]=static_cast<unsigned>(fixed_support)|(static_cast<unsigned>(energy_only)<<1)|
        (static_cast<unsigned>(cached_components)<<2);
    const bool repeated=!backend.audit_keys.insert(key).second;
#ifdef GCVO_GPU_TEMPERATURE_COMPONENT_AUDIT_20261004
    auto component_key=key;
    component_key[14]=0;  // Temperature alone does not enter P, P*r or E_e.
    backend.audit_temperature_only_consecutive+=backend.audit_calls &&
        component_key==backend.audit_component_last && key!=backend.audit_last;
    backend.audit_component_repeated+=!backend.audit_component_keys.insert(component_key).second;
    backend.audit_component_last=component_key;
#endif
    backend.audit_consecutive+=backend.audit_calls && key==backend.audit_last;
    backend.audit_last=key;++backend.audit_calls;backend.audit_repeated+=repeated;
  }
#endif
#if !defined(GCVO_GPU_ENERGY_TRIAL) && !defined(GCVO_GPU_CACHED_TRIAL_NORMALS) && \
    !defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
  if (energy_only)
    throw std::logic_error("energy-only trials were not compiled");
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  const bool transaction_trial = energy_only;
  if (normalize_by_mass &&
      (!backend.device_fixed_masses || !backend.device_moving_masses))
    throw std::invalid_argument("mass-normalized trial needs uploaded query masses");
  auto* trial_normals_required = reinterpret_cast<int*>(
      backend.device_reduced_systems + (backend.moving_count + 31) / 32) + 1;
#else
  (void)current_error;
  (void)normalize_by_mass;
#endif
#ifdef GCVO_GPU_ENERGY_TRIAL
  if (fixed_support &&
      (!backend.exact_support_ready ||
       backend.exact_support_stride != parameters.neighbors + 1 ||
       (backend.current_pose.matrix().array() !=
        backend.exact_support_pose.matrix().array()).any()))
    throw std::invalid_argument(
        "accepted derivative refresh needs exact support at this pose");
#elif defined(GCVO_GPU_FIXED_SUPPORT_INNER)
  if (fixed_support &&
      (!backend.exact_support_ready ||
       backend.exact_support_stride != parameters.neighbors + 1 ||
       !std::isinf(parameters.maximum_squared) ||
       !std::isinf(parameters.compact_support_squared) ||
       parameters.radial_scale_squared != 0.0))
    throw std::invalid_argument("fixed-support inner model needs unchanged Gaussian capture support");
#elif defined(GCVO_GPU_CACHED_TRIAL_NORMALS)
  if (fixed_support != cached_components)
    throw std::logic_error("cached normals do not permit a new-pose fixed-support model");
  backend.cached_trial_ready = false;
#else
  if (fixed_support)
    throw std::logic_error("fixed-support inner backend was not compiled");
#endif
#ifndef GCVO_GPU_CACHED_TRIAL_NORMALS
  if (cached_components)
    throw std::logic_error("cached normal completion was not compiled");
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
  backend.last_neighbor_stride = parameters.neighbors + 1;
  backend.last_dual_ready = true;
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  std::array<std::uint64_t,20> identical_request{};
  std::copy(backend.identical_pose.begin(),backend.identical_pose.end(),identical_request.begin());
  identical_request[12]=parameters.neighbors;
  const double identical_values[6]={parameters.maximum_squared,parameters.temperature,
      parameters.bandwidth_squared,parameters.radial_scale_squared,
      parameters.outlier_energy,parameters.compact_support_squared};
  bool identical_eligible=backend.identical_pose_known && !fixed_support &&
      !energy_only && !cached_components;
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
  // An ordinary H-only cache cannot satisfy a fresh C request.
  identical_eligible&=!backend.tangent_request;
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
  identical_eligible&=!backend.rotation_request;
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
  identical_eligible&=!backend.float_proposal_request;
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
  identical_eligible&=!backend.float_rankfold_request;
#endif
#ifdef GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST
  // Dedicated fault binary only: an injected request must execute the
  // original device status channel even at an identical previously valid pose.
  identical_eligible&=!std::getenv("GCVO_TEST_PACKED_FAILURE");
#endif
  for(int i=0;i<6;++i) {
    std::memcpy(&identical_request[13+i],&identical_values[i],sizeof(double));
    identical_eligible&=!std::isnan(identical_values[i]);
  }
  identical_request[19]=parameters.compact_support_exempt_candidates;
  ++backend.identical_calls;
  if(identical_eligible && backend.identical_ready && identical_request==backend.identical_key
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
      && summed==backend.identical_summed
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
      && totals_only==backend.identical_totals_only
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
      && native_score_only==backend.identical_native_score_only
#endif
      ) {
    ++backend.identical_hits;
    // The preceding evaluation checked traversal failures and synchronized
    // both downloads. No new candidate support or approximate normal is used.
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
    return {{backend.host_reduced_forward,1},{backend.host_reduced_reverse,1}};
#else
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
    if (summed)return {{backend.host_reduced_forward,1},{backend.host_reduced_reverse,1}};
#endif
    return {{backend.host_reduced_forward,(backend.moving_count+31)/32},
            {backend.host_reduced_reverse,(backend.fixed_count+31)/32}};
#endif
  }
  // Do not leave an older success available after any failed/new evaluation.
  backend.identical_ready=false;
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  // A failed total-only evaluation must not expose an older diagnostic
  // payload either. A subsequent full request materializes it normally.
  backend.query_payload_omitted=totals_only;
#endif
  const auto started = std::chrono::steady_clock::now();
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
  // Fixed input-work boundary, not a sequence/pose/GT selector. At most
  // 128 groups occupy 46 KiB; keep their existing pinned download and CPU
  // field-order sum instead of adding a GPU launch. Larger groups use the
  // same ordered device total. This threshold is fixed before timing.
  auto sum_on_device=[](std::size_t query_count) {
    return (query_count+31)/32>128;
  };
  auto downloaded_groups=[&](std::size_t query_count) {
    return summed && sum_on_device(query_count) ? std::size_t{1} : (query_count+31)/32;
  };
#endif
// POSTERIOR_SERIAL_ELIGIBLE_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
  // The workload boundary already used by native component-table dispatch;
  // not a sequence/pose/GT selector. Every query/field is still evaluated once.
  const bool serial_posteriors = parameters.neighbors >= 16 &&
      (backend.fixed_count >= 4096 || backend.moving_count >= 4096);
#endif
// POSTERIOR_SERIAL_ELIGIBLE_END
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
  // First evaluation populates the certified cache normally. Only capture
  // steady-state operators whose pointers/launch branches are then stable.
  // Parameter changes invalidate the graph; never replay stale kernel args.
  const bool graph_eligible = !backend.timing_enabled && !fixed_support && !energy_only &&
      backend.fixed_knn.impl_->cache_ready && backend.moving_knn.impl_->cache_ready &&
      backend.fixed_knn.impl_->expanded_stride > 0 &&
      backend.moving_knn.impl_->expanded_stride > 0
#if defined(GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004) && defined(GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST)
      // A test-only host injection must execute on that request, not become
      // a permanent captured memset. Recovery still replays the exact graph.
      && !std::getenv("GCVO_TEST_PACKED_FAILURE")
#endif
      ;
  auto same_graph_parameters = [](const V3KernelParameters& a, const V3KernelParameters& b) {
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    const double av[5]={a.maximum_squared,a.bandwidth_squared,a.radial_scale_squared,
        a.outlier_energy,a.compact_support_squared};
    const double bv[5]={b.maximum_squared,b.bandwidth_squared,b.radial_scale_squared,
        b.outlier_energy,b.compact_support_squared};
    return a.neighbors==b.neighbors &&
        a.compact_support_exempt_candidates==b.compact_support_exempt_candidates &&
        std::memcmp(av,bv,sizeof(av))==0;
#else
    return a.neighbors == b.neighbors && a.maximum_squared == b.maximum_squared &&
        a.temperature == b.temperature && a.bandwidth_squared == b.bandwidth_squared &&
        a.radial_scale_squared == b.radial_scale_squared &&
        a.outlier_energy == b.outlier_energy &&
        a.compact_support_squared == b.compact_support_squared &&
        a.compact_support_exempt_candidates == b.compact_support_exempt_candidates;
#endif
  };
  bool capturing_graph = false;
#endif
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
  using DualQuerySystem = GpuCompactQuerySystem20261004;
  backend.full_forward_needs_expansion = true;
#else
  using DualQuerySystem = GpuQuerySystem;
#endif
  auto launch_direction = [&](bool query_moving, cudaStream_t stream,
                              ExactKnnTree::Impl& knn,
                              const double4* prepared_queries,
                              DualQuerySystem* query_systems,
                              GpuBlockSystem* reduced_device,
                              GpuBlockSystem* reduced_host,
                              std::size_t count,
                              const std::array<cudaEvent_t, 5>& events) {
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
    if (!capturing_graph)
#endif
      check(cudaStreamWaitEvent(stream, backend.pose_event),
            "GPU wait for prepared pose");
    if (backend.timing_enabled)
      check(cudaEventRecord(events[0], stream), "GPU dual KNN timer start");
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
    // Coarse mixtures are symmetric in their components. A finite compact
    // term with rank exemptions is not: retain the full ordered contract.
    knn.exchangeable_prefix = parameters.neighbors >= 16 &&
        std::isinf(parameters.compact_support_squared);
#endif
    if (!fixed_support)
      knn.search_prepared_device(prepared_queries, count,
                                 parameters.neighbors + 1,
                                 nullptr, nullptr, stream,
                                 parameters.maximum_squared
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
                                 , query_moving ? backend.device_forward_order
                                                : backend.device_reverse_order
#endif
                                 );
    if (backend.timing_enabled)
      check(cudaEventRecord(events[1], stream), "GPU dual KNN timer stop");
// POSTERIOR_SERIAL_WAIT_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
    if (!query_moving && serial_posteriors)
      check(cudaStreamWaitEvent(stream, backend.posterior_forward_ready),
            "GPU wait for forward posterior before large reverse posterior");
#endif
// POSTERIOR_SERIAL_WAIT_END
#ifdef GCVO_GPU_BODY_QUERY_MOMENTS
    auto launch_body = [&](auto direction, auto reuse) {
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
      if(backend.tangent_request) {
        auto& side=*(query_moving ? backend.tangent_forward : backend.tangent_reverse);
        v3_body_query_system_kernel<decltype(direction)::value,true,false,false,false,false,false,false,
            DualQuerySystem,true,false,true,false,0,false,false,false,false,false,false,false,false,false,true><<<
                static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
            backend.device_fixed_body,backend.device_moving_raw,
            static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
            knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
            reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,
            knn.failure_count,nullptr,nullptr,side.device);
        check(cudaGetLastError(),"typed fused original FULL/tangent covariance launch");return;
      }
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_RANKFOLD_20261006
      if(backend.float_rankfold_request) {
#ifdef GCVO_GPU_FLOAT_BIT_DOMAIN_GUARD_20261006
        if(backend.float_bit_domain_request && backend.float_forward_block_request && backend.float_reverse_block_request) {
          v3_body_query_system_kernel<decltype(direction)::value,true,false,false,false,false,false,false,
              DualQuerySystem,true,false,false,false,0,false,false,false,true,true,
              !decltype(direction)::value,decltype(direction)::value,false,true><<<
                  static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
              backend.device_fixed_body,backend.device_moving_raw,
              static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
              knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
              reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,
              knn.failure_count,nullptr,nullptr,
              reinterpret_cast<int*>(reduced_device+(count+31)/32)+1);
          check(cudaGetLastError(),"typed exact bit-domain guard/original32-query block launch");return;
        }
#endif
#ifdef GCVO_GPU_FLOAT_TWO_WARP_PACKET_20261006
        if(backend.float_two_warp_request && backend.float_forward_block_request && backend.float_reverse_block_request) {
          // Scheduling only: each warp owns one original32-query block.
          // This branch is never reached during the original FULL fallback.
          v3_body_query_system_kernel<decltype(direction)::value,true,false,false,false,false,false,false,
              DualQuerySystem,true,false,false,false,0,false,false,false,true,true,
              !decltype(direction)::value,decltype(direction)::value,true><<<
                  static_cast<int>(detail::float_two_warp_packet_count_20261006(count)),64,0,stream>>>(
              backend.device_fixed_body,backend.device_moving_raw,
              static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
              knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
              reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,
              knn.failure_count,nullptr,nullptr,
              reinterpret_cast<int*>(reduced_device+(count+31)/32)+1);
          check(cudaGetLastError(),"typed two-warp packet/original32-query groups launch");return;
        }
#endif
#ifdef GCVO_GPU_FLOAT_BIDIRECTIONAL_BLOCK_FOLD_20261006
        if constexpr(decltype(direction)::value) {
          if(backend.float_forward_block_request) {
            v3_body_query_system_kernel<true,true,false,false,false,false,false,false,
                DualQuerySystem,true,false,false,false,0,false,false,false,true,true,false,true><<<
                    static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
                backend.device_fixed_body,backend.device_moving_raw,
                static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
                knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
                reduced_device,backend.device_moving_masses,knn.failure_count,nullptr,nullptr,
                reinterpret_cast<int*>(reduced_device+(count+31)/32)+1);
            check(cudaGetLastError(),"typed forward FP32 block/guarded original FULL block launch");return;
          }
        }
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
        if constexpr(!decltype(direction)::value) {
          if(backend.float_reverse_block_request) {
            v3_body_query_system_kernel<false,true,false,false,false,false,false,false,
                DualQuerySystem,true,false,false,false,0,false,false,false,true,true,true><<<
                    static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
                backend.device_fixed_body,backend.device_moving_raw,
                static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
                knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
                reduced_device,backend.device_fixed_masses,knn.failure_count,nullptr,nullptr,
                reinterpret_cast<int*>(reduced_device+(count+31)/32)+1);
            check(cudaGetLastError(),"typed reverse FP32 normal block/FP64 score launch");return;
          }
        }
#endif
        v3_body_query_system_kernel<decltype(direction)::value,true,false,false,
            false,false,false,false,DualQuerySystem,true,false,true,false,0,false,false,false,true,true><<<
                static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
            backend.device_fixed_body,backend.device_moving_raw,
            static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
            knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
            reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,
            knn.failure_count,nullptr,nullptr,
#ifdef GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006
            reinterpret_cast<int*>(reduced_device+(count+31)/32)+1
#else
            backend.float_rankfold_unsafe+(query_moving?0:1)
#endif
            );
        check(cudaGetLastError(),"typed float rank fold FP64 force/energy launch");return;
      }
#endif
#ifdef GCVO_GPU_FLOAT_PROPOSAL_NORMAL_20261006
      if(backend.float_proposal_request) {
        v3_body_query_system_kernel<decltype(direction)::value,true,false,false,
            false,false,false,false,DualQuerySystem,true,false,true,false,0,false,false,false,true><<<
                static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
            backend.device_fixed_body,backend.device_moving_raw,
            static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
            knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
            reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,
            knn.failure_count,nullptr,nullptr);
        check(cudaGetLastError(),"typed float proposal FP64 force/energy launch");return;
      }
#endif
#ifdef GCVO_GPU_FIXED_ROTATION_PRECISION_20261006
      if(backend.rotation_request) {
        auto& side=query_moving?*backend.rotation_forward:*backend.rotation_reverse;
        const int old=side.current,next=1-old;
        v3_body_query_system_kernel<decltype(direction)::value,true,false,false,
            false,false,false,false,DualQuerySystem,true,false,true,false,0,false,false,true><<<
                static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
            backend.device_fixed_body,backend.device_moving_raw,
            static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
            knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems,
            reduced_device,query_moving?backend.device_moving_masses:backend.device_fixed_masses,knn.failure_count,
            nullptr,nullptr,side.ids[old],side.precision[old],side.ids[next],side.precision[next],side.counts,backend.rotation_ready);
        check(cudaGetLastError(),"fixed-rotation original full posterior launch");return;
      }
#endif
// FIELD_SCATTER_DISPATCH_BEGIN
#ifdef GCVO_GPU_BODY_FIELD_SCATTER
      if(parameters.neighbors>=16 && parameters.neighbors<=64 &&
// REVERSE_SCATTER_DISPATCH_BEGIN
#ifdef GCVO_GPU_BODY_FIELD_SCATTER_REVERSE_ONLY
         !query_moving &&
#endif
// REVERSE_SCATTER_DISPATCH_END
         std::isinf(parameters.compact_support_squared)) {
// HALF_SCATTER_DISPATCH_BEGIN
#ifdef GCVO_GPU_BODY_HALF_SCATTER
        if(!query_moving && parameters.neighbors==16) {
          posterior_half_scatter::query_kernel<<<static_cast<int>((count+7)/8),128,0,stream>>>(
              backend.device_fixed_body,backend.device_moving_raw,
              static_cast<int>(backend.moving_count),knn.result_indices,knn.result_distances,
              static_cast<int>(count),parameters,query_systems);
        }else
#endif
// HALF_SCATTER_DISPATCH_END
        posterior_field_scatter::query_kernel<decltype(direction)::value><<<
            static_cast<int>((count+3)/4),128,0,stream>>>(
                backend.device_fixed_body,backend.device_moving_raw,
                static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
                knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,query_systems);
        check(cudaGetLastError(),"GPU field-scatter posterior launch");
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
        auto* reference=query_moving?backend.device_forward_oracle:backend.device_reverse_oracle;
        auto* mismatch=query_moving?backend.device_forward_audit_index:backend.device_reverse_audit_index;
        check(cudaMemsetAsync(mismatch,0xff,sizeof(int),stream),"GPU field-scatter mismatch reset");
        v3_body_query_system_kernel<decltype(direction)::value,true><<<
            static_cast<int>((count+kBodyQueryThreads-1)/kBodyQueryThreads),kBodyQueryThreads,0,stream>>>(
                backend.device_fixed_body,backend.device_moving_raw,
                static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
                knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,reference);
        check(cudaGetLastError(),"GPU field-scatter original inline reference");
        posterior_field_scatter::compare_kernel<<<static_cast<int>((count+127)/128),128,0,stream>>>(
            reference,query_systems,static_cast<int>(count),knn.failure_count,mismatch);
        check(cudaGetLastError(),"GPU field-scatter direct reference comparison");
#endif
        return;
      }
#endif
// FIELD_SCATTER_DISPATCH_END
// PAIR_PIPELINE_DISPATCH_BEGIN
#ifdef GCVO_GPU_BODY_PAIR_PIPELINE
      if (parameters.neighbors >= 16 && parameters.neighbors <= 64 &&
          std::isinf(parameters.compact_support_squared)) {
        posterior_pair_pipeline::query_kernel<decltype(direction)::value><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems);
        check(cudaGetLastError(), "GPU posterior pair pipeline launch");
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
        auto* reference = query_moving ? backend.device_forward_oracle : backend.device_reverse_oracle;
        auto* mismatch = query_moving ? backend.device_forward_audit_index : backend.device_reverse_audit_index;
        check(cudaMemsetAsync(mismatch, 0xff, sizeof(int), stream), "GPU pair pipeline mismatch reset");
        v3_body_query_system_kernel<decltype(direction)::value, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, reference);
        check(cudaGetLastError(), "GPU pair pipeline original inline reference");
        posterior_pair_pipeline::compare_kernel<<<
            static_cast<int>((count + 127) / 128), 128, 0, stream>>>(
                reference, query_systems, static_cast<int>(count), knn.failure_count, mismatch);
        check(cudaGetLastError(), "GPU pair pipeline direct reference comparison");
#endif
        return;
      }
#endif
// PAIR_PIPELINE_DISPATCH_END
#ifdef GCVO_GPU_BODY_NATIVE_RANK_TILE
      if (parameters.neighbors >= 16 && parameters.neighbors <= 64 &&
          std::isinf(parameters.compact_support_squared)) {
        v3_native_rank_tile_query_system_kernel<decltype(direction)::value><<<
            static_cast<int>((count + kNativeRankTileQueriesPerBlock - 1) /
                             kNativeRankTileQueriesPerBlock), 128, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems);
        check(cudaGetLastError(), "GPU fused native-rank tile launch");
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
        auto* reference = query_moving ? backend.device_forward_oracle : backend.device_reverse_oracle;
        auto* mismatch = query_moving ? backend.device_forward_audit_index : backend.device_reverse_audit_index;
        check(cudaMemsetAsync(mismatch, 0xff, sizeof(int), stream), "GPU tile mismatch reset");
        v3_body_query_system_kernel<decltype(direction)::value, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, reference);
        check(cudaGetLastError(), "GPU native-rank tile inline reference launch");
        compare_native_rank_tile_systems_kernel<<<
            static_cast<int>((count + 127) / 128), 128, 0, stream>>>(
                reference, query_systems, static_cast<int>(count), knn.failure_count, mismatch);
        check(cudaGetLastError(), "GPU native-rank tile direct reference comparison");
#endif
        return;
      }
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_SOA
      if (parameters.neighbors >= 16 && parameters.neighbors <= 64 &&
#ifdef GCVO_GPU_DENSE_COMPONENT_SOA_20261004
          count >= 4096 &&
#endif
          std::isinf(parameters.compact_support_squared)) {
        auto* table = query_moving ? backend.device_forward_soa : backend.device_reverse_soa;
        if (!table) throw std::logic_error("independent SoA table was not allocated");
        if (!cached_components) {
        v3_direction_component_soa_kernel<decltype(direction)::value><<<
            static_cast<int>((count * parameters.neighbors + 127) / 128),
            128, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count), parameters, table);
        check(cudaGetLastError(), "GPU independent SoA component launch");
        }
#if defined(GCVO_GPU_CACHED_TRIAL_NORMALS) || defined(GCVO_GPU_DEVICE_TRIAL_TRANSACTION)
        if (energy_only) {
          v3_body_query_system_kernel<decltype(direction)::value,
                                     decltype(reuse)::value, false, false, false, true, true><<<
              static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
              kBodyQueryThreads, 0, stream>>>(
                  backend.device_fixed_body, backend.device_moving_raw,
                  static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                  knn.result_indices, knn.result_distances, static_cast<int>(count),
                  parameters, query_systems, table
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
                  , query_moving ? backend.device_forward_schedule : backend.device_reverse_schedule,
                  query_moving ? backend.device_forward_partitions : backend.device_reverse_partitions
#endif
                  );
          check(cudaGetLastError(), "GPU retained-component trial energy launch");
          return;
        }
#endif
        v3_body_query_system_kernel<decltype(direction)::value,
                                   decltype(reuse)::value, false, false, false, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems, table);
        return;
      }
#endif
#ifdef GCVO_GPU_RECIPROCAL_COMPONENTS
      if (parameters.neighbors >= 16 && parameters.neighbors <= 64 &&
          std::isinf(parameters.compact_support_squared)) {
        if (!backend.device_reciprocal_components)
          throw std::logic_error("reciprocal table was not allocated");
        if constexpr (decltype(direction)::value) {
          v3_forward_reciprocal_components_kernel<<<
              static_cast<int>((backend.moving_count * parameters.neighbors + 127) / 128),
              128, 0, stream>>>(
                  backend.device_fixed_body, backend.device_moving_raw,
                  static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                  knn.result_indices, knn.result_distances, parameters,
                  backend.device_reciprocal_components);
          check(cudaGetLastError(), "GPU reciprocal-component table launch");
          check(cudaEventRecord(backend.reciprocal_ready_event, stream),
                "GPU reciprocal-component ready record");
        } else {
          // Reverse native search can overlap forward search/table generation.
          // Reuse only after that evaluation's full table is visible.
          check(cudaStreamWaitEvent(stream, backend.reciprocal_ready_event),
                "GPU reciprocal-component ready wait");
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
          reciprocal_component_map::build_kernel<<<
              static_cast<int>((backend.fixed_count * parameters.neighbors + 127) / 128),
              128, 0, stream>>>(
                  backend.fixed_knn.impl_->result_indices,
                  backend.fixed_knn.impl_->result_distances,
                  knn.result_indices, knn.result_distances,
                  static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                  parameters.neighbors, parameters.maximum_squared,
                  backend.device_reciprocal_map);
          check(cudaGetLastError(), "GPU parallel reciprocal component map launch");
#endif
        }
        v3_body_query_system_kernel<decltype(direction)::value,
                                   decltype(reuse)::value, false, false, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems, backend.device_reciprocal_components,
                backend.fixed_knn.impl_->result_indices,
                backend.fixed_knn.impl_->result_distances
#ifdef GCVO_GPU_RECIPROCAL_COMPONENT_MAP
                , backend.device_reciprocal_map
#endif
                );
        return;
      }
#endif
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE_DISPATCH
#ifdef GCVO_GPU_BODY_COMPONENT_CACHE_SMALL_ONLY
      const bool use_component_table = parameters.neighbors >= 16 &&
          parameters.neighbors <= 32 && count < 4096;
#else
      // Input-work dispatch between equivalent evaluator implementations:
      // small query grids underutilize the native per-query workers; K=64
      // has twice the long-loop arithmetic. No dataset/pose/GT selector and
      // no alternative estimates are evaluated or compared.
      const bool use_component_table = parameters.neighbors >= 16 &&
          parameters.neighbors <= 64 &&
          (count < 4096 || parameters.neighbors == 64);
#endif
#else
      const bool use_component_table = parameters.neighbors >= 16 &&
          parameters.neighbors <= 32;
#endif
      if (use_component_table &&
          std::isinf(parameters.compact_support_squared)) {
        auto* component_cache = query_moving ? backend.device_forward_components
                                            : backend.device_reverse_components;
        if (!component_cache) throw std::logic_error("coarse component table was not allocated");
        v3_body_component_cache_kernel<decltype(direction)::value><<<
            static_cast<int>((count * parameters.neighbors + 127) / 128),
            128, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, component_cache);
        check(cudaGetLastError(), "GPU coarse component table launch");
        v3_body_query_system_kernel<decltype(direction)::value,
                                   decltype(reuse)::value, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems, component_cache);
        return;
      }
#endif
#ifdef GCVO_GPU_BODY_GAUSSIAN_SPECIALIZATION
      if (parameters.neighbors >= 16 && parameters.radial_scale_squared == 0.0 &&
          std::isinf(parameters.compact_support_squared)) {
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
        ++backend.gaussian_evaluations;
#endif
        v3_body_query_system_kernel<decltype(direction)::value,
                                   decltype(reuse)::value, false, true,
                                   false, false, false, false, DualQuerySystem><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems);
        return;
      }
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
      ++backend.generic_body_evaluations;
#endif
#endif
#ifdef GCVO_GPU_FINE_RANK4_20261005
      if (parameters.neighbors==4 && count>=4096) {
        fine_rank4_20261005::kernel<decltype(direction)::value><<<
            static_cast<int>((count+31)/32),128,0,stream>>>(
                backend.device_fixed_body,backend.device_moving_raw,
                static_cast<int>(backend.fixed_count),static_cast<int>(backend.moving_count),
                knn.result_indices,knn.result_distances,static_cast<int>(count),parameters,
                query_systems,reduced_device,
                query_moving ? backend.device_moving_masses : backend.device_fixed_masses,
                knn.failure_count);
        check(cudaGetLastError(),"GPU fine four-rank posterior launch");
        return;
      }
#endif
      auto launch_native_body_variant = [&](auto unbounded_distances, auto store_payload, auto gaussian) {
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
      const auto* fixed_body = backend.coarse_aggregation && query_moving
          ? backend.coarse_fixed.body : backend.device_fixed_body;
      const auto* moving_raw = backend.coarse_aggregation && !query_moving
          ? backend.coarse_moving.raw : backend.device_moving_raw;
      const int fixed_count = static_cast<int>(backend.coarse_aggregation && query_moving
          ? backend.coarse_fixed.count : backend.fixed_count);
      const int moving_count = static_cast<int>(backend.coarse_aggregation && !query_moving
          ? backend.coarse_moving.count : backend.moving_count);
#endif
#if defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || defined(GCVO_GPU_FINE_SERIAL4_20261005)
      auto launch_coarse_specialization = [&](auto coarse, auto coarse_gaussian, auto fixed_neighbors) {
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
      auto launch_score_specialization=[&](auto score_mode) {
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
      auto launch_affine_table_specialization=[&](auto table_mode) {
      constexpr bool record_affine=std::decay_t<decltype(table_mode)>::value;
#endif
      v3_body_query_system_kernel<decltype(direction)::value,
                                 decltype(reuse)::value, false,
#if defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || defined(GCVO_GPU_FINE_SERIAL4_20261005)
                                 decltype(coarse_gaussian)::value,
#else
                                 decltype(gaussian)::value,
#endif
                                 false, false, false, false, DualQuerySystem
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
                                 , true
#else
                                 , false
#endif
                                 , decltype(unbounded_distances)::value
                                 , decltype(store_payload)::value
#if defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || defined(GCVO_GPU_FINE_SERIAL4_20261005)
                                 , decltype(coarse)::value, decltype(fixed_neighbors)::value
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
                                 , decltype(score_mode)::value
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
                                 , record_affine
#endif
                                 ><<<
          static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
          kBodyQueryThreads, 0, stream>>>(
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
              fixed_body, moving_raw, fixed_count, moving_count,
#else
              backend.device_fixed_body, backend.device_moving_raw,
              static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
#endif
              knn.result_indices, knn.result_distances,
              static_cast<int>(count), parameters, query_systems
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
              , reduced_device,
              query_moving ? backend.device_moving_masses : backend.device_fixed_masses,
              knn.failure_count
#endif
#ifdef GCVO_GPU_POINT_COV_SOA_20261004
              , backend.device_fixed_body_fields,backend.device_moving_raw_fields
#endif
#ifdef GCVO_GPU_INPUT_BOUNDED_INVERSE_20261004
              , backend.inverse_pose_bounded &&
                input_bounded_inverse_20261004::bounded(parameters.bandwidth_squared,
                    input_bounded_inverse_20261004::kInputCovarianceLimit)
#endif
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
              , graph_eligible ? backend.device_graph_temperature : nullptr
#endif
// ROUNDED_WORK_DISPATCH_BEGIN
#ifdef GCVO_GPU_ROUNDED_WORK_STATS
              , backend.device_rounded_work + 12 * parameters.neighbors + 6 * query_moving
#endif
// ROUNDED_WORK_DISPATCH_END
#ifdef GCVO_GPU_ZERO_WEIGHT_WORK_STATS
              , backend.device_zero_work + 6 * parameters.neighbors + 3 * query_moving
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
              , backend.coarse_aggregation ? (query_moving ? backend.coarse_fixed.body_scatter
                                                          : backend.coarse_moving.scatter) : nullptr,
                backend.coarse_aggregation ? (query_moving ? backend.coarse_fixed.log_mass
                                                          : backend.coarse_moving.log_mass) : nullptr
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
              , record_affine ?
                (query_moving ? backend.affine_table_forward->components : backend.affine_table_reverse->components) : nullptr,
                record_affine ?
                (query_moving ? backend.affine_table_forward->partitions : backend.affine_table_reverse->partitions) : nullptr
#endif
              );
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
      };
      if constexpr(std::decay_t<decltype(coarse_gaussian)>::value && !std::decay_t<decltype(score_mode)>::value)
        if(backend.affine_table_request)launch_affine_table_specialization(std::true_type{});
        else launch_affine_table_specialization(std::false_type{});
      else launch_affine_table_specialization(std::false_type{});
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
      };
      // The new request is always payload-free. Avoid instantiating an
      // unavailable score/full-query combination even in an unreachable host
      // branch. Original full/grouped requests independently compile false.
      if constexpr (!decltype(store_payload)::value) {
        if(native_score_only)launch_score_specialization(std::true_type{});
        else launch_score_specialization(std::false_type{});
      } else launch_score_specialization(std::false_type{});
#endif
#if defined(GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005) || defined(GCVO_GPU_FINE_SERIAL4_20261005)
      };
#endif
#ifdef GCVO_GPU_COARSE_MOMENT_AGGREGATION_20261005
      // Compile the old evaluator independently: no new energy branch or
      // per-component registers exist in any dense/medium/fine/off kernel.
      if(backend.coarse_aggregation) {
#ifdef GCVO_GPU_COARSE_NATIVE_K8_20261005
        // Exactly the original eight components, original rank-serial fold,
        // inverse and log-determinant correction. Compile out only absent
        // radial/compact paths; no shuffle or extra component storage.
        if(parameters.neighbors==8 && parameters.radial_scale_squared==0.0 &&
            std::isinf(parameters.compact_support_squared))
          launch_coarse_specialization(std::true_type{},std::true_type{},
              std::integral_constant<int,8>{});
        else
#endif
          launch_coarse_specialization(std::true_type{},gaussian,
              std::integral_constant<int,0>{});
      } else {
#ifdef GCVO_GPU_FINE_SERIAL4_20261005
        // SAME four native ranks and fold, no parallel nodes or new sums.
        // Negative infinity must NOT enter the positive-infinite Gaussian path.
        if(fine_serial4_20261005::eligible(parameters.neighbors,parameters.radial_scale_squared,
            parameters.compact_support_squared))
          launch_coarse_specialization(std::false_type{},std::true_type{},std::integral_constant<int,4>{});
        else
#endif
          launch_coarse_specialization(std::false_type{},gaussian,std::integral_constant<int,0>{});
      }
#elif defined(GCVO_GPU_FINE_SERIAL4_20261005)
      if(fine_serial4_20261005::eligible(parameters.neighbors,parameters.radial_scale_squared,
          parameters.compact_support_squared))
        launch_coarse_specialization(std::false_type{},std::true_type{},std::integral_constant<int,4>{});
      else launch_coarse_specialization(std::false_type{},gaussian,std::integral_constant<int,0>{});
#endif
      };
      auto launch_native_body = [&](auto unbounded_distances,auto store_payload) {
#ifdef GCVO_GPU_FUSED_GAUSSIAN_20261004
        // A migration of the existing Gaussian arithmetic specialization to
        // the now-accepted register-fold path. No new model. Invalid/nonzero
        // radial and finite/NaN compact parameters use the original generic
        // entry; its support, force arithmetic and full payload stay intact.
        if(parameters.neighbors>=16 && parameters.radial_scale_squared==0.0 &&
            std::isinf(parameters.compact_support_squared))
          launch_native_body_variant(unbounded_distances,store_payload,std::true_type{});
        else
#endif
#ifdef GCVO_GPU_AFFINE_COMPONENT_TABLE_20261006
        if(backend.affine_table_request)
          launch_native_body_variant(unbounded_distances,store_payload,std::true_type{});
        else
#endif
          launch_native_body_variant(unbounded_distances,store_payload,std::false_type{});
      };
      auto launch_payload_mode = [&](auto unbounded_distances) {
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
        if (totals_only)launch_native_body(unbounded_distances,std::false_type{});
        else
#endif
          launch_native_body(unbounded_distances,std::true_type{});
      };
#ifdef GCVO_GPU_UNBOUNDED_DISTANCE_LOAD_20261004
      if (parameters.maximum_squared==std::numeric_limits<double>::infinity())
        launch_payload_mode(std::true_type{});
      else launch_payload_mode(std::false_type{});
#else
      launch_payload_mode(std::false_type{});
#endif
    };
#ifdef GCVO_GPU_BODY_COMPONENT_WARP
    if (parameters.neighbors >= 16 && parameters.neighbors <= 32) {
      if (query_moving)
        v3_body_warp_query_system_kernel<true><<<
            static_cast<int>((count + 3) / 4), 128, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems);
      else
        v3_body_warp_query_system_kernel<false><<<
            static_cast<int>((count + 3) / 4), 128, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems);
    } else
#endif
#ifdef GCVO_GPU_FINE_PRECISION_RESIDUAL
    // Arithmetic specialization, not estimator/output selection. Both kernels
    // evaluate the same point/finite-surface objective and normal model.
    if (query_moving) {
      if (parameters.neighbors <= 4)
        launch_body(std::true_type{}, std::true_type{});
      else
        launch_body(std::true_type{}, std::false_type{});
    } else {
      if (parameters.neighbors <= 4)
        launch_body(std::false_type{}, std::true_type{});
      else
        launch_body(std::false_type{}, std::false_type{});
    }
#else
#ifdef GCVO_GPU_REUSE_PRECISION_RESIDUAL
    if (query_moving) launch_body(std::true_type{}, std::true_type{});
    else launch_body(std::false_type{}, std::true_type{});
#else
    if (query_moving) launch_body(std::true_type{}, std::false_type{});
    else launch_body(std::false_type{}, std::false_type{});
#endif
#endif
#else
#ifdef GCVO_GPU_COARSE_COMPONENT_TILE
    if (parameters.neighbors >= 16
#ifdef GCVO_GPU_COARSE_COMPONENT_FLAT_LSE
        && parameters.neighbors <= 32
#endif
        ) {
      v3_tiled_query_system_kernel<<<
          static_cast<int>((count + kComponentTileWarps - 1) / kComponentTileWarps),
          kComponentTileWarps * 32, 0, stream>>>(
              backend.device_fixed, backend.device_moving_pose,
              static_cast<int>(backend.fixed_count),
              static_cast<int>(backend.moving_count),
              knn.result_indices, knn.result_distances,
              static_cast<int>(count), query_moving, parameters, query_systems);
    } else
#endif
    if(parameters.direct_score_enabled) launch_direct_refined(
        backend.device_fixed, backend.device_moving_pose,
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
        backend.device_moving_raw,
#endif
        static_cast<int>(backend.fixed_count),
        static_cast<int>(backend.moving_count),
        knn.result_indices, knn.result_distances,
        static_cast<int>(count), query_moving,
        parameters,
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
        backend.current_rigid_pose,
#endif
        query_systems
#ifdef GCVO_GPU_ENERGY_TRIAL
        , energy_only
#endif
        , stream, backend.direct_precision_owner, backend.direct_precision_epoch);
else v3_query_system_kernel<<<static_cast<int>((count + 127) / 128),
                             128, 0, stream>>>(
        backend.device_fixed, backend.device_moving_pose,
#ifdef GCVO_GPU_LOCAL_BLOCK_HESSIAN
        backend.device_moving_raw,
#endif
        static_cast<int>(backend.fixed_count),
        static_cast<int>(backend.moving_count),
        knn.result_indices, knn.result_distances,
        static_cast<int>(count), query_moving,
        parameters,
#if defined(GCVO_GPU_EXACT_COVARIANCE_GRADIENT) || \
    defined(GCVO_GPU_LOCAL_BLOCK_HESSIAN)
        backend.current_rigid_pose,
#endif
        query_systems
#ifdef GCVO_GPU_ENERGY_TRIAL
        , energy_only
#endif
        );
#endif  // GCVO_GPU_BODY_QUERY_MOMENTS
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
    GpuQuerySystem* oracle = query_moving
        ? backend.device_forward_oracle : backend.device_reverse_oracle;
    int* audit_index = query_moving
        ? backend.device_forward_audit_index : backend.device_reverse_audit_index;
    check(cudaMemsetAsync(audit_index, 0xff, sizeof(int), stream),
          "GPU body-moment mismatch index reset");
    if(parameters.direct_score_enabled) launch_direct_refined(
        backend.device_fixed, backend.device_moving_pose,
        static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
        knn.oracle_indices, knn.oracle_distances, static_cast<int>(count),
#else
        knn.result_indices, knn.result_distances, static_cast<int>(count),
#endif
        query_moving, parameters, oracle, stream, backend.direct_precision_owner, backend.direct_precision_epoch);
else v3_query_system_kernel<<<static_cast<int>((count + 127) / 128), 128, 0, stream>>>(
        backend.device_fixed, backend.device_moving_pose,
        static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
        knn.oracle_indices, knn.oracle_distances, static_cast<int>(count),
#else
        knn.result_indices, knn.result_distances, static_cast<int>(count),
#endif
        query_moving, parameters, oracle);
    check(cudaGetLastError(), "GPU body-moment query oracle launch");
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
    if (energy_only && parameters.neighbors >= 16 && parameters.neighbors <= 64 &&
        std::isinf(parameters.compact_support_squared)) {
      // Audit energy-only output BEFORE replacing it with the exact cached
      // normal fold for the existing full-system oracle. Diagnostic only.
      compare_cached_trial_energy_kernel<<<static_cast<int>((count + 127) / 128),
                                           128, 0, stream>>>(
          oracle, query_systems, static_cast<int>(count), knn.failure_count, audit_index);
      check(cudaGetLastError(), "GPU cached trial energy comparison launch");
      if (query_moving)
        v3_body_query_system_kernel<true, true, false, false, false, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems, backend.device_forward_soa);
      else
        v3_body_query_system_kernel<false, true, false, false, false, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count),
                parameters, query_systems, backend.device_reverse_soa);
      check(cudaGetLastError(), "GPU cached trial audit normal completion launch");
    }
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    if (!transaction_trial) {
#endif
    compare_body_query_systems_kernel<<<
        static_cast<int>((count + 127) / 128), 128, 0, stream>>>(
            oracle, query_systems, static_cast<int>(count), knn.failure_count, audit_index,
            query_moving ? backend.device_forward_audit_maxima : backend.device_reverse_audit_maxima);
    check(cudaGetLastError(), "GPU body-moment system comparison launch");
    backend.body_audit_queries += count;
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    }
#endif
#endif
    check(cudaGetLastError(), "GPU bidirectional posterior launch");
    if (backend.timing_enabled)
      check(cudaEventRecord(events[2], stream), "GPU dual posterior timer stop");
// POSTERIOR_SERIAL_RECORD_BEGIN
#ifdef GCVO_GPU_SERIAL_LARGE_POSTERIOR
    if (query_moving && serial_posteriors)
      check(cudaEventRecord(backend.posterior_forward_ready, stream),
            "GPU record completed forward posterior");
#endif
// POSTERIOR_SERIAL_RECORD_END
    const std::size_t blocks = (count + 31) / 32;
#ifdef GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST
    // Test binary only; production never reads this environment variable.
    const char* injected_direction = std::getenv("GCVO_TEST_PACKED_FAILURE");
    const bool injected_failure = injected_direction && std::strcmp(injected_direction,
            query_moving ? "forward" : "reverse") == 0;
    if (injected_failure)
      check(cudaMemsetAsync(knn.failure_count, 1, sizeof(int), stream),
            "test-only GPU status injection");
#endif
#ifdef GCVO_GPU_UNIQUE_SYSTEM_REDUCE_20261004
    constexpr int reduction_rows = 4;
#else
    constexpr int reduction_rows = 6;
#endif
#if !defined(GCVO_GPU_FUSED_BODY_REDUCE_20261004) || defined(GCVO_GPU_PACKED_DOWNLOAD_FAILURE_TEST)
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
    // Test-only injection occurs after posterior completion. Re-run the
    // original fold on injected requests to propagate that newly written
    // device status; production performs only the register fold above.
    if (injected_failure) {
#endif
#ifdef GCVO_GPU_FLOAT_REVERSE_BLOCK_FOLD_20261006
    if(backend.float_reverse_block_request) {
      // Test-only injection follows the fused posterior. Never read omitted
      // reverse query normals merely to propagate the actual failure status.
      check(cudaMemcpyAsync(reinterpret_cast<int*>(reduced_device+blocks),
              knn.failure_count,sizeof(int),cudaMemcpyDeviceToDevice,stream),
            "test-only reverse proposal packed device status");
    }else
#endif
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
    if (native_score_only) {
      // Score requests deliberately omit the query-normal payload. Propagate
      // the actual injected DEVICE status into the original packed offset,
      // without reading unmaterialized/stale query normals in this fault test.
      check(cudaMemcpyAsync(reinterpret_cast<int*>(reduced_device+blocks),
              knn.failure_count,sizeof(int),cudaMemcpyDeviceToDevice,stream),
            "test-only native score packed device status");
    } else {
#endif
    v3_reduce_query_system_kernel<<<
        dim3(static_cast<unsigned int>(blocks), reduction_rows),
        dim3(32, 8), 0, stream>>>(
            query_systems, static_cast<int>(count), reduced_device
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
            , query_moving ? backend.device_moving_masses
                           : backend.device_fixed_masses
#endif
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
            , knn.failure_count
#endif
            );
    check(cudaGetLastError(), "GPU bidirectional block reduction launch");
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
    }
#endif
#ifdef GCVO_GPU_FUSED_BODY_REDUCE_20261004
    }
#endif
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    // No host copy or synchronization between energy and its normal replay.
    if (transaction_trial) return;
#endif
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
    v3_fold_reduced_systems_in_order_kernel<<<1, 64, 0, stream>>>(
        reduced_device, static_cast<int>(blocks)
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
        , true
#endif
        );
    check(cudaGetLastError(), "GPU ordered final reduction launch");
    const std::size_t downloaded_blocks = 1;
#elif defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004)
    if (summed
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
        && sum_on_device(count)
#endif
        ) {
#ifdef GCVO_GPU_UNIQUE_FINAL_FOLD_20261004
      constexpr int final_fold_threads=32;
#else
      constexpr int final_fold_threads=64;
#endif
      v3_fold_reduced_systems_in_order_kernel<<<1,final_fold_threads,0,stream>>>(
          reduced_device,static_cast<int>(blocks),true);
      check(cudaGetLastError(),"GPU explicitly requested ordered final reduction launch");
    }
    const std::size_t downloaded_blocks=
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
        downloaded_groups(count);
#else
        summed ? 1 : blocks;
#endif
#else
    const std::size_t downloaded_blocks = blocks;
#endif
    if (backend.timing_enabled)
      check(cudaEventRecord(events[3], stream), "GPU dual reduction timer stop");
    const std::size_t downloaded_bytes = downloaded_blocks * sizeof(GpuBlockSystem)
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
        + sizeof(int)
#endif
#ifdef GCVO_GPU_FLOAT_RANKFOLD_PACKED_GUARD_20261006
        + (backend.float_rankfold_request ? sizeof(int) : 0)
#endif
#ifdef GCVO_GPU_FLOAT_FORWARD_BLOCK_AUDIT_20261006
        + (backend.float_forward_block_request && query_moving ? 2*sizeof(int) : 0)
#endif
        ;
    check(cudaMemcpyAsync(reduced_host, reduced_device, downloaded_bytes,
                          cudaMemcpyDeviceToHost, stream),
          "GPU bidirectional block-system download");
#ifdef GCVO_GPU_TANGENT_CURVATURE_STREAM_20261006
    if(backend.tangent_request) {
      auto& side=*(query_moving ? backend.tangent_forward : backend.tangent_reverse);
      check(cudaMemcpyAsync(side.host,side.device,side.count*sizeof(*side.host),
          cudaMemcpyDeviceToHost,stream),"tangent covariance original-stream download");
    }
#endif
    if (backend.timing_enabled)
      check(cudaEventRecord(events[4], stream), "GPU dual download timer stop");
  };
  auto launch_both = [&] {
    launch_direction(true, backend.forward_stream, *backend.fixed_knn.impl_,
                     backend.device_forward_queries,
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
                     backend.device_compact_forward,
#else
                     backend.device_query_systems,
#endif
                     backend.device_reduced_systems,
                     backend.host_reduced_forward,
                     backend.moving_count, backend.forward_timing_events);
    launch_direction(false, backend.reverse_stream, *backend.moving_knn.impl_,
                     backend.device_reverse_queries,
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
                     backend.device_compact_reverse,
#else
                     backend.device_query_systems_reverse,
#endif
                     backend.device_reduced_systems_reverse,
                     backend.host_reduced_reverse,
                     backend.fixed_count, backend.reverse_timing_events);
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
    if (transaction_trial) {
      check(cudaEventRecord(backend.trial_reverse_ready, backend.reverse_stream),
            "GPU trial reverse energy-ready record");
      check(cudaStreamWaitEvent(backend.forward_stream, backend.trial_reverse_ready),
            "GPU trial bilateral energy-ready wait");
#ifdef GCVO_GPU_PARALLEL_TRIAL_GATE
      trial_energy_gate::require_normals_warp_kernel<<<1, 32, 0, backend.forward_stream>>>(
#else
      trial_energy_gate::require_normals_kernel<<<1, 1, 0, backend.forward_stream>>>(
#endif
          backend.device_reduced_systems, static_cast<int>((backend.moving_count + 31) / 32),
          backend.device_reduced_systems_reverse, static_cast<int>((backend.fixed_count + 31) / 32),
          normalize_by_mass, current_error, trial_normals_required);
      check(cudaGetLastError(), "GPU conservative trial normal requirement launch");
      check(cudaEventRecord(backend.trial_gate_ready, backend.forward_stream),
            "GPU trial normal requirement-ready record");
      check(cudaStreamWaitEvent(backend.reverse_stream, backend.trial_gate_ready),
            "GPU trial normal requirement-ready wait");
      auto complete_direction = [&](auto direction, cudaStream_t stream,
                                    ExactKnnTree::Impl& knn, GpuQuerySystem* queries,
                                    GpuBlockSystem* reduced, GpuBlockSystem* host,
                                    std::size_t count, const std::array<cudaEvent_t, 5>& events) {
        constexpr bool forward = decltype(direction)::value;
        v3_body_query_system_kernel<forward, true, false, false, false, true, false, true><<<
            static_cast<int>((count + kBodyQueryThreads - 1) / kBodyQueryThreads),
            kBodyQueryThreads, 0, stream>>>(
                backend.device_fixed_body, backend.device_moving_raw,
                static_cast<int>(backend.fixed_count), static_cast<int>(backend.moving_count),
                knn.result_indices, knn.result_distances, static_cast<int>(count), parameters,
                queries, forward ? backend.device_forward_soa : backend.device_reverse_soa,
                forward ? backend.device_forward_schedule : backend.device_reverse_schedule,
                forward ? backend.device_forward_partitions : backend.device_reverse_partitions,
                trial_normals_required);
        check(cudaGetLastError(), "GPU exact posterior-schedule normal replay launch");
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
        compare_body_query_systems_kernel<<<static_cast<int>((count + 127) / 128),
                                            128, 0, stream>>>(
            forward ? backend.device_forward_oracle : backend.device_reverse_oracle,
            queries, static_cast<int>(count), knn.failure_count,
            forward ? backend.device_forward_audit_index : backend.device_reverse_audit_index,
            forward ? backend.device_forward_audit_maxima : backend.device_reverse_audit_maxima,
            trial_normals_required);
        check(cudaGetLastError(), "GPU transaction trial energy/normal oracle comparison");
        backend.body_audit_queries += count;
#endif
        if (backend.timing_enabled)
          check(cudaEventRecord(events[2], stream), "GPU transaction posterior timer stop");
        const std::size_t blocks = (count + 31) / 32;
        v3_reduce_query_system_kernel<<<dim3(static_cast<unsigned int>(blocks), 6),
                                       dim3(32, 8), 0, stream>>>(
            queries, static_cast<int>(count), reduced,
            forward ? backend.device_moving_masses : backend.device_fixed_masses,
            knn.failure_count);
        check(cudaGetLastError(), "GPU transaction final original block reduction launch");
        if (backend.timing_enabled)
          check(cudaEventRecord(events[3], stream), "GPU transaction reduction timer stop");
        // The existing extra allocated block holds status plus this four-byte
        // flag. The original reducer overwrites only status, not the flag.
        const std::size_t bytes = blocks * sizeof(GpuBlockSystem) +
                                  sizeof(int) * (forward ? 2 : 1);
        check(cudaMemcpyAsync(host, reduced, bytes, cudaMemcpyDeviceToHost, stream),
              "GPU transaction single packed-system download");
        if (backend.timing_enabled)
          check(cudaEventRecord(events[4], stream), "GPU transaction download timer stop");
      };
      complete_direction(std::true_type{}, backend.forward_stream, *backend.fixed_knn.impl_,
                         backend.device_query_systems, backend.device_reduced_systems,
                         backend.host_reduced_forward, backend.moving_count, backend.forward_timing_events);
      complete_direction(std::false_type{}, backend.reverse_stream, *backend.moving_knn.impl_,
                         backend.device_query_systems_reverse, backend.device_reduced_systems_reverse,
                         backend.host_reduced_reverse, backend.fixed_count, backend.reverse_timing_events);
    }
#endif
  };
#ifdef GCVO_GPU_SOLVER_CUDA_GRAPH
  if (graph_eligible) {
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    // Previous requests synchronized both streams. This pinned value is not
    // overwritten until the current graph and both packed downloads finish.
    // The fork dependency orders the copy before both posterior directions.
    if (!backend.graph_temperature_ready ||
        std::memcmp(backend.host_graph_temperature,&parameters.temperature,sizeof(double))!=0) {
      *backend.host_graph_temperature=parameters.temperature;
      check(cudaMemcpyAsync(backend.device_graph_temperature,backend.host_graph_temperature,
                            sizeof(double),cudaMemcpyHostToDevice,backend.forward_stream),
            "GPU exact graph temperature upload");
      backend.graph_temperature_ready=true;
      ++backend.graph_temperature_uploads;
    }
#endif
    if (backend.solver_graph_execution &&
        !same_graph_parameters(backend.graph_parameters, parameters)) {
      check(cudaGraphExecDestroy(backend.solver_graph_execution),
            "GPU stale solver graph destroy");
      backend.solver_graph_execution = nullptr;
    }
    // Pose preparation remains an ordinary fresh kernel before every replay.
    // This real wait is outside capture and orders it before the whole graph.
    check(cudaStreamWaitEvent(backend.forward_stream, backend.pose_event),
          "GPU solver graph pose wait");
    if (!backend.solver_graph_execution) {
      cudaGraph_t graph = nullptr;
      check(cudaStreamBeginCapture(backend.forward_stream, cudaStreamCaptureModeThreadLocal),
            "GPU solver graph capture begin");
      try {
        capturing_graph = true;
        check(cudaEventRecord(backend.graph_fork_event, backend.forward_stream),
              "GPU solver graph fork record");
        check(cudaStreamWaitEvent(backend.reverse_stream, backend.graph_fork_event),
              "GPU solver graph fork wait");
        launch_both();
        check(cudaEventRecord(backend.graph_join_event, backend.reverse_stream),
              "GPU solver graph join record");
        check(cudaStreamWaitEvent(backend.forward_stream, backend.graph_join_event),
              "GPU solver graph join wait");
      } catch (...) {
        // End an invalidated capture before unwinding; buffers/streams remain
        // owned by this context. Never silently substitute an unaudited path.
        cudaStreamEndCapture(backend.forward_stream, &graph);
        if (graph) cudaGraphDestroy(graph);
        throw;
      }
      capturing_graph = false;
      check(cudaStreamEndCapture(backend.forward_stream, &graph),
            "GPU solver graph capture end");
      const cudaError_t instantiated = cudaGraphInstantiateWithFlags(
          &backend.solver_graph_execution, graph, 0);
      cudaGraphDestroy(graph);
      check(instantiated, "GPU solver graph instantiate");
      backend.graph_parameters = parameters;
      ++backend.graph_captures;
    } else {
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
      // The CUDA oracle kernels execute on every replay, not only capture.
      backend.body_audit_queries += backend.fixed_count + backend.moving_count;
#endif
    }
    check(cudaGraphLaunch(backend.solver_graph_execution, backend.forward_stream),
          "GPU solver graph replay");
    ++backend.graph_replays;
#ifdef GCVO_GPU_DENSE_TEMPERATURE_GRAPH_20261004
    // search_prepared_device also publishes this host metadata. Graph replay
    // executes its kernels but not its C++ assignments; restore them exactly.
    backend.fixed_knn.impl_->batch.query_count=backend.moving_count;
    backend.moving_knn.impl_->batch.query_count=backend.fixed_count;
    backend.fixed_knn.impl_->batch.neighbors=parameters.neighbors+1;
    backend.moving_knn.impl_->batch.neighbors=parameters.neighbors+1;
#endif
  } else {
    launch_both();
    ++backend.graph_native_evaluations;
  }
#else
  launch_both();
#endif
  check(cudaStreamSynchronize(backend.forward_stream),
        "GPU forward evaluation sync");
  check(cudaStreamSynchronize(backend.reverse_stream),
        "GPU reverse evaluation sync");
#ifdef GCVO_GPU_BIDIRECTIONAL_BASE_WORK_STATS
  // Both arrays are now exact ordered native supports at the same pose.
  // Only the rank-independent, compact-disabled domain is eligible for
  // sharing a complete component. Counts do not alter either query fold.
  if (parameters.neighbors >= 16 &&
      std::isinf(parameters.compact_support_squared)) {
    if (parameters.neighbors > backend.base_work_maximum_neighbors)
      throw std::runtime_error("GPU base-work counter capacity mismatch");
    const auto queries = std::max(backend.fixed_count, backend.moving_count);
    if (queries) {
      bidirectional_base_work::count_kernel<<<(queries + 127) / 128, 128, 0,
                                              backend.forward_stream>>>(
          backend.fixed_knn.impl_->result_indices,
          backend.fixed_knn.impl_->result_distances,
          backend.moving_knn.impl_->result_indices,
          backend.moving_knn.impl_->result_distances,
          static_cast<int>(backend.fixed_count),
          static_cast<int>(backend.moving_count), parameters.neighbors,
          parameters.maximum_squared,
          backend.device_base_work + 4 * parameters.neighbors);
      check(cudaGetLastError(), "GPU reciprocal-support diagnostic launch");
      check(cudaStreamSynchronize(backend.forward_stream),
            "GPU reciprocal-support diagnostic sync");
    }
  }
#endif
  int forward_failures = 0;
  int reverse_failures = 0;
#ifdef GCVO_GPU_PACKED_SOLVER_DOWNLOAD
  // Both stream synchronizations above complete the packed pinned downloads.
  // memcpy avoids type-aliasing an int stored after the double block payload.
  std::memcpy(&forward_failures,
              backend.host_reduced_forward +
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
                  1,
#elif defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004)
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
                  downloaded_groups(backend.moving_count),
#else
                  (summed ? 1 : (backend.moving_count+31)/32),
#endif
#else
                  (backend.moving_count + 31) / 32,
#endif
              sizeof(int));
  std::memcpy(&reverse_failures,
              backend.host_reduced_reverse +
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
                  1,
#elif defined(GCVO_GPU_REQUESTED_FINAL_FOLD_20261004)
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
                  downloaded_groups(backend.fixed_count),
#else
                  (summed ? 1 : (backend.fixed_count+31)/32),
#endif
#else
                  (backend.fixed_count + 31) / 32,
#endif
              sizeof(int));
#else
  check(cudaMemcpy(&forward_failures, backend.fixed_knn.impl_->failure_count,
                   sizeof(int), cudaMemcpyDeviceToHost),
        "GPU forward traversal check");
  check(cudaMemcpy(&reverse_failures, backend.moving_knn.impl_->failure_count,
                   sizeof(int), cudaMemcpyDeviceToHost),
        "GPU reverse traversal check");
#endif
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  backend.fixed_knn.impl_->failure_zero_confirmed = forward_failures == 0;
  backend.moving_knn.impl_->failure_zero_confirmed = reverse_failures == 0;
#endif
  if (forward_failures || reverse_failures) {
// FIELD_SCATTER_FAILURE_COUNTS_BEGIN
#ifdef GCVO_GPU_FIELD_SCATTER_FAILURE_COUNTS
    std::cerr << "FIELD_SCATTER_FAILURE_COUNTS " << parameters.neighbors << ' '
              << forward_failures << ' ' << reverse_failures << '\n';
#endif
// FIELD_SCATTER_FAILURE_COUNTS_END
#ifdef GCVO_GPU_BODY_QUERY_VALIDATE
    backend.body_audit_failed = true;
    const bool forward = forward_failures != 0;
    int index = -1;
    check(cudaMemcpy(&index, forward ? backend.device_forward_audit_index :
                                      backend.device_reverse_audit_index,
                     sizeof(int), cudaMemcpyDeviceToHost), "GPU mismatch index download");
    if (index >= 0) {
      GpuQuerySystem reference{}, candidate{};
      check(cudaMemcpy(&reference, (forward ? backend.device_forward_oracle :
                                             backend.device_reverse_oracle) + index,
                       sizeof(reference), cudaMemcpyDeviceToHost), "GPU query oracle download");
      check(cudaMemcpy(&candidate, (forward ? backend.device_query_systems :
                                             backend.device_query_systems_reverse) + index,
                       sizeof(candidate), cudaMemcpyDeviceToHost), "GPU query candidate download");
      std::cerr << std::setprecision(17) << "BODY_QUERY_MOMENT_AUDIT_MISMATCH "
                << (forward ? "FORWARD " : "REVERSE ") << index << " valid "
                << reference.valid << ' ' << candidate.valid << " error "
                << reference.error << ' ' << candidate.error << '\n';
      for (int component = 0; component < 6; ++component)
        if (fabs(reference.gradient[component] - candidate.gradient[component]) >
            1e-11 * (1.0 + fabs(reference.gradient[component])))
          std::cerr << "BODY_QUERY_GRADIENT_MISMATCH " << component << ' '
                    << reference.gradient[component] << ' '
                    << candidate.gradient[component] << '\n';
      for (int component = 0; component < 36; ++component)
        if (fabs(reference.hessian[component] - candidate.hessian[component]) >
            1e-11 * (1.0 + fabs(reference.hessian[component])))
          std::cerr << "BODY_QUERY_HESSIAN_MISMATCH " << component << ' '
                    << reference.hessian[component] << ' '
                    << candidate.hessian[component] << '\n';
    }
    throw std::runtime_error("GPU body-moment fixed-pose system or KNN audit failed");
#else
    throw std::runtime_error("GPU bidirectional KNN traversal stack overflow");
#endif
  }
#if defined(GCVO_GPU_FIXED_SUPPORT_INNER) || \
    defined(GCVO_GPU_ENERGY_TRIAL)
  if (!fixed_support) {
    backend.exact_support_stride = parameters.neighbors + 1;
    backend.exact_support_ready = true;
#ifdef GCVO_GPU_ENERGY_TRIAL
    backend.exact_support_pose = backend.current_pose;
#endif
  }
#endif
#ifdef GCVO_GPU_CERTIFIED_VALIDATE
  int forward_mismatches = 0;
  int reverse_mismatches = 0;
  check(cudaMemcpy(&forward_mismatches,
                   backend.fixed_knn.impl_->mismatch_count, sizeof(int),
                   cudaMemcpyDeviceToHost),
        "GPU forward neighbor oracle check");
  check(cudaMemcpy(&reverse_mismatches,
                   backend.moving_knn.impl_->mismatch_count, sizeof(int),
                   cudaMemcpyDeviceToHost),
        "GPU reverse neighbor oracle check");
  if (forward_mismatches || reverse_mismatches)
    throw std::runtime_error("GPU certified neighbor cache changed exact top-K");
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
  if (!fixed_support &&
      (!backend.fixed_knn.impl_->cache_ready ||
       !backend.moving_knn.impl_->cache_ready))
    promote_last_neighbors();
#endif
#ifdef GCVO_GPU_SMALL_CPU_TOTAL_FOLD_20261004
  if (summed) {
    auto finish_total=[&](GpuBlockSystem* host,std::size_t query_count) {
      if(sum_on_device(query_count))return;
      GpuBlockSystem total{};
      for(std::size_t block=0;block<downloaded_groups(query_count);++block)
        for(int field=0;field<45;++field)total.values[field]+=host[block].values[field];
      host[0]=total;
    };
    finish_total(backend.host_reduced_forward,backend.moving_count);
    finish_total(backend.host_reduced_reverse,backend.fixed_count);
  }
#endif
  if (backend.timing_enabled) {
    auto accumulate_stage_times = [&](const std::array<cudaEvent_t, 5>& events) {
      double* totals[4] = {
          &backend.timing.knn_kernel_seconds,
          &backend.timing.posterior_kernel_seconds,
          &backend.timing.reduction_kernel_seconds,
          &backend.timing.system_download_seconds};
      for (int stage = 0; stage < 4; ++stage) {
        float milliseconds = 0.0f;
        check(cudaEventElapsedTime(&milliseconds, events[stage],
                                   events[stage + 1]),
              "GPU dual stage elapsed timer");
        *totals[stage] += milliseconds / 1000.0;
      }
    };
    accumulate_stage_times(backend.forward_timing_events);
    accumulate_stage_times(backend.reverse_timing_events);
    backend.timing.dual_evaluation_wall_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
    ++backend.timing.bidirectional_evaluations;
  }
#ifdef GCVO_GPU_CACHED_TRIAL_NORMALS
  if (energy_only) {
    backend.cached_trial_parameters = parameters;
    backend.cached_trial_pose = backend.prepared_trial_pose;
    backend.cached_trial_normals_pending = parameters.neighbors >= 16 &&
        parameters.neighbors <= 64 && std::isinf(parameters.compact_support_squared);
    backend.cached_trial_ready = true;
  }
#endif
  GpuBidirectionalBatch result{
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
      {backend.host_reduced_forward, 1}, {backend.host_reduced_reverse, 1}};
#else
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
      {backend.host_reduced_forward,summed ? 1 : (backend.moving_count+31)/32},
      {backend.host_reduced_reverse,summed ? 1 : (backend.fixed_count+31)/32}};
#else
      {backend.host_reduced_forward, (backend.moving_count + 31) / 32},
      {backend.host_reduced_reverse, (backend.fixed_count + 31) / 32}};
#endif
#endif
#ifdef GCVO_GPU_DEVICE_TRIAL_TRANSACTION
  if (transaction_trial) {
    int required = -1;
    const auto* status = reinterpret_cast<const unsigned char*>(
        backend.host_reduced_forward + (backend.moving_count + 31) / 32);
    std::memcpy(&required, status + sizeof(int), sizeof(required));
    if (required != 0 && required != 1)
      throw std::runtime_error("invalid device trial normal requirement payload");
    result.normals_available = required != 0;
  }
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_key=identical_request;
  backend.identical_ready=identical_eligible;
#ifdef GCVO_GPU_NATIVE_SCORE_ONLY_20261005
  backend.identical_native_score_only=native_score_only;
#endif
#ifdef GCVO_GPU_REQUESTED_FINAL_FOLD_20261004
  backend.identical_summed=summed;
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  backend.identical_totals_only=totals_only;
  backend.query_payload_omitted=totals_only;
#endif
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  backend.coarse_event_was_last=false;
#endif
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  backend.support_capture_failed=false;
#endif
  return result;
#endif
}

#ifdef GCVO_GPU_CERTIFIED_REUSE
void V3PoseSystem::promote_last_neighbors() {
#ifndef GCVO_GPU_DUAL_STREAM
  throw std::logic_error("certified reuse requires bidirectional GPU streams");
#else
  Impl& backend = *impl_;
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_ready=false;
#endif
  if (!backend.last_dual_ready || backend.last_neighbor_stride <= 1)
    throw std::logic_error("no GPU neighbor batch to promote");
#ifdef GCVO_GPU_SKIP_EMPTY_PROMOTION_SYNC
  // Both expanded caches finalized their anchors in the exact evaluation;
  // promote_last_search immediately returns for these two instances. The
  // evaluation already synchronized BOTH packed downloads and checked their
  // traversal status before reporting a system. No new kernel reads the
  // query buffers here, so there is no additional dependency to wait for.
  // Keep the original promotion and waits when either cache uses the older
  // acceptance-only contract, including its initial cache population.
  if (backend.fixed_knn.impl_->expanded_stride > 0 &&
      backend.moving_knn.impl_->expanded_stride > 0) return;
#endif
  backend.fixed_knn.impl_->promote_last_search(
      backend.device_forward_queries, backend.moving_count,
      backend.last_neighbor_stride, backend.forward_stream);
  backend.moving_knn.impl_->promote_last_search(
      backend.device_reverse_queries, backend.fixed_count,
      backend.last_neighbor_stride, backend.reverse_stream);
  // Pose preparation uses the default stream and may overwrite query buffers;
  // the two nonblocking search streams must finish reading them first.
  check(cudaStreamSynchronize(backend.forward_stream),
        "GPU forward neighbor cache sync");
  check(cudaStreamSynchronize(backend.reverse_stream),
        "GPU reverse neighbor cache sync");
#endif
}
#endif

GpuBlockBatch V3PoseSystem::reduce_last_query_system(bool query_moving) {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  if(backend.support_capture_failed)
    throw std::logic_error("failed support-safe request requires original FULL recovery");
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  if (backend.query_payload_omitted)
    throw std::logic_error("solver-only totals did not retain a query payload");
#endif
#ifdef GCVO_GPU_IDENTICAL_SYSTEM_CACHE_20261004
  backend.identical_ready=false;
#endif
  const std::size_t query_count = backend.last_query_count;
  const std::size_t blocks = (query_count + 31) / 32;
  if (backend.timing_enabled)
    check(cudaEventRecord(backend.reduction_start),
          "GPU block reduction timer start");
  v3_reduce_query_system_kernel<<<
      dim3(static_cast<unsigned int>(blocks), 6), dim3(32, 8)>>>(
          backend.device_query_systems, static_cast<int>(query_count),
          backend.device_reduced_systems
#ifdef GCVO_GPU_MASS_BLOCK_REDUCTION
          , query_moving ? backend.device_moving_masses
                         : backend.device_fixed_masses
#endif
          );
  check(cudaGetLastError(), "GPU V3 block reduction launch");
#ifdef GCVO_GPU_ORDERED_FINAL_REDUCTION
  v3_fold_reduced_systems_in_order_kernel<<<1, 64>>>(
      backend.device_reduced_systems, static_cast<int>(blocks));
  check(cudaGetLastError(), "GPU ordered final reduction launch");
  const std::size_t downloaded_blocks = 1;
#else
  const std::size_t downloaded_blocks = blocks;
#endif
  if (backend.timing_enabled) {
    check(cudaEventRecord(backend.reduction_stop),
          "GPU block reduction timer stop");
    check(cudaEventSynchronize(backend.reduction_stop),
          "GPU block reduction timer sync");
    float milliseconds = 0.0f;
    check(cudaEventElapsedTime(&milliseconds, backend.reduction_start,
                               backend.reduction_stop),
          "GPU block reduction elapsed timer");
    backend.timing.reduction_kernel_seconds += milliseconds / 1000.0;
  }
  const auto download_started = std::chrono::steady_clock::now();
  check(cudaMemcpy(backend.reduced_systems.data(),
                   backend.device_reduced_systems,
                   downloaded_blocks * sizeof(GpuBlockSystem), cudaMemcpyDeviceToHost),
        "GPU V3 block-system download");
  if (backend.timing_enabled)
    backend.timing.system_download_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - download_started).count();
  ExactKnnTree::Impl& knn = *(query_moving
      ? backend.fixed_knn.impl_ : backend.moving_knn.impl_);
  int failures = 0;
  check(cudaMemcpy(&failures, knn.failure_count, sizeof(int),
                   cudaMemcpyDeviceToHost), "GPU V3 KNN traversal check");
#ifdef GCVO_GPU_CONFIRMED_ZERO_STATUS_20261004
  knn.failure_zero_confirmed = failures == 0;
#endif
  if (failures != 0)
    throw std::runtime_error("GPU V3 KNN traversal stack overflow");
  return {backend.reduced_systems.data(), downloaded_blocks};
}

const std::vector<GpuQuerySystem>&
V3PoseSystem::download_last_query_systems() {
  Impl& backend = *impl_;
#ifdef GCVO_GPU_SUPPORT_SAFE_RADIUS_20261006
  if(backend.support_capture_failed)
    throw std::logic_error("failed support-safe request cannot expose stale query normals");
#endif
#ifdef GCVO_GPU_COARSE_EVENT_RESPONSE_20261005
  if (backend.coarse_event_was_last)
    throw std::logic_error("coarse event/response is not an ordinary query-normal payload");
#endif
#if defined(GCVO_GPU_TOTALS_ONLY_BODY_20261004) || defined(GCVO_GPU_GROUPED_ONLY_BODY_20261005)
  if (backend.query_payload_omitted)
    throw std::logic_error("solver-only totals did not retain a query payload");
#endif
  if (backend.last_query_count == 0)
    throw std::logic_error("no GPU V3 query systems have been evaluated");
  const auto started = std::chrono::steady_clock::now();
#ifdef GCVO_GPU_COMPACT_QUERY_SYSTEM_20261004
  if (backend.full_forward_needs_expansion) {
    expand_compact_query_systems_20261004<<<(backend.moving_count + 127) / 128, 128>>>(
        backend.device_compact_forward, backend.device_query_systems,
        static_cast<int>(backend.moving_count));
    check(cudaGetLastError(), "GPU compact validation system expansion launch");
    backend.full_forward_needs_expansion = false;
  }
#endif
  check(cudaMemcpy(backend.query_systems.data(), backend.device_query_systems,
                   backend.last_query_count * sizeof(GpuQuerySystem),
                   cudaMemcpyDeviceToHost),
        "GPU V3 validation system download");
  if (backend.timing_enabled)
    backend.timing.system_download_seconds +=
        std::chrono::duration<double>(
            std::chrono::steady_clock::now() - started).count();
  return backend.query_systems;
}

void V3PoseSystem::enable_timing() {
  Impl& backend = *impl_;
  if (backend.timing_enabled) return;
  check(cudaEventCreate(&backend.knn_start), "create GPU KNN start event");
  check(cudaEventCreate(&backend.knn_stop), "create GPU KNN stop event");
  check(cudaEventCreate(&backend.posterior_start),
        "create GPU posterior start event");
  check(cudaEventCreate(&backend.posterior_stop),
        "create GPU posterior stop event");
  check(cudaEventCreate(&backend.reduction_start),
        "create GPU reduction start event");
  check(cudaEventCreate(&backend.reduction_stop),
        "create GPU reduction stop event");
#ifdef GCVO_GPU_DUAL_STREAM
  for (cudaEvent_t& event : backend.forward_timing_events)
    check(cudaEventCreate(&event), "create GPU forward stage timer");
  for (cudaEvent_t& event : backend.reverse_timing_events)
    check(cudaEventCreate(&event), "create GPU reverse stage timer");
#endif
  backend.timing_enabled = true;
}

V3GpuTiming V3PoseSystem::timing() const { return impl_->timing; }

}  // namespace fpn_gpu

#include "detail/unified_fp_ablation_20261019/kernel/query_api.cuh"

extern "C" double fp_internal_common_fraction(){return 0.1;}

extern "C" int fp_returns_internal_joint_energy(){return 0;}

extern "C" int fp_returns_additive_kernel_sum(){return 1;}
