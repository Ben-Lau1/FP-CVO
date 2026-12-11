#pragma once

#include <cuda_runtime.h>
#include <cfloat>
#include <cstdint>
#include <cmath>
#include <algorithm>
#include <functional>
#include <stdexcept>
#include <vector>

// Execution-layout ablation only: every thread retains the same independent
// native query traversal, heap arithmetic, tie policy and output ranks.
#ifndef GCVO_GPU_HEAP_QUERY_THREADS
#define GCVO_GPU_HEAP_QUERY_THREADS 128
#endif
static_assert(GCVO_GPU_HEAP_QUERY_THREADS == 64 || GCVO_GPU_HEAP_QUERY_THREADS == 128,
              "native heap query blocks must preserve a whole-warp 64/128 layout");

namespace fpn_gpu {
#ifdef GCVO_GPU_POSITIVE_HEAP_ORDER_20261004
#include "gpu_positive_heap_order_20261004.cuh"
#endif
#ifdef GCVO_GPU_EQUAL_W_DISTANCE_20261004
#include "gpu_equal_w_distance_20261004.cuh"
#endif

// Frozen V3 can request 64 coarse neighbors in the extent-repair branch;
// the production bridge also fetches K+1 for numerical boundary checks.
constexpr int kMaximumNeighbors = 65;
#if defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA)
// A 32-level traversal stack keeps one warp's scratch below CUDA's 48 KiB
// static shared-memory limit. Deeper trees fail loudly via failure_count.
constexpr int kMaximumStack = 32;
#else
constexpr int kMaximumStack = 64;
#endif
constexpr std::uint32_t kInvalidNode = 0xffffffffu;

// Device mirror of small_gicp's axis-aligned KD-tree node. Leaves preserve
// the CPU tree's point-index range and traversal order exactly.
struct GpuNode {
  std::uint32_t left;
  std::uint32_t right;
  std::uint32_t first;
  std::uint32_t last;
  int axis;
  double threshold;
};

struct GpuBoundingBox {
  double lower[3];
  double upper[3];
#ifdef GCVO_GPU_EARLY_BOX_20261004
  // Host certificate: finite, nonempty and bounded enough to prevent overflow
  // in every native XYZ gap/square/sum for a similarly bounded query.
  std::uint32_t safe_geometry;
#endif
};

#if defined(GCVO_GPU_SUBTREE_RADIUS_ALTERNATIVE_20261004) && !defined(GCVO_GPU_SUBTREE_RADIUS_BOUND_20261004)
#error "alternative seed selection requires the subtree cardinality certificate"
#endif
#ifdef GCVO_GPU_SUBTREE_RADIUS_BOUND_20261004
#if defined(GCVO_GPU_STACKLESS_NATIVE_20261004) || defined(GCVO_GPU_RECOMPUTE_CUT_20261004) || defined(GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004) || defined(GCVO_GPU_TREE_SEEDED_BALL_REFRESH) || !defined(GCVO_GPU_BOX_PRUNE)
#error "subtree radius metadata requires the original native node layout and boxes"
#endif
#include "gpu_subtree_radius_bound_20261004.cuh"
#endif

#ifdef GCVO_GPU_SHALLOW_STACK_20261004
#if defined(GCVO_GPU_STACKLESS_NATIVE_20261004) || defined(GCVO_GPU_RECOMPUTE_CUT_20261004) || defined(GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004) || defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA)
#error "topology-bounded stack requires the plain native traversal"
#endif
#include "gpu_shallow_stack_20261004.cuh"
#endif

#if defined(GCVO_GPU_STACKLESS_NATIVE_20261004) || defined(GCVO_GPU_RECOMPUTE_CUT_20261004) || defined(GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004)
#if (defined(GCVO_GPU_STACKLESS_NATIVE_20261004) + defined(GCVO_GPU_RECOMPUTE_CUT_20261004) + defined(GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004)) > 1
#error "select one native traversal execution"
#endif
#if defined(GCVO_GPU_TREE_SEEDED_BALL_REFRESH) || defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA) || defined(GCVO_GPU_RADIUS_PRUNE) || defined(GCVO_GPU_EXPANDED_SEARCH_WORK_STATS)
#error "stackless parent annotations require the plain ordered native traversal"
#endif
#include "gpu_stackless_parent_20261004.cuh"
#ifdef GCVO_GPU_CERTIFIED_FLOAT_CUT_20261004
#include "gpu_float_cut_order_20261004.cuh"
#endif
#endif

#ifdef GCVO_GPU_FINE_GRID_CERTIFICATE
struct GpuGridCell {
  int x;
  int y;
  int z;
  std::uint32_t first;
  std::uint32_t count;  // Zero denotes an empty hash slot.
};

__host__ __device__ inline std::uint32_t grid_hash(int x, int y, int z) {
  std::uint32_t value = static_cast<std::uint32_t>(x) * 0x9e3779b1u;
  value ^= static_cast<std::uint32_t>(y) * 0x85ebca77u;
  value ^= static_cast<std::uint32_t>(z) * 0xc2b2ae3du;
  value ^= value >> 16;
  value *= 0x7feb352du;
  value ^= value >> 15;
  value *= 0x846ca68bu;
  return value ^ (value >> 16);
}

// A 3x3x3 cell scan is certified exact when the K+1-th distance is strictly
// smaller than the distance to the boundary of the scanned cell cube. On
// failure the regular exact KD-tree kernel handles the query unchanged.
static __global__ void fine_grid_certificate_kernel(
    const GpuGridCell* cells, std::uint32_t table_mask,
    const std::uint32_t* grid_indices, const double4* points,
    const double4* queries, int query_count, int neighbors, double cell_size,
    std::uint32_t* output_indices, double* output_distances,
    std::uint8_t* reuse_mask
#ifdef GCVO_GPU_GRID_STATS
    , int* attempted_count, int* certified_count
#endif
    ) {
  const int query_index = blockIdx.x * blockDim.x + threadIdx.x;
  if (query_index >= query_count || reuse_mask[query_index] || neighbors > 5)
    return;
#ifdef GCVO_GPU_GRID_STATS
  atomicAdd(attempted_count, 1);
#endif
  const double4 query = queries[query_index];
  const int cx = static_cast<int>(floor(query.x / cell_size));
  const int cy = static_cast<int>(floor(query.y / cell_size));
  const int cz = static_cast<int>(floor(query.z / cell_size));
  double best_distances[5] = {DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX, DBL_MAX};
  std::uint32_t best_indices[5] = {
      kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode, kInvalidNode};
  int found = 0;
  bool tie = false;
  for (int ox = -1; ox <= 1; ++ox)
    for (int oy = -1; oy <= 1; ++oy)
      for (int oz = -1; oz <= 1; ++oz) {
        const int x = cx + ox, y = cy + oy, z = cz + oz;
        std::uint32_t slot = grid_hash(x, y, z) & table_mask;
        GpuGridCell cell = cells[slot];
        while (cell.count != 0 &&
               (cell.x != x || cell.y != y || cell.z != z)) {
          slot = (slot + 1) & table_mask;
          cell = cells[slot];
        }
        if (cell.count == 0) continue;
        for (std::uint32_t offset = 0; offset < cell.count; ++offset) {
          const std::uint32_t point_index =
              grid_indices[cell.first + offset];
          const double4 point = points[point_index];
          const double dx = point.x - query.x;
          const double dy = point.y - query.y;
          const double dz = point.z - query.z;
          const double dw = point.w - query.w;
          const double distance = dx * dx + dy * dy + dz * dz + dw * dw;
          if (found == neighbors && distance == best_distances[neighbors - 1])
            tie = true;
          if (distance >= best_distances[neighbors - 1]) continue;
          int location = min(found, neighbors - 1);
          while (location > 0 && distance < best_distances[location - 1]) {
            best_distances[location] = best_distances[location - 1];
            best_indices[location] = best_indices[location - 1];
            --location;
          }
          best_distances[location] = distance;
          best_indices[location] = point_index;
          found = min(found + 1, neighbors);
        }
      }
  if (found < neighbors || tie) return;
  for (int rank = 1; rank < neighbors; ++rank)
    if (best_distances[rank] == best_distances[rank - 1]) return;
  const double bx = fmin(query.x - (cx - 1) * cell_size,
                         (cx + 2) * cell_size - query.x);
  const double by = fmin(query.y - (cy - 1) * cell_size,
                         (cy + 2) * cell_size - query.y);
  const double bz = fmin(query.z - (cz - 1) * cell_size,
                         (cz + 2) * cell_size - query.z);
  const double margin = fmin(bx, fmin(by, bz));
  if (!(best_distances[neighbors - 1] < margin * margin)) return;
  const int base = query_index * neighbors;
  for (int rank = 0; rank < neighbors; ++rank) {
    output_indices[base + rank] = best_indices[rank];
    output_distances[base + rank] = best_distances[rank];
  }
  reuse_mask[query_index] = 1;
#ifdef GCVO_GPU_GRID_STATS
  atomicAdd(certified_count, 1);
#endif
}
#endif

inline std::vector<GpuBoundingBox> build_tree_boxes(
    const std::vector<GpuNode>& nodes,
    const std::vector<std::uint32_t>& point_indices,
    const std::vector<double4>& points) {
  if (nodes.empty()) return {};
  std::vector<GpuBoundingBox> boxes(nodes.size());
  std::function<GpuBoundingBox(std::uint32_t)> visit =
      [&](std::uint32_t index) -> GpuBoundingBox {
    const GpuNode& node = nodes.at(index);
    GpuBoundingBox box{{DBL_MAX, DBL_MAX, DBL_MAX},
                       {-DBL_MAX, -DBL_MAX, -DBL_MAX}};
#ifdef GCVO_GPU_EARLY_BOX_20261004
    box.safe_geometry = 1;
#endif
    if (node.left == kInvalidNode) {
#ifdef GCVO_GPU_EARLY_BOX_20261004
      box.safe_geometry = node.first < node.last;
#endif
      for (std::uint32_t position = node.first; position < node.last;
           ++position) {
        const double4& point = points.at(point_indices.at(position));
        const double coordinates[3] = {point.x, point.y, point.z};
        for (int axis = 0; axis < 3; ++axis) {
#ifdef GCVO_GPU_EARLY_BOX_20261004
          box.safe_geometry &= std::isfinite(coordinates[axis]) &&
              std::abs(coordinates[axis]) <= 1e100;
#endif
          box.lower[axis] = std::min(box.lower[axis], coordinates[axis]);
          box.upper[axis] = std::max(box.upper[axis], coordinates[axis]);
        }
      }
    } else {
      const GpuBoundingBox left = visit(node.left);
      const GpuBoundingBox right = visit(node.right);
#ifdef GCVO_GPU_EARLY_BOX_20261004
      box.safe_geometry = left.safe_geometry && right.safe_geometry;
#endif
      for (int axis = 0; axis < 3; ++axis) {
        box.lower[axis] = std::min(left.lower[axis], right.lower[axis]);
        box.upper[axis] = std::max(left.upper[axis], right.upper[axis]);
      }
    }
    boxes[index] = box;
    return box;
  };
  visit(0);
  return boxes;
}

__device__ inline double squared_box_lower_bound(
    const double4& query, const GpuBoundingBox& box) {
  const double coordinate[3] = {query.x, query.y, query.z};
  double bound = 0.0;
  for (int axis = 0; axis < 3; ++axis) {
    const double difference = coordinate[axis] < box.lower[axis]
        ? box.lower[axis] - coordinate[axis]
        : (coordinate[axis] > box.upper[axis]
            ? coordinate[axis] - box.upper[axis] : 0.0);
    bound += difference * difference;
  }
  return bound;
}

template <int Capacity>
static __global__ void exact_knn_kernel(
    const GpuNode* nodes, const GpuBoundingBox* boxes,
    const std::uint32_t* point_indices,
    const double4* points, const double4* queries, int query_count,
    int neighbors, double maximum_squared,
    std::uint32_t* output_indices, double* output_distances,
    int* failure_count
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
    , const std::uint32_t* query_order
#endif
    ) {
  const int thread_query = blockIdx.x * blockDim.x + threadIdx.x;
  if (thread_query >= query_count) return;
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
  const int query_index = query_order ? query_order[thread_query] : thread_query;
#else
  const int query_index = thread_query;
#endif
  if (neighbors > Capacity) {
    atomicAdd(failure_count, 1);
    return;
  }
  const double4 query = queries[query_index];
  double distances[Capacity];
  std::uint32_t indices[Capacity];
  for (int slot = 0; slot < neighbors; ++slot) {
    distances[slot] = DBL_MAX;
    indices[slot] = kInvalidNode;
  }
  int found = 0;
  std::uint32_t stack_nodes[kMaximumStack];
  double stack_cuts[kMaximumStack];
  int stack_size = 0;
  std::uint32_t current = 0;

  for (;;) {
    const GpuNode node = nodes[current];
    if (node.left == kInvalidNode) {
      for (std::uint32_t position = node.first; position < node.last;
           ++position) {
        const std::uint32_t point_index = point_indices[position];
        const double4 point = points[point_index];
        const double dx = point.x - query.x;
        const double dy = point.y - query.y;
        const double dz = point.z - query.z;
        const double dw = point.w - query.w;
        const double distance = dx * dx + dy * dy + dz * dz + dw * dw;
#ifdef GCVO_GPU_RADIUS_PRUNE
        if (distance > maximum_squared) continue;
#endif
        if (distance >= distances[neighbors - 1]) continue;
        int location = min(found, neighbors - 1);
        while (location > 0 && distance < distances[location - 1]) {
          indices[location] = indices[location - 1];
          distances[location] = distances[location - 1];
          --location;
        }
        indices[location] = point_index;
        distances[location] = distance;
        found = min(found + 1, neighbors);
      }
      bool next_found = false;
      while (stack_size > 0) {
        --stack_size;
        if (distances[neighbors - 1] > stack_cuts[stack_size]) {
#ifdef GCVO_GPU_BOX_PRUNE
          if (distances[neighbors - 1] <= squared_box_lower_bound(
                  query, boxes[stack_nodes[stack_size]])) continue;
#endif
          current = stack_nodes[stack_size];
          next_found = true;
          break;
        }
      }
      if (!next_found) break;
    } else {
      const double coordinate = node.axis == 0 ? query.x :
          (node.axis == 1 ? query.y : query.z);
      const double difference = coordinate - node.threshold;
      const std::uint32_t near_child = difference < 0.0 ? node.left : node.right;
      const std::uint32_t far_child = difference < 0.0 ? node.right : node.left;
      if (stack_size == kMaximumStack) {
        atomicAdd(failure_count, 1);
        return;
      }
      stack_nodes[stack_size] = far_child;
      stack_cuts[stack_size] = difference * difference;
      ++stack_size;
      current = near_child;
    }
  }
  const int base = query_index * neighbors;
  for (int slot = 0; slot < neighbors; ++slot) {
    output_indices[base + slot] = indices[slot];
    output_distances[base + slot] = distances[slot];
  }
}

__device__ inline bool worse_heap_entry(
    double left_distance, std::uint32_t left_arrival,
    double right_distance, std::uint32_t right_arrival) {
#ifdef GCVO_GPU_POSITIVE_HEAP_ORDER_20261004
  return positive_heap_order_20261004::worse(
      left_distance, left_arrival, right_distance, right_arrival);
#else
  return left_distance > right_distance ||
      (left_distance == right_distance && left_arrival > right_arrival);
#endif
}

#ifdef GCVO_GPU_SHARED_KNN
template <int Capacity>
struct SharedKnnScratch {
  double heap_distances[Capacity];
  std::uint32_t heap_indices[Capacity];
  std::uint32_t heap_arrivals[Capacity];
  std::uint32_t stack_nodes[kMaximumStack];
  double stack_cuts[kMaximumStack];
};
#endif

#ifdef GCVO_GPU_SHARED_KNN_SOA
template <typename T>
struct SharedLaneArray {
  T* data;
  unsigned int lane;
  __device__ T& operator[](int slot) { return data[slot * 32 + lane]; }
};

template <int Capacity>
struct SharedKnnScratchSoA {
  double heap_distances[Capacity][32];
  std::uint32_t heap_indices[Capacity][32];
  std::uint32_t heap_arrivals[Capacity][32];
  std::uint32_t stack_nodes[kMaximumStack][32];
  double stack_cuts[kMaximumStack][32];
};
#endif

#ifdef GCVO_GPU_HEAP_HOLE
constexpr bool kUseHeapHole = true;
#else
constexpr bool kUseHeapHole = false;
#endif

#ifdef GCVO_GPU_WARM_HEAP_REFRESH
#ifdef GCVO_GPU_WARM_HEAP_SEED_BITMAP
#include "gpu_warm_heap_refresh_bitmap.cuh"
namespace warm_heap_refresh = warm_heap_refresh_bitmap;
#elif defined(GCVO_GPU_WARM_HEAP_DEFERRED_TIES)
#include "gpu_warm_heap_refresh_deferred_ties.cuh"
namespace warm_heap_refresh = warm_heap_refresh_deferred_ties;
#elif defined(GCVO_GPU_WARM_HEAP_DISTANCE_INDEX)
#include "gpu_warm_heap_refresh_hashed.cuh"
namespace warm_heap_refresh = warm_heap_refresh_hashed;
#elif defined(GCVO_GPU_WARM_HEAP_ROLLED_LOOPS)
#include "gpu_warm_heap_refresh_rolled.cuh"
namespace warm_heap_refresh = warm_heap_refresh_rolled;
#else
#include "gpu_warm_heap_refresh.cuh"
#endif
#endif

template <int Capacity, bool UseHeapHole = kUseHeapHole,
          bool UseCachedRadiusBound = false, bool UseWarmHeap = false>
static __global__ void exact_knn_heap_kernel(
    const GpuNode* nodes, const GpuBoundingBox* boxes,
    const std::uint32_t* point_indices,
    const double4* points, const double4* queries, int query_count,
    int neighbors, double maximum_squared,
    std::uint32_t* output_indices, double* output_distances,
    int* failure_count
#ifdef GCVO_GPU_CERTIFIED_REUSE
    , const std::uint8_t* reuse_mask
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
    , const double* seed_upper_squared
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
    , const std::uint32_t* query_order
#endif
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
    , const std::uint32_t* compact_query_indices = nullptr,
      const unsigned int* compact_query_count = nullptr
#endif
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
    , const double* cached_radius_bounds = nullptr
#endif
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
    , unsigned long long* work_counts = nullptr
#endif
#ifdef GCVO_GPU_WARM_HEAP_REFRESH
    , int warm_seed_point_count = 0, bool warm_seed_ready = false
#endif
    ) {
  const int thread_query = blockIdx.x * blockDim.x + threadIdx.x;
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
  if (compact_query_count && thread_query >= *compact_query_count) return;
#endif
  if (thread_query >= query_count) return;
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
  const int query_index = query_order ? query_order[thread_query] : thread_query;
#else
  const int query_index =
#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
      compact_query_indices ? static_cast<int>(compact_query_indices[thread_query]) :
#endif
      thread_query;
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
  if constexpr (Capacity == 129) {
    // Diagnostic launch packing, not hardware utilization.
    const unsigned int live = __ballot_sync(__activemask(),
        !(reuse_mask && reuse_mask[query_index]));
    if (work_counts && live && (threadIdx.x & 31) == __ffs(live) - 1)
      atomicAdd(work_counts + 14, 1ULL);
  }
#endif
  // The certification pass has already written the exact new top-K for this
  // query. Other queries still traverse the original KD tree unchanged.
  if (reuse_mask && reuse_mask[query_index]) return;
#endif
  if (neighbors > Capacity) {
    atomicAdd(failure_count, 1);
    return;
  }
  const double4 query = queries[query_index];
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
  double cached_radius_bound = DBL_MAX;
  if constexpr (UseCachedRadiusBound) {
    if (cached_radius_bounds)
      cached_radius_bound = cached_radius_bounds[query_index];
  }
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
  const double seeded_upper_squared = seed_upper_squared
      ? seed_upper_squared[query_index * neighbors + neighbors - 1]
      : DBL_MAX;
#endif
#ifdef GCVO_GPU_SHARED_KNN_SOA
  // Slot-major layout: lanes accessing the same heap/stack slot land in
  // adjacent banks rather than striding by one whole query scratch buffer.
  __shared__ SharedKnnScratchSoA<Capacity> block_scratch;
  SharedLaneArray<double> heap_distances{
      &block_scratch.heap_distances[0][0], threadIdx.x};
  SharedLaneArray<std::uint32_t> heap_indices{
      &block_scratch.heap_indices[0][0], threadIdx.x};
  SharedLaneArray<std::uint32_t> heap_arrivals{
      &block_scratch.heap_arrivals[0][0], threadIdx.x};
  SharedLaneArray<std::uint32_t> stack_nodes{
      &block_scratch.stack_nodes[0][0], threadIdx.x};
  SharedLaneArray<double> stack_cuts{
      &block_scratch.stack_cuts[0][0], threadIdx.x};
#elif defined(GCVO_GPU_SHARED_KNN)
  // The original per-thread variable-indexed arrays spill to global local
  // memory (1.8 KB/thread at K=65). One warp owns one shared-memory tile.
  __shared__ SharedKnnScratch<Capacity> block_scratch[32];
  auto& scratch = block_scratch[threadIdx.x];
  double (&heap_distances)[Capacity] = scratch.heap_distances;
  std::uint32_t (&heap_indices)[Capacity] = scratch.heap_indices;
  std::uint32_t (&heap_arrivals)[Capacity] = scratch.heap_arrivals;
  std::uint32_t (&stack_nodes)[kMaximumStack] = scratch.stack_nodes;
  double (&stack_cuts)[kMaximumStack] = scratch.stack_cuts;
#else
  double heap_distances[Capacity];
  std::uint32_t heap_indices[Capacity];
  std::uint32_t heap_arrivals[Capacity];
  std::uint32_t stack_nodes[kMaximumStack];
  double stack_cuts[kMaximumStack];
#endif
#ifdef GCVO_GPU_WARM_HEAP_REFRESH
  if constexpr (UseWarmHeap && Capacity == 129) {
    if (warm_seed_ready && warm_heap_refresh::try_query(
            nodes, boxes, point_indices, points, warm_seed_point_count,
            query, neighbors, output_indices + query_index * neighbors,
            output_distances + query_index * neighbors, heap_distances,
            heap_indices, stack_nodes, stack_cuts)) return;
  }
#endif
  int found = 0;
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
  // Diagnostic only: never enable this macro in a latency binary.
  unsigned int work[14]{};
#define GCVO_KNN_COUNT(I) do { if constexpr (Capacity == 129) { \
    if (work_counts) ++work[I]; } } while (0)
#else
#define GCVO_KNN_COUNT(I) do {} while (0)
#endif
  GCVO_KNN_COUNT(0);
  std::uint32_t arrival = 0;
  int stack_size = 0;
  std::uint32_t current = 0;

  for (;;) {
    GCVO_KNN_COUNT(1);
    const GpuNode node = nodes[current];
    if (node.left == kInvalidNode) {
      for (std::uint32_t position = node.first; position < node.last;
           ++position) {
        const std::uint32_t point_index = point_indices[position];
        const double4 point = points[point_index];
        const double dx = point.x - query.x;
        const double dy = point.y - query.y;
        const double dz = point.z - query.z;
        const double dw = point.w - query.w;
        const double distance = dx * dx + dy * dy + dz * dz + dw * dw;
        GCVO_KNN_COUNT(2);
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
        if constexpr (UseCachedRadiusBound) {
          if (cached_radius_bound < DBL_MAX && distance > cached_radius_bound) {
            GCVO_KNN_COUNT(7);
            continue;
          }
        }
#endif
#ifdef GCVO_GPU_RADIUS_PRUNE
        if (distance > maximum_squared) continue;
#endif
        const std::uint32_t candidate_arrival = arrival++;
        if (found == neighbors && distance >= heap_distances[0]) continue;
        if constexpr (UseHeapHole) {
        // Keep the moving entry in registers and shift only its ancestors /
        // children. The comparator, arrival tie-break, resulting heap, KD
        // traversal and final rank order are identical to the swap version.
        int location;
        if (found < neighbors) {
          GCVO_KNN_COUNT(3);
          location = found++;
          while (location > 0) {
            const int parent = (location - 1) / 2;
            if (!worse_heap_entry(distance, candidate_arrival,
                                  heap_distances[parent],
                                  heap_arrivals[parent])) break;
            heap_distances[location] = heap_distances[parent];
            heap_indices[location] = heap_indices[parent];
            heap_arrivals[location] = heap_arrivals[parent];
            GCVO_KNN_COUNT(5);
            location = parent;
          }
        } else {
          GCVO_KNN_COUNT(4);
          location = 0;
          for (;;) {
            const int left = location * 2 + 1;
            if (left >= found) break;
            const int right = left + 1;
            int child = left;
            if (right < found &&
                worse_heap_entry(heap_distances[right], heap_arrivals[right],
                                 heap_distances[left], heap_arrivals[left]))
              child = right;
            if (!worse_heap_entry(heap_distances[child], heap_arrivals[child],
                                  distance, candidate_arrival)) break;
            heap_distances[location] = heap_distances[child];
            heap_indices[location] = heap_indices[child];
            heap_arrivals[location] = heap_arrivals[child];
            GCVO_KNN_COUNT(5);
            location = child;
          }
        }
        heap_distances[location] = distance;
        heap_indices[location] = point_index;
        heap_arrivals[location] = candidate_arrival;
        } else {
        if (found < neighbors) {
          GCVO_KNN_COUNT(3);
          int location = found++;
          heap_distances[location] = distance;
          heap_indices[location] = point_index;
          heap_arrivals[location] = candidate_arrival;
          while (location > 0) {
            const int parent = (location - 1) / 2;
            if (!worse_heap_entry(heap_distances[location],
                                  heap_arrivals[location],
                                  heap_distances[parent],
                                  heap_arrivals[parent])) break;
            const double previous_distance = heap_distances[parent];
            const std::uint32_t previous_index = heap_indices[parent];
            const std::uint32_t previous_arrival = heap_arrivals[parent];
            heap_distances[parent] = heap_distances[location];
            heap_indices[parent] = heap_indices[location];
            heap_arrivals[parent] = heap_arrivals[location];
            heap_distances[location] = previous_distance;
            heap_indices[location] = previous_index;
            heap_arrivals[location] = previous_arrival;
            GCVO_KNN_COUNT(5);
            location = parent;
          }
        } else {
          GCVO_KNN_COUNT(4);
          heap_distances[0] = distance;
          heap_indices[0] = point_index;
          heap_arrivals[0] = candidate_arrival;
          int location = 0;
          for (;;) {
            const int left = location * 2 + 1;
            if (left >= found) break;
            const int right = left + 1;
            int child = left;
            if (right < found &&
                worse_heap_entry(heap_distances[right], heap_arrivals[right],
                                 heap_distances[left], heap_arrivals[left]))
              child = right;
            if (!worse_heap_entry(heap_distances[child],
                                  heap_arrivals[child],
                                  heap_distances[location],
                                  heap_arrivals[location])) break;
            const double previous_distance = heap_distances[location];
            const std::uint32_t previous_index = heap_indices[location];
            const std::uint32_t previous_arrival = heap_arrivals[location];
            heap_distances[location] = heap_distances[child];
            heap_indices[location] = heap_indices[child];
            heap_arrivals[location] = heap_arrivals[child];
            heap_distances[child] = previous_distance;
            heap_indices[child] = previous_index;
            heap_arrivals[child] = previous_arrival;
            GCVO_KNN_COUNT(5);
            location = child;
          }
        }
        }
      }
      bool next_found = false;
      while (stack_size > 0) {
        GCVO_KNN_COUNT(8);
        --stack_size;
#ifdef GCVO_GPU_RADIUS_PRUNE
        const double upper = found < neighbors
            ? maximum_squared
            : fmin(maximum_squared, heap_distances[0]);
        if (stack_cuts[stack_size] > upper) continue;
#ifdef GCVO_GPU_BOX_PRUNE
        if (squared_box_lower_bound(query, boxes[stack_nodes[stack_size]]) >
            upper) continue;
#endif
        current = stack_nodes[stack_size];
        next_found = true;
        break;
#else
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
        if constexpr (UseCachedRadiusBound) {
          const double upper = found < neighbors ? cached_radius_bound
              : fmin(cached_radius_bound, heap_distances[0]);
          if ((found < neighbors && cached_radius_bound == DBL_MAX) ||
              upper > stack_cuts[stack_size]) {
#ifdef GCVO_GPU_BOX_PRUNE
            if ((found == neighbors || cached_radius_bound < DBL_MAX) &&
                upper <= squared_box_lower_bound(
                    query, boxes[stack_nodes[stack_size]])) {
              GCVO_KNN_COUNT(10);
              continue;
            }
#endif
            current = stack_nodes[stack_size];
            next_found = true;
            break;
          } else {
            GCVO_KNN_COUNT(9);
          }
        } else {
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
        const double search_upper_squared = found < neighbors
            ? seeded_upper_squared : heap_distances[0];
        if (search_upper_squared > stack_cuts[stack_size]) {
#else
        if (found < neighbors ||
            heap_distances[0] > stack_cuts[stack_size]) {
#endif
#ifdef GCVO_GPU_BOX_PRUNE
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
          if (search_upper_squared <= squared_box_lower_bound(
                  query, boxes[stack_nodes[stack_size]])) {
            GCVO_KNN_COUNT(10);
            continue;
          }
#else
          if (found == neighbors &&
              heap_distances[0] <= squared_box_lower_bound(
                  query, boxes[stack_nodes[stack_size]])) {
            GCVO_KNN_COUNT(10);
            continue;
          }
#endif
#endif
          current = stack_nodes[stack_size];
          next_found = true;
          break;
        } else {
          GCVO_KNN_COUNT(9);
        }
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
        }
#endif
#endif
      }
      if (!next_found) break;
    } else {
      const double coordinate = node.axis == 0 ? query.x :
          (node.axis == 1 ? query.y : query.z);
      const double difference = coordinate - node.threshold;
      const std::uint32_t near_child = difference < 0.0 ? node.left : node.right;
      const std::uint32_t far_child = difference < 0.0 ? node.right : node.left;
      if (stack_size == kMaximumStack) {
        atomicAdd(failure_count, 1);
        return;
      }
      stack_nodes[stack_size] = far_child;
      stack_cuts[stack_size] = difference * difference;
      ++stack_size;
      current = near_child;
    }
  }

  const int base = query_index * neighbors;
  const int valid = found;
  while (found > 0) {
    output_indices[base + found - 1] = heap_indices[0];
    output_distances[base + found - 1] = heap_distances[0];
    --found;
    if (found == 0) break;
    if constexpr (UseHeapHole) {
    const double tail_distance = heap_distances[found];
    const std::uint32_t tail_index = heap_indices[found];
    const std::uint32_t tail_arrival = heap_arrivals[found];
    int location = 0;
    for (;;) {
      const int left = location * 2 + 1;
      if (left >= found) break;
      const int right = left + 1;
      int child = left;
      if (right < found &&
          worse_heap_entry(heap_distances[right], heap_arrivals[right],
                           heap_distances[left], heap_arrivals[left]))
        child = right;
      if (!worse_heap_entry(heap_distances[child], heap_arrivals[child],
                            tail_distance, tail_arrival)) break;
      heap_distances[location] = heap_distances[child];
      heap_indices[location] = heap_indices[child];
      heap_arrivals[location] = heap_arrivals[child];
      GCVO_KNN_COUNT(6);
      location = child;
    }
    heap_distances[location] = tail_distance;
    heap_indices[location] = tail_index;
    heap_arrivals[location] = tail_arrival;
    } else {
    heap_distances[0] = heap_distances[found];
    heap_indices[0] = heap_indices[found];
    heap_arrivals[0] = heap_arrivals[found];
    int location = 0;
    for (;;) {
      const int left = location * 2 + 1;
      if (left >= found) break;
      const int right = left + 1;
      int child = left;
      if (right < found &&
          worse_heap_entry(heap_distances[right], heap_arrivals[right],
                           heap_distances[left], heap_arrivals[left]))
        child = right;
      if (!worse_heap_entry(heap_distances[child], heap_arrivals[child],
                            heap_distances[location],
                            heap_arrivals[location])) break;
      const double previous_distance = heap_distances[location];
      const std::uint32_t previous_index = heap_indices[location];
      const std::uint32_t previous_arrival = heap_arrivals[location];
      heap_distances[location] = heap_distances[child];
      heap_indices[location] = heap_indices[child];
      heap_arrivals[location] = heap_arrivals[child];
      heap_distances[child] = previous_distance;
      heap_indices[child] = previous_index;
      heap_arrivals[child] = previous_arrival;
      GCVO_KNN_COUNT(6);
      location = child;
    }
    }
  }
#ifdef GCVO_GPU_EXPANDED_SEARCH_WORK_STATS
  if constexpr (Capacity == 129) {
    if (work_counts) {
#pragma unroll
      for (int i = 0; i < 11; ++i)
        atomicAdd(work_counts + i, static_cast<unsigned long long>(work[i]));
      atomicMax(work_counts + 11, static_cast<unsigned long long>(work[2]));
      atomicMax(work_counts + 12, static_cast<unsigned long long>(work[5]));
      atomicMax(work_counts + 13, static_cast<unsigned long long>(work[6]));
    }
  }
#endif
#undef GCVO_KNN_COUNT
  for (int slot = valid; slot < neighbors; ++slot) {
    output_indices[base + slot] = kInvalidNode;
    output_distances[base + slot] = DBL_MAX;
  }
}

#ifdef GCVO_GPU_WARP_KNN
#ifndef GCVO_GPU_WARP_QUERIES_PER_BLOCK
#define GCVO_GPU_WARP_QUERIES_PER_BLOCK 1
#endif
static_assert(GCVO_GPU_WARP_QUERIES_PER_BLOCK >= 1 &&
              GCVO_GPU_WARP_QUERIES_PER_BLOCK <= 8);

template <int Capacity>
__device__ inline void warp_heap_insert(
    double distance, std::uint32_t point_index, int neighbors,
    int& found, std::uint32_t& arrival,
    double (&heap_distances)[Capacity],
    std::uint32_t (&heap_indices)[Capacity],
    std::uint32_t (&heap_arrivals)[Capacity]) {
  const std::uint32_t candidate_arrival = arrival++;
  if (found == neighbors && distance >= heap_distances[0]) return;
  if (found < neighbors) {
    int location = found++;
    heap_distances[location] = distance;
    heap_indices[location] = point_index;
    heap_arrivals[location] = candidate_arrival;
    while (location > 0) {
      const int parent = (location - 1) / 2;
      if (!worse_heap_entry(heap_distances[location],
                            heap_arrivals[location],
                            heap_distances[parent],
                            heap_arrivals[parent])) break;
      const double previous_distance = heap_distances[parent];
      const std::uint32_t previous_index = heap_indices[parent];
      const std::uint32_t previous_arrival = heap_arrivals[parent];
      heap_distances[parent] = heap_distances[location];
      heap_indices[parent] = heap_indices[location];
      heap_arrivals[parent] = heap_arrivals[location];
      heap_distances[location] = previous_distance;
      heap_indices[location] = previous_index;
      heap_arrivals[location] = previous_arrival;
      location = parent;
    }
  } else {
    heap_distances[0] = distance;
    heap_indices[0] = point_index;
    heap_arrivals[0] = candidate_arrival;
    int location = 0;
    for (;;) {
      const int left = location * 2 + 1;
      if (left >= found) break;
      const int right = left + 1;
      int child = left;
      if (right < found &&
          worse_heap_entry(heap_distances[right], heap_arrivals[right],
                           heap_distances[left], heap_arrivals[left]))
        child = right;
      if (!worse_heap_entry(heap_distances[child], heap_arrivals[child],
                            heap_distances[location],
                            heap_arrivals[location])) break;
      const double previous_distance = heap_distances[location];
      const std::uint32_t previous_index = heap_indices[location];
      const std::uint32_t previous_arrival = heap_arrivals[location];
      heap_distances[location] = heap_distances[child];
      heap_indices[location] = heap_indices[child];
      heap_arrivals[location] = heap_arrivals[child];
      heap_distances[child] = previous_distance;
      heap_indices[child] = previous_index;
      heap_arrivals[child] = previous_arrival;
      location = child;
    }
  }
}

template <int Capacity>
static __global__ void exact_knn_warp_kernel(
    const GpuNode* nodes, const GpuBoundingBox* boxes,
    const std::uint32_t* point_indices,
    const double4* points, const double4* queries, int query_count,
    int neighbors, double maximum_squared,
    std::uint32_t* output_indices, double* output_distances,
    int* failure_count
#ifdef GCVO_GPU_CERTIFIED_REUSE
    , const std::uint8_t* reuse_mask
#endif
    ) {
  const int warp = threadIdx.x / 32;
  const int query_index = blockIdx.x * GCVO_GPU_WARP_QUERIES_PER_BLOCK + warp;
  const int lane = threadIdx.x % 32;
  if (query_index >= query_count || neighbors > Capacity) {
    if (lane == 0 && neighbors > Capacity) atomicAdd(failure_count, 1);
    return;
  }
#ifdef GCVO_GPU_CERTIFIED_REUSE
  // The certificate pass has already written the exact updated top-K.
  // All lanes in this warp skip together; no divergent shuffle is possible.
  if (reuse_mask && reuse_mask[query_index]) return;
#endif
  constexpr unsigned int mask = 0xffffffffu;
  const double4 query = queries[query_index];
#ifdef GCVO_GPU_WARP_SHARED_KNN
  __shared__ double shared_heap_distances[GCVO_GPU_WARP_QUERIES_PER_BLOCK][Capacity];
  __shared__ std::uint32_t shared_heap_indices[GCVO_GPU_WARP_QUERIES_PER_BLOCK][Capacity];
  __shared__ std::uint32_t shared_heap_arrivals[GCVO_GPU_WARP_QUERIES_PER_BLOCK][Capacity];
  __shared__ std::uint32_t shared_stack_nodes[GCVO_GPU_WARP_QUERIES_PER_BLOCK][kMaximumStack];
  __shared__ double shared_stack_cuts[GCVO_GPU_WARP_QUERIES_PER_BLOCK][kMaximumStack];
  auto& heap_distances = shared_heap_distances[warp];
  auto& heap_indices = shared_heap_indices[warp];
  auto& heap_arrivals = shared_heap_arrivals[warp];
  auto& stack_nodes = shared_stack_nodes[warp];
  auto& stack_cuts = shared_stack_cuts[warp];
#else
  double heap_distances[Capacity];
  std::uint32_t heap_indices[Capacity];
  std::uint32_t heap_arrivals[Capacity];
  std::uint32_t stack_nodes[kMaximumStack];
  double stack_cuts[kMaximumStack];
#endif
  int found = 0;
  std::uint32_t arrival = 0;
  int stack_size = 0;
  std::uint32_t current = 0;
  for (;;) {
    current = __shfl_sync(mask, current, 0);
    const GpuNode node = nodes[current];
    if (node.left == kInvalidNode) {
      for (std::uint32_t start = node.first; start < node.last; start += 32) {
        const std::uint32_t position = start + lane;
        std::uint32_t point_index = kInvalidNode;
        double distance = DBL_MAX;
        if (position < node.last) {
          point_index = point_indices[position];
          const double4 point = points[point_index];
          const double dx = point.x - query.x;
          const double dy = point.y - query.y;
          const double dz = point.z - query.z;
          const double dw = point.w - query.w;
          distance = dx * dx + dy * dy + dz * dz + dw * dw;
        }
        for (std::uint32_t slot = 0; slot < 32 && start + slot < node.last;
             ++slot) {
          const std::uint32_t serial_index =
              __shfl_sync(mask, point_index, slot);
          const double serial_distance = __shfl_sync(mask, distance, slot);
          if (lane == 0)
            warp_heap_insert(serial_distance, serial_index, neighbors,
                             found, arrival, heap_distances, heap_indices,
                             heap_arrivals);
        }
      }
      int next_found = 0;
      if (lane == 0) {
        while (stack_size > 0) {
          --stack_size;
          if (found < neighbors ||
              heap_distances[0] > stack_cuts[stack_size]) {
#ifdef GCVO_GPU_BOX_PRUNE
            if (found == neighbors &&
                heap_distances[0] <= squared_box_lower_bound(
                    query, boxes[stack_nodes[stack_size]])) continue;
#endif
            current = stack_nodes[stack_size];
            next_found = 1;
            break;
          }
        }
      }
      if (!__shfl_sync(mask, next_found, 0)) break;
    } else {
      int overflow = 0;
      if (lane == 0) {
        const double coordinate = node.axis == 0 ? query.x :
            (node.axis == 1 ? query.y : query.z);
        const double difference = coordinate - node.threshold;
        const std::uint32_t near_child = difference < 0.0
            ? node.left : node.right;
        const std::uint32_t far_child = difference < 0.0
            ? node.right : node.left;
        if (stack_size == kMaximumStack) {
          atomicAdd(failure_count, 1);
          overflow = 1;
        } else {
          stack_nodes[stack_size] = far_child;
          stack_cuts[stack_size] = difference * difference;
          ++stack_size;
          current = near_child;
        }
      }
      if (__shfl_sync(mask, overflow, 0)) return;
    }
  }
  if (lane != 0) return;
  const int base = query_index * neighbors;
  const int valid = found;
  while (found > 0) {
    output_indices[base + found - 1] = heap_indices[0];
    output_distances[base + found - 1] = heap_distances[0];
    --found;
    if (found == 0) break;
    heap_distances[0] = heap_distances[found];
    heap_indices[0] = heap_indices[found];
    heap_arrivals[0] = heap_arrivals[found];
    int location = 0;
    for (;;) {
      const int left = location * 2 + 1;
      if (left >= found) break;
      const int right = left + 1;
      int child = left;
      if (right < found &&
          worse_heap_entry(heap_distances[right], heap_arrivals[right],
                           heap_distances[left], heap_arrivals[left]))
        child = right;
      if (!worse_heap_entry(heap_distances[child], heap_arrivals[child],
                            heap_distances[location],
                            heap_arrivals[location])) break;
      const double previous_distance = heap_distances[location];
      const std::uint32_t previous_index = heap_indices[location];
      const std::uint32_t previous_arrival = heap_arrivals[location];
      heap_distances[location] = heap_distances[child];
      heap_indices[location] = heap_indices[child];
      heap_arrivals[location] = heap_arrivals[child];
      heap_distances[child] = previous_distance;
      heap_indices[child] = previous_index;
      heap_arrivals[child] = previous_arrival;
      location = child;
    }
  }
  for (int slot = valid; slot < neighbors; ++slot) {
    output_indices[base + slot] = kInvalidNode;
    output_distances[base + slot] = DBL_MAX;
  }
}
#endif

template <bool NativeSwapReference = false>
inline void launch_exact_knn_kernel(
    const GpuNode* nodes, const GpuBoundingBox* boxes,
    const std::uint32_t* point_indices,
    const double4* points, const double4* queries, int query_count,
    int neighbors, std::uint32_t* output_indices,
    double* output_distances, int* failure_count,
#ifdef GCVO_GPU_CERTIFIED_REUSE
    const std::uint8_t* reuse_mask,
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
    const double* seed_upper_squared,
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
    const std::uint32_t* query_order,
#endif
    cudaStream_t stream = nullptr,
    double maximum_squared = DBL_MAX) {
#if defined(GCVO_GPU_SHARED_KNN) || defined(GCVO_GPU_SHARED_KNN_SOA)
  constexpr int block_size = 32;
#else
  // Validation's native reference keeps its original 128-thread launch.
  constexpr int block_size = NativeSwapReference ? 128 : GCVO_GPU_HEAP_QUERY_THREADS;
#endif
  const int grid = (query_count + block_size - 1) / block_size;
#ifdef GCVO_GPU_WARP_KNN
  (void)grid;
#endif
#ifdef GCVO_GPU_SORT_SMALL_K
  // At K<=5, an ordered insertion list avoids heap maintenance and the
  // final heap drain while retaining the original strict-< tie ordering.
  if (neighbors <= 5) {
    exact_knn_kernel<5><<<grid, block_size, 0, stream>>>(
        nodes, boxes, point_indices, points, queries, query_count, neighbors,
        maximum_squared, output_indices, output_distances, failure_count
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
        , query_order
#endif
        );
    return;
  }
#endif
#ifdef GCVO_GPU_QUERY_SPATIAL_ORDER
#define GCVO_QUERY_ORDER_ARGUMENT , query_order
#else
#define GCVO_QUERY_ORDER_ARGUMENT
#endif
#ifdef GCVO_GPU_CERTIFIED_REUSE
#define GCVO_REUSE_MASK_ARGUMENT , reuse_mask
#else
#define GCVO_REUSE_MASK_ARGUMENT
#endif
#ifdef GCVO_GPU_SEARCH_SEED_BOUND
#define GCVO_SEARCH_SEED_ARGUMENT , seed_upper_squared
#else
#define GCVO_SEARCH_SEED_ARGUMENT
#endif
#if defined(GCVO_GPU_WARP_KNN) && defined(GCVO_GPU_WARP_ONLY_COARSE)
#define GCVO_LAUNCH_EXACT_KNN(CAPACITY) \
  do { if (!NativeSwapReference && neighbors >= 16) { \
    exact_knn_warp_kernel<CAPACITY><<< \
        (query_count + GCVO_GPU_WARP_QUERIES_PER_BLOCK - 1) / \
            GCVO_GPU_WARP_QUERIES_PER_BLOCK, \
        32 * GCVO_GPU_WARP_QUERIES_PER_BLOCK, 0, stream>>>( \
        nodes, boxes, point_indices, points, queries, query_count, neighbors, \
        maximum_squared, output_indices, output_distances, failure_count \
        GCVO_REUSE_MASK_ARGUMENT); \
  } else { \
    exact_knn_heap_kernel<CAPACITY, kUseHeapHole && !NativeSwapReference><<<grid, block_size, 0, stream>>>( \
        nodes, boxes, point_indices, points, queries, query_count, neighbors, \
        maximum_squared, output_indices, output_distances, failure_count \
        GCVO_REUSE_MASK_ARGUMENT \
        GCVO_SEARCH_SEED_ARGUMENT \
        GCVO_QUERY_ORDER_ARGUMENT); \
  } } while (0)
#elif defined(GCVO_GPU_WARP_KNN)
#define GCVO_LAUNCH_EXACT_KNN(CAPACITY) \
  exact_knn_warp_kernel<CAPACITY><<< \
      (query_count + GCVO_GPU_WARP_QUERIES_PER_BLOCK - 1) / \
          GCVO_GPU_WARP_QUERIES_PER_BLOCK, \
      32 * GCVO_GPU_WARP_QUERIES_PER_BLOCK, 0, stream>>>( \
      nodes, boxes, point_indices, points, queries, query_count, neighbors, \
      maximum_squared, output_indices, output_distances, failure_count \
      GCVO_REUSE_MASK_ARGUMENT)
#elif defined(GCVO_GPU_HEAP_KNN)
#define GCVO_LAUNCH_EXACT_KNN(CAPACITY) \
  exact_knn_heap_kernel<CAPACITY, kUseHeapHole && !NativeSwapReference><<<grid, block_size, 0, stream>>>( \
      nodes, boxes, point_indices, points, queries, query_count, neighbors, \
      maximum_squared, output_indices, output_distances, failure_count \
      GCVO_REUSE_MASK_ARGUMENT \
      GCVO_SEARCH_SEED_ARGUMENT \
      GCVO_QUERY_ORDER_ARGUMENT)
#else
#define GCVO_LAUNCH_EXACT_KNN(CAPACITY) \
  exact_knn_kernel<CAPACITY><<<grid, block_size, 0, stream>>>( \
      nodes, boxes, point_indices, points, queries, query_count, neighbors, \
      maximum_squared, output_indices, output_distances, failure_count \
      GCVO_QUERY_ORDER_ARGUMENT)
#endif
  if (neighbors <= 5) GCVO_LAUNCH_EXACT_KNN(5);
  else if (neighbors <= 17) GCVO_LAUNCH_EXACT_KNN(17);
  else if (neighbors <= 33) GCVO_LAUNCH_EXACT_KNN(33);
  else GCVO_LAUNCH_EXACT_KNN(65);
#undef GCVO_LAUNCH_EXACT_KNN
#undef GCVO_REUSE_MASK_ARGUMENT
#undef GCVO_SEARCH_SEED_ARGUMENT
#undef GCVO_QUERY_ORDER_ARGUMENT
}

}  // namespace fpn_gpu
