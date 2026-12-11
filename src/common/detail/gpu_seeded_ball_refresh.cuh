#pragma once

#include "gpu_exact_knn_kernel.cuh"

namespace fpn_gpu {
namespace seeded_ball_refresh {

// Any complete old L-point witness supplies an upper bound for the new
// L-th distance after all L distances have been recomputed at the new query.
// Enumerate EVERY point within that bound; do not assume the old support is
// still valid. Ties, insufficient seeds and scratch overflow retain the
// original traversal, including its arrival-dependent tie ordering.
template <int Capacity = 256>
static __global__ void refresh_kernel(
    const double4* points, int point_count, const double4* queries,
    int query_count, int stride, std::uint32_t* expanded_indices,
    double* expanded_distances, const std::uint8_t* certified_mask,
    std::uint8_t* native_skip_mask
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    , unsigned long long* statistics
#endif
    ) {
  static_assert((Capacity & (Capacity - 1)) == 0, "bitonic capacity must be a power of two");
  const int query_index = blockIdx.x;
  if (query_index >= query_count) return;
  const int lane = threadIdx.x & 31;
  if (threadIdx.x == 0) native_skip_mask[query_index] = certified_mask[query_index];
  if (certified_mask[query_index]) return;  // Uniform across this block.

  __shared__ double upper;
  __shared__ int seed_valid;
  __shared__ unsigned int count;
  __shared__ double distances[Capacity];
  __shared__ std::uint32_t indices[Capacity];
  const double4 query = queries[query_index];
  const int base = query_index * stride;
  if (threadIdx.x == 0) {
    upper = 0.0;
    seed_valid = stride > 0 && stride < Capacity;
    count = 0;
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    atomicAdd(statistics, 1ULL);
#endif
    for (int rank = 0; rank < stride && seed_valid; ++rank) {
      const std::uint32_t index = expanded_indices[base + rank];
      if (index >= static_cast<std::uint32_t>(point_count)) {
        seed_valid = 0;
        break;
      }
      const double4 point = points[index];
      const double dx = point.x - query.x;
      const double dy = point.y - query.y;
      const double dz = point.z - query.z;
      const double dw = point.w - query.w;
      const double distance = dx * dx + dy * dy + dz * dz + dw * dw;
      if (!isfinite(distance)) seed_valid = 0;
      upper = fmax(upper, distance);
    }
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    if (!seed_valid) atomicAdd(statistics + 3, 1ULL);
#endif
  }
  __syncthreads();
  if (!seed_valid) return;

  for (int rank = threadIdx.x; rank < Capacity; rank += blockDim.x) {
    distances[rank] = DBL_MAX;
    indices[rank] = kInvalidNode;
  }
  __syncthreads();
  // Warp compaction requires no per-point global atomics and preserves
  // every qualifying point. The subsequent sort does not rely on its order.
  for (int first = 0; first < point_count; first += blockDim.x) {
    const int index = first + threadIdx.x;
    double distance = DBL_MAX;
    bool inside = false;
    if (index < point_count) {
      const double4 point = points[index];
      const double dx = point.x - query.x;
      const double dy = point.y - query.y;
      const double dz = point.z - query.z;
      const double dw = point.w - query.w;
      distance = dx * dx + dy * dy + dz * dz + dw * dw;
      inside = distance <= upper;
    }
    const unsigned int ballot = __ballot_sync(0xffffffffu, inside);
    unsigned int offset = 0;
    if (lane == 0 && ballot) offset = atomicAdd(&count, __popc(ballot));
    offset = __shfl_sync(0xffffffffu, offset, 0);
    const unsigned int lower_lanes = (1u << lane) - 1u;
    const unsigned int slot = offset + __popc(ballot & lower_lanes);
    if (inside && slot < Capacity) {
      distances[slot] = distance;
      indices[slot] = static_cast<std::uint32_t>(index);
    }
  }
  __syncthreads();
  if (count > Capacity || count < static_cast<unsigned int>(stride)) {
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    if (threadIdx.x == 0) atomicAdd(statistics + (count > Capacity ? 2 : 3), 1ULL);
#endif
    return;
  }
  // Only one thread owns a comparator; a block barrier separates stages.
  for (int width = 2; width <= Capacity; width *= 2) {
    for (int step = width / 2; step > 0; step /= 2) {
      for (int left = threadIdx.x; left < Capacity; left += blockDim.x) {
        const int right = left ^ step;
        if (right <= left) continue;
        const double dl = distances[left], dr = distances[right];
        const auto il = indices[left], ir = indices[right];
        const bool greater = dl > dr || (dl == dr && il > ir);
        const bool less = dl < dr || (dl == dr && il < ir);
        if (((left & width) == 0 && greater) || ((left & width) != 0 && less)) {
          distances[left] = dr;
          distances[right] = dl;
          indices[left] = ir;
          indices[right] = il;
        }
      }
      __syncthreads();
    }
  }
  if (threadIdx.x == 0) {
    seed_valid = 1;
    // Include the boundary at L/L+1: tied membership also needs traversal.
    for (int rank = 1; rank <= stride; ++rank)
      if (rank < static_cast<int>(count) && distances[rank] == distances[rank - 1])
        seed_valid = 0;
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    if (!seed_valid) atomicAdd(statistics + 4, 1ULL);
#endif
  }
  __syncthreads();
  if (!seed_valid) return;
  for (int rank = threadIdx.x; rank < stride; rank += blockDim.x) {
    expanded_indices[base + rank] = indices[rank];
    expanded_distances[base + rank] = distances[rank];
  }
  // Keep the certificate mask unchanged: existing finalization must still
  // update the anchor and count this as a refresh, not a certificate hit.
  if (threadIdx.x == 0) {
    native_skip_mask[query_index] = 1;
#ifdef GCVO_GPU_SEEDED_REFRESH_STATS
    atomicAdd(statistics + 1, 1ULL);
#endif
  }
}

}  // namespace seeded_ball_refresh
}  // namespace fpn_gpu
