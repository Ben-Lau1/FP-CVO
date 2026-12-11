#pragma once

#if defined(GCVO_GPU_INTERVAL_CACHE_PROOF_STATS) || defined(GCVO_GPU_INTERVAL_CACHE_PREFIX)
#include "gpu_interval_cache_certificate.cuh"
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
#include "gpu_cached_prefix_stability.cuh"
#endif
#if defined(GCVO_GPU_PREFIX_POSITIVE_SORT) || defined(GCVO_GPU_FULL_POSITIVE_SORT)
#include "gpu_positive_distance_sort.cuh"
#endif
#ifdef GCVO_GPU_PREFIX_SINGLEPASS
#include "gpu_cached_prefix_singlepass.cuh"
#endif

#if defined(GCVO_GPU_ORDERED_CACHE_FASTPATH) && !defined(GCVO_GPU_ADAPTIVE_CACHE_SORT)
#error "ordered-cache shortcut requires the original adaptive full-order fallback"
#endif

// Internal, single-pair search cache. A 2K+1 exact search stores 2K candidates
// and one outside-distance witness. The objective still receives only K.
// A failed certificate refreshes the enlarged cache at the current trial
// pose, including rejected trials: the triangle bound needs an exact base
// search, not an accepted pose or any previous input frame.

namespace fpn_gpu {
namespace expanded_cache {

#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
__device__ __forceinline__ void enqueue_failed_certificate_20261004(
    int query, int lane, std::uint32_t* rows, unsigned int* count) {
  if (lane == 0 && rows && count) rows[atomicAdd(count, 1u)] = query;
}
#endif

#ifdef GCVO_GPU_COMPACT_EXPANDED_REFRESH
// Only changes inter-query scheduling. Every failing query still performs
// its original exact heap traversal and writes back to its original ID.
static __global__ void compact_failed_queries_kernel(
    const std::uint8_t* reuse_mask, int query_count,
    std::uint32_t* query_indices, unsigned int* failed_count) {
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  const int lane = threadIdx.x & 31;
  const bool active = query < query_count && !reuse_mask[query];
  const unsigned int mask = __ballot_sync(0xffffffff, active);
  if (!mask) return;  // Whole warp returns.
  unsigned int base = 0;
  if (lane == 0) base = atomicAdd(failed_count, __popc(mask));
  base = __shfl_sync(0xffffffff, base, 0);
  if (active) {
    const unsigned int earlier = lane == 0 ? 0 : mask & ((1U << lane) - 1U);
    query_indices[base + __popc(earlier)] = query;
  }
}
#endif

template <int Slots, int Size, int Stride>
__device__ __forceinline__ void bitonic_step(
    double (&distances)[Slots], std::uint32_t (&indices)[Slots]) {
  double previous_distances[Slots];
  std::uint32_t previous_indices[Slots];
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    previous_distances[slot] = distances[slot];
    previous_indices[slot] = indices[slot];
  }
  const int lane = threadIdx.x & 31;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    double other_distance;
    std::uint32_t other_index;
    if constexpr (Stride >= 32) {
      other_distance = previous_distances[slot ^ (Stride / 32)];
      other_index = previous_indices[slot ^ (Stride / 32)];
    } else {
      other_distance = __shfl_xor_sync(0xffffffff, previous_distances[slot], Stride);
      other_index = __shfl_xor_sync(0xffffffff, previous_indices[slot], Stride);
    }
    const int position = slot * 32 + lane;
    const bool ascending = (position & Size) == 0;
    const bool take_minimum = ((position & Stride) == 0) == ascending;
    const bool other_less = other_distance < previous_distances[slot] ||
        (other_distance == previous_distances[slot] && other_index < previous_indices[slot]);
    const bool other_greater = other_distance > previous_distances[slot] ||
        (other_distance == previous_distances[slot] && other_index > previous_indices[slot]);
    if (take_minimum ? other_less : other_greater) {
      distances[slot] = other_distance;
      indices[slot] = other_index;
    }
  }
  if constexpr (Stride > 1)
    bitonic_step<Slots, Size, Stride / 2>(distances, indices);
}

template <int Slots, int Size = 2>
__device__ __forceinline__ void bitonic_sort(
    double (&distances)[Slots], std::uint32_t (&indices)[Slots]) {
  if constexpr (Size <= Slots * 32) {
    bitonic_step<Slots, Size, Size / 2>(distances, indices);
    bitonic_sort<Slots, Size * 2>(distances, indices);
  }
}

#ifdef GCVO_GPU_ADAPTIVE_CACHE_SORT
template <int Slots, bool Odd>
__device__ __forceinline__ void adjacent_exchange(
    double (&distances)[Slots], std::uint32_t (&indices)[Slots]) {
  const int lane = threadIdx.x & 31;
  double previous_distances[Slots];
  std::uint32_t previous_indices[Slots];
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    previous_distances[slot] = distances[slot];
    previous_indices[slot] = indices[slot];
  }
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    const int partner = Odd ? ((position & 1) ? position + 1 : position - 1)
                            : position ^ 1;
    const int partner_lane = partner & 31;
    double other_distance = __shfl_sync(0xffffffff, previous_distances[slot], partner_lane);
    std::uint32_t other_index = __shfl_sync(0xffffffff, previous_indices[slot], partner_lane);
    if (Odd && slot > 0) {
      const double cross_distance = __shfl_sync(0xffffffff, previous_distances[slot - 1], 31);
      const std::uint32_t cross_index = __shfl_sync(0xffffffff, previous_indices[slot - 1], 31);
      if (lane == 0) { other_distance = cross_distance; other_index = cross_index; }
    }
    if (Odd && slot + 1 < Slots) {
      const double cross_distance = __shfl_sync(0xffffffff, previous_distances[slot + 1], 0);
      const std::uint32_t cross_index = __shfl_sync(0xffffffff, previous_indices[slot + 1], 0);
      if (lane == 31) { other_distance = cross_distance; other_index = cross_index; }
    }
    const bool valid = partner >= 0 && partner < Slots * 32;
    const bool take_minimum = position < partner;
    const bool other_less = other_distance < previous_distances[slot] ||
        (other_distance == previous_distances[slot] && other_index < previous_indices[slot]);
    const bool other_greater = other_distance > previous_distances[slot] ||
        (other_distance == previous_distances[slot] && other_index > previous_indices[slot]);
    if (valid && (take_minimum ? other_less : other_greater)) {
      distances[slot] = other_distance;
      indices[slot] = other_index;
    }
  }
}

template <int Slots>
__device__ __forceinline__ bool fully_sorted(
    const double (&distances)[Slots], const std::uint32_t (&indices)[Slots]) {
  const int lane = threadIdx.x & 31;
  bool inverted = false;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    double previous_distance = __shfl_up_sync(0xffffffff, distances[slot], 1);
    std::uint32_t previous_index = __shfl_up_sync(0xffffffff, indices[slot], 1);
    if (slot > 0) {
      const double cross_distance = __shfl_sync(0xffffffff, distances[slot - 1], 31);
      const std::uint32_t cross_index = __shfl_sync(0xffffffff, indices[slot - 1], 31);
      if (lane == 0) { previous_distance = cross_distance; previous_index = cross_index; }
    }
    inverted |= (slot * 32 + lane) > 0 &&
        (distances[slot] < previous_distance ||
         (distances[slot] == previous_distance && indices[slot] < previous_index));
  }
  return !__any_sync(0xffffffff, inverted);
}

template <int Slots>
__device__ __forceinline__ void adaptive_sort_cached_candidates(
    double (&distances)[Slots], std::uint32_t (&indices)[Slots]) {
#ifdef GCVO_GPU_ORDERED_CACHE_FASTPATH
  // Test EVERY adjacent tuple, including cross-register boundaries. This is
  // an exact identity case of the ORIGINAL total-order sort, not a small-
  // motion/radius approximation or an exchangeable top-K set certificate.
  // All warp lanes agree; arbitrary unsorted arrays take the original path.
  if (fully_sorted(distances, indices)) return;
#endif
  adjacent_exchange<Slots, false>(distances, indices);
  adjacent_exchange<Slots, true>(distances, indices);
  adjacent_exchange<Slots, false>(distances, indices);
  adjacent_exchange<Slots, true>(distances, indices);
  if (!fully_sorted(distances, indices)) bitonic_sort(distances, indices);
}
#endif

#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
// Exchangeable component objectives need the exact top-K SET, not a total
// order inside it. Preserve its old order only when max(prefix) < min(rest),
// and certify the unique K+1 witness against the original outside-2K bound.
// Otherwise the unchanged ordered network/native search below is mandatory.
template <int Slots>
__device__ __forceinline__ bool certify_exchangeable_prefix(
    const double4* old_queries, const double4& current, int query,
    int neighbors, int expanded_stride, const std::uint32_t* expanded_indices,
    const double* expanded_distances, const double (&distances)[Slots],
    const std::uint32_t (&indices)[Slots], std::uint32_t* output_indices,
    double* output_distances, std::uint8_t* reuse_mask
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    , unsigned long long* statistics
#endif
    ) {
  const int lane = threadIdx.x & 31;
  const int k = neighbors - 1;
  const int stored = expanded_stride - 1;
  const int cached_base = query * expanded_stride;
  double prefix_maximum = 0.0, outside_minimum = DBL_MAX;
  bool prefix_valid = true;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    if (position < k) {
      prefix_valid &= indices[slot] != kInvalidNode;
      prefix_maximum = fmax(prefix_maximum, distances[slot]);
    } else if (position < stored && indices[slot] != kInvalidNode) {
      outside_minimum = fmin(outside_minimum, distances[slot]);
    }
  }
  for (int offset = 16; offset > 0; offset >>= 1) {
    prefix_maximum = fmax(prefix_maximum,
                         __shfl_down_sync(0xffffffff, prefix_maximum, offset));
    outside_minimum = fmin(outside_minimum,
                          __shfl_down_sync(0xffffffff, outside_minimum, offset));
  }
  prefix_maximum = __shfl_sync(0xffffffff, prefix_maximum, 0);
  outside_minimum = __shfl_sync(0xffffffff, outside_minimum, 0);
  prefix_valid = __all_sync(0xffffffff, prefix_valid);
  std::uint32_t witness = kInvalidNode;
  int witness_count = 0;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    const bool matches = position >= k && position < stored &&
        indices[slot] != kInvalidNode && distances[slot] == outside_minimum;
    witness_count += __popc(__ballot_sync(0xffffffff, matches));
    if (matches) witness = indices[slot];
  }
  for (int offset = 16; offset > 0; offset >>= 1)
    witness = min(witness, __shfl_down_sync(0xffffffff, witness, offset));
  witness = __shfl_sync(0xffffffff, witness, 0);
  double outside_radius = 0.0, displacement = 0.0;
  bool outside_valid = false;
  if (lane == 0) {
    outside_valid = expanded_indices[cached_base + stored] != kInvalidNode;
    outside_radius = sqrt(expanded_distances[cached_base + stored]);
    const double4 previous = old_queries[query];
    const double dx = previous.x - current.x, dy = previous.y - current.y;
    const double dz = previous.z - current.z, dw = previous.w - current.w;
    displacement = sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
  }
  outside_radius = __shfl_sync(0xffffffff, outside_radius, 0);
  displacement = __shfl_sync(0xffffffff, displacement, 0);
  outside_valid = __shfl_sync(0xffffffff, static_cast<int>(outside_valid), 0);
  const double prefix_radius = sqrt(prefix_maximum);
  const double witness_radius = sqrt(outside_minimum);
  const double safety = 1e-8 + 1e-12 * (outside_radius + witness_radius + displacement);
  if (!prefix_valid || !outside_valid || witness == kInvalidNode || witness_count != 1 ||
      !isfinite(prefix_radius) || !isfinite(witness_radius) || !isfinite(outside_radius) ||
      !(prefix_radius + safety < witness_radius) ||
      !(witness_radius + displacement + safety < outside_radius)) return false;
  const int output_base = query * neighbors;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    if (position < k) {
      output_indices[output_base + position] = indices[slot];
      output_distances[output_base + position] = distances[slot];
    }
  }
  if (lane == 0) {
    output_indices[output_base + k] = witness;
    output_distances[output_base + k] = outside_minimum;
    reuse_mask[query] = 1;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    atomicAdd(statistics + 1, 1ULL);
#endif
  }
  return true;
}
#endif

template <int Slots>
static __global__ void certify_kernel(
    const double4* old_queries, const double4* new_queries,
    std::uint32_t* expanded_indices, const double* expanded_distances,
    const double4* points, int query_count, int neighbors, int expanded_stride,
    std::uint32_t* output_indices, double* output_distances,
    std::uint8_t* reuse_mask
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
    , double* refresh_upper_squared
#endif
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
    , bool allow_exchangeable
#endif
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    , unsigned long long* statistics
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
    , unsigned long long* interval_statistics
#endif
#if defined(GCVO_GPU_PREFIX_STABILITY_OBSERVE) || defined(GCVO_GPU_PREFIX_STABILITY_CACHE)
    , cached_prefix_stability::State* prefix_states
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
    , unsigned long long* prefix_statistics
#endif
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    , std::uint32_t* failed_rows = nullptr, unsigned int* failed_count = nullptr
#endif
    ) {
  const int lane = threadIdx.x & 31;
  const int query = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
  if (query >= query_count) return;  // Whole warp returns.
  const int stored = expanded_stride - 1;
  const int cached_base = query * expanded_stride;
  if (lane == 0) {
    reuse_mask[query] = 0;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    atomicAdd(statistics, 1ULL);
#endif
  }
  const double4 current = new_queries[query];
  double distances[Slots];
  std::uint32_t indices[Slots];
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
  const int prefix_ready=cached_prefix_stability::begin_attempt(prefix_states,query,neighbors);
  double prefix_distances[Slots]; std::uint32_t prefix_indices[Slots];
  bool prefix_proven=false;
  if (prefix_ready)
    prefix_proven=cached_prefix_stability::try_sorted_prefix<Slots>(
        points,current,expanded_indices+cached_base,stored,neighbors,
        prefix_states[query].base,prefix_states[query].omitted_squared,
        prefix_distances,prefix_indices);
  if (lane==0) {
    atomicAdd(prefix_statistics+0,1ULL);
    atomicAdd(prefix_statistics+1,static_cast<unsigned long long>(prefix_ready));
    atomicAdd(prefix_statistics+2,static_cast<unsigned long long>(prefix_proven));
  }
#endif
#ifdef GCVO_GPU_PREFIX_SINGLEPASS
  // This helper completes the ORIGINAL full fallback internally. Its false
  // return must not re-enter the old second distance/sort loop below.
  const bool prefix_proven=cached_prefix_stability::sort_cached_candidates_once<Slots>(
      points,current,expanded_indices+cached_base,stored,neighbors,
      cached_prefix_stability::begin_attempt(prefix_states,query,neighbors),
      prefix_states[query].base,prefix_states[query].omitted_squared,distances,indices);
#else
#ifdef GCVO_GPU_PREFIX_STABILITY_CACHE
  const bool prefix_proven=cached_prefix_stability::begin_attempt(prefix_states,query,neighbors) &&
      cached_prefix_stability::try_sorted_prefix<Slots>(
          points,current,expanded_indices+cached_base,stored,neighbors,
          prefix_states[query].base,prefix_states[query].omitted_squared,distances,indices);
  if (!prefix_proven) {
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PREFIX
  const bool interval_sorted = interval_cache_certificate::try_sorted_prefix(
      points, current, expanded_indices + cached_base, stored, neighbors,
      distances, indices);
  if (!interval_sorted) {
#endif
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    const std::uint32_t index = position < stored
        ? expanded_indices[cached_base + position] : kInvalidNode;
    indices[slot] = index;
    distances[slot] = DBL_MAX;
    if (index != kInvalidNode) {
      const double4 point = points[index];
      const double dx = point.x - current.x;
      const double dy = point.y - current.y;
      const double dz = point.z - current.z;
      const double dw = point.w - current.w;
      distances[slot] = dx * dx + dy * dy + dz * dz + dw * dw;
    }
  }
#ifdef GCVO_GPU_EXPANDED_REFRESH_BOUND
  if constexpr (Slots == 4) {
    // All 129 IDs come from a previous exact search. At the CURRENT query,
    // their largest distance is an upper bound for the exact 129th distance.
    // This does not seed the heap, change traversal order, or retain old
    // distances. It only permits skipping branches outside this known ball.
    // Short/invalid caches keep the original unbounded search.
    double upper = 0.0;
    bool valid = expanded_stride == 129;
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
      const int position = slot * 32 + lane;
      if (position < stored) {
        valid &= indices[slot] != kInvalidNode && isfinite(distances[slot]);
        upper = fmax(upper, distances[slot]);
      }
    }
    valid = __all_sync(0xffffffff, valid);
    for (int offset = 16; offset > 0; offset >>= 1)
      upper = fmax(upper, __shfl_down_sync(0xffffffff, upper, offset));
    if (lane == 0) {
      const std::uint32_t witness = expanded_indices[cached_base + stored];
      if (witness != kInvalidNode) {
        const double4 point = points[witness];
        const double dx = point.x - current.x, dy = point.y - current.y;
        const double dz = point.z - current.z, dw = point.w - current.w;
        const double distance = dx * dx + dy * dy + dz * dz + dw * dw;
        valid &= isfinite(distance);
        upper = fmax(upper, distance);
      } else {
        valid = false;
      }
      // Conservative padding avoids creating a rounding-sensitive cutoff.
      // Non-finite padded bounds simply disable the optimization.
      const double padded = nextafter(upper * (1.0 + 1e-12) + 1e-8, DBL_MAX);
      refresh_upper_squared[query] = valid && isfinite(padded) ? padded : DBL_MAX;
    }
  }
#endif
#ifdef GCVO_GPU_EXCHANGEABLE_PREFIX_CACHE
  if (allow_exchangeable && certify_exchangeable_prefix(
          old_queries, current, query, neighbors, expanded_stride,
          expanded_indices, expanded_distances, distances, indices,
          output_indices, output_distances, reuse_mask
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
          , statistics
#endif
          )) return;
#endif
#ifdef GCVO_GPU_ADAPTIVE_CACHE_SORT
  // Try two odd/even cycles, then test EVERY adjacent pair. The fallback
  // remains the original full network; no assumption about small motion or
  // ordering can alter the exact retained prefix.
#ifdef GCVO_GPU_FULL_POSITIVE_SORT
  // Same full set, original FP64 distances, original order and fallback.
  // No prefix state or approximate-key proof is used by this variant.
  positive_distance_sort::sort(distances, indices);
#else
  adaptive_sort_cached_candidates(distances, indices);
#endif
#else
  bitonic_sort(distances, indices);
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PREFIX
  }
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_CACHE
  }
#endif
#endif  // GCVO_GPU_PREFIX_SINGLEPASS: no duplicate fallback work.
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
  // The original FULL FP64 sort still supplies every production output.
  // Check the proposal against that independent sort before cache reordering.
  bool prefix_mismatch=false, prefix_all_finite=true;
  unsigned int prefix_norms=0,prefix_avoidable=0;
  double prefix_omitted=DBL_MAX;
  int prefix_omitted_valid=0;
#pragma unroll
  for (int slot=0; slot<Slots; ++slot) {
    const int position=slot*32+lane;
    const bool valid=position<stored && indices[slot]!=kInvalidNode;
    prefix_all_finite &= !valid || isfinite(distances[slot]);
    prefix_norms += __popc(__ballot_sync(0xffffffffu,valid));
    prefix_avoidable += __popc(__ballot_sync(0xffffffffu,
        prefix_proven && valid && position>neighbors));
    if (prefix_proven && position<=neighbors) {
      prefix_mismatch |= prefix_indices[slot]!=indices[slot] ||
          __double_as_longlong(prefix_distances[slot])!=__double_as_longlong(distances[slot]);
    }
    if (prefix_proven && position>neighbors && position<stored)
      prefix_mismatch |= prefix_indices[slot]!=expanded_indices[cached_base+position];
    if (position==neighbors+1) {
      prefix_omitted=distances[slot]; prefix_omitted_valid=valid;
    }
  }
  prefix_mismatch=__any_sync(0xffffffffu,prefix_mismatch);
  prefix_all_finite=__all_sync(0xffffffffu,prefix_all_finite);
  prefix_omitted=__shfl_sync(0xffffffffu,prefix_omitted,(neighbors+1)&31);
  prefix_omitted_valid=__shfl_sync(0xffffffffu,prefix_omitted_valid,(neighbors+1)&31);
  if (lane==0) {
    atomicAdd(prefix_statistics+3,static_cast<unsigned long long>(prefix_mismatch));
    atomicAdd(prefix_statistics+7,static_cast<unsigned long long>(prefix_norms));
    atomicAdd(prefix_statistics+8,static_cast<unsigned long long>(prefix_avoidable));
  }
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
  // Observation only: the original FULL FP64 sort above still supplies all
  // outputs, ties, the original gap certificate and subsequent cache writes.
  // Independently prove a prefix from the unmodified old cache, then compare
  // EVERY cached ID and EVERY K+2 distance bit. Never select diagnostic data.
  double interval_distances[Slots];
  std::uint32_t interval_indices[Slots];
  const bool interval_proven = interval_cache_certificate::try_sorted_prefix(
      points, current, expanded_indices + cached_base, stored, neighbors,
      interval_distances, interval_indices);
  bool interval_mismatch = false;
  unsigned int valid_norms = 0, avoidable_norms = 0;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    const bool valid = position < stored && indices[slot] != kInvalidNode;
    valid_norms += __popc(__ballot_sync(0xffffffff, valid));
    avoidable_norms += __popc(__ballot_sync(
        0xffffffff, interval_proven && valid && position > neighbors));
    if (interval_proven && position < stored) {
      interval_mismatch |= interval_indices[slot] != indices[slot];
      if (position <= neighbors)
        interval_mismatch |= __double_as_longlong(interval_distances[slot]) !=
                             __double_as_longlong(distances[slot]);
    }
  }
  interval_mismatch = __any_sync(0xffffffff, interval_mismatch);
  if (lane == 0) {
    atomicAdd(interval_statistics + 0, 1ULL);
    atomicAdd(interval_statistics + 1, static_cast<unsigned long long>(interval_proven));
    atomicAdd(interval_statistics + 2, static_cast<unsigned long long>(interval_mismatch));
    atomicAdd(interval_statistics + 5, static_cast<unsigned long long>(valid_norms));
    atomicAdd(interval_statistics + 6, static_cast<unsigned long long>(avoidable_norms));
  }
#endif
  double last_distance = DBL_MAX;
  int last_valid = 0;
  bool local_tie = false;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    if (position == neighbors - 1) {
      last_distance = distances[slot];
      last_valid = indices[slot] != kInvalidNode;
    }
    double previous = __shfl_up_sync(0xffffffff, distances[slot], 1);
    if (slot > 0) {
      const double cross_slot = __shfl_sync(0xffffffff, distances[slot - 1], 31);
      if (lane == 0) previous = cross_slot;
    }
    // Include the first omitted cached rank: a tie between K+1 and K+2 can
    // change the unused witness ID even when the consumed K prefix is unique.
    // The all-K+1 native oracle must not depend on index-based tie ordering.
    local_tie |= position > 0 && position <= neighbors && distances[slot] == previous;
  }
  const int last_lane = (neighbors - 1) & 31;
  last_distance = __shfl_sync(0xffffffff, last_distance, last_lane);
  last_valid = __shfl_sync(0xffffffff, last_valid, last_lane);
  const bool tie = __any_sync(0xffffffff, local_tie);
#ifdef GCVO_GPU_LANE0_GAP_CERTIFICATE
  // The sorted K+1 radius, outside witness, displacement and tie verdict
  // are warp-uniform. Evaluate the unchanged scalar inequality once, rather
  // than repeating its FP64 square root in all 32 lanes. Broadcast only the
  // verdict; there is no approximate bound or changed cache acceptance rule.
  int certificate_safe = 0;
  if (lane == 0) {
    const int outside_valid = expanded_indices[cached_base + stored] != kInvalidNode;
    const double outside_radius = sqrt(expanded_distances[cached_base + stored]);
    const double4 previous = old_queries[query];
    const double dx = previous.x - current.x;
    const double dy = previous.y - current.y;
    const double dz = previous.z - current.z;
    const double dw = previous.w - current.w;
    const double displacement = sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
    const double retained_radius = sqrt(last_distance);
    const double safety = 1e-8 + 1e-12 * (outside_radius + retained_radius + displacement);
    certificate_safe = last_valid && outside_valid && !tie &&
        isfinite(outside_radius) && isfinite(retained_radius) &&
        retained_radius + displacement + safety < outside_radius;
  }
  if (!__shfl_sync(0xffffffff, certificate_safe, 0)) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    enqueue_failed_certificate_20261004(query,lane,failed_rows,failed_count);
#endif
    return;
  }
#else
  double outside_radius = 0.0, displacement = 0.0;
  int outside_valid = 0;
  if (lane == 0) {
    outside_valid = expanded_indices[cached_base + stored] != kInvalidNode;
    outside_radius = sqrt(expanded_distances[cached_base + stored]);
    const double4 previous = old_queries[query];
    const double dx = previous.x - current.x;
    const double dy = previous.y - current.y;
    const double dz = previous.z - current.z;
    const double dw = previous.w - current.w;
    displacement = sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
  }
  outside_radius = __shfl_sync(0xffffffff, outside_radius, 0);
  displacement = __shfl_sync(0xffffffff, displacement, 0);
  outside_valid = __shfl_sync(0xffffffff, outside_valid, 0);
  const double retained_radius = sqrt(last_distance);
  const double safety = 1e-8 + 1e-12 * (outside_radius + retained_radius + displacement);
  if (!last_valid || !outside_valid || tie || !isfinite(outside_radius) ||
      !isfinite(retained_radius) ||
      !(retained_radius + displacement + safety < outside_radius)) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    enqueue_failed_certificate_20261004(query,lane,failed_rows,failed_count);
#endif
    return;
  }
#endif
#ifdef GCVO_GPU_INTERVAL_CACHE_PROOF_STATS
  if (lane == 0) {
    atomicAdd(interval_statistics + 3, 1ULL);
    atomicAdd(interval_statistics + 4, static_cast<unsigned long long>(interval_proven));
    atomicAdd(interval_statistics + 7, static_cast<unsigned long long>(avoidable_norms));
  }
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_OBSERVE
  if (lane==0) {
    atomicAdd(prefix_statistics+4,1ULL);
    atomicAdd(prefix_statistics+5,static_cast<unsigned long long>(prefix_proven));
    atomicAdd(prefix_statistics+9,static_cast<unsigned long long>(prefix_avoidable));
    if (prefix_proven) {
      // The certified prefix SET is unchanged; keep its original base/L.
      prefix_states[query].valid=1;
    } else {
      prefix_states[query].base=current;
      prefix_states[query].omitted_squared=prefix_omitted;
      prefix_states[query].neighbors=neighbors;
      prefix_states[query].valid=prefix_all_finite && prefix_omitted_valid &&
          neighbors+1<stored && isfinite(prefix_omitted) && prefix_omitted>0.0;
      atomicAdd(prefix_statistics+6,static_cast<unsigned long long>(prefix_states[query].valid));
    }
  }
#endif
#ifdef GCVO_GPU_PREFIX_STABILITY_CACHE
  // Rebuild the independent witness only from a COMPLETE current sort. On
  // fast success the old prefix SET survives; its base/radius remain valid.
  if (!prefix_proven) {
    bool finite=true;
    double omitted=DBL_MAX;
    int omitted_valid=0;
#pragma unroll
    for (int slot=0; slot<Slots; ++slot) {
      const int position=slot*32+lane;
      const bool valid=position<stored && indices[slot]!=kInvalidNode;
      finite &= !valid || isfinite(distances[slot]);
      if (position==neighbors+1) {
        omitted=distances[slot]; omitted_valid=valid;
      }
    }
    finite=__all_sync(0xffffffffu,finite);
    omitted=__shfl_sync(0xffffffffu,omitted,(neighbors+1)&31);
    omitted_valid=__shfl_sync(0xffffffffu,omitted_valid,(neighbors+1)&31);
    if (lane==0) {
      prefix_states[query].base=current;
      prefix_states[query].omitted_squared=omitted;
      prefix_states[query].neighbors=neighbors;
      prefix_states[query].valid=finite && omitted_valid && neighbors+1<stored &&
          isfinite(omitted) && omitted>0.0;
    }
  } else if (lane==0) {
    prefix_states[query].valid=1;
  }
#endif
#ifdef GCVO_GPU_ADAPTIVE_CACHE_SORT
  // Reorder only the stored subset. Its membership, original anchor query,
  // and the original 2K+1 outside-distance witness must remain unchanged.
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    if (position < stored) expanded_indices[cached_base + position] = indices[slot];
  }
#endif
  const int output_base = query * neighbors;
#pragma unroll
  for (int slot = 0; slot < Slots; ++slot) {
    const int position = slot * 32 + lane;
    if (position < neighbors) {
      output_indices[output_base + position] = indices[slot];
      output_distances[output_base + position] = distances[slot];
    }
  }
  if (lane == 0) {
    reuse_mask[query] = 1;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    atomicAdd(statistics + 1, 1ULL);
#endif
  }
}

// Fine K=4 uses eight retained candidates. A per-thread eight-entry network
// avoids dedicating a mostly empty 32-lane warp to such a short cache.
template <int Stored>
static __global__ void certify_small_kernel(
    const double4* old_queries, const double4* new_queries,
    std::uint32_t* expanded_indices, const double* expanded_distances,
    const double4* points, int query_count, int neighbors, int expanded_stride,
    std::uint32_t* output_indices, double* output_distances,
    std::uint8_t* reuse_mask
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    , unsigned long long* statistics
#endif
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    , std::uint32_t* failed_rows = nullptr, unsigned int* failed_count = nullptr
#endif
    ) {
  static_assert(Stored == 8, "small cache network is specialized to K=4");
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  if (query >= query_count) return;
  reuse_mask[query] = 0;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
  atomicAdd(statistics, 1ULL);
#endif
  const int base = query * expanded_stride;
  if (expanded_indices[base + Stored] == kInvalidNode) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    enqueue_failed_certificate_20261004(query,0,failed_rows,failed_count);
#endif
    return;
  }
  const double4 current = new_queries[query];
  double distances[Stored];
  std::uint32_t indices[Stored];
#pragma unroll
  for (int rank = 0; rank < Stored; ++rank) {
    const std::uint32_t index = expanded_indices[base + rank];
    indices[rank] = index;
    distances[rank] = DBL_MAX;
    if (index != kInvalidNode) {
      const double4 point = points[index];
      const double dx = point.x - current.x, dy = point.y - current.y;
      const double dz = point.z - current.z, dw = point.w - current.w;
      distances[rank] = dx * dx + dy * dy + dz * dz + dw * dw;
    }
  }
#ifdef GCVO_GPU_FINE_INSERTION_CACHE_SORT
  // Same total order as the eight-entry bitonic network. The successful
  // cache retains its new ordering below, so nearby next poses often need
  // only seven comparisons. A full insertion sort still handles any order;
  // no motion-size assumption certifies a prefix or changes the tie fallback.
#pragma unroll
  for (int rank = 1; rank < Stored; ++rank) {
#pragma unroll
    for (int position = rank; position > 0; --position) {
      const bool right_less = distances[position] < distances[position - 1] ||
          (distances[position] == distances[position - 1] &&
           indices[position] < indices[position - 1]);
      if (!right_less) break;
      const double distance = distances[position - 1];
      const std::uint32_t index = indices[position - 1];
      distances[position - 1] = distances[position];
      indices[position - 1] = indices[position];
      distances[position] = distance;
      indices[position] = index;
    }
  }
#else
#pragma unroll
  for (int size = 2; size <= Stored; size *= 2) {
#pragma unroll
    for (int stride = size / 2; stride > 0; stride /= 2) {
#pragma unroll
      for (int rank = 0; rank < Stored; ++rank) {
        const int partner = rank ^ stride;
        if (partner > rank) {
          const bool ascending = (rank & size) == 0;
          const bool right_less = distances[partner] < distances[rank] ||
              (distances[partner] == distances[rank] && indices[partner] < indices[rank]);
          const bool right_greater = distances[partner] > distances[rank] ||
              (distances[partner] == distances[rank] && indices[partner] > indices[rank]);
          if (ascending ? right_less : right_greater) {
            const double distance = distances[rank];
            const std::uint32_t index = indices[rank];
            distances[rank] = distances[partner]; indices[rank] = indices[partner];
            distances[partner] = distance; indices[partner] = index;
          }
        }
      }
    }
  }
#endif
  for (int rank = 1; rank <= neighbors; ++rank)
    if (distances[rank] == distances[rank - 1]) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
      enqueue_failed_certificate_20261004(query,0,failed_rows,failed_count);
#endif
      return;
    }
  if (indices[neighbors - 1] == kInvalidNode) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    enqueue_failed_certificate_20261004(query,0,failed_rows,failed_count);
#endif
    return;
  }
  const double4 previous = old_queries[query];
  const double dx = previous.x - current.x, dy = previous.y - current.y;
  const double dz = previous.z - current.z, dw = previous.w - current.w;
  const double displacement = sqrt(dx * dx + dy * dy + dz * dz + dw * dw);
  const double outside_radius = sqrt(expanded_distances[base + Stored]);
  const double retained_radius = sqrt(distances[neighbors - 1]);
  const double safety = 1e-8 + 1e-12 * (outside_radius + retained_radius + displacement);
  if (!isfinite(outside_radius) || !isfinite(retained_radius) ||
      !(retained_radius + displacement + safety < outside_radius)) {
#ifdef GCVO_GPU_QUEUED_REFRESH_20261004
    enqueue_failed_certificate_20261004(query,0,failed_rows,failed_count);
#endif
    return;
  }
#ifdef GCVO_GPU_FINE_INSERTION_CACHE_SORT
  // Reordering is not a cache rebase: keep the original query, candidate set
  // and outside-2K squared-distance witness unchanged, just as coarse reuse.
#pragma unroll
  for (int rank = 0; rank < Stored; ++rank)
    expanded_indices[base + rank] = indices[rank];
#endif
  const int output_base = query * neighbors;
  for (int rank = 0; rank < neighbors; ++rank) {
    output_indices[output_base + rank] = indices[rank];
    output_distances[output_base + rank] = distances[rank];
  }
  reuse_mask[query] = 1;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
  atomicAdd(statistics + 1, 1ULL);
#endif
}

static __global__ void finalize_refresh_kernel(
    const double4* queries, double4* cached_queries,
    const std::uint32_t* expanded_indices, const double* expanded_distances,
    int query_count, int neighbors, int expanded_stride,
    std::uint32_t* output_indices, double* output_distances,
    std::uint8_t* reuse_mask
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
    , unsigned long long* statistics
#endif
    ) {
  const int query = blockIdx.x * blockDim.x + threadIdx.x;
  if (query >= query_count || reuse_mask[query]) return;
  cached_queries[query] = queries[query];
  const int input_base = query * expanded_stride;
  const int output_base = query * neighbors;
  bool tied = false;
  for (int rank = 0; rank < neighbors; ++rank) {
    output_indices[output_base + rank] = expanded_indices[input_base + rank];
    output_distances[output_base + rank] = expanded_distances[input_base + rank];
    if (rank > 0 && expanded_indices[input_base + rank] != kInvalidNode)
      tied |= expanded_distances[input_base + rank] ==
              expanded_distances[input_base + rank - 1];
  }
  if (expanded_indices[input_base + neighbors - 1] != kInvalidNode &&
      neighbors < expanded_stride &&
      expanded_distances[input_base + neighbors - 1] ==
          expanded_distances[input_base + neighbors]) tied = true;
  // A final original K+1 search handles ties; other queries skip that search.
  reuse_mask[query] = tied ? 0 : 1;
#ifdef GCVO_GPU_EXPANDED_CACHE_STATS
  atomicAdd(statistics + 2, 1ULL);
  if (tied) atomicAdd(statistics + 3, 1ULL);
#endif
}

}  // namespace expanded_cache
}  // namespace fpn_gpu
