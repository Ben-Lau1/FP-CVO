// Strict two-frame multiresolution continuation of one FPN likelihood family.
#define GCVO_FPN_NO_MAIN

#ifndef GCVO_MRFPN_COVARIANCE_NEIGHBORS
#define GCVO_MRFPN_COVARIANCE_NEIGHBORS 10
#endif
#ifndef GCVO_MRFPN_PITCH_FREEZE_MIN_MOTION
#define GCVO_MRFPN_PITCH_FREEZE_MIN_MOTION 0.0
#endif
#ifndef GCVO_MRFPN_PITCH_FREEZE_MAX_UPDATE
#define GCVO_MRFPN_PITCH_FREEZE_MAX_UPDATE 1.0e9
#endif
#include "engine/footprint_normalized_csk_runner.cpp"
#ifdef GCVO_SCALE_CONSISTENT_SURFACE_NORMALS_20261007
#include "detail/scale_consistent_surface_normals_20261007.hpp"
#endif
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
#include "detail/coarse_moment_aggregation_20261005.hpp"
#endif
#ifdef GCVO_COARSE_DENSE_CORRECTOR_20261005
#ifndef GCVO_COARSE_MOMENT_AGGREGATION_20261005
#error "coarse dense corrector requires the coarse moment implementation"
#endif
#include "detail/coarse_dense_corrector_20261005.hpp"
#endif
#ifdef GCVO_AFFINE_ANCHORED_SOLVER_20261006
#ifndef GCVO_COARSE_DENSE_CORRECTOR_20261005
#error "anchored solver requires the unchanged scale-warm frontend"
#endif
#include "detail/affine_anchored_solver_20261006.hpp"
#endif
#ifdef GCVO_COARSE_EVENT_SOLVER_20261005
#ifndef GCVO_COARSE_DENSE_CORRECTOR_20261005
#error "event solver requires the unchanged scale-warm frontend"
#endif
#include "detail/coarse_event_solver_20261005.hpp"
#endif

#ifdef GCVO_MRFPN_PATCH_ENDPOINT
#define GCVO_CENTERED_PATCH_REUSE_CONDITIONAL
#define GCVO_CENTERED_PATCH_FPN_NO_MAIN
#include "detail/centered_patch_fpn_csk_runner.cpp"
#endif

#ifdef GCVO_MRFPN_CONORMAL_ENDPOINT
#include "detail/conormal_surface_endpoint.hpp"
#endif

#ifdef GCVO_MRFPN_LATENT_STRATUM_ENDPOINT
#include "detail/latent_stratum_surface_endpoint.hpp"
#endif

#include <pcl/kdtree/kdtree_flann.h>
#if defined(GCVO_MRFPN_SENSOR_CELL_ENDPOINT) || \
    defined(GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL) || \
    defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
#include "detail/sensor_cell_surface_endpoint.hpp"
#endif

#ifndef GCVO_MRFPN_RGBD_FOCAL_X
#define GCVO_MRFPN_RGBD_FOCAL_X 525.0
#endif
#ifndef GCVO_MRFPN_RGBD_FOCAL_Y
#define GCVO_MRFPN_RGBD_FOCAL_Y 525.0
#endif
#if defined(GCVO_MRFPN_RGBD_DIFFERENTIAL_POINT_CURVATURE) && \
    !defined(GCVO_MRFPN_RGBD_DIFFERENTIAL_SCORE)
#error "point curvature requires the RGB-D differential score"
#endif
#if defined(GCVO_MRFPN_TRANSLATION_ONLY_PREDICTOR) && \
    defined(GCVO_MRFPN_ROTATION_ONLY_PREDICTOR)
#error "choose either translation-only or rotation-only secant prediction"
#endif
#if defined(GCVO_MRFPN_RGBD_POINT_TRANSLATION_AFTER_ROTATION) && \
    defined(GCVO_MRFPN_RGBD_APPLY_PROFILED_TRANSLATION)
#error "choose either pixel-profiled or point-conditioned translation"
#endif
#if defined(GCVO_MRFPN_ADAPTIVE_TRIM) && \
    (!defined(GCVO_MRFPN_TRIM_QUERY_FRACTION) || \
     !defined(GCVO_DIAGNOSTIC_QUERY_MASS))
#error "adaptive trimming requires query-mass reduction and trim support"
#endif
#ifdef GCVO_MRFPN_GICP_ROOT_AUDIT
#include <small_gicp/registration/registration_helper.hpp>
#endif
#include <small_gicp/util/normal_estimation_omp.hpp>

#include <array>
#include <cstdint>
#include <map>

#ifdef GCVO_SAMPLING_SCHEDULE_AUDIT_20261003
#include "detail/sampling_schedule_audit_20261003.hpp"
#endif
#ifdef GCVO_CAPTURE_SCHEDULE_ACCELERATION_20261004
#ifndef GCVO_SAMPLING_SCHEDULE_AUDIT_20261003
#error "capture schedule experiment requires input-scale audit support"
#endif
#include "detail/capture_schedule_acceleration_20261004.hpp"
#endif

#ifdef GCVO_MRFPN_K4_K32_MOMENT_AUDIT
#include "detail/posterior_position_audit.hpp"
#endif

namespace {

#ifdef GCVO_MRFPN_ADAPTIVE_TRIM
// Rotation-invariant shape descriptor from the spatially dense 80% of each
// raw cloud. Isolated uniform outliers have large nearest-neighbor distances;
// removing them before comparing spectra separates a changed visible surface
// from mere point contamination without any pose or class label.
Eigen::Vector3d dense_shape_spectrum(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) {
  if (cloud->size() < 10) throw std::runtime_error("too few shape points");
  pcl::KdTreeFLANN<pcl::PointXYZI> tree;
  tree.setInputCloud(cloud);
  std::vector<std::pair<double, std::size_t>> ranked;
  ranked.reserve(cloud->size());
  std::vector<int> indices(2);
  std::vector<float> squared(2);
  for (std::size_t index = 0; index < cloud->size(); ++index) {
    const int found = tree.nearestKSearch((*cloud)[index], 2, indices, squared);
    if (found != 2) throw std::runtime_error("shape neighbor search failed");
    ranked.emplace_back(std::sqrt(std::max(0.0f, squared[1])), index);
  }
  const std::size_t keep = std::max<std::size_t>(4, 4 * ranked.size() / 5);
  std::nth_element(ranked.begin(), ranked.begin() + keep, ranked.end(),
                   [](const auto& a, const auto& b) { return a.first < b.first; });
  Eigen::Vector3d center = Eigen::Vector3d::Zero();
  for (std::size_t i = 0; i < keep; ++i) {
    const auto& p = (*cloud)[ranked[i].second];
    center += Eigen::Vector3d(p.x, p.y, p.z);
  }
  center /= static_cast<double>(keep);
  Eigen::Matrix3d covariance = Eigen::Matrix3d::Zero();
  for (std::size_t i = 0; i < keep; ++i) {
    const auto& p = (*cloud)[ranked[i].second];
    const Eigen::Vector3d delta = Eigen::Vector3d(p.x, p.y, p.z) - center;
    covariance.noalias() += delta * delta.transpose();
  }
  covariance /= static_cast<double>(keep - 1);
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
  if (solver.info() != Eigen::Success ||
      solver.eigenvalues().minCoeff() <= 0.0)
    throw std::runtime_error("invalid shape covariance spectrum");
  return solver.eigenvalues();
}
#endif

struct FinalCentroidVoxel {
  Eigen::Vector3d sum = Eigen::Vector3d::Zero();
  std::size_t count = 0;
  std::size_t representative = 0;
  double representative_distance_sq =
      std::numeric_limits<double>::infinity();
};

using FinalCentroidVoxelKey = std::array<std::int64_t, 3>;

#ifdef GCVO_MRFPN_POSTERIOR_INFORMATION_AUDIT
struct PosteriorInformationAudit {
  std::size_t queries = 0;
  std::size_t saturated = 0;
  double in_radius = 0.0;
  double match_mass = 0.0;
  double spatial_trace = 0.0;
  double complete_rotation_trace = 0.0;
  double missing_rotation_trace = 0.0;
};

PosteriorInformationAudit audit_posterior_information_direction(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Isometry3d& transform,
    double radius,
    double outlier_energy,
    bool query_moving) {
  constexpr std::size_t kAuditCapacity = 128;
  constexpr std::size_t kEstimatorCapacity = 32;
  PosteriorInformationAudit audit;
  std::array<std::size_t, kAuditCapacity> indices{};
  std::array<double, kAuditCapacity> squared_distances{};
  const double radius_squared = radius * radius;
  const Eigen::Isometry3d inverse = transform.inverse();
  const std::size_t query_count = query_moving ? moving.size() : fixed.size();
  for (std::size_t query_index = 0; query_index < query_count; ++query_index) {
    const Eigen::Vector4d query = query_moving
        ? transform * moving.point(query_index)
        : inverse * fixed.point(query_index);
    const auto& tree = query_moving ? fixed_tree : moving_tree;
    const std::size_t found = tree.knn_search(
        query, kAuditCapacity, indices.data(), squared_distances.data());
    std::size_t within = 0;
    while (within < found && squared_distances[within] < radius_squared)
      ++within;
    if (within == 0) continue;
    ++audit.queries;
    audit.in_radius += static_cast<double>(within);
    audit.saturated += within > kEstimatorCapacity;
    const std::size_t used = std::min(within, kEstimatorCapacity);
    std::vector<double> energies;
    std::vector<Eigen::Vector3d> positions;
    std::vector<Eigen::Vector3d> rotation_gradients;
    std::vector<double> complete_traces;
    energies.reserve(used);
    positions.reserve(used);
    rotation_gradients.reserve(used);
    complete_traces.reserve(used);
    for (std::size_t item = 0; item < used; ++item) {
      const std::size_t fixed_index = query_moving ? indices[item] : query_index;
      const std::size_t moving_index = query_moving ? query_index : indices[item];
      const Eigen::Vector4d transformed = transform * moving.point(moving_index);
      const Eigen::Vector4d residual = fixed.point(fixed_index) - transformed;
      const double radial_squared = residual.head<3>().squaredNorm();
      if (!(radial_squared < radius_squared)) continue;
      Eigen::Matrix4d covariance =
          fixed.cov(fixed_index) + transform.matrix() * moving.cov(moving_index) *
                                      transform.matrix().transpose();
      Eigen::Matrix3d precision = covariance.block<3, 3>(0, 0).inverse();
      if (!precision.allFinite()) continue;
      const double remaining = radius_squared - radial_squared;
      double energy = 0.5 * residual.head<3>().dot(precision * residual.head<3>());
      energy -= 2.0 * std::log(remaining / radius_squared);
      precision.diagonal().array() += 4.0 / remaining;
      Eigen::Matrix<double, 3, 3> jacobian_rotation =
          transform.linear() *
          small_gicp::skew(moving.point(moving_index).head<3>());
      energies.push_back(energy);
      positions.push_back(query_moving ? fixed.point(fixed_index).head<3>()
                                       : transformed.head<3>());
      rotation_gradients.push_back(
          jacobian_rotation.transpose() * precision * residual.head<3>());
      complete_traces.push_back(
          (jacobian_rotation.transpose() * precision * jacobian_rotation).trace());
    }
    if (energies.empty()) continue;
    double minimum = std::min(outlier_energy,
        *std::min_element(energies.begin(), energies.end()));
    std::vector<double> probabilities(energies.size());
    double partition = std::exp(-(outlier_energy - minimum));
    for (std::size_t item = 0; item < energies.size(); ++item) {
      probabilities[item] = std::exp(-(energies[item] - minimum));
      partition += probabilities[item];
    }
    double matched = 0.0;
    Eigen::Vector3d mean_position = Eigen::Vector3d::Zero();
    Eigen::Vector3d mean_gradient = Eigen::Vector3d::Zero();
    double complete = 0.0;
    double gradient_second = 0.0;
    for (std::size_t item = 0; item < probabilities.size(); ++item) {
      probabilities[item] /= partition;
      matched += probabilities[item];
      mean_position += probabilities[item] * positions[item];
      mean_gradient += probabilities[item] * rotation_gradients[item];
      complete += probabilities[item] * complete_traces[item];
      gradient_second += probabilities[item] * rotation_gradients[item].squaredNorm();
    }
    audit.match_mass += matched;
    audit.complete_rotation_trace += complete;
    audit.missing_rotation_trace +=
        std::max(0.0, gradient_second - mean_gradient.squaredNorm());
    if (matched > 0.0) {
      mean_position /= matched;
      double spatial = 0.0;
      for (std::size_t item = 0; item < probabilities.size(); ++item)
        spatial += probabilities[item] *
                   (positions[item] - mean_position).squaredNorm();
      audit.spatial_trace += spatial / matched;
    }
  }
  return audit;
}

void print_posterior_information_audit(
    const char* direction, const PosteriorInformationAudit& audit) {
  const double count = static_cast<double>(std::max<std::size_t>(1, audit.queries));
  std::cout << std::setprecision(17) << "POSTERIOR_INFORMATION_AUDIT "
            << direction << ' ' << audit.queries << ' '
            << static_cast<double>(audit.saturated) / count << ' '
            << audit.in_radius / count << ' ' << audit.match_mass / count << ' '
            << audit.spatial_trace / count << ' '
            << audit.complete_rotation_trace / count << ' '
            << audit.missing_rotation_trace / count << '\n';
}
#endif

#ifdef GCVO_MRFPN_GICP_ROOT_AUDIT
small_gicp::RegistrationResult audit_gicp_root(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const Eigen::Matrix4d& initial,
    double maximum_correspondence_distance,
    small_gicp::RegistrationSetting::RegistrationType type =
        small_gicp::RegistrationSetting::GICP) {
  small_gicp::RegistrationSetting settings;
  settings.type = type;
  settings.max_correspondence_distance = maximum_correspondence_distance;
  settings.max_iterations = 20;
  settings.num_threads = 8;
  Eigen::Isometry3d initial_isometry = Eigen::Isometry3d::Identity();
  initial_isometry.matrix() = initial;
  return small_gicp::align(
      fixed, moving, fixed_tree, initial_isometry, settings);
}
#endif

std::pair<small_gicp::PointCloud::Ptr,
          std::shared_ptr<small_gicp::KdTree<small_gicp::PointCloud>>>
preprocess_final_centroid_returns(const std::vector<Eigen::Vector4d>& points,
                                  double leaf_size,
                                  int num_neighbors = 10,
                                  int num_threads = 4) {
  if (!(leaf_size > 0.0) || !std::isfinite(leaf_size))
    throw std::invalid_argument("finite positive leaf size required");

  const double inverse_leaf = 1.0 / leaf_size;
  std::map<FinalCentroidVoxelKey, FinalCentroidVoxel> voxels;
  for (std::size_t index = 0; index < points.size(); ++index) {
    if (!points[index].head<3>().allFinite()) continue;
    const FinalCentroidVoxelKey key{
        static_cast<std::int64_t>(std::floor(points[index].x() * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(points[index].y() * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(points[index].z() * inverse_leaf))};
    FinalCentroidVoxel& voxel = voxels[key];
    voxel.sum += points[index].head<3>();
    ++voxel.count;
  }

  for (auto& [key, voxel] : voxels) {
    (void)key;
    if (voxel.count == 0) continue;
    voxel.sum /= static_cast<double>(voxel.count);
  }
  for (std::size_t index = 0; index < points.size(); ++index) {
    if (!points[index].head<3>().allFinite()) continue;
    const FinalCentroidVoxelKey key{
        static_cast<std::int64_t>(std::floor(points[index].x() * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(points[index].y() * inverse_leaf)),
        static_cast<std::int64_t>(std::floor(points[index].z() * inverse_leaf))};
    FinalCentroidVoxel& voxel = voxels.at(key);
    const double distance_sq =
        (points[index].head<3>() - voxel.sum).squaredNorm();
    if (distance_sq < voxel.representative_distance_sq) {
      voxel.representative = index;
      voxel.representative_distance_sq = distance_sq;
    }
  }

  std::vector<Eigen::Vector4d> representatives;
  representatives.reserve(voxels.size());
  for (const auto& [key, voxel] : voxels) {
    (void)key;
    Eigen::Vector4d point = points[voxel.representative];
    point.w() = 1.0;
    representatives.push_back(point);
  }

  auto cloud = std::make_shared<small_gicp::PointCloud>(representatives);
  auto tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(
      cloud);
  small_gicp::estimate_normals_covariances_omp(
      *cloud, *tree, num_neighbors, num_threads);
  return {cloud, tree};
}

std::vector<double> nearest_raw_intensity(
    const small_gicp::PointCloud& points,
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& raw) {
  pcl::KdTreeFLANN<pcl::PointXYZI> tree;
  tree.setInputCloud(raw);
  std::vector<double> features(points.size(), 0.0);
  std::vector<int> index(1);
  std::vector<float> distance(1);
  for (std::size_t i = 0; i < points.size(); ++i) {
    pcl::PointXYZI query;
    query.x = static_cast<float>(points.point(i).x());
    query.y = static_cast<float>(points.point(i).y());
    query.z = static_cast<float>(points.point(i).z());
    if (tree.nearestKSearch(query, 1, index, distance) == 1)
      features[i] = static_cast<double>((*raw)[index[0]].intensity);
  }
  return features;
}

#if defined(GCVO_MRFPN_SUPERFINE_TRANSLATION_ENDPOINT) || \
    defined(GCVO_MRFPN_NESTED_TAIL_TRANSLATION_ENDPOINT)
Run align_translation_endpoint(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    double local_support,
    double outlier_energy,
    bool nested_tail = false) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = initial;
  double lambda = 1.0e-3;
  int iterations = 0;
  bool converged = false;
  ConditionalSystem current;
  for (; iterations < 20 && !converged; ++iterations) {
    current = bilateral_system(
        fixed, moving, fixed_tree, moving_tree, transform, local_support,
        nested_tail ? 32 : 4, 1.0, 0.0, 0.0, outlier_energy,
        nullptr, nullptr, 0.05, false, false,
        nested_tail ? local_support * local_support
                    : std::numeric_limits<double>::infinity(),
        false, nested_tail ? 4 : 0);
    bool accepted = false;
    for (int inner = 0; inner < 10; ++inner) {
      const Eigen::Vector3d translation =
          (current.hessian.block<3, 3>(3, 3) +
           lambda * Eigen::Matrix3d::Identity())
              .ldlt()
              .solve(-current.gradient.tail<3>());
      if (!translation.allFinite()) break;
      Eigen::Matrix<double, 6, 1> delta =
          Eigen::Matrix<double, 6, 1>::Zero();
      delta.tail<3>() = translation;
      const Eigen::Isometry3d candidate =
          transform * small_gicp::se3_exp(delta);
      const ConditionalSystem trial = bilateral_system(
          fixed, moving, fixed_tree, moving_tree, candidate, local_support,
          nested_tail ? 32 : 4, 1.0, 0.0, 0.0, outlier_energy,
          nullptr, nullptr, 0.05, false, false,
          nested_tail ? local_support * local_support
                      : std::numeric_limits<double>::infinity(),
          false, nested_tail ? 4 : 0);
      if (trial.error <= current.error) {
        transform = candidate;
        current = trial;
        lambda /= 10.0;
        converged = translation.norm() < 1.0e-5;
        accepted = true;
        break;
      }
      lambda *= 10.0;
    }
    if (!accepted) break;
  }
  return {transform.matrix(), converged, iterations, current.queries,
          current.error};
}
#endif

#if defined(GCVO_MRFPN_CONTINUOUS_RADIUS_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_FINE_INTENSITY_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_INFORMATION_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_SUPERFINE_ROTATION_ANCHOR)
Run align_rotation_endpoint(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    double local_support,
    double outlier_energy,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = initial;
  double lambda = 1.0e-3;
  int iterations = 0;
  bool converged = false;
  ConditionalSystem current;
  for (; iterations < 20 && !converged; ++iterations) {
    current = bilateral_system(
        fixed, moving, fixed_tree, moving_tree, transform, local_support, 4,
        1.0, 0.0, 0.0, outlier_energy, fixed_features, moving_features, 0.05,
        false, false, std::numeric_limits<double>::infinity()
#ifdef GCVO_MRFPN_INFORMATION_ROTATION_ANCHOR
        , true
#endif
        );
    bool accepted = false;
    for (int inner = 0; inner < 10; ++inner) {
      const Eigen::Vector3d rotation =
          (current.hessian.block<3, 3>(0, 0) +
           lambda * Eigen::Matrix3d::Identity())
              .ldlt()
              .solve(-current.gradient.head<3>());
      if (!rotation.allFinite()) break;
      Eigen::Matrix<double, 6, 1> delta =
          Eigen::Matrix<double, 6, 1>::Zero();
      delta.head<3>() = rotation;
      const Eigen::Isometry3d candidate =
          transform * small_gicp::se3_exp(delta);
      const ConditionalSystem trial = bilateral_system(
          fixed, moving, fixed_tree, moving_tree, candidate, local_support, 4,
          1.0, 0.0, 0.0, outlier_energy, fixed_features, moving_features, 0.05,
          false, false, std::numeric_limits<double>::infinity()
#ifdef GCVO_MRFPN_INFORMATION_ROTATION_ANCHOR
          , true
#endif
          );
      if (trial.error <= current.error) {
        transform = candidate;
        current = trial;
        lambda /= 10.0;
        converged = rotation.norm() < 1.0e-5;
        accepted = true;
        break;
      }
      lambda *= 10.0;
    }
    if (!accepted) break;
  }
  return {transform.matrix(), converged, iterations, current.queries,
          current.error};
}
#endif

#ifdef GCVO_MRFPN_RGBD_FINITE_PATCH_DIFFERENTIAL
struct RgbdFinitePixelPatch {
  Eigen::Vector3d half_u = Eigen::Vector3d::Zero();
  Eigen::Vector3d half_v = Eigen::Vector3d::Zero();
  bool valid = false;
};

std::vector<RgbdFinitePixelPatch> make_rgbd_finite_pixel_patches(
    const small_gicp::PointCloud& geometric_source,
    double focal_x,
    double focal_y) {
  if (!(focal_x > 0.0) || !(focal_y > 0.0))
    throw std::invalid_argument("positive RGB-D focal lengths required");
  std::vector<RgbdFinitePixelPatch> patches(geometric_source.size());
  for (std::size_t index = 0; index < geometric_source.size(); ++index) {
    const Eigen::Vector3d point =
        geometric_source.point(index).head<3>();
    if (!(point.z() > 0.0)) continue;
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        geometric_source.cov(index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const Eigen::Matrix3d tangent_projector =
        Eigen::Matrix3d::Identity() - normal * normal.transpose();
    // The quadrature coordinates below live on [-1,1].  half_u/half_v are
    // therefore half of one back-projected pixel.  This is the exact finite
    // square whose covariance was used by the earlier 1/12 pixel-cell proxy;
    // the only new information is its pose-dependent posterior first moment.
    RgbdFinitePixelPatch& patch = patches[index];
    patch.half_u = 0.5 * tangent_projector *
        Eigen::Vector3d(point.z() / focal_x, 0.0, 0.0);
    patch.half_v = 0.5 * tangent_projector *
        Eigen::Vector3d(0.0, point.z() / focal_y, 0.0);
    patch.valid = patch.half_u.allFinite() && patch.half_v.allFinite();
  }
  return patches;
}

#ifdef GCVO_MRFPN_GEOMETRIC_FINITE_PATCH
std::vector<RgbdFinitePixelPatch> make_geometric_finite_patches(
    const small_gicp::PointCloud& geometric_source,
    const small_gicp::PointCloud& kernel_source,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree) {
  constexpr std::size_t kNeighbors = 10;
  if (geometric_source.size() != kernel_source.size())
    throw std::invalid_argument("finite-patch cloud size mismatch");
  std::vector<RgbdFinitePixelPatch> patches(geometric_source.size());
#pragma omp parallel for schedule(static)
  for (std::size_t index = 0; index < geometric_source.size(); ++index) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        geometric_source.cov(index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d eigenvalues = solver.eigenvalues();
    const Eigen::Vector3d tangent_u = solver.eigenvectors().col(1);
    const Eigen::Vector3d tangent_v = solver.eigenvectors().col(2);
    std::array<std::size_t, kNeighbors> indices{};
    std::array<double, kNeighbors> squared_distances{};
    const std::size_t count = tree.knn_search(
        geometric_source.point(index), kNeighbors, indices.data(),
        squared_distances.data());
    if (count < 3) continue;
    Eigen::Vector3d centroid = Eigen::Vector3d::Zero();
    for (std::size_t neighbor = 0; neighbor < count; ++neighbor)
      centroid += geometric_source.point(indices[neighbor]).head<3>();
    centroid /= static_cast<double>(count);
    Eigen::Matrix3d empirical = Eigen::Matrix3d::Zero();
    for (std::size_t neighbor = 0; neighbor < count; ++neighbor) {
      const Eigen::Vector3d delta =
          geometric_source.point(indices[neighbor]).head<3>() - centroid;
      empirical.noalias() += delta * delta.transpose();
    }
    empirical /= static_cast<double>(count);
    const Eigen::Matrix3d kernel_covariance =
        kernel_source.cov(index).block<3, 3>(0, 0);
    const double variance_u = std::max(0.0, std::min(
        tangent_u.dot(empirical * tangent_u),
        tangent_u.dot(kernel_covariance * tangent_u)));
    const double variance_v = std::max(0.0, std::min(
        tangent_v.dot(empirical * tangent_v),
        tangent_v.dot(kernel_covariance * tangent_v)));
    const double planarity = std::max(
        0.0, 1.0 - eigenvalues(0) / std::max(eigenvalues(1), 1.0e-12));
    RgbdFinitePixelPatch& patch = patches[index];
    // A uniform coordinate on [-width,width] has variance width^2/3.
    // These are exactly the continuous symmetric finite-patch widths used by
    // original J, reconstructed independently from each input frame.
    patch.half_u = tangent_u * std::sqrt(3.0 * variance_u) * planarity;
    patch.half_v = tangent_v * std::sqrt(3.0 * variance_v) * planarity;
    patch.valid = patch.half_u.allFinite() && patch.half_v.allFinite();
  }
  return patches;
}
#endif
struct FinitePatchPairSystem {
  double point_error = 0.0;
  double patch_error = 0.0;
  Eigen::Matrix<double, 6, 1> point_gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 1> patch_gradient =
      Eigen::Matrix<double, 6, 1>::Zero();
  Eigen::Matrix<double, 6, 6> patch_hessian =
      Eigen::Matrix<double, 6, 6>::Zero();
  bool valid = false;
};

FinitePatchPairSystem finite_pixel_patch_pair_system(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const std::vector<RgbdFinitePixelPatch>& fixed_patches,
    const std::vector<RgbdFinitePixelPatch>& moving_patches,
    const Eigen::Isometry3d& transform,
    std::size_t fixed_index,
    std::size_t moving_index,
    bool patch_on_fixed) {
  constexpr std::array<double, 5> kNodes{
      -0.9061798459386640, -0.5384693101056831, 0.0,
       0.5384693101056831,  0.9061798459386640};
  constexpr std::array<double, 5> kWeights{
      0.1184634425280945, 0.2393143352496832, 0.2844444444444444,
      0.2393143352496832, 0.1184634425280945};
  FinitePatchPairSystem result;
  const RgbdFinitePixelPatch& patch = patch_on_fixed
      ? fixed_patches[fixed_index]
      : moving_patches[moving_index];
  if (!patch.valid) return result;

  const Eigen::Vector3d moving_point =
      moving.point(moving_index).head<3>();
  const Eigen::Vector3d transformed =
      transform.linear() * moving_point + transform.translation();
  const Eigen::Vector3d center_residual =
      fixed.point(fixed_index).head<3>() - transformed;
  const Eigen::Matrix3d moving_covariance =
      moving.cov(moving_index).block<3, 3>(0, 0);
  const Eigen::Matrix3d covariance =
      fixed.cov(fixed_index).block<3, 3>(0, 0) +
      transform.linear() * moving_covariance * transform.linear().transpose();
  Eigen::LDLT<Eigen::Matrix3d> covariance_solver(covariance);
  if (covariance_solver.info() != Eigen::Success ||
      !covariance_solver.isPositive())
    return result;
  const Eigen::Matrix3d precision =
      covariance_solver.solve(Eigen::Matrix3d::Identity());
  if (!precision.allFinite()) return result;

  auto covariance_gradient = [&](const Eigen::Vector3d& residual) {
    Eigen::Matrix4d covariance4 = Eigen::Matrix4d::Zero();
    covariance4.block<3, 3>(0, 0) = moving_covariance;
    Eigen::Matrix4d precision4 = Eigen::Matrix4d::Zero();
    precision4.block<3, 3>(0, 0) = precision;
    Eigen::Vector4d residual4 = Eigen::Vector4d::Zero();
    residual4.head<3>() = residual;
    return rotated_covariance_energy_gradient(
        transform, covariance4, precision4, residual4);
  };
  auto node_system = [&](const Eigen::Vector3d& local_offset,
                         Eigen::Vector3d* residual,
                         Eigen::Matrix<double, 3, 6>* jacobian) {
    if (patch_on_fixed) {
      *residual = center_residual + local_offset;
      jacobian->block<3, 3>(0, 0) =
          transform.linear() * small_gicp::skew(moving_point);
    } else {
      *residual = center_residual - transform.linear() * local_offset;
      jacobian->block<3, 3>(0, 0) =
          transform.linear() * small_gicp::skew(moving_point + local_offset);
    }
    jacobian->block<3, 3>(0, 3) = -transform.linear();
  };

  Eigen::Matrix<double, 3, 6> center_jacobian;
  Eigen::Vector3d checked_center;
  node_system(Eigen::Vector3d::Zero(), &checked_center, &center_jacobian);
  result.point_error =
      0.5 * center_residual.dot(precision * center_residual);
  result.point_gradient =
      center_jacobian.transpose() * precision * center_residual;
  result.point_gradient.head<3>() += covariance_gradient(center_residual);

  std::array<double, 25> errors{};
  double minimum = std::numeric_limits<double>::infinity();
  for (std::size_t row = 0, item = 0; row < kNodes.size(); ++row) {
    for (std::size_t column = 0; column < kNodes.size(); ++column, ++item) {
      const Eigen::Vector3d offset =
          kNodes[row] * patch.half_u + kNodes[column] * patch.half_v;
      Eigen::Vector3d residual;
      Eigen::Matrix<double, 3, 6> jacobian;
      node_system(offset, &residual, &jacobian);
      errors[item] = 0.5 * residual.dot(precision * residual);
      minimum = std::min(minimum, errors[item]);
    }
  }
  double partition = 0.0;
  for (std::size_t row = 0, item = 0; row < kNodes.size(); ++row) {
    for (std::size_t column = 0; column < kNodes.size(); ++column, ++item) {
      const double weight = kWeights[row] * kWeights[column] *
          std::exp(-(errors[item] - minimum));
      const Eigen::Vector3d offset =
          kNodes[row] * patch.half_u + kNodes[column] * patch.half_v;
      Eigen::Vector3d residual;
      Eigen::Matrix<double, 3, 6> jacobian;
      node_system(offset, &residual, &jacobian);
      Eigen::Matrix<double, 6, 1> gradient =
          jacobian.transpose() * precision * residual;
      gradient.head<3>() += covariance_gradient(residual);
      partition += weight;
      result.patch_gradient.noalias() += weight * gradient;
      result.patch_hessian.noalias() +=
          weight * jacobian.transpose() * precision * jacobian;
    }
  }
  if (!(partition > 0.0) || !std::isfinite(partition)) return result;
  result.patch_error = minimum - std::log(partition);
  result.patch_gradient /= partition;
  result.patch_hessian /= partition;
  result.valid = result.patch_gradient.allFinite() &&
      result.patch_hessian.allFinite() && std::isfinite(result.patch_error);
  return result;
}

void accumulate_finite_pixel_patch_query(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const std::vector<RgbdFinitePixelPatch>& fixed_patches,
    const std::vector<RgbdFinitePixelPatch>& moving_patches,
    const Eigen::Isometry3d& transform,
    const std::vector<std::pair<std::size_t, std::size_t>>& pairs,
    bool patch_on_fixed,
    double outlier_energy,
    ConditionalSystem* system) {
  if (pairs.empty()) return;
  std::vector<FinitePatchPairSystem> pair_systems;
  pair_systems.reserve(pairs.size());
  double minimum = outlier_energy;
  for (const auto& [fixed_index, moving_index] : pairs) {
    const FinitePatchPairSystem pair = finite_pixel_patch_pair_system(
        fixed, moving, fixed_patches, moving_patches, transform,
        fixed_index, moving_index, patch_on_fixed);
    if (!pair.valid) continue;
    minimum = std::min(minimum, pair.point_error);
    pair_systems.push_back(pair);
  }
  if (pair_systems.empty()) return;
  double partition = std::isfinite(outlier_energy)
      ? std::exp(-(outlier_energy - minimum)) : 0.0;
  for (const FinitePatchPairSystem& pair : pair_systems)
    partition += std::exp(-(pair.point_error - minimum));
  if (!(partition > 0.0) || !std::isfinite(partition)) return;
  for (const FinitePatchPairSystem& pair : pair_systems) {
    const double probability =
        std::exp(-(pair.point_error - minimum)) / partition;
    system->gradient.noalias() += probability *
        (pair.patch_gradient - pair.point_gradient);
    system->hessian.noalias() += probability * pair.patch_hessian;
    system->error += probability *
        (pair.patch_error - pair.point_error);
  }
  ++system->queries;
}

ConditionalSystem finite_pixel_patch_differential_direction(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const std::vector<RgbdFinitePixelPatch>& fixed_patches,
    const std::vector<RgbdFinitePixelPatch>& moving_patches,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Isometry3d& transform,
    double maximum_correspondence_distance,
    int neighbors,
    double outlier_energy,
    bool query_moving) {
  const std::size_t query_count = query_moving ? moving.size() : fixed.size();
  std::vector<ConditionalSystem> query_systems(query_count);
  const double maximum_squared = maximum_correspondence_distance *
                                 maximum_correspondence_distance;
  const Eigen::Isometry3d inverse = transform.inverse();
#pragma omp parallel for schedule(static)
  for (std::size_t query_index = 0; query_index < query_count; ++query_index) {
    std::vector<std::size_t> indices(neighbors);
    std::vector<double> squared_distances(neighbors);
    const Eigen::Vector4d query = query_moving
        ? transform * moving.point(query_index)
        : inverse * fixed.point(query_index);
    const auto& tree = query_moving ? fixed_tree : moving_tree;
    const std::size_t count = tree.knn_search(
        query, neighbors, indices.data(), squared_distances.data());
    std::vector<std::pair<std::size_t, std::size_t>> pairs;
    pairs.reserve(count);
    for (std::size_t candidate = 0; candidate < count; ++candidate) {
      if (squared_distances[candidate] > maximum_squared) continue;
      if (query_moving)
        pairs.emplace_back(indices[candidate], query_index);
      else
        pairs.emplace_back(query_index, indices[candidate]);
    }
    accumulate_finite_pixel_patch_query(
        fixed, moving, fixed_patches, moving_patches, transform, pairs,
        query_moving, outlier_energy, &query_systems[query_index]);
  }
  ConditionalSystem result;
  for (const ConditionalSystem& query : query_systems) {
    result.hessian += query.hessian;
    result.gradient += query.gradient;
    result.error += query.error;
    result.queries += query.queries;
  }
  if (result.queries > 0) {
    const double inverse_count = 1.0 / static_cast<double>(result.queries);
    result.hessian *= inverse_count;
    result.gradient *= inverse_count;
    result.error *= inverse_count;
  }
  return result;
}

ConditionalSystem finite_pixel_patch_differential_system(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const std::vector<RgbdFinitePixelPatch>& fixed_patches,
    const std::vector<RgbdFinitePixelPatch>& moving_patches,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Isometry3d& transform,
    double maximum_correspondence_distance,
    int neighbors,
    double outlier_energy) {
  const ConditionalSystem forward = finite_pixel_patch_differential_direction(
      fixed, moving, fixed_patches, moving_patches, fixed_tree, moving_tree,
      transform, maximum_correspondence_distance, neighbors, outlier_energy,
      true);
  const ConditionalSystem reverse = finite_pixel_patch_differential_direction(
      fixed, moving, fixed_patches, moving_patches, fixed_tree, moving_tree,
      transform, maximum_correspondence_distance, neighbors, outlier_energy,
      false);
  ConditionalSystem result;
  result.hessian = 0.5 * (forward.hessian + reverse.hessian);
  result.gradient = 0.5 * (forward.gradient + reverse.gradient);
  result.error = 0.5 * (forward.error + reverse.error);
  result.queries = forward.queries + reverse.queries;
  return result;
}

Run profiled_rgbd_finite_patch_rotation_step(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const std::vector<RgbdFinitePixelPatch>& fixed_patches,
    const std::vector<RgbdFinitePixelPatch>& moving_patches,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    double local_support,
    double outlier_energy) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = initial;
  const ConditionalSystem system = finite_pixel_patch_differential_system(
      fixed, moving, fixed_patches, moving_patches, fixed_tree, moving_tree,
      transform, local_support, 4, outlier_energy);
  const Eigen::Matrix3d h_rr = system.hessian.block<3, 3>(0, 0);
  const Eigen::Matrix3d h_rt = system.hessian.block<3, 3>(0, 3);
  const Eigen::Matrix3d h_tt = system.hessian.block<3, 3>(3, 3);
  const Eigen::Vector3d g_r = system.gradient.head<3>();
  const Eigen::Vector3d g_t = system.gradient.tail<3>();
  Eigen::LDLT<Eigen::Matrix3d> translation_solver(h_tt);
  if (translation_solver.info() != Eigen::Success)
    return {initial, false, 0, system.queries, system.error};
  const Eigen::Matrix3d profiled_hessian =
      h_rr - h_rt * translation_solver.solve(h_rt.transpose());
  const Eigen::Vector3d profiled_gradient =
      g_r - h_rt * translation_solver.solve(g_t);
  Eigen::LDLT<Eigen::Matrix3d> rotation_solver(profiled_hessian);
  if (rotation_solver.info() != Eigen::Success)
    return {initial, false, 0, system.queries, system.error};
  Eigen::Vector3d rotation = rotation_solver.solve(-profiled_gradient);
  if (!rotation.allFinite())
    return {initial, false, 0, system.queries, system.error};
  constexpr double kRotationTrustRadius = 0.25 * M_PI / 180.0;
  const double raw_norm = rotation.norm();
  const double trust_scale = raw_norm > kRotationTrustRadius
      ? kRotationTrustRadius / raw_norm : 1.0;
  rotation *= trust_scale;
  Eigen::Matrix<double, 6, 1> delta =
      Eigen::Matrix<double, 6, 1>::Zero();
  delta.head<3>() = rotation;
  const Eigen::Isometry3d candidate =
      transform * small_gicp::se3_exp(delta);
  std::cout << std::setprecision(17) << "RGBD_FINITE_PATCH_DIFFERENTIAL "
            << system.error << ' ' << system.queries << ' '
            << system.gradient.transpose() << '\n';
  std::cout << std::setprecision(17) << "RGBD_PIXEL_PROFILE_STEP "
            << trust_scale << ' ' << raw_norm << ' ' << rotation.transpose()
            << ' ' << profiled_gradient.transpose() << '\n';
  return {candidate.matrix(), true, 1, system.queries, system.error};
}
#endif

#ifdef GCVO_MRFPN_FINE_RGBD_PIXEL_ROTATION_PROFILE
#ifdef GCVO_MRFPN_RGBD_EXACT_POSTERIOR_TRUST_REGION
struct RotationTrustRegionStep {
  Eigen::Vector3d delta = Eigen::Vector3d::Zero();
  double multiplier = 0.0;
  bool boundary = false;
  bool valid = false;
};

RotationTrustRegionStep solve_rotation_trust_region(
    const Eigen::Matrix3d& input_hessian,
    const Eigen::Vector3d& gradient,
    double radius) {
  RotationTrustRegionStep result;
  const Eigen::Matrix3d hessian =
      0.5 * (input_hessian + input_hessian.transpose());
  if (!(radius > 0.0) || !hessian.allFinite() || !gradient.allFinite())
    return result;
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> decomposition(hessian);
  if (decomposition.info() != Eigen::Success) return result;
  const Eigen::Vector3d eigenvalues = decomposition.eigenvalues();
  const Eigen::Matrix3d eigenvectors = decomposition.eigenvectors();
  const Eigen::Vector3d projected_gradient =
      eigenvectors.transpose() * gradient;
  const double spectral_scale = std::max(
      1.0, eigenvalues.cwiseAbs().maxCoeff());
  const double spectral_tolerance = 1.0e-12 * spectral_scale;
  const double gradient_tolerance =
      1.0e-12 * std::max(1.0, projected_gradient.norm());

  auto coordinates = [&](double multiplier, bool* singular) {
    Eigen::Vector3d values = Eigen::Vector3d::Zero();
    *singular = false;
    for (int index = 0; index < 3; ++index) {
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
    const Eigen::Vector3d unconstrained = coordinates(0.0, &singular);
    if (!singular && unconstrained.norm() <= radius) {
      result.delta = eigenvectors * unconstrained;
      result.valid = result.delta.allFinite();
      return result;
    }
  }

  const double lower = std::max(0.0, -eigenvalues[0]);
  bool lower_singular = false;
  Eigen::Vector3d lower_coordinates =
      coordinates(lower, &lower_singular);
  const double lower_norm = lower_singular
      ? std::numeric_limits<double>::infinity()
      : lower_coordinates.norm();
  if (lower > 0.0 && !lower_singular && lower_norm <= radius) {
    int hard_index = 0;
    while (hard_index < 3 &&
           std::abs(eigenvalues[hard_index] + lower) > spectral_tolerance)
      ++hard_index;
    if (hard_index < 3) {
      const double hard_length = std::sqrt(std::max(
          0.0, radius * radius - lower_norm * lower_norm));
      // Choose the sign that gives the smaller linear term.
      const double sign = projected_gradient[hard_index] > 0.0 ? -1.0 : 1.0;
      lower_coordinates[hard_index] += sign * hard_length;
      result.delta = eigenvectors * lower_coordinates;
      result.multiplier = lower;
      result.boundary = true;
      result.valid = result.delta.allFinite();
      return result;
    }
  }

  double upper = lower + std::max(1.0e-9, 1.0e-6 * spectral_scale);
  for (int expansion = 0; expansion < 80; ++expansion) {
    bool singular = false;
    const Eigen::Vector3d values = coordinates(upper, &singular);
    if (!singular && values.norm() <= radius) break;
    upper = lower + 2.0 * (upper - lower);
  }
  bool upper_singular = false;
  Eigen::Vector3d upper_coordinates = coordinates(upper, &upper_singular);
  if (upper_singular || upper_coordinates.norm() > radius) return result;
  double left = lower;
  double right = upper;
  for (int iteration = 0; iteration < 80; ++iteration) {
    const double middle = 0.5 * (left + right);
    bool singular = false;
    const Eigen::Vector3d values = coordinates(middle, &singular);
    if (singular || values.norm() > radius)
      left = middle;
    else {
      right = middle;
      upper_coordinates = values;
    }
  }
  result.delta = eigenvectors * upper_coordinates;
  result.multiplier = right;
  result.boundary = true;
  result.valid = result.delta.allFinite();
  return result;
}
#endif

Run profiled_rgbd_pixel_rotation_step(
    const small_gicp::PointCloud& fixed,
    const small_gicp::PointCloud& moving,
    const small_gicp::PointCloud& responsibility_fixed,
    const small_gicp::PointCloud& responsibility_moving,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_tree,
    const Eigen::Matrix4d& initial,
    double local_support,
    double outlier_energy,
    const std::vector<double>* fixed_features = nullptr,
    const std::vector<double>* moving_features = nullptr) {
#ifdef GCVO_MRFPN_RGBD_PROFILE_TIMING
  const auto profile_started = std::chrono::steady_clock::now();
#endif
#ifdef GCVO_MRFPN_RGBD_DIFFERENTIAL_COVARIANCE_GRADIENT
  constexpr bool kProfileRotatedCovarianceGradient = true;
#else
  constexpr bool kProfileRotatedCovarianceGradient = false;
#endif
#ifdef GCVO_MRFPN_RGBD_EXACT_POSTERIOR_CURVATURE
  constexpr bool kProfilePosteriorCurvature = true;
#else
  constexpr bool kProfilePosteriorCurvature = false;
#endif
#ifdef GCVO_RGB_PACKED_FEATURE_DISTANCE
  constexpr double kProfileFeatureLength = 0.1;
#else
  constexpr double kProfileFeatureLength = 0.05;
#endif
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = initial;
  const ConditionalSystem current = bilateral_system(
      fixed, moving, fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      fixed_features, moving_features, kProfileFeatureLength,
      kProfilePosteriorCurvature,
      kProfileRotatedCovarianceGradient,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
#ifdef GCVO_MRFPN_RGBD_PIXEL_NORMALIZED_SCORE
      , true
#else
      , false
#endif
#ifdef GCVO_MRFPN_RGBD_FROZEN_RESPONSIBILITY
      , &responsibility_fixed, &responsibility_moving
#endif
      );
#ifdef GCVO_MRFPN_RGBD_COVARIANCE_PATH_RK2_SCORE
  // Explicit Lie-group midpoint integration of the anchored covariance
  // homotopy.  The anchor equation is g_alpha(T_alpha)=g_0(T_0), so its
  // right-trivialised tangent is -H_alpha^{-1} partial_alpha g_alpha.
#ifdef GCVO_MRFPN_RGBD_COVARIANCE_PATH_INCREMENT
  constexpr double kCovariancePathIncrement =
      GCVO_MRFPN_RGBD_COVARIANCE_PATH_INCREMENT;
#else
  constexpr double kCovariancePathIncrement = 1.0e-3;
#endif
  auto interpolate_covariances = [&](double alpha) {
    small_gicp::PointCloud path_fixed = responsibility_fixed;
    small_gicp::PointCloud path_moving = responsibility_moving;
    for (std::size_t index = 0; index < path_fixed.size(); ++index)
      path_fixed.cov(index) = responsibility_fixed.cov(index) + alpha *
          (fixed.cov(index) - responsibility_fixed.cov(index));
    for (std::size_t index = 0; index < path_moving.size(); ++index)
      path_moving.cov(index) = responsibility_moving.cov(index) + alpha *
          (moving.cov(index) - responsibility_moving.cov(index));
    return std::make_pair(std::move(path_fixed), std::move(path_moving));
  };
  auto evaluate_path = [&](double alpha,
                           const Eigen::Isometry3d& path_transform) {
    auto base_clouds = interpolate_covariances(alpha);
    auto increment_clouds = interpolate_covariances(
        alpha + kCovariancePathIncrement);
    const ConditionalSystem base_system = bilateral_system(
        base_clouds.first, base_clouds.second,
        fixed_tree, moving_tree, path_transform, local_support, 4,
        1.0, 0.0, 0.0, outlier_energy,
        fixed_features, moving_features, kProfileFeatureLength, false,
        kProfileRotatedCovarianceGradient,
        std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
        , nullptr
#endif
        );
    const ConditionalSystem increment_system = bilateral_system(
        increment_clouds.first, increment_clouds.second,
        fixed_tree, moving_tree, path_transform, local_support, 4,
        1.0, 0.0, 0.0, outlier_energy,
        fixed_features, moving_features, kProfileFeatureLength, false,
        kProfileRotatedCovarianceGradient,
        std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
        , nullptr
#endif
        );
    ConditionalSystem derivative = base_system;
    derivative.gradient =
        (increment_system.gradient - base_system.gradient) /
        kCovariancePathIncrement;
    return derivative;
  };
  auto profiled_rotation = [&](const ConditionalSystem& system)
      -> Eigen::Vector3d {
    const Eigen::Matrix3d h_rr = system.hessian.block<3, 3>(0, 0);
    const Eigen::Matrix3d h_rt = system.hessian.block<3, 3>(0, 3);
    const Eigen::Matrix3d h_tt = system.hessian.block<3, 3>(3, 3);
    const Eigen::Vector3d g_r = system.gradient.head<3>();
    const Eigen::Vector3d g_t = system.gradient.tail<3>();
    Eigen::LDLT<Eigen::Matrix3d> translation_solver(h_tt);
    if (translation_solver.info() != Eigen::Success)
      return Eigen::Vector3d::Zero();
    const Eigen::Matrix3d schur =
        h_rr - h_rt * translation_solver.solve(h_rt.transpose());
    const Eigen::Vector3d gradient =
        g_r - h_rt * translation_solver.solve(g_t);
    Eigen::LDLT<Eigen::Matrix3d> rotation_solver(schur);
    if (rotation_solver.info() != Eigen::Success)
      return Eigen::Vector3d::Zero();
    Eigen::Vector3d step = rotation_solver.solve(-gradient);
    if (!step.allFinite()) return Eigen::Vector3d::Zero();
    constexpr double radius = 0.25 * M_PI / 180.0;
    if (step.norm() > radius) step *= radius / step.norm();
    return step;
  };
  const ConditionalSystem covariance_path_initial =
      evaluate_path(0.0, transform);
  const Eigen::Vector3d initial_path_rotation =
      profiled_rotation(covariance_path_initial);
  Eigen::Matrix<double, 6, 1> half_delta =
      Eigen::Matrix<double, 6, 1>::Zero();
  half_delta.head<3>() = 0.5 * initial_path_rotation;
#ifdef GCVO_MRFPN_RGBD_COVARIANCE_PATH_RK2_FULL_SE3
  const Eigen::Matrix3d initial_h_rt =
      covariance_path_initial.hessian.block<3, 3>(0, 3);
  const Eigen::Matrix3d initial_h_tt =
      covariance_path_initial.hessian.block<3, 3>(3, 3);
  const Eigen::Vector3d initial_g_t =
      covariance_path_initial.gradient.tail<3>();
  Eigen::LDLT<Eigen::Matrix3d> initial_translation_solver(initial_h_tt);
  if (initial_translation_solver.info() == Eigen::Success) {
    const Eigen::Vector3d initial_path_translation =
        initial_translation_solver.solve(
            -initial_g_t - initial_h_rt.transpose() * initial_path_rotation);
    if (initial_path_translation.allFinite())
      half_delta.tail<3>() = 0.5 * initial_path_translation;
  }
#endif
  const Eigen::Isometry3d midpoint_transform =
      transform * small_gicp::se3_exp(half_delta);
  const ConditionalSystem covariance_path_base =
      evaluate_path(0.5, midpoint_transform);
  const Eigen::Matrix<double, 6, 1> score_gradient =
      covariance_path_base.gradient;
  std::cout << std::setprecision(17) << "RGBD_COVARIANCE_PATH_RK2_SCORE ";
  for (int index = 0; index < 3; ++index)
    std::cout << initial_path_rotation(index) << ' ';
  for (int index = 0; index < 6; ++index)
    std::cout << score_gradient(index) << (index == 5 ? '\n' : ' ');
#elif defined(GCVO_MRFPN_RGBD_COVARIANCE_PATH_TANGENT_SCORE) || \
    defined(GCVO_MRFPN_RGBD_COVARIANCE_PATH_MIDPOINT_SCORE)
  // First variation along the covariance path from the point footprint to
  // the RGB-D footprint.  Unlike a finite endpoint subtraction, this total
  // derivative includes direct precision and posterior-responsibility
  // response at one common base posterior, where their cancellation is
  // mathematically coupled.  The small forward increment is used only to
  // verify the path derivative prototype; an analytic reduction can replace
  // it without changing the estimating equation.
#ifdef GCVO_MRFPN_RGBD_COVARIANCE_PATH_INCREMENT
  constexpr double kCovariancePathIncrement =
      GCVO_MRFPN_RGBD_COVARIANCE_PATH_INCREMENT;
#else
  constexpr double kCovariancePathIncrement = 1.0e-3;
#endif
#ifdef GCVO_MRFPN_RGBD_COVARIANCE_PATH_MIDPOINT_SCORE
  constexpr double kCovariancePathBase = 0.5;
#else
  constexpr double kCovariancePathBase = 0.0;
#endif
  small_gicp::PointCloud covariance_path_base_fixed = responsibility_fixed;
  small_gicp::PointCloud covariance_path_base_moving = responsibility_moving;
  small_gicp::PointCloud covariance_path_fixed = responsibility_fixed;
  small_gicp::PointCloud covariance_path_moving = responsibility_moving;
  for (std::size_t index = 0; index < covariance_path_fixed.size(); ++index)
  {
    const Eigen::Matrix4d covariance_delta =
        fixed.cov(index) - responsibility_fixed.cov(index);
    covariance_path_base_fixed.cov(index) =
        responsibility_fixed.cov(index) +
        kCovariancePathBase * covariance_delta;
    covariance_path_fixed.cov(index) =
        responsibility_fixed.cov(index) +
        (kCovariancePathBase + kCovariancePathIncrement) * covariance_delta;
  }
  for (std::size_t index = 0; index < covariance_path_moving.size(); ++index)
  {
    const Eigen::Matrix4d covariance_delta =
        moving.cov(index) - responsibility_moving.cov(index);
    covariance_path_base_moving.cov(index) =
        responsibility_moving.cov(index) +
        kCovariancePathBase * covariance_delta;
    covariance_path_moving.cov(index) =
        responsibility_moving.cov(index) +
        (kCovariancePathBase + kCovariancePathIncrement) * covariance_delta;
  }
  const ConditionalSystem covariance_path_base = bilateral_system(
      covariance_path_base_fixed, covariance_path_base_moving,
      fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      fixed_features, moving_features, kProfileFeatureLength, false,
      kProfileRotatedCovarianceGradient,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
      );
  const ConditionalSystem covariance_path_increment = bilateral_system(
      covariance_path_fixed, covariance_path_moving,
      fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      fixed_features, moving_features, kProfileFeatureLength, false,
      kProfileRotatedCovarianceGradient,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
      );
  const Eigen::Matrix<double, 6, 1> score_gradient =
      (covariance_path_increment.gradient - covariance_path_base.gradient) /
      kCovariancePathIncrement;
  std::cout << std::setprecision(17) << "RGBD_COVARIANCE_PATH_TANGENT_SCORE";
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << covariance_path_increment.gradient(index);
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << covariance_path_base.gradient(index);
  std::cout << '\n';
#elif defined(GCVO_MRFPN_RGBD_RESPONSIBILITY_RESPONSE_SCORE)
  // Posterior-response score.  Hold the pixel residual force/precision fixed
  // and retain only the change caused by replacing the point-model
  // conditional responsibilities with pixel-model responsibilities.  This
  // isolates association response from the common-posterior precision force.
  const ConditionalSystem common_posterior_pixel = bilateral_system(
      fixed, moving, fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      fixed_features, moving_features, kProfileFeatureLength, false,
      kProfileRotatedCovarianceGradient,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
      , false, &responsibility_fixed, &responsibility_moving);
  const Eigen::Matrix<double, 6, 1> score_gradient =
      current.gradient - common_posterior_pixel.gradient;
  std::cout << std::setprecision(17)
            << "RGBD_PIXEL_RESPONSIBILITY_RESPONSE_SCORE";
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << current.gradient(index);
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << common_posterior_pixel.gradient(index);
  std::cout << '\n';
#elif defined(GCVO_MRFPN_RGBD_DIFFERENTIAL_SCORE)
  // Control-variate score: the caller's base estimate has already consumed
  // the ordinary point-model force.  On identical points, support and pose,
  // retain only the innovation caused by replacing the point covariance with
  // the calibrated RGB-D pixel footprint.  The positive pixel curvature is
  // kept as the local metric; this avoids solving an indefinite Hessian
  // difference while removing the common first-order force.
  const ConditionalSystem point_reference = bilateral_system(
      responsibility_fixed, responsibility_moving,
      fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      fixed_features, moving_features, kProfileFeatureLength, false,
      kProfileRotatedCovarianceGradient,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
      );
  const Eigen::Matrix<double, 6, 1> score_gradient =
      current.gradient - point_reference.gradient;
  std::cout << std::setprecision(17) << "RGBD_PIXEL_DIFFERENTIAL_SCORE";
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << current.gradient(index);
  for (int index = 0; index < 6; ++index)
    std::cout << ' ' << point_reference.gradient(index);
  std::cout << '\n';
#else
  const Eigen::Matrix<double, 6, 1>& score_gradient = current.gradient;
#endif
#ifdef GCVO_MRFPN_RGBD_PIXEL_DIRECTION_AUDIT
  const ConditionalSystem forward = conditional_direction(
      fixed, moving, fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy, true);
  const ConditionalSystem reverse = conditional_direction(
      fixed, moving, fixed_tree, moving_tree, transform, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy, false);
  auto print_profiled_direction = [](const char* name,
                                     const ConditionalSystem& system) {
    const Eigen::Matrix3d h_rr = system.hessian.block<3, 3>(0, 0);
    const Eigen::Matrix3d h_rt = system.hessian.block<3, 3>(0, 3);
    const Eigen::Matrix3d h_tt = system.hessian.block<3, 3>(3, 3);
    const Eigen::Vector3d g_r = system.gradient.head<3>();
    const Eigen::Vector3d g_t = system.gradient.tail<3>();
    Eigen::LDLT<Eigen::Matrix3d> translation_solver(h_tt);
    Eigen::Matrix3d profiled_hessian = Eigen::Matrix3d::Zero();
    Eigen::Vector3d profiled_gradient = Eigen::Vector3d::Zero();
    Eigen::Vector3d raw_rotation = Eigen::Vector3d::Zero();
    bool valid = translation_solver.info() == Eigen::Success;
    if (valid) {
      profiled_hessian =
          h_rr - h_rt * translation_solver.solve(h_rt.transpose());
      profiled_gradient = g_r - h_rt * translation_solver.solve(g_t);
      Eigen::LDLT<Eigen::Matrix3d> rotation_solver(profiled_hessian);
      valid = rotation_solver.info() == Eigen::Success;
      if (valid) {
        raw_rotation = rotation_solver.solve(-profiled_gradient);
        valid = raw_rotation.allFinite();
      }
    }
    std::cout << std::setprecision(17) << "RGBD_PIXEL_DIRECTION_SYSTEM "
              << name << ' ' << valid << ' ' << system.queries << ' '
              << profiled_gradient.transpose();
    for (int row = 0; row < 3; ++row)
      for (int column = 0; column < 3; ++column)
        std::cout << ' ' << profiled_hessian(row, column);
    std::cout << ' ' << raw_rotation.transpose() << '\n';
  };
  print_profiled_direction("FORWARD", forward);
  print_profiled_direction("REVERSE", reverse);
#endif
#if defined(GCVO_MRFPN_RGBD_COVARIANCE_PATH_RK2_SCORE) || \
    defined(GCVO_MRFPN_RGBD_COVARIANCE_PATH_TANGENT_SCORE) || \
    defined(GCVO_MRFPN_RGBD_COVARIANCE_PATH_MIDPOINT_SCORE)
  const Eigen::Matrix<double, 6, 6>& score_hessian =
      covariance_path_base.hessian;
#elif defined(GCVO_MRFPN_RGBD_DIFFERENTIAL_POINT_CURVATURE)
  const Eigen::Matrix<double, 6, 6>& score_hessian =
      point_reference.hessian;
#else
  const Eigen::Matrix<double, 6, 6>& score_hessian = current.hessian;
#endif
  const Eigen::Matrix3d h_rr = score_hessian.block<3, 3>(0, 0);
  const Eigen::Matrix3d h_rt = score_hessian.block<3, 3>(0, 3);
  const Eigen::Matrix3d h_tt = score_hessian.block<3, 3>(3, 3);
  const Eigen::Vector3d g_r = score_gradient.head<3>();
  const Eigen::Vector3d g_t = score_gradient.tail<3>();
  Eigen::LDLT<Eigen::Matrix3d> translation_solver(h_tt);
  if (translation_solver.info() != Eigen::Success)
    return {initial, false, 0, current.queries, current.error};
#ifdef GCVO_MRFPN_RGBD_EXACT_POSTERIOR_TRUST_REGION
  Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> translation_spectrum(
      0.5 * (h_tt + h_tt.transpose()));
  if (translation_spectrum.info() != Eigen::Success ||
      translation_spectrum.eigenvalues().minCoeff() <=
          1.0e-12 * std::max(1.0, h_tt.norm())) {
    std::cout << "RGBD_PIXEL_POSTERIOR_TRUST_REJECT translation_block\n";
    std::cout << "RGBD_PIXEL_PROFILE_STEP 1 0 0 0 0 0 0 0\n";
    return {initial, false, 0, current.queries, current.error};
  }
#endif
  const Eigen::Matrix3d profiled_hessian =
      h_rr - h_rt * translation_solver.solve(h_rt.transpose());
  const Eigen::Vector3d profiled_gradient =
      g_r - h_rt * translation_solver.solve(g_t);
  Eigen::Vector3d rotation = Eigen::Vector3d::Zero();
  constexpr double kRotationTrustRadius = 0.25 * M_PI / 180.0;
#ifdef GCVO_MRFPN_RGBD_EXACT_POSTERIOR_TRUST_REGION
  const RotationTrustRegionStep rotation_trust = solve_rotation_trust_region(
      profiled_hessian, profiled_gradient, kRotationTrustRadius);
  if (!rotation_trust.valid) {
    std::cout << "RGBD_PIXEL_POSTERIOR_TRUST_REJECT rotation_subproblem\n";
    std::cout << std::setprecision(17)
              << "RGBD_PIXEL_PROFILE_STEP 1 0 0 0 0 "
              << profiled_gradient.transpose() << '\n';
    return {initial, false, 0, current.queries, current.error};
  }
  rotation = rotation_trust.delta;
  const double norm = rotation.norm();
  const double trust_scale = rotation_trust.boundary ? 0.0 : 1.0;
  std::cout << std::setprecision(17) << "RGBD_PIXEL_POSTERIOR_TRUST "
            << rotation_trust.boundary << ' '
            << rotation_trust.multiplier << ' '
            << translation_spectrum.eigenvalues().minCoeff() << '\n';
#else
  Eigen::LDLT<Eigen::Matrix3d> rotation_solver(profiled_hessian);
  if (rotation_solver.info() != Eigen::Success)
    return {initial, false, 0, current.queries, current.error};
  rotation = rotation_solver.solve(-profiled_gradient);
  if (!rotation.allFinite())
    return {initial, false, 0, current.queries, current.error};
#ifdef GCVO_MRFPN_RGBD_INVERSE_SYMMETRIC_PROFILE
  const Eigen::Isometry3d inverse_transform = transform.inverse();
  const ConditionalSystem swapped = bilateral_system(
      moving, fixed, moving_tree, fixed_tree, inverse_transform,
      local_support, 4, 1.0, 0.0, 0.0, outlier_energy);
  const Eigen::Matrix3d swapped_h_rr =
      swapped.hessian.block<3, 3>(0, 0);
  const Eigen::Matrix3d swapped_h_rt =
      swapped.hessian.block<3, 3>(0, 3);
  const Eigen::Matrix3d swapped_h_tt =
      swapped.hessian.block<3, 3>(3, 3);
  const Eigen::Vector3d swapped_g_r = swapped.gradient.head<3>();
  const Eigen::Vector3d swapped_g_t = swapped.gradient.tail<3>();
  Eigen::LDLT<Eigen::Matrix3d> swapped_translation_solver(swapped_h_tt);
  if (swapped_translation_solver.info() != Eigen::Success)
    return {initial, false, 0, current.queries, current.error};
  const Eigen::Matrix3d swapped_profiled_hessian =
      swapped_h_rr - swapped_h_rt * swapped_translation_solver.solve(
          swapped_h_rt.transpose());
  const Eigen::Vector3d swapped_profiled_gradient =
      swapped_g_r - swapped_h_rt * swapped_translation_solver.solve(
          swapped_g_t);
  Eigen::LDLT<Eigen::Matrix3d> swapped_rotation_solver(
      swapped_profiled_hessian);
  if (swapped_rotation_solver.info() != Eigen::Success)
    return {initial, false, 0, current.queries, current.error};
  const Eigen::Vector3d swapped_rotation =
      swapped_rotation_solver.solve(-swapped_profiled_gradient);
  if (!swapped_rotation.allFinite())
    return {initial, false, 0, current.queries, current.error};
  const Eigen::Vector3d mapped_swapped_rotation =
      -transform.linear().transpose() * swapped_rotation;
  const double inverse_disagreement =
      (rotation - mapped_swapped_rotation).norm();
  rotation = 0.5 * (rotation + mapped_swapped_rotation);
  std::cout << std::setprecision(17) << "RGBD_PIXEL_INVERSE_SYMMETRY "
            << inverse_disagreement << ' '
            << mapped_swapped_rotation.transpose() << '\n';
#endif
  const double norm = rotation.norm();
  const double trust_scale = norm > kRotationTrustRadius
      ? kRotationTrustRadius / norm : 1.0;
  rotation *= trust_scale;
#endif
  Eigen::Matrix<double, 6, 1> delta =
      Eigen::Matrix<double, 6, 1>::Zero();
  delta.head<3>() = rotation;
#ifdef GCVO_MRFPN_RGBD_APPLY_PROFILED_TRANSLATION
  delta.tail<3>() = translation_solver.solve(
      -g_t - h_rt.transpose() * rotation);
  if (!delta.tail<3>().allFinite())
    return {initial, false, 0, current.queries, current.error};
#endif
  Eigen::Isometry3d candidate = transform * small_gicp::se3_exp(delta);
#ifdef GCVO_MRFPN_RGBD_POINT_TRANSLATION_AFTER_ROTATION
  // Gauss-Seidel block step: after the sampling-footprint innovation has
  // corrected rotation, let the original geometric point model determine
  // translation at that fixed rotation.  Limit one update to the intrinsic
  // point spacing (local_support / 14), rather than the much wider support.
  const ConditionalSystem point_after_rotation = bilateral_system(
      responsibility_fixed, responsibility_moving,
      fixed_tree, moving_tree, candidate, local_support, 4,
      1.0, 0.0, 0.0, outlier_energy,
      nullptr, nullptr, 0.05, false, false,
      std::numeric_limits<double>::infinity(), false, 0
#ifdef GCVO_FPN_INTRINSIC_TRUST_REGION
      , nullptr
#endif
      );
  const Eigen::Matrix3d point_h_tt =
      point_after_rotation.hessian.block<3, 3>(3, 3);
  const Eigen::Vector3d point_g_t =
      point_after_rotation.gradient.tail<3>();
  Eigen::LDLT<Eigen::Matrix3d> point_translation_solver(point_h_tt);
  if (point_translation_solver.info() == Eigen::Success) {
    Eigen::Vector3d point_translation =
        point_translation_solver.solve(-point_g_t);
    if (point_translation.allFinite()) {
      const double raw_translation_norm = point_translation.norm();
      const double translation_trust_radius = local_support / 14.0;
      const double translation_trust_scale =
          raw_translation_norm > translation_trust_radius
              ? translation_trust_radius / raw_translation_norm
              : 1.0;
      point_translation *= translation_trust_scale;
      Eigen::Matrix<double, 6, 1> translation_delta =
          Eigen::Matrix<double, 6, 1>::Zero();
      translation_delta.tail<3>() = point_translation;
      candidate = candidate * small_gicp::se3_exp(translation_delta);
      std::cout << std::setprecision(17)
                << "RGBD_POINT_TRANSLATION_STEP "
                << translation_trust_scale << ' ' << raw_translation_norm
                << ' ' << point_translation.transpose() << ' '
                << point_g_t.transpose() << '\n';
    }
  }
#endif
  std::cout << std::setprecision(17) << "RGBD_PIXEL_PROFILE_STEP "
            << trust_scale << ' ' << norm << ' ' << rotation.transpose()
            << ' ' << profiled_gradient.transpose() << '\n';
#ifdef GCVO_MRFPN_RGBD_PROFILE_TIMING
  const double profile_seconds = std::chrono::duration<double>(
      std::chrono::steady_clock::now() - profile_started).count();
  std::cout << std::setprecision(17) << "RGBD_PROFILE_SECONDS "
            << profile_seconds << '\n';
#endif
  return {candidate.matrix(), true, 1, current.queries, current.error};
}
#endif

#if defined(GCVO_MRFPN_JOINT_SCALE_ENDPOINT) || \
    defined(GCVO_MRFPN_JOINT_SCALE_TRANSITION)
ConditionalSystem joint_scale_endpoint_system(
    const small_gicp::PointCloud& fixed_medium,
    const small_gicp::PointCloud& moving_medium,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_medium_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_medium_tree,
    const small_gicp::PointCloud& fixed_fine,
    const small_gicp::PointCloud& moving_fine,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_fine_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_fine_tree,
    const Eigen::Isometry3d& transform,
    double local_support,
    double outlier_energy) {
  const ConditionalSystem medium = bilateral_system(
      fixed_medium, moving_medium, fixed_medium_tree, moving_medium_tree,
      transform, std::numeric_limits<double>::infinity(), 16, 1.0, 0.01,
      0.0, outlier_energy);
  const ConditionalSystem fine = bilateral_system(
      fixed_fine, moving_fine, fixed_fine_tree, moving_fine_tree, transform,
      local_support, 4, 1.0, 0.0, 0.0, outlier_energy);
  ConditionalSystem result;
  result.hessian = 0.5 * (medium.hessian + fine.hessian);
  result.gradient = 0.5 * (medium.gradient + fine.gradient);
  result.error = 0.5 * (medium.error + fine.error);
  result.queries = medium.queries + fine.queries;
  return result;
}

Run align_joint_scale_endpoint(
    const small_gicp::PointCloud& fixed_medium,
    const small_gicp::PointCloud& moving_medium,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_medium_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_medium_tree,
    const small_gicp::PointCloud& fixed_fine,
    const small_gicp::PointCloud& moving_fine,
    const small_gicp::KdTree<small_gicp::PointCloud>& fixed_fine_tree,
    const small_gicp::KdTree<small_gicp::PointCloud>& moving_fine_tree,
    const Eigen::Matrix4d& initial,
    double local_support,
    double outlier_energy) {
  Eigen::Isometry3d transform = Eigen::Isometry3d::Identity();
  transform.matrix() = initial;
  double lambda = 1.0e-3;
  int iterations = 0;
  bool converged = false;
  ConditionalSystem current;
  for (; iterations < 20 && !converged; ++iterations) {
    current = joint_scale_endpoint_system(
        fixed_medium, moving_medium, fixed_medium_tree, moving_medium_tree,
        fixed_fine, moving_fine, fixed_fine_tree, moving_fine_tree, transform,
        local_support, outlier_energy);
    bool accepted = false;
    for (int inner = 0; inner < 10; ++inner) {
      const Eigen::Matrix<double, 6, 1> delta =
          (current.hessian +
           lambda * Eigen::Matrix<double, 6, 6>::Identity())
              .ldlt()
              .solve(-current.gradient);
      if (!delta.allFinite()) break;
      const Eigen::Isometry3d candidate =
          transform * small_gicp::se3_exp(delta);
      const ConditionalSystem trial = joint_scale_endpoint_system(
          fixed_medium, moving_medium, fixed_medium_tree, moving_medium_tree,
          fixed_fine, moving_fine, fixed_fine_tree, moving_fine_tree,
          candidate, local_support, outlier_energy);
      if (trial.error <= current.error) {
        transform = candidate;
        current = trial;
        lambda /= 10.0;
        converged = delta.head<3>().norm() < 1.0e-5 &&
                    delta.tail<3>().norm() < 1.0e-5;
        accepted = true;
        break;
      }
      lambda *= 10.0;
    }
    if (!accepted) break;
  }
  return {transform.matrix(), converged, iterations, current.queries,
          current.error};
}
#endif

}  // namespace

int run_multiresolution_fpn_pair(int argc, char** argv) {
#ifdef GCVO_SPEED_PROFILE
  const auto speed_started = std::chrono::steady_clock::now();
  auto speed_previous = speed_started;
  const auto speed_mark = [&](const char* section) {
    const auto now = std::chrono::steady_clock::now();
    std::cerr << "SPEED_PROFILE " << section << ' '
              << std::chrono::duration<double>(now - speed_previous).count()
              << ' ' << std::chrono::duration<double>(now - speed_started).count()
              << '\n';
    speed_previous = now;
  };
#endif
  try {
    const Args args = parse_args(argc, argv);
#ifdef GCVO_FRESH_AUXILIARY_NORMAL_SOLVER_20261006
    (void)fresh_auxiliary_normal_20261006::enabled();
#endif
#ifdef GCVO_TANGENT_CURVATURE_SOLVER_20261006
    (void)tangent_curvature_solver_20261006::enabled();
#endif
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
    const char* aggregation_env = std::getenv("FPCVO_COARSE_AGGREGATION");
    const std::string aggregation_policy = aggregation_env ? aggregation_env : "off";
    if (aggregation_policy != "off" && aggregation_policy != "a3_k8" && aggregation_policy != "a2_k12")
      throw std::invalid_argument("invalid FPCVO_COARSE_AGGREGATION: " + aggregation_policy);
#endif
#ifdef GCVO_COARSE_DENSE_CORRECTOR_20261005
    const auto coarse_solver_policy = coarse_dense_corrector_20261005::parse(
        std::getenv("FPCVO_COARSE_SOLVER"), aggregation_policy);
#endif
#ifdef GCVO_MOMENT_NATIVE_SCORE_20261005
    const auto moment_score_policy=moment_native_score_20261005::parse(std::getenv("FPCVO_MOMENT_NATIVE_SCORE"));
    if (moment_score_policy!=moment_native_score_20261005::Policy::off &&
        (coarse_solver_policy!=coarse_dense_corrector_20261005::Policy::moment_warm_scale || aggregation_policy!="a3_k8"))
      throw std::invalid_argument("moment native score requires the fixed A3 scale-warm path");
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
    const auto lagged_policy=lagged_native_normal_20261006::parse(std::getenv("FPCVO_LAGGED_NATIVE_NORMAL"));
    if(lagged_policy!=lagged_native_normal_20261006::Policy::off &&
        (coarse_solver_policy!=coarse_dense_corrector_20261005::Policy::moment_warm_scale || aggregation_policy!="a3_k8"))
      throw std::invalid_argument("lagged native normal requires the fixed A3 scale-warm path");
#endif
#ifdef GCVO_AFFINE_ANCHORED_SOLVER_20261006
    const bool affine_anchored_enabled=affine_anchored_solver_20261006::enabled(std::getenv("FPCVO_AFFINE_ANCHORED_SOLVER"));
    if(affine_anchored_enabled &&
        (coarse_solver_policy!=coarse_dense_corrector_20261005::Policy::moment_warm_scale || aggregation_policy!="a3_k8"))
      throw std::invalid_argument("anchored response requires the fixed A3 scale-warm path");
#endif
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
    const auto moment_stop_policy=moment_stop_cone_20261005::parse(std::getenv("FPCVO_MOMENT_STOP_CONE"));
    if (moment_stop_policy!=moment_stop_cone_20261005::Policy::off &&
        moment_score_policy!=moment_native_score_20261005::Policy::all_scale)
      throw std::invalid_argument("moment stop cone requires the fixed all-scale native score path");
#endif
#ifdef GCVO_COARSE_EVENT_SOLVER_20261005
    const char* event_policy=std::getenv("FPCVO_COARSE_EVENT_SOLVER");
    const std::string event_name=event_policy ? event_policy : "off";
    if (event_name!="off" && event_name!="response_v1")
      throw std::invalid_argument("invalid FPCVO_COARSE_EVENT_SOLVER");
    if (event_name=="response_v1" &&
        (coarse_solver_policy!=coarse_dense_corrector_20261005::Policy::moment_warm_scale || aggregation_policy!="a3_k8"))
      throw std::invalid_argument("event response requires A3 scale warm");
#endif
    const auto fixed_raw = load_kitti(args.fixed_path);
    const auto moving_raw = load_kitti(args.moving_path);
#ifdef GCVO_MRFPN_TRIM_CAPTURE_ONLY
    // Resident requests share a process; reset this per-pair stage switch.
    diagnostic_query_trim_enabled = true;
#endif
#ifdef GCVO_SPEED_PROFILE
    speed_mark("raw_load");
#endif
#ifdef GCVO_SAMPLING_SCHEDULE_AUDIT_20261003
    const auto sampling_mode = sampling_schedule_audit::parse_mode(
        std::getenv("FPCVO_SAMPLING_SCHEDULE"));
    const double observed_sampling_spacing = std::sqrt(
        median_nearest_neighbor_distance(fixed_raw) *
        median_nearest_neighbor_distance(moving_raw));
    const double intrinsic_scale = sampling_schedule_audit::model_scale(
        observed_sampling_spacing, sampling_mode);
#else
    const double intrinsic_scale = std::sqrt(
        median_nearest_neighbor_distance(fixed_raw) *
        median_nearest_neighbor_distance(moving_raw));
#endif
#ifdef GCVO_SPEED_PROFILE
    speed_mark("intrinsic_scale");
#endif
#ifdef GCVO_MRFPN_EXTENT_AUTO
    // Extent-aware capture schedule (runtime, observable-only).  The default
    // coarse resolution 28 s is meaningful only while it resolves the clouds
    // themselves; when the coarse voxel exceeds a fixed fraction of the RMS
    // cloud extent the coarse stage degenerates.  The pipeline then keeps the
    // same single objective and returns the same single SE(3) estimate, but
    // continues it with a fine-structure, wide-basin schedule instead.
    const double cloud_extent =
        0.5 * (cloud_rms_radius(fixed_raw) + cloud_rms_radius(moving_raw));
    const bool extent_capture = (28.0 * intrinsic_scale) > 0.4 * cloud_extent;
    std::cout << std::setprecision(17) << "EXTENT_CAPTURE "
              << (extent_capture ? 1 : 0) << ' ' << intrinsic_scale << ' '
              << cloud_extent << '\n';
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
    diagnostic_query_mass_enabled = extent_capture;
#endif
#else
    const bool extent_capture = false;
#endif
#ifdef GCVO_MRFPN_ADAPTIVE_TRIM
    // A single continuously varying overlap-robust objective, not a choice
    // among pose outputs. Thresholds are dimensionless and calibrated only on
    // the disjoint ModelNet40 training development split.
    double shape_discrepancy = 0.0;
    diagnostic_query_trim_fraction = 0.0;
    if (extent_capture) {
      const Eigen::Vector3d fixed_spectrum = dense_shape_spectrum(fixed_raw);
      const Eigen::Vector3d moving_spectrum = dense_shape_spectrum(moving_raw);
      shape_discrepancy =
          (fixed_spectrum.array() / moving_spectrum.array()).log().matrix().norm();
      const double fraction = std::clamp((shape_discrepancy - 0.15) / 0.25,
                                         0.0, 1.0);
      diagnostic_query_trim_fraction = 0.3 * fraction;
    }
    diagnostic_query_trim_enabled = diagnostic_query_trim_fraction > 0.0;
    std::cout << std::setprecision(17) << "INPUT_SUPPORT_TRIM "
              << shape_discrepancy << ' ' << diagnostic_query_trim_fraction
              << '\n';
#endif
#ifdef GCVO_MRFPN_EXTENT_FINE_VOXEL_SCALE
    const double extent_fine_voxel_scale = GCVO_MRFPN_EXTENT_FINE_VOXEL_SCALE;
#else
    const double extent_fine_voxel_scale = 0.25;
#endif
#ifdef GCVO_MRFPN_FINE_VOXEL_SCALE
    const double fine_voxel_scale =
        extent_capture ? extent_fine_voxel_scale : GCVO_MRFPN_FINE_VOXEL_SCALE;
#else
    const double fine_voxel_scale =
        extent_capture ? extent_fine_voxel_scale : 1.0;
#endif
    double fine_voxel = 7.0 * intrinsic_scale * fine_voxel_scale;
    double local_support = 14.0 * intrinsic_scale;
#ifdef GCVO_MRFPN_INTRINSIC_PYRAMID
#ifdef GCVO_MRFPN_COARSE_VOXEL_FACTOR
    // Ablation knob for the coarse-to-fine ratio (default 4.0).  Used only by
    // explicitly named diagnostic targets.
    const double coarse_voxel_factor =
        extent_capture ? 0.25 : GCVO_MRFPN_COARSE_VOXEL_FACTOR;
#else
    const double coarse_voxel_factor = extent_capture ? 0.25 : 4.0;
#endif
    double coarse_voxel = coarse_voxel_factor * fine_voxel;
    double medium_voxel = 0.5 * coarse_voxel;
    const auto development_scale = [](const char* name) {
      const char* raw = std::getenv(name);
      const double value = raw ? std::stod(raw) : 1.0;
      if (!(value >= 1.0 && value <= 4.0) || !std::isfinite(value))
        throw std::invalid_argument("invalid development capture scale");
      return value;
    };
    const double development_grid_scale = development_scale("FPCVO_DEV_CAPTURE_GRID");
    coarse_voxel *= development_grid_scale;
    medium_voxel *= development_grid_scale;

#else
    double coarse_voxel = 1.0;
    double medium_voxel = 0.5;
#endif
#ifdef GCVO_MRFPN_COARSE_BANDWIDTH_FACTOR
    const double coarse_bandwidth_factor =
        extent_capture ? 16.0 : GCVO_MRFPN_COARSE_BANDWIDTH_FACTOR;
#else
    const double coarse_bandwidth_factor = extent_capture ? 16.0 : 1.0;
#endif
    double coarse_bandwidth = coarse_bandwidth_factor * coarse_voxel;
#ifdef GCVO_MRFPN_MEDIUM_BANDWIDTH_FACTOR
    const double medium_bandwidth_factor =
        extent_capture ? 0.2 : GCVO_MRFPN_MEDIUM_BANDWIDTH_FACTOR;
#else
    const double medium_bandwidth_factor = 0.2;
#endif
    double medium_bandwidth = medium_bandwidth_factor * medium_voxel;
    const double development_width_scale = development_scale("FPCVO_DEV_CAPTURE_WIDTH");
    coarse_bandwidth *= development_width_scale;
    medium_bandwidth *= development_width_scale;
    std::cout << "DEV_CAPTURE_SCALE " << development_width_scale << ' '
              << development_grid_scale << '\n';

#ifdef GCVO_SAMPLING_SCHEDULE_AUDIT_20261003
    // Sampling-only controls deliberately retain the kernel/support scales.
    // Coupled control already changed intrinsic_scale before the old schedule.
    sampling_schedule_audit::adapt_voxels(
        sampling_mode, observed_sampling_spacing,
        coarse_voxel, medium_voxel, fine_voxel);
#ifdef GCVO_CAPTURE_SCHEDULE_ACCELERATION_20261004
    const auto capture_schedule = capture_schedule_acceleration::make(
        capture_schedule_acceleration::parse(std::getenv("FPCVO_CAPTURE_POLICY")),
        observed_sampling_spacing, intrinsic_scale, extent_capture,
        coarse_voxel, medium_voxel, coarse_bandwidth, medium_bandwidth);
    coarse_voxel = capture_schedule.coarse_voxel;
    medium_voxel = capture_schedule.medium_voxel;
    coarse_bandwidth = capture_schedule.coarse_bandwidth;
    medium_bandwidth = capture_schedule.medium_bandwidth;
    std::cout << std::setprecision(17) << "CAPTURE_SCHEDULE "
              << capture_schedule.applied << ' '
              << capture_schedule.coarse_covariance_scale << ' '
              << capture_schedule.medium_covariance_scale << '\n';
#endif
    std::cout << std::setprecision(17) << "SAMPLING_SCHEDULE "
              << static_cast<int>(sampling_mode) << ' '
              << observed_sampling_spacing << ' ' << intrinsic_scale << ' '
              << coarse_voxel << ' ' << medium_voxel << ' ' << fine_voxel
              << ' ' << coarse_bandwidth << ' ' << medium_bandwidth << '\n';
#endif
#ifdef GCVO_CAPTURE_SCHEDULE_ACCELERATION_20261004
    const double coarse_covariance_scale = capture_schedule.coarse_covariance_scale;
    const double medium_covariance_scale = capture_schedule.medium_covariance_scale;
#else
    const double coarse_covariance_scale = intrinsic_scale;
    const double medium_covariance_scale = intrinsic_scale;
#endif
    const std::vector<Eigen::Vector4d> fixed_points = xyz_points(*fixed_raw);
    const std::vector<Eigen::Vector4d> moving_points = xyz_points(*moving_raw);
    auto [fixed_coarse_base, fixed_coarse_tree] =
        small_gicp::preprocess_points(fixed_points, coarse_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
    auto [moving_coarse_base, moving_coarse_tree] =
        small_gicp::preprocess_points(moving_points, coarse_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
#ifdef GCVO_DIAGNOSTIC_LOCALITY
#ifndef GCVO_DIAGNOSTIC_MIN_COARSE
#define GCVO_DIAGNOSTIC_MIN_COARSE 128
#endif
    // Keep a 32-candidate coarse neighborhood below one quarter of the cloud.
    const bool repair_locality =
#ifdef GCVO_DIAGNOSTIC_COLLAPSE_ONLY
      std::min(fixed_coarse_base->size(),moving_coarse_base->size())<=32;
#else
      true;
#endif
    for(int shrink=0;repair_locality && shrink<8 && std::min(fixed_coarse_base->size(),moving_coarse_base->size())<GCVO_DIAGNOSTIC_MIN_COARSE;++shrink){
      coarse_voxel*=.5;
      auto fx=small_gicp::preprocess_points(fixed_points,coarse_voxel,10,8);
      auto my=small_gicp::preprocess_points(moving_points,coarse_voxel,10,8);
      fixed_coarse_base=fx.first;fixed_coarse_tree=fx.second;
      moving_coarse_base=my.first;moving_coarse_tree=my.second;
    }
    medium_voxel=.5*coarse_voxel;fine_voxel=.25*coarse_voxel;
    coarse_bandwidth=coarse_voxel;medium_bandwidth=.2*medium_voxel;
#endif
#ifdef GCVO_DIAGNOSTIC_COUPLED_SUPPORT
    // Diagnostic only: preserve the original radius / fine-voxel ratio.
    local_support=2.0*fine_voxel;
#endif
    auto [fixed_medium_base, fixed_medium_tree] =
        small_gicp::preprocess_points(fixed_points, medium_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
    auto [moving_medium_base, moving_medium_tree] =
        small_gicp::preprocess_points(moving_points, medium_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
#ifdef GCVO_SAMPLING_TERMINAL_CONSISTENCY_20261003
    const char* fine_policy_value = std::getenv("FPCVO_FINE_INPUT_POLICY");
    const std::string fine_policy = fine_policy_value ? fine_policy_value : "legacy";
    if (fine_policy != "legacy" && fine_policy != "input_returns")
      throw std::invalid_argument("unknown FPCVO_FINE_INPUT_POLICY: " + fine_policy);
    auto prepare_audit_fine = [&](const std::vector<Eigen::Vector4d>& points) {
      if (fine_policy == "legacy")
        return small_gicp::preprocess_points(
            points, fine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
      auto cloud = std::make_shared<small_gicp::PointCloud>(points);
      auto tree = std::make_shared<small_gicp::KdTree<small_gicp::PointCloud>>(cloud);
      small_gicp::estimate_normals_covariances_omp(
          *cloud, *tree, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
      return std::make_pair(cloud, tree);
    };
    auto [fixed_fine_base, fixed_fine_tree] = prepare_audit_fine(fixed_points);
    auto [moving_fine_base, moving_fine_tree] = prepare_audit_fine(moving_points);
    std::cout << "FINE_INPUT_POLICY " << fine_policy << ' '
              << fixed_fine_base->size() << ' ' << moving_fine_base->size() << '\n';
#elif defined(GCVO_MRFPN_FINAL_CENTROID_RETURNS)
    auto [fixed_fine_base, fixed_fine_tree] =
        preprocess_final_centroid_returns(fixed_points, fine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
    auto [moving_fine_base, moving_fine_tree] =
        preprocess_final_centroid_returns(moving_points, fine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
#else
    auto [fixed_fine_base, fixed_fine_tree] =
        small_gicp::preprocess_points(fixed_points, fine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
    auto [moving_fine_base, moving_fine_tree] =
        small_gicp::preprocess_points(moving_points, fine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
#endif
#ifdef GCVO_SPEED_PROFILE
    speed_mark("three_scale_preprocess");
#endif
#if defined(GCVO_MRFPN_SUPERFINE_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_TRANSLATION_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_BLOCK_AUDIT) || \
    defined(GCVO_MRFPN_SUPERFINE_ROTATION_ANCHOR)
    const double superfine_voxel = 3.5 * intrinsic_scale;
    auto [fixed_superfine_base, fixed_superfine_tree] =
        small_gicp::preprocess_points(
            xyz_points(*fixed_raw), superfine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
    auto [moving_superfine_base, moving_superfine_tree] =
        small_gicp::preprocess_points(
            xyz_points(*moving_raw), superfine_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
#endif
#ifdef GCVO_FPN_ANALYTIC_PRECISION
    std::vector<AxialCovariance> fixed_coarse_axial;
    std::vector<AxialCovariance> moving_coarse_axial;
    std::vector<AxialCovariance> fixed_medium_axial;
    std::vector<AxialCovariance> moving_medium_axial;
    std::vector<AxialCovariance> fixed_fine_axial;
    std::vector<AxialCovariance> moving_fine_axial;
#endif
    small_gicp::PointCloud fixed_coarse =
        footprint_normalized_covariances(
            *fixed_coarse_base, *fixed_coarse_tree, coarse_covariance_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &fixed_coarse_axial
#endif
            );
    small_gicp::PointCloud moving_coarse =
        footprint_normalized_covariances(
            *moving_coarse_base, *moving_coarse_tree, coarse_covariance_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &moving_coarse_axial
#endif
            );
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
    coarse_moment_aggregation_20261005::Aggregation fixed_aggregation, moving_aggregation;
    std::unique_ptr<small_gicp::KdTree<small_gicp::PointCloud>> fixed_aggregation_tree, moving_aggregation_tree;
    CoarseAggregationInputs aggregation_inputs;
    const bool use_coarse_aggregation = aggregation_policy != "off" && !extent_capture;
#ifdef GCVO_MOMENT_NATIVE_SCORE_20261005
    if (moment_score_policy!=moment_native_score_20261005::Policy::off) {
      if (!use_coarse_aggregation) throw std::invalid_argument("moment native score does not modify extent capture");
      std::cout<<"MOMENT_NATIVE_SCORE "<<moment_native_score_20261005::name(moment_score_policy)<<" active\n";
    }
#endif
#ifdef GCVO_MOMENT_NATIVE_STOP_CONE_20261005
    if (moment_stop_policy!=moment_stop_cone_20261005::Policy::off)
      std::cout<<"MOMENT_STOP_CONE preserve_native active\n";
#endif
#ifdef GCVO_LAGGED_NATIVE_NORMAL_20261006
    if(lagged_policy!=lagged_native_normal_20261006::Policy::off) {
      if(!use_coarse_aggregation)throw std::invalid_argument("lagged native normal does not modify extent capture");
      std::cout<<"LAGGED_NATIVE_NORMAL measured_score active\n";
#ifdef GCVO_LAGGED_NATIVE_CERTIFICATE_ONLY_20261006
      std::cout<<"LAGGED_REFRESH certificate_only active\n";
#endif
    }
#endif
    const int aggregation_factor = aggregation_policy == "a3_k8" ? 3 : 2;
    const int aggregation_neighbors = aggregation_policy == "a3_k8" ? 8 : 12;
    if (use_coarse_aggregation) {
      const auto aggregation_started = std::chrono::steady_clock::now();
      fixed_aggregation = coarse_moment_aggregation_20261005::aggregate(fixed_coarse, aggregation_factor*coarse_voxel);
      moving_aggregation = coarse_moment_aggregation_20261005::aggregate(moving_coarse, aggregation_factor*coarse_voxel);
      // Trees borrow immutable clouds whose owners outlive all stage contexts.
      fixed_aggregation_tree = std::make_unique<small_gicp::KdTree<small_gicp::PointCloud>>(
          std::shared_ptr<const small_gicp::PointCloud>(&fixed_aggregation.cloud, [](const auto*){}));
      moving_aggregation_tree = std::make_unique<small_gicp::KdTree<small_gicp::PointCloud>>(
          std::shared_ptr<const small_gicp::PointCloud>(&moving_aggregation.cloud, [](const auto*){}));
      aggregation_inputs.fixed = {&fixed_aggregation.cloud, fixed_aggregation_tree.get(),
                                 fixed_aggregation.scatter6, fixed_aggregation.log_mass};
      aggregation_inputs.moving = {&moving_aggregation.cloud, moving_aggregation_tree.get(),
                                  moving_aggregation.scatter6, moving_aggregation.log_mass};
      const double aggregation_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now()-aggregation_started).count();
      std::cout << std::setprecision(17) << "COARSE_AGGREGATION " << aggregation_policy << ' '
                << aggregation_factor << ' ' << aggregation_neighbors << ' ' << fixed_coarse.size() << ' '
                << fixed_aggregation.cloud.size() << ' ' << moving_coarse.size() << ' '
                << moving_aggregation.cloud.size() << ' ' << aggregation_seconds << '\n';
    }
#endif
    small_gicp::PointCloud fixed_medium =
        footprint_normalized_covariances(
            *fixed_medium_base, *fixed_medium_tree, medium_covariance_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &fixed_medium_axial
#endif
            );
    small_gicp::PointCloud moving_medium =
        footprint_normalized_covariances(
            *moving_medium_base, *moving_medium_tree, medium_covariance_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &moving_medium_axial
#endif
            );
#ifdef GCVO_MRFPN_FOOTPRINT_GAMMA
#ifdef GCVO_FPN_ANALYTIC_PRECISION
#error "footprint gamma rule is incompatible with the analytic precision cache"
#endif
    // Density-response fine scale (plan (D2)-(D5)).  gamma = 1 dispatches to
    // the frozen construction so the frozen numbers are reproduced bit for
    // bit, not just up to compiler code generation.
    constexpr double kFootprintGamma = GCVO_MRFPN_FOOTPRINT_GAMMA;
    small_gicp::PointCloud fixed_fine =
        footprint_normalized_covariances(
            *fixed_fine_base, *fixed_fine_tree, intrinsic_scale);
    small_gicp::PointCloud moving_fine =
        footprint_normalized_covariances(
            *moving_fine_base, *moving_fine_tree, intrinsic_scale);
#ifdef GCVO_MRFPN_SHUFFLE_FOOTPRINT
    shuffle_footprint_covariances(&fixed_fine);
    shuffle_footprint_covariances(&moving_fine);
#endif
    if (kFootprintGamma != 1.0) {
      const std::vector<double> fixed_fine_density =
          footprint_densities(*fixed_fine_base, *fixed_fine_tree,
                              intrinsic_scale);
      const std::vector<double> moving_fine_density =
          footprint_densities(*moving_fine_base, *moving_fine_tree,
                              intrinsic_scale);
      const double reference_density = std::sqrt(
          median_of_copy(fixed_fine_density) *
          median_of_copy(moving_fine_density));
      fixed_fine = footprint_gamma_covariances(
          *fixed_fine_base, *fixed_fine_tree, intrinsic_scale,
          kFootprintGamma, reference_density);
      moving_fine = footprint_gamma_covariances(
          *moving_fine_base, *moving_fine_tree, intrinsic_scale,
          kFootprintGamma, reference_density);
    }
#else
    small_gicp::PointCloud fixed_fine =
        footprint_normalized_covariances(
            *fixed_fine_base, *fixed_fine_tree, intrinsic_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &fixed_fine_axial
#endif
            );
    small_gicp::PointCloud moving_fine =
        footprint_normalized_covariances(
            *moving_fine_base, *moving_fine_tree, intrinsic_scale
#ifdef GCVO_FPN_ANALYTIC_PRECISION
            , &moving_fine_axial
#endif
            );
#endif
#ifdef GCVO_SCALE_CONSISTENT_SURFACE_NORMALS_20261007
#ifdef GCVO_FPN_ANALYTIC_PRECISION
#error "normal transfer diagnostic requires uncached covariance descriptors"
#endif
    if (!extent_capture) {
      const auto fixed_normal_stats =
          scale_consistent_surface_normals_20261007::transfer(
              fixed_fine, fixed_medium, *fixed_medium_tree,
              intrinsic_scale, medium_voxel, fixed_fine_tree.get());
      const auto moving_normal_stats =
          scale_consistent_surface_normals_20261007::transfer(
              moving_fine, moving_medium, *moving_medium_tree,
              intrinsic_scale, medium_voxel, moving_fine_tree.get());
      std::cout << "SCALE_CONSISTENT_NORMALS "
                << fixed_normal_stats.replaced << ' ' << fixed_fine.size() << ' '
                << moving_normal_stats.replaced << ' ' << moving_fine.size()
                << '\n';
    }
#endif
#ifdef GCVO_MRFPN_FINE_TANGENT_MULTIPLIER
#ifdef GCVO_FPN_ANALYTIC_PRECISION
#error "fine tangent multiplier diagnostic is incompatible with analytic precision cache"
#endif
    multiply_tangent_variances(
        &fixed_fine, GCVO_MRFPN_FINE_TANGENT_MULTIPLIER);
    multiply_tangent_variances(
        &moving_fine, GCVO_MRFPN_FINE_TANGENT_MULTIPLIER);
#endif
#ifdef GCVO_MRFPN_FINE_RGBD_PIXEL_CELL
    // TUM/ETH-style RGB-D diagnostic.  The covariance represents the known
    // sensor selection cell rather than a KNN-density Voronoi surrogate.
    replace_with_rgbd_pixel_cell_covariances(
        &fixed_fine, *fixed_fine_base, intrinsic_scale,
        GCVO_MRFPN_RGBD_FOCAL_X, GCVO_MRFPN_RGBD_FOCAL_Y);
    replace_with_rgbd_pixel_cell_covariances(
        &moving_fine, *moving_fine_base, intrinsic_scale,
        GCVO_MRFPN_RGBD_FOCAL_X, GCVO_MRFPN_RGBD_FOCAL_Y);
#endif
#ifdef GCVO_MRFPN_FINE_RGBD_PIXEL_ROTATION_PROFILE
    small_gicp::PointCloud fixed_fine_rgbd_pixel = fixed_fine;
    small_gicp::PointCloud moving_fine_rgbd_pixel = moving_fine;
    replace_with_rgbd_pixel_cell_covariances(
        &fixed_fine_rgbd_pixel, *fixed_fine_base, intrinsic_scale,
        GCVO_MRFPN_RGBD_FOCAL_X, GCVO_MRFPN_RGBD_FOCAL_Y);
    replace_with_rgbd_pixel_cell_covariances(
        &moving_fine_rgbd_pixel, *moving_fine_base, intrinsic_scale,
        GCVO_MRFPN_RGBD_FOCAL_X, GCVO_MRFPN_RGBD_FOCAL_Y);
#endif
#ifdef GCVO_MRFPN_RGBD_FINITE_PATCH_DIFFERENTIAL
    const std::vector<RgbdFinitePixelPatch> fixed_finite_pixel_patches =
#ifdef GCVO_MRFPN_GEOMETRIC_FINITE_PATCH
        make_geometric_finite_patches(
            *fixed_fine_base, fixed_fine, *fixed_fine_tree);
#else
        make_rgbd_finite_pixel_patches(
            *fixed_fine_base, GCVO_MRFPN_RGBD_FOCAL_X,
            GCVO_MRFPN_RGBD_FOCAL_Y);
#endif
    const std::vector<RgbdFinitePixelPatch> moving_finite_pixel_patches =
#ifdef GCVO_MRFPN_GEOMETRIC_FINITE_PATCH
        make_geometric_finite_patches(
            *moving_fine_base, moving_fine, *moving_fine_tree);
#else
        make_rgbd_finite_pixel_patches(
            *moving_fine_base, GCVO_MRFPN_RGBD_FOCAL_X,
            GCVO_MRFPN_RGBD_FOCAL_Y);
#endif
#endif
#ifdef GCVO_FPN_ANALYTIC_PRECISION
    register_axial_covariances(fixed_coarse, fixed_coarse_axial);
    register_axial_covariances(moving_coarse, moving_coarse_axial);
    register_axial_covariances(fixed_medium, fixed_medium_axial);
    register_axial_covariances(moving_medium, moving_medium_axial);
    register_axial_covariances(fixed_fine, fixed_fine_axial);
    register_axial_covariances(moving_fine, moving_fine_axial);
#endif
#ifdef GCVO_DIAGNOSTIC_QUERY_MASS
    register_diagnostic_mass(fixed_coarse,fixed_points,*fixed_coarse_tree);
    register_diagnostic_mass(moving_coarse,moving_points,*moving_coarse_tree);
    register_diagnostic_mass(fixed_medium,fixed_points,*fixed_medium_tree);
    register_diagnostic_mass(moving_medium,moving_points,*moving_medium_tree);
    register_diagnostic_mass(fixed_fine,fixed_points,*fixed_fine_tree);
    register_diagnostic_mass(moving_fine,moving_points,*moving_fine_tree);
#endif

    const char* development_adaptive = std::getenv("FPCVO_DEV_ADAPTIVE_TANGENT");
    if (development_adaptive && std::string(development_adaptive) == "1" && !extent_capture) {
      Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();
      for (std::size_t index = 0; index < fixed_fine.size(); ++index) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(fixed_fine.cov(index).block<3,3>(0,0));
        const Eigen::Vector3d normal = eig.eigenvectors().col(0).normalized();
        moment.noalias() += normal * normal.transpose();
      }
      moment /= std::max<std::size_t>(1, fixed_fine.size());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(moment);
      const double ratio = eig.eigenvalues()(0) / eig.eigenvalues()(2);
      if (ratio >= 0.25) {
        const auto expand = [](small_gicp::PointCloud& cloud) {
          for (std::size_t index = 0; index < cloud.size(); ++index) {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(cloud.cov(index).block<3,3>(0,0));
            if (eig.info() != Eigen::Success) throw std::runtime_error("invalid native footprint");
            const Eigen::Vector3d normal = eig.eigenvectors().col(0).normalized();
            const double normal_variance = eig.eigenvalues()(0);
            const double tangent_variance = 8.0 * (eig.eigenvalues()(1) + eig.eigenvalues()(2));
            cloud.cov(index).setZero();
            cloud.cov(index).block<3,3>(0,0) = tangent_variance * Eigen::Matrix3d::Identity()
                + (normal_variance - tangent_variance) * normal * normal.transpose();
          }
        };
        expand(fixed_coarse); expand(moving_coarse);
        expand(fixed_medium); expand(moving_medium);
        expand(fixed_fine); expand(moving_fine);
      }
      std::cout << std::setprecision(17) << "DEV_ADAPTIVE_TANGENT " << ratio << ' '
                << (ratio >= 0.25 ? 4.0 : 1.0) << '\n';
    }

#if defined(GCVO_MRFPN_SUPERFINE_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_TRANSLATION_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_BLOCK_AUDIT) || \
    defined(GCVO_MRFPN_SUPERFINE_ROTATION_ANCHOR)
    const small_gicp::PointCloud fixed_superfine =
        footprint_normalized_covariances(
            *fixed_superfine_base, *fixed_superfine_tree, intrinsic_scale);
    const small_gicp::PointCloud moving_superfine =
        footprint_normalized_covariances(
            *moving_superfine_base, *moving_superfine_tree, intrinsic_scale);
#endif
#ifdef GCVO_MRFPN_PATCH_ENDPOINT
    const PatchCloud fixed_fine_patch =
        make_patch_cloud(*fixed_fine_base, *fixed_fine_tree, intrinsic_scale);
    const PatchCloud moving_fine_patch =
        make_patch_cloud(*moving_fine_base, *moving_fine_tree, intrinsic_scale);
#endif
#ifdef GCVO_MRFPN_CONORMAL_ENDPOINT
    const ConormalCloud fixed_fine_conormal =
        make_conormal_cloud(fixed_fine);
    const ConormalCloud moving_fine_conormal =
        make_conormal_cloud(moving_fine);
#endif
#ifdef GCVO_MRFPN_LATENT_STRATUM_ENDPOINT
    const LatentStratumCloud fixed_fine_stratum =
        make_latent_stratum_cloud(*fixed_fine_base, *fixed_fine_tree);
    const LatentStratumCloud moving_fine_stratum =
        make_latent_stratum_cloud(*moving_fine_base, *moving_fine_tree);
#endif
#if defined(GCVO_MRFPN_SENSOR_CELL_ENDPOINT) || \
    defined(GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL) || \
    defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
    const SensorCellCloud fixed_sensor_cells = make_sensor_cell_cloud(
        fixed_fine, fixed_raw, intrinsic_scale, fine_voxel,
#ifdef GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL
        false, true
#elif defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
        true, false
#else
        true, true
#endif
        );
    const SensorCellCloud moving_sensor_cells = make_sensor_cell_cloud(
        moving_fine, moving_raw, intrinsic_scale, fine_voxel,
#ifdef GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL
        false, true
#elif defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
        true, false
#else
        true, true
#endif
        );
#endif
#ifdef GCVO_MRFPN_INTENSITY_CAPTURE
    const std::vector<double> fixed_coarse_features =
        nearest_raw_intensity(fixed_coarse, fixed_raw);
    const std::vector<double> moving_coarse_features =
        nearest_raw_intensity(moving_coarse, moving_raw);
    const std::vector<double> fixed_medium_features =
        nearest_raw_intensity(fixed_medium, fixed_raw);
    const std::vector<double> moving_medium_features =
        nearest_raw_intensity(moving_medium, moving_raw);
#endif
#ifdef GCVO_MRFPN_FINE_INTENSITY_ROTATION_ANCHOR
    const std::vector<double> fixed_fine_features =
        nearest_raw_intensity(fixed_fine, fixed_raw);
    const std::vector<double> moving_fine_features =
        nearest_raw_intensity(moving_fine, moving_raw);
#endif
#ifdef GCVO_MRFPN_RGBD_COLOR_PROFILE
    const std::vector<double> fixed_rgbd_profile_features =
        nearest_raw_intensity(fixed_fine, fixed_raw);
    const std::vector<double> moving_rgbd_profile_features =
        nearest_raw_intensity(moving_fine, moving_raw);
#endif
    Eigen::Matrix4d state = make_initial(args);
#ifdef GCVO_SPEED_PROFILE
    speed_mark("footprint_and_auxiliary");
#endif
#ifdef GCVO_MRFPN_RGBD_PROFILE_INITIAL_ONLY
#ifndef GCVO_MRFPN_FINE_RGBD_PIXEL_ROTATION_PROFILE
#error "RGB-D profile-only mode requires the pixel rotation profile"
#endif
#ifdef GCVO_MRFPN_ENDPOINT_OUTLIER
    constexpr double kProfileOnlyOutlierEnergy = kChiSquare99HalfEnergy;
#else
    constexpr double kProfileOnlyOutlierEnergy =
        std::numeric_limits<double>::infinity();
#endif
    // Diagnostic bridge: evaluate exactly one coupled pixel-footprint system
    // at the caller-supplied pose.  This bypasses every FPN capture/update so
    // that a sealed GCVO endpoint can be tested as the initializer without
    // constructing an online selector or a second output.
    const Run profile_only =
#ifdef GCVO_MRFPN_RGBD_FINITE_PATCH_DIFFERENTIAL
        profiled_rgbd_finite_patch_rotation_step(
            fixed_fine, moving_fine, fixed_finite_pixel_patches,
            moving_finite_pixel_patches, *fixed_fine_tree, *moving_fine_tree,
            state, local_support, kProfileOnlyOutlierEnergy);
#else
        profiled_rgbd_pixel_rotation_step(
        fixed_fine_rgbd_pixel, moving_fine_rgbd_pixel,
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
        state, local_support, kProfileOnlyOutlierEnergy
#ifdef GCVO_MRFPN_RGBD_COLOR_PROFILE
        , &fixed_rgbd_profile_features, &moving_rgbd_profile_features
#endif
        );
#endif
    std::cout << std::setprecision(17) << "RUN MRFPN_CSK "
              << profile_only.converged << ' ' << profile_only.iterations
              << ' ' << profile_only.inliers << ' ' << profile_only.error
              << '\n';
    print_transform("POSE MRFPN_CSK JOINT", profile_only.transform);
    return 0;
#endif
#ifdef GCVO_MRFPN_FINE_INITIAL_OVERRIDE
    // Diagnostic only: retain the caller-supplied pose so that the unchanged
    // fine objective can later be started there. Production never defines
    // this macro and continues to use the multiresolution capture path.
    const Eigen::Matrix4d diagnostic_fine_initial = state;
#endif
#ifdef GCVO_MRFPN_CAPTURE_ITERATIONS
    constexpr int kCaptureIterationsDefault = GCVO_MRFPN_CAPTURE_ITERATIONS;
#elif defined(GCVO_MRFPN_LONG_CAPTURE)
    constexpr int kCaptureIterationsDefault = 60;
#else
    constexpr int kCaptureIterationsDefault = 20;
#endif
    const int kCaptureIterations =
        extent_capture ? 200 : kCaptureIterationsDefault;

#ifdef GCVO_MRFPN_CAPTURE_OUTLIER_ENERGY
    constexpr double kCaptureOutlierEnergyDefault = GCVO_MRFPN_CAPTURE_OUTLIER_ENERGY;
#elif defined(GCVO_MRFPN_CAPTURE_OUTLIER) && \
    !defined(GCVO_MRFPN_NO_CAPTURE_OUTLIER)
    constexpr double kCaptureOutlierEnergyDefault = kChiSquare99HalfEnergy;
#else
    constexpr double kCaptureOutlierEnergyDefault =
        std::numeric_limits<double>::infinity();
#endif
    const double kCaptureOutlierEnergy =
        extent_capture ? 0.5 : kCaptureOutlierEnergyDefault;
#ifdef GCVO_MRFPN_COARSE_NEIGHBORS
    constexpr int kCoarseNeighborsDefault = GCVO_MRFPN_COARSE_NEIGHBORS;
#else
    constexpr int kCoarseNeighborsDefault = 32;
#endif
    const int kCoarseNeighbors =
        extent_capture ? 64 : kCoarseNeighborsDefault;
#ifdef GCVO_MRFPN_CAPTURE_TEMPERATURE
    constexpr double kCaptureTemperature = GCVO_MRFPN_CAPTURE_TEMPERATURE;
#else
    constexpr double kCaptureTemperature = 1.0;
#endif
#ifdef GCVO_MRFPN_ENDPOINT_TEMPERATURE
    constexpr double kEndpointTemperature = GCVO_MRFPN_ENDPOINT_TEMPERATURE;
#else
    constexpr double kEndpointTemperature = 1.0;
#endif
#ifdef GCVO_WITHIN_PAIR_GPU_CONTEXT_REUSE_20261004
    ScopedWithinPairGpuContexts within_pair_gpu_scope;
#endif
    std::array<Run, 4> runs;
#ifdef GCVO_FPN_PROFILE_ENDPOINT_ONLY
    constexpr bool kEndpointPosteriorCurvature = true;
#else
    constexpr bool kEndpointPosteriorCurvature = false;
#endif
#ifdef GCVO_MRFPN_FINE_ONLY
    // Diagnostic: skip the capture stages and run the endpoint stages from the
    // provided initial state.  The secant predictor becomes a no-op because the
    // coarse-to-medium difference is zero.
    runs[0].transform = state.matrix();
    runs[1].transform = state.matrix();
#else
#if defined(GCVO_MRFPN_COARSE_ANNEAL) || defined(GCVO_MRFPN_EXTENT_AUTO)
    // Coarse bandwidth annealing: extra wide-bandwidth solves pull the
    // estimate into the true basin before the configured coarse bandwidth.
    // The extent-aware schedule enables it only for degenerate coarse
    // resolutions; otherwise the loop is skipped.
#ifdef GCVO_MRFPN_COARSE_ANNEAL_CHAIN
    int anneal_levels = GCVO_MRFPN_COARSE_ANNEAL_CHAIN;
#else
    int anneal_levels = 2;
#endif
#ifdef GCVO_MRFPN_COARSE_ANNEAL_START
    double anneal_start = GCVO_MRFPN_COARSE_ANNEAL_START;
#else
    double anneal_start = 4.0;
#endif
#ifdef GCVO_MRFPN_EXTENT_AUTO
    if (extent_capture) {
      anneal_levels = 2;
      anneal_start = 8.0;
    } else {
      anneal_levels = 0;
    }
#endif
    for (int anneal_level = 1; anneal_level <= anneal_levels; ++anneal_level) {
#ifdef GCVO_MRFPN_COARSE_ANNEAL_GEOMETRIC
      // Geometric schedule from anneal_start down to 1.0 over the chain.
      const double anneal_progress =
          (anneal_levels > 1)
              ? static_cast<double>(anneal_level - 1) /
                    static_cast<double>(anneal_levels - 1)
              : 0.0;
      const double anneal_factor =
          std::exp(std::log(anneal_start) * (1.0 - anneal_progress));
#else
      const double anneal_factor =
          anneal_start /
          static_cast<double>(1 << std::max(0, anneal_level - 1));
#endif
      const double anneal_bandwidth = anneal_factor * coarse_bandwidth;
#ifdef GCVO_MRFPN_COARSE_ANNEAL_KAPPA
      // Tolerant first, tighter later: partial-overlap robustness schedule.
      const double anneal_kappa =
          kCaptureOutlierEnergy +
          (GCVO_MRFPN_COARSE_ANNEAL_KAPPA - kCaptureOutlierEnergy) *
              static_cast<double>(anneal_level - 1) /
              std::max(1, anneal_levels - 1);
#else
      const double anneal_kappa = kCaptureOutlierEnergy;
#endif
      runs[0] = align_bilateral_conditional(
          fixed_coarse, moving_coarse, *fixed_coarse_tree,
          *moving_coarse_tree, state, std::numeric_limits<double>::infinity(),
          kCoarseNeighbors,
          kCaptureTemperature, anneal_bandwidth * anneal_bandwidth, 0.0,
          anneal_kappa, kCaptureIterations);
      state = runs[0].transform;
    }
#endif
// The opt-in warm solve continues the same single pose state; the original
// dense capture and endpoint measurements are still evaluated afterward.
#ifdef GCVO_CAPTURE_SCHEDULE_ACCELERATION_20261004
    if (capture_schedule.warm_start) {
      const double warm_voxel = 28.0 * observed_sampling_spacing;
      auto fixed_warm_data = small_gicp::preprocess_points(
          fixed_points, warm_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
      auto moving_warm_data = small_gicp::preprocess_points(
          moving_points, warm_voxel, GCVO_MRFPN_COVARIANCE_NEIGHBORS, 8);
      const auto fixed_warm = footprint_normalized_covariances(
          *fixed_warm_data.first, *fixed_warm_data.second, observed_sampling_spacing);
      const auto moving_warm = footprint_normalized_covariances(
          *moving_warm_data.first, *moving_warm_data.second, observed_sampling_spacing);
      const Run warm = align_bilateral_conditional(
          fixed_warm, moving_warm, *fixed_warm_data.second, *moving_warm_data.second,
          state, std::numeric_limits<double>::infinity(), 32, kCaptureTemperature,
          warm_voxel * warm_voxel, 0.0, kCaptureOutlierEnergy, kCaptureIterations);
      state = warm.transform;
      std::cout << std::setprecision(17) << "CAPTURE_WARM_START "
                << warm.iterations << ' ' << warm.inliers << ' ' << warm.error << '\n';
    }
#endif
#ifdef GCVO_COARSE_DENSE_CORRECTOR_20261005
    // Stop only the auxiliary moment solve at the next scale's point
    // displacement. The dense corrector below keeps ORIGINAL tolerances.
    double coarse_warm_rotation_tolerance = 0.1*M_PI/180.0;
    double coarse_warm_translation_tolerance = 1.0e-3;
    if (use_coarse_aggregation && coarse_solver_policy == coarse_dense_corrector_20261005::Policy::moment_warm_scale) {
      double radius_squared = 0.0;
      for (std::size_t i = 0; i < moving_coarse.size(); ++i)
        radius_squared += moving_coarse.point(i).head<3>().squaredNorm();
      const double rms_radius = std::sqrt(radius_squared / std::max<std::size_t>(1, moving_coarse.size()));
      const auto tolerance = coarse_dense_corrector_20261005::warm_tolerances(
          coarse_solver_policy, medium_bandwidth, rms_radius);
      coarse_warm_rotation_tolerance = tolerance.rotation;
      coarse_warm_translation_tolerance = tolerance.translation;
      std::cout << std::setprecision(17) << "COARSE_WARM_TOLERANCE "
                << tolerance.rotation << ' ' << tolerance.translation << ' ' << rms_radius << '\n';
    }
#endif
    runs[0] = align_bilateral_conditional(
        fixed_coarse, moving_coarse, *fixed_coarse_tree,
        *moving_coarse_tree, state, std::numeric_limits<double>::infinity(),
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
        use_coarse_aggregation ? aggregation_neighbors : kCoarseNeighbors,
#else
        kCoarseNeighbors,
#endif
        kCaptureTemperature, coarse_bandwidth * coarse_bandwidth, 0.0, kCaptureOutlierEnergy,
        kCaptureIterations
#ifdef GCVO_MRFPN_INTENSITY_CAPTURE
        , &fixed_coarse_features, &moving_coarse_features, 0.05
#endif
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
#ifdef GCVO_MRFPN_INTENSITY_CAPTURE
#error "hybrid coarse protocol does not include feature terms"
#endif
        , nullptr, nullptr, 0.05, false, false, std::numeric_limits<double>::infinity(),
#ifdef GCVO_COARSE_DENSE_CORRECTOR_20261005
          coarse_warm_rotation_tolerance, coarse_warm_translation_tolerance,
#else
          0.1*M_PI/180.0, 1.0e-3,
#endif
          0, use_coarse_aggregation ? &aggregation_inputs : nullptr
#endif
        );
#ifdef GCVO_COARSE_MOMENT_AGGREGATION_20261005
    if (use_coarse_aggregation && std::getenv("FPCVO_COARSE_AUDIT")) {
      // Correctness-only extra evaluation AFTER the measured coarse solve.
      // Never set this environment variable in timing captures.
      GpuKnnPair audit_pair(fixed_coarse, moving_coarse, aggregation_inputs, aggregation_neighbors);
      Eigen::Isometry3d audit_pose = Eigen::Isometry3d::Identity();
      audit_pose.matrix() = runs[0].transform;
      const auto audit = bilateral_system(fixed_coarse, moving_coarse, *fixed_coarse_tree, *moving_coarse_tree,
          audit_pose, std::numeric_limits<double>::infinity(), aggregation_neighbors, kCaptureTemperature,
          coarse_bandwidth*coarse_bandwidth, 0.0, kCaptureOutlierEnergy,
          nullptr, nullptr, 0.05, false, false, std::numeric_limits<double>::infinity(), false, 0,
          nullptr, false, nullptr, nullptr, &audit_pair);
      std::cout << std::setprecision(17) << "COARSE_AGGREGATION_SYSTEM " << audit.error << ' ' << audit.queries;
      for (int r = 0; r < 6; ++r) std::cout << ' ' << audit.gradient[r];
      for (int r = 0; r < 6; ++r)
        for (int c = 0; c < 6; ++c) std::cout << ' ' << audit.hessian(r,c);
      std::cout << '\n';
    }
#endif
#ifdef GCVO_COARSE_DENSE_CORRECTOR_20261005
    if (coarse_dense_corrector_20261005::active(coarse_solver_policy, use_coarse_aggregation)) {
      // Moments supply only the initial state of the ORIGINAL dense coarse
      // objective. Both native solve timers are retained and counted. This is
      // one sequential pose state, never a choice between expert outputs.
      std::cout << std::setprecision(17) << "COARSE_SOLVER "
                << coarse_dense_corrector_20261005::name(coarse_solver_policy) << " active\n"
                << "COARSE_WARM_STATE " << runs[0].converged << ' ' << runs[0].iterations
                << ' ' << runs[0].inliers << ' ' << runs[0].error << '\n';
      print_transform("COARSE_WARM_POSE FPN SOLVER", runs[0].transform);
#ifdef GCVO_AFFINE_ANCHORED_SOLVER_20261006
      if(affine_anchored_enabled) {
        std::cout<<"AFFINE_ANCHORED_SOLVER response_batch active\n";
        runs[0]=align_affine_anchored_20261006(fixed_coarse,moving_coarse,*fixed_coarse_tree,*moving_coarse_tree,
            runs[0].transform,kCaptureTemperature,coarse_bandwidth*coarse_bandwidth,kCaptureOutlierEnergy,
            kCaptureIterations,medium_bandwidth);
      }else
#endif
#ifdef GCVO_COARSE_EVENT_SOLVER_20261005
      if (event_name=="response_v1") {
        std::cout<<"COARSE_EVENT_SOLVER response_v1 active\n";
        runs[0]=align_coarse_event_response_20261005(
            fixed_coarse,moving_coarse,*fixed_coarse_tree,*moving_coarse_tree,aggregation_inputs,
            runs[0].transform,kCaptureTemperature,coarse_bandwidth*coarse_bandwidth,
            kCaptureOutlierEnergy,kCaptureIterations,medium_bandwidth);
      } else
#endif
      runs[0] = align_bilateral_conditional(
          fixed_coarse, moving_coarse, *fixed_coarse_tree, *moving_coarse_tree,
          runs[0].transform, std::numeric_limits<double>::infinity(), kCoarseNeighbors,
          kCaptureTemperature, coarse_bandwidth * coarse_bandwidth, 0.0,
          kCaptureOutlierEnergy, kCaptureIterations);
    } else if (coarse_solver_policy != coarse_dense_corrector_20261005::Policy::unchanged) {
      std::cout << "COARSE_SOLVER " << coarse_dense_corrector_20261005::name(coarse_solver_policy)
                << " bypass_extent\n";
    }
#endif
#if defined(GCVO_MRFPN_COARSE_TRANSLATION_ONLY) || \
    defined(GCVO_MRFPN_CAPTURE_TRANSLATION_ONLY)
    {
      // Keep only the coarse translation; leave rotation estimation to the
      // later stages so the large-motion traversal cannot inject a rotational
      // bias.
      Eigen::Matrix4d translation_only = Eigen::Matrix4d::Identity();
      translation_only.block<3, 1>(0, 3) = runs[0].transform.block<3, 1>(0, 3);
      runs[0].transform = translation_only;
    }
#endif
    state = runs[0].transform;
#ifdef GCVO_AFFINE_MEASURED_MEDIUM_20261006
#ifndef GCVO_AFFINE_MEASURED_RESPONSE_ONLY_20261006
#error "medium measured response requires the registered lean single-step solver"
#endif
    if(affine_anchored_enabled) {
      runs[1]=align_affine_anchored_20261006(
          fixed_medium,moving_medium,*fixed_medium_tree,*moving_medium_tree,state,
          kCaptureTemperature,medium_bandwidth*medium_bandwidth,kCaptureOutlierEnergy,
          kCaptureIterations,medium_bandwidth,.1*M_PI/180.,1e-3,16);
    }else
#endif
    runs[1] = align_bilateral_conditional(
        fixed_medium, moving_medium, *fixed_medium_tree,
        *moving_medium_tree, state, std::numeric_limits<double>::infinity(),
        16, kCaptureTemperature, medium_bandwidth * medium_bandwidth, 0.0, kCaptureOutlierEnergy,
        kCaptureIterations
#ifdef GCVO_MRFPN_INTENSITY_CAPTURE
        , &fixed_medium_features, &moving_medium_features, 0.05
#endif
        );
#ifdef GCVO_MRFPN_CAPTURE_TRANSLATION_ONLY
    {
      Eigen::Matrix4d translation_only = Eigen::Matrix4d::Identity();
      translation_only.block<3, 1>(0, 3) = runs[1].transform.block<3, 1>(0, 3);
      runs[1].transform = translation_only;
    }
#endif
    state = runs[1].transform;
#endif
#ifdef GCVO_MRFPN_TRIM_CAPTURE_ONLY
    // The overlap-robust capture continuation has finished. The fine and
    // endpoint stages use the unchanged frozen objective and one pose state.
    diagnostic_query_trim_enabled = false;
#endif
#ifdef GCVO_MRFPN_FINE_INITIAL_OVERRIDE
    state = diagnostic_fine_initial;
    std::cout << std::setprecision(17);
    print_transform("FINE_OVERRIDE_POSE FPN DIAGNOSTIC", state);
#endif
#ifdef GCVO_MRFPN_SECANT_PATH_AUDIT
    const Eigen::Matrix4d audit_secant =
        runs[0].transform.inverse() * runs[1].transform;
    const double audit_secant_translation =
        audit_secant.block<3, 1>(0, 3).norm();
    const double audit_max_fraction =
        audit_secant_translation > 0.0
            ? fine_voxel / audit_secant_translation
            : 0.0;
    for (int sample = 0; sample <= 12; ++sample) {
      const double fraction =
          audit_max_fraction * static_cast<double>(sample) / 12.0;
      const Eigen::Matrix4d candidate =
          state * interpolate_transform(Eigen::Matrix4d::Identity(),
                                        audit_secant, fraction)
                      .matrix();
      Eigen::Isometry3d candidate_iso = Eigen::Isometry3d::Identity();
      candidate_iso.matrix() = candidate;
      const ConditionalSystem score = bilateral_system(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          candidate_iso, std::numeric_limits<double>::infinity(), 4, 1.0,
          0.0001, 0.0, std::numeric_limits<double>::infinity());
      std::cout << std::setprecision(17) << "SECANT_PATH_AUDIT " << sample
                << ' ' << fraction << ' ' << score.error << ' '
                << candidate(0, 3) << ' ' << candidate(1, 3) << ' '
                << candidate(2, 3) << '\n';
    }
#endif
#ifdef GCVO_MRFPN_SECANT_PREDICTOR
    // Follow the single stationary branch across the next scale with a
    // bounded group-secant predictor, then let the unchanged fine objective
    // correct it. The cap is tied to the next discretization scale.
    const Eigen::Matrix4d coarse_to_medium =
        runs[0].transform.inverse() * runs[1].transform;
    const double secant_translation =
        coarse_to_medium.block<3, 1>(0, 3).norm();
#ifdef GCVO_MRFPN_PREDICTOR_CAP_FRACTION
    // Ablation knob for the secant translation cap (default 0.5 * fine_voxel).
    const double predictor_cap = GCVO_MRFPN_PREDICTOR_CAP_FRACTION * fine_voxel;
#else
    const double predictor_cap = 0.5 * fine_voxel;
#endif
    const double predictor_fraction =
        secant_translation > 0.0
            ? std::min(1.0, predictor_cap / secant_translation)
            : 0.0;
    Eigen::Matrix4d predictor_increment = coarse_to_medium;
#ifdef GCVO_MRFPN_TRANSLATION_ONLY_PREDICTOR
    predictor_increment.block<3, 3>(0, 0).setIdentity();
#elif defined(GCVO_MRFPN_ROTATION_ONLY_PREDICTOR)
    // Translation is already nearly unbiased at the medium scale.  Do not
    // extrapolate its scale-dependent secant into the fine objective; retain
    // only the rotational continuation needed for capture.
    predictor_increment.block<3, 1>(0, 3).setZero();
#endif
    state = state * interpolate_transform(
                        Eigen::Matrix4d::Identity(), predictor_increment,
                        predictor_fraction)
                        .matrix();
    std::cout << std::setprecision(17) << "PREDICTOR "
              << predictor_fraction << ' ' << secant_translation << ' '
              << predictor_cap << '\n';
    print_transform("PREDICTOR_POSE FPN SINGLE_STATE", state);
#endif
#ifdef GCVO_MRFPN_FINE_TRANSLATION_ONLY
    // Keep the (medium/predictor) rotation and refine translation only at the
    // fine scale: the fine rotation is dominated by the sampling artifact.
    const Eigen::Matrix3d fine_rotation_in = state.block<3, 3>(0, 0);
#endif
#ifdef GCVO_MRFPN_FINE_PITCH_FREEZE
    // The fine-scale pitch increment is dominated by the two-scan sampling
    // artifact (see REPORT_WAYMO_DRIFT_DIAGNOSIS_2026-09-22).  Keep the pitch
    // from the medium/predictor state and let the fine stage refine yaw, roll
    // and translation.
    const Eigen::Matrix3d pitch_freeze_reference = state.block<3, 3>(0, 0);
#endif
#ifdef GCVO_MRFPN_BANDWIDTH_PATH_AUDIT
    // Diagnostic branches only: every branch starts from the identical
    // 0.5 m state and is printed independently. None is selected as output.
    constexpr std::array<double, 5> kAuditBandwidths{
        0.1, 0.05623413251903491, 0.03162277660168379,
        0.01778279410038923, 0.01};
    for (double bandwidth : kAuditBandwidths) {
      const Run audit = align_bilateral_conditional(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
          std::numeric_limits<double>::infinity(), 16, 1.0,
          bandwidth * bandwidth, 0.0,
          std::numeric_limits<double>::infinity(), 20);
      std::cout << std::setprecision(17) << "BANDWIDTH_AUDIT " << bandwidth
                << ' ' << audit.converged << ' ' << audit.iterations << ' '
                << audit.inliers << ' ' << audit.error << '\n';
      print_transform("BANDWIDTH_AUDIT_POSE FPN DIAGNOSTIC",
                      audit.transform);
    }
#endif
#ifdef GCVO_MRFPN_FINE_NEIGHBORS
    constexpr int kFineCaptureNeighbors = GCVO_MRFPN_FINE_NEIGHBORS;
    constexpr int kFineEndpointNeighbors = GCVO_MRFPN_FINE_NEIGHBORS;
#else
#if defined(GCVO_MRFPN_FINE_WIDE_SUPPORT) || \
    defined(GCVO_MRFPN_FINE_COMPLETE_SUPPORT)
    constexpr int kFineCaptureNeighbors = 16;
#else
    constexpr int kFineCaptureNeighbors = 4;
#endif
#ifdef GCVO_MRFPN_FINE_COMPLETE_SUPPORT
    constexpr int kFineEndpointNeighbors = 16;
#else
    constexpr int kFineEndpointNeighbors = 4;
#endif
#endif
#ifdef GCVO_MRFPN_ENDPOINT_OUTLIER_ENERGY
    constexpr double kEndpointOutlierEnergyDefault =
        GCVO_MRFPN_ENDPOINT_OUTLIER_ENERGY;
#elif defined(GCVO_MRFPN_ENDPOINT_OUTLIER) && \
    !defined(GCVO_MRFPN_NO_ENDPOINT_OUTLIER)
    constexpr double kEndpointOutlierEnergyDefault = kChiSquare99HalfEnergy;
#else
    constexpr double kEndpointOutlierEnergyDefault =
        std::numeric_limits<double>::infinity();
#endif
#ifdef GCVO_MRFPN_EXTENT_ENDPOINT_ENERGY
    const double kEndpointOutlierEnergy =
        extent_capture ? static_cast<double>(GCVO_MRFPN_EXTENT_ENDPOINT_ENERGY)
                       : kEndpointOutlierEnergyDefault;
#else
    const double kEndpointOutlierEnergy =
        extent_capture ? 0.2 : kEndpointOutlierEnergyDefault;
#endif
#ifdef GCVO_MRFPN_FINE_INITIAL_OVERRIDE
    Eigen::Isometry3d diagnostic_fine_state = Eigen::Isometry3d::Identity();
    diagnostic_fine_state.matrix() = state;
    const ConditionalSystem diagnostic_fine_system = bilateral_system(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
        diagnostic_fine_state, local_support, 4, 1.0, 0.0, 0.0,
        kEndpointOutlierEnergy
#ifdef GCVO_MRFPN_SYSDUMP_FULL_HESSIAN
        , nullptr, nullptr, 0.05, true
#endif
        );
    std::cout << std::setprecision(17) << "FINE_OVERRIDE_SYSTEM "
              << diagnostic_fine_system.queries << ' '
              << diagnostic_fine_system.error;
    for (int index = 0; index < 6; ++index)
      std::cout << ' ' << diagnostic_fine_system.gradient(index);
    std::cout << '\n';
#ifdef GCVO_MRFPN_GT_DIRECTION_SCORE_AUDIT
    // Oracle mechanism audit only: decompose the unchanged bilateral score at
    // the caller-supplied pose.  Both directions are evaluated on the same
    // pose and support; neither is selected or returned as an estimator.
    const ConditionalSystem diagnostic_fine_forward = conditional_direction(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
        diagnostic_fine_state, local_support, 4, 1.0, 0.0, 0.0,
        kEndpointOutlierEnergy, true
#ifdef GCVO_MRFPN_SYSDUMP_FULL_HESSIAN
        , nullptr, nullptr, 0.05, true
#endif
        );
    const ConditionalSystem diagnostic_fine_reverse = conditional_direction(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
        diagnostic_fine_state, local_support, 4, 1.0, 0.0, 0.0,
        kEndpointOutlierEnergy, false
#ifdef GCVO_MRFPN_SYSDUMP_FULL_HESSIAN
        , nullptr, nullptr, 0.05, true
#endif
        );
    const auto print_gt_direction_system = [](const char* label,
                                               const ConditionalSystem& system) {
      std::cout << std::setprecision(17) << "GT_DIRECTION_SYSTEM " << label
                << ' ' << system.queries << ' ' << system.error;
      for (int index = 0; index < 6; ++index)
        std::cout << ' ' << system.gradient(index);
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
          std::cout << ' ' << system.hessian(row, column);
      std::cout << '\n';
    };
    print_gt_direction_system("FORWARD", diagnostic_fine_forward);
    print_gt_direction_system("REVERSE", diagnostic_fine_reverse);
#endif
#endif
#if defined(GCVO_MRFPN_JOINT_SCALE_ENDPOINT) || \
    defined(GCVO_MRFPN_JOINT_SCALE_TRANSITION)
    runs[2] = align_joint_scale_endpoint(
        fixed_medium, moving_medium, *fixed_medium_tree, *moving_medium_tree,
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_CONORMAL_ENDPOINT)
    runs[2] = align_conormal_surface(
        fixed_fine_conormal, moving_fine_conormal, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 4, 1.0,
        kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_PATCH_ENDPOINT)
    runs[2] = align_centered_patch_fpn(
        fixed_fine_patch, moving_fine_patch, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 4, 1.0,
        kEndpointOutlierEnergy);
#else
#ifdef GCVO_AFFINE_MEASURED_FINE_20261006
#if !defined(GCVO_MRFPN_DIRECT_ENDPOINT_AFTER_PREDICTOR) || defined(GCVO_MRFPN_FINE_BANDWIDTH_FACTOR) || \
    defined(GCVO_MRFPN_FINE_EXACT_COVARIANCE_GRADIENT) || defined(GCVO_FPN_PROFILE_ENDPOINT_ONLY) || \
    defined(GCVO_MRFPN_ENDPOINT_ITERATIONS)
#error "measured fine supports only the original direct denseK4/BW0 finite endpoints"
#endif
    if(affine_anchored_enabled && use_coarse_aggregation && !extent_capture) {
      if(kFineEndpointNeighbors!=4 || kEndpointPosteriorCurvature)throw std::invalid_argument("altered measured fine target");
      runs[2]=align_affine_anchored_20261006(fixed_fine,moving_fine,*fixed_fine_tree,*moving_fine_tree,state,
          1.,0.,kEndpointOutlierEnergy,20,fine_voxel,.1*M_PI/180.,1e-3,4,local_support);
    }else
#endif
    runs[2] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
#ifdef GCVO_MRFPN_DIRECT_ENDPOINT_AFTER_PREDICTOR
        local_support,
        kFineEndpointNeighbors,
        1.0,
#ifdef GCVO_MRFPN_FINE_BANDWIDTH_FACTOR
        (GCVO_MRFPN_FINE_BANDWIDTH_FACTOR * fine_voxel) *
            (GCVO_MRFPN_FINE_BANDWIDTH_FACTOR * fine_voxel),
#else
        0.0,
#endif
        0.0,
#else
        std::numeric_limits<double>::infinity(), kFineCaptureNeighbors, 1.0,
        0.0001, 0.0,
#endif
        kEndpointOutlierEnergy,
#ifdef GCVO_MRFPN_ENDPOINT_ITERATIONS
        GCVO_MRFPN_ENDPOINT_ITERATIONS,
#else
        20,
#endif
        nullptr, nullptr, 0.05,
        kEndpointPosteriorCurvature
#ifdef GCVO_MRFPN_FINE_EXACT_COVARIANCE_GRADIENT
        , true
#endif
        );
#endif
    state = runs[2].transform;
#ifdef GCVO_MRFPN_SUPERFINE_BLOCK_AUDIT
    {
      Eigen::Isometry3d audit_state = Eigen::Isometry3d::Identity();
      audit_state.matrix() = state;
      const ConditionalSystem audit = bilateral_system(
          fixed_superfine, moving_superfine, *fixed_superfine_tree,
          *moving_superfine_tree, audit_state, local_support, 4, 1.0, 0.0,
          0.0, kEndpointOutlierEnergy);
      const Eigen::Matrix3d h_rr = audit.hessian.block<3, 3>(0, 0);
      const Eigen::Matrix3d h_rt = audit.hessian.block<3, 3>(0, 3);
      const Eigen::Matrix3d h_tt = audit.hessian.block<3, 3>(3, 3);
      const Eigen::Vector3d g_r = audit.gradient.head<3>();
      const Eigen::Vector3d g_t = audit.gradient.tail<3>();
      const Eigen::Vector3d rotation_only = -h_rr.ldlt().solve(g_r);
      const Eigen::Vector3d translation_only = -h_tt.ldlt().solve(g_t);
      const Eigen::Matrix3d profiled_hessian =
          h_rr - h_rt * h_tt.ldlt().solve(h_rt.transpose());
      const Eigen::Vector3d profiled_gradient =
          g_r - h_rt * h_tt.ldlt().solve(g_t);
      const Eigen::Vector3d profiled_rotation =
          -profiled_hessian.ldlt().solve(profiled_gradient);
      const Eigen::Vector3d profiled_translation =
          -h_tt.ldlt().solve(g_t + h_rt.transpose() * profiled_rotation);
      std::cout << std::setprecision(17) << "SUPERFINE_BLOCK_AUDIT";
      for (int index = 0; index < 6; ++index)
        std::cout << ' ' << audit.gradient(index);
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
          std::cout << ' ' << audit.hessian(row, column);
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << rotation_only(index);
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << translation_only(index);
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << profiled_rotation(index);
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << profiled_translation(index);
      std::cout << '\n';
    }
#endif
#ifdef GCVO_MRFPN_SUPERFINE_TRANSLATION_ENDPOINT
    {
      const Run fine_anchor = align_bilateral_conditional(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
          local_support, 4, kEndpointTemperature, 0.0, 0.0, kEndpointOutlierEnergy, 20);
      state = fine_anchor.transform;
      std::cout << std::setprecision(17) << "FINE_ANCHOR "
                << fine_anchor.converged << ' ' << fine_anchor.iterations
                << ' ' << fine_anchor.inliers << ' ' << fine_anchor.error
                << '\n';
      print_transform("FINE_ANCHOR_POSE FPN SINGLE_STATE", state);
    }
    runs[3] = align_translation_endpoint(
        fixed_superfine, moving_superfine, *fixed_superfine_tree,
        *moving_superfine_tree, state, local_support, kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_NESTED_TAIL_TRANSLATION_ENDPOINT)
    {
      const Run fine_anchor = align_bilateral_conditional(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
          local_support, 4, kEndpointTemperature, 0.0, 0.0, kEndpointOutlierEnergy, 20);
      state = fine_anchor.transform;
      std::cout << std::setprecision(17) << "FINE_ANCHOR "
                << fine_anchor.converged << ' ' << fine_anchor.iterations
                << ' ' << fine_anchor.inliers << ' ' << fine_anchor.error
                << '\n';
      print_transform("FINE_ANCHOR_POSE FPN SINGLE_STATE", state);
    }
    runs[3] = align_translation_endpoint(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, kEndpointOutlierEnergy, true);
#elif defined(GCVO_MRFPN_SUPERFINE_ENDPOINT)
    runs[3] = align_bilateral_conditional(
        fixed_superfine, moving_superfine, *fixed_superfine_tree,
        *moving_superfine_tree, state, local_support, 4, 1.0, 0.0, 0.0,
        kEndpointOutlierEnergy, 20);
#elif defined(GCVO_MRFPN_JOINT_SCALE_ENDPOINT)
    runs[3] = align_joint_scale_endpoint(
        fixed_medium, moving_medium, *fixed_medium_tree, *moving_medium_tree,
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_SURFACE_RADIUS_ENDPOINT)
    runs[3] = align_bilateral_conditional(
        *fixed_fine_base, *moving_fine_base, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 32, 1.0, 0.0, 0.0,
        kEndpointOutlierEnergy, 20, nullptr, nullptr, 0.05, false, false,
        local_support * local_support);
#elif defined(GCVO_MRFPN_NESTED_TAIL_ENDPOINT)
    runs[3] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, 32, 1.0, 0.0, 0.0, kEndpointOutlierEnergy, 20,
        nullptr, nullptr, 0.05, false, false,
        local_support * local_support, 0.1 * M_PI / 180.0, 1.0e-3, 4);
#elif defined(GCVO_MRFPN_CONTINUOUS_RADIUS_ENDPOINT) || \
    defined(GCVO_MRFPN_CONTINUOUS_RADIUS_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_FINE_INTENSITY_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_INFORMATION_ROTATION_ANCHOR)
    runs[3] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, 32, 1.0, 0.0, 0.0, kEndpointOutlierEnergy, 20,
        nullptr, nullptr, 0.05, false, false,
        local_support * local_support);
#elif defined(GCVO_MRFPN_EXACT_COVARIANCE_GRADIENT)
    {
      Eigen::Isometry3d check_state = Eigen::Isometry3d::Identity();
      check_state.matrix() = state;
      const ConditionalSystem analytic = bilateral_system(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          check_state, local_support, 4, 1.0, 0.0, 0.0,
          kEndpointOutlierEnergy, nullptr, nullptr, 0.05, false, true);
      Eigen::Matrix<double, 6, 1> finite_difference;
      constexpr double kDifferenceStep = 1.0e-6;
      for (int axis = 0; axis < 6; ++axis) {
        Eigen::Matrix<double, 6, 1> step =
            Eigen::Matrix<double, 6, 1>::Zero();
        step(axis) = kDifferenceStep;
        const ConditionalSystem plus = bilateral_system(
            fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
            check_state * small_gicp::se3_exp(step), local_support, 4, 1.0,
            0.0, 0.0, kEndpointOutlierEnergy);
        const ConditionalSystem minus = bilateral_system(
            fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
            check_state * small_gicp::se3_exp(-step), local_support, 4, 1.0,
            0.0, 0.0, kEndpointOutlierEnergy);
        finite_difference(axis) =
            (plus.error - minus.error) / (2.0 * kDifferenceStep);
      }
      std::cout << std::setprecision(17) << "EXACT_COVARIANCE_GRADIENT_CHECK";
      for (int axis = 0; axis < 6; ++axis)
        std::cout << ' ' << analytic.gradient(axis);
      for (int axis = 0; axis < 6; ++axis)
        std::cout << ' ' << finite_difference(axis);
      std::cout << '\n';
    }
    runs[3] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, 4, kEndpointTemperature, 0.0, 0.0, kEndpointOutlierEnergy, 20,
        nullptr, nullptr, 0.05, false, true,
        std::numeric_limits<double>::infinity(), 1.0e-5, 1.0e-5);
#elif defined(GCVO_MRFPN_EXACT_FINE_CURVATURE)
    runs[3] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, 4, kEndpointTemperature, 0.0, 0.0, kEndpointOutlierEnergy, 20,
        nullptr, nullptr, 0.05, true);
#elif defined(GCVO_MRFPN_CONORMAL_ENDPOINT)
    runs[3] = align_conormal_surface(
        fixed_fine_conormal, moving_fine_conormal, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 4, 1.0,
        kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_PATCH_ENDPOINT)
    runs[3] = align_centered_patch_fpn(
        fixed_fine_patch, moving_fine_patch, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 4, 1.0,
        kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_LATENT_STRATUM_ENDPOINT)
    runs[3] = align_latent_stratum_surface(
        fixed_fine_stratum, moving_fine_stratum, *fixed_fine_tree,
        *moving_fine_tree, state, local_support, 4, intrinsic_scale,
        kEndpointOutlierEnergy);
#elif defined(GCVO_MRFPN_SENSOR_CELL_ENDPOINT) || \
    defined(GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL) || \
    defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
    runs[3] = align_sensor_cell_surface(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
        fixed_sensor_cells, moving_sensor_cells, state, local_support,
        kEndpointOutlierEnergy);
#else
#ifdef GCVO_AFFINE_MEASURED_FINE_20261006
    if(affine_anchored_enabled && use_coarse_aggregation && !extent_capture) {
      if(kFineEndpointNeighbors!=4 || kEndpointPosteriorCurvature)throw std::invalid_argument("altered measured terminal target");
      runs[3]=align_affine_anchored_20261006(fixed_fine,moving_fine,*fixed_fine_tree,*moving_fine_tree,state,
          1.,0.,kEndpointOutlierEnergy,20,fine_voxel,.1*M_PI/180.,1e-3,4,local_support);
    }else
#endif
    runs[3] = align_bilateral_conditional(
        fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree, state,
        local_support, kFineEndpointNeighbors, 1.0,
#ifdef GCVO_MRFPN_FINE_BANDWIDTH_FACTOR
        (GCVO_MRFPN_FINE_BANDWIDTH_FACTOR * fine_voxel) *
            (GCVO_MRFPN_FINE_BANDWIDTH_FACTOR * fine_voxel),
#else
        0.0,
#endif
        0.0,
        kEndpointOutlierEnergy,
#ifdef GCVO_MRFPN_ENDPOINT_ITERATIONS
        GCVO_MRFPN_ENDPOINT_ITERATIONS,
#else
        20,
#endif
        nullptr, nullptr, 0.05,
        kEndpointPosteriorCurvature
#ifdef GCVO_MRFPN_FINE_EXACT_COVARIANCE_GRADIENT
        , true
#endif
        );
#endif

#ifdef GCVO_MRFPN_FINE_RGBD_PIXEL_ROTATION_PROFILE
    {
      const Run fine = runs[3];
      print_transform("FINE_POSE FPN SINGLE_STATE", fine.transform);
      runs[3] = profiled_rgbd_pixel_rotation_step(
          fixed_fine_rgbd_pixel, moving_fine_rgbd_pixel,
          fixed_fine, moving_fine, *fixed_fine_tree,
          *moving_fine_tree, fine.transform, local_support,
          kEndpointOutlierEnergy
#ifdef GCVO_MRFPN_RGBD_COLOR_PROFILE
          , &fixed_rgbd_profile_features, &moving_rgbd_profile_features
#endif
          );
    }
#endif

#ifdef GCVO_MRFPN_SUPERFINE_ROTATION_ANCHOR
    {
      const Run fine = runs[3];
      print_transform("FINE_POSE FPN SINGLE_STATE", fine.transform);
      runs[3] = align_rotation_endpoint(
          fixed_superfine, moving_superfine, *fixed_superfine_tree,
          *moving_superfine_tree, fine.transform, local_support,
          kEndpointOutlierEnergy);
      std::cout << std::setprecision(17) << "SUPERFINE_ROTATION_ANCHOR "
                << runs[3].converged << ' ' << runs[3].iterations << ' '
                << runs[3].inliers << ' ' << runs[3].error << '\n';
    }
#endif

#if defined(GCVO_MRFPN_CONTINUOUS_RADIUS_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_FINE_INTENSITY_ROTATION_ANCHOR) || \
    defined(GCVO_MRFPN_INFORMATION_ROTATION_ANCHOR)
    {
      const Run continuous = runs[3];
      print_transform("CONTINUOUS_POSE FPN SINGLE_STATE",
                      continuous.transform);
      runs[3] = align_rotation_endpoint(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          continuous.transform, local_support, kEndpointOutlierEnergy
#ifdef GCVO_MRFPN_FINE_INTENSITY_ROTATION_ANCHOR
          , &fixed_fine_features, &moving_fine_features
#endif
          );
      std::cout << std::setprecision(17) << "ROTATION_ANCHOR "
                << runs[3].converged << ' ' << runs[3].iterations << ' '
                << runs[3].inliers << ' ' << runs[3].error << '\n';
    }
#endif

#ifdef GCVO_MRFPN_K4_K32_MOMENT_AUDIT
    {
      Eigen::Isometry3d audit_state = Eigen::Isometry3d::Identity();
      audit_state.matrix() = runs[3].transform;
      const ConditionalSystem four = bilateral_system(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          audit_state, local_support, 4, 1.0, 0.0, 0.0,
          kEndpointOutlierEnergy);
      const ConditionalSystem thirty_two = bilateral_system(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          audit_state, local_support, 32, 1.0, 0.0, 0.0,
          kEndpointOutlierEnergy, nullptr, nullptr, 0.05, false, false,
          local_support * local_support);
      print_conditional_system("K4", four);
      print_conditional_system("K32", thirty_two);
      print_posterior_position_audit(
          "K32_FORWARD", audit_posterior_position_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, true));
      print_posterior_position_audit(
          "K32_REVERSE", audit_posterior_position_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, false));
      print_posterior_position_audit(
          "NESTED_FORWARD", audit_posterior_position_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, true, 4));
      print_posterior_position_audit(
          "NESTED_REVERSE", audit_posterior_position_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, false, 4));
    }
#endif

#ifdef GCVO_MRFPN_DIRECTION_DISAGREEMENT_AUDIT
    {
      Eigen::Isometry3d audit_state = Eigen::Isometry3d::Identity();
      audit_state.matrix() = runs[3].transform;
      const ConditionalSystem forward = conditional_direction(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          audit_state, local_support, 4, 1.0, 0.0, 0.0,
          kEndpointOutlierEnergy, true);
      const ConditionalSystem reverse = conditional_direction(
          fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
          audit_state, local_support, 4, 1.0, 0.0, 0.0,
          kEndpointOutlierEnergy, false);
      std::cout << std::setprecision(17) << "DIRECTION_AUDIT";
      for (int index = 0; index < 6; ++index)
        std::cout << ' ' << forward.gradient(index);
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
          std::cout << ' ' << forward.hessian(row, column);
      for (int index = 0; index < 6; ++index)
        std::cout << ' ' << reverse.gradient(index);
      for (int row = 0; row < 6; ++row)
        for (int column = 0; column < 6; ++column)
          std::cout << ' ' << reverse.hessian(row, column);
      std::cout << ' ' << forward.queries << ' ' << reverse.queries << '\n';
    }
#endif

#ifdef GCVO_MRFPN_GICP_ROOT_AUDIT
    {
      // Diagnostic only.  Both roots begin at the sealed continuous-overlap
      // endpoint; neither is selected, fused, or returned as the method pose.
      const small_gicp::RegistrationResult forward = audit_gicp_root(
          *fixed_fine_base, *moving_fine_base, *fixed_fine_tree,
          runs[3].transform, local_support);
      const small_gicp::RegistrationResult reverse = audit_gicp_root(
          *moving_fine_base, *fixed_fine_base, *moving_fine_tree,
          runs[3].transform.inverse(), local_support);
      std::cout << std::setprecision(17) << "GICP_ROOT_AUDIT FORWARD "
                << forward.converged << ' ' << forward.iterations << ' '
                << forward.num_inliers << ' ' << forward.error << '\n';
      print_transform("GICP_ROOT_AUDIT_POSE FORWARD DIAGNOSTIC",
                      forward.T_target_source.matrix());
      std::cout << std::setprecision(17) << "GICP_ROOT_AUDIT REVERSE "
                << reverse.converged << ' ' << reverse.iterations << ' '
                << reverse.num_inliers << ' ' << reverse.error << '\n';
      print_transform("GICP_ROOT_AUDIT_POSE REVERSE_INVERTED DIAGNOSTIC",
                      reverse.T_target_source.inverse().matrix());
#ifdef GCVO_MRFPN_FINE_INITIAL_OVERRIDE
      // Oracle diagnostics: compare alternate geometric objectives when all
      // are initialized at the identical supplied pose. These poses are never
      // selected or returned by the FPN estimator.
      for (const auto& factor : std::array<std::pair<const char*,
               small_gicp::RegistrationSetting::RegistrationType>, 2>{{
               {"GICP", small_gicp::RegistrationSetting::GICP},
               {"PLANE_ICP", small_gicp::RegistrationSetting::PLANE_ICP}}}) {
        const small_gicp::RegistrationResult gt_forward = audit_gicp_root(
            *fixed_fine_base, *moving_fine_base, *fixed_fine_tree,
            diagnostic_fine_initial, local_support, factor.second);
        const small_gicp::RegistrationResult gt_reverse = audit_gicp_root(
            *moving_fine_base, *fixed_fine_base, *moving_fine_tree,
            diagnostic_fine_initial.inverse(), local_support, factor.second);
        const Eigen::Matrix4d gt_reverse_inverted =
            gt_reverse.T_target_source.inverse().matrix();
        const Eigen::Matrix4d gt_symmetric = pose_midpoint(
            gt_forward.T_target_source.matrix(), gt_reverse_inverted);
        std::cout << "GT_ROOT_AUDIT " << factor.first << " FORWARD "
                  << gt_forward.converged << ' ' << gt_forward.iterations
                  << ' ' << gt_forward.num_inliers << ' ' << gt_forward.error
                  << '\n';
        print_transform(std::string("GT_ROOT_AUDIT_POSE ") + factor.first +
                            " FORWARD DIAGNOSTIC",
                        gt_forward.T_target_source.matrix());
        print_transform(std::string("GT_ROOT_AUDIT_POSE ") + factor.first +
                            " REVERSE_INVERTED DIAGNOSTIC",
                        gt_reverse_inverted);
        print_transform(std::string("GT_ROOT_AUDIT_POSE ") + factor.first +
                            " SYMMETRIC DIAGNOSTIC",
                        gt_symmetric);
      }
#endif
    }
#endif

#ifdef GCVO_MRFPN_POSTERIOR_INFORMATION_AUDIT
    {
      Eigen::Isometry3d audit_state = Eigen::Isometry3d::Identity();
      audit_state.matrix() = runs[3].transform;
      print_posterior_information_audit(
          "FORWARD", audit_posterior_information_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, true));
      print_posterior_information_audit(
          "REVERSE", audit_posterior_information_direction(
              fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
              audit_state, local_support, kEndpointOutlierEnergy, false));
    }
#endif

#ifdef GCVO_SPEED_PROFILE
    speed_mark("four_stage_optimization_and_predictor");
#endif

    const char* development_search = std::getenv("FPCVO_DEV_NATIVE_SEARCH");
    if (development_search && std::string(development_search) == "1" && !extent_capture) {
      Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();
      for (std::size_t index = 0; index < fixed_fine.size(); ++index) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(fixed_fine.cov(index).block<3,3>(0,0));
        if (eig.info() != Eigen::Success) throw std::runtime_error("invalid footprint normal");
        const Eigen::Vector3d normal = eig.eigenvectors().col(0).normalized();
        moment.noalias() += normal * normal.transpose();
      }
      moment /= std::max<std::size_t>(1, fixed_fine.size());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(moment);
      const double ratio = eig.eigenvalues()(0) / eig.eigenvalues()(2);
      int best_seed = 0;
      if (ratio < 0.25) {
        const Eigen::Vector3d axis = eig.eigenvectors().col(0);
        const Run original = runs[3];
        Run best = original;
        for (int seed = -8; seed <= 8; ++seed) {
          if (seed == 0) continue;
          Eigen::Matrix4d initial = original.transform;
          initial.block<3,1>(0,3) += seed * 0.5 * coarse_voxel * axis;
          const Run branch = align_bilateral_conditional(fixed_fine, moving_fine,
              *fixed_fine_tree, *moving_fine_tree, initial, local_support, 4,
              1.0, 0.0, 0.0, kEndpointOutlierEnergy, 20);
          const bool supported = static_cast<double>(branch.inliers) >= 0.9 * original.inliers;
          std::cout << std::setprecision(17) << "DEV_NATIVE_BRANCH " << seed << ' '
                    << supported << ' ' << branch.inliers << ' ' << branch.error << '\n';
          if (supported && std::isfinite(branch.error) && branch.error < best.error) {
            best = branch;
            best_seed = seed;
          }
        }
        runs[3] = best;
      }
      std::cout << std::setprecision(17) << "DEV_NATIVE_SEARCH " << ratio << ' '
                << best_seed << ' ' << runs[3].error << '\n';
    }

    const char* development_scalar = std::getenv("FPCVO_DEV_SCALAR_LEVERAGE");
    if (development_scalar && std::string(development_scalar) == "1" && !extent_capture) {
      const auto extra_started = std::chrono::steady_clock::now();
      Eigen::Matrix3d moment = Eigen::Matrix3d::Zero();
      for (std::size_t index = 0; index < fixed_fine.size(); ++index) {
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(fixed_fine.cov(index).block<3,3>(0,0));
        const Eigen::Vector3d normal = eig.eigenvectors().col(0).normalized();
        moment.noalias() += normal * normal.transpose();
      }
      moment /= std::max<std::size_t>(1, fixed_fine.size());
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eig(moment);
      const double ratio = eig.eigenvalues()(0) / eig.eigenvalues()(2);
      if (ratio < 0.25) {
        const Eigen::Vector3d axis = eig.eigenvectors().col(0);
        const Eigen::Matrix3d inverse =
            (moment + 0.02 * moment.trace() * Eigen::Matrix3d::Identity()).inverse();
        const auto old_fixed = diagnostic_query_masses.at(&fixed_fine);
        const auto old_moving = diagnostic_query_masses.at(&moving_fine);
        const bool old_enabled = diagnostic_query_mass_enabled;
        const auto register_weights = [&](const small_gicp::PointCloud& cloud) {
          std::vector<double> weights(cloud.size());
          double total = 0.0;
          for (std::size_t index = 0; index < cloud.size(); ++index) {
            Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> normal_eig(cloud.cov(index).block<3,3>(0,0));
            const Eigen::Vector3d normal = normal_eig.eigenvectors().col(0).normalized();
            weights[index] = std::clamp(normal.dot(inverse * normal), 0.1, 16.0);
            total += weights[index];
          }
          const double mean = total / std::max<std::size_t>(1, cloud.size());
          for (double& weight : weights) weight /= mean;
          diagnostic_query_masses[&cloud] = std::move(weights);
        };
        register_weights(fixed_fine); register_weights(moving_fine);
        diagnostic_query_mass_enabled = true;
        const Run original = runs[3];
        struct Probe { double displacement; double error; std::size_t queries; Eigen::Matrix4d pose; };
        Run best = original;
        double best_displacement = 0.0;
        int evaluations = 0;
        {
          GpuKnnPair pair(fixed_fine, moving_fine, *fixed_fine_tree, *moving_fine_tree,
                         fixed_fine.size(), moving_fine.size(), 4);
          const auto metric = intrinsic_motion_metric(moving_fine);
          const auto evaluate = [&](double displacement) {
            Eigen::Isometry3d pose = Eigen::Isometry3d::Identity();
            pose.matrix() = original.transform;
            pose.translation() += displacement * axis;
            const auto system = bilateral_system(fixed_fine, moving_fine,
                *fixed_fine_tree, *moving_fine_tree, pose, local_support, 4,
                1.0, 0.0, 0.0, kEndpointOutlierEnergy, nullptr, nullptr, 0.05,
                false, false, std::numeric_limits<double>::infinity(), false, 0,
                &metric, false, nullptr, nullptr, &pair);
            ++evaluations;
            const bool supported = static_cast<double>(system.queries) >= 0.9 * original.inliers;
            std::cout << std::setprecision(17) << "DEV_SCALAR_PROBE " << displacement << ' '
                      << system.error << ' ' << system.queries << ' ' << supported << '\n';
            return Probe{displacement, system.error, system.queries, pose.matrix()};
          };
          const auto score = [&](const Probe& probe) {
            return std::isfinite(probe.error) && static_cast<double>(probe.queries) >= 0.9 * original.inliers
                ? probe.error : std::numeric_limits<double>::infinity();
          };
          const double step = coarse_voxel / 8.0;
          std::vector<Probe> probes;
          for (int offset = -32; offset <= 32; ++offset) probes.push_back(evaluate(offset * step));
          const double original_error = score(probes[32]);
          if (!std::isfinite(original_error)) throw std::runtime_error("invalid scalar reference");
          double best_error = original_error;
          std::vector<std::size_t> minima;
          for (std::size_t index = 0; index < probes.size(); ++index) {
            const double value = score(probes[index]);
            const bool left = index == 0 || value <= score(probes[index-1]);
            const bool right = index+1 == probes.size() || value <= score(probes[index+1]);
            if (std::isfinite(value) && left && right) minima.push_back(index);
          }
          std::sort(minima.begin(), minima.end(), [&](std::size_t a, std::size_t b) {
            const double sa = score(probes[a]), sb = score(probes[b]);
            return sa == sb ? a < b : sa < sb;
          });
          std::vector<std::size_t> selected;
          for (const std::size_t index : minima) {
            bool separated = true;
            for (const std::size_t previous : selected)
              separated = separated && std::abs(probes[index].displacement - probes[previous].displacement) >= fine_voxel;
            if (!separated) continue;
            selected.push_back(index);
            if (selected.size() == 3) break;
          }
          for (const std::size_t index : selected) {
            double lo = probes[index == 0 ? 0 : index-1].displacement;
            double hi = probes[index+1 == probes.size() ? index : index+1].displacement;
            constexpr double golden = 0.6180339887498948482;
            Probe local = probes[index];
            const double tolerance = 0.01 * intrinsic_scale;
            Probe left = evaluate(hi - golden * (hi-lo));
            Probe right = evaluate(lo + golden * (hi-lo));
            int iterations = 0;
            for (; iterations < 16 && hi-lo > tolerance; ++iterations) {
              if (score(left) < score(local)) local = left;
              if (score(right) < score(local)) local = right;
              if (score(left) <= score(right)) {
                hi = right.displacement;
                right = left;
                left = evaluate(hi - golden * (hi-lo));
              } else {
                lo = left.displacement;
                left = right;
                right = evaluate(lo + golden * (hi-lo));
              }
            }
            if (score(left) < score(local)) local = left;
            if (score(right) < score(local)) local = right;
            if (score(local) < best_error) {
              best = original;
              best.transform = local.pose;
              best.error = local.error;
              best.inliers = local.queries;
              best.iterations = iterations;
              best.converged = hi-lo <= tolerance;
              best_error = local.error;
              best_displacement = local.displacement;
            }
          }
          std::cout << std::setprecision(17) << "DEV_SCALAR_SELECTION " << ratio << ' '
                    << best_displacement << ' ' << original_error << ' ' << best_error << ' '
                    << selected.size() << ' ' << evaluations << '\n';
        }
        const double rotation_difference =
            (best.transform.block<3,3>(0,0) - original.transform.block<3,3>(0,0)).cwiseAbs().maxCoeff();
        if (rotation_difference != 0.0) throw std::runtime_error("scalar update changed rotation");
        runs[3] = best;
        diagnostic_query_masses[&fixed_fine] = old_fixed;
        diagnostic_query_masses[&moving_fine] = old_moving;
        diagnostic_query_mass_enabled = old_enabled;
        std::cerr << "SOLVE_SECONDS " << std::setprecision(17)
                  << std::chrono::duration<double>(std::chrono::steady_clock::now() - extra_started).count() << '\n';
        std::cerr << "SOLVER_STATS 0 " << evaluations << " 0 0 0 0\n";
      }
    }
    const std::array<double, 4> kVoxels{coarse_voxel, medium_voxel, 0.0, 0.0};
#ifdef GCVO_MRFPN_DIRECT_ENDPOINT_AFTER_PREDICTOR
    constexpr std::array<int, 4> kNeighbors{32, 16, 4, 4};
    const std::array<double, 4> kBandwidths{coarse_bandwidth, medium_bandwidth, 0.0, 0.0};
#else
    constexpr std::array<int, 4> kNeighbors{
        32, 16, kFineCaptureNeighbors, kFineEndpointNeighbors};
    const std::array<double, 4> kBandwidths{coarse_bandwidth, medium_bandwidth, 0.01, 0.0};
#endif
    std::cout << std::setprecision(17);
    std::cout << "META " << intrinsic_scale << ' ' << fine_voxel << ' '
              << local_support << ' ' << fixed_coarse.size() << ' '
              << fixed_medium.size() << ' ' << fixed_fine.size()
#if defined(GCVO_MRFPN_SUPERFINE_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_TRANSLATION_ENDPOINT) || \
    defined(GCVO_MRFPN_SUPERFINE_BLOCK_AUDIT) || \
    defined(GCVO_MRFPN_SUPERFINE_ROTATION_ANCHOR)
              << ' ' << superfine_voxel << ' ' << fixed_superfine.size()
#endif
#ifdef GCVO_MRFPN_INTENSITY_CAPTURE
              << " INTENSITY_0.05"
#else
              << " GEOMETRY_ONLY"
#endif
#if defined(GCVO_MRFPN_SENSOR_CELL_ENDPOINT) || \
    defined(GCVO_MRFPN_SENSOR_CELL_MASS_CONTROL) || \
    defined(GCVO_MRFPN_SENSOR_CELL_SHAPE_CONTROL)
              << " SENSOR_CELL "
              << static_cast<double>(fixed_sensor_cells.valid_cells) /
                     static_cast<double>(fixed_fine.size())
              << ' ' << fixed_sensor_cells.median_span << ' '
              << static_cast<double>(moving_sensor_cells.valid_cells) /
                     static_cast<double>(moving_fine.size())
              << ' ' << moving_sensor_cells.median_span
#endif
              << '\n';
    for (std::size_t stage = 0; stage < runs.size(); ++stage) {
      std::cout << "STAGE " << stage << ' ' << kVoxels[stage] << ' '
                << kNeighbors[stage] << ' ' << kBandwidths[stage] << ' '
                << runs[stage].converged << ' ' << runs[stage].iterations
                << ' ' << runs[stage].inliers << ' ' << runs[stage].error
                << '\n';
      print_transform("STAGE_POSE FPN MULTIRES", runs[stage].transform);
    }
#ifdef GCVO_MRFPN_FINE_TRANSLATION_ONLY
    runs[3].transform.block<3, 3>(0, 0) = fine_rotation_in;
#endif
#ifdef GCVO_SAMPLING_TERMINAL_CONSISTENCY_20261003
    const Eigen::Matrix4d audit_unfrozen_endpoint = runs[3].transform;
#endif
#ifdef GCVO_MRFPN_FINE_PITCH_FREEZE
    if (state.block<3, 1>(0, 3).norm() >=
        static_cast<double>(GCVO_MRFPN_PITCH_FREEZE_MIN_MOTION)) {
      const Eigen::Matrix3d relative =
          pitch_freeze_reference.transpose() * runs[3].transform.block<3, 3>(0, 0);
      Eigen::Vector3d rotvec =
          Eigen::AngleAxisd(relative).axis() * Eigen::AngleAxisd(relative).angle();
      const double pitch_update_deg =
          std::abs(rotvec[1]) * 180.0 / 3.14159265358979323846;
      if (pitch_update_deg <=
          static_cast<double>(GCVO_MRFPN_PITCH_FREEZE_MAX_UPDATE)) {
        rotvec[1] = 0.0;
      }
      runs[3].transform.block<3, 3>(0, 0) =
          pitch_freeze_reference *
          Eigen::AngleAxisd(rotvec.norm(), rotvec.norm() > 1e-15
                                                ? rotvec.normalized()
                                                : Eigen::Vector3d::UnitX())
              .toRotationMatrix();
    }
#endif
#ifdef GCVO_SAMPLING_TERMINAL_CONSISTENCY_20261003
    {
      const auto terminal_started = std::chrono::steady_clock::now();
      const auto mode = sampling_terminal_consistency::mode();
      const auto result = sampling_terminal_consistency::update(
          audit_unfrozen_endpoint, runs[3].transform,
          sampling_terminal_consistency::final_normal, mode,
          local_support / 14.0);
      runs[3].transform = result.pose;
      const double terminal_seconds = std::chrono::duration<double>(
          std::chrono::steady_clock::now() - terminal_started).count();
      std::cout << "TERMINAL_CONSISTENCY " << static_cast<int>(mode)
                << ' ' << result.profiled << ' ' << result.capped;
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << result.rotation[index];
      for (int index = 0; index < 3; ++index)
        std::cout << ' ' << result.translation[index];
      std::cout << '\n';
      if (mode != sampling_terminal_consistency::Mode::legacy) {
        std::cerr << "SOLVE_SECONDS " << std::setprecision(17)
                  << terminal_seconds << '\n';
        std::cerr << "SOLVER_STATS 0 0 0 0 0 0\n";
      }
    }
#endif
#ifdef GCVO_MRFPN_OUTPUT_CAPTURE_ONLY
    // Diagnostic: report the medium capture result instead of the endpoint
    // stages, to separate capture failures from endpoint drift.
    std::cout << "RUN MRFPN_CSK " << runs[1].converged << ' '
              << runs[1].iterations << ' ' << runs[1].inliers << ' '
              << runs[1].error << '\n';
    print_transform("POSE MRFPN_CSK JOINT", runs[1].transform);
    return 0;
#endif
    const Run& final = runs.back();
    std::cout << "RUN MRFPN_CSK " << final.converged << ' '
              << final.iterations << ' ' << final.inliers << ' '
              << final.error << '\n';
    print_transform("POSE MRFPN_CSK JOINT", final.transform);
#ifdef GCVO_SPEED_PROFILE
    speed_mark("format_and_output");
#endif
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "multiresolution_fpn_csk_runner: " << error.what() << '\n';
    return 2;
  }
}

#ifndef GCVO_MRFPN_NO_MAIN
int main(int argc, char** argv) {
  return run_multiresolution_fpn_pair(argc, argv);
}
#endif
