// Method-only continuation whose final conditional surface kernel normalizes
// tangential covariance by the local two-dimensional sampling footprint.
#define GCVO_CONDITIONAL_SURFACE_KERNEL_NO_MAIN
#include "engine/conditional_surface_kernel_probe.cpp"

#include <Eigen/Eigenvalues>

#include <algorithm>
#include <cstdlib>
#include <random>

namespace {

small_gicp::PointCloud footprint_normalized_covariances(
    const small_gicp::PointCloud& source,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    double intrinsic_scale,
    std::vector<AxialCovariance>* axial_descriptors = nullptr) {
  constexpr int kNeighbors = 10;
  small_gicp::PointCloud result = source;
  if (unified_ablation::config().gcvo_covariance) {
    // Released G-CVO estimator on the common harness points: KNN12,
    // unbiased sample covariance in FP32, no eigenvalue or diagonal clamp.
    // Native released preprocessing/scan-order candidate gating is separate.
    if (axial_descriptors)
      throw std::invalid_argument("G-CVO covariance is not axial");
#pragma omp parallel for schedule(static)
    for (std::size_t i = 0; i < source.size(); ++i) {
      std::array<std::size_t,12> indices{};
      std::array<double,12> distances{};
      Eigen::Matrix3f covariance = 1e-3f * Eigen::Matrix3f::Identity();
      const float range_squared = source.point(i).head<3>().cast<float>().squaredNorm();
      if (range_squared >= 0.1f*0.1f && range_squared <= 100.0f*100.0f) {
        const auto count = tree.knn_search(source.point(i), 12, indices.data(), distances.data());
        if (count >= 3) {
          Eigen::Vector3f mean = Eigen::Vector3f::Zero();
          for (std::size_t j = 0; j < count; ++j)
            mean += source.point(indices[j]).head<3>().cast<float>();
          mean *= 1.0f / static_cast<float>(count);
          covariance.setZero();
          for (std::size_t j = 0; j < count; ++j) {
            const Eigen::Vector3f d = source.point(indices[j]).head<3>().cast<float>() - mean;
            covariance.noalias() += d*d.transpose();
          }
          covariance *= 1.0f / static_cast<float>(count-1);
        }
      }
      result.cov(i).setZero();
      Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> eigen(covariance.cast<double>());
      if(eigen.info()!=Eigen::Success)throw std::runtime_error("Empirical covariance decomposition failed");
      const double floor=std::max(1e-8,1e-6*std::max(0.,eigen.eigenvalues().sum()/3.));
      result.cov(i).block<3,3>(0,0)=eigen.eigenvectors()*eigen.eigenvalues().cwiseMax(floor).asDiagonal()*eigen.eigenvectors().transpose();
    }
    std::cout << "ABLATION_COVARIANCE empirical_knn12_spd_floor " << source.size() << '\n';
    return result;
  }
#ifdef GCVO_SPLIT_BUDGET_20261008
  split_budget_20261008::clear_registry();
  std::cout << "SPLIT_COST_INPUT " << (split_budget_20261008::enabled() ? "split" : "f0")
            << ' ' << source.size() << '\n';
#endif
#ifdef GCVO_FP_EXACT_PROFILE_20261007
  // Preprocessing is outside the query workers. Prevent resident pointer reuse
  // from retaining descriptors from another frame pair; no history is kept.
  fpcvo_fp_20261007::clear_registry();
#endif
#ifdef GCVO_FPCVO_GICP_COVARIANCE_ABLATION_20261007
  // Isolated experiment only: retain the exact preprocessed GICP covariance
  // (eigenvalues 1e-3, 1, 1), without changing points, normals, or the solver.
  // The production targets do not define this macro.
  const char* covariance_policy = std::getenv("FPCVO_COVARIANCE_ABLATION");
  if (covariance_policy && std::string(covariance_policy) == "gicp_native") {
    if (axial_descriptors)
      throw std::invalid_argument("GICP covariance ablation requires the standard precision backend");
    std::cout << "COVARIANCE_ABLATION gicp_native " << source.size() << '\n';
    return result;
  }
  if (covariance_policy && std::string(covariance_policy) != "fpn")
    throw std::invalid_argument("unknown FPCVO covariance ablation policy");
  std::cout << "COVARIANCE_ABLATION fpn " << source.size() << '\n';
#endif
  if (axial_descriptors)
    axial_descriptors->assign(source.size(), AxialCovariance{});
  const double normal_variance = intrinsic_scale * intrinsic_scale;
  std::array<std::size_t, kNeighbors> indices{};
  std::array<double, kNeighbors> squared_distances{};
#ifdef GCVO_PARALLEL_FOOTPRINT
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t point_index = 0; point_index < source.size(); ++point_index) {
#ifdef GCVO_PARALLEL_FOOTPRINT
    std::array<std::size_t, kNeighbors> indices{};
    std::array<double, kNeighbors> squared_distances{};
#endif
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        source.cov(point_index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const std::size_t count = tree.knn_search(
        source.point(point_index), kNeighbors, indices.data(),
        squared_distances.data());
    double radial_sum = 0.0;
    std::size_t nonself = 0;
    for (std::size_t neighbor = 0; neighbor < count; ++neighbor) {
      if (squared_distances[neighbor] <= 1.0e-16) continue;
      radial_sum += squared_distances[neighbor];
      ++nonself;
    }
    const double tangent_variance = nonself == 0
        ? normal_variance
        : std::max(normal_variance,
                   0.5 * radial_sum / static_cast<double>(nonself));
    result.cov(point_index).setZero();
    result.cov(point_index).block<3, 3>(0, 0) =
        tangent_variance * Eigen::Matrix3d::Identity() +
        (normal_variance - tangent_variance) * normal * normal.transpose();
    if (axial_descriptors) {
      AxialCovariance& descriptor = (*axial_descriptors)[point_index];
      descriptor.normal = normal;
      descriptor.normal_variance = normal_variance;
      descriptor.tangent_variance = tangent_variance;
      descriptor.valid = true;
    }
  }
  if(unified_ablation::config().isotropic_geometry) {
    for(std::size_t i=0;i<result.size();++i) {
      const double mean=result.cov(i).block<3,3>(0,0).trace()/3.;
      result.cov(i).block<3,3>(0,0)=mean*Eigen::Matrix3d::Identity();
    }
    std::cout << "ABLATION_ISOTROPIC_GEOMETRY trace_preserved " << result.size() << '\n';
  }

  return result;
}

#ifdef GCVO_MRFPN_FOOTPRINT_GAMMA
// Density-response tangential scale: finite_patch_error_bound_optimization_plan
// (D2)-(D5).  rho_i = m_i / (pi * max(r_parallel^2, s^2)), with r_parallel the
// largest tangential neighbour offset, rho_ref the geometric mean of the two
// clouds' median densities, and
//   tau_{i,gamma}^2 = max(s^2, tau_old^2 * (rho_ref / rho_i)^(gamma - 1)).
// gamma = 1 reproduces the frozen footprint exactly (pow(x, 0) == 1).
std::vector<double> footprint_densities(
    const small_gicp::PointCloud& source,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    double intrinsic_scale) {
  constexpr int kNeighbors = 10;
  constexpr double kPi = 3.14159265358979323846;
#ifdef GCVO_MRFPN_GAMMA_EPSILON_SCALE
  const double epsilon_squared = intrinsic_scale * intrinsic_scale *
      GCVO_MRFPN_GAMMA_EPSILON_SCALE * GCVO_MRFPN_GAMMA_EPSILON_SCALE;
#else
  const double epsilon_squared = intrinsic_scale * intrinsic_scale;
#endif
  std::vector<double> densities(source.size(), 0.0);
#ifdef GCVO_PARALLEL_FOOTPRINT
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t point_index = 0; point_index < source.size(); ++point_index) {
#ifdef GCVO_PARALLEL_FOOTPRINT
    std::array<std::size_t, kNeighbors> indices{};
    std::array<double, kNeighbors> squared_distances{};
#endif
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        source.cov(point_index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const Eigen::Matrix3d projector =
        Eigen::Matrix3d::Identity() - normal * normal.transpose();
    const std::size_t count = tree.knn_search(
        source.point(point_index), kNeighbors, indices.data(),
        squared_distances.data());
    double tangential_squared_max = 0.0;
    std::size_t nonself = 0;
    for (std::size_t neighbor = 0; neighbor < count; ++neighbor) {
      if (squared_distances[neighbor] <= 1.0e-16) continue;
      ++nonself;
      const Eigen::Vector3d offset =
          projector * (source.point(indices[neighbor]).head<3>() -
                       source.point(point_index).head<3>());
      tangential_squared_max =
          std::max(tangential_squared_max, offset.squaredNorm());
    }
    if (nonself == 0) continue;
    densities[point_index] = static_cast<double>(nonself) /
        (kPi * std::max(tangential_squared_max, epsilon_squared));
  }
  return densities;
}

double median_of_copy(std::vector<double> values) {
  if (values.empty()) return 0.0;
  const std::size_t middle = values.size() / 2;
  std::nth_element(values.begin(), values.begin() + middle, values.end());
  return values[middle];
}

small_gicp::PointCloud footprint_gamma_covariances(
    const small_gicp::PointCloud& source,
    const small_gicp::KdTree<small_gicp::PointCloud>& tree,
    double intrinsic_scale, double gamma, double reference_density) {
  constexpr int kNeighbors = 10;
  constexpr double kPi = 3.14159265358979323846;
  small_gicp::PointCloud result = source;
  const double normal_variance = intrinsic_scale * intrinsic_scale;
  std::array<std::size_t, kNeighbors> indices{};
  std::array<double, kNeighbors> squared_distances{};
#ifdef GCVO_PARALLEL_FOOTPRINT
#pragma omp parallel for schedule(static)
#endif
  for (std::size_t point_index = 0; point_index < source.size(); ++point_index) {
#ifdef GCVO_PARALLEL_FOOTPRINT
    std::array<std::size_t, kNeighbors> indices{};
    std::array<double, kNeighbors> squared_distances{};
#endif
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        source.cov(point_index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const Eigen::Matrix3d projector =
        Eigen::Matrix3d::Identity() - normal * normal.transpose();
    const std::size_t count = tree.knn_search(
        source.point(point_index), kNeighbors, indices.data(),
        squared_distances.data());
    double radial_sum = 0.0;
    double tangential_squared_max = 0.0;
    std::size_t nonself = 0;
    for (std::size_t neighbor = 0; neighbor < count; ++neighbor) {
      if (squared_distances[neighbor] <= 1.0e-16) continue;
      ++nonself;
      radial_sum += squared_distances[neighbor];
      const Eigen::Vector3d offset =
          projector * (source.point(indices[neighbor]).head<3>() -
                       source.point(point_index).head<3>());
      tangential_squared_max =
          std::max(tangential_squared_max, offset.squaredNorm());
    }
    const double old_tangent_variance = nonself == 0
        ? normal_variance
        : std::max(normal_variance,
                   0.5 * radial_sum / static_cast<double>(nonself));
    double factor = 1.0;
    if (nonself > 0 && reference_density > 0.0) {
#ifdef GCVO_MRFPN_GAMMA_EPSILON_SCALE
      const double density_floor = normal_variance *
          GCVO_MRFPN_GAMMA_EPSILON_SCALE * GCVO_MRFPN_GAMMA_EPSILON_SCALE;
#else
      const double density_floor = normal_variance;
#endif
      const double density = static_cast<double>(nonself) /
          (kPi * std::max(tangential_squared_max, density_floor));
      if (density > 0.0)
        factor = std::pow(reference_density / density, gamma - 1.0);
    }
    const double tangent_variance =
        std::max(normal_variance, old_tangent_variance * factor);
    result.cov(point_index).setZero();
    result.cov(point_index).block<3, 3>(0, 0) =
        tangent_variance * Eigen::Matrix3d::Identity() +
        (normal_variance - tangent_variance) * normal * normal.transpose();
  }
  return result;
}
#endif  // GCVO_MRFPN_FOOTPRINT_GAMMA

#ifdef GCVO_MRFPN_SHUFFLE_FOOTPRINT
// Diagnostic control: keep the exact multiset of footprint covariances but
// permute them across points with a fixed seed.  Destroys the point<->patch
// correspondence while preserving the scale/anisotropy distribution.
void shuffle_footprint_covariances(small_gicp::PointCloud* cloud) {
  const std::size_t n = cloud->size();
  if (n < 2) return;
  std::vector<Eigen::Matrix4d> covariances(n);
  for (std::size_t i = 0; i < n; ++i) covariances[i] = cloud->cov(i);
  std::mt19937 generator(1234567u);
  std::vector<std::size_t> order(n);
  for (std::size_t i = 0; i < n; ++i) order[i] = i;
  std::shuffle(order.begin(), order.end(), generator);
  for (std::size_t i = 0; i < n; ++i) cloud->cov(i) = covariances[order[i]];
}
#endif

#ifdef GCVO_MRFPN_FINE_TANGENT_MULTIPLIER
void multiply_tangent_variances(small_gicp::PointCloud* cloud,
                                double multiplier) {
  if (!(multiplier > 0.0) || !std::isfinite(multiplier))
    throw std::invalid_argument("finite positive tangent multiplier required");
  for (std::size_t index = 0; index < cloud->size(); ++index) {
    Eigen::Matrix3d covariance = cloud->cov(index).block<3, 3>(0, 0);
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(covariance);
    if (solver.info() != Eigen::Success) continue;
    const double normal_variance = solver.eigenvalues()(0);
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const double tangent_variance = std::max(
        normal_variance,
        multiplier * 0.5 *
            (solver.eigenvalues()(1) + solver.eigenvalues()(2)));
    covariance = tangent_variance * Eigen::Matrix3d::Identity() +
        (normal_variance - tangent_variance) * normal * normal.transpose();
    cloud->cov(index).block<3, 3>(0, 0) = covariance;
  }
}
#endif

#if defined(GCVO_MRFPN_FINE_RGBD_PIXEL_CELL) || \
    defined(GCVO_MRFPN_FINE_RGBD_PIXEL_ROTATION_PROFILE)
void replace_with_rgbd_pixel_cell_covariances(
    small_gicp::PointCloud* cloud,
    const small_gicp::PointCloud& geometric_source,
    double intrinsic_scale,
    double focal_x,
    double focal_y) {
  if (!cloud || cloud->size() != geometric_source.size() ||
      !(intrinsic_scale > 0.0) || !(focal_x > 0.0) || !(focal_y > 0.0))
    throw std::invalid_argument("invalid RGB-D pixel-cell covariance input");
  const double base_variance = intrinsic_scale * intrinsic_scale;
#ifdef GCVO_MRFPN_RGBD_SELECTION_CELL
  std::vector<Eigen::Vector4d> pixel_coordinates;
  pixel_coordinates.reserve(geometric_source.size());
  for (std::size_t index = 0; index < geometric_source.size(); ++index) {
    const Eigen::Vector3d point = geometric_source.point(index).head<3>();
    if (!(point(2) > 0.0))
      throw std::invalid_argument("RGB-D selection cell requires positive depth");
    pixel_coordinates.emplace_back(
        focal_x * point(0) / point(2),
        focal_y * point(1) / point(2), 0.0, 1.0);
  }
  auto pixel_cloud =
      std::make_shared<small_gicp::PointCloud>(pixel_coordinates);
  const small_gicp::KdTree<small_gicp::PointCloud> pixel_tree(pixel_cloud);
#endif
  for (std::size_t index = 0; index < cloud->size(); ++index) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        geometric_source.cov(index).block<3, 3>(0, 0));
    if (solver.info() != Eigen::Success) continue;
    const Eigen::Vector3d normal = solver.eigenvectors().col(0).normalized();
    const Eigen::Matrix3d tangent_projector =
        Eigen::Matrix3d::Identity() - normal * normal.transpose();
    const Eigen::Vector3d point = geometric_source.point(index).head<3>();
    const double depth = std::abs(point(2));
    Eigen::Matrix3d pixel_cell = Eigen::Matrix3d::Zero();
    double pixel_coordinate_variance = 1.0 / 12.0;
#ifdef GCVO_MRFPN_RGBD_SELECTION_CELL
    // For a locally homogeneous 2-D point process, r_k^2/k estimates the
    // equal-area disk radius squared.  A uniform disk has per-axis variance
    // radius^2/4, hence r_k^2/(4k).  k=4 also approximates a square pixel-grid
    // Voronoi cell (h^2/16 versus its exact h^2/12) without a tuned width.
    constexpr std::size_t kSelectionNeighbors = 4;
    std::array<std::size_t, kSelectionNeighbors + 1> pixel_indices{};
    std::array<double, kSelectionNeighbors + 1> pixel_distances{};
    const std::size_t pixel_count = pixel_tree.knn_search(
        pixel_cloud->point(index), kSelectionNeighbors + 1,
        pixel_indices.data(), pixel_distances.data());
    std::size_t pixel_nonself = 0;
    double kth_squared_distance = 0.0;
    for (std::size_t neighbor = 0; neighbor < pixel_count; ++neighbor) {
      if (pixel_distances[neighbor] <= 1.0e-16) continue;
      kth_squared_distance = std::max(
          kth_squared_distance, pixel_distances[neighbor]);
      ++pixel_nonself;
    }
    if (pixel_nonself == kSelectionNeighbors)
      pixel_coordinate_variance = kth_squared_distance /
          (4.0 * static_cast<double>(kSelectionNeighbors));
#endif
    // A selected RGB-D return represents one square pixel.  Uniform subpixel
    // location has variance 1/12; backprojection converts it to metric width.
#if defined(GCVO_MRFPN_RGBD_RAY_PLANE_CELL) || \
    defined(GCVO_MRFPN_RGBD_SELECTION_CELL)
    // Intersect neighboring camera rays with the estimated local tangent
    // plane.  This is an oblique projection along the viewing ray, not the
    // orthogonal tangent projection used by the first pixel-cell prototype.
    // For X(u,v)=lambda(u,v) q(u,v) and n^T X=d,
    // dX = b - q (n^T b)/(n^T q).
    bool lifted = false;
    if (point(2) > 0.0) {
      const Eigen::Vector3d ray = point / point(2);
      const double incidence = normal.dot(ray);
      if (std::abs(incidence) > 1.0e-3) {
        Eigen::Vector3d pixel_u(depth / focal_x, 0.0, 0.0);
        Eigen::Vector3d pixel_v(0.0, depth / focal_y, 0.0);
        pixel_u -= ray * normal.dot(pixel_u) / incidence;
        pixel_v -= ray * normal.dot(pixel_v) / incidence;
        if (pixel_u.allFinite() && pixel_v.allFinite()) {
          pixel_cell = pixel_coordinate_variance *
              (pixel_u * pixel_u.transpose() +
               pixel_v * pixel_v.transpose());
          lifted = true;
        }
      }
    }
    if (!lifted) {
      pixel_cell(0, 0) = pixel_coordinate_variance *
          depth * depth / (focal_x * focal_x);
      pixel_cell(1, 1) = pixel_coordinate_variance *
          depth * depth / (focal_y * focal_y);
      pixel_cell = tangent_projector * pixel_cell * tangent_projector;
    }
#else
    pixel_cell(0, 0) = pixel_coordinate_variance *
        depth * depth / (focal_x * focal_x);
    pixel_cell(1, 1) = pixel_coordinate_variance *
        depth * depth / (focal_y * focal_y);
    pixel_cell = tangent_projector * pixel_cell * tangent_projector;
#endif
#ifdef GCVO_MRFPN_RGBD_ADD_PIXEL_CELL
    // Independent surface-location and pixel-quantization uncertainty
    // convolve, so their covariances add.  Preserve the geometric covariance
    // already stored in `cloud`; only append the calibrated sensor cell.
    cloud->cov(index).block<3, 3>(0, 0) += pixel_cell;
#else
    cloud->cov(index).setZero();
    cloud->cov(index).block<3, 3>(0, 0) =
        base_variance * Eigen::Matrix3d::Identity() +
        pixel_cell;
#endif
  }
}
#endif

double median_tangent_variance(const small_gicp::PointCloud& cloud) {
  std::vector<double> values;
  values.reserve(cloud.size());
  for (std::size_t index = 0; index < cloud.size(); ++index) {
    Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(
        cloud.cov(index).block<3, 3>(0, 0));
    if (solver.info() == Eigen::Success)
      values.push_back(solver.eigenvalues()(2));
  }
  if (values.empty()) throw std::runtime_error("no valid footprint covariance");
  auto middle = values.begin() + values.size() / 2;
  std::nth_element(values.begin(), middle, values.end());
  return *middle;
}

}  // namespace

#ifndef GCVO_FPN_NO_MAIN
int main(int argc, char** argv) {
  try {
    const Args args = parse_args(argc, argv);
    const auto fixed_raw = load_kitti(args.fixed_path);
    const auto moving_raw = load_kitti(args.moving_path);
    const double intrinsic_scale = std::sqrt(
        median_nearest_neighbor_distance(fixed_raw) *
        median_nearest_neighbor_distance(moving_raw));
    const double voxel_resolution = 7.0 * intrinsic_scale;
    const double local_support = 14.0 * intrinsic_scale;
    auto [fixed_base, fixed_tree] = small_gicp::preprocess_points(
        xyz_points(*fixed_raw), voxel_resolution, 10, 8);
    auto [moving_base, moving_tree] = small_gicp::preprocess_points(
        xyz_points(*moving_raw), voxel_resolution, 10, 8);
    const small_gicp::PointCloud fixed = *fixed_base;
    const small_gicp::PointCloud moving = *moving_base;
    const Eigen::Matrix4d initial = make_initial(args);

    const Run capture = align_bilateral_conditional(
        fixed, moving, *fixed_tree, *moving_tree, initial,
        std::numeric_limits<double>::infinity(), 4, 1.0, 0.0,
        local_support * local_support, kChiSquare99HalfEnergy, 20);
    const small_gicp::PointCloud fixed_footprint =
        footprint_normalized_covariances(fixed, *fixed_tree, intrinsic_scale);
    const small_gicp::PointCloud moving_footprint =
        footprint_normalized_covariances(moving, *moving_tree, intrinsic_scale);
    const Run final = align_bilateral_conditional(
        fixed_footprint, moving_footprint, *fixed_tree, *moving_tree,
        capture.transform, local_support, 4, 1.0, 0.0, 0.0,
        std::numeric_limits<double>::infinity(), 20);

    std::cout << std::setprecision(17);
    std::cout << "META " << intrinsic_scale << ' ' << voxel_resolution << ' '
              << local_support << ' ' << fixed.size() << ' ' << moving.size()
              << ' ' << median_tangent_variance(fixed_footprint) << ' '
              << median_tangent_variance(moving_footprint) << '\n';
    std::cout << "STAGE CAPTURE " << capture.converged << ' '
              << capture.iterations << ' ' << capture.inliers << ' '
              << capture.error << '\n';
    std::cout << "RUN FPN_CSK " << final.converged << ' ' << final.iterations
              << ' ' << final.inliers << ' ' << final.error << '\n';
    print_transform("POSE FPN_CSK JOINT", final.transform);
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "footprint_normalized_csk_runner: " << error.what() << '\n';
    return 2;
  }
}
#endif
