// Diagnostic executable for isolating the source of the local-surface gain.
// It is deliberately not a candidate registration method: no output from this
// program is used by the final estimator.

#include <small_gicp/registration/registration_helper.hpp>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <Eigen/SVD>
#include <pcl/kdtree/kdtree_flann.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#ifdef GCVO_INPUT_PCD
#include <pcl/io/pcd_io.h>
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr double kVerticalCorrectionDeg = 0.205;

struct Args {
  std::string fixed_path;
  std::string moving_path;
  std::array<double, 12> initial{};
  bool has_initial = false;
};

Args parse_args(int argc, char** argv) {
  Args args;
  for (int i = 1; i < argc; ++i) {
    const std::string key(argv[i]);
    auto need = [&](const char* name) -> std::string {
      if (++i >= argc) throw std::invalid_argument(std::string("missing ") + name);
      return argv[i];
    };
    if (key == "--fixed") {
      args.fixed_path = need("--fixed");
    } else if (key == "--moving") {
      args.moving_path = need("--moving");
    } else if (key == "--initial") {
      for (double& value : args.initial) value = std::stod(need("--initial"));
      args.has_initial = true;
    } else {
      throw std::invalid_argument("unknown argument: " + key);
    }
  }
  if (args.fixed_path.empty() || args.moving_path.empty() || !args.has_initial) {
    throw std::invalid_argument(
        "usage: gcvo_surface_factor_probe --fixed scan.bin --moving scan.bin "
        "--initial <12 row-major values>");
  }
  return args;
}

pcl::PointCloud<pcl::PointXYZI>::Ptr load_kitti_uncached(
    const std::string& path) {
#ifdef GCVO_INPUT_PCD
#ifdef GCVO_PCD_RGB_FEATURE
  pcl::PointCloud<pcl::PointXYZRGB> input;
#else
  pcl::PointCloud<pcl::PointXYZ> input;
#endif
  if (pcl::io::loadPCDFile(path, input) < 0)
    throw std::runtime_error("cannot read PCD: " + path);
  auto cloud = pcl::PointCloud<pcl::PointXYZI>::Ptr(new pcl::PointCloud<pcl::PointXYZI>());
  cloud->reserve(input.size());
  for (const auto& point : input) {
    if (!std::isfinite(point.x) || !std::isfinite(point.y) || !std::isfinite(point.z))
      throw std::runtime_error("nonfinite PCD coordinate: " + path);
    pcl::PointXYZI output;
    output.x=point.x; output.y=point.y; output.z=point.z;
#ifdef GCVO_PCD_RGB_FEATURE
#ifdef GCVO_RGB_PACKED_FEATURE_DISTANCE
    output.intensity = static_cast<float>(
        (static_cast<unsigned int>(point.r) << 16) |
        (static_cast<unsigned int>(point.g) << 8) |
        static_cast<unsigned int>(point.b));
#else
    output.intensity = static_cast<float>(
        (0.299 * static_cast<double>(point.r) +
         0.587 * static_cast<double>(point.g) +
         0.114 * static_cast<double>(point.b)) / 255.0);
#endif
#else
    output.intensity=0.0f;
#endif
    cloud->push_back(output);
  }
  if (cloud->size() < 2) throw std::runtime_error("PCD has fewer than two points");
  return cloud;
#else
  std::ifstream stream(path, std::ios::binary);
  if (!stream) throw std::runtime_error("cannot open scan: " + path);
  stream.seekg(0, std::ios::end);
  const std::streamoff bytes = stream.tellg();
  stream.seekg(0, std::ios::beg);
  if (bytes <= 0 || bytes % static_cast<std::streamoff>(4 * sizeof(float)) != 0)
    throw std::runtime_error("malformed KITTI scan: " + path);
  std::vector<float> raw(static_cast<std::size_t>(bytes / sizeof(float)));
  stream.read(reinterpret_cast<char*>(raw.data()), bytes);
  if (!stream) throw std::runtime_error("failed to read scan: " + path);

  auto cloud = pcl::PointCloud<pcl::PointXYZI>::Ptr(
      new pcl::PointCloud<pcl::PointXYZI>());
  cloud->reserve(raw.size() / 4);
  const double theta = kVerticalCorrectionDeg * M_PI / 180.0;
  const double cosine = std::cos(theta);
  const double sine = std::sin(theta);
  for (std::size_t index = 0; index < raw.size(); index += 4) {
    const double x = raw[index];
    const double y = raw[index + 1];
    const double z = raw[index + 2];
    const double horizontal = std::hypot(x, y);
    pcl::PointXYZI point;
    if (horizontal > 1.0e-8) {
      point.x = static_cast<float>(x * cosine - x * z / horizontal * sine);
      point.y = static_cast<float>(y * cosine - y * z / horizontal * sine);
      point.z = static_cast<float>(z * cosine + horizontal * sine);
    } else {
      point.x = static_cast<float>(x);
      point.y = static_cast<float>(y);
      point.z = static_cast<float>(z);
    }
    point.intensity = raw[index + 3];
    if (std::isfinite(point.x) && std::isfinite(point.y) &&
        std::isfinite(point.z)) {
      cloud->push_back(point);
    }
  }
  if (cloud->size() < 2) throw std::runtime_error("scan has fewer than two points");
  return cloud;
#endif
}

pcl::PointCloud<pcl::PointXYZI>::Ptr load_kitti(const std::string& path) {
#ifdef GCVO_RESIDENT_SCAN_CACHE
  struct Entry {
    std::string path;
    pcl::PointCloud<pcl::PointXYZI>::Ptr cloud;
  };
  static std::array<Entry, 2> cache;
  static std::size_t entries = 0;
  for (std::size_t index = 0; index < entries; ++index) {
    if (cache[index].path != path) continue;
    Entry hit = cache[index];
    for (std::size_t shift = index; shift > 0; --shift)
      cache[shift] = cache[shift - 1];
    cache[0] = std::move(hit);
    return cache[0].cloud;
  }
  Entry loaded{path, load_kitti_uncached(path)};
  if (entries < cache.size()) ++entries;
  for (std::size_t shift = entries - 1; shift > 0; --shift)
    cache[shift] = cache[shift - 1];
  cache[0] = std::move(loaded);
  return cache[0].cloud;
#else
  return load_kitti_uncached(path);
#endif
}

double median_nearest_neighbor_distance(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) {
  pcl::KdTreeFLANN<pcl::PointXYZI> tree;
  tree.setInputCloud(cloud);
  std::vector<double> distances;
  distances.reserve(cloud->size());
  std::vector<int> indices(2);
  std::vector<float> squared_distances(2);
  for (const auto& point : *cloud) {
    if (tree.nearestKSearch(point, 2, indices, squared_distances) == 2) {
      distances.push_back(std::sqrt(std::max(0.0f, squared_distances[1])));
    }
  }
  if (distances.empty()) throw std::runtime_error("nearest-neighbor search failed");
  auto middle = distances.begin() + distances.size() / 2;
  std::nth_element(distances.begin(), middle, distances.end());
  if (!std::isfinite(*middle) || *middle <= 0.0)
    throw std::runtime_error("invalid intrinsic scale");
  return *middle;
}

// Observable cloud extent: root-mean-square distance from the centroid.  Used
// only by the extent-aware capture schedule to detect a degenerate coarse
// resolution (coarse voxel comparable to the cloud itself).
double cloud_rms_radius(
    const pcl::PointCloud<pcl::PointXYZI>::ConstPtr& cloud) {
  if (cloud->empty()) return 0.0;
  double sum_x = 0.0, sum_y = 0.0, sum_z = 0.0;
  for (const auto& point : *cloud) {
    sum_x += point.x;
    sum_y += point.y;
    sum_z += point.z;
  }
  const double count = static_cast<double>(cloud->size());
  const double center_x = sum_x / count;
  const double center_y = sum_y / count;
  const double center_z = sum_z / count;
  double sum_squared = 0.0;
  for (const auto& point : *cloud) {
    const double dx = point.x - center_x;
    const double dy = point.y - center_y;
    const double dz = point.z - center_z;
    sum_squared += dx * dx + dy * dy + dz * dz;
  }
  return std::sqrt(sum_squared / count);
}

std::vector<Eigen::Vector4d> xyz_points(
    const pcl::PointCloud<pcl::PointXYZI>& cloud) {
  std::vector<Eigen::Vector4d> points;
  points.reserve(cloud.size());
  for (const auto& point : cloud)
    points.emplace_back(point.x, point.y, point.z, 1.0);
  return points;
}

Eigen::Matrix4d make_initial(const Args& args) {
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  for (int row = 0; row < 3; ++row)
    for (int column = 0; column < 4; ++column)
      transform(row, column) = args.initial[4 * row + column];
  Eigen::JacobiSVD<Eigen::Matrix3d> svd(
      transform.block<3, 3>(0, 0), Eigen::ComputeFullU | Eigen::ComputeFullV);
  Eigen::Matrix3d rotation = svd.matrixU() * svd.matrixV().transpose();
  if (rotation.determinant() < 0.0) {
    Eigen::Matrix3d u = svd.matrixU();
    u.col(2) *= -1.0;
    rotation = u * svd.matrixV().transpose();
  }
  transform.block<3, 3>(0, 0) = rotation;
  return transform;
}

struct Run {
  Eigen::Matrix4d transform = Eigen::Matrix4d::Identity();
  bool converged = false;
  int iterations = 0;
  std::size_t inliers = 0;
  double error = std::numeric_limits<double>::quiet_NaN();
};

Run align(const small_gicp::PointCloud& fixed,
          const small_gicp::PointCloud& moving,
          const small_gicp::KdTree<small_gicp::PointCloud>& fixed_tree,
          const Eigen::Matrix4d& initial,
          double maximum_correspondence_distance,
          small_gicp::RegistrationSetting::RegistrationType type) {
  small_gicp::RegistrationSetting setting;
  setting.type = type;
  setting.max_correspondence_distance = maximum_correspondence_distance;
  setting.max_iterations = 20;
  setting.num_threads = 8;
  Eigen::Isometry3d initial_isometry = Eigen::Isometry3d::Identity();
  initial_isometry.matrix() = initial;
  const auto result = small_gicp::align(
      fixed, moving, fixed_tree, initial_isometry, setting);
  return {result.T_target_source.matrix(), result.converged,
          static_cast<int>(result.iterations),
          result.num_inliers, result.error};
}

Eigen::Matrix4d pose_midpoint(const Eigen::Matrix4d& first,
                              const Eigen::Matrix4d& second) {
  Eigen::Quaterniond q_first(first.block<3, 3>(0, 0));
  Eigen::Quaterniond q_second(second.block<3, 3>(0, 0));
  if (q_first.dot(q_second) < 0.0) q_second.coeffs() *= -1.0;
  Eigen::Matrix4d result = Eigen::Matrix4d::Identity();
  result.block<3, 3>(0, 0) =
      q_first.slerp(0.5, q_second).normalized().toRotationMatrix();
  result.block<3, 1>(0, 3) =
      0.5 * (first.block<3, 1>(0, 3) + second.block<3, 1>(0, 3));
  return result;
}

void print_transform(const std::string& name, const Eigen::Matrix4d& transform) {
  std::cout << name;
  for (int row = 0; row < 4; ++row)
    for (int column = 0; column < 4; ++column)
      std::cout << ' ' << transform(row, column);
  std::cout << '\n';
}

}  // namespace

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
    auto [fixed, fixed_tree] = small_gicp::preprocess_points(
        xyz_points(*fixed_raw), voxel_resolution, 10, 8);
    auto [moving, moving_tree] = small_gicp::preprocess_points(
        xyz_points(*moving_raw), voxel_resolution, 10, 8);
    const Eigen::Matrix4d initial = make_initial(args);

    std::cout << std::setprecision(17);
    std::cout << "META " << intrinsic_scale << ' ' << voxel_resolution << ' '
              << correspondence_distance << ' ' << fixed->size() << ' '
              << moving->size() << '\n';
    const std::array<std::pair<const char*,
        small_gicp::RegistrationSetting::RegistrationType>, 3> factors = {{
        {"ICP", small_gicp::RegistrationSetting::ICP},
        {"PLANE_ICP", small_gicp::RegistrationSetting::PLANE_ICP},
        {"GICP", small_gicp::RegistrationSetting::GICP},
    }};
    for (const auto& factor : factors) {
      const Run forward = align(*fixed, *moving, *fixed_tree, initial,
                                correspondence_distance, factor.second);
      const Run reverse_native = align(*moving, *fixed, *moving_tree,
                                       initial.inverse(),
                                       correspondence_distance, factor.second);
      const Eigen::Matrix4d reverse = reverse_native.transform.inverse();
      const Eigen::Matrix4d symmetric = pose_midpoint(forward.transform, reverse);
      std::cout << "RUN " << factor.first << " FORWARD " << forward.converged
                << ' ' << forward.iterations << ' ' << forward.inliers << ' '
                << forward.error << '\n';
      std::cout << "RUN " << factor.first << " REVERSE "
                << reverse_native.converged << ' ' << reverse_native.iterations
                << ' ' << reverse_native.inliers << ' ' << reverse_native.error
                << '\n';
      print_transform(std::string("POSE ") + factor.first + " FORWARD",
                      forward.transform);
      print_transform(std::string("POSE ") + factor.first + " REVERSE", reverse);
      print_transform(std::string("POSE ") + factor.first + " SYMMETRIC", symmetric);
    }
    return 0;
  } catch (const std::exception& error) {
    std::cerr << "surface_factor_probe: " << error.what() << '\n';
    return 2;
  }
}
