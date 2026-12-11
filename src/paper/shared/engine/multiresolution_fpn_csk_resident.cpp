// Persistent line-protocol wrapper around the unchanged single-pair runner.
//
// Input (tab separated):
//   request_id<TAB>fixed_path<TAB>moving_path<TAB>12 row-major initial values
//
// Output for every request is delimited by RESIDENT_BEGIN / RESIDENT_END.  The
// enclosed payload is exactly what the standalone runner prints.  Requests
// are processed serially, so the estimator remains strictly two-frame and
// owns only one pose state; process/runtime workspaces stay resident.
#define GCVO_MRFPN_NO_MAIN
#include "engine/multiresolution_fpn_csk_runner.cpp"

#include <iostream>
#include <sstream>
#include <string>
#include <vector>

namespace {

std::vector<std::string> split_tabs(const std::string& line) {
  std::vector<std::string> fields;
  std::istringstream stream(line);
  std::string field;
  while (std::getline(stream, field, '\t')) fields.push_back(field);
  return fields;
}

void emit_end(const std::string& request_id, int status) {
  std::cout << "RESIDENT_END " << request_id << ' ' << status << '\n';
  std::cout.flush();
  std::cerr.flush();
}

}  // namespace

int main() {
  std::ios::sync_with_stdio(false);
  std::cin.tie(nullptr);
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) continue;
    const std::vector<std::string> fields = split_tabs(line);
    const std::string request_id = fields.empty() ? "INVALID" : fields[0];
    std::cout << "RESIDENT_BEGIN " << request_id << '\n';
    std::cout.flush();
    if (fields.size() != 4) {
      std::cerr << "resident protocol requires four tab-separated fields\n";
      emit_end(request_id, 64);
      continue;
    }

    std::istringstream initial_stream(fields[3]);
    std::vector<std::string> initial;
    std::string value;
    while (initial_stream >> value) initial.push_back(value);
    if (initial.size() != 12) {
      std::cerr << "resident protocol requires 12 initial-pose values\n";
      emit_end(request_id, 64);
      continue;
    }

    std::vector<std::string> arguments{
        "gcvo_resident_pair", "--fixed", fields[1], "--moving", fields[2],
        "--initial"};
    arguments.insert(arguments.end(), initial.begin(), initial.end());
    std::vector<char*> argv;
    argv.reserve(arguments.size());
    for (std::string& argument : arguments) argv.push_back(argument.data());
    const auto& ablation=unified_ablation::config();
    std::cout << "EVIDENCE_GPU_MODE " << ablation.energy_mode << "\n";
    std::cout << "ABLATION_CONFIG " << ablation.name << ' ' << ablation.kernel_flags << ' '
              << ablation.energy_mode << ' ' << ablation.gn_solver << ' '
              << ablation.gcvo_covariance << ' ' << ablation.direction << ' '
              << ablation.pooled_directions << ' ' << ablation.unit_query_masses << ' '
              << ablation.isotropic_metric << ' ' << ablation.shared_steps << ' '
              << ablation.shared_initialization << ' ' << ablation.shared_temperature << ' '
              << ablation.shared_damping << ' ' << ablation.shared_tolerance << "\n";
    const int status = run_multiresolution_fpn_pair(
        static_cast<int>(argv.size()), argv.data());
    emit_end(request_id, status);
  }
  return 0;
}
