#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace endpoint_evidence_gpu {
inline int mode() {
  static const int value=[] {
    const char* raw=std::getenv("FPCVO_ENDPOINT_GPU_MODE");
    const std::string name=raw?raw:"f0";
    if(name=="f0") return 0;
    if(name=="exact") return 1;
    if(name=="evidence") return 2;
    if(name=="lagged") return 3;
    throw std::invalid_argument("Unknown endpoint GPU mode");
  }();
  return value;
}
}
