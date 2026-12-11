#pragma once
#include <cstdlib>
#include <stdexcept>
#include <string>
namespace unified_ablation {
struct Config {
  std::string name="Full";
  int kernel_flags=0, energy_mode=1, direction=0;
  bool gn_solver=false, gcvo_covariance=false, pooled_directions=false;
  bool unit_query_masses=false, isotropic_metric=false, isotropic_geometry=false;
  int shared_steps=8, shared_initialization=1;
  double shared_temperature=1., shared_damping=.9, shared_tolerance=1e-6;
};
inline const Config& config() {
  static const Config value=[] {
    Config c;
    if(const char* raw=std::getenv("FPCVO_ABLATION_VARIANT"))c.name=raw;
    if(c.name=="A0"){c.kernel_flags=0;c.shared_steps=0;c.gcvo_covariance=true;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A1"){c.kernel_flags=0;c.shared_steps=0;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A2"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=true;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A3"){c.kernel_flags=2;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A4"){c.kernel_flags=1;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A5"){c.kernel_flags=0;c.shared_steps=0;c.gcvo_covariance=true;c.gn_solver=true;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="A6"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=true;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="Full"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="S1"){c.kernel_flags=4;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="S2"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=true;}
    else if(c.name=="S3"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=1;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="S4"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=2;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="S5"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=true;c.isotropic_geometry=false;}
    else if(c.name=="S6"){c.kernel_flags=0;c.shared_steps=8;c.gcvo_covariance=false;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else if(c.name=="S7"){c.kernel_flags=0;c.shared_steps=0;c.gcvo_covariance=true;c.gn_solver=false;c.direction=0;c.isotropic_metric=false;c.isotropic_geometry=false;}
    else throw std::invalid_argument("Unknown additive ablation: "+c.name);
    return c;
  }();return value;
}
}
