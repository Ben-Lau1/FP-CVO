#include "detail/unified_fp_ablation_20261019/kernel/precision_cache_tests.cuh"
// A testing-only interface to the same CUDA query kernel used by registration.
namespace fpn_gpu {
static int shared_query_api_impl(const double* x, int nx, const double* z, int nz,
    const double* transform, const unsigned* indices, const double* distances,
    int forward, int neighbors, double radius2, double bandwidth2, int enabled, int steps, double temperature, double damping, int initialization, double tolerance, unsigned ablation_flags, double* systems, double* weights) {
  std::vector<GpuPointCovariance> hx(nx);
  std::vector<GpuMovingPose> hz(nz);
  GpuRigidPose pose{};
  for(int r=0;r<3;++r){pose.translation[r]=transform[4*r+3];for(int c=0;c<3;++c)pose.rotation[3*r+c]=transform[4*r+c];}
  for(int i=0;i<nx;++i){hx[i].point=make_double4(x[12*i],x[12*i+1],x[12*i+2],1.);for(int e=0;e<9;++e)hx[i].covariance[e]=x[12*i+3+e];}
  for(int i=0;i<nz;++i) {
    const double* point=z+12*i;
    double world[3]{};
    for(int r=0;r<3;++r){world[r]=pose.translation[r];for(int c=0;c<3;++c)world[r]+=pose.rotation[3*r+c]*point[c];}
    hz[i].point=make_double4(world[0],world[1],world[2],1.);
    const double skew[9]={0.,-point[2],point[1],point[2],0.,-point[0],-point[1],point[0],0.};
    for(int r=0;r<3;++r)for(int c=0;c<3;++c) {
      double cov=0.,j=0.;
      for(int a=0;a<3;++a){j+=pose.rotation[3*r+a]*skew[3*a+c];for(int b=0;b<3;++b)cov+=pose.rotation[3*r+a]*point[3+3*a+b]*pose.rotation[3*c+b];}
      hz[i].covariance[3*r+c]=cov;hz[i].jacobian[6*r+c]=j;hz[i].jacobian[6*r+3+c]=-pose.rotation[3*r+c];
    }
  }
  int nq=forward?nz:nx,slots=nq*(neighbors+1),weight_count=nq*(2*(neighbors+1)+5);
  GpuPointCovariance* dx=nullptr;GpuMovingPose* dz=nullptr;GpuQuerySystem* ds=nullptr;
  unsigned* di=nullptr;double *dd=nullptr,*dw=nullptr;
  cudaError_t status=cudaSuccess;
  auto allocate=[&](auto** ptr,size_t size){if(status==cudaSuccess)status=cudaMalloc(ptr,size);};
  allocate(&dx,nx*sizeof(*dx));allocate(&dz,nz*sizeof(*dz));allocate(&ds,nq*sizeof(*ds));
  allocate(&di,slots*sizeof(*di));allocate(&dd,slots*sizeof(*dd));allocate(&dw,weight_count*sizeof(*dw));
  auto copy=[&](void* dst,const void* src,size_t size,cudaMemcpyKind kind){if(status==cudaSuccess)status=cudaMemcpy(dst,src,size,kind);};
  copy(dx,hx.data(),nx*sizeof(*dx),cudaMemcpyHostToDevice);copy(dz,hz.data(),nz*sizeof(*dz),cudaMemcpyHostToDevice);
  copy(di,indices,slots*sizeof(*di),cudaMemcpyHostToDevice);copy(dd,distances,slots*sizeof(*dd),cudaMemcpyHostToDevice);
  if(status==cudaSuccess)status=cudaMemset(dw,0,weight_count*sizeof(*dw));
  V3KernelParameters p;p.ablation_flags=ablation_flags;p.neighbors=neighbors;p.maximum_squared=radius2;p.bandwidth_squared=bandwidth2;
  p.compact_support_squared=std::numeric_limits<double>::infinity();
  p.temperature=1.;p.outlier_energy=5.672433365;p.endpoint_evidence_mode=1;
  p.direct_initialization=initialization;p.direct_tolerance=tolerance;
  p.direct_score_enabled=bool(enabled);p.direct_steps=steps;p.direct_temperature=temperature;p.direct_damping=damping;p.shared_weight_output=dw;
  if(status==cudaSuccess) {
    if(!enabled)v3_query_system_kernel<<<(nq+127)/128,128>>>(dx,dz,nx,nz,di,dd,nq,bool(forward),p,pose,ds);
    else {
      const char* test_value=std::getenv("FPCVO_TEST_PRECISION_REUSE");
      const bool test_cache=enabled>1 || (test_value && std::string(test_value)=="1");
      if(!test_cache)launch_direct_refined(dx,dz,nx,nz,di,dd,nq,bool(forward),p,pose,ds,0);
      else {
        GpuQuerySystem* other=nullptr;double* other_weights=nullptr;cudaStream_t streams[2]{};
        auto release=[&](){for(auto stream:streams)if(stream)cudaStreamSynchronize(stream);cudaFree(other);cudaFree(other_weights);for(auto stream:streams)if(stream)cudaStreamDestroy(stream);};
        try {
          check(cudaMalloc(&other,nq*sizeof(*other)),"cache API comparison output");
          check(cudaMalloc(&other_weights,weight_count*sizeof(*other_weights)),"cache API comparison diagnostics");
          check(cudaMemset(other_weights,0,weight_count*sizeof(*other_weights)),"cache API diagnostic reset");
          for(auto& stream:streams)check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"cache API stream");
          const auto owner=next_direct_precision_owner();
          launch_direct_refined(dx,dz,nx,nz,di,dd,nq,bool(forward),p,pose,ds,streams[0],owner,1);
          auto alternate=p;alternate.shared_weight_output=other_weights;
          launch_direct_refined(dx,dz,nx,nz,di,dd,nq,bool(forward),alternate,pose,other,streams[1],owner,1);
          for(auto stream:streams)check(cudaStreamSynchronize(stream),"cache API comparison completion");
          const auto& cache=shared_direct_precision_workspace();
          if(cache.requests!=2 || cache.fixed_preparations!=1 || cache.moving_preparations!=1 || cache.hits!=1)
            throw std::runtime_error("Query API did not exercise a real precision cache hit");
          std::vector<GpuQuerySystem> a(nq),b(nq);std::vector<double> wa(weight_count),wb(weight_count);
          check(cudaMemcpy(a.data(),ds,nq*sizeof(*ds),cudaMemcpyDeviceToHost),"cache API query download");
          check(cudaMemcpy(wa.data(),dw,weight_count*sizeof(double),cudaMemcpyDeviceToHost),"cache API diagnostic download");
          auto compare=[&](){
            check(cudaMemcpy(b.data(),other,nq*sizeof(*other),cudaMemcpyDeviceToHost),"cache API comparison query download");
            check(cudaMemcpy(wb.data(),other_weights,weight_count*sizeof(double),cudaMemcpyDeviceToHost),"cache API comparison diagnostic download");
            for(int i=0;i<nq;++i)if(!same_query_words(a[i],b[i]))throw std::runtime_error("Cached query system differs from comparison");
            if(std::memcmp(wa.data(),wb.data(),weight_count*sizeof(double)))throw std::runtime_error("Cached query diagnostics differ from comparison");
          };
          compare();
          // Also compare with the original uncached precision preparation.
          launch_direct_refined(dx,dz,nx,nz,di,dd,nq,bool(forward),alternate,pose,other,streams[1]);
          check(cudaStreamSynchronize(streams[1]),"cache API uncached comparison completion");
          compare();release();
        } catch(const std::exception& error) {
          std::cerr<<"PRECISION_CACHE_QUERY_TEST_ERROR "<<error.what()<<'\n';release();status=cudaErrorInvalidValue;
        }
      }
    }
    status=cudaGetLastError();
  }
  std::vector<GpuQuerySystem> results(nq);
  copy(results.data(),ds,nq*sizeof(*ds),cudaMemcpyDeviceToHost);
  copy(weights,dw,weight_count*sizeof(*dw),cudaMemcpyDeviceToHost);
  if(status==cudaSuccess)for(int i=0;i<nq;++i) {
    const auto& q=results[i];double* out=systems+47*i;
    out[0]=q.error;for(int d=0;d<6;++d)out[1+d]=q.gradient[d];
    for(int e=0;e<36;++e)out[7+e]=q.hessian[e];
    out[43]=q.valid;out[44]=q.shared_iterations;out[45]=q.shared_converged;out[46]=q.shared_update;
  }
  cudaFree(dx);cudaFree(dz);cudaFree(ds);cudaFree(di);cudaFree(dd);cudaFree(dw);return int(status);
}

extern "C" int shared_query_api(const double* x,int nx,const double* z,int nz,
    const double* transform,const unsigned* indices,const double* distances,
    int forward,int neighbors,double radius2,double bandwidth2,int enabled,int steps,
    double temperature,double damping,int initialization,double tolerance,double* systems,double* weights) {
  return shared_query_api_impl(x,nx,z,nz,transform,indices,distances,forward,neighbors,radius2,bandwidth2,
    enabled,steps,temperature,damping,initialization,tolerance,0u,systems,weights);
}
extern "C" int shared_query_ablation_api(const double* x,int nx,const double* z,int nz,
    const double* transform,const unsigned* indices,const double* distances,
    int forward,int neighbors,double radius2,double bandwidth2,int enabled,int steps,
    double temperature,double damping,int initialization,double tolerance,unsigned ablation_flags,
    double* systems,double* weights) {
  if((ablation_flags&~7u) || (ablation_flags && (!enabled || steps!=8)))return int(cudaErrorInvalidValue);
  return shared_query_api_impl(x,nx,z,nz,transform,indices,distances,forward,neighbors,radius2,bandwidth2,
    enabled,steps,temperature,damping,initialization,tolerance,ablation_flags,systems,weights);
}
}
