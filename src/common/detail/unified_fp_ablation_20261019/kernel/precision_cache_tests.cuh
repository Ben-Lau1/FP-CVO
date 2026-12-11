// Testing-only cache exercises. Registration never calls these entry points.
namespace fpn_gpu {
static bool same_precision_words(const CachedQueryPrecision& a,const CachedQueryPrecision& b) {
  return std::memcmp(a.original,b.original,sizeof(a.original))==0
    && std::memcmp(a.regularized,b.regularized,sizeof(a.regularized))==0
    && a.original_valid==b.original_valid && a.regularized_valid==b.regularized_valid;
}
static bool same_query_words(const GpuQuerySystem& a,const GpuQuerySystem& b) {
  return std::memcmp(&a.error,&b.error,sizeof(a.error))==0
    && std::memcmp(a.gradient,b.gradient,sizeof(a.gradient))==0
    && std::memcmp(a.hessian,b.hessian,sizeof(a.hessian))==0
    && a.valid==b.valid && a.shared_iterations==b.shared_iterations
    && a.shared_converged==b.shared_converged
    && std::memcmp(&a.shared_update,&b.shared_update,sizeof(a.shared_update))==0;
}

__global__ void precision_snapshot_delayed(const volatile CachedQueryPrecision* input,int count,
    CachedQueryPrecision* output) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  const auto started=clock64();while(clock64()-started<50000ULL){}
  CachedQueryPrecision value{};
  for(int e=0;e<9;++e) {
    value.original[e]=FloatPair::parts(input[i].original[e].hi,input[i].original[e].lo);
    value.regularized[e]=FloatPair::parts(input[i].regularized[e].hi,input[i].regularized[e].lo);
  }
  value.original_valid=input[i].original_valid;value.regularized_valid=input[i].regularized_valid;
  output[i]=value;
}

extern "C" int precision_cache_selftest(unsigned long long* report) {
  // report: synchronous cases, asynchronous snapshots, mismatches,
  // final requests, fixed preparations, moving preparations, hits, capacity.
  std::fill(report,report+8,0ULL);
  constexpr int maximum=257,stress_count=31,stress_steps=256;
  GpuPointCovariance *dx=nullptr,*dx2=nullptr;
  GpuMovingPose *dz=nullptr,*dz2=nullptr;
  CachedQueryPrecision *expected=nullptr,*observed=nullptr;
  cudaStream_t streams[2]{nullptr,nullptr};
  auto cleanup=[&](){
    for(auto stream:streams)if(stream)cudaStreamSynchronize(stream);
    cudaFree(dx);cudaFree(dx2);cudaFree(dz);cudaFree(dz2);cudaFree(expected);cudaFree(observed);
    for(auto stream:streams)if(stream)cudaStreamDestroy(stream);
  };
  try {
    std::vector<GpuPointCovariance> x(maximum);
    std::vector<GpuMovingPose> z(maximum);
    for(int i=0;i<maximum;++i)for(int e=0;e<9;++e) {
      const double value=e%4==0 ? .1+.02*(e/4)+.001*i : .002;
      x[i].covariance[e]=value;z[i].covariance[e]=1.3*value;
    }
    // Singular covariance checks must preserve validity as well as values.
    for(int e=0;e<9;++e)x[0].covariance[e]=z[0].covariance[e]=0.;
    check(cudaMalloc(&dx,maximum*sizeof(*dx)),"cache test fixed allocation");
    check(cudaMalloc(&dx2,maximum*sizeof(*dx2)),"cache test second fixed allocation");
    check(cudaMalloc(&dz,maximum*sizeof(*dz)),"cache test moving allocation");
    check(cudaMalloc(&dz2,maximum*sizeof(*dz2)),"cache test second moving allocation");
    const std::size_t slots=stress_steps*2*stress_count+2*maximum;
    check(cudaMalloc(&expected,slots*sizeof(*expected)),"cache test expected allocation");
    check(cudaMalloc(&observed,slots*sizeof(*observed)),"cache test observed allocation");
    for(auto& stream:streams)check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"cache test stream");
    auto upload=[&](){
      check(cudaMemcpy(dx,x.data(),maximum*sizeof(*dx),cudaMemcpyHostToDevice),"cache test fixed upload");
      check(cudaMemcpy(dz,z.data(),maximum*sizeof(*dz),cudaMemcpyHostToDevice),"cache test moving upload");
      check(cudaMemcpy(dx2,x.data(),maximum*sizeof(*dx2),cudaMemcpyHostToDevice),"cache test second fixed upload");
      check(cudaMemcpy(dz2,z.data(),maximum*sizeof(*dz2),cudaMemcpyHostToDevice),"cache test second moving upload");
    };
    upload();
    auto& cache=shared_direct_precision_workspace();
    auto owner=next_direct_precision_owner();
    std::uint64_t epoch=1;
    auto compare=[&](int nx,int nz,double bandwidth,bool forward,int side,
                     const GpuPointCovariance* xx,const GpuMovingPose* zz) {
      const auto stream=streams[side];
      cache.prepare(xx,zz,nx,nz,bandwidth,owner,epoch,forward,stream);
      precision_snapshot_delayed<<<(nx+127)/128,128,0,stream>>>(cache.fixed,nx,observed);
      precision_snapshot_delayed<<<(nz+127)/128,128,0,stream>>>(cache.moving,nz,observed+nx);
      cache.record_use(forward,stream);
      prepare_query_precisions<<<(nx+127)/128,128,0,stream>>>(xx,nx,bandwidth,expected);
      prepare_query_precisions<<<(nz+127)/128,128,0,stream>>>(zz,nz,bandwidth,expected+nx);
      check(cudaGetLastError(),"cache test comparison kernels");
      check(cudaStreamSynchronize(stream),"cache test comparison completion");
      std::vector<CachedQueryPrecision> a(nx+nz),b(nx+nz);
      check(cudaMemcpy(a.data(),expected,a.size()*sizeof(a[0]),cudaMemcpyDeviceToHost),"cache test expected download");
      check(cudaMemcpy(b.data(),observed,b.size()*sizeof(b[0]),cudaMemcpyDeviceToHost),"cache test observed download");
      for(std::size_t i=0;i<a.size();++i)if(!same_precision_words(a[i],b[i]))++report[2];
      ++report[0];
    };
    compare(17,19,.1,true,0,dx,dz);
    if(cache.fixed_preparations!=1 || cache.moving_preparations!=1)throw std::runtime_error("Cold cache did not prepare both arrays");
    compare(17,19,.1,false,1,dx,dz);
    if(cache.hits!=1 || cache.fixed_preparations!=1 || cache.moving_preparations!=1)throw std::runtime_error("Opposite direction did not reuse identical arrays");
    z[3].covariance[0]+=.012;upload();advance_direct_precision_epoch(epoch);
    compare(17,19,.1,true,0,dx,dz);
    if(cache.fixed_preparations!=1 || cache.moving_preparations!=2)throw std::runtime_error("Pose update did not preserve fixed precision");
    compare(17,19,.2,false,1,dx,dz);
    if(cache.fixed_preparations!=2 || cache.moving_preparations!=3)throw std::runtime_error("Bandwidth did not invalidate both arrays");
    x[4].covariance[4]+=.023;z[4].covariance[8]+=.031;upload();owner=next_direct_precision_owner();epoch=1;
    compare(17,19,.2,true,0,dx,dz);
    if(cache.fixed_preparations!=1 || cache.moving_preparations!=1)throw std::runtime_error("New geometry owner reused stale covariance");
    compare(13,11,.2,false,1,dx,dz);
    compare(maximum,maximum,.2,true,0,dx,dz);
    if(cache.capacity<maximum)throw std::runtime_error("Cache growth failed");
    compare(maximum,maximum,.2,false,1,dx2,dz2);
    compare(17,19,+0.,true,0,dx,dz);
    const auto before_zero=cache.fixed_preparations;
    compare(17,19,-0.,false,1,dx,dz);
    if(cache.fixed_preparations!=before_zero+1)throw std::runtime_error("Bandwidth key lost signed-zero bits");
    // Queue all readers and invalidations without host synchronization.
    // The second half also changes streams while keeping the direction fixed.
    owner=next_direct_precision_owner();
    for(int i=0;i<stress_steps;++i) {
      const bool forward=i<stress_steps/2 ? i%2==0 : true;
      const auto stream=streams[i%2];
      const double bandwidth=.01+.1*((i/2)%5);
      auto* reference=expected+i*2*stress_count;
      auto* snapshot=observed+i*2*stress_count;
      cache.prepare(dx,dz,stress_count,stress_count,bandwidth,owner,1+i/2,forward,stream);
      precision_snapshot_delayed<<<1,128,0,stream>>>(cache.fixed,stress_count,snapshot);
      precision_snapshot_delayed<<<1,128,0,stream>>>(cache.moving,stress_count,snapshot+stress_count);
      cache.record_use(forward,stream);
      prepare_query_precisions<<<1,128,0,stream>>>(dx,stress_count,bandwidth,reference);
      prepare_query_precisions<<<1,128,0,stream>>>(dz,stress_count,bandwidth,reference+stress_count);
    }
    for(auto stream:streams)check(cudaStreamSynchronize(stream),"cache stress completion");
    std::vector<CachedQueryPrecision> a(stress_steps*2*stress_count),b(a.size());
    check(cudaMemcpy(a.data(),expected,a.size()*sizeof(a[0]),cudaMemcpyDeviceToHost),"cache stress expected download");
    check(cudaMemcpy(b.data(),observed,b.size()*sizeof(b[0]),cudaMemcpyDeviceToHost),"cache stress observed download");
    for(std::size_t i=0;i<a.size();++i)if(!same_precision_words(a[i],b[i]))++report[2];
    report[1]=stress_steps;report[3]=cache.requests;report[4]=cache.fixed_preparations;
    report[5]=cache.moving_preparations;report[6]=cache.hits;report[7]=cache.capacity;
    if(cache.requests!=stress_steps || cache.fixed_preparations!=stress_steps/2 ||
       cache.moving_preparations!=stress_steps/2 || cache.hits!=stress_steps/2)
      throw std::runtime_error("Cache stress route counts disagree");
    cleanup();return report[2]?2:0;
  } catch(const std::exception& error) {
    std::cerr<<"PRECISION_CACHE_SELFTEST_ERROR "<<error.what()<<'\n';cleanup();return 1;
  }
}
}
