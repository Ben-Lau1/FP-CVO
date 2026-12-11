// Host-owned cache metadata; arithmetic stays in prepare_query_precisions.
// The owning backend's immutable cloud generation and prepared-pose epoch
// are part of the contract. Zero generations use the uncached API path.
static std::uint64_t next_direct_precision_owner() {
  static std::atomic<std::uint64_t> next{1};
  const auto owner=next.fetch_add(1,std::memory_order_relaxed);
  if(!owner)throw std::overflow_error("Direct precision owner generation exhausted");
  return owner;
}

static void advance_direct_precision_epoch(std::uint64_t& epoch) {
  if(epoch==std::numeric_limits<std::uint64_t>::max())
    throw std::overflow_error("Direct precision pose generation exhausted");
  ++epoch;
}

struct SharedDirectPrecisionWorkspace {
  CachedQueryPrecision* fixed=nullptr;
  CachedQueryPrecision* moving=nullptr;
  int capacity=0,device=-1;
  cudaEvent_t ready=nullptr,used[2]{nullptr,nullptr};
  bool used_valid[2]{false,false};
  std::uint64_t owner=0,epoch=0,bandwidth_bits=0;
  const GpuPointCovariance* fixed_source=nullptr;
  const GpuMovingPose* moving_source=nullptr;
  int fixed_count=0,moving_count=0;
  std::uint64_t requests=0,fixed_preparations=0,moving_preparations=0,hits=0;

  void synchronize_readers() {
    for(int d=0;d<2;++d)if(used_valid[d])
      check(cudaEventSynchronize(used[d]),"precision cache reader completion");
  }
  void ensure(int count) {
    int current=-1;check(cudaGetDevice(&current),"precision cache device");
    if(device!=-1 && current!=device)throw std::runtime_error("Precision cache device changed");
    device=current;
    if(!ready) {
      check(cudaEventCreateWithFlags(&ready,cudaEventDisableTiming),"precision cache ready event");
      for(int d=0;d<2;++d)check(cudaEventCreateWithFlags(&used[d],cudaEventDisableTiming),"precision cache used event");
    }
    if(count<=capacity)return;
    synchronize_readers();
    if(fixed)check(cudaFree(fixed),"precision cache fixed release");
    if(moving)check(cudaFree(moving),"precision cache moving release");
    fixed=nullptr;moving=nullptr;capacity=1;
    while(capacity<count)capacity*=2;
    check(cudaMalloc(&fixed,capacity*sizeof(*fixed)),"precision cache fixed allocation");
    check(cudaMalloc(&moving,capacity*sizeof(*moving)),"precision cache moving allocation");
    owner=0;epoch=0;fixed_source=nullptr;moving_source=nullptr;
  }
  void prepare(const GpuPointCovariance* x,const GpuMovingPose* z,int nx,int nz,
      double bandwidth,std::uint64_t geometry_owner,std::uint64_t pose_epoch,
      bool forward,cudaStream_t stream) {
    if(!geometry_owner || !pose_epoch)throw std::invalid_argument("Precision cache requires nonzero generations");
    ensure(std::max(nx,nz));
    const int direction=forward?0:1;
    // Chain every use of the same direction, including recycled stream
    // handles. An older reader remains protected when its event is recorded again.
    if(used_valid[direction])
      check(cudaStreamWaitEvent(stream,used[direction]),"precision cache direction handoff");
    std::uint64_t bits=0;std::memcpy(&bits,&bandwidth,sizeof(bits));
    const bool same_geometry=owner==geometry_owner && fixed_source==x && moving_source==z
      && fixed_count==nx && moving_count==nz;
    const bool fixed_hit=same_geometry && bandwidth_bits==bits;
    const bool moving_hit=fixed_hit && epoch==pose_epoch;
    if(owner!=geometry_owner)requests=fixed_preparations=moving_preparations=hits=0;
    ++requests;
    if(moving_hit) {
      ++hits;
      check(cudaStreamWaitEvent(stream,ready),"precision cache ready wait");
      return;
    }
    // Both directions may still read the preceding arrays. Queue waits on
    // their last uses before overwriting either array, including across owners.
    for(int d=0;d<2;++d)if(used_valid[d])
      check(cudaStreamWaitEvent(stream,used[d]),"precision cache overwrite wait");
    if(!fixed_hit) {
      prepare_query_precisions<<<(nx+127)/128,128,0,stream>>>(x,nx,bandwidth,fixed);
      ++fixed_preparations;
    }
    prepare_query_precisions<<<(nz+127)/128,128,0,stream>>>(z,nz,bandwidth,moving);
    ++moving_preparations;
    check(cudaGetLastError(),"shared precision preparation launch");
    check(cudaEventRecord(ready,stream),"precision cache ready record");
    owner=geometry_owner;epoch=pose_epoch;bandwidth_bits=bits;
    fixed_source=x;moving_source=z;fixed_count=nx;moving_count=nz;
  }
  void record_use(bool forward,cudaStream_t stream) {
    const int d=forward?0:1;
    check(cudaEventRecord(used[d],stream),"precision cache use record");
    used_valid[d]=true;
  }
  ~SharedDirectPrecisionWorkspace() {
    for(int d=0;d<2;++d)if(used_valid[d])cudaEventSynchronize(used[d]);
    if(fixed)cudaFree(fixed);if(moving)cudaFree(moving);
    if(ready)cudaEventDestroy(ready);
    for(auto event:used)if(event)cudaEventDestroy(event);
  }
};

static SharedDirectPrecisionWorkspace& shared_direct_precision_workspace() {
  static thread_local SharedDirectPrecisionWorkspace workspace;
  return workspace;
}

static void report_direct_precision_owner(std::uint64_t owner) {
  const auto& cache=shared_direct_precision_workspace();
  if(cache.owner==owner)
    std::cerr<<"PRECISION_REUSE_STATS "<<owner<<' '<<cache.requests<<' '
      <<cache.fixed_preparations<<' '<<cache.moving_preparations<<' '<<cache.hits<<'\n';
}
