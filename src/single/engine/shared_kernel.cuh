// Private internal coupling: common covariance 0.1 G, independent covariance 0.9 G.
#include "detail/unified_fp_ablation_20261019/kernel/float_pair.cuh"
// Compensated FP32-pair query arithmetic; FP64 geometry inverses and outer pose solve.
// Transcendental functions evaluate the represented value in FP64.
namespace merged_float_math {
template<class A> __device__ __forceinline__ void mv(const A* a,const FloatPair* x,FloatPair* y) {
  for(int i=0;i<3;++i)y[i]=FloatPair(a[3*i])*x[0]+FloatPair(a[3*i+1])*x[1]+FloatPair(a[3*i+2])*x[2];
}
__device__ __forceinline__ FloatPair dot(const FloatPair* x,const FloatPair* y) {
  return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];
}
__device__ __forceinline__ void cross(const FloatPair* x,const FloatPair* y,FloatPair* z) {
  z[0]=x[1]*y[2]-x[2]*y[1];z[1]=x[2]*y[0]-x[0]*y[2];z[2]=x[0]*y[1]-x[1]*y[0];
}
}
template<class A> __device__ __forceinline__ bool mixed_inverse3(const A* a,FloatPair* result) {
  double source[9],inverse[9];
  for(int i=0;i<9;++i)source[i]=double(a[i]);
  if(!inverse3(source,inverse))return false;
  for(int i=0;i<9;++i)result[i]=FloatPair(inverse[i]);
  return true;
}
// Only the common-system inverse uses compensated arithmetic. Geometry inverses
// with binary64 inputs retain the original implementation and validity checks.
__device__ __forceinline__ bool mixed_inverse3(const FloatPair* a,FloatPair* out) {
  const FloatPair c00=a[4]*a[8]-a[5]*a[7];
  const FloatPair c01=a[5]*a[6]-a[3]*a[8];
  const FloatPair c02=a[3]*a[7]-a[4]*a[6];
  const FloatPair determinant=a[0]*c00+a[1]*c01+a[2]*c02;
  if(determinant==FloatPair(0.f)||!isfinite(determinant))return false;
  const FloatPair reciprocal=FloatPair(1.f)/determinant;
  out[0]=c00*reciprocal;
  out[1]=(a[2]*a[7]-a[1]*a[8])*reciprocal;
  out[2]=(a[1]*a[5]-a[2]*a[4])*reciprocal;
  out[3]=c01*reciprocal;
  out[4]=(a[0]*a[8]-a[2]*a[6])*reciprocal;
  out[5]=(a[2]*a[3]-a[0]*a[5])*reciprocal;
  out[6]=c02*reciprocal;
  out[7]=(a[1]*a[6]-a[0]*a[7])*reciprocal;
  out[8]=(a[0]*a[4]-a[1]*a[3])*reciprocal;
  for(int e=0;e<9;++e)if(!isfinite(out[e]))return false;
  return true;
}
struct CachedQueryPrecision {
  FloatPair original[9], regularized[9];
  int original_valid, regularized_valid;
};
template<class Cloud> __global__ void prepare_query_precisions(const Cloud* cloud,int count,double bandwidth,CachedQueryPrecision* out) {
  const int i=blockIdx.x*blockDim.x+threadIdx.x;if(i>=count)return;
  CachedQueryPrecision value{};double regularized[9];
  for(int e=0;e<9;++e)regularized[e]=cloud[i].covariance[e];
  for(int d=0;d<3;++d)regularized[4*d]+=bandwidth;
  value.original_valid=mixed_inverse3(cloud[i].covariance,value.original);
  value.regularized_valid=mixed_inverse3(regularized,value.regularized);
  out[i]=value;
}
struct QueryPrecisionWorkspace {
  CachedQueryPrecision* fixed=nullptr;CachedQueryPrecision* moving=nullptr;
  int capacity=0;int device=-1;
  void ensure(int count,cudaStream_t stream) {
    int current=-1;cudaGetDevice(&current);
    if(device!=-1 && device!=current)throw std::runtime_error("Precision workspace device changed");
    device=current;
    if(count<=capacity)return;
    check(cudaStreamSynchronize(stream),"precision workspace resize wait");
    if(fixed)check(cudaFree(fixed),"precision fixed release");
    if(moving)check(cudaFree(moving),"precision moving release");
    capacity=1;while(capacity<count)capacity*=2;
    check(cudaMalloc(&fixed,capacity*sizeof(CachedQueryPrecision)),"precision fixed allocation");
    check(cudaMalloc(&moving,capacity*sizeof(CachedQueryPrecision)),"precision moving allocation");
  }
};
#include "detail/unified_fp_ablation_20261019/kernel/precision_reuse.cuh"
__device__ __forceinline__ FloatPair temperature_divide(FloatPair x,FloatPair theta) {
  return theta==FloatPair(1.) ? x : x/theta;
}
// Additive exponential FP responses with exact executed-unroll derivatives.
// Each power-of-two subwarp owns one query; each lane owns one candidate.
struct RefinedComponent {
  FloatPair P[9],M[9],r[3],mr[3];
  FloatPair seed,seed_force[3],seed_torque[3];
  int moving_index=0,fixed_index=0;
};
struct RefinedValue {FloatPair energy,force[3],torque[3],dh[3];};

template<int W> __device__ __forceinline__ FloatPair group_sum(FloatPair v,unsigned mask) {
  #pragma unroll
  for(int offset=W/2;offset>0;offset/=2)v+=pair_xor_shuffle(mask,v,offset,W);
  return v;
}
template<int W> __device__ __forceinline__ FloatPair group_min(FloatPair v,unsigned mask) {
  #pragma unroll
  for(int offset=W/2;offset>0;offset/=2)v=fminf(v,pair_xor_shuffle(mask,v,offset,W));
  return v;
}
__device__ __forceinline__ void refined_seed(RefinedComponent& c,const double* C,const double* D,FloatPair b2) {
  using namespace merged_float_math;
  FloatPair p[3],v[3];mv(c.P,c.r,p);mv(D,p,v);
  c.seed=.5f*dot(c.r,p);
  for(int d=0;d<3;++d)c.seed_force[d]=p[d];
  cross(p,v,c.seed_torque);
}
__device__ __forceinline__ RefinedValue refined_quadratic(const RefinedComponent& c,const double* C,const double* D,
    const FloatPair* Gi,const FloatPair* h,bool forward,FloatPair b2,bool derivatives=true,double fraction=.1) {
  using namespace merged_float_math;
  RefinedValue out{};const FloatPair sign=forward?1.f:-1.f;
  FloatPair shifted[3],mu[3],k[3];
  for(int d=0;d<3;++d)shifted[d]=c.r[d]+sign*h[d];
  mv(c.M,shifted,mu);mv(Gi,h,k);
  out.energy=.5f*(dot(h,k)+dot(shifted,mu));
  for(int d=0;d<3;++d){out.force[d]=mu[d];out.dh[d]=k[d]+sign*mu[d];}
  if(derivatives) {
    FloatPair Dmu[3],extra[3];mv(D,mu,Dmu);
    if(forward) {
      cross(k,h,out.torque);
      cross(mu,Dmu,extra);
      for(int d=0;d<3;++d)out.torque[d]+=FloatPair(1.-fraction)*extra[d];
    } else cross(mu,Dmu,out.torque);
  }
  return out;
}

template<int W,int STEPS,bool STANDARD=false,bool ABLATION=false,int THETA4=4> __global__ __launch_bounds__(128,3) void refined_query_kernel(
    const GpuPointCovariance* fixed,const GpuMovingPose* moving_pose,int fixed_count,int moving_count,
    const std::uint32_t* candidate_indices,const double* candidate_distances,int query_count,bool forward,
    V3KernelParameters p,GpuRigidPose pose,GpuQuerySystem* output,
    const CachedQueryPrecision* fixed_precision,const CachedQueryPrecision* moving_precision) {
  using namespace merged_float_math;
  // Constant specialization of the unchanged accepted configuration prevents
  // unused generic temperature/power paths from inflating register allocation.
  if constexpr(STANDARD) {
    p.temperature=double(THETA4)/4.;p.direct_temperature=1.;p.direct_damping=.9;
    p.direct_initialization=1;p.direct_tolerance=0.;
  }
  const int thread=blockIdx.x*blockDim.x+threadIdx.x,query=thread/W,lane=thread%W;
  if(query>=query_count)return;
  // Query bounds remove whole W-lane groups. Every surviving group contains
  // all of its lanes, so this is the same mask as activemask & group_mask.
  // W=32 now exposes a compile-time full-warp mask to the CUDA backend.
  unsigned mask=0xffffffffu;
  if constexpr(W<32)mask=((1u<<W)-1u)<<((threadIdx.x&31)-lane);
  // Keep the accepted Full specialization free of ablation arithmetic.
  const bool hard_inlier=ABLATION && (p.ablation_flags&1u);
  const bool uniform_internal=ABLATION && (p.ablation_flags&2u);
  const double fraction=(ABLATION && (p.ablation_flags&4u))?1.:.1;
  const bool no_outlier=ABLATION && (p.ablation_flags&2u);
  const bool no_normalizer=ABLATION && (p.ablation_flags&4u);
  const int stride=p.neighbors+1;
  const auto index=lane<p.neighbors?candidate_indices[query*stride+lane]:kInvalidNode;
  bool valid=lane<p.neighbors && index!=kInvalidNode && index<static_cast<unsigned>(forward?fixed_count:moving_count)
    && candidate_distances[query*stride+lane]<=p.maximum_squared;
  RefinedComponent c{};
  c.fixed_index=forward?(valid?index:0):query;c.moving_index=forward?query:(valid?index:0);
  const auto& x=fixed[c.fixed_index];const auto& z=moving_pose[c.moving_index];
  const double* G=forward?moving_pose[query].covariance:fixed[query].covariance;
  FloatPair Gi[9]{};const FloatPair sign=forward?1.f:-1.f;
  if constexpr(STEPS>0) {
    const auto& gp=forward?moving_precision[query]:fixed_precision[query];
    if(!gp.original_valid){if(lane==0){GpuQuerySystem empty{};empty.valid=1;output[query]=empty;}return;}
    for(int e=0;e<9;++e)Gi[e]=gp.original[e]/FloatPair(fraction);
  }
  if(valid) {
    c.r[0]=x.point.x-z.point.x;c.r[1]=x.point.y-z.point.y;c.r[2]=x.point.z-z.point.z;
    double total[9],neighbor[9];
    for(int e=0;e<9;++e){total[e]=x.covariance[e]+z.covariance[e];neighbor[e]=forward?x.covariance[e]:z.covariance[e];}
    for(int d=0;d<3;++d){total[4*d]+=p.bandwidth_squared;neighbor[4*d]+=p.bandwidth_squared;}
    valid=mixed_inverse3(total,c.P);
    if constexpr(STEPS>0){
      // The candidate precision now depends on both patches, including the
      // unshared part of the query budget. It cannot use a candidate-only cache.
      for(int e=0;e<9;++e)neighbor[e]+=(1.-fraction)*G[e];
      valid=valid&&mixed_inverse3(neighbor,c.M);
    }
    if(valid){
      refined_seed(c,x.covariance,z.covariance,p.bandwidth_squared);
      mv(c.M,c.r,c.mr);
      if constexpr(STEPS>0) {
        if(p.direct_initialization==0) {
        const FloatPair zero[3]{};
        const auto initial=refined_quadratic(c,x.covariance,z.covariance,Gi,zero,forward,p.bandwidth_squared,true,fraction);
        c.seed=initial.energy;
        for(int d=0;d<3;++d){c.seed_force[d]=initial.force[d];c.seed_torque[d]=initial.torque[d];}
        } else if(p.direct_initialization==2) {
          c.seed=0.f;for(int d=0;d<3;++d){c.seed_force[d]=0.f;c.seed_torque[d]=0.f;}
        }
      }
      valid=isfinite(c.seed);
    }
  }
  const int count=int(double(group_sum<W>(valid?1.f:0.f,mask)));
  if(count==0){if(lane==0){GpuQuerySystem empty{};empty.valid=1;output[query]=empty;}return;}
  FloatPair old_min=0.f,old_partition=1.f,old_probability=0.f;
  if(p.shared_weight_output) {
    if constexpr(!ABLATION) {
    old_min=group_min<W>(valid?fminf(FloatPair(p.outlier_energy),c.seed):FloatPair(p.outlier_energy),mask);
    old_partition=group_sum<W>(valid?expf(temperature_divide(-(c.seed-old_min),FloatPair(p.temperature))):0.f,mask)+expf(temperature_divide(-(FloatPair(p.outlier_energy)-old_min),FloatPair(p.temperature)));
    old_probability=valid?expf(temperature_divide(-(c.seed-old_min),FloatPair(p.temperature)))/old_partition:0.f;
    } else {
      bool seed_active=valid;
      if(hard_inlier) {
        const FloatPair seed_min=group_min<W>(valid?c.seed:FloatPair(INFINITY),mask);
        const int winner=int(double(group_min<W>(valid&&c.seed==seed_min?FloatPair(lane):FloatPair(W),mask)));
        seed_active=valid&&lane==winner;
      }
      old_min=no_outlier?group_min<W>(seed_active?c.seed:FloatPair(INFINITY),mask)
        :group_min<W>(seed_active?fminf(FloatPair(p.outlier_energy),c.seed):FloatPair(p.outlier_energy),mask);
      const FloatPair response=seed_active?expf(temperature_divide(-(c.seed-old_min),FloatPair(p.temperature))):FloatPair(0.f);
      old_partition=group_sum<W>(response,mask)
        +(no_outlier?FloatPair(0.f):expf(temperature_divide(-(FloatPair(p.outlier_energy)-old_min),FloatPair(p.temperature))));
      old_probability=response/old_partition;
    }
  }
  // Each query owns one history; candidate lanes share its common solves.
  __shared__ FloatPair block_hs[128/W][(STEPS>0?STEPS:1)][3];
  __shared__ FloatPair block_us[128/W][(STEPS>0?STEPS:1)][3];
  __shared__ FloatPair block_inverses[128/W][(STEPS>0?STEPS:1)][9];
  auto& hs=block_hs[threadIdx.x/W];
  auto& us=block_us[threadIdx.x/W];
  auto& inverses=block_inverses[threadIdx.x/W];
  FloatPair weights[(STEPS>0?STEPS:1)]{};
  FloatPair cost=c.seed;RefinedValue direct{};int used_steps=0;
  const FloatPair final_theta=FloatPair(p.temperature);
  #pragma unroll 1
  for(int iteration=0;iteration<STEPS;++iteration) {
    const FloatPair theta=(p.temperature==1. && p.direct_temperature==1.)?FloatPair(1.):final_theta*(STEPS<=1||FloatPair(p.direct_temperature)==1.f?1.f:powf(FloatPair(p.direct_temperature),FloatPair(STEPS-1-iteration)/FloatPair(STEPS-1)));
    const FloatPair minimum=group_min<W>(valid?cost:INFINITY,mask);
    if(hard_inlier) {
      // The selected branch is constant locally; argmin ties prefer the first lane.
      const int winner=int(double(group_min<W>(valid&&cost==minimum?FloatPair(lane):FloatPair(W),mask)));
      weights[iteration]=valid&&lane==winner?1.f:0.f;
    } else weights[iteration]=valid?(uniform_internal?FloatPair(1.):expf(temperature_divide(-(cost-minimum),theta))):FloatPair(0.);
    used_steps=iteration+1;
    FloatPair A[9],rhs[3];
    #pragma unroll
    for(int row=0;row<3;++row)for(int col=row;col<3;++col) {
      const FloatPair value=group_sum<W>(weights[iteration]*(Gi[3*row+col]+c.M[3*row+col]),mask);
      A[3*row+col]=value;A[3*col+row]=value;
    }
    for(int d=0;d<3;++d)rhs[d]=group_sum<W>(-sign*weights[iteration]*c.mr[d],mask);
    int invertible=1;
    if(lane==0)invertible=mixed_inverse3(A,inverses[iteration]);
    invertible=__shfl_sync(mask,invertible,0,W);
    __syncwarp(mask);
    if(!invertible){if(lane==0){GpuQuerySystem empty{};empty.valid=1;output[query]=empty;}return;}
    if(lane==0)mv(inverses[iteration],rhs,us[iteration]);
    __syncwarp(mask);
    const FloatPair damping=iteration==0?1.f:FloatPair(p.direct_damping);
    if(lane==0)for(int d=0;d<3;++d)hs[iteration][d]=damping*us[iteration][d]+(iteration==0?0.f:(1-damping)*hs[iteration-1][d]);
    __syncwarp(mask);
    if(valid){direct=refined_quadratic(c,x.covariance,z.covariance,Gi,hs[iteration],forward,p.bandwidth_squared,false,fraction);cost=direct.energy;}
  }
  FloatPair score_sensitivity=0.f,outlier_probability=0.f,query_energy=0.f;
  // Every intervention uses the identical additive readout.
  const FloatPair response=valid?expf(temperature_divide(-cost,final_theta)):FloatPair(0.f);
  query_energy=-group_sum<W>(response,mask);
  score_sensitivity=temperature_divide(response,final_theta);
  FloatPair force[3]{},torque[3]{};
  if constexpr(STEPS==0) {
    if(valid)for(int d=0;d<3;++d){force[d]=score_sensitivity*c.seed_force[d];torque[d]=score_sensitivity*c.seed_torque[d];}
  } else {
    FloatPair coefficient=score_sensitivity,propagated[3]{};
    #pragma unroll 1
    for(int iteration=used_steps-1;iteration>=0;--iteration) {
      const FloatPair theta=(p.temperature==1. && p.direct_temperature==1.)?FloatPair(1.):final_theta*(STEPS<=1||FloatPair(p.direct_temperature)==1.f?1.f:powf(FloatPair(p.direct_temperature),FloatPair(STEPS-1-iteration)/FloatPair(STEPS-1)));
      if(valid)direct=refined_quadratic(c,x.covariance,z.covariance,Gi,hs[iteration],forward,p.bandwidth_squared,true,fraction);
      FloatPair bar[3],v[3];
      for(int d=0;d<3;++d)bar[d]=propagated[d]+group_sum<W>(valid?coefficient*direct.dh[d]:0.f,mask);
      const FloatPair damping=iteration==0?1.f:FloatPair(p.direct_damping);
      mv(inverses[iteration],bar,v);for(int d=0;d<3;++d)v[d]*=damping;
      if(valid) {
        FloatPair shifted[3],mu[3],k[3],g[3],mv_adjoint[3],chain[3];
        for(int d=0;d<3;++d)shifted[d]=c.r[d]+sign*us[iteration][d];
        mv(c.M,shifted,mu);mv(Gi,us[iteration],k);mv(c.M,v,mv_adjoint);
        for(int d=0;d<3;++d)g[d]=k[d]+sign*mu[d];
        if(forward) {
          FloatPair gv[3],second[3];mv(Gi,v,gv);cross(us[iteration],gv,chain);cross(v,k,second);
          for(int d=0;d<3;++d)chain[d]+=second[d];
          // Both the shared query precision and the residual precision rotate.
          FloatPair Dmu[3],Da[3],left[3],right[3];
          mv(z.covariance,mu,Dmu);mv(z.covariance,mv_adjoint,Da);
          cross(Dmu,mv_adjoint,left);cross(Da,mu,right);
          for(int d=0;d<3;++d)chain[d]+=FloatPair(1.-fraction)*(left[d]+right[d]);
        } else {
          FloatPair Dmu[3],Da[3],second[3];
          mv(z.covariance,mu,Dmu);mv(z.covariance,mv_adjoint,Da);
          cross(mv_adjoint,Dmu,chain);cross(mu,Da,second);
          for(int d=0;d<3;++d)chain[d]+=second[d];
        }
        for(int d=0;d<3;++d) {
          force[d]+=coefficient*direct.force[d]-sign*weights[iteration]*mv_adjoint[d];
          torque[d]+=coefficient*direct.torque[d]+weights[iteration]*chain[d];
        }
        coefficient=(hard_inlier||uniform_internal)?FloatPair(0.):temperature_divide(weights[iteration]*dot(v,g),theta);
        if(iteration==0)for(int d=0;d<3;++d){force[d]+=coefficient*c.seed_force[d];torque[d]+=coefficient*c.seed_torque[d];}
      }
      for(int d=0;d<3;++d)propagated[d]=(1-damping)*bar[d];
    }
  }
  // Diagnostics finish before pose contraction so local geometry/adjoint
  // temporaries need not stay live through all 27 output entries.
  FloatPair stationarity=0.f;
  if constexpr(STEPS>0) {
    if(p.shared_weight_output) {
    // Final stationarity is diagnostic only; optimizer stopping above is unchanged.
    if(valid)direct=refined_quadratic(c,x.covariance,z.covariance,Gi,hs[used_steps-1],forward,p.bandwidth_squared,true,fraction);
    // Residual of the actual final kernel-sum stationarity condition.
    const FloatPair local_min=group_min<W>(valid?cost:FloatPair(INFINITY),mask);
    const FloatPair local_weight=valid?expf(temperature_divide(-(cost-local_min),final_theta)):FloatPair(0.f);
    const FloatPair mass=group_sum<W>(local_weight,mask);
    FloatPair residual[3],scaled[3];
    for(int d=0;d<3;++d)residual[d]=group_sum<W>(valid?local_weight*direct.dh[d]:0.f,mask)/mass;
    mv(G,residual,scaled);stationarity=sqrtf(fmaxf(0.f,FloatPair(fraction)*dot(residual,scaled)));
    }
  }
  __shared__ FloatPair block_world[128/W][27];
  auto& world=block_world[threadIdx.x/W];
  FloatPair lever[3]={FloatPair(z.point.x-pose.translation[0]),FloatPair(z.point.y-pose.translation[1]),FloatPair(z.point.z-pose.translation[2])};
  FloatPair moment[3];cross(force,lever,moment);
  for(int d=0;d<3;++d){
    const FloatPair angular=group_sum<W>(moment[d]+torque[d],mask);
    const FloatPair linear=group_sum<W>(force[d],mask);
    if(lane==0){world[21+d]=angular;world[24+d]=linear;}
  }
  // Physical covariance precisions are symmetric. Average only their tiny
  // numerical skew before forming moments; this ordering change is validated.
  for(int d=0;d<3;++d)c.P[4*d]*=score_sensitivity;
  for(int r=0;r<3;++r)for(int s=r+1;s<3;++s){
    const FloatPair value=score_sensitivity*(.5f*(c.P[3*r+s]+c.P[3*s+r]));
    c.P[3*r+s]=value;c.P[3*s+r]=value;
  }
  FloatPair SP[9];
  for(int col=0;col<3;++col){
    SP[col]=lever[1]*c.P[6+col]-lever[2]*c.P[3+col];
    SP[3+col]=lever[2]*c.P[col]-lever[0]*c.P[6+col];
    SP[6+col]=lever[0]*c.P[3+col]-lever[1]*c.P[col];
  }
  int packed=0;
  for(int r=0;r<3;++r)for(int s=r;s<3;++s){
    FloatPair angular;
    if(s==0)angular=SP[3*r+2]*lever[1]-SP[3*r+1]*lever[2];
    else if(s==1)angular=SP[3*r]*lever[2]-SP[3*r+2]*lever[0];
    else angular=SP[3*r+1]*lever[0]-SP[3*r]*lever[1];
    const FloatPair rr=group_sum<W>(angular,mask),tt=group_sum<W>(c.P[3*r+s],mask);
    if(lane==0){world[packed]=rr;world[15+packed]=tt;}++packed;
  }
  for(int e=0;e<9;++e){const FloatPair value=group_sum<W>(SP[e],mask);if(lane==0)world[6+e]=value;}
  __syncwarp(mask);
  GpuQuerySystem& result=output[query];
  // After reduction, separate lanes own independent body-frame entries.
  for(int entry=lane;entry<27;entry+=W){
    FloatPair value=0.f;
    if(entry>=21){
      const int a=entry-21,axis=a%3,offset=a<3?21:24;
      for(int d=0;d<3;++d)value+=FloatPair(pose.rotation[3*d+axis])*world[offset+d];
      result.gradient[a]=double(a<3?value:-value);
    } else {
      int index=entry,a=0,b=0;
      for(int row=0;row<6;++row){if(index<6-row){a=row;b=row+index;break;}index-=6-row;}
      for(int r=0;r<3;++r){
        FloatPair product=0.f;
        for(int s=0;s<3;++s){
          int address;
          if(a<3 && b>=3)address=6+3*r+s;
          else {const int u=r<s?r:s,v=r<s?s:r;address=(a<3?0:15)+u*(7-u)/2+v-u;}
          product+=world[address]*FloatPair(pose.rotation[3*s+b%3]);
        }
        value+=FloatPair(pose.rotation[3*r+a%3])*product;
      }
      result.hessian[6*a+b]=double(value);result.hessian[6*b+a]=double(value);
    }
  }
  if(lane==0) {
    // Hard inliers and outlier removal retain the original eligible K+1 denominator.
    // Removing that denominator is a separate, independently controlled ablation.
    result.error=double(query_energy);result.valid=1;result.shared_iterations=used_steps;
    result.shared_converged=(p.shared_weight_output&&used_steps>0&&stationarity<=p.direct_tolerance);result.shared_update=double(stationarity);

    // Objective/status fields complete the already-stored system.
  }
  if(p.shared_weight_output) {
    double* diagnostic=p.shared_weight_output+query*(2*stride+5);
    if(lane<p.neighbors){diagnostic[lane]=double(old_probability);diagnostic[stride+lane]=double(score_sensitivity);}
    if(lane==0){
      diagnostic[p.neighbors]=no_outlier?0.:double(expf(temperature_divide(-(FloatPair(p.outlier_energy)-old_min),FloatPair(p.temperature)))/old_partition);
      diagnostic[stride+p.neighbors]=double(outlier_probability);
      for(int d=0;d<3;++d)diagnostic[2*stride+d]=STEPS>0?double(hs[used_steps-1][d]):0.;
      diagnostic[2*stride+3]=used_steps;diagnostic[2*stride+4]=result.shared_update;
    }
  }
}

void launch_direct_refined(const GpuPointCovariance* fixed,const GpuMovingPose* moving_pose,
    int fixed_count,int moving_count,const std::uint32_t* indices,const double* distances,int count,bool forward,
    V3KernelParameters p,GpuRigidPose pose,GpuQuerySystem* output,cudaStream_t stream,
    std::uint64_t precision_owner=0,std::uint64_t precision_epoch=0) {
  SharedDirectPrecisionWorkspace* reuse=nullptr;
  const CachedQueryPrecision *fixed_precision=nullptr,*moving_precision=nullptr;
  if(precision_owner && precision_epoch) {
    reuse=&shared_direct_precision_workspace();
    reuse->prepare(fixed,moving_pose,fixed_count,moving_count,p.bandwidth_squared,
                   precision_owner,precision_epoch,forward,stream);
    fixed_precision=reuse->fixed;moving_precision=reuse->moving;
  } else {
  static thread_local QueryPrecisionWorkspace workspaces[2];
  auto& workspace=workspaces[forward?0:1];workspace.ensure(std::max(fixed_count,moving_count),stream);
  prepare_query_precisions<<<(fixed_count+127)/128,128,0,stream>>>(fixed,fixed_count,p.bandwidth_squared,workspace.fixed);
  prepare_query_precisions<<<(moving_count+127)/128,128,0,stream>>>(moving_pose,moving_count,p.bandwidth_squared,workspace.moving);
  check(cudaGetLastError(),"query precision preparation");
    fixed_precision=workspace.fixed;moving_precision=workspace.moving;
  }
  if(p.ablation_flags&~7u)throw std::invalid_argument("Unknown additive intervention flags");
  if(p.direct_steps!=0 && p.direct_steps!=1 && p.direct_steps!=8)throw std::invalid_argument("Only independent, one-update validation and eight-update internal energies are enabled");
  if(p.direct_steps>0)p.direct_tolerance=0.;
  const bool standard=!p.ablation_flags && p.direct_steps==8 && p.temperature==1. && p.direct_temperature==1.
    && p.direct_damping==.9 && p.direct_initialization==1 && p.direct_tolerance==0.;
  if(standard) {
    #define STANDARD_LAUNCH(W) refined_query_kernel<W,8,true><<<(count*W+127)/128,128,0,stream>>>(fixed,moving_pose,fixed_count,moving_count,indices,distances,count,forward,p,pose,output,fixed_precision,moving_precision)
    if(p.neighbors<=4){STANDARD_LAUNCH(4);}else if(p.neighbors<=16){STANDARD_LAUNCH(16);}else{STANDARD_LAUNCH(32);}
    #undef STANDARD_LAUNCH
    if(reuse)reuse->record_use(forward,stream);
    return;
  }
  const bool quarter_temperature=!p.ablation_flags && p.direct_steps==8 && p.temperature==.75 && p.direct_temperature==1.
    && p.direct_damping==.9 && p.direct_initialization==1 && p.direct_tolerance==0.;
  if(quarter_temperature) {
    #define QUARTER_LAUNCH(W) refined_query_kernel<W,8,true,false,3><<<(count*W+127)/128,128,0,stream>>>(fixed,moving_pose,fixed_count,moving_count,indices,distances,count,forward,p,pose,output,fixed_precision,moving_precision)
    if(p.neighbors<=4){QUARTER_LAUNCH(4);}else if(p.neighbors<=16){QUARTER_LAUNCH(16);}else{QUARTER_LAUNCH(32);}
    #undef QUARTER_LAUNCH
    if(reuse)reuse->record_use(forward,stream);
    return;
  }
  #define REFINE_LAUNCH(W,S) refined_query_kernel<W,S,false,true><<<(count*W+127)/128,128,0,stream>>>(fixed,moving_pose,fixed_count,moving_count,indices,distances,count,forward,p,pose,output,fixed_precision,moving_precision)
  #define REFINE_STEPS(W) if(p.direct_steps==0){REFINE_LAUNCH(W,0);}else if(p.direct_steps==1){REFINE_LAUNCH(W,1);}else{REFINE_LAUNCH(W,8);}
  if(p.neighbors<=4){REFINE_STEPS(4)}else if(p.neighbors<=16){REFINE_STEPS(16)}else{REFINE_STEPS(32)}
  #undef REFINE_STEPS
  #undef REFINE_LAUNCH
  if(reuse)reuse->record_use(forward,stream);
}
