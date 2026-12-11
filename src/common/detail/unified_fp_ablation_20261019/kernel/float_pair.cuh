#pragma once

// Experimental compensated binary32 arithmetic. The represented value is hi+lo.
// Inputs must remain within the finite binary32 exponent range. This is not
// IEEE binary64 and must pass both numerical and registration validation.
using ::isfinite;
using ::fminf;using ::fmaxf;using ::expf;using ::logf;using ::sqrtf;using ::powf;

struct FloatPair {
  float hi,lo;
  __device__ FloatPair() = default;
  __device__ FloatPair(float value) : hi(value),lo(0.f) {}
  __device__ FloatPair(int value) : FloatPair(double(value)) {}
  __device__ FloatPair(unsigned value) : FloatPair(double(value)) {}
  __device__ FloatPair(double value) {
    hi=static_cast<float>(value);
    lo=isfinite(hi)?static_cast<float>(value-static_cast<double>(hi)):0.f;
  }
  __device__ explicit operator double() const {return double(hi)+double(lo);}
  __device__ static FloatPair parts(float hi,float lo) {
    FloatPair result;result.hi=hi;result.lo=lo;return result;
  }
};

__device__ __forceinline__ FloatPair pair_normalize(float a,float b) {
  const float hi=__fadd_rn(a,b);
  return FloatPair::parts(hi,__fsub_rn(b,__fsub_rn(hi,a)));
}
__device__ __forceinline__ FloatPair operator+(FloatPair a,FloatPair b) {
  const float s=__fadd_rn(a.hi,b.hi),v=__fsub_rn(s,a.hi);
  float e=__fadd_rn(__fsub_rn(a.hi,__fsub_rn(s,v)),__fsub_rn(b.hi,v));
  e=__fadd_rn(e,__fadd_rn(a.lo,b.lo));
  return pair_normalize(s,e);
}
__device__ __forceinline__ FloatPair operator-(FloatPair a) {return FloatPair::parts(-a.hi,-a.lo);}
__device__ __forceinline__ FloatPair operator-(FloatPair a,FloatPair b) {return a+(-b);}
__device__ __forceinline__ FloatPair operator*(FloatPair a,FloatPair b) {
  const float p=__fmul_rn(a.hi,b.hi);
  float e=__fmaf_rn(a.hi,b.hi,-p);
  e=__fmaf_rn(a.hi,b.lo,e);e=__fmaf_rn(a.lo,b.hi,e);e=__fmaf_rn(a.lo,b.lo,e);
  return pair_normalize(p,e);
}
__device__ __forceinline__ FloatPair operator/(FloatPair a,FloatPair b) {
  const float q1=__fdiv_rn(a.hi,b.hi);
  const FloatPair remainder=a-b*FloatPair(q1);
  const float q2=__fdiv_rn(__fadd_rn(remainder.hi,remainder.lo),b.hi);
  return pair_normalize(q1,q2);
}
__device__ __forceinline__ FloatPair& operator+=(FloatPair& a,FloatPair b) {a=a+b;return a;}
__device__ __forceinline__ FloatPair& operator-=(FloatPair& a,FloatPair b) {a=a-b;return a;}
__device__ __forceinline__ FloatPair& operator*=(FloatPair& a,FloatPair b) {a=a*b;return a;}
__device__ __forceinline__ FloatPair& operator/=(FloatPair& a,FloatPair b) {a=a/b;return a;}
__device__ __forceinline__ bool operator<(FloatPair a,FloatPair b) {return a.hi<b.hi || (a.hi==b.hi && a.lo<b.lo);}
__device__ __forceinline__ bool operator<=(FloatPair a,FloatPair b) {return a.hi<b.hi || (a.hi==b.hi && a.lo<=b.lo);}
__device__ __forceinline__ bool operator>(FloatPair a,FloatPair b) {return b<a;}
__device__ __forceinline__ bool operator>=(FloatPair a,FloatPair b) {return b<=a;}
__device__ __forceinline__ bool operator==(FloatPair a,FloatPair b) {return a.hi==b.hi && a.lo==b.lo;}
__device__ __forceinline__ bool operator!=(FloatPair a,FloatPair b) {return !(a==b);}
__device__ __forceinline__ bool isfinite(FloatPair a) {return isfinite(a.hi)&&isfinite(a.lo);}
__device__ __forceinline__ FloatPair fminf(FloatPair a,FloatPair b) {return a<b?a:b;}
__device__ __forceinline__ FloatPair fmaxf(FloatPair a,FloatPair b) {return a>b?a:b;}
__device__ __forceinline__ FloatPair expf(FloatPair a) {return FloatPair(exp(double(a)));}
__device__ __forceinline__ FloatPair logf(FloatPair a) {return FloatPair(log(double(a)));}
__device__ __forceinline__ FloatPair sqrtf(FloatPair a) {return FloatPair(sqrt(double(a)));}
__device__ __forceinline__ FloatPair powf(FloatPair a,FloatPair b) {return FloatPair(pow(double(a),double(b)));}
__device__ __forceinline__ FloatPair pair_xor_shuffle(unsigned mask,FloatPair value,int offset,int width) {
  return FloatPair::parts(__shfl_xor_sync(mask,value.hi,offset,width),__shfl_xor_sync(mask,value.lo,offset,width));
}
