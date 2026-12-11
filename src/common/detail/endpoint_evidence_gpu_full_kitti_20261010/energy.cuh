#pragma once
#include <cmath>
namespace endpoint_evidence_gpu {
struct Value { double energy, force[3], torque[3]; };
__device__ inline void mv(const double* A,const double* x,double* y) {
  for(int i=0;i<3;++i) y[i]=A[3*i]*x[0]+A[3*i+1]*x[1]+A[3*i+2]*x[2];
}
__device__ inline double dot(const double* x,const double* y) {
  return x[0]*y[0]+x[1]*y[1]+x[2]*y[2];
}
__device__ inline void cross(const double* x,const double* y,double* z) {
  z[0]=x[1]*y[2]-x[2]*y[1];
  z[1]=x[2]*y[0]-x[0]*y[2];
  z[2]=x[0]*y[1]-x[1]*y[0];
}
__device__ inline void mm(const double* A,const double* B,double* C) {
  for(int i=0;i<3;++i) for(int j=0;j<3;++j)
    C[3*i+j]=A[3*i]*B[j]+A[3*i+1]*B[3+j]+A[3*i+2]*B[6+j];
}
__device__ inline Value evaluate(const double* C,const double* D,const double* P,
                                 const double* r,double b2,int mode) {
  Value result{};
  double p[3],u[3],v[3],base[3];
  mv(P,r,p);mv(C,p,u);mv(D,p,v);cross(p,v,base);
  result.energy=.5*dot(r,p);
  for(int i=0;i<3;++i) { result.force[i]=p[i];result.torque[i]=mode==0?0.:base[i]; }
  if(mode<2) return result;
  double ti=0.,tj=0.;
  for(int i=0;i<3;++i) for(int j=0;j<3;++j) {
    ti+=P[3*i+j]*C[3*j+i];tj+=P[3*i+j]*D[3*j+i];
  }
  const double sum=ti+tj, alpha=ti/sum, beta=tj/sum;
  const double ei=dot(p,u)/(2*alpha),ej=dot(p,v)/(2*beta);
  const double li=log(alpha)-ei,lj=log(beta)-ej,maximum=fmax(li,lj);
  const double ai=exp(li-maximum),aj=exp(lj-maximum),partition=ai+aj;
  const double wi=ai/(partition*alpha),wj=aj/(partition*beta);
  result.energy=-maximum-log(partition)+.5*b2*dot(p,p);
  double combined[3];
  for(int i=0;i<3;++i) combined[i]=wi*u[i]+wj*v[i]+b2*p[i];
  mv(P,combined,result.force);
  if(mode==3) {
    for(int i=0;i<3;++i) result.torque[i]=0.;
    return result;
  }
  double Df[3],a[3],b[3];
  mv(D,result.force,Df);cross(result.force,v,a);cross(p,Df,b);
  double Q[9],PQ[9],G[9],DG[9],GD[9];
  for(int i=0;i<9;++i) Q[i]=C[i];
  for(int i=0;i<3;++i) Q[4*i]+=alpha*b2;
  mm(P,Q,PQ);mm(PQ,P,G);
  for(int i=0;i<9;++i) G[i]/=sum;
  mm(D,G,DG);mm(G,D,GD);
  const double share[3]={2*(DG[7]-GD[7]),2*(DG[2]-GD[2]),2*(DG[3]-GD[3])};
  const double response=-wi*(1+ei)+wj*(1+ej);
  for(int i=0;i<3;++i) result.torque[i]=a[i]+b[i]-wj*base[i]+response*share[i];
  return result;
}
}
