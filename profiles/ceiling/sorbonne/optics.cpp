// Distort the rendered pinhole image, then apply a monotonic channel response,
// bounded cross-channel mixing and a low-order lens falloff. No semantic buffers.
#include <algorithm>
#include <cstdint>
#include <cmath>

extern "C" void apply_sensor(const uint8_t* src, uint8_t* out, const float* lut, int h, int w,
                            int stride, const float* xy, const float* params) {
  const float cx=params[9], cy=params[10], scale=params[11];
  #pragma omp parallel for schedule(static) num_threads(6)
  for (int j=0;j<h;++j) {
    const float dy=j-cy, height=dy*dy;
    for (int i=0;i<w;++i) {
      int n=j*w+i;
      uint8_t q[3];
      if (xy) {
        float x=xy[2*n], y=xy[2*n+1];
        int x0=int(x), y0=int(y), x1=std::min(w-1,x0+1), y1=std::min(h-1,y0+1);
        float a=x-x0,b=y-y0;
        for (int k=0;k<3;++k) {
          float top=(1-a)*src[stride*(y0*w+x0)+k]+a*src[stride*(y0*w+x1)+k];
          float low=(1-a)*src[stride*(y1*w+x0)+k]+a*src[stride*(y1*w+x1)+k];
          q[k]=std::clamp(int((1-b)*top+b*low+.5f),0,255);
        }
      } else {
        for(int k=0;k<3;++k)q[k]=src[stride*n+k];
      }
      float dx=i-cx, r2=(height+dx*dx)*scale-.33f;
      for(int k=0;k<3;++k) {
        const float u=q[k];
        float v=lut[3*q[k]+k] + params[3*k]*(q[(k+1)%3]-u)
                  + params[3*k+1]*(q[(k+2)%3]-u) + params[3*k+2]*r2*u;
        out[3*n+k]=std::clamp(int(v+.5f),0,255);
      }
    }
  }
}

