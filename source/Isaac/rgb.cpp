#include <algorithm>
#include <cstdint>
extern "C" void response(const uint8_t* src,uint8_t* out,const uint8_t* curve,int h,int w,int channels,const float* xy) {
    #pragma omp parallel for schedule(static) num_threads(6)
    for (int i=0;i<h*w;i++) {
        if (!xy) {
            for(int c=0;c<3;c++) out[3*i+c]=curve[3*src[channels*i+c]+c];
            continue;
        }
        float x=xy[2*i],y=xy[2*i+1];
        int x0=int(x),y0=int(y),x1=std::min(w-1,x0+1),y1=std::min(h-1,y0+1);
        float a=x-x0,b=y-y0;
        for(int c=0;c<3;c++) {
            float top=(1-a)*src[channels*(y0*w+x0)+c]+a*src[channels*(y0*w+x1)+c];
            float low=(1-a)*src[channels*(y1*w+x0)+c]+a*src[channels*(y1*w+x1)+c];
            int value=std::clamp(int((1-b)*top+b*low+.5f),0,255);
            out[3*i+c]=curve[3*value+c];
        }
    }
}
