// Geometric masks for paired scoring only. Independent of evaluated renderers.
#include <cstdint>
#include <cmath>
#include <algorithm>
struct Point {
    double x,y,z;
    Point lerp(Point b,double d) const {
        return {x+d*(b.x-x),y+d*(b.y-y),z+d*(b.z-z)};
    }
};
static void draw(int w, int h, Point a, Point b, Point c, int tag, uint16_t *m, float *invz) {
    double x1=b.x-a.x,y1=b.y-a.y,x2=c.x-a.x,y2=c.y-a.y;
    double det=x1*y2-x2*y1;
    if (std::abs(det)<1e-10)return;
    const int left=std::max(0,(int)std::ceil(std::min({a.x,b.x,c.x})));
    const int right=std::min(w-1,(int)std::floor(std::max({a.x,b.x,c.x})));
    const int top=std::max(0,(int)std::ceil(std::min({a.y,b.y,c.y})));
    const int bottom=std::min(h-1,(int)std::floor(std::max({a.y,b.y,c.y})));
    if (right<left||bottom<top)return;
    x1/=det;x2/=det;y1/=det;y2/=det;
    for(int y=top;y<=bottom;++y){
        for(int x=left;x<=right;++x) {
            double u=(x-a.x)*y2-(y-a.y)*x2;
            if(u<0.)continue;
            double v=(y-a.y)*x1-(x-a.x)*y1;
            if(v<0.||u+v>1.0)continue;
            float z=a.z+u*(b.z-a.z)+v*(c.z-a.z);
            int i=y*w+x;
            if(z>invz[i]){invz[i]=z;m[i]=tag;}
        }
    }
}
extern "C" void drawMesh(int w,int h,double near,int tag,int n,const float* xyz,
                        const double* H,const double* K,uint16_t* mask,float* invz) {
    for(int i=0;i<n;i+=3,xyz+=24) {
        Point p[3],out[6];int r=0;
        for(int j=0;j<3;++j) {
            const float* v=xyz+8*j;
            auto mul=[&](int k){return v[0]*H[k]+v[1]*H[k+1]+v[2]*H[k+2]+H[k+3];};
            p[j]={mul(0),mul(4),mul(8)};
        }
        for(int j=0;j<3;++j) {
            Point a=p[j],b=p[(j+1)%3];
            if(a.z>=near)out[r++]=a;
            if((a.z>=near)!=(b.z>=near))out[r++]=a.lerp(b,(near-a.z)/(b.z-a.z));
        }
        for(int j=0;j<r;++j) {
            Point a=out[j];
            out[j]={K[0]*a.x/a.z+K[2],K[4]*a.y/a.z+K[5],1./a.z};
        }
        for(int j=1;j+1<r;++j) draw(w,h,out[0],out[j],out[j+1],tag,mask,invz);
    }
}
