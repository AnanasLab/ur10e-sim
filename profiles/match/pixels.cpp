// Accumulate absolute/squared RGB residuals in native code before video compression.
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <cmath>
extern "C" void count_rgb(long n, const uint8_t *__restrict a, const uint8_t *__restrict ref,
                          const uint8_t *__restrict tags, int64_t *__restrict out) {
    // multiple private arrays reduce the dependency chain on long runs of equal labels
    int64_t bins[8][12][6]{};
    for (long i=0;i<n;++i) {
        const int d0=int(a[3*i])-int(ref[3*i]),d1=int(a[3*i+1])-int(ref[3*i+1]),d2=int(a[3*i+2])-int(ref[3*i+2]);
        if(tags[i]>=12) continue;
        auto *q=bins[i&7][tags[i]];
        q[0]++;q[1]+=std::abs(d0)+std::abs(d1)+std::abs(d2);
        q[2]+=d0*d0+d1*d1+d2*d2;
        q[3]+=d0;q[4]+=d1;q[5]+=d2;
    }
    for(int j=0;j<12;++j)for(int l=0;l<6;++l){
        int64_t z=0;for(int k=0;k<8;++k)z+=bins[k][j][l];
        out[j*6+l]=z;
    }
}

