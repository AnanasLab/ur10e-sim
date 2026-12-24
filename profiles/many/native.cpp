// Same MuJoCo replay as sorbonne.mj.Backend; one independent mjData per lane.
// Never calls into Python while the workers step the physics.
#include <mujoco/mujoco.h>
#include <omp.h>
#include <sched.h>
#include <unistd.h>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <fstream>
#include <algorithm>
#include <numeric>
static_assert(sizeof(mjtNum)==8);
namespace {
struct Instance {
    mjData *d;
    std::vector<double> next,diff;
};
struct Item { int body,vel; double com[3]; };
struct Sweep {
    mjModel *model=nullptr;
    int n,nth,nq=140,nv=120;
    std::vector<Instance> batch;
    std::vector<Item> item;
    ~Sweep() {
        for(auto &a:batch) if(a.d) mj_deleteData(a.d);
        if(model) mj_deleteModel(model);
    }
    void interval(int i,int frame,const double* action,double *out,int *contacts) {
        Instance &a=batch[i];
        mjData *d=a.d; auto *m=model;
        // First 20 joint positions are prescribed free bodies.
        memcpy(a.next.data(),d->qpos,sizeof(double)*m->nq);
        for(int t=0;t<16;++t) {
            const double *target=action+((size_t)frame*16+t)*nq;
            memcpy(a.next.data(),target,sizeof(double)*nq);
            mj_differentiatePos(m,a.diff.data(),m->opt.timestep,d->qpos,a.next.data());
            memcpy(d->qvel,a.diff.data(),sizeof(double)*nv);
            mj_step(m,d);
            memcpy(d->qpos,target,sizeof(double)*nq);
            memset(d->qacc_warmstart,0,sizeof(double)*nv);
        }
        memcpy(d->qvel,a.diff.data(),sizeof(double)*nv);
        mj_forward(m,d); // export the current tick as in Env.step
        const size_t k=(size_t)frame*n+i;
        contacts[k]=d->ncon;
        if(!out) return;
        double *p=out+k*32*13;
        for(const auto &it:item) {
            const double *r=d->xmat+9*it.body;
            double offset[3];
            mju_mulMatVec3(offset,r,it.com);
            mju_sub3(p,d->xpos+3*it.body,offset);
            const double *q=d->xquat+4*it.body;
            p[3]=q[1];p[4]=q[2];p[5]=q[3];p[6]=q[0];
            mju_copy3(p+7,d->qvel+it.vel);  // COM velocity, matches PhysX tensor
            mju_mulMatVec3(p+10,r,d->qvel+it.vel+3);
            p+=13;
        }
    }
};
static long available_mib() {
    std::ifstream f("/proc/meminfo");
    std::string name;
    while(f>>name) {
        if(name=="MemAvailable:"){long v; f>>v; return v/1024;}
        std::getline(f,name);
    }
    return 0;
}
}
extern "C" Sweep* create_batch(const char *file,int n,int th,int *cpus,int* ids,double *com) {
    auto *s=new Sweep;
    s->model=mj_loadModel(file,nullptr);
    auto *m=s->model;
    if(!m || m->nq!=364 || m->nv!=312 || m->opt.timestep!=1./240. || th<1 || n<th) {delete s;return nullptr;}
    s->n=n;s->nth=th;
    s->batch.resize(n);
    for(int k=0;k<32;++k) {
        Item it={ids[k*2],ids[2*k+1],{}};
        if(it.body<1 || it.body>=m->nbody || it.vel<120 || it.vel+5>=m->nv){delete s;return nullptr;}
        mju_copy3(it.com,com+3*k);
        s->item.push_back(it);
    }
    omp_set_dynamic(0);
    int err=0;
    #pragma omp parallel num_threads(th) reduction(+:err)
    {
        int worker=omp_get_thread_num();
        if(cpus[worker]>=0) {
            cpu_set_t c; CPU_ZERO(&c); CPU_SET(cpus[worker],&c);
            if(sched_setaffinity(0,sizeof(c),&c))err+=1;
        }
        if(omp_get_num_threads()!=th)err+=1;
    }
    for(int start=0;start<n && !err;start+=th) {
        if(available_mib()<10000) {delete s;return nullptr;}
        int last=std::min(start+th,n);
        #pragma omp parallel for num_threads(th) schedule(static) reduction(+:err)
        for(int i=start;i<last;++i) {
            auto &a=s->batch[i];
            a.d=mj_makeData(m);
            if(!a.d)err+=1;
            a.next.resize(m->nq);a.diff.resize(m->nv);
        }
    }
    if(err){delete s;return nullptr;}
    return s;
}
extern "C" int rewind_batch(Sweep* s,double* initial,int length) {
    if(mj_stateSize(s->model,mjSTATE_INTEGRATION)!=length)return -1;
    #pragma omp parallel for num_threads(s->nth) schedule(static)
    for(int j=0;j<s->n;++j) {
        auto *d=s->batch[j].d;
        mj_resetData(s->model,d);
        mj_setState(s->model,d,initial,mjSTATE_INTEGRATION);
        mj_forward(s->model,d);
    }
    return 0;
}
extern "C" int step_batch(Sweep* s,double* commands,double* out,int* contacts,int sync_observations) {
    int err=0;
    #pragma omp parallel num_threads(s->nth) reduction(+:err)
    {
        if(sync_observations) {
            for(int frame=0;frame<15;++frame) {
                #pragma omp for schedule(static)
                for(int i=0;i<s->n;++i)s->interval(i,frame,commands,out,contacts);
            }
        } else {
            #pragma omp for schedule(static)
            for(int i=0;i<s->n;++i)
                for(int frame=0;frame<15;++frame)s->interval(i,frame,commands,out,contacts);
        }
        #pragma omp for schedule(static)
        for(int i=0;i<s->n;++i) {
            auto *d=s->batch[i].d;
            if(std::abs(d->time-304./240.)>1.e-9)err++;
            for(int k=0;k<mjNWARNING;++k)if(d->warning[k].number)err++;
        }
    }
    return err;
}
extern "C" void close_batch(Sweep* s) {delete s;}


// One complete observation interval followed by a host mirror of all transforms.
extern "C" int frame_batch(Sweep* s,double* commands,double* out,int* contacts,int frame,double* robot,double* force) {
    int err=0;
    #pragma omp parallel for num_threads(s->nth) schedule(static) reduction(+:err)
    for(int i=0;i<s->n;++i) {
        s->interval(i,frame,commands,out,contacts);
        auto *d=s->batch[i].d;
        auto *m=s->model;
        for(int k=0;k<20;++k) {
            double *r=robot+7*(i*20+k);
            int b=m->jnt_bodyid[k];
            mju_copy3(r,d->xpos+3*b);
            const double *q=d->xquat+4*b;
            r[3]=q[1];r[4]=q[2];r[5]=q[3];r[6]=q[0];
        }
        if(force) {
            double *forces=force+i*3*32;
            mju_zero(forces,3*32);
            for(int j=0;j<d->ncon;++j) {
                const auto& c=d->contact[j];
                if(c.geom[0]<0 || c.geom[1]<0)continue;
                double f[6];mj_contactForce(m,d,j,f);
                for(int g=0;g<2;++g) {
                    int b=m->geom_bodyid[c.geom[g]];
                    for(int k=0;k<32;++k)if(s->item[k].body==b) {
                        mju_addToScl3(forces+3*k,c.frame,g?f[0]:-f[0]);
                        break;
                    }
                }
            }
        }
        if(std::abs(d->time-(80+frame*16)/240.)>1.e-9)err++;
        for(int k=0;k<mjNWARNING;++k)if(d->warning[k].number)err++;
    }
    return err;
}

