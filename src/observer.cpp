// Minimal perspective rasterizer for the MuJoCo visual geometry in observer.py.
#include <algorithm>
#include <cmath>
#include <vector>

namespace {
struct Vec {
    float x, y, z;
    Vec operator+(Vec a) const { return {x+a.x, y+a.y, z+a.z}; }
    Vec operator-(Vec a) const { return {x-a.x, y-a.y, z-a.z}; }
    Vec operator*(float a) const { return {x*a, y*a, z*a}; }
};
inline Vec load(const float* p){ return {p[0],p[1],p[2]}; }
inline float dot(Vec a,Vec b){ return a.x*b.x+a.y*b.y+a.z*b.z; }
inline Vec norm(Vec a){ return a*(1.f/std::sqrt(std::max(1e-15f,dot(a,a)))); }
inline Vec rotate(const float* p,Vec v){
    return {dot(load(p),v),dot(load(p+3),v),dot(load(p+6),v)};
}
inline float sat(float x){ return std::clamp(x,0.f,1.f); }
inline float sq(float x){ return x*x; }
// World-space ink on the top face of the table. The z-buffer has already
// selected the closest surface, so the mark cannot cover a cube or the hand.
inline bool onTarget(Vec pt,const float* marker){
    const float inner=marker[2], outer=marker[3];
    if(inner<=0) return false;
    const float dx=std::abs(pt.x-marker[0]), dy=std::abs(pt.y-marker[1]);
    const float major=std::max(dx,dy);
    if(major>std::max(inner,outer)+.009f) return false;
    const float distance=std::sqrt(sq(dx)+sq(dy));
    if(std::abs(distance-inner)<=.0018f) return true;
    if(outer<=0) return false;
    return std::abs(distance-outer)<=.0021f ||
           (std::min(dx,dy)<=.002f && std::abs(major-outer)<=.008f);
}
struct Vertex {float x,y,q; Vec normal;};
struct Pixel {float q; int mat; Vec normal;};
void draw(int w,int h,Pixel* buf,int mat,Vertex a,Vertex b,Vertex c) {
    if (a.q<=0 || b.q<=0 || c.q<=0) return;
    const float ux=b.x-a.x,uy=b.y-a.y,vx=c.x-a.x,vy=c.y-a.y;
    const float det=ux*vy-uy*vx;
    if (std::abs(det)<1e-6f) return;
    int x0=std::max(0,int(std::ceil(std::min({a.x,b.x,c.x}))));
    int x1=std::min(w-1,int(std::floor(std::max({a.x,b.x,c.x}))));
    int y0=std::max(0,int(std::ceil(std::min({a.y,b.y,c.y}))));
    int y1=std::min(h-1,int(std::floor(std::max({a.y,b.y,c.y}))));
    if(x0>x1 || y0>y1) return;
    const float inv=1/det;
    for(int y=y0;y<=y1;++y) {
        for(int x=x0;x<=x1;++x) {
            float u=((x-a.x)*vy-(y-a.y)*vx)*inv;
            float v=((y-a.y)*ux-(x-a.x)*uy)*inv;
            float t=1-u-v;
            if(std::min({u,v,t}) < -.00001f) continue;
            float q=t*a.q+u*b.q+v*c.q;
            auto& pixel=buf[w*y+x];
            if(q>pixel.q) pixel={q,mat,a.normal*t+b.normal*u+c.normal*v};
        }
    }
}
} // namespace

extern "C" void render_frame(int w,int h,unsigned char* rgb,const float* cam,int count,
                             const int* spans,const float* verts,const int* faces,
                             const float* materials,const float* poses,const float* marker) {
    Vec view=norm(load(cam+3)), right=norm({-view.y,view.x,0});
    Vec down{view.z*right.y,-view.z*right.x,-std::hypot(view.x,view.y)};
    Vec eye=load(cam)+view*cam[6];
    float focal=h*cam[6]/cam[7];
    std::vector<Pixel> pixels(w*h);
    std::vector<Vertex> projected;
    std::vector<Vec> cubes;
    for(int i=0;i<count;i++){
        const int* s=spans+5*i;
        const float* pose=poses+12*s[0];
        if(materials[4*i+3]==2) cubes.push_back(load(pose));
        projected.resize(s[2]);
        for(int j=0;j<s[2];++j){
            auto p=verts+6*(s[1]+j);
            Vec r=rotate(pose+3,load(p))+load(pose)-eye;
            float q=-1/dot(r,view);
            projected[j]={w*.5f+focal*q*dot(r,right),h*.5f+focal*q*dot(r,down),
                          q,rotate(pose+3,load(p+3))*q};
        }
        for(int j=0;j<s[4];j++){
            auto f=faces+3*(s[3]+j);
            draw(w,h,pixels.data(),i,projected[f[0]],projected[f[1]],projected[f[2]]);
        }
    }
    const Vec key=norm({-.2f,-.65f,1}), half=norm(key+view);
    const Vec rim=norm({.2f,.7f,.6f});
    for(int y=0;y<h;y++)for(int x=0;x<w;x++){
        int i=y*w+x;
        Pixel p=pixels[i];
        Vec c;
        if(!p.q){
            float bg=214.f+24.f*y/h-10.f*sq(2.f*x/w-1);
            c={bg,bg+5,bg+10};
        }else{
            const float* mat=materials+4*p.mat;
            Vec n=norm(p.normal);
            float k=sat(dot(n,key)),s=sat(dot(n,half)),r=sat(dot(n,rim));
            float diffuse=.51f+.37f*k+.19f*n.z+.09f*sq(r);
            float spec=34*sq(sq(sq(sq(s))))+16*sq(sq(r))+14*sq(1-sat(dot(n,view)));
            c=load(mat)*diffuse+Vec{spec,spec+1,spec+2};
            if(mat[3]==1 && n.z>.9f){
                Vec pt=eye+(right*((x-w*.5f)/focal)+down*((y-h*.5f)/focal)-view)*(1/p.q);
                if(onTarget(pt,marker)) c=load(marker+4)*diffuse;
                float shade=1-.1f*sq(pt.x)-.18f*sq(pt.y);
                for(Vec b:cubes){
                    float hgt=std::max(.02f,b.z-pt.z);
                    float dx=pt.x-b.x-.23f*hgt,dy=pt.y-b.y-.43f*hgt;
                    float dist=(sq(dx)+sq(dy))/sq(.023f+.28f*hgt);
                    shade-=.34f/(1+sq(dist))/(1+sq(hgt/.07f));
                }
                c=c*shade;
            }
        }
        rgb[3*i]=std::clamp(c.x,0.f,255.f);
        rgb[3*i+1]=std::clamp(c.y,0.f,255.f);
        rgb[3*i+2]=std::clamp(c.z,0.f,255.f);
    }
}
