// Usage: node_call_val <psm text up to the end of bvh_node_test, e.g. lines 1..N of psm_spirv_tool --flags 0x312f00 output of a ray kernel>. Needs a GPU (b1 under GPU_LOCK).
// nctest: bvh_node_test of a psm text, inlined vs noinline, random rays/nodes, bitwise comparison (psmcs)
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <random>
#include <set>
#include <vector>
static std::string Read(const char* p){ std::ifstream f(p); std::stringstream s; s<<f.rdbuf(); return s.str(); }
static void Rep(std::string& s, const std::string& a, const std::string& b){ auto at=s.find(a); if(at!=std::string::npos) s.replace(at,a.size(),b); else { fprintf(stderr,"missing: %s\n",a.c_str()); exit(2);} }
int main(int argc,char**argv){
  std::string base = Read(argv[1]); // text lines 1..end of bvh_node_test
  const uint32_t N = 1u<<20, Pages = 64; // 64 pages x 256 nodes
  id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q=[dev newCommandQueue];
  std::mt19937 rng(7); std::uniform_real_distribution<float> U(-8,8), P(-5,5), T(0,10);
  uint32_t nodeWords = Pages*16384/4; std::vector<uint32_t> mem(nodeWords);
  for(auto&w:mem){ float f=U(rng); if((rng()&63)==0) f = (rng()&1)? INFINITY : 0.f; memcpy(&w,&f,4);}  
  // some node blocks are integer-ish headers: leave as random floats
  id<MTLBuffer> memb=[dev newBufferWithBytes:mem.data() length:nodeWords*4 options:MTLResourceStorageModeShared];
  std::vector<uint64_t> pt(Pages); for(uint32_t i=0;i<Pages;i++) pt[i]=memb.gpuAddress+uint64_t(i)*16384;
  id<MTLBuffer> ptb=[dev newBufferWithBytes:pt.data() length:Pages*8 options:MTLResourceStorageModeShared];
  id<MTLBuffer> fault=[dev newBufferWithLength:(1<<20) options:MTLResourceStorageModeShared];
  std::vector<float> in(N*12); std::vector<uint32_t> idx(N*2);
  for(uint32_t i=0;i<N;i++){ for(int k=0;k<3;k++) in[i*12+k]=P(rng); for(int k=3;k<6;k++){ float d=U(rng)*0.4f; if((rng()&15)==0) d=0; in[i*12+k]= d==0? INFINITY : 1.0f/d;} in[i*12+6]=T(rng)*0.1f; in[i*12+7]=T(rng); for(int k=8;k<12;k++) in[i*12+k]=U(rng);
    uint32_t node=rng()%(Pages*256), type=rng()&3; idx[i*2]=node*8+type; idx[i*2+1]=0; }
  id<MTLBuffer> inb=[dev newBufferWithBytes:in.data() length:in.size()*4 options:MTLResourceStorageModeShared];
  id<MTLBuffer> idb=[dev newBufferWithBytes:idx.data() length:idx.size()*4 options:MTLResourceStorageModeShared];
  const char* kern = R"(
kernel void tk(device uint4* out [[buffer(0)]], device const float* in [[buffer(1)]], device const uint* idx [[buffer(2)]], constant _48& pt [[buffer(3)]], device _15& fault [[buffer(4)]], uint t [[thread_position_in_grid]]) {
  device const float* r = in + t*12;
  out[t] = bvh_node_test(0u, 0u, 0xffffffffu, 1023u, idx[t*2], idx[t*2+1], r[0], r[1], r[2], r[3], r[4], r[5], r[6], r[7], r[8], r[9], pt, fault);
})";
  struct V{ const char* name; bool noinline; int math; }; // math 0 safe 1 relaxed 2 fast
  V vs[] = {{"inline relaxed",false,1},{"noinline relaxed",true,1},{"inline safe",false,0},{"noinline safe",true,0},{"inline fast",false,2},{"noinline fast",true,2}};
  std::vector<std::vector<uint32_t>> outs;
  for(auto& v: vs){
    std::string src = base;
    if(v.noinline) Rep(src,"static inline __attribute__((always_inline))\nuint4 bvh_node_test(","static __attribute__((noinline))\nuint4 bvh_node_test(");
    src += kern;
    MTLCompileOptions* o=[MTLCompileOptions new]; o.mathMode = v.math==0?MTLMathModeSafe:v.math==1?MTLMathModeRelaxed:MTLMathModeFast;
    NSError* e=nil; id<MTLLibrary> lib=[dev newLibraryWithSource:[NSString stringWithUTF8String:src.c_str()] options:o error:&e];
    if(!lib){ fprintf(stderr,"%s: %s\n",v.name,e.localizedDescription.UTF8String); return 3; }
    id<MTLComputePipelineState> ps=[dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"tk"] error:&e];
    if(!ps){ fprintf(stderr,"pso %s\n",e.localizedDescription.UTF8String); return 4; }
    id<MTLBuffer> ob=[dev newBufferWithLength:N*16 options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb=[q commandBuffer]; id<MTLComputeCommandEncoder> c=[cb computeCommandEncoder];
    [c setComputePipelineState:ps]; [c setBuffer:ob offset:0 atIndex:0]; [c setBuffer:inb offset:0 atIndex:1]; [c setBuffer:idb offset:0 atIndex:2]; [c setBuffer:ptb offset:0 atIndex:3]; [c setBuffer:fault offset:0 atIndex:4];
    [c useResource:memb usage:MTLResourceUsageRead];
    [c dispatchThreads:MTLSizeMake(N,1,1) threadsPerThreadgroup:MTLSizeMake(64,1,1)]; [c endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if(cb.error){ fprintf(stderr,"gpu %s\n",cb.error.localizedDescription.UTF8String); return 5; }
    std::vector<uint32_t> r(N*4); memcpy(r.data(),ob.contents,N*16); outs.push_back(r);
  }
  uint32_t live=0; for(uint32_t i=0;i<N;i++) if(outs[0][i*4]!=0xffffffffu) live++;
  { std::set<uint32_t> d0,d1; uint32_t big=0; for(uint32_t i=0;i<N;i++){ d0.insert(outs[0][i*4]); d1.insert(outs[0][i*4+1]); big+= outs[0][i*4+2]!=0 && outs[0][i*4+2]!=0xffffffffu; } printf("distinct w0 %zu w1 %zu, w2 real %u; sample %08x %08x %08x %08x\n",d0.size(),d1.size(),big,outs[0][400],outs[0][401],outs[0][402],outs[0][403]); }
  printf("threads %u, not-miss results %u\n",N,live);
  for(size_t a=0;a<6;a++) for(size_t b=a+1;b<6;b++){ uint32_t d=0,dn=0; for(uint32_t i=0;i<N;i++){ bool df=false; for(int k=0;k<4;k++) if(outs[a][i*4+k]!=outs[b][i*4+k]) df=true; d+=df; }
    printf("%-18s vs %-18s: %u threads differ\n",vs[a].name,vs[b].name,d); }
  return 0; }
