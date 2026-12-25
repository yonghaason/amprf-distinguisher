// Lee-Brickell ISD (p<=2) for a low-weight codeword of the DEPLOYED code
// B = [ I_128 | mB ] used by secure-join's AltModPrf.
// Bit index j of a 128-bit half = bit (j%8) of byte (j/8), LSB first,
// matching the hex dump and the python checker.
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <vector>
#include <algorithm>
#include <array>
#include <cstdlib>
using u64 = uint64_t;

static const int K = 128, R = 128, N = 256;

struct Row { u64 l[2]; u64 r[2]; };   // left (info side, 128b), right (redundant, 128b)

static inline int pc(u64 a, u64 b) { return __builtin_popcountll(a) + __builtin_popcountll(b); }

int main(int argc, char** argv) {
    long long iters = (argc > 1) ? atoll(argv[1]) : 3000000;
    unsigned seed   = (argc > 2) ? (unsigned)atoi(argv[2]) : 1;

    // --- load mB (128 rows x 128 bits) ---
    std::vector<std::array<u64,2>> mB(128);
    { FILE* f = fopen("mB_rows.hex","r"); char buf[64];
      for (int i=0;i<128;i++){ if(fscanf(f,"%40s",buf)!=1){fprintf(stderr,"read fail\n");return 1;}
        unsigned char by[16];
        for(int k2=0;k2<16;k2++){ unsigned v; sscanf(buf+2*k2,"%2x",&v); by[k2]=(unsigned char)v; }
        u64 lo=0, hi=0; memcpy(&lo,by,8); memcpy(&hi,by+8,8);
        mB[i][0]=lo; mB[i][1]=hi; }
      fclose(f); }

    // generator rows: row i = e_i | mB[i]
    std::vector<Row> G0(K);
    for (int i=0;i<K;i++){ G0[i].l[0]=G0[i].l[1]=0;
        if(i<64) G0[i].l[0]=1ULL<<i; else G0[i].l[1]=1ULL<<(i-64);
        G0[i].r[0]=mB[i][0]; G0[i].r[1]=mB[i][1]; }

    std::mt19937_64 rng(seed);
    int bestW = 1<<30; Row bestRow{}; long long bestIter=-1;
    std::vector<int> perm(N);
    std::vector<Row> G(K);

    auto getbit=[&](const Row& x,int j)->int{
        const u64* p = (j<128)? x.l : x.r; int t=(j<128)?j:j-128;
        return (int)((p[t/64]>>(t%64))&1ULL); };

    for (long long it=0; it<iters; ++it) {
        // random information set: permute column indices
        for(int i=0;i<N;i++) perm[i]=i;
        for(int i=N-1;i>0;--i){ int j=(int)(rng()%(u64)(i+1)); std::swap(perm[i],perm[j]); }
        G = G0;
        // gaussian elimination on the first K permuted columns
        int rank=0; std::vector<int> pivcol;
        for (int c=0;c<N && rank<K;++c){
            int col=perm[c]; int piv=-1;
            for(int i=rank;i<K;i++) if(getbit(G[i],col)){piv=i;break;}
            if(piv<0) continue;
            std::swap(G[rank],G[piv]);
            for(int i=0;i<K;i++) if(i!=rank && getbit(G[i],col)){
                G[i].l[0]^=G[rank].l[0]; G[i].l[1]^=G[rank].l[1];
                G[i].r[0]^=G[rank].r[0]; G[i].r[1]^=G[rank].r[1]; }
            pivcol.push_back(col); ++rank;
        }
        if(rank<K) continue;
        // after elimination each row is weight-1 on the info set; the rest of its
        // weight lives on the N-K non-pivot columns.
        std::vector<char> isPiv(N,0); for(int c:pivcol) isPiv[c]=1;
        std::vector<int> free_; free_.reserve(N-K);
        for(int c=0;c<N;c++) if(!isPiv[c]) free_.push_back(c);
        // pack each row's free-column part into 2 words
        static u64 fr[K][2];
        for(int i=0;i<K;i++){ fr[i][0]=fr[i][1]=0;
            for(size_t t=0;t<free_.size();++t) if(getbit(G[i],free_[t])) fr[i][t/64]|=1ULL<<(t%64); }
        // p = 1
        for(int i=0;i<K;i++){ int w=1+pc(fr[i][0],fr[i][1]);
            if(w<bestW){ bestW=w; bestRow=G[i]; bestIter=it; } }
        // p = 2
        for(int i=0;i<K;i++) for(int j=i+1;j<K;j++){
            int w=2+pc(fr[i][0]^fr[j][0], fr[i][1]^fr[j][1]);
            if(w<bestW){ bestW=w; bestRow=G[i];
                bestRow.l[0]^=G[j].l[0]; bestRow.l[1]^=G[j].l[1];
                bestRow.r[0]^=G[j].r[0]; bestRow.r[1]^=G[j].r[1]; bestIter=it; } }
        if((it&0xFFFFF)==0) fprintf(stderr,"[%lld] best=%d\n", it, bestW);
    }
    printf("best_weight %d found_at_iter %lld iters %lld\n", bestW, bestIter, iters);
    FILE* o=fopen("isd_best.hex","w");
    unsigned char by[32]; memcpy(by,bestRow.l,8); memcpy(by+8,bestRow.l+1,8);
    memcpy(by+16,bestRow.r,8); memcpy(by+24,bestRow.r+1,8);
    for(int i=0;i<32;i++) fprintf(o,"%02x",by[i]); fprintf(o,"\n"); fclose(o);
    return 0;
}
