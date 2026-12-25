// Extracts the deployed ternary matrix A (MidSize x KeySize = 256 x 512) that
// AltModPrf::mACode applies, and the binary expansion matrix Ghat (512 x 128)
// that AltModPrf::mGCode implements, by encoding unit vectors through the
// real secure-join code objects.
#include "secure-join/Defines.h"
#include "F3LinearCode.h"
#include "F2LinearCode.h"
#include <cstdio>
#include <vector>
using namespace osuCrypto;

int main() {
    // ---- verbatim makeAltModWPrfACode(): init(KeySize=512, MidSize=256) ----
    secJoin::F3AccPermCode acode;
    acode.init(512, 256);
    printf("acode: k=%llu n=%llu perms=%zu\n",
           (unsigned long long)acode.mK, (unsigned long long)acode.mN, acode.mPerms.size());

    FILE* fa = fopen("A_ternary.txt", "w");     // 512 lines; line j = A * e_j  (256 trits)
    for (u64 j = 0; j < 512; ++j) {
        std::vector<u8> in(512, 0), out(256, 0);
        in[j] = 1;
        acode.encode<u8>(in, out);
        for (u64 i = 0; i < 256; ++i) fputc('0' + (out[i] % 3), fa);
        fputc('\n', fa);
    }
    fclose(fa);

    // ---- verbatim makeAltModWPrfGCode() ----
    constexpr u64 W = (512 - 128) / 128;        // 3
    std::array<secJoin::F2LinearCode, W> gcode;
    {
        oc::Matrix<u8> g(128, sizeof(block));
        PRNG prng(block(45245327478243784, 28874799389237822));
        for (u64 i = 0; i < W; ++i) { prng.get(g.data(), g.size()); gcode[i].init(g); }
    }
    // Ghat = [ I ; G0 ; G1 ; G2 ] as a 512 x 128 binary matrix:
    // column j is (e_j, G0 e_j, G1 e_j, G2 e_j)
    FILE* fg = fopen("Ghat_cols.hex", "w");     // 128 lines, each 512 bits = 64 bytes hex
    for (u64 j = 0; j < 128; ++j) {
        block e = ZeroBlock; ((u8*)&e)[j/8] |= (u8)(1u << (j%8));
        block outs[4]; outs[0] = e;
        for (u64 i = 0; i < W; ++i) { block o = ZeroBlock; gcode[i].encode(e, o); outs[i+1] = o; }
        const u8* p = (const u8*)outs;
        for (int b = 0; b < 64; ++b) fprintf(fg, "%02x", p[b]);
        fputc('\n', fg);
    }
    fclose(fg);
    printf("wrote A_ternary.txt (512x256) and Ghat_cols.hex (128 cols x 512 bits)\n");
    return 0;
}
