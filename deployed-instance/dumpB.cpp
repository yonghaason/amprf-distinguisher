// Reproduces AltModPrf::mB and AltModPrf::mBCode verbatim from secure-join,
// then extracts the 128x128 matrix M that mBCode applies, by encoding unit
// vectors.  B = [ I_128 | M ] per AltModPrf::compressB.
#include "secure-join/Defines.h"
#include "F2LinearCode.h"
#include <libOTe/Tools/Tools.h>
#include <cstdio>
#include <array>

using namespace osuCrypto;

static void printBlockBits(FILE* f, block b) {
    const u8* p = (const u8*)&b;
    for (u64 i = 0; i < 16; ++i) fprintf(f, "%02x", p[i]);
    fprintf(f, "\n");
}

int main() {
    // ---- verbatim makeAltModWPrfB() ----
    std::array<block, 128> mB;
    osuCrypto::setBytes(mB, 0);
    PRNG prng(block(234532451234512134, 214512345123455437));
    for (u64 i = 0; i < mB.size(); ++i) mB[i] = prng.get();

    // ---- verbatim makeAltModWPrfBCode() ----
    oc::Matrix<u8> g(128, sizeof(block)), gt(128, sizeof(block));
    g.resize(128, sizeof(block));
    for (u64 i = 0; i < 128; ++i) osuCrypto::copyBytes(g[i], mB[i]);
    oc::transpose(g, gt);
    secJoin::F2LinearCode code;
    code.init(gt);

    FILE* fmb = fopen("mB_rows.hex", "w");
    for (u64 i = 0; i < 128; ++i) printBlockBits(fmb, mB[i]);
    fclose(fmb);

    // ---- M by encoding unit vectors: encode(e_j) is M applied to e_j ----
    FILE* fm = fopen("M_encode_unit.hex", "w");
    for (u64 j = 0; j < 128; ++j) {
        block e = ZeroBlock, out = ZeroBlock;
        ((u8*)&e)[j / 8] |= (u8)(1u << (j % 8));
        code.encode(e, out);
        printBlockBits(fm, out);
    }
    fclose(fm);
    printf("wrote mB_rows.hex and M_encode_unit.hex\n");
    return 0;
}
