#pragma once
// Minimal stand-in for secure-join/Defines.h: supplies only the cryptoTools
// names F2LinearCode needs, so that macoro/coproto are not required.
#include "cryptoTools/Common/Defines.h"
#include "cryptoTools/Common/block.h"
#include "cryptoTools/Common/BitVector.h"
#include "cryptoTools/Common/Matrix.h"
#include "cryptoTools/Common/MatrixView.h"
#include "cryptoTools/Common/Aligned.h"
#include "cryptoTools/Crypto/PRNG.h"
namespace secJoin
{
    namespace oc = osuCrypto;
    using osuCrypto::u8;  using osuCrypto::u16; using osuCrypto::u32; using osuCrypto::u64;
    using osuCrypto::i8;  using osuCrypto::i16; using osuCrypto::i32; using osuCrypto::i64;
    using osuCrypto::block;
    using osuCrypto::span;
    using osuCrypto::PRNG;
    using osuCrypto::BitVector;
    template<typename T> using Matrix = osuCrypto::Matrix<T>;
    template<typename T> using MatrixView = osuCrypto::MatrixView<T>;
}
