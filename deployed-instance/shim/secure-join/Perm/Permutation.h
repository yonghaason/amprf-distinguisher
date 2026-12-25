#pragma once
// Minimal stand-in: only the Perm members F3AccPermCode uses.
// randomize() is transcribed verbatim from secure-join/Perm/Permutation.h.
#include "secure-join/Defines.h"
#include <vector>
namespace secJoin
{
    class Perm
    {
    public:
        std::vector<oc::u32> mPi;
        Perm() = default;
        Perm(const Perm&) = default;
        Perm(Perm&&) noexcept = default;
        Perm& operator=(const Perm&) = default;
        Perm& operator=(Perm&&) noexcept = default;
        Perm(oc::u64 n, oc::PRNG& prng) { randomize(n, prng); }
        void randomize(oc::u64 n, oc::PRNG& prng)
        {
            mPi.resize(n);
            for (oc::u64 i = 0; i < size(); i++) mPi[i] = i;
            for (oc::u64 i = 0; i < size(); i++)
            {
                auto idx = (prng.get<oc::u32>() % (size() - i)) + i;
                std::swap(mPi[i], mPi[idx]);
            }
        }
        oc::u64 size() const { return mPi.size(); }
        oc::u32 operator[](oc::u64 i) const { return mPi[i]; }
        oc::u32& operator[](oc::u64 i) { return mPi[i]; }
    };
}
