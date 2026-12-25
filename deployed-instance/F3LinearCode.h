#pragma once
#include "secure-join/Defines.h"
#include "secure-join/Perm/Permutation.h"
#include "secure-join/Prf/mod3.h"

namespace secJoin
{



    // a compressing "linear code" that is comprised 
    // p iterations of accumulate and permute.
    // Loosely based on https://www.cs.yale.edu/homes/spielman/Research/tc.pdf
    // The assumption/conjecture is that this code 
    // will have high minimum distance.
    struct F3AccPermCode
    {
        // the code/output size
        u64 mN = 0;

        // the message/input size
        u64 mK = 0;

        // the permutation for each iteration.
        std::vector<Perm> mPerms;

        // construct a k -> n code with p iterations. Sample 
        // the permutations using seed.
        void init(u64 k, u64 n, u64 p = 0, block seed = oc::CCBlock)
        {
            if (k <= n)
                throw std::runtime_error("message size must be larger than the code size. " LOCATION);

            if (p == 0)
                p = std::max<u64>(7, oc::log2ceil(n));

            PRNG prng(seed);
            mPerms.resize(p);
            mN = n;
            mK = k;

            for (u64 i = 0; i < mPerms.size(); ++i)
                mPerms[i] = Perm(k, prng);
        }

        template<typename T>
        void encode(span<T> in, span<T> out) const
        {
            if (in.size() != mK)
                throw RTE_LOC;
            if (out.size() != mN)
                throw RTE_LOC;

            for (u64 i = 1; i < mK; ++i)
                in[i] = (in[i] + in[i - 1]) % 3;

            for (u64 j = 0;j < mPerms.size() - 1; ++j)
            {

                for (u64 i = 1; i < mK; ++i)
                {
                    auto pi = mPerms[j][i];
                    auto pi1 = mPerms[j][i - 1];
                    assert(pi < in.size());
                    assert(pi1 < in.size());
                    in[pi] = (in[pi] + in[pi1]) % 3;
                }
            }

            for (u64 i = 0; i < mN; ++i)
                out[i] = in[mPerms.back()[i]];
        }

        // encode n instances.
        void encode(
            oc::MatrixView<block> msb, oc::MatrixView<block> lsb,
            oc::MatrixView<block> outMsb, oc::MatrixView<block> outLsb,
            u64 batchSize = 1ull << 10) const
        { throw std::runtime_error("batched encode disabled in extraction tool"); }

        oc::Matrix<u8> getMatrix() const
        {
            oc::Matrix<u8> state(mK, mK);
            for (u64 i = 0; i < mK; ++i)
                state(i, i) = 1;

            auto addRow = [&](u64 d, u64 s)
            {
                for (u64 i = 0; i < mK; ++i)
                {
                    state(d, i) = (state(d, i) + state(s, i)) % 3;
                }
            };


            for (u64 i = 1; i < mK; ++i)
                addRow(i, i - 1);

            for (u64 j = 0;j < mPerms.size() - 1; ++j)
            {

                for (u64 i = 1; i < mK; ++i)
                {
                    auto pi = mPerms[j][i];
                    auto pi1 = mPerms[j][i - 1];
                    addRow(pi, pi1);
                }
            }

            oc::Matrix<u8> ret(mN, mK);
            for (u64 i = 0; i < mN; ++i)
            {
                for (u64 j = 0; j < mK; ++j)
                    ret(i, j) = state(mPerms.back()[i], j);
            }

            return ret;
        }
    };

    inline std::ostream& operator<<(std::ostream& o, F3AccPermCode& c)
    {
        auto m = c.getMatrix();
        for (u64 i = 0; i < m.rows(); ++i)
        {
            for (u64 j = 0; j < m.cols(); ++j)
                o << (int)m(i, j) << " ";
            o << "\n";
        }
        o << std::flush;
        return o;
    }
}