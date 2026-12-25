# The implementation-deployed instance (Section 4.2)

This directory holds the public matrices of the `secure-join` AltModPrf
instantiation (lambda = 128) and the code used to extract them and to search
the public matrix `B` for a low-weight codeword.

## Extracted matrices

| file | content |
|---|---|
| `mB_rows.hex` | the 128 x 128 block `mB`, one 128-bit row per line; the public matrix is `B = [ I_128 | mB ]` |
| `M_encode_unit.hex` | the same block recovered by pushing unit vectors through the library's own `encode` routine (agrees with `mB_rows.hex`) |
| `A_ternary.txt` | the deployed 256 x 512 ternary accumulate-and-permute code `A_ap`; line `j` is `A_ap e_j` as 256 trits |
| `Ghat_cols.hex` | the 512 x 128 binary input-expansion matrix `G` (rank 128) |

`dumpB.cpp` and `dumpA.cpp` reproduce `mB`, `M`, `A_ap` and `G` verbatim from
the `secure-join` sources. They link against `secure-join`, `cryptoTools` and
`libOTe`; `shim/` contains the minimal stand-ins that let `F2LinearCode` and
`F3AccPermCode` compile without `macoro`/`coproto`. They are included for
provenance and are not needed to reproduce the search below.

`F2LinearCode.*`, `F3LinearCode.h` and the code transcribed in `shim/` are
taken from `secure-join` (https://github.com/Visa-Research/secure-join),
Copyright 2022 Visa, under the MIT license in `LICENSE-secure-join`.

## Low-weight codeword search in `B`

`isd.cpp` is a self-contained Lee--Brickell information-set decoder
(`p <= 2`) that reads `mB_rows.hex` from the working directory:

```sh
g++ -O3 -std=c++17 isd.cpp -o isd
./isd 15000000 11      # arguments: iterations, seed
```

It prints the lightest weight found and the iteration at which it was found,
and writes the codeword to `isd_best.hex`. `isd-runs/w11`, `w22` and `w33`
record three independent searches with seeds 11, 22 and 33 (1.5e7 iterations
each): all return weight 29, at iterations 1,786,204, 12,373 and 357,901.
The search is deterministic for a given seed. With seed 22, weight 29 is
reached after 12,373 iterations, so `./isd 20000 22` reproduces the packaged
`isd-runs/w22/isd_best.hex` in well under a minute.

## Rank condition and correlation on `A_ap`

`src/deployed_rank_correlation.py` reads `Ghat_cols.hex` and `A_ternary.txt`
from this directory and performs the measurement of Section 4.2 (rank of
`d` selected rows of `A_ap` on the key support, and the parity correlation
against `3^-d`). The command and the packaged results are described in the
top-level README.
