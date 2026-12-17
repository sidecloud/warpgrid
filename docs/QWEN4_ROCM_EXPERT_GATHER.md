# Qwen4 mapped expert reads on gfx1100

Set `WARPGRID_Q4_EXPERT_GATHER=1` with Cold-MoE, the RAM tier and a
single slot to try this decode path. It pins the entire routed expert
tier in host RAM. Leave it off on machines with limited host memory.
Look for `mapped expert gather` in the RAM tier startup log.

For one token, each layer can load up to eight missing experts into the VRAM
pool in one launch. Native MTP uses the same launch when there are at most
eight distinct misses across the verification positions. Each record
contains the original NVFP4 weights, block scales and global scales.
Direct RAM slots are immutable after a successful read. Other batches,
bounded RAM caches and hosts without mapped memory keep the asynchronous
DMA path. A failed mapping falls back to pageable RAM.

## Choosing a slot on gfx1100

On a single-slot gfx1100 device with host mapping, the VRAM cache tracks
eviction candidates in a tournament tree. Each leaf represents a slot.
Each parent records the best candidate in its subtree. Pinned slots are
ineligible. Free slots come first in ascending slot order, followed by the
lowest aged frequency rank, oldest use and lowest slot number.

The root gives the next victim in constant time. Pinning and unpinning
update at most one path to the root. A frequency decay rebuilds the tree
in one pass. The host test replays the same requests with the linear scan
and the index, including failed fills and non-power-of-two pool sizes.

## Spending less VRAM on BF16 projections

With Cold-MoE and BF16 dense weights, the same gfx1100 configuration
stores the input projections, hyper-connection down and injection weights,
router and shared gate/up weights once. Prefill uses the stacked matrices.
Decode uses views into their rows. The loader preserves padding and keeps
separate weights when the group contains quantized tensors.

On the Qwen4-35B-A3B NVFP4 checkpoint this eliminates 2,357.7 MiB of
duplicated weights across 480 tensors. The startup log reports the saved
space. A fixed `WARPGRID_Q4_COLD_POOL` retains exactly the requested
capacity within the existing model limits. Raising that setting lets
more experts stay on the device. Leave room for the KV staging buffers,
the MTP head and its private history when increasing the context length.

## Grouped prefill with a large pool

The gfx1100 BM32 path builds row offsets and WMMA tiles in a single
parallel scan. Each of 256 threads handles a contiguous range of slots.
The scan preserves physical slot order, so a route to the last slot still
reads the correct weights even when most of the pool is empty.

The CPU already counts distinct experts while staging a layer. For `R`
routes and `A` active slots, the two projections need at most
`ceil(R / 32) + A - 1` tiles along the row dimension. With 2,048 tokens,
eight experts per token and 256 active slots, the bound is 767 tiles.
The previous grid launched 3,840 rows for a 3,328-slot pool.

## Validation

Run `tests/test_host` for publication, rollback and DMA interoperability.
Run `tests/test_rocm_kernels` on gfx1100 to check all three projections and
their scales against the packed records. The sparse prefill test compares
five active slots in a 3,329-slot pool against the BM16 kernels. It also
checks every row offset and the final position of each scatter cursor.
The [native MTP test](QWEN4_ROCM_MTP.md) checks the row addresses, source
bytes and padding of the shared BF16 matrices before comparing generated
tokens and logits.

## RX 7900 XT trials

The baseline is commit `779a9d4`, with fast MTP verification enabled.
Commit `a0f24f7` combines indexed eviction and shared BF16 matrices.
Commit `c3d49dc` also bounds the prefill grids. Each run used ROCm
10.2.0, one slot, an external BF16 n-gram table, streamed KV, host prefix
caching and 128 decoded tokens. Throughput is in tokens per second.
A miss counts one expert loaded into VRAM during decode.

### Short window

The table reports medians of three warm trials per mode, rotating the
order of greedy, one proposal and two proposals. Each process had an
8,320-token window and a 4 GiB prefix cache. VRAM is total minus free
from `hipMemGetInfo` after warmup, in GiB.

| Prompt | Build | Expert slots | VRAM | Greedy | k=1 | k=2 | k=2 misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Portuguese, 60 tokens | Baseline | 3072 | 16.02 | 66.84 | 86.73 | 82.39 | 3105 |
| Portuguese, 60 tokens | `a0f24f7` | 3072 | 13.71 | 74.30 | 100.23 | 98.81 | 3105 |
| Portuguese, 60 tokens | `a0f24f7` | 4352 | 15.82 | 78.13 | 108.29 | 108.73 | 1577 |
| Portuguese, 60 tokens | `a0f24f7` | 6144 | 18.77 | 83.27 | 118.93 | 119.69 | 0 |
| Portuguese, 60 tokens | `c3d49dc` | 4352 | 15.82 | 78.27 | 107.79 | 108.38 | 1577 |
| Synthetic 8K | Baseline | 3072 | 16.02 | 65.07 | 97.22 | 102.48 | 1394 |
| Synthetic 8K | `a0f24f7` | 3072 | 13.71 | 67.89 | 103.22 | 112.77 | 1394 |
| Synthetic 8K | `a0f24f7` | 4352 | 15.82 | 71.12 | 110.92 | 124.34 | 0 |
| Synthetic 8K | `a0f24f7` | 6144 | 18.77 | 71.05 | 110.78 | 124.15 | 0 |
| Synthetic 8K | `c3d49dc` | 4352 | 15.82 | 71.13 | 110.53 | 124.03 | 0 |

At 3,072 slots the two builds had identical miss counts in each trial.
Increasing the pool to 4,352 slots kept VRAM use below the baseline.
Repeated continuations can fit entirely in the larger pool. At 8K the
three trials with two proposals and 4,352 slots incurred 82, 0 and 0
misses. A new conversation can have a different working set.

With a fresh process and a 43-token Portuguese question about ice, the
CLI generated 138 tokens at 48.35 tokens/s with 4,352 slots and one
proposal. It accepted 60 of 79 proposals and returned the same text as
the baseline. The first request also has to populate the expert cache.

### Long window

The long test reserves a 524,416-token window and a 12 GiB host prefix
cache from the start. It extends one repeating synthetic prompt, saves
each boundary, and restores it for each mode. Each row is a single warm
trial. Both long prefixes accepted all 85 proposals at width two.

| Prompt | Build | Expert slots | VRAM | Greedy | k=1 | k=2 | k=2 misses |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Synthetic 8K | Baseline | 2048 | 18.52 | 59.78 | 82.99 | 85.28 | 3949 |
| Synthetic 8K | `a0f24f7` | 3328 | 18.31 | 69.03 | 110.58 | 114.89 | 930 |
| Synthetic 8K | `c3d49dc` | 3328 | 18.31 | 69.35 | 110.87 | 114.75 | 930 |
| Synthetic 256K | Baseline | 2048 | 18.52 | 41.19 | 54.42 | 57.48 | 6625 |
| Synthetic 256K | `a0f24f7` | 3328 | 18.31 | 50.57 | 72.63 | 83.38 | 2593 |
| Synthetic 256K | `c3d49dc` | 3328 | 18.31 | 50.67 | 68.50 | 82.91 | 2593 |
| Synthetic 512K | Baseline | 2048 | 18.52 | 33.87 | 43.65 | 47.27 | 6796 |
| Synthetic 512K | `a0f24f7` | 3328 | 18.31 | 40.22 | 55.04 | 64.03 | 2554 |
| Synthetic 512K | `c3d49dc` | 3328 | 18.31 | 40.30 | 54.97 | 63.73 | 2554 |

At 256K and 512K the larger pool cut misses by about 61% and 62%.
The two-proposal verifier spent 31.17 and 40.95 ms per round, down
from 47.04 and 57.21 ms. These gains include the increase in capacity.

The following prefill rates count only the newly appended tokens. The
combined rate divides 516,096 tokens by the total time for both segments.
The runs exclude the first 8K and pauses for decode. Each build ran once,
so small differences may reflect run-to-run variation.

| Prefill segment | Baseline, 2048 slots | `a0f24f7`, 3328 slots | `c3d49dc`, 3328 slots | Final vs baseline |
| --- | ---: | ---: | ---: | ---: |
| 8K to 256K | 2732.57 | 2476.86 | 2719.91 | -0.5% |
| 256K to 512K | 2333.61 | 2346.61 | 2368.15 | +1.5% |
| 8K to 512K | 2514.24 | 2408.94 | 2529.10 | +0.6% |

A separate test held 3,328 slots and the BM32 kernels fixed. With
2,048 synthetic tokens, 256 active experts and resident weights,
grouped MoE time fell from 3.503 to 3.263 ms per layer (6.85%).
This is the median of nine alternating batches of 12 launches timed
with HIP events. It excludes attention, routing logits and weight staging.

For each prompt we also compared the target model across processes.
The first token, all 128 subsequent tokens and 31,784,960 BF16 logit
values per prompt matched the baseline bit for bit. The MTP checks
include forced rejections. These tests cover the measured continuations.

### Reproduction

Use the build and environment from the [MTP reproduction steps](QWEN4_ROCM_MTP.md#reproduce).
Run the default fast verifier in each process. For the baseline, use
3,072 slots in the short test and 2,048 in the long test. Each test
reports decode throughput and misses. The memory measurements above
also sampled `hipMemGetInfo` after the first greedy pass.

```sh
for slots in 3072 4352 6144; do
    WARPGRID_Q4_COLD_POOL="$slots" WARPGRID_Q4_PREFIX_GB=4 \
        ./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4
done

for slots in 2048 3328; do
    WARPGRID_Q4_COLD_POOL="$slots" WARPGRID_Q4_PREFIX_GB=12 \
        ./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4 --long
done
```

To measure the first Portuguese answer in a new process, run

```sh
WARPGRID_Q4_COLD_POOL=4352 WARPGRID_Q4_PREFIX_GB=4 WARPGRID_Q4_MTP=1 \
    ./warpgrid --model /models/qwen4-nvfp4 --max-slots 1 --max-chunk 2048 \
    --max-seq-len 8320 --bench --bench-tokens 320 --draft-k 1 \
    --prompt 'Em português, explique em duas frases curtas por que o gelo flutua na água líquida.'
```

The 6,144-slot setting was tested only with the short window and an idle
20 GiB card. Use 3,328 for the long test on this card. For a standalone
run with 128 generated tokens after a synthetic 512K prompt, use the same
long-window settings and leave room after prefill.

```sh
WARPGRID_Q4_COLD_POOL=3328 WARPGRID_Q4_PREFIX_GB=12 WARPGRID_Q4_MTP=1 \
    ./warpgrid --model /models/qwen4-nvfp4 --max-slots 1 --max-chunk 2048 \
    --max-seq-len 524416 --bench --bench-prefill 524288 --bench-tokens 128 --draft-k 2
```
