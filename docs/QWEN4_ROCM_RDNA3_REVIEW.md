# Qwen4 ROCm review guide for gfx1100

The integration branch `feat/qwen4-rocm-rdna3-streaming` exercises all seven
topics together with single-token MoE and attention optimizations. Review each
topic against the base in the table. The starting point is
[upstream main at e5caade](https://github.com/cglab-public/warpgrid/commit/e5caade3751d327df92fbba7d669e3ad65f3114f).

## What is already upstream

[Upstream PR 85](https://github.com/cglab-public/warpgrid/pull/85) includes
wave32 WMMA for routed MoE, layer-major prefill, streamed KV with prefetch,
tiled QSA and the prefill radix selector. The Qwen4 chat template already
handles added reasoning tokens. See the [prefill guide](QWEN4_RDNA3_PREFILL.md)
and `test_qwen4_added_controls_and_thinking_switch` for the existing behavior.

The starting revision also provides the HiCache host budget planner and
the asynchronous Cold-MoE ring with a bounded RAM tier. The topics below
use those implementations. No RDNA4-specific tuning is included.

## Review order and acceptance checks

| Topic and scope | Branch | Base | What to verify |
| --- | --- | --- | --- |
| [BF16 plan selection](QWEN4_ROCM_BF16_AUTOTUNE.md) | `feat/qwen4-rocm-bf16-autotune` | main | Compare short-prompt logits across two processes. Timing stays on by default. |
| [Long QSA decode](QWEN4_RDNA3_PREFILL.md#single-query-qsa-selection) | `perf/qwen4-rocm-rdna3-qsa-decode` | main | Check exact selected groups, ties and attention output. The threshold is 4,096 groups. |
| [Selective KV reads](QWEN4_ROCM_KV_GATHER.md) | `perf/qwen4-rocm-rdna3-kv-gather` | main | Compare mapped reads with full copies at budget boundaries and partial groups. |
| [Mapped expert reads](QWEN4_ROCM_EXPERT_GATHER.md) | `perf/qwen4-rocm-rdna3-expert-gather` | main | Check the packed records, rollback and bounded-cache fallback. Pinning the full RAM tier requires explicit opt-in. |
| [Streamed prefix reuse](QWEN4_ROCM_STREAMED_PREFIX.md) | `feat/qwen4-rocm-streamed-prefix` | main | Overwrite the live mirror, restore fragmented blocks and compare continuation logits. Verify cache counts over HTTP. |
| [External BF16 n-grams](QWEN4_ROCM_BF16_NGRAMS.md) | `feat/qwen4-rocm-bf16-ngrams` | main | Compare 16 heads with the original table. Verify the checkpoint FP8 path with the option unset. |
| [Sequential table warmup](QWEN4_ROCM_NGRAM_WARMUP.md) | `feat/qwen4-rocm-ngram-warmup` | `feat/qwen4-rocm-bf16-ngrams` | Measure startup I/O separately from the first request for each table format. |

The warmup topic uses the table abstraction introduced by BF16 loading.
Review that one-commit delta against the BF16 branch. After BF16 lands,
rebase just the warmup commit onto the updated main. No other topic needs
a preceding feature.

## Single-token routing on the integration branch

On a single-slot gfx1100 model with Cold-MoE and eight experts per token,
the router can write the eight expert IDs directly to mapped host memory.
After the existing stream synchronization, the CPU looks up the pool slots
and writes their IDs into the same buffer. The MoE kernels read those IDs
on the same stream before the next router runs. This saves two explicit
32-byte HIP copies per layer. Expert weights and routing precision are
unchanged.

The fast path is enabled by default for one token when mapping succeeds.
Multi-token batches, DFlash2 and speculative verification keep the copy
path. Set `WARPGRID_Q4_MAPPED_ROUTER=0` before loading to force copies.
The Cold-MoE startup line reports whether the mapping is available.

## Packed NVFP4 decode on the integration branch

For one token, the fused MoE kernels on gfx1100 use `V_PERM` to expand
eight E2M1 weights per 32-bit word. The two byte tables reconstruct the
FP32 values in registers. Each wave computes one gate/up row. The dot
product keeps the original FMA order and applies the E4M3 scale after
each group of 16 weights. Shared expert weights remain BF16.

This path is enabled for hidden size 2,048, routed and shared intermediate
size 512, top-8 routing, four hyper-connection streams and expert indices
starting at zero. Other shapes and architectures use the existing kernels.
Set `WARPGRID_Q4_MOE_DECODE_PACKED=0` before starting the server to force
the original kernels. This switch is independent of the mapped router.

The GPU test `gfx1100_nvfp4_moe_decode_exact` compares both paths on
non-contiguous pool slots. It checks routed and shared activations, the
shared gate logit, the combined output and all four updated streams.

## Ordered single-token attention on gfx1100

The original GQA kernel launches only two workgroups for one query with
two KV heads. The gfx1100 path assigns a workgroup to each key and KV
head. Eight waves compute the query-key scores and the first wave copies
the value row into the order used by attention. A prefix maximum scan
computes the two exponential factors for each score. Each output channel
then runs the same FP32 recurrences in the same order as the reference.
This avoids rounding differences from merging separately normalized
partial sums. The selector and the number of KV rows fetched are unchanged.

This path reuses the existing split-attention workspace. It requires a
single query, at least 32 visible tokens, 16 query heads, two KV heads,
head dimension 256, four-token groups and a 2,048-token budget. Both dense
and selected histories include the current token. Batched prefill,
speculative verification and DFlash2 keep their existing paths.
Set `WARPGRID_Q4_ATTN_DECODE=0` to force the original attention kernel.

The GPU tests `gfx1100_decode_attention_exact` and
`gfx1100_decode_attention_workspace` cover dense and sparse contexts,
partial groups, and fallback when the workspace is too small.

## Native speculative decode on gfx1100

The [MTP experiment](QWEN4_ROCM_MTP.md) uses the BF16 head in the NVFP4
checkpoint. Run the optional paired model test to compare greedy generation
with one or two proposals, including forced rejections and streamed prefixes.
The default decode path and the server remain unchanged.

## Integration checks

Run in a ROCm environment with a single visible gfx1100 device, a mounted
NVFP4 checkpoint and matching BF16 n-gram shards. The mapped expert tier
pins about 17 GiB on the host for this checkpoint. Allow additional RAM
for the KV mirror, HiCache, model files and the OS.

```sh
make -j4 ROCM=1 ROCM_ARCH=gfx1100 all tests/test_host tests/test_rocm_kernels \
    tests/test_qwen4_rocm_prefill tests/test_qwen4_rocm_decode
./tests/test_host
./tests/test_rocm_kernels
export WARPGRID_Q4_KV_STREAM=1 WARPGRID_Q4_KV_PREFETCH=1
export WARPGRID_Q4_COLD_MOE=1 WARPGRID_Q4_COLD_RAM_TIER=1
export WARPGRID_Q4_COLD_POOL=3072 WARPGRID_Q4_EXPERT_GATHER=1
export WARPGRID_Q4_PREFIX_CACHE=1 WARPGRID_Q4_PREFIX_GB=12
export WARPGRID_Q4_NVME_PLE=1 WARPGRID_Q4_NGRAM_BF16=/models/qwen4-ngram-bf16
export WARPGRID_Q4_BF16_AUTOTUNE=0
./tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4
./tests/test_qwen4_rocm_decode /models/qwen4-nvfp4
python3 tests/test_qwen4_chat.py
```

The decode test restores a common prefix at 8K and 64K. It compares
128 greedy token IDs and all vocabulary logits at the first eight steps
and the final step. The test checks KV gather, expert gather and radix
selection individually against `copies`. Compare `gathers_radix` with
`mapped_router` to isolate mapped routing. Compare `mapped_router` with
`packed_moe` for packed NVFP4 decode, then `packed_moe` with `combined`
for ordered single-query attention. Leave `WARPGRID_Q4_MAPPED_ROUTER`
unset so the test can exercise both paths. Use `--long` for additional
256K and 512K prefixes. The control uses the same weights, table
precision and host allocation.
The replay warms the expert LRU but does not reset its eviction counters.
These timings are diagnostic. They are sensitive to cache history.

Use `python3 tests/test_qwen4_chat.py --prefix-long` separately for real
tokenization, exact cache hits and answer retrieval at 256K and 512K.
Keep table precision fixed for performance comparisons. Changing from
FP8 to BF16 can legitimately change model output.

For an upstream submission follow [CONTRIBUTING.md](../CONTRIBUTING.md).
Run the standardized `make bench-pr` profile on the current main and the
individual topic with otherwise identical settings. Record hardware,
toolchain, quality results, throughput and TTFT. Include startup cost for
storage changes and peak host memory for mapped allocations.
