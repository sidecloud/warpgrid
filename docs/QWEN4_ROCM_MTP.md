# Native Qwen4 MTP on gfx1100

The experimental greedy benchmark can use the one-layer multi-token
prediction head in the Qwen4-35B-A3B NVFP4 checkpoint. The default decode
path stays unchanged. Set `WARPGRID_Q4_MTP=1` for a single-slot ROCm
`--bench` run with Cold-MoE and BF16 dense projections. The default draft
length in this mode is one. Use `--draft-k 2` to evaluate a second,
recursive prediction. DFlash2 and native MTP are mutually exclusive.

See the [expert cache trials](QWEN4_ROCM_EXPERT_GATHER.md#rx-7900-xt-trials)
for the latest measurements with shared BF16 weights, including the
effect of increasing `WARPGRID_Q4_COLD_POOL` at 8K, 256K and 512K.

## Reproduce

Run inside the ROCm development environment with only the intended gfx1100
device visible. The paths below assume a read-only checkpoint and a separate
original BF16 n-gram table. Leave `WARPGRID_Q4_NGRAM_BF16` unset to use
the checkpoint's own table. Keep the same table across a comparison.

```sh
make -j4 ROCM=1 ROCM_ARCH=gfx1100 warpgrid tests/test_qwen4_rocm_mtp
export WARPGRID_Q4_KV_STREAM=1 WARPGRID_Q4_KV_PREFETCH=1
export WARPGRID_Q4_COLD_MOE=1 WARPGRID_Q4_COLD_RAM_TIER=1
export WARPGRID_Q4_COLD_POOL=3072 WARPGRID_Q4_EXPERT_GATHER=1
export WARPGRID_Q4_PREFIX_CACHE=1 WARPGRID_Q4_PREFIX_GB=4
export WARPGRID_Q4_NVME_PLE=1 WARPGRID_Q4_NGRAM_BF16=/models/qwen4-ngram-bf16
export WARPGRID_Q4_NGRAM_WARMUP=1 WARPGRID_Q4_BF16_AUTOTUNE=0
export WARPGRID_Q4_PREFILL_CHUNKS=32

WARPGRID_Q4_MTP=1 ./warpgrid --model /models/qwen4-nvfp4 \
    --max-slots 1 --max-chunk 2048 --max-seq-len 65664 \
    --bench --bench-tokens 128 --draft-k 1 \
    --prompt 'Em português, explique por que o gelo flutua na água.'

WARPGRID_Q4_MTP=1 ./warpgrid --model /models/qwen4-nvfp4 \
    --max-slots 1 --max-chunk 2048 --max-seq-len 8320 \
    --bench --bench-prefill 8192 --bench-tokens 128 --draft-k 2

./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4 --compare
WARPGRID_Q4_COLD_POOL=2048 WARPGRID_Q4_PREFIX_GB=12 \
    ./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4 --long --compare
```

The synthetic CLI benchmark generates up to `--bench-tokens` tokens after
prefill. Reserve that much room in `--max-seq-len`. A full window measures
prefill only. The chat benchmark includes the prefill argmax in the output
budget and stops at EOS. Both report draft acceptance when MTP runs.

The model test enables MTP internally. It compares ordinary greedy decode
with one and two proposals using the same loaded model, device, expert pool
and precision. The short test includes an arithmetic answer, a Portuguese
prompt and an 8,192-token repeating sequence. To replace the prose prompt,
pass a file of raw int32 token IDs immediately after the checkpoint path.
The long test uses synthetic prefixes of 8,192, 262,144 and 524,288
tokens. Repeated token patterns can yield high draft acceptance rates.

After warmup the short test rotates the order of the three modes across
three trials. The long test measures each mode once per prefix. The
optional `--compare` flag runs both verifiers at each draft width, alternating
their order between trials. To use the control alone, omit `--compare` and
set `WARPGRID_Q4_MTP_VERIFY_FAST=0`. The optimized verifier is the default
when native MTP is enabled. Decode
timing includes draft, target verification, rollback and commit. Copies for
validation, prefix restore and prefill are outside that interval. Cold CLI
runs also pay for first touches of the expert files. Compare warm trials
separately and check the reported expert misses.

For each generated position the test compares the token and every BF16
logit with the single-token target. It checks finiteness and deliberately
rejects the first proposal, rejects only the second, and accepts both in
turn. The final prefix also exercises the CLI loop with one token left, a
request larger than the remaining window and a stop on the first output.
The checks establish parity on those inputs. They cannot guarantee the
quality of every generated answer.

## Verifying two or three positions together

The verifier shares BF16 weights across the anchor and the proposed
positions, reusing the stacked input projections from prefill. It keeps
the single-token reduction order and writes DeltaNet replay inputs into the
per-layer snapshots, saving three copies in each of 30 linear layers.
One router projection launch per layer covers every position. Each wave
keeps the top eight choices in registers until it writes the IDs and weights.

For mapped KV with the 2,048-token attention budget, each query still
selects its own causal groups. The verifier fetches each group from host
memory once per layer. The first query owns the group that straddles the
prefix boundary. Newly appended rows stay intact in device memory. The
ordered attention reduction runs separately for each query.

## Paired RX 7900 XT trial before expert cache indexing

Each row uses the same loaded checkpoint, prefix and expert pool. Values
are warm decode tokens per second for 128 outputs on ROCm 10.2.0, with
external BF16 n-grams and streamed KV. The short run reports medians of
three trials. The long run measures each mode once. Gains compare the
two verifiers at the same draft width.

| Input | Expert slots | Trials | Greedy | k=1 control | k=1 fast | Gain | k=2 control | k=2 fast | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Portuguese, 60 tokens | 3072 | 3 | 68.35 | 84.31 | 88.22 | +4.6% | 80.31 | 85.70 | +6.7% |
| Synthetic 8K | 3072 | 3 | 65.73 | 86.96 | 98.34 | +13.1% | 88.99 | 104.98 | +18.0% |
| Synthetic 8K | 2048 | 1 | 59.90 | 74.75 | 83.08 | +11.1% | 74.04 | 85.89 | +16.0% |
| Synthetic 256K | 2048 | 1 | 41.34 | 47.84 | 54.69 | +14.3% | 50.06 | 58.13 | +16.1% |
| Synthetic 512K | 2048 | 1 | 33.96 | 38.32 | 43.67 | +14.0% | 39.11 | 47.30 | +20.9% |

Both verifiers matched the greedy tokens and full BF16 logit rows. At
width two, verification time per round dropped from 26.58 to 21.91 ms
at 8K with 3,072 expert slots, from 54.76 to 46.49 ms at 256K and from
70.39 to 57.20 ms at 512K. The two longest inputs accepted all 85 draft
tokens. The Portuguese prompt accepted 70 of 113 at width two and ran
faster at width one, which remains the default.

The 8K result with 3,072 slots ranged from 104.83 to 105.18 tokens per
second at width two. With 2,048 slots, the same input needed 3,930
expert loads during decode, compared with a median of 1,372 at 3,072
slots. Use the smaller pool for long contexts on a 20 GiB card. In this
run the incremental prefill from 8K to 256K processed 2,608 tokens per
second and the extension from 256K to 512K processed 2,330.

## Initial RX 7900 XT trial

The table reports warm decode in tokens per second for 128 target outputs
using ROCm 10.2.0 and external BF16 n-grams. The control, one-proposal
and two-proposal columns use the same expert pool within each row.

| Prompt | VRAM expert slots | Trials | Greedy | One proposal | Two proposals |
| --- | ---: | ---: | ---: | ---: | ---: |
| Portuguese prose, 60 tokens | 3072 | 3, median | 67.90 | 83.92 | 81.28 |
| Synthetic 8K | 3072 | 3, median | 65.63 | 86.77 | 88.93 |
| Synthetic 8K | 2048 | 1 | 59.55 | 73.09 | 73.91 |
| Synthetic 256K | 2048 | 1 | 41.24 | 47.68 | 48.39 |
| Synthetic 512K | 2048 | 1 | 33.88 | 38.10 | 39.19 |

On the prose prompt the verifier accepted 57 of 70 proposals at width one
and 70 of 113 at width two. The two longest synthetic inputs accepted all
85 proposals at width two. Use the prose case to reproduce the default
choice and measure acceptance on the intended workload before tuning it.

## State and memory

The 31 BF16 tensors under `mtp.*` occupy about 1,638 MiB. The head reuses
the target embedding table, unembedding matrix and temporary buffers. It
adds 2,048 bytes of device KV per position and a compressed index of 128
BF16 values per four positions, about 1.03 GiB total at 512K. The target
continues streaming its own KV from host memory. The smaller expert pool
in the long example leaves space for this private history on the 20 GiB
RX 7900 XT.

The head pairs the four target hidden streams at position i, before the
final mixer, with the embedding at i+1. Prefill populates the draft KV and
index without computing the draft MoE or logits. The last hidden row
waits for the next token, including across prefill chunks. A second proposal
uses the draft head's own output. The target verifies the anchor and
proposals together. On rejection it restores the recurrent, convolution,
PLE and QSA state and replays the accepted portion. Only verified target
rows feed the next committed draft history.

The test can replay continuations of one fixed, block-aligned prefix.
It keeps the head's pending hidden row and unfinished index group alongside
the target snapshot. The draft KV before that boundary stays intact.
Restoring an arbitrary server prefix would also require restoring the draft
history. Server requests, sampling, batching and persistent MTP snapshots
are outside this benchmark.
