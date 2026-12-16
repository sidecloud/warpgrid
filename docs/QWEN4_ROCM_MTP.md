# Native Qwen4 MTP on gfx1100

The experimental greedy benchmark can use the one-layer multi-token
prediction head in the Qwen4-35B-A3B NVFP4 checkpoint. The default decode
path stays unchanged. Set `WARPGRID_Q4_MTP=1` for a single-slot ROCm
`--bench` run with Cold-MoE and BF16 dense projections. The default draft
length in this mode is one. Use `--draft-k 2` to evaluate a second,
recursive prediction. DFlash2 and native MTP are mutually exclusive.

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

WARPGRID_Q4_MTP=1 ./warpgrid --model /models/qwen4-nvfp4 \
    --max-slots 1 --max-chunk 2048 --max-seq-len 65664 \
    --bench --bench-tokens 128 --draft-k 1 \
    --prompt 'Em português, explique por que o gelo flutua na água.'

./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4
WARPGRID_Q4_COLD_POOL=2048 WARPGRID_Q4_PREFIX_GB=12 \
    ./tests/test_qwen4_rocm_mtp /models/qwen4-nvfp4 --long
```

The model test enables MTP internally. It compares ordinary greedy decode
with one and two proposals using the same loaded model, device, expert pool
and precision. The short test includes an arithmetic answer, a Portuguese
prompt and an 8,192-token repeating sequence. To replace the prose prompt,
pass a file of raw int32 token IDs immediately after the checkpoint path.
The long test uses synthetic prefixes of 8,192, 262,144 and 524,288
tokens. Repeated token patterns can yield high draft acceptance rates.

After warmup the short test rotates the order of the three modes across
three trials. The long test measures each mode once per prefix. Decode
timing includes draft, target verification, rollback and commit. Copies for
validation, prefix restore and prefill are outside that interval. Cold CLI
runs also pay for first touches of the expert files. Compare warm trials
separately and check the reported expert misses.

For each generated position the test compares the token and every BF16
logit with the single-token target. It checks finiteness and deliberately
rejects the first proposal, rejects only the second, and accepts both in
turn. The checks establish parity on those inputs. They cannot guarantee
the quality of every generated answer.

## RX 7900 XT trial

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
