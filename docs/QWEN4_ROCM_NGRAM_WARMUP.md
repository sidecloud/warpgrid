# Warming the Qwen4 n-gram table

On rotational disks with ample free RAM, `WARPGRID_Q4_NGRAM_WARMUP=1` reads
the selected table in file order at startup to warm the OS page cache.
This optional step reads about 38.15 GiB for BF16 or 19.07 GiB for FP8.
The OS can evict cached pages under memory pressure. Include startup time
when measuring the first request and use the same warmup policy for both runs.

For a functional check set `WARPGRID_Q4_NVME_PLE=1` and run
`tests/test_qwen4_rocm_prefill /models/qwen4-nvfp4` with warmup off and on.
Check the logged read size and the bitwise logit comparisons. Repeat with
`WARPGRID_Q4_NGRAM_BF16` pointing to the original embedding shards to check
the BF16 values on the device.
