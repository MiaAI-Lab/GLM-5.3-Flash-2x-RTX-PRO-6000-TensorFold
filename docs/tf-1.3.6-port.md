# Port to TensorFold v1.3.6

The engine pin moved from `81de26f6` (1.3.0 plus changes up to 2026-11-19, between releases 1.3.1 and 1.3.2) to
**v1.3.6, `f56b1420ff3e17fa531d90eb97bef41053cd852d`** (2026-11-26): 2,772 upstream commits. Sixteen patches became thirteen;
two more from the 1.3.5 line (`0017`, `0018`) were added afterwards, so the set is `0004`-`0018`.
Numbers are kept (`0004`-`0016`), so a log or a CHANGELOG line that names a patch still names the same change; `0001`-`0003`
are gone because upstream carries them. The patches were rebased one at a time with `git cherry-pick -n` on a clone of
upstream and regenerated, so each file in `patches/engine/` applies to the one before it, and the whole set applies to
v1.3.6 with the Dockerfile's `git apply` loop and gives the same tree as the hand-ported branch.

Image built, not deployed: `tensorfold-glm53-zig:c62dbc5b410e` (`scripts/prepare.sh --label`; id `sha256:d09a220e6d26`,
5.08 GB, `tensorfold-native 1.3.6`, nvcc 13.3.73, 13 patches, built in 589 s with `ZIG_JOBS=6`). The tag is the hash of
`docker/Dockerfile`, `patches/engine/*.patch`, `TF_REF` and the Zig pin, so it cannot replace the running image.

With `0017`-`0018` added (15 patches) the image is **`tensorfold-glm53-zig:27c7ba4fe0d3`** (`tf.patches=27c7ba4fe0d3`, id
`sha256:e1324a4ed56d`, 5.08 GB, `tensorfold-native 1.3.6`; `zig build install native grammar` took 631 s with `ZIG_JOBS=6`,
the Dockerfile applied all 15 patches). In production since 2026-11-30, the live `glm53-zig` image (the CHANGELOG's production-switch entry of that date).

## Decision per patch

| Patch | Decision | Evidence |
| --- | --- | --- |
| 0001 EXL3 mcg experts at any bit width, mixed | **absorbed** | Upstream `4ac5dede9` (v1.3.3, #2094). Its `cuda_exl3.zig` change adds 156 lines against the recipe's 161; 149 are identical, the rest comments. `test-glm-exl3-host` (3-bit gate/up over 4-bit down, 2/3/4-bit, scratch sizing) passes on bare v1.3.6. |
| 0002 common prompt kernels take 3-bit mcg | **absorbed** | `196b93eef` (v1.3.3), rebased onto main's shared-expert ABI by `c5eb16c45` (v1.3.3); `f1f9cc0ee` (v1.3.6) adds one launch a width for mixed-width experts. `cuda/exl3_prompt.zig` 48 of 48 added lines are identical. `test-glm-exl3-prompt-host` and `test-exl3-prompt-host` pass. |
| 0003 tests: mixed widths, `exl3-prompt-k6` | **absorbed** | `66baf4347`, `f5541fb71` (v1.3.3): `tests/cuda/exl3_prompt_k6_tests.zig` 517 of 517 added lines identical, `glm_exl3_layer_tests.zig` 309 of 312. The GPU suites (`tf-cuda-test glm-exl3`, `exl3-prompt-k6`, `glm-exl3-layer`) are in the image but were not run. |
| 0004 E4M3 latent kernels on KV pages | ported (clean) | `mla.cuh` and `glm_glue*` changed upstream elsewhere (sink merge, rope); the `PAGED8` hunks apply unchanged. |
| 0005 E4M3 sequences on KV pages | **ported by hand** | Upstream refactored the page layout into `Shape` (`cuda_cache_shape.zig`, the latent row width a parameter) and the snapshot plan around it; it is BF16 only (`Fp8OnPages` is still refused upstream). `Shape` now carries `kv8` and `head`: a part is `page_rows * (row + 4)` latent bytes (codes, then one fp32 scale a row), then the pooled keys; no MTP part beside DFlash2. `onPages`, `pageBytesOf`, `stateSizes` and the snapshot plan read it. Page bytes for GLM-5.3-Flash are unchanged: 6,380 a token beside DFlash2, 6,960 with the MTP head (the 1,024-byte unit upstream pads a page to divides both). |
| 0006 E4M3 caches on KV pages: pool, launches, checks | **ported by hand** | The paged chunk kernels and the token-unit check (`TokenUnits`) sit before upstream's roped 576-wide path in `cuda_latent.chunks`, which still refuses E4M3. Contract records join upstream's pending list; `cuda_kv8_test` follows upstream's `Geometry` argument (`tf_glm_dsa_tokens` has 8 arguments now). |
| 0007 reply grammar freed when its stream cannot start | ported by hand | `lane_stream.open` gained the folded-memory paths; the leak is still there upstream (the grammar is built inside `Stream.init`'s argument list). |
| 0008 a reply the pool cannot hold opens with the pool's longest | ported (clean on top of 0005-0006) | No `PoolTooSmall` for GLM upstream. |
| 0009 100 images, `TF_EXTRA_EOS`, `TF_THINK_OFF_SPLIT` | ported by hand | None of the three is upstream (`--vision-max-images` stops at 64; no extra-EOS or think-off split). `chat.zig`, `chat_generation.zig`, `root.zig` merged around upstream's `report_seed`, deadline and `eos_phase` changes. |
| 0010 `TF_TOOL_CALL_GUARD` | ported (clean) | Not upstream. |
| 0011 rejected tool envelopes logged | ported by hand | The EXL3 test and `stateSizes` hunks that rode along belong to 0001-0003 and 0005; what remains is the server logging. `tool_parse` gained an `openaiCall` refusal path, which is logged as `malformed` too. |
| 0012 `Pages.waiting`, exl3-layer args | ported (reduced) | Only the `waiting` field remains; the test-argument fixes are upstream's. |
| 0013 `KV_SHARD` | **ported by hand** | Merged onto `Shape`, `sparse.Geometry`, the lane host's status snapshot (`State.kv_status`, `lanes/kv_parts.zig`), `Settings`/`Fingerprint` (layout 24 to 25), `Kind.layout`, `attendScratch`/`attendNoLatent`/`attendOnly` over upstream's `ropeQueries`, `attendLastRow`, `writeLatent`, and `keepAs`/`restore` (the disk-state functions `blankAs`/`seal` are upstream's and not shard-aware). The `cuda_kv_shard*.zig` files are the recipe's; their tests did not compile against the old pin either and were fixed (`Pool.init`'s host flag, `Plan.initSharded` and `part_lat`, `Lanes.seat`'s adopted argument, `cuda_ranks_test`'s fingerprint layout 22 to 25). `cuda_snapshots.zig` takes the shard paths only for engines that have the shard fields (`shardEngine`), so upstream's disk-image test keeps its fake engine. |
| 0014 DFlash2 selector skips ids outside the vocabulary | ported (clean) | Not upstream. |
| 0015 E4M3 token lists stay positions | ported | One line in `tables()`, onto `l.row()`. |
| 0016 sharded latent rows through the latent table | ported | `tables()` returns the latent table (the key table keeps `c.ps / rb` rows a page). The `blockLastRow` and `attendLastRow` call sites were already moved onto the latent table in the 0013 port, so 0016's remaining diff is the `tables()` change. |

Nothing the corruption fixes (0004-0006, 0013, 0015, 0016) did was weakened. A line-by-line comparison of what the old
sixteen patches added against what the new set adds (`added lines only in the old set`) leaves only upstream's renames
(`l.lw` to `l.row()`, `pageCacheBytes` to `Shape`), the absorbed 0001-0003 code, and the two recipe-only `explain` strings
that upstream has in another form.

## Decisions where upstream changed behaviour

- **`TF_KV_PAGES` text.** The recipe's 0005 refuses any value but `auto`, `off`/`0` and `on`/`1`/`all` (`BadKvPages`, on every
  rank, by name); upstream's new startup test table reads other text (`""`, `false`, `AUTO`, `00`) as on. The recipe's
  behaviour is kept and that test table is rewritten (`cuda_start_test.zig`).
- **`--vision-max-images`** still accepts up to 100 (upstream 64); `start.sh` defaults to 100.
- **`TF_GLM_RANK`/`TF_GLM_WORLD`** are aliases of `--rank`/`--tp` until 1.4.0: the ranks log a warning at start and still run.
  `start.sh`'s runner still sets them; moving it to the flags is a separate change (a flag and an alias that differ are
  refused).
- **KV_SHARD with disk states or full GLM-5.3** is not supported or tested: `blankAs`/`seal` (disk read-back of a kept state,
  `LEARN_GIB`) do not set the shard home, and the exchange room uses `kv_lora` as the row width.

## Upstream 1.3.2-1.3.6 changes for GLM-5.3-Flash on CUDA

On by default, with unchanged output bytes according to the changelog: the 16-pair item plan for EXL3 decode windows
(#2044); the classic/factored expert race at each of ten window widths, classic unless factored is over 1% faster
(`TF_GLM_EXPERT_FORM` names one); one PDL policy (#4321); dense attention only on the rows sparse attention leaves
(#4499); prefill skipping projections nothing reads; `tf_glm_index_scores` past a 1,040,384-token drafted window
(#3689, `TF_GLM_INDEX_CUDA`); a cancelled prefill keeps its completed prefix (#4694); profiling traces created at start.

Opt in, **not enabled here**: `TF_GLM_MOE_DIRECT=1` (EXL3 decode without row copies, #3659), `TF_GLM_WIDE_EXPERT_TILE=1` (#4565),
`TF_GLM_PAIR_EXPERTS=1` (paired prompt chunks; **NVFP4 checkpoints only**, it does nothing for EXL3), `TF_GLM_INDEX_SPLIT`
(default 2048; 32768 is the documented larger value, #4510), `TF_GLM_VISION_FUSED=1` (image tower on the shared
full-attention kernel, #3790; replies with images can differ), `TF_GLM_DRAFT_SPLIT=1` (three ranks or more),
`TF_GLM_KEEP_SEQS=1`. Also new: `--vision-image-share request|fixed` (default `request`, as before).

## Checks run (no GPU)

- `scripts/tests/run.sh`: syntax, python and the five shell tests pass (shellcheck is not installed here).
- Zig host tests on the ported tree (`zig build`, Zig 0.17.0): the glm module's 364 tests, all of them (a temporary
  step over `addTest(.{ .root_module = glm })`; the same step fails to compile on the old pin: three kv-shard tests were
  stale), and the GLM steps `test-glm-{kv-pages,fp8-kv,pages,page-contract,snapshots,startup,exl3,exl3-prompt,prompt-settings,admission,keep-seqs,dflash,ring,image-cache,request-starts,wide-expert-env,pdl-policy,index,prompt-taps}-host`, `test-exl3-prompt-host`,
  `test-think-off-split-host`, `compile-glm-{native-open,fp8-gate-host,prompt-gate-host}`.
- The binaries of `test-cuda-host` (server, contract registry, core, lanes, ...) were run directly and exit 0. `zig build` itself
  prints `failed command` for some of them although they pass, also on bare v1.3.6 (seen on `test-glm-snapshots-host`);
  go by exit codes.
- Not run: every `tf-cuda-test` suite, any server start, anything that needs a GPU.

## Restart-window validation (GPU), in order

The production switch took place on 2026-11-30 with this image; the CHANGELOG's entry of that date records it and the live checks it ran. The list below is the validation order for any future restart window.

1. Image `docker run --rm --network none ... tensorfold-native --version` and `capabilities --json` (no GPU) match
   v1.3.6; `tf-cuda-test` is in the image.
2. `GPUS=0,1 ./start.sh` with the production env unchanged; rank logs: no `unknown setting` or `refused`, the deprecation
   warning for `TF_GLM_RANK`/`TF_GLM_WORLD` only, `kv pool` line with the same page count as the old image (~2,050 pages),
   host prompt cache line (`TF_GLM_HOST_CACHE=1`, `PROMPT_CACHE_GIB=16` a rank).
3. Greedy hashes against the CHANGELOG's (prose `ed074e68e492`, code `1388e42283e7`, thinking `650453259cef`), with the
   request settings the CHANGELOG used. They should match: the default-path changes above are byte-exact by upstream's
   account. A mismatch is not a bug by itself (kernels moved, `tf_glm_scores` sums); compare against the old image first.
4. A `!!!!`/garble check past the sparse limit: a 2.4k-token prompt, a 400-token decode, a hidden-code retrieval from 860
   up to 72k tokens, then 4 concurrent requests, at `KV=fp8 KV_PAGES=on PARALLEL=4` (0004-0006, 0015).
5. DFlash2 acceptance and decode tok/s at one stream and at four against the old image (124 / 250 tok/s thinking off/on
   at 1.3.0 on this recipe); prefill tok/s on a 32k and a 128k prompt.
6. An image request (`VISION=1`), then the same prompt twice for the prompt cache (device and host tier).
7. `CONTEXT=524288` with a 4 x 100k mix plus one 400k prompt (the pool must not fall below the old image's page count).
8. Only then `KV_SHARD=1` (`tf-cuda-test glm-kv-shard-check`), not before.

## Two 1.3.5 fixes added to the set (0017, 0018)

Both come from `origin/tensorfold-1.3.5` in this repository: `39caf3d` (its `0006`) and `036dfd2` (its `0007`). Neither fix is
in upstream v1.3.6.

| Patch | Decision | Evidence |
| --- | --- | --- |
| 0017 a sharded stream's reply is capped to what one part holds | ported (clean) | `cuda_pages.zig`'s two hunks apply as they were: 0013's sharded open kept the same lines (`if (p.shard) |x|`, `n > tableLen`, `n > x.parts.h`), and `replyFor`/`Parts.h` are unchanged. `glm_image_cache_host.zig` takes `c.pages.shard = null` explicitly (the field defaults to null; `replyFor` now reads it). `cuda_kv_shard_pages_test.zig` gains 0006's test unchanged. On the tree without `0017` the recipe's `replyFor` (`0008`) still budgets `p.pool.total()` with no shard branch, and its `openWithFor` sharded open (`0013`) counts the asked reply, so a chat past about half the window still fails `PoolTooSmall`. Upstream v1.3.6 has neither function, nor any shard code in `cuda_pages.zig` (git grep on `f56b1420`); the fix is not upstream. |
| 0018 a call after an opener its prose follows is the call (0096) | ported (clean) | Both `tool_parse.zig` hunks and the test hunks apply as they were; 0011's `openaiCall` refusal path and rejection logging sit in the same envelope loop and are untouched. Upstream's `parseWith` has no retry from an inner opener (only the first opener begins the envelope), so the fix is not upstream. |

The two patches were committed on a scratch clone of the ported tree (base `f56b1420` + `0004`-`0016`) and regenerated with
`git format-patch --zero-commit`, so each applies to the one before it. The whole `0004`-`0018` set applies to v1.3.6 with the
Dockerfile's `git apply` loop and gives a tree identical to the hand-ported one (`git diff` between the two is empty).

### Checks for 0017-0018 (no GPU)

- `test-glm-kv-pages-host`, `test-glm-fp8-kv-host`, `test-glm-pages-host`, `test-glm-snapshots-host`, `test-glm-startup-host`
  and `test-cuda-host` (the glm module's whole suite, which holds `cuda_kv_shard_pages_test.zig` and its new test) pass.
- `test-tool-parse-host`, `test-tool-visibility-http-host`, `test-think-off-split-host` pass.
- `scripts/tests/run.sh` passes on the tree with `0017`-`0018`.
- The 27 host steps above and `test-cuda-host` (all of it, the glm module's suite included) exit 0 on the tree with
  `0017`-`0018`, with `ZIG_JOBS` left at its default.
- 0017's test fails on the tree without it (the sharded open refuses a reply a part could hold); 0018's two new parser tests
  fail without it (the call reads as prose).
