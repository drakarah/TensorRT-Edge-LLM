# Merge upstream 0.12.1 (23aa9e4) into feat/qwen4 (fork dev + Qwen4) — working log
Worktree /mnt/data/build/llm-trials/edge-llm-merge, merge state (no commit yet). Conflicts re-checked-out as diff3.
Plan: upstream qwen4_exp replaces our models/qwen4; keep every fork feature; port experimental/* changes into the
moved tensorrt_edgellm/{builder,server}/* files.
## Resolved files
Method for moved experimental/* files: start from upstream's file, apply the fork's base..HEAD patch with fuzz, port the
rejected hunks by hand (upstream equivalent wins when one exists).
- tensorrt_edgellm/server/runtime/engine.py: 26 fork hunks; 15 applied, 11 ported/decided. Upstream equivalents kept:
  hybrid prefill-state-only commit (resolve_cache_generated_tokens), tool-call argument parsing, per-request presence
  penalty. Ported: nvtx ranges, control-token defang, reasoning budget fields, prebuilt engine bundle serving
  (EDGELLM_CHECKPOINT_DIR / EDGELLM_DRAFT_CHECKPOINT_DIR).
## Deferred to the context-cache stage (upstream rewrote the context cache: blockTree, new coordinator)
- host KV tier (hostKvIndex/hostKvPageStore, host_kv_pool_bytes, host_kv_min_tokens), snapshots_in_host_memory,
  superseded_records_kept, recurrent/partial snapshot pool sizes: server engine.py _native_context_cache_config + config.py flags
- EDGELLM_HYBRID_PLAIN_TAIL_CHECKPOINT (plain hybrid replay tail) in engine.py _make_generation_request
- server (api/routes, api/protocol, api/serving_chat, runtime/engine_client, parsing/tool_calling): fork features ported
  (disconnect cancel + EDGELLM_LOG_CANCELLED_DIR, /stats page, request stats + memory stats, env sampling defaults,
  Gemma4 + MiniCPM tool parsers, reasoning budget gate). Upstream kept: allow_implicit_reasoning (fork implicit_reasoning
  maps to True/None), native frequency/presence penalty (fork refusals dropped), failure-kind error classification
  (fork context-length heuristic dropped), DFlash V2 verify/draft limits (upstream DDTree).
- builder (cli, core/builder, core/config, artifacts/embeddings, artifacts/runtime_config, ops/linear, ops/transformer,
  ops/functional, models/dflash2): ported --int8-embedding, --draft-kv-ring-pages, --gdn-tree-scratch-rows, INT8 KV
  attention flags, plain_descriptor (fused SiLU), add_rms_norm/gated_silu_linear exports, UBTree draft layers (accept
  and ignore upstream's _BlockView).
## Runtime-stage items (C++ conflicts)
- GDN plugin attribute tree_scratch_rows (fork DDTree scratch) vs upstream's DDTree redesign: builder passes it only
  with tree inputs; plugin side decides.
- UBTree runtime on upstream DDTree (fork DDTree had draft == verify up to 64; upstream draft <= 16, verify larger).
- ONNX-path package (config, model, _export_api, dflash, checkpoint/*, models/{linear,ops,qwen3_5,qwen3_moe,gemma4},
  onnx/*, quantization/mtp_draft): resolved. Our models/qwen4 + its registrations + qwen4_cfg + test_qwen4_modules.py
  removed (upstream qwen4_exp; qwen4_moe/qwen4_moe_text alias to it). Kept generic Qwen4 work: HC-mixer custom ops,
  schema and translation (plugin to be wired into qwen4_exp's Qwen4ExpGatedResidual), streamed INT4 experts in
  Qwen3SparseMoeBlock (upstream qwen4_exp reuses that block), INT8 KV through upstream's new attention signature,
  MLX affine INT4 + GPTQ8 both kept, UBTree in dflash contract, logits_to_keep=1 in MTP calibration (Jetson memory).
- Gemma4: upstream bounds SWA for tree verify natively and has use_swa_kv_cache for the assistant; fork env switches
  EDGELLM_GEMMA4_BOUNDED_KV_QUANT / _SPEC removed from the assistant export; kept in the text model only the
  env-gated capacity slack (off by default) and the contiguous-query SWA kwarg for tree verify. Check against
  upstream's bounded SWA manager in the C++ stage (the Gemma 4 app depends on it).
- kernelSrcs: version pins = upstream except cupy 14.2.0 (serving image); QSA CuTe kernels keep sm_87 (fork 6400236; upstream
  excludes Orin, so upstream Qwen4 QSA has no Orin kernels without it); GDN prefill = fork's register-resident chunked
  kernel (4.4x on Orin) + upstream's packed_varlen mode ported into it (needs a GPU test); XQA V load keeps the packed
  K8V4 arguments on upstream's code.
- kernelSrcs/fmha_v2_cutedsl/fmha.py = UPSTREAM. Upstream has its own paged attention sinks (replaces fork sinks), FP8 KV,
  skip-softmax. Fork features to re-port (merge-deferred/fmha_fork.diff): native INT8-KV paged prefill (head 256,
  __call_context_paged_i8__, 63355a1) and INT8 Q.K^T variant (9f487d4, opt-in EDGELLM_FMHA_INT8_QK). Until then the
  runner must route INT8 KV prefill to a fallback.
- C++ low level: safetensors/bindingNames/builderUtils resolved; batchCompatibility = upstream (per-slot sampling) +
  fork reasoning-budget fields; XQA runner = upstream (its own multi-block split-KV replaces fork's
  EDGELLM_XQA_MULTI_BLOCK) + INT8 and packed K8V4 KV (data types, vData plane, JIT defines, support check);
  SWA assembly kernels = upstream (FP8 pools) + explicit int8Codes flag for the fork INT8 KV cache (upstream reads a
  kINT8 pool as FP8 bytes); embedding kernels keep the fork's INT8 Gemma4 PLE gather (upstream moved Gemma4 PLE to a
  pooled row map + PleGatherPlugin: decide at the preprocessor).
- cpp/runtime/mambaCacheManager.{h,cpp}: deleted upstream (replaced by runtime/commitPolicy/*). Fork features to re-port
  (merge-deferred/mambaCacheManager.cpp.fork.diff): GDN linear MTP replay stash + register-resident replay commit
  (020c3f5, f937812; CyberTiel MTP speed), DFlash2 tree scratch rows (35a66de). Compare against upstream's
  gdnConvCommitPolicy first.
- Upstream-wide: nvinfer1::DataType -> trt_edgellm::DataType (same values) in runtime/kernels; fork code is renamed
  where it lands there.
- 1-reject batch: dflashDecodeUtils (upstream has DFlash2 proposalLen) ; llmRuntimeUtils.h (+reasoning budget, presence penalty upstream per Request) ; managedKVCacheRequest.h (fork SWA continuation + hybrid endpoint methods -> context-cache stage) ; modelArtifacts.cpp (EDGELLM_SHARE_DRAFT_WEIGHTS -> after externalWeightManager). Rejects in merge-deferred/rej/.
- 1-reject batch: dflashDecodeUtils (upstream has DFlash2 proposalLen); llmRuntimeUtils.h (+reasoning budget; presence penalty is upstream per Request); managedKVCacheRequest.h (fork SWA continuation + hybrid endpoint methods -> context-cache stage); modelArtifacts.cpp (EDGELLM_SHARE_DRAFT_WEIGHTS -> after externalWeightManager). Rejects in merge-deferred/rej/.
- parked (upstream version, fork rejects in merge-deferred/rej): gemma4EmbeddingPreprocessor.h (INT8 PLE), boundedSwaKVPageManager.h (chunked-prefill continuation, verify endpoints), contextCacheConfig.h/Metrics.h/reusePlan.h (host tier, superseded records, hybrid shared prefix). decodingInferenceContext.cpp: fork presence/reasoning-budget resets kept.
- batch 3: dropped (upstream equivalent): SWA util test scales, gdnTreeChunk stateIndices. Parked: GDN plugin treeScratchRows, hybridCacheManager SWA head-dim groups, cacheRecord/evictionPlanner host tier, specReuseContract draft KV ring, layerDebugger growable-pool copy.
- batch 4: KVCacheManager::Config + fork fields (kvSharingDonors, initialMappedTokens, packedV, ringPages); engine config kvCacheVPacked; weight-sharing API declared (impl in externalWeightManager.cpp); XQA INT8 decode tests parked (merge-deferred/rej, re-add with the INT8 XQA work); hybrid coordinator test + coordinator.h parked (context cache).
- CONTEXT-CACHE STAGE: took upstream for the files above; fork diffs in merge-deferred/ctxcache/ (host KV tier, pinned host snapshots, superseded records, hybrid MTP divergence checkpoints, plain-hybrid tail checkpoint, bounded-SWA chunked-prefill continuation).
- exec: upstream moved TRT execution to exec/trtEngineExecutor.cpp. Took upstream engineExecutor/tensorRegistry. To port (merge-deferred/exec): skip unchanged bindings between steps (a99a2e1, perf), release expert-cache memory so KV can grow (610ea34, MoE CPU-miss).
- DECODER POLICY (decided while merging dflashDecoder): upstream now has general penalties in verify
  (applyPenaltiesVerify: presence/frequency/repetition), guided decoding for drafts, and chunked prefill for every
  decoder (prefillSeatedChunk). Fork's per-decoder presence-penalty and chunked-prefill plumbing (supportsChunkedPrefill,
  absorbPrefillPass, needsPerPassDraftUpdate, prefillLastPassLength) is DROPPED in favour of upstream's. Fork features
  ported into decoders: hard reasoning budget (all decoders), MTP lookup drafting (CyberTiel), DFlash2 UBTree + debug
  dumps. applyV2RequestControls must become budget-only (upstream applies the presence penalty already).
- dflashDecoder/dflashV2Stages = upstream + applyV2ReasoningBudget (budget-only). Fork DFlash2 DDTree dropped (upstream DDTree), UBTree/bigram tree + EDGELLM_DFLASH2_DUMP to re-port (fork dflashV2Stages diff in git history 0f52705..feat/qwen4).
- mtpDecoder = upstream + fork lookup windows (EDGELLM_MTP_LOOKUP*), chain sample-then-compare verify (supportsLosslessSampling in chain), reasoning budget, per-round stats. Dropped: Qwen4 n-gram/4H width (ours), presence (upstream penalties), chunked-prefill/hybrid endpoint hooks (upstream). Parked: EDGELLM_MTP_CHECK_CHAIN_COMMIT, EDGELLM_DUMP_DRAFT_KV_AMAX, packed-V commit skip (K8V4 port).
- GEMMA4 MTP (Gemma 4 app features) PARKED: gemma4MTPDecoder.{h,cpp}, ddtreeKernels.cu, ddtreeKernelTests.cu = upstream.
  To port with tests on the Gemma 4 engines (merge-deferred/gemma4mtp/): suffix-cache chain merged into the verify
  tree (06bc3dc, EDGELLM_MTP_SUFFIX*), suffix prompt index (ccda699), sparse assistant logits in the tree builder
  (e0c42fb, logitTokenIds), per-round verify size (95b0039 EDGELLM_MTP_VERIFY_SMALL), path-length caps (009e66e).
  Bounded SWA under tree verify (3203e24) and chunked prefill (fe561b9) are upstream features now.
- tests/python-unittests conflicts = upstream; fork test diffs in merge-deferred/tests/ (re-add with their features).
- ATTENTION/KV SUBSYSTEM = upstream (attentionPlugin, applyRopeWriteKV, FMHA runner). KV QUANT PORT PARKED (merge-deferred/kvquant/): INT8 KV cache (symmetric codes; upstream reads kINT8 pools as FP8 bytes), packed K8V4 (XQA side already ported), native INT8 paged prefill + INT8 QK, fork paged sinks (upstream has its own), XQA multi-block (upstream has its own), contiguous-query SWA. Merged branch cannot replace dev for INT8/K8V4 engines until this lands. kvCacheManager.cpp = fork (growable KV on demand, packed V, ring) + upstream SWA sizing/FP8/clear().
- GDN: plugin = upstream + fork tensor-core chunked prefill on sm_80-89 (EDGELLM_GDN_CHUNK_PREFILL, default on). Parked (merge-deferred/gdn): tree scratch rows, causal conv prefill 2-channel/thread perf (a322d64), GDN tree replay-commit/verify-prep kernel perf (b725cc4, 567f2c8, 36a9026, 5fce2b6, f937812).
- configs/registry: ported kv_cache_v_packed parse; parked UBTree parse/checks, hybrid-MTP reuse, gemma4 bounded donor read, gdn tree scratch rows, draft KV ring. sharedResources: growable KV (EDGELLM_KV_INITIAL_TOKENS, EDGELLM_DRAFT_KV_GROWABLE) ported via explicit Config assignments.
- gemma4EmbeddingPreprocessor (INT8 PLE table), externalWeightManager (EDGELLM_SHARE_DRAFT_WEIGHTS), kvCacheManagerPagedPoolTest = upstream; fork diffs in merge-deferred/rej/*.fork.diff.
- llmRankRuntime = upstream + reasoning budget (makeReasoningBudget), live spec stats (recordLiveRound), MTP chain
  sampling workspace. PARKED with the context-cache stage: growable KV runtime (ensureTokens per request, expert-cache
  release/regrow, KV trim; EDGELLM_KV_INITIAL_TOKENS is ignored with a warning until then), memory metrics at request
  boundaries, hybrid plain/MTP prefix reuse, SWA host prefix cache (merge-deferred/rej/llmRankRuntime.reapplied.*).
- Our Qwen4 runtime n-gram preprocessor + tests removed (upstream qwen4ExpNgramPreprocessor).
## STATE 2026-12-05 ~12:10: all conflicts resolved (0 unmerged). Next: compile, fix errors (DataType renames, parked refs),
## pyflakes, unit tests, then Qwen4 via upstream qwen4_exp ONNX path with streamed INT4 experts + mixer plugin.
## STATE 2026-12-05 ~12:30 (before compaction)
- Branch merge/upstream-0.12.1: 7f77419 merge, 93a069d qwen4_exp streamed experts + HC plugin, + compile-fix commit below.
- Build running: qwen4/build_merge.sh (make -k -j4, log qwen4/build_merge.log), monitor every 5 min. Fixed so far: duplicate
  vData in decoderXQARunner.h, hybridCacheManager.{h,cpp} -> upstream (fork SWA head-dim groups parked), nvinfer1::DataType ->
  trt_edgellm::DataType in embeddingKernels.cu, ubtreeKernels.cu, moeMarlinAffine.cu, sampling.cu.
- Expected until CuTe artifacts are regenerated: cuteDslGDNRunner.cpp gdn_decode_mtp_cache state_indices (fork kernel variant).
- Next: when MAKE_EXIT appears, rerun build_merge.sh (picks up fixes), fix remaining errors; then qwen4/cutedsl_merge.sh
  (regenerate sm_87 artifacts: fork GDN prefill+varlen, W4A8, QSA sm_87), rebuild; then Qwen4: assemble ckpt_up exists
  (GPTQ + n-gram table linked), export with EDGELLM_STREAM_INT4_MOE=1 EDGELLM_QWEN4_HC_PLUGIN=1 via merged onnx.cli
  (python3 -S, PYTHONPATH=/work/edge-llm-merge:...), llm_build, smoke, KL vs kl/ref_fp32.pt, speed vs engine_256k_hc.

## POLICY 2026-12-05 ~12:30 (user): "parked" = PENDING PORT. Every parked item above will be ported (one by one, after
  Qwen4 runs on the merged tree); none is dropped. UBTree is required for Qwen3.8 (CyberTiel). Only items marked
  "dropped (upstream equivalent)" stay dropped.
- ubtreeKernels.cu: dense INT8 ancestorMask output removed (e370adb); upstream DDTreeBuildOutputs carries only the packed
  mask and no fork runtime path read the dense one. The UBTree port must wire the packed mask into upstream DFlash2 verify.
- compile pass 2 (12:30-): LLMRankRuntime::getMemoryMetrics() is a stub (valid=false) until the context-cache/growable-KV
  port (refreshMemoryMetrics in fork llmRankRuntime.cpp:1009). MTP lookup rounds now also widen maxPathLength (upstream
  verify caps accepted paths by it) and clamp the window by maxAcceptedTokensPerRound() (accept buffer size).
  gatherPagedKVToSplit has a bool isFp8 overload for upstream callers. guidedDecoder counts blanked pieces.
- contextCache/{cacheRecord.cpp, contextCacheTypes.h, resourcePools.{h,cpp}, reusePlan.cpp}: fork hunks had auto-merged
  (no conflict) into the upstream files -> reverted to upstream; fork hunks saved as
  merge-deferred/ctxcache/*.automerged-fork.diff (host tier demote/promote, lowest-first pools, ringed draft KV, shared
  record prefix) for the context-cache port.
- GDN plugin: the fork TC chunked-prefill hunk had landed in upstream's new enqueueDecodeRows; moved back into the padded
  enqueue before runner.run. Upstream's compact/packed-varlen prefill path (enqueueCompact) does NOT use the fork chunk
  kernel yet -> GDN perf port: check which path Qwen4/Qwen3.8 prefill takes and wire the chunk kernel there.
- tests (pass 3): fork-only tests of pending ports moved to merge-deferred/tests/ (pagedInt8, attentionPluginKvFormat,
  ringDraftCoordinator, hostKvIndex/PageStore, mambaScratchRows, externalWeightManager); upstream test files the fork had
  modified for pending ports restored to upstream, fork diffs saved there (*.fork.diff: ropeWriteKv, contextCache
  Deployment/HybridCoordinator/Manager/hybridSnapshotStorage/resourcePools/reusePlan). Fixed for ported features: sampling,
  dflash2TreeAccept, xqaJitSerialization (trt_edgellm::DataType), decoderUtils (spec renames), mtpDecoder
  (kDefaultRowToken), kvCacheManager Grow/PackedV, GDN plugin test (nvinfer1::DataType). Mock dropGraphs removed
  (fork engineExecutor API; return with the growable-KV port).
- CUDA tests: xqaAttentionDecoding/xqaTreeAttentionDecoding/gdnTreeChunkKernel -> upstream (fork diffs in
  merge-deferred/tests: XQA INT8/INT4/multi-block cases return with the KV-quant port); xqaPackedVDecodingTest (KV quant)
  and ubtreeKernelsTests (UBTree) moved to merge-deferred/tests; int4Fp16GemmCuteDsl sweep passes groupSize 128.
- qwen3_5 GDN module: fork-Qwen4 string output_gate_act removed (upstream ACT2FN[output_gate_type]).

## Qwen4 on the merged tree, 2026-12-05 13:00-13:30 (findings)
- Build complete (core, plugin, pybind, llm_build/inference/bench); unit-test targets pending one rebuild.
- ckpt_up lacked ple_embedding.layer_multipliers (link_ngram.py only took "ngram" keys) -> hard-linked from fp8.
- Upstream loader bug (GPTQ checkpoints): _normalize_compressed_gptq_tensor renamed EVERY *.weight_scale to *.scales,
  incl. the scalar FP8 n-gram table scale -> buffer stayed 0 -> TRT "Scale coefficients must all be positive".
  Fixed (5c47c35): scalar weight_scale keeps its name.
- QSA sparse attention gated to Blackwell (isQsaSm). The kernels are Ampere-class (m16n8k16, cp.async); sm_87 AOT
  build passes qsa_sparse_gqa.py FP32 checks on Orin with Qwen4 geometry (Hq16 Hkv2 D256, pool 384): chunk prefill
  past 3000 + 512 max_abs 2.9e-5; decode 4 steps @4k 4.4e-5; sparse prefill 2500 3.5e-4. SM87 allowed (3797d30).
- Pre-Blackwell TRT: "INT8 and FP8 mixed precision only with kSTRONGLY_TYPED on Blackwell+" (FP8 n-gram DQ next to INT8
  GEMM weights). EDGELLM_NGRAM_POOL_F16=1 (3f35fa4): F16 pool, runtime converts FP8 rows x scale at fill.
- n-gram table 20.5 GB FP8 -> must run --ple-residency cached (default resident cannot fit 30 GB).
- Expert sidecar reuse (EDGELLM_INT4_MOE_SIDECAR_REUSE, b554413): verified header + layers 0/39 bytes, hard link.

## STATE 2026-12-05 ~13:31 (before compaction)
- Branch merge/upstream-0.12.1 at 3f35fa4 (+ log commits), local only. Build complete; unit-test targets need one
  rebuild (fixed sources, not yet compiled) -> then run unitTests (incl. qsaIndexer tests on SM87).
- RUNNING: qwen4/merge_qwen4.sh (docker exec -d edgellm-dev; log qwen4/merge_qwen4.log; memlog_merge.txt): export
  onnx_merge (EDGELLM_NGRAM_POOL_F16=1 STREAM_INT4_MOE=1 QWEN4_HC_PLUGIN=1 SIDECAR_REUSE) -> llm_build engine_merge_256k
  (256k KV, maxInputLen 4096) -> smoke chat.json with --ple-residency cached --ple-cache-slots 1048576.
  Monitor b88xa0bk4 (stages/errors/OOM). SKIP_EXPORT=1 reruns only build+smoke.
- NEXT: if build fails, read log after STAGE_EXPORT_EXIT. After smoke OK: python3 qwen4/zero_inits.py
  onnx_merge/llm/model.onnx (all-zero initializers = unloaded weights); then qwen4/merge_qwen4_vision.sh (user asked
  for vision: export from /work/qwen4/fp8 --skip-llm, visual_build engine_merge_vis, smoke smoke/vision.json with
  shapes.png); then KL vs kl/ref_fp32.pt, same-session speed vs engine_256k_hc (fork engine), agentic checks, MTP.
- Disk ~9 GB free. Pending user questions: push fork commits; earlyoom restore. Never delete without OK.

### 2026-12-05 16:45 — Qwen4 256k engine OOM at runtime init (merged tree)
- engine_merge_256k built OK (2 min). Smoke: `cudaMalloc(&data, memoryCapacity): out of memory` after GuidedDecoder init.
- Upstream allocates the full KV pool up front: 10 attention layers x 262144 x FP16 = 7680 MiB, on top of
  16.6 GB streamed INT4 experts + 1.86 GB engine + 1.0 GB embedding. The fork ran 256k via growable KV (+ memory guard).
- => 256k on Qwen4 is blocked on PENDING PORT #1 (growable KV / context cache); KV quant (#2) would also halve it.
- Interim: engine_merge_64k (--maxKVCacheCapacity 65536, ~1.9 GB KV) for smoke / KL / speed.
- Build warning: causal_conv1d 'n0_16' has no compact path on SM87 -> engine runs without compact steps (GDN/conv port #4).
- merge_qwen4.sh now takes KVCAP / ENGINE / SMOKE_FLAGS env.

### 2026-12-05 17:00 — Qwen4 text smoke PASSES on the merged tree (engine_merge_64k)
- First 64k run failed: `launchPleScatterConvert: named symbol not found`. compute-sanitizer: cuLibraryGetKernel NOT_FOUND
  for the new FP8 instantiation. Cause: libedgellmApplicationSupport.a carried its own cmake_device_link.o that device-
  linked all of libedgellmCore.a (11:50) but only depended on its 7 host objects -> stale; the executables loaded that
  stale device code. Any Core kernel changed after the first build ran STALE in llm_inference/llm_bench until now.
  Fix da583ac: CUDA_RESOLVE_DEVICE_SYMBOLS OFF on edgellmApplicationSupport. Verified: FP8 kernel in the exe fatbin.
  (Check whether upstream has the same bug before relying on any earlier merged-tree app run.)
- Smoke: "17 × 23 = **391**"; "De hoofdstad van België is Brussel." (chat.json, 2 requests, exit 0).
- zero_inits on onnx_merge/llm: 1109 initializers, 31 all-zero = the GDN/PLE conv1d.bias placeholders (checkpoint has
  no conv1d.bias keys) -> no unloaded weights.
- Vision: 446.6M BF16 params; pipeline started 16:52 with the 64k LLM engine. Disk 3.0 GB free before it.

### 2026-12-05 17:10 — Qwen4 VISION works on the merged tree
- Export (fp8 release ckpt, --skip-llm) + visual_build OK (vision tower 446.6M BF16, ONNX 0.9 GB, no zero weights).
- First smoke described "four rectangles in a 2x2 grid on white, number 0" for smoke/shapes.png (red circle, yellow
  square, "42" on blue). Ruled out: ViT attention (test_vit_attention_plugin head72 + ragged: 8 passed on SM87),
  preprocessing (mean/std read from preprocessor_config, 640x480 -> 300 tokens).
- Cause: LLM exported from ckpt_up (text-only config, qwen4_moe_text) -> no image_token_id in the LLM engine config ->
  runtime imageTokenId=-1 -> vision features never spliced, MRoPE 1-D.
- Fixes: (1) merge_qwen4.sh copies image/video/vision_start/vision_end ids from fp8/config.json into
  onnx_merge/llm/config.json after export; onnx_merge + engine_merge_{64k,256k} config.json patched (backups in
  qwen4/meta/*.before-mm-ids.json). (2) commit <this>: runtime refuses a vision engine when image_token_id is
  missing (and audio likewise). Negative test: init fails with the message; positive: correct description.
- Result (sampled, T=0.6): "solid blue background ... red circle ... left ... yellow square ... right ... number 42
  in white below". Memory: 64k LLM + vision engine run together fine.
- NOTE: the chat template defaults to "Reasoning effort is set to off" — KL/speed/agentic runs must set thinking ON.

### 2026-12-05 17:05 — PROTOCOL ERROR found in earlier Qwen4 "thinking" runs
- prof/think.json (used by eval_mtp.sh 'think' runs, 12-05 morning) had no "enable_thinking": the request parser
  defaults it to false -> the template rendered "Reasoning effort is set to off" + empty <think></think>.
  So the earlier plain/MTP "thinking-on" speed numbers were THINKING-OFF. Those numbers must be relabelled/redone.
- New prof/think_on.json = think.json + "enable_thinking": true. Same-session A/B (eval_ab_merge.sh) started 17:02.

### 2026-12-05 17:35 — growable KV ported; chunked prefill finding (CORRECTION of merge decision)
- 3265e4e + session hook: growable KV runtime (ensureKvForRequest in beginGeneration and RankRuntimeSession::admitSequence).
  engine_merge_256k (now also engine_merge_256k_c) starts with 480 MiB KV (EDGELLM_KV_INITIAL_TOKENS=16384); smoke OK.
- Dilated causal conv compact kernel (plain CUDA, any SM): all 61 layers reserve the compact workspace; conv plugin tests
  64 passed (10 new dilated compact cases). engine_merge_64k deleted (user OK 17:20).
- CORRECTION: upstream "chunked prefill" (prefillSeatedChunk / IFB mixed steps) only splits a prompt of <= maxInputLen
  tokens across mixed steps (needs maxBatchSize >= 2). Every path rejects a prompt longer than maxInputLen
  (runtimeSession.cpp:571, setUpForPrefillExecution). The fork's chunked prefill (prompt > maxInputLen in passes:
  canChunkPrefill/runChunkedPrefill, fork llmRankRuntime.cpp:3721+) was DROPPED in the merge as "upstream equivalent" —
  wrong. It is PENDING PORT (blocks 256k agentic use: needle 8k/100k rejected). Next task.
- Container: pip installed nanobind-backend==1.0.0 (upstream-documented dep of _edgellm_runtime).

## STATE 2026-12-05 17:45 (before compaction)
- Branch merge/upstream-0.12.1 (local, not pushed), HEAD 0ece9cf. Today's merged-tree commits: da583ac (no device link in
  ApplicationSupport), 4f1d620 (refuse vision engine without image_token_id), 3265e4e (growable KV runtime + dilated conv
  compact kernel), session KV hook, 0ece9cf (long-prompt chunked prefill restored).
- Qwen4 on merged tree WORKS: text, vision (engine_merge_vis), KL = fork (METRICS 290), 256k with growable KV + chunked
  prefill, needle at 10k/139k (METRICS 291). Decode ~10% slower than fork (29.3 vs 26.7 ms/tok, thinking on) — not profiled.
- Engines: engine_merge_256k_c (CURRENT: compact conv), engine_merge_256k (older, no compact; deletable with OK),
  engine_merge_vis, fork engine_256k_hc. Disk ~2 GB free. Run env: EDGELLM_KV_INITIAL_TOKENS=16384
  EDGELLM_KV_MEM_RESERVE_MB=1800, --ple-residency cached --ple-cache-slots 1048576, EDGELLM_PLUGIN_PATH=.../build/lib/...
- Scripts: qwen4/merge_qwen4.sh (KVCAP/ENGINE/SKIP_EXPORT env; injects mm token ids), merge_qwen4_vision.sh,
  eval_ab_merge.sh (KL + thinking-on speed A/B), ifb_needle.py (RequestEngine driver), smoke/needle_{8k,100k}.json,
  prof/think_on.json (enable_thinking TRUE — the old think.json ran thinking OFF; METRICS 288 corrected).
- NEXT: (1) unit-test targets rebuild + run (disk); (2) chunked prefill in the session/IFB path + MTP per-pass draft;
  (3) port #1 rest: context cache + growable KV + memory metrics + hybrid reuse (merge-deferred/ctxcache), then the
  agentic server checks — upstream server is checkpoint-direct, so drive RequestEngine directly or adapt;
  (4) profile the decode gap (GDN/conv perf port #4); then KV quant, Gemma4 MTP, UBTree, small items, CyberTiel.
- Open for user: push fork commits; restore earlyoom.

### 2026-12-05 17:05 (container clock) — unit tests on the merged tree; cleanup
- Disk cleanup (user OK): deleted engine_merge_256k (2.7 GB real; du showed 19 GB apparent), fastbuild/build,
  edge-llm-ink/build, edge-llm-up/build. Free 1.2 -> 5.4 GB.
- Built + ran (Orin SM87): RuntimeState 175/175, Runtime 1262 pass, Scheduler 67/67, Plugins 46 pass + 8 skip,
  KernelsMisc 590 pass + 20 skip (Blackwell-only etc.). Not built: Common, MultiStage, VisionDataParallel,
  ContextCache, KernelsAttention/Moe/W2A16/Speculative, CuteDsl, examples, pi05/gr00t.
- Failures found and fixed (9d91f51):
  * RejectsMixedReducedKVCacheCapacities: my conflict resolution had put EXPECT_NO_THROW; upstream+fork expect a throw.
  * gdn_tree_scratch_rows parse dropped in the merge (3 tests) — restored. NOTE: nothing consumes it in the merged
    tree; upstream sizes tree-verify rows per seq_len (gdnTreeVerifyRowBytes). Reconcile in PENDING PORT #5.
  * MTP chunked prefill (fork test): ported per-pass draft prefill (DecodingInferenceContext::draftPrefillPerPass).
    Not yet run on a real Qwen4 MTP engine (none built on the merged tree).
  * Upstream MtpChainJumpForward "GrantsJumpForwardToANonGreedyRequestItDecodesGreedily": premise is upstream's
    greedy-only MTP; the fork's chain MTP is lossless-sampled, so the request keeps sampling and jump-forward is
    refused (as for DSpark). Test replaced by RefusesJumpForwardToANonGreedyRequestItKeeps.
  * Link errors: gdnLinearReplayCommitBatched + gdnTreeScratchBytes declared, never defined -> ported from the fork;
    GDNCuteDsl.MTPDecode* (exercise the linear replay) pass. Plugin tree_scratch_rows tests skip until the attribute
    returns (PENDING PORT #5).
  * KvCacheManagerGrowTest.RepeatedGrowShrinkCyclesLeakNothing failed once while a parallel compile ran (cudaMemGetInfo
    is system memory on Orin); passes alone and in the sequential rerun.
- Regression after rebuild: needle_8k on engine_merge_256k_c (EDGELLM_KV_INITIAL_TOKENS=16384) -> 'ZEEPAARD-7413',
  3 passes, KV 480 MiB. (Without the env the pool is 7680 MiB and init OOMs — growable KV is opt-in via that env.)

### 2026-12-05 17:23 (container clock) — long prompts on the session / RequestEngine path (3466e26)
- Batch-1 engines resolve auto -> prefillFirst, single-cohort ("compact steps ... need maxBatchSize >= 2"), so the
  session's whole-prompt context step (prefillSlotInPlace) now chunks like the blocking path; compact sessions are
  admitted and the planner chunks them. Refusal stays for context-cache leases, captures, speculative, media.
- RequestEngine on engine_merge_256k_c: needle 10,304 tok 11.7 s, 139,416 tok 264.2 s end to end, both found.
  Unit tests: Runtime 1264, Scheduler 67, RuntimeState 175 all pass (2 new chunking tests, vanilla + hybrid).
- Still open on this path: MTP (seatRow drafts the whole prompt) and media prompts > S_in.

## STATE 2026-12-05 17:25 (container clock)
- HEAD 3466e26 (local, not pushed). Disk 5.3 GB free.
- NEXT: (b) Qwen4 MTP engine on the merged tree to run the per-pass draft
  for real (task 6); (c) port #1 rest: context cache + growable KV + memory metrics + hybrid reuse, then agentic
  checks; (d) decode gap profile (port #4); then KV quant, Gemma4 MTP, UBTree (#5, incl. tree_scratch_rows), small
  items, CyberTiel. Remaining unit-test groups when relevant.
- Open for user: push fork commits; restore earlyoom.

### 2026-12-05 ~17:35 (container clock) — pushed; MTP on the merged tree started
- User OK: pushed feat/qwen4 and merge/upstream-0.12.1 to fork (new branches, tracking). Notes scrubbed of the private
  app's repo name first (6a1bf9d; earlier commits in history still mention it by name, no link).
- User OK: deleted fork exports onnx_hc + onnx_mtp (engines engine_256k_hc / engine_mtp kept). merge_qwen4.sh sidecar
  reuse now points at onnx_merge/llm/external_int4_moe_weights.safetensors (same inode). Free 11 GB.
- ckpt_up_mtp = ckpt_up hard links + gptq_mtp experts + 29 FP16 mtp.* tensors (mk_ckpt_up_mtp.py). Pipeline
  merge_qwen4_mtp.sh: export --mtp -> onnx_merge_mtp, engine_merge_mtp (verify 4 / draft 4), smoke chat + needle_8k.

## 2026-12-06 — dev sync (branch merge/dev-sync, b556c13): fork dev 58273e6 + SenseNova-Loop (edge-llm-ink e801a5d, 518f85d)
User 2026-12-06: finish all ports before dev / PoC ("i guess finish ports"). The merged tree branched from dev at 65cfd67 and
lacked 87 dev commits (Inkling 2 line, DFlash2 drafter perf, INT8 mma GEMM, MoE decode routing 5181191/4dfcf45) plus the
local-only SenseNova-Loop family. 40 conflicted files, all resolved:
- Moved files (upstream experimental/* -> tensorrt_edgellm/*): dev edits re-applied by hand (server parser choices "inkling",
  prepare_gated_int4_weights group_size, cli EDGELLM_BUILD_SPEC_ROLE, dflash2 looped-tap limit, inkling2_attention appended
  to functional/attention.py). Model packages inkling2/, sensenova_loop/ git-mv'd into tensorrt_edgellm/builder/models
  (relative imports, registry entries merged).
- Builder: Inkling kv_bounded_entries -> upstream per-layer capacities (builder profiles; runtime_config legacy
  kv_layer_configs + dense layers table); ragged: no table/mode pairing check (Inkling passes the table only);
  backend affine INT4 (SenseNova AWQ zero points) on upstream checkpoint_parameter; linear fast GEMV paths kept;
  int4_moe = upstream activation_type + dev softcap/NVFP4/route_bias/prefetch; nvfp4_a16_moe weight_bindings + softcap.
- C++: FMHA INT8 paged runner (KV-quant port pieces from dev, types renamed); engine config inklingVerifyTokens +
  specTapBound with upstream's layer table; SWA mode binding INT8 or INT32; vanilla decoder: upstream rewrite + dev chain
  verification members; NVFP4-A16 MoE: GeGLU (upstream) + softcap SwiGLU (dev); int4MoePlugin: dev decode routing
  (<= 128 experts, zeroes Marlin locks) first, this branch's wide fused routing (+ top-k, <= 1024 experts) when dev's
  cannot run (Qwen4/CyberTiel 256 experts); context cache deployment swaConfig + multiTokenDecodeSteps.
- PENDING PORTS created by this sync (merge-deferred/): host-resident external/checkpoint weights (EDGELLM_HOST_*_WEIGHTS,
  dGPU; externalWeightManager refactored upstream), memory metrics + host SWA prefix cache + KV trim/shrink + expert-cache
  growth (llmRankRuntime dev file in merge-deferred/port1/; joins port #1), MambaCacheManager conv-only scatter (upstream
  deleted the manager; Inkling chain verify), NVFP4-A16 softcap test cases (test restructured upstream), pybind memory
  fields (stats page; nanobind exposes none).
