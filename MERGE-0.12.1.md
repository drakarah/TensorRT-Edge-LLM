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
  upstream's bounded SWA manager in the C++ stage (slim-gemma4-orin depends on it).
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
- GEMMA4 MTP (slim-gemma4-orin features) PARKED: gemma4MTPDecoder.{h,cpp}, ddtreeKernels.cu, ddtreeKernelTests.cu = upstream.
  To port with tests on the slim-gemma4 engines (merge-deferred/gemma4mtp/): suffix-cache chain merged into the verify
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
