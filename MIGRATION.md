# ASTRO BOT Mesh Mode 4 + Debris Dissolve Migration to v2.0 RC3

Migration of `psm-meshdissolve` (36 non-merge commits since merge-base `5ea19262`) onto the v2.0 RC3 Kyty tree (`psm-v2rc3` HEAD `2d7fca531`, `src/graphics/psm` + `tests/psm`) and the ASTRO BOT profile (`v2rc3-nps5`, `games/PPSA21567/game.tsv`).

- **Applied**: 15 commits (13 **REQUIRED**, 2 **OPTIONAL-SAFE** needed structurally by `0030`/`0031`).
- **Skipped**: 21 commits (**EXCLUDE**).
- **Default-off invariant**: Every migrated switch defaults to off/0 in code (`NPS5_PSM_NATIVE_MESH_INDIRECT=0`, `NPS5_PSM_MESH_SAFE=0`, `NPS5_PSM_DISSOLVE=0`, `NPS5_PSM_DISSOLVE_LOWRES=0`, `NPS5_PSM_DISSOLVE_STRIDE=0`, `NPS5_PSM_DISSOLVE_ALWAYS=0`, `NPS5_PSM_DISSOLVE_TAIL=0`, `NPS5_PSM_MESH_BYPASS=0`, `NPS5_PSM_MESH_DISSOLVE=0`).
- **Scope**: Metal (`psm`) renderer only. Vulkan path and all other titles are untouched.

---

## 1. Commit Classification (all 36 patches, oldest to newest)

*(Note: `commits.txt` lists 38 entries including two merge commits `2ac452812` and `2d102f51b`; `patches/` contains the 36 non-merge commits.)*

| # | SHA | Class | Action | Files Touched | Reason / Symbol Dependencies |
|---|---|---|---|---|---|
| 0001 | `5b19c0fa9` | **REQUIRED** | **KEEP** | `psm_settings.h`, `psm_settings_test.cpp` | Adds `MeshSafeAsked()`, forces `FrameWords::done` for delayed mesh mode, and allows `NPS5_PSM_PLAY=1` to keep safe mesh indirect mode. Directly extended by `0015` for mode 4. |
| 0002 | `dfd957ce3` | **REQUIRED** | **KEEP** | `psm_draw.mm`, `psm_records.h`, `psm_records_test.cpp` | Changes `Records::Start` default pause to 2000 ms (`NPS5_PSM_MESH_START_MS`) and adds `Start::Gap()`. Directly depended on by `0006` and `0007`. |
| 0003 | `687286607` | **EXCLUDE** | **SKIP** | `psm_device.mm` | Unrelated `NPS5_PSM_FRAME_STALL_MS` stall watch (explicitly "never" in `v2final`). No symbol dependency from kept commits (only a 1-line context adjacency in `0015` `psm_device.mm`). |
| 0004 | `f9fc77c0f` | **EXCLUDE** | **SKIP** | `psm_device.mm` | Stall watch `_NSGetEnviron` fix; depends only on `0003`. |
| 0005 | `5325515a8` | **EXCLUDE** | **SKIP** | `psm_device.mm` | Stall watch guard folder creation; depends only on `0003`. |
| 0006 | `dfe070bb9` | **REQUIRED** | **KEEP** | `tests/psm/conf/conf_meshsafe_test.mm` | Sets `NPS5_PSM_MESH_START_MS=250` in `conf_meshsafe_test` so existing safe-mesh conformance cases pass after `0002`. |
| 0007 | `f87f2e533` | **REQUIRED** | **KEEP** | `psm_draw.mm`, `psm_records.h`, `psm_records_test.cpp` | Adds `NPS5_PSM_MESH_HOLD`, `Records::HoldFrames()`, `Records::HoldAt()`, `HoldDefault`/`HoldLeast`/`HoldLead`. Referenced by `0015` (`psm_draw_util_test.cpp` calls `Records::HoldAt`) and `0016` (`conf_mesh4_test.mm` uses `NPS5_PSM_MESH_HOLD`). |
| 0008 | `ce1d73f91` | **REQUIRED** | **KEEP** | `psm_draw.mm`, `psm_draw_util.h`, `psm_pipeline.mm`, `psm_shader.h`, `psm_shader.mm`, `psm_draw_util_test.cpp` | Adds `NPS5_PSM_MESH_STEADY`, `SteadyRecord()`, `StaleRecord`, and saturating `PendingCount()`. Referenced by `0015` (`psm_draw_util_test.cpp` calls `SteadyRecord` / `StaleRecord::Cpu`) and `0016` (`conf_mesh4_test.mm`). |
| 0009 | `31ba6298f` | **EXCLUDE** | **SKIP** | `window.cpp`, `snapKey.h`, `SnapKeyTests.cpp` | Unrelated snapkey hotkeys/toast; outside `src/graphics/psm`. |
| 0010 | `3496f1ac4` | **EXCLUDE** | **SKIP** | `CMakeLists.txt`, `psm_device.mm`, `psm_foliage.h`, `psm_foliage_counts.h`, `PsmFoliageCountsTests.cpp` | Unrelated foliage draw counter diag. |
| 0011 | `2d5c6716c` | **EXCLUDE** | **SKIP** | `psm_device.mm`, `psm_foliage.h`, `psm_foliage_counts.h`, `PsmFoliageCountsTests.cpp` | Unrelated `NPS5_PSM_FOLIAGE_STAGES` diag. |
| 0012 | `4b2e2b48f` | **EXCLUDE** | **SKIP** | `CMakeLists.txt`, `host_gpu/renderer/feedbackStore.h`, `foliageLever.*`, `psm_draw.mm`, `psm_foliage.h`, `FeedbackStoreTests.cpp` | Unrelated foliage feedback-store detector; also touches Vulkan/host_gpu files. |
| 0013 | `466c9802f` | **EXCLUDE** | **SKIP** | `psm_foliage.h` | Unrelated foliage detector follow-up. |
| 0014 | `abf8fb912` | **EXCLUDE** | **SKIP** | `window.cpp`, `snapKey.h`, `SnapKeyTests.cpp` | Unrelated snapkey toast; outside `src/graphics/psm`. |
| 0015 | `f929e452e` | **REQUIRED** | **KEEP** | `psm_compute.h`, `psm_device.mm`, `psm_draw.mm`, `psm_draw_util.h`, `psm_ngg.h`, `psm_ngg.mm`, `psm_records.h`, `psm_records.mm`, `psm_settings.h`, `psm_sync.mm`, `conf/conf_mesh4_test.mm`, `psm_compute_test.mm`, `psm_draw_util_test.cpp`, `psm_ngg_test.mm`, `psm_settings_test.cpp` | Core mesh mode 4 (`NPS5_PSM_NATIVE_MESH_INDIRECT=4`, `NPS5_PSM_MESH_PROVE`, same-frame GPU conversion with per-site prove-then-trust, `clamp_first` bounds check, `PrebuildMeshKernels()`, `Records::Prebuild()`, `Compute::ExpectBuiltin`/`MarkBuiltinsReady`). Default 0. |
| 0016 | `76f6aa489` | **REQUIRED** | **KEEP** | `tests/psm/conf/conf_mesh4_test.mm` | Fixes `mesh_record_same_frame` conformance test to run 60 frames first so mode 3 negative control passes its hold. |
| 0017 | `272ccd961` | **REQUIRED** | **KEEP** | `src/graphics/psm/psm_draw.mm` | Mode 4 safety/review fixes: frees check slot without compare when CPU read fails; `static_assert` site key bytes are padding-free. |
| 0018 | `53253ec2f` | **EXCLUDE** | **SKIP** | `psm_draw.mm`, `psm_optime.h`, `psm_program.cpp`, `psm_optime_test.cpp` | Unrelated long-frame `OpTime` diag. |
| 0019 | `56ca54666` | **EXCLUDE** | **SKIP** | `psm_program.cpp` | Unrelated long-frame walk-read diag. |
| 0020 | `0e91b5e12` | **EXCLUDE** | **SKIP** | `psm_memory.mm` | Unrelated `NPS5_PSM_WINDOW_DIAG`. |
| 0021 | `8fe58935b` | **EXCLUDE** | **SKIP** | `psm_device.mm`, `psm_memory.mm` | Unrelated uptime clock on window-burst / long-frame lines. |
| 0022 | `8bc6cd4eb` | **EXCLUDE** | **SKIP** | `psm_memory.mm` | Unrelated `WINDOW_DIAG` MiB/span. |
| 0023 | `f26271d3a` | **EXCLUDE** | **SKIP** | `psm_memory.mm`, `psm_memory_test.mm` | `NPS5_PSM_PREMAP_ALL` — already present in `v2rc3-kyty`. |
| 0024 | `7780663de` | **EXCLUDE** | **SKIP** | `psm_device.mm`, `psm_lat.h`, `psm_lat_test.cpp` | Unrelated `NPS5_PSM_LAT` input-latency diag. |
| 0025 | `6b003fbac` | **EXCLUDE** | **SKIP** | `psm_device.h`, `psm_device.mm`, `psm_draw.mm`, `psm_pass.mm`, `psm_spike.h`, `psm_spike_test.cpp` | Unrelated `NPS5_PSM_SPIKE_GPU_MS` diag. Verified: dissolve commits `0027`–`0033` do **not** call `InSpikeWindow()` or reference `SpikeTrigger` / `psm_spike.h` (only a `#include <cstdlib>/<cstring>` context adjacency in `psm_pass.mm`). |
| 0026 | `45f8878b3` | **EXCLUDE** | **SKIP** | `tests/psm/psm_target_test.mm` | `InSpikeWindow` stub in `psm_target_test.mm`; only needed if `0025` is applied. |
| 0027 | `e9035fd06` | **REQUIRED** | **KEEP** | `psm_dissolve.h`, `psm_draw.mm`, `psm_pass.h`, `psm_pass.mm`, `psm_settings.h`, `psm_dissolve_test.cpp`, `psm_target_test.mm` | Core GPU-time-governed dissolve governor (`NPS5_PSM_DISSOLVE`, `NPS5_PSM_DISSOLVE_MS`, default off), `TimingDissolve`/`HoldDissolve`, and `Device()`/`CommandBuffer()` stubs in `psm_target_test.mm`. |
| 0028 | `3d389cf8c` | **OPTIONAL-SAFE** | **KEEP** | `psm_draw.mm`, `psm_pass.h`, `psm_pass.mm`, `psm_settings.h` | Default-off `NPS5_PSM_DISSOLVE_LOWRES=2|4`. Structurally required by `0030` and `0031`, which build directly on its refactored `DissolvePass`, `DissolveHistory`, `RebindDissolve()`, and `Settings::DissolveSettings`. |
| 0029 | `1e39ae202` | **OPTIONAL-SAFE** | **KEEP** | `psm_dissolve.h`, `psm_dissolve_lowres.h`, `psm_dissolve_test.cpp` | Completes `0028` (default off). Adds `Dissolve::Config`, `Dissolve::Mode`, `psm_dissolve_lowres.h`, and tests directly extended by `0031`. |
| 0030 | `78d23b0bb` | **REQUIRED** | **KEEP** | `psm_pass.mm` | Fixes dissolve GPU counter timer to bracket vertex-start..fragment-end (fragment-only read 0.005 ms). |
| 0031 | `db29cf386` | **REQUIRED** | **KEEP** | `psm_dissolve.h`, `psm_draw.mm`, `psm_pass.h`, `psm_pass.mm`, `psm_settings.h`, `psm_dissolve_test.cpp` | Adds `NPS5_PSM_DISSOLVE_STRIDE`, `NPS5_PSM_DISSOLVE_ALWAYS`, `NPS5_PSM_DISSOLVE_SKIP`, `NPS5_PSM_DISSOLVE_PASSES` on the single governor (default off). |
| 0032 | `7da8547f9` | **REQUIRED** | **KEEP** *(code+tests)* | `psm_dissolve.h`, `psm_draw.mm`, `psm_mesh_bypass.h`, `psm_mesh_dissolve.h`, `psm_mesh_bypass_test.cpp`, `psm_mesh_dissolve_test.cpp` *(doc `docs/psm_mesh_gpu_dissolve.md` omitted)* | Mesh mode 4 dissolve parity (`NPS5_PSM_MESH_DISSOLVE`, `NPS5_PSM_MESH_BYPASS`, default off). `docs/psm_mesh_gpu_dissolve.md` omitted (outside `src/graphics/psm` + `tests/psm` and contains a local worktree path). |
| 0033 | `55ff06bf9` | **REQUIRED** | **KEEP** *(code+tests)* | `psm_dissolve.h`, `psm_draw.mm`, `psm_mesh_dissolve.h`, `psm_dissolve_test.cpp`, `psm_mesh_dissolve_test.cpp` *(root `TAIL.md` omitted)* | Smooth dissolve tail (`NPS5_PSM_DISSOLVE_TAIL`, `NPS5_PSM_DISSOLVE_TAIL_BUDGET`, default off). Root working note `TAIL.md` omitted. |
| 0034 | `94c9a30a8` | **EXCLUDE** | **SKIP** | `WATER.md`, `psm_dissolve_pairs.h`, `psm_draw.mm`, `psm_mesh_dissolve.h`, `psm_dissolve_pairs_test.cpp` | Unrelated `NPS5_PSM_DISSOLVE_PAIRS` (explicitly excluded). |
| 0035 | `4efe9ab40` | **EXCLUDE** | **SKIP** | `WATERSIM.md`, `psm_compute.*`, `psm_device.mm`, `psm_dispatch_stats.h`, `psm_indirect_order.h`, `psm_sync.*`, tests | Unrelated indirect-dispatch stats + looser indirect compute ordering (explicitly excluded). |
| 0036 | `b96bf3453` | **EXCLUDE** | **SKIP** | `tests/psm/psm_compute_test.mm` | `PassOpen()` stub only needed for `0035` (`psm_compute.mm` calling `PassOpen()`). |

---

## 2. Conflicts and Minimal Resolutions

Only 4 context-only conflicts occurred across the 15 applied patches (zero semantic conflicts):

1. **Patch `0001` — `src/graphics/psm/psm_settings.h`**:
   - *Cause*: RC3 already has `{"PPSA34056", PlayBlockViewsFirst},` at the end of `PlayTitles[]` before `};`.
   - *Resolution*: Kept `PlayBlockViewsFirst` intact and inserted `MeshSafeAsked()` and the `PlaySafeWords` guard in `ApplyPlay()` directly below `PlayTitles[]`.
2. **Patch `0015` — `src/graphics/psm/psm_device.mm`**:
   - *Cause*: (a) RC3 includes `graphics/psm/psm_bind.h` between `psm_compute.h` and `psm_cputime.h`; (b) RC3 does not have `StartStallWatch();` (from excluded patch `0003`) between `Early::Init();` and `TextureInit(...)`.
   - *Resolution*: Added `#include "graphics/psm/psm_ngg.h"` after `psm_compute.h`, and inserted the `NPS5_PSM_NATIVE_MESH_INDIRECT == 4` prebuild block + `Compute::MarkBuiltinsReady();` immediately after `Records::Init();` and before `Early::Init();`.
3. **Patch `0015` — `tests/psm/psm_ngg_test.mm`**:
   - *Cause*: RC3 added `mesh_split_*` unit tests before `PSM_TEST_MAIN()`.
   - *Resolution*: Kept all RC3 `mesh_split_*` tests intact and inserted the 4 new mode-4 tests (`first_plus_count_stays_in_the_index_buffer`, `an_indexed_record_without_a_buffer_size_is_not_eligible`, `kernel_and_twin_agree`, `mesh_kernels_are_built_at_start`) immediately before `PSM_TEST_MAIN()`.
4. **Patches `0027` & `0028` — `src/graphics/psm/psm_pass.mm`**:
   - *Cause*: Excluded patch `0025` had added `#include <cstdlib>` and `#include <cstring>` after `#include <cstdio>`.
   - *Resolution*: Added `<memory>`, `<mutex>`, `<optional>`, `<utility>` directly around `<unordered_map>` without pulling in `0025`. All other hunks matched verbatim.

---

## 3. New Files Added

8 new files in `work/opensrc/wt/v2rc3-kyty` (all under `src/graphics/psm/` and `tests/psm/`):

1. `src/graphics/psm/psm_dissolve.h` (`0027`, updated by `0029`, `0031`, `0032`, `0033`)
2. `src/graphics/psm/psm_dissolve_lowres.h` (`0029`)
3. `src/graphics/psm/psm_mesh_bypass.h` (`0032`)
4. `src/graphics/psm/psm_mesh_dissolve.h` (`0032`, updated by `0033`)
5. `tests/psm/conf/conf_mesh4_test.mm` (`0015`, updated by `0016`)
6. `tests/psm/psm_dissolve_test.cpp` (`0027`, updated by `0029`, `0031`, `0033`)
7. `tests/psm/psm_mesh_bypass_test.cpp` (`0032`)
8. `tests/psm/psm_mesh_dissolve_test.cpp` (`0032`, updated by `0033`)

*(Omitted non-code docs from `0032`/`0033`: `docs/psm_mesh_gpu_dissolve.md`, `TAIL.md`.)*

---

## 4. Tests to Run

### Verified locally on the migrated tree (`clang++ -std=c++20`)
- `psm_records_test`: **9 cases, 2993 checks, 0 failures**
- `psm_dissolve_test`: **16 cases, 339306 checks, 0 failures**
- `psm_mesh_bypass_test`: **all tests passed**
- `psm_mesh_dissolve_test`: **all tests passed**

### Full Kyty/psm suites to run on the build host (b1)
1. **Full `psm` unit suite** (`MODE=unit`, expected 81+ passed / 0 failed — RC3 had 78, plus the 3 new unit binaries):
   - Directly touched/new: `psm_settings_test`, `psm_records_test`, `psm_draw_util_test`, `psm_ngg_test`, `psm_compute_test`, `psm_target_test`, `psm_dissolve_test`, `psm_mesh_bypass_test`, `psm_mesh_dissolve_test`
2. **Full `psm` conformance suite** (`MODE=conf`):
   - `conf_mesh4_test` (includes `mesh_record_same_frame` — verify both mode 4 positive path and mode 3 negative control)
   - `conf_meshsafe_test` (with `NPS5_PSM_MESH_START_MS=250` from `0006`)
   - `conf_drawbound_test`
3. **`nps5` profile & tree checks** (after applying the `game.tsv` rows):
   - `scripts/check.sh --tree --tests`
   - `test_renderer`, `test_astro_metal_words`, `test_profdrift` (`profdrift check PPSA21567 --release`)
   - Privacy gate (`git log origin/main..<sha> -p`)

---

## 5. Exact Profile Rows for `games/PPSA21567/game.tsv` (Metal Arm Only)

Replace line 278 (`env\tNPS5_PSM_NATIVE_MESH_INDIRECT=0\tgpu=kyty,renderer=metal\t...`) in `games/PPSA21567/game.tsv` with these 7 tab-separated rows (already applied to `work/opensrc/wt/v2rc3-nps5/games/PPSA21567/game.tsv`; Vulkan arm and all other titles untouched):

```tsv
env	NPS5_PSM_NATIVE_MESH_INDIRECT=4	gpu=kyty,renderer=metal	same-frame GPU mesh indirect conversion with per-site prove-then-trust (USER 12-13, psm18/psm19; ~+3 fps outside fade)
env	NPS5_PSM_MESH_SAFE=1	gpu=kyty,renderer=metal	keeps the safe mesh indirect guards on with NPS5_PSM_PLAY=1 (bounds clamp, frame-done wait, guard required)
env	NPS5_PSM_MESH_PROVE=3	gpu=kyty,renderer=metal	proves each indirect mesh site against CPU reads 3 times before trusting the GPU path
env	NPS5_PSM_MESH_BYPASS=2	gpu=kyty,renderer=metal	on-demand CPU bypass for eligible debris draws so the dissolve governor sees real instance counts (fade GPU peak 55 -> 26 ms, meshdissolve 12-13)
env	NPS5_PSM_DISSOLVE_STRIDE=4	gpu=kyty,renderer=metal	debris dissolve governor keeps 1/4 of instances across 16 uniform bins when engaged
env	NPS5_PSM_DISSOLVE_ALWAYS=1	gpu=kyty,renderer=metal	applies the dissolve stride whenever an eligible debris draw exceeds threshold without waiting for a prior spike frame
env	NPS5_PSM_DISSOLVE_TAIL=1	gpu=kyty,renderer=metal	smooth count-based thinning tail (min(n, max(ceil(n/stride), 3000))) so debris thins continuously without a hard cutoff
```

---

## 6. Release Gates & Notes

1. **Zero live compiles (`metalgate` vs `shadergate`)**:
   - **Guest mesh pipelines / prepare list**: Mode 4 uses the exact same guest mesh/pixel shaders and pipelines as mode 0 (no change to `NPS5_PSM_SHADER_OPT`, shader translation, or pipeline keys). The existing RC3 ASTRO Metal prepare list (`astrolist`) already covers all guest pipelines; **no prepare-list rebuild is needed**.
   - **Built-in compute kernels**: `psm_mesh_indirect`, `psm_clamp_records`, and `psm_take_records` are prebuilt at `InitDevice()` before `Compute::MarkBuiltinsReady()` when `NPS5_PSM_NATIVE_MESH_INDIRECT=4`, so `LateBuiltins()` stays `0`.
   - **Note on `psm_mesh_dissolve`**: `Compute::BuiltinPipeline("psm_mesh_dissolve", ...)` in `psm_draw.mm` is *not* prebuilt at `InitDevice()`, but is only reachable when `NPS5_PSM_MESH_DISSOLVE=1`. The shipped config uses `NPS5_PSM_MESH_BYPASS=2` (and leaves `NPS5_PSM_MESH_DISSOLVE=0`), so `psm_mesh_dissolve` is never compiled. (If `NPS5_PSM_MESH_DISSOLVE=1` is ever enabled later, add a prebuild before `MarkBuiltinsReady()`.)
   - **Gate**: Re-run `metalgate` on b3 (and fresh-home laptop rehearsal if required) on the rebuilt `kyty_gpu_psm.dylib` + updated `game.tsv` to confirm **0 live compiles**, `LateBuiltins() == 0`, and 0 GPU errors. (`shadergate` is Vulkan-only and expected to report its known "no kk-archive stats line" on Metal runs; Vulkan lib is unchanged.)
2. **ASTRO speed A/B vs v1.5.3**:
   - Re-run the uncapped A-B-A gate (`underwater_aerial_garden`, 165 s, `KYTY_FPS_LIMIT_MILLI=0`, `still.vpad`) against v1.5.3 (`r3_ab_A1_r2`/`A2_r2` baseline ~35.0 ms CpGaps wall; RC3 mesh-0 B was 26.06–26.31 ms). Mode 4 is expected to match or beat RC3 B (~+3 fps outside fade).
3. **Debris fade regression check**:
   - Run the debris fade snapshot (e.g. `f10_192352`) on the rebuilt RC3 lib with the 7 `game.tsv` rows: confirm fade GPU peak ~26 ms (vs 55 ms without bypass/dissolve), `mesh bypass ... mode 2 bypassed >0 triggers >=1`, `refused 0`, `differ 0`, 0 GPU errors.
4. **Keel sync (if Keel merges `psm-v2rc3`)**:
   - If `keel/v2rc3` merges this branch, register the new `NPS5_PSM_*` env words in Keel's word registry (and re-run Keel unit + conformance suites) so Keel does not warn/reject unknown words on ASTRO runs.
