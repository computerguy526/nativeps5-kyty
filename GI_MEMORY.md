# GI Probe Memory Growth on Metal (`psm`)

## Executive Summary

When ASTRO BOT runs on `psm` with GI probes ON (`NPS5_ASTRO_GI_PROBES_OFF=0`), the `underwater_aerial_garden` snapshot stays flat (`+0.53 MB/s`, peak `3065 MB`, `fl_G1_gi_on_aerial_mem.csv`), whereas opening `worldmap` (`psm20_gi_on.lines`, `t=24.8 s`) causes **read-only textures (`whole`)** to explode from `227 MB -> 1805 MB -> 6830 MB` (`+5025 MB` and `+198` net textures in 100 frames = **`+50.25 MB/frame`**, **`~3.0 GB/s`** at 60 fps), driving `device` to `9914 MB` (vs `3152 MB` with probes OFF in `psm19_gi_off_ref.lines`), crossing the `14970 MiB` soft mark (`15010 MiB`), and hitting the `17408 MiB` self-guard (`17437 > 17408 MiB`, exit 86) ~15 s after `worldmap` opens.

The log and code pinpoint a **fixed-point bug in `ResolveSurface()`** (`src/graphics/psm/psm_texture.mm`): when a shader samples a non-depth format (`fmt 71` = `k16_16_16_16Float`, `RGBA16Float`, `w.format.depth == false`) with `use.depth_compare == true`, `if (use.depth_compare && !s.is_depth) continue;` rejects **both** the live GPU-written GI probe target (`10240x320x2 l1 pf 115 bpe 8` = **50.0 MiB** at `0x5547b0000`) **and** every duplicate surface `NewSurface()` just created on previous frames (because `Format(k16_16_16_16Float, true).depth` is `false`). Every frame then:
1. Logs `texture over a live target: T# 10240x320x2 l1 fmt 71 tile 0 bpe 8 sampled at 0x5547b0000, target 10240x320x2 l1 pf 115 bpe 8` (20× until the 24-line cap) and increments `shape_misses` (`1.00/f`).
2. Calls `NewSurface()` + `MakeTexture()` (a new 50 MiB private `MTLTexture`, counted in `whole`, added to Metal's Dynamic residency set, incrementing `g.registry_epoch++` and invalidating `g.entries` -> `full` lookups jump from `0.0/f` to `240.9/f`).
3. Matches the live target via `FindMirror()` (which does not check `use.depth_compare`) and runs `CopyFromMirror()` -> `CopyReinterpret()` (`alias copy` jumps `0.00/f -> 2.00/f`, allocating 50 MiB staging chunks without increasing `uploads`, which stays at `2.61 MB/f`).
4. Leaves `s.version == 0` (immune to `stale_ns = 2 s` eviction) and accumulates `300 × 50.25 MB = 15 GB` before either `age_frames = 300` (5 s) or `idle_ns = 10 s` drops a single texture.

---

## 1. Comparative Log Evidence (`psm20` GI ON vs `psm19` GI OFF vs `fl_G1`)

Per-report interval in both `psm19` and `psm20` is **100 presents** (`~1.67 s` at 60 fps: 8 perf lines between `title_controller_ship t=10.8` and `worldmap t=24.8` = `1.75 s/line`; 15 perf lines between `worldmap t=24.1` and `hub_crashsite t=49.7` in `psm19` = `1.71 s/line`).

| Metric | `psm20` pre-worldmap (L133-134) | `psm20` worldmap tick 1 (L162-163, ~31f in) | `psm20` worldmap tick 2 (L165-166, +100f) | `psm19` GI OFF worldmap tick 2 (L56-57) | Delta (`psm20` − `psm19` at tick 2) |
|---|---|---|---|---|---|
| `device` allocated | `3205 MB` | `5410 MB` | **`9914 MB`** | `3152 MB` | **`+6762 MB`** |
| `resident` | `2748 MB` | `4869 MB` | **`9423 MB`** | `2705 MB` | **`+6718 MB`** |
| `res` (resident allocs) | `168` | `340` | **`510`** (`+170`) | `244` | **`+266`** |
| `win` (count / MB) | `73 / 1453 MB` | `99 / 1805 MB` | `71 / 1335 MB` (`-470 MB`) | `71 / 1287 MB` | `+48 MB` (flat/shrinking) |
| `held` textures | `77` | `223` (`+146`) | **`421`** (`+198`, +2 stale = **`+200/100f`**) | n/a | **`+2.00 tex/frame`** |
| `targets` (idle) | `437 MB (0)` | `693 MB (108)` | **`693 MB`** (`161`, **`+0 MB`**) | n/a | **0 MB growth** |
| `whole` (read-only tex) | `227 MB` | `1805 MB` (`+1578 MB`) | **`6830 MB`** (**`+5025 MB`**) | n/a | **`+50.25 MB/frame`** |
| `textures` total | `79 (664 MB)` | `228 (2507 MB)` | **`426 (7532 MB)`** | n/a | **`+5025 MB / 100f`** |
| `idle` (>120f read-only) | `0 MB` | `66 MB` | `674 MB` (~13f × 50.25 MB) | n/a | matches leak age |
| `views` | `76` | `144` | **`144`** (`+0`) | n/a | **0 growth** |
| `staging` | `37 MB` | `121 MB` | `71 MB` | n/a | bounded (50 MiB copy chunks) |
| `uploads` (cnt / MB per f) | `3.02 / 11.29 MB` | `4.72 / 2.63 MB` | **`6.24 / 2.61 MB`** | n/a | far below `+50.25 MB/f` |
| `renames` / `recreates` | `0.00 / 0.00` | `0.31 / 0.07` | **`0.00 / 0.00`** | n/a | **0** |
| `alias copy` (`CopyReinterpret`) | `0.00/f` | `0.62/f` (= 2 × 0.31) | **`2.00/f`** | n/a | **2 copies/frame** |
| `shape misses` | `0.01/f` | `0.31/f` | **`1.00/f`** | 0 logged | **1 miss/frame** |
| `lookups (full)` | `155 (12.8)` | `583 (117.7)` | **`1518 (240.9)`** | n/a | `g.registry_epoch++` every frame |
| `dispatches` / `passes` | `66.2 / 18.3` | `48.5 / 24.2` | `79.0 / 27.0` | `76.0 / 26.0` | `+3.0` dispatches, `+1.0` pass |
| `dropped idle / stale` | `2 / 0 (78 MB)` | `2 / 1 (78 MB)` | `2 / 3 (104 MB)` | n/a | budget (`4096 MB`) evicted 0 |

Meanwhile in `fl_G1_gi_on_aerial_mem.csv` (GI probes ON on `underwater_aerial_garden`):
- Peak at load (`t=35 s`): `3065 MB` footprint (`win 175/3408 MB`).
- Settled (`t=51..175 s`): `2875 MB -> 2941 MB` (`+0.53 MB/s`, decelerating), `win` stable at `42/1113 MB`.

---

## 2. Ranked Hypotheses

### Rank 1 (Primary Culprit — Proven by Code + Logs): `ResolveSurface()` `use.depth_compare && !s.is_depth` Fixed-Point Bug Leaking Duplicate Mirrored Read-Only Textures
- **Code**: `src/graphics/psm/psm_texture.mm` lines 1545–1696 (`ResolveSurface`), `psm_format.cpp` lines 195–203 (`Format`).
- **Mechanism**:
  - In `ResolveSurface`, every candidate surface at `w.address` is filtered by 6 `continue` checks. For `T# 10240x320x2 l1 fmt 71 tile 0 bpe 8 sampled at 0x5547b0000` over `target 10240x320x2 l1 pf 115 bpe 8`, width (`10240`), height (`320`), layers (`2`, implying `volume == false` in both `Decode` and `TargetLayout`), `layout_levels` (`1`), `bytes` (`8`), `block` (`1`), `ViewCompatible(115, 115)`, and `!use.storage` all match.
  - The **only** filter in `ResolveSurface` that fails the fixed-point invariant `Matches(NewSurface(w), w, use)` is `if (use.depth_compare && !s.is_depth) continue;`: `Format(k16_16_16_16Float, /*depth=*/true)` leaves `w.format.depth = false`, so `NewSurface()` creates a surface with `s.is_depth = false`. On the next miss, `ResolveSurface()` skips both the live target and every previously created duplicate!
  - Because `NewSurface()` increments `g.registry_epoch++`, a second lookup (e.g. a second probe texture or descriptor in the same frame — matching `alias copy = 2.00/f` and `+200` textures in 100 frames) ping-pongs `g.registry_epoch++` every frame, invalidating `g.entries` (`full` lookups `240.9/f`) and leaking `50.25 MB/frame` (`50.0 MiB` for `10240x320x2` RGBA16F + `~0.25–0.5 MiB` for the companion texture).
  - `FindMirror()` does not check `use.depth_compare`, so every leaked surface mirrors the live target via `CopyReinterpret()` (`alias copy = 2.00/f`, `uploads` only `2.61 MB/f`).
  - Why scene-dependent: `worldmap` runs the GI probe pass targeting `10240x320x2` linear `RGBA16Float` at `0x5547b0000` and samples it with `depth_compare`; `underwater_aerial_garden` (`fl_G1`) does not trigger this path.
- **Confidence**: **Very High** — explains all 10 observed counter deltas simultaneously with exact arithmetic (`+5025 MB / 100f = +50.25 MB/f`, `10240×320×2×8 = 50.00 MiB`, `+198 held + 2 stale = +200/100f`, `alias copy 2.00/f = 2 × shape misses 1.00/f`, `idle 674 MB ≈ 13f × 50.25 MB`, `targets +0 MB`, `views +0`, `win -470 MB`).

### Rank 2 (Contributing Amplifier & Secondary Risk): Unbounded Per-Address Read-Only Variants, Stale-Mirror Eviction Gap, and Slow Budget Eviction
- **Code**: `src/graphics/psm/psm_texture.mm` lines 1573–1575 (`!s.target && layers < w.layout.layers`), 3447–3465 (`DropIdle`), 3696–3725 (`TextureFrameEnd`).
- **Mechanism**:
  - `g.surfaces[address]` has no per-address cap on live read-only variants: if a probe pool or transient buffer reuses an address with varying extents/layers/levels/formats (or hits Rank 1), old read-only textures stay resident for `idle_ns = 10 s` (600 frames).
  - Mirrored read-only textures (`s.mirror_uid != 0`) leave `s.version == 0`, so `DropIdle`'s `stale_ns = 2 s` check (`s.version != 0 && PeekVersion != s.version`) **never** reclaims them.
  - `TextureFrameEnd`'s `NPS5_PSM_TEX_MB=4096` budget eviction only runs every 64 frames and refuses to drop any texture younger than `age_frames = 300` (5 s), and `NPS5_PSM_GOVERN=0` in `psm20` ignores `[footprint-gov] ACTIVE`. At `50.25 MB/f`, `300` frames is `15 GB`, killing the process before budget eviction frees a single byte.
- **Confidence**: **High (confirmed amplifier)** — directly explains why `textures` reached `7532 MB` (> `4096 MB` budget) with `dropped idle = 2` (0 budget evictions) and why `fl_G1` / `psm20` could still churn under probe descriptor reuse.

### Rank 3 (Low on `worldmap`, Relevant Across Level Transitions): Transient-Heap Render Targets (`targets`)
- **Code**: `src/graphics/psm/psm_texture.mm` (`DropOverwritten`, `NPS5_PSM_TARGET_IDLE_FRAMES`, `NPS5_PSM_TARGET_REACHED`, `NPS5_PSM_TARGET_IDLE_S`).
- **Evidence**: On `worldmap` in `psm20`, `targets` rose `437 -> 693 MB` at level open and then stayed **completely flat (`693 -> 693 MB`, `+0 MB`)** across the entire `+5025 MB` explosion (`idle targets 108 -> 161 MB`, `overwritten 11 -> 57 MB`). Ruled out as the `worldmap` OOM cause, though `NPS5_PSM_TARGET_IDLE_FRAMES=120 NPS5_PSM_TARGET_REACHED=1` already exist for transient-heap churn across levels.

### Rank 4 (Ruled Out for `worldmap`, Bounded Symptom): Staging / Upload Ring Buffers (`heaps`)
- **Code**: `src/graphics/psm/psm_texture.mm` (`G().chunks`, `StagingLimit = 128 MiB`, `staging_keep = 32 MiB`), `psm_memory.mm` (`g_free`/`g_busy`/`g_chunk`, capped at 64 free chunks).
- **Evidence**: `staging` spiked `37 -> 121 -> 71 MB` because `CopyReinterpret` allocates 50 MiB chunks for `10240x320x2`, then `TextureFrameEnd` frees idle chunks above `32 MB`. Cannot account for `6830 MB`.

### Rank 5 (Ruled Out): Guest-Memory Windows (`win N/MB`)
- **Code**: `src/graphics/psm/psm_memory.mm` (`g_windows`, `EvictIdle`, `g_resident_frames = 120`).
- **Evidence**: The `988 -> 3072 MB` window rise occurred during boot/`title_controller_ship` **before** `worldmap` and was **identical** in `psm19` GI OFF (`956 -> 3104 MB`). During the `worldmap` explosion, `win` actually **shrank** `99/1805 MB -> 71/1335 MB` (`-470 MB`), matching `psm19` (`71/1287 MB`).

### Rank 6 (Ruled Out on `worldmap`, Capped as Defense-in-Depth): Per-Surface `MTLTexture` Views (`views`)
- **Code**: `src/graphics/psm/psm_texture.mm` (`ViewOf`, `Surface::views`).
- **Evidence**: `views` stayed **completely constant (`144 -> 144`, `+0`)** during the `+5025 MB` explosion, and Metal texture views alias parent pixel storage. Capped anyway behind `NPS5_PSM_VIEW_CAP` against hypothetical slice/mip view churn.

---

## 3. Fixes Implemented (All Default-Off, Byte-Identical When Off)

Pure C++ policy module: `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_tex_reuse.h`, wired into `psm_texture.h` and `psm_texture.mm`:

1. **`NPS5_PSM_TEX_COMPARE_NONDEPTH=1`** (default `0`):
   - Guards `ResolveSurface()`'s `use.depth_compare && !s.is_depth` filter with `w.format.depth` (`TexReuse::DepthCompareMismatch`).
   - Real depth-format compare T#s (`k16UNorm`/`k16UInt`/`k32Float`/`k32UInt`, where `w.format.depth == true`) still strictly require `s.is_depth`.
   - Non-depth formats (`k16_16_16_16Float` / `RGBA16Float`, where `w.format.depth == false`) now directly reuse the live `10240x320x2` target (or existing read-only surface) at `0x5547b0000` instead of rejecting it and leaking 50 MiB/frame.
2. **`NPS5_PSM_TEX_ADDR_CAP=<n>`** (default `0`; recommended `4` when enabled):
   - Caps live read-only (`!s.target && !s.gpu_written`) textures per guest address via `TexReuse::SelectAddrEvictions` in `ResolveSurface()` and `DropIdle()`.
   - Also enables `TexReuse::IsStaleMirror` in `DropIdle()` so mirrored read-only surfaces (`s.version == 0`) whose parent target has been rewritten or dropped are reclaimed at `stale_ns`, and prunes dead empty read-only shells every 64 frames when an address vector exceeds `max(cap * 4, 16)`.
   - **GPU-completion safety**: never evicts targets/GPU-written surfaces, never evicts textures used in `g.frame`, and **only** evicts textures whose `use_tick <= Sync::KnownGpuTick()` (in addition to `DropTexture()`'s `Memory::RemoveResident()` + `Sync::DeferOperation()`).
3. **`NPS5_PSM_VIEW_CAP=<n>`** (default `0`; recommended `32` when enabled):
   - Tracks `use_frame`/`use_tick` on `View` and evicts oldest GPU-completed views (`use_frame < g.frame && use_tick <= Sync::KnownGpuTick()`) via `TexReuse::SelectViewEvictions` when `s.views.size() > view_cap`.
   - Defers `id<MTLTexture>` release via `Sync::DeferOperation` and increments `s.serial = g.next_serial++` so cached `Entry::view` raw pointers cleanly re-resolve and never dangle.

Note: Existing default-off target/governor switches (`NPS5_PSM_GOVERN=1`, `NPS5_PSM_TARGET_IDLE_FRAMES=120`, `NPS5_PSM_TARGET_REACHED=1`) remain intact and orthogonal.

---

## 4. Diagnostic Implemented: `NPS5_PSM_MEM_GROWTH=1` (Default-Off)

Pure C++ tracker: `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_mem_growth.h`, wired into `psm_memory.h`/`.mm` (`Memory::GetAllocSnapshot`) and `psm_texture.mm` (`MemGrowthStep` in `TextureFrameEnd`):

- **Env words**: `NPS5_PSM_MEM_GROWTH=1` (logs every `N = 60` frames; pass `NPS5_PSM_MEM_GROWTH=<N>` or `NPS5_PSM_MEM_GROWTH_EVERY=<N>` to override `N`). Zero work when off.
- **Output every `N` frames**:
  - `[psm] mem-growth f<F> (+<dF>f <dt>s): foot <MB> (<+dMB> <rate>MB/s) dev <MB> (<+dMB>) | top-bytes: <class> (<+dMB> <+dN>) top-cnt: <class> (<+dN> <+dMB>) | mirrored <N> (<MB>) cmp_nondepth +<d> | by-bytes: <targets/textures/views/heaps/windows sorted by bytes with count & deltas>`
  - `[psm] mem-growth top-addrs: 0x<addr>=<MB>(<+dMB>) n=<live>(<+d> ro=<ro> tgt=<tgt> mir=<mir>) <W>x<H>x<D> pf<PF>; ...` (top 5 addresses ranked by positive byte delta).
- One world-map run with `NPS5_PSM_MEM_GROWTH=1` immediately proves whether `textures` + `mirrored` + `cmp_nondepth` at `0x5547b0000` (`10240x320x2 pf115`) is the sole culprit or if another class/address also grows.

---

## 5. Risks & Mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Sampling a live `RGBA16Float` target directly in a shader whose `ViewUse` has `depth_compare=true` (`NPS5_PSM_TEX_COMPARE_NONDEPTH=1`) | Could theoretically trigger a Metal validation error or visual artifact if MSL expects `depth2d` vs `texture2d` | Before this fix, `psm20` **already** bound a newly created `RGBA16Float` `MTLTexture` (identical `MTLPixelFormatRGBA16Float`, identical `MTLTextureType2DArray`, copied via `CopyReinterpret`) to the exact same shader without crashing Metal; reusing the target binds the exact same format/type directly, with proper `NoteTargetRead` hazard tracking. Kept default-off behind env word until verified in Run 2. |
| Evicting a read-only texture or view while a command buffer still reads it (`TEX_ADDR_CAP` / `VIEW_CAP`) | GPU fault or visual corruption | Double-guarded: (1) eviction selector requires `use_frame < g.frame && use_tick <= Sync::KnownGpuTick()`; (2) `DropTexture` / view eviction still retires through `Memory::RemoveResident` and `Sync::DeferOperation` on the completion timeline; (3) view eviction bumps `s.serial` so `Entry::view` never dangles. |
| `NPS5_PSM_TEX_ADDR_CAP` set too low (e.g. `1`) on an address legitimately used with 2–3 formats/mip layouts per frame | Extra re-uploads on frame boundaries | Never evicts current-frame uses; recommended value `4` (or keep `0` if `NPS5_PSM_TEX_COMPARE_NONDEPTH=1` alone flattens footprint completely). |
| `patchLiveKey.h` `RefusedOnMetal("gi_probes")` | Live `Shift+6` toggle refuses to enable GI probes on Metal even after fixing | Keep `RefusedOnMetal` untouched until Run 2 confirms flat footprint on `worldmap` and other GI levels. |

---

## 6. Test Plan (2 Runs + Unit Tests)

### Synthetic Unit Tests (Done)
- `tests/psm/run.sh psm_tex_reuse` -> **`PASS psm_tex_reuse_test: 8 cases, 432 checks, 0 failures`**
  - Default-off env parsing; exact 100-frame `10240x320x2` `RGBA16Float` `depth_compare` leak repro (`100` leaked off -> `0` leaked on) while preserving real depth-format rejection; `SelectAddrEvictions` GPU-completion (`use_tick > completed_tick`) & current-frame & target protection; 120-frame churn simulation with 3-frame GPU latency; `IsStaleMirror`; `SelectViewEvictions`; `SelectDeadShellPrunes`; `MemGrowth::Tracker` delta/ranking formatting.
- Regression check: `psm_memgov_test`, `psm_texture_limits_test`, `psm_memcap_test`, `psm_gistandin_test` all pass (`0` failures).

### Run 1 — Diagnostic Proof (`worldmap`, GI probes ON, ≤ 3 min, self-guard 17408 MiB ON)
- **Env**: Baseline `psm20` GI-ON words (`NPS5_ASTRO_GI_PROBES_OFF=0`, `NPS5_SELF_MEM_LIMIT_MB=17408`) + **`NPS5_PSM_MEM_GROWTH=1`** (all fix words OFF).
- **Procedure**: Boot to `worldmap` and idle/pan for up to 3 min (expected to hit guard or show steep growth within ~15 s of `worldmap` open).
- **Expected proof**:
  - `mem-growth` lines show `top-bytes: textures (+...MB)` while `targets`, `views`, `heaps`, `windows` stay flat or shrink.
  - `cmp_nondepth +N` increments every frame (~`+60` per 60-frame interval).
  - `mem-growth top-addrs` shows `0x5547b0000` (or equivalent worldmap probe address) growing at `+50 MB/frame` with `ro=N, tgt=1, mir=N, 10240x320x2 pf115`.

### Run 2 — Fix Verification (`worldmap` + `underwater_aerial_garden`, GI probes ON, ≤ 3 min, self-guard 17408 MiB ON)
- **Env**: Same baseline `psm20` GI-ON words (`NPS5_ASTRO_GI_PROBES_OFF=0`, `NPS5_SELF_MEM_LIMIT_MB=17408`) + **`NPS5_PSM_MEM_GROWTH=1 NPS5_PSM_TEX_COMPARE_NONDEPTH=1 NPS5_PSM_TEX_ADDR_CAP=4 NPS5_PSM_VIEW_CAP=32`** (optionally test `NPS5_PSM_TEX_COMPARE_NONDEPTH=1` alone first if clean separation is desired).
- **Procedure**:
  1. Open `worldmap` and hold/navigate for 3 min with process footprint sampling (5 s cadence, same as `fl_G1`) and `NPS5_PSM_MEM_GROWTH=1`.
  2. Load the `underwater_aerial_garden` snapshot (`f10_261213-205309`) with the same fix words and capture 48 consecutive frames (`NPS5_PSM_CAPTURE_AT=1500 FRAMES=48`) to verify ground materials.
- **Pass criteria**:
  1. **Self-guard**: never triggered (`footprint` well below `17408 MiB`, `footprint-gov` stays inactive).
  2. **Footprint slope on `worldmap`**: flat (**`< +1 MB/s`** after initial level load settles), `textures` / `whole` stable, `shape misses = 0.00/f`, `alias copy` drops by `~2.00/f`, `lookups (full)` drops from `240.9/f` to near `0/f`.
  3. **No flicker on `underwater_aerial_garden`**: 48 consecutive captured frames have flat luminance (range `< 0.5 / 255`, no ~3.3-frame dark-plank beat) and visually clean GI lighting on both levels.

---

## 7. Files Added and Modified

### New Files
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_tex_reuse.h` — pure C++ reuse/eviction policy (`NPS5_PSM_TEX_COMPARE_NONDEPTH`, `NPS5_PSM_TEX_ADDR_CAP`, `NPS5_PSM_VIEW_CAP`, stale-mirror check, dead-shell pruning).
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_mem_growth.h` — pure C++ `NPS5_PSM_MEM_GROWTH=1` allocation-class delta tracker and formatter (`targets`, `textures`, `views`, `heaps`, `windows` + top growing guest addresses).
- `work/opensrc/wt/v2rc3mesh-kyty/tests/psm/psm_tex_reuse_test.cpp` — synthetic unit tests for reuse/eviction, GPU-completion safety, and `NPS5_PSM_MEM_GROWTH`.
- `GI_MEMORY.md` — this report.

### Modified Files
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_memory.h` — added `Memory::AllocSnapshot` and `Memory::GetAllocSnapshot()`.
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_memory.mm` — implemented `Memory::GetAllocSnapshot()`.
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_texture.h` — added `TextureReuseForTest()`.
- `work/opensrc/wt/v2rc3mesh-kyty/src/graphics/psm/psm_texture.mm` — wired `TexReuse` (default-off) into `ResolveSurface()`, `ViewOf()`, `DropIdle()`, `TextureFrameEnd()`, `TextureInit()`, and wired `MemGrowthStep()` (`NPS5_PSM_MEM_GROWTH=1`, default-off) into `TextureFrameEnd()`.
