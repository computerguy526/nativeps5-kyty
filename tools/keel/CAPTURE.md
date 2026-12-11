# Recording one Keel capture session (for main, box 3)

A capture is GAME DATA: keep it on box 3 / the laptop, never in git, never on b1/b2.

1. Build the library with the recorder in it (it is in every `kyty_gpu`, `kyty_gpu_psm` and `keel_gpu`; off by default).
2. Start the title through `nps5 run <id>` as for any run (profile is the test rig; USER's save; no rumble words in test runs).
   Add to the environment: `KEEL_CAP=/path/<id>.cap,120,600`  = file, 120 frames, after skipping 600 frame markers
   (a marker = a call of `AgcSuspendPoint`; `KEEL_CAP_FRAME_FN=<function>` picks another export).
   Optional: `KEEL_CAP_DUMP_MIB` (default 256, 0 = off; non-zero GPU-visible 16 KiB blocks written when the window opens),
   `KEEL_CAP_READ_CAP_KIB` (1024), `KEEL_CAP_READ_MIB` (1024): the guest bytes the front end reads while the window is open.
3. Play to the spot, the file closes itself after the window (or at shutdown). Check it: `keelreplay info <id>.cap`
   (records by kind, frames, TRUNCATED if the process died; every whole chunk is still readable).
4. Replay headless into a library that starts without a window (the fake renderer of keel/seam, not `kyty_gpu_psm`):
   `keelreplay replay <id>.cap <library.dylib>`. Needs a guest bias region free at `bias + guest address`
   (bias 2^40: do not run it under AddressSanitizer). Exit 0 = every driven call returned what the capture holds.
5. Memory: ranges are always recorded, bytes only through the dump and the reads, so a replay is exact for what the
   front end read and the PM4 words, not for textures only the renderer reads (psm reads those through its own alias).
6. Build the tools: `cmake --build <dir> --target keelreplay keel_cap_roundtrip_tests`. Census: `tools/keel/census.sh`.
7. Output goes through dispatch_io on a serial queue (compression too), so the recording thread only queues; `KEEL_CAP_ASYNC=0`
   writes synchronously. Each chunk is one write: a killed process leaves whole chunks (queued ones are lost) and at most one cut chunk.
   Instruments shows `CaptureWindow` and per-frame `CaptureFrame` os_signpost intervals (subsystem org.nativeps5.keel, category cap).
8. Never raise the memory guard for a capture run; the recorder holds one chunk (1 MiB) plus a hash table of reads.
