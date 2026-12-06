// KYTY_DCC_ALIAS_EXACT (graphics/host_gpu/renderer/cache/dccAliasExact.h): switch parsing, the
// verdict table, the per-slice decision, the report line, and a byte-level model of the texture
// cache's metadata sources (guest backing, canonical buffer, images with per-byte ownership as with
// KYTY_ALIAS_BYTES) under seeded write sequences: whenever the rule accepts, the bytes the native
// GPU inspection reads equal the bytes the CPU fallback reads and the newest bytes; rule mutations
// (accept owners = KYTY_DCC_GPU_ALIASED=2, ignore the target) are caught; the =1 rule never accepts
// more. Plus CpGaps::SiteLedger (the per-pass nested_dcc attribution). Synthetic data, CPU only.

#include "graphics/host_gpu/renderer/cache/dccAliasExact.h"
#include "graphics/host_gpu/renderer/drawPrep/cpGaps.h"

#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Dae = DccAliasExact;

int g_checks = 0;

void Check(bool condition, const char* description) {
	g_checks++;
	if (!condition) {
		std::fprintf(stderr, "DccAliasExactTests: failed: %s\n", description);
		std::exit(1);
	}
}

void TestParse() {
	Check(Dae::ParseMode(nullptr) == Dae::Mode::Off, "unset is off");
	Check(Dae::ParseMode("") == Dae::Mode::Off, "empty is off");
	Check(Dae::ParseMode("0") == Dae::Mode::Off, "0 is off");
	Check(Dae::ParseMode("1") == Dae::Mode::On, "1 is on");
	Check(Dae::ParseMode("verify") == Dae::Mode::Verify, "verify");
	Check(Dae::ParseMode("2") == Dae::Mode::Verify, "2 is verify");
	Check(Dae::ParseMode("yes") == Dae::Mode::Off, "unknown text is off");
	Check(Dae::ParseMode("11") == Dae::Mode::Off, "11 is off");
	Check(Dae::ParseMode("verify2") == Dae::Mode::Off, "verify2 is off");
	Check(Dae::ParseLive(nullptr) == 0 && Dae::ParseLive("1") == 1 && Dae::ParseLive("verify") == 2,
	      "live parser = mode value");
	Check(std::string(Dae::ModeName(Dae::Mode::Verify)) == "verify", "mode name");
}

// Reference statement of the rule, written independently of Decide.
Dae::Verdict Reference(const std::vector<Dae::Alias>& aliases) {
	for (const auto& a: aliases) {
		if (a.is_target) return Dae::Verdict::RefuseTarget;
	}
	for (const auto& a: aliases) {
		if (a.owns_metadata_bytes) return Dae::Verdict::RefuseOwner;
	}
	return Dae::Verdict::Accept;
}

void TestDecideTable() {
	Check(Dae::Decide({}) == Dae::Verdict::Accept, "no images: accept");
	Dae::Alias stale;
	stale.gpu_modified = false;
	Check(Dae::Decide(std::span(&stale, 1)) == Dae::Verdict::Accept, "clean alias: accept");
	Dae::Alias non_owner;
	non_owner.gpu_modified = true;
	Check(Dae::Decide(std::span(&non_owner, 1)) == Dae::Verdict::Accept,
	      "GPU-modified alias that owns no metadata byte: accept");
	Dae::Alias owner;
	owner.gpu_modified        = true;
	owner.owns_metadata_bytes = true;
	Check(Dae::Decide(std::span(&owner, 1)) == Dae::Verdict::RefuseOwner, "owner: refuse");
	Dae::Alias target;
	target.is_target = true;
	Check(Dae::Decide(std::span(&target, 1)) == Dae::Verdict::RefuseTarget,
	      "target over its metadata: refuse, even owning nothing");
	const std::array<Dae::Alias, 3> mixed {non_owner, owner, target};
	Check(Dae::Decide(mixed) == Dae::Verdict::RefuseTarget, "target wins over owner");
	// Exhaustive over 0-3 aliases of 8 fact combinations each.
	uint32_t combos = 0;
	for (uint32_t n = 0; n <= 3; n++) {
		uint32_t total = 1;
		for (uint32_t i = 0; i < n; i++) total *= 8;
		for (uint32_t code = 0; code < total; code++) {
			std::vector<Dae::Alias> list;
			uint32_t                c = code;
			for (uint32_t i = 0; i < n; i++, c /= 8) {
				Dae::Alias a;
				a.is_target           = (c & 1u) != 0;
				a.gpu_modified        = (c & 2u) != 0;
				a.owns_metadata_bytes = (c & 4u) != 0;
				list.push_back(a);
			}
			if (Dae::Decide(list) != Reference(list)) {
				Check(false, "Decide equals the reference statement for every combination");
			}
			combos++;
		}
	}
	Check(combos == 1 + 8 + 64 + 512, "all combinations visited");
}

void TestSliceClears() {
	const auto decodable = [](uint8_t code) { return code == 0x00 || code == 0x20 || code == 0x40; };
	const std::vector<uint8_t> uniform(64, 0x20);
	Check(Dae::SliceClears(uniform, decodable), "uniform decodable code clears");
	std::vector<uint8_t> one_off = uniform;
	one_off[63]                  = 0x21;
	Check(!Dae::SliceClears(one_off, decodable), "one differing byte: no clear");
	const std::vector<uint8_t> consumed(64, 0xff);
	Check(!Dae::SliceClears(consumed, decodable), "consumed keys (0xFF): no clear");
	const std::vector<uint8_t> undecodable(64, 0x7f);
	Check(!Dae::SliceClears(undecodable, decodable), "undecodable code: no clear");
	Check(!Dae::SliceClears(std::span<const uint8_t>(), decodable), "empty slice: no clear");
}

void TestCountersAndLine() {
	Dae::Counters c;
	c.Note(Dae::Verdict::Accept);
	c.Note(Dae::Verdict::Accept);
	c.Note(Dae::Verdict::RefuseOwner);
	c.Note(Dae::Verdict::RefuseTarget);
	Check(c.decisions == 4 && c.accepted == 2 && c.refused_owner == 1 && c.refused_target == 1,
	      "counters by verdict");
	c.gpu_modified_non_owners = 6;
	c.fallback_readbacks      = 10;
	c.fallback_readback_ns    = 20'000'000; // 20 ms over 2 frames
	c.inspections             = 12;
	c.reuses                  = 14;
	c.certificates            = 12;
	c.repeat_skips            = 4000;
	c.inspection_waits        = 2;
	c.inspection_wait_ns      = 3'000'000;
	const auto line           = Dae::FormatLine(Dae::Mode::Verify, 10.0, 2, c, 7, 0);
	Check(line.rfind("DccAliasExact 10s: mode verify | frames 2 |", 0) == 0, "line head");
	Check(line.find("aliased decisions 2.00/f: accepted 1.00/f, refused target 0.50/f owner "
	                "0.50/f (gpu-modified non-owners 3.00/f)") != std::string::npos,
	      "line decisions");
	Check(line.find("CPU fallback readbacks 5.00/f 10.000 ms/f") != std::string::npos,
	      "line readbacks per frame");
	Check(line.find("inspections 6.00/f, memo: reuses 7.00/f certificates 6.00/f repeat skips "
	                "2000.00/f | waits in inspections 1.00/f 1.500 ms/f |") != std::string::npos,
	      "line memo and wait fields");
	Check(line.find("verify checks 7 mismatches 0\n") != std::string::npos, "line verify tail");
	const auto zero = Dae::FormatLine(Dae::Mode::Off, 10.0, 0, Dae::Counters {}, 0, 0);
	Check(zero.find("mode 0 | frames 0") != std::string::npos &&
	          zero.find("nan") == std::string::npos && zero.find("inf") == std::string::npos,
	      "zero frames print finite numbers");
}

// ---- byte model of the metadata's sources ----
constexpr uint32_t kBytes     = 96;
constexpr uint32_t kMetaBegin = 48;
constexpr uint32_t kMetaSize  = 32;

struct ModelImage {
	uint32_t                     begin = 0;
	uint32_t                     size  = 0;
	std::array<uint8_t, kBytes>  native {};
	std::array<bool, kBytes>     owned {};
	[[nodiscard]] bool Covers(uint32_t b) const { return b >= begin && b < begin + size; }
	[[nodiscard]] bool GpuModified() const {
		for (uint32_t b = 0; b < kBytes; b++) {
			if (owned[b]) return true;
		}
		return false;
	}
	[[nodiscard]] bool OwnsIn(uint32_t a, uint32_t n) const {
		for (uint32_t b = a; b < a + n; b++) {
			if (owned[b]) return true;
		}
		return false;
	}
	[[nodiscard]] bool Overlaps(uint32_t a, uint32_t n) const {
		return begin < a + n && a < begin + size;
	}
};

struct Model {
	std::array<uint8_t, kBytes> truth {};   // the newest value of each byte, whoever wrote it
	std::array<uint8_t, kBytes> backing {}; // guest memory
	std::array<uint8_t, kBytes> buffer {};  // the canonical buffer
	std::array<bool, kBytes>    buffer_gpu_dirty {};
	std::array<bool, kBytes>    cpu_dirty {};
	std::vector<ModelImage>     images; // images[0] is the target

	void Disown(uint32_t a, uint32_t n, int except) {
		for (size_t i = 0; i < images.size(); i++) {
			if (static_cast<int>(i) == except) continue;
			for (uint32_t b = a; b < a + n; b++) images[i].owned[b] = false;
		}
	}
	// A guest CPU store: backing newer than the buffer; images lose the bytes.
	void CpuWrite(uint32_t a, uint32_t n, uint8_t v) {
		for (uint32_t b = a; b < a + n; b++) {
			backing[b] = truth[b] = v;
			cpu_dirty[b]          = true;
			buffer_gpu_dirty[b]   = false;
		}
		Disown(a, n, -1);
	}
	// A compute pass writing the bytes as a storage buffer (InvalidateMemoryFromGPU disowns them).
	void GpuBufferWrite(uint32_t a, uint32_t n, uint8_t v) {
		for (uint32_t b = a; b < a + n; b++) {
			buffer[b] = truth[b] = v;
			buffer_gpu_dirty[b]  = true;
			cpu_dirty[b]         = false;
		}
		Disown(a, n, -1);
	}
	// A render or storage-image write into image i: the image owns the bytes, others lose them.
	void GpuImageWrite(size_t i, uint32_t a, uint32_t n, uint8_t v) {
		auto& img = images[i];
		for (uint32_t b = a; b < a + n; b++) {
			if (!img.Covers(b)) continue;
			img.native[b] = truth[b] = v;
			img.owned[b]          = true;
			Disown(b, 1, static_cast<int>(i));
		}
	}
	// What the CPU fallback reads: ReadMemory brings the buffer's GPU-dirty bytes to the backing,
	// then TryReadBacking.
	[[nodiscard]] std::array<uint8_t, kMetaSize> CpuFallbackBytes() const {
		std::array<uint8_t, kMetaSize> out {};
		for (uint32_t i = 0; i < kMetaSize; i++) {
			const auto b = kMetaBegin + i;
			out[i]       = buffer_gpu_dirty[b] ? buffer[b] : backing[b];
		}
		return out;
	}
	// What the native inspection reads: the canonical buffer after ObtainBuffer uploaded CPU-dirty
	// guest bytes.
	[[nodiscard]] std::array<uint8_t, kMetaSize> GpuInspectionBytes() const {
		std::array<uint8_t, kMetaSize> out {};
		for (uint32_t i = 0; i < kMetaSize; i++) {
			const auto b = kMetaBegin + i;
			out[i]       = cpu_dirty[b] ? backing[b] : buffer[b];
		}
		return out;
	}
	[[nodiscard]] std::array<uint8_t, kMetaSize> TruthBytes() const {
		std::array<uint8_t, kMetaSize> out {};
		for (uint32_t i = 0; i < kMetaSize; i++) out[i] = truth[kMetaBegin + i];
		return out;
	}
	[[nodiscard]] std::vector<Dae::Alias> AliasFacts() const {
		std::vector<Dae::Alias> facts;
		for (size_t i = 0; i < images.size(); i++) {
			const auto& img = images[i];
			if (!img.Overlaps(kMetaBegin, kMetaSize)) continue;
			Dae::Alias a;
			a.is_target           = i == 0;
			a.gpu_modified        = img.GpuModified();
			a.owns_metadata_bytes = img.OwnsIn(kMetaBegin, kMetaSize);
			facts.push_back(a);
		}
		return facts;
	}
};

enum class Rule { Exact, AcceptOwners, IgnoreTarget, NoGpuModified };

bool Accepts(Rule rule, const std::vector<Dae::Alias>& facts) {
	switch (rule) {
		case Rule::Exact: return Dae::Decide(facts) == Dae::Verdict::Accept;
		case Rule::AcceptOwners: // KYTY_DCC_GPU_ALIASED=2: only the target refuses
			for (const auto& f: facts) {
				if (f.is_target) return false;
			}
			return true;
		case Rule::IgnoreTarget: // mutation: forgets the target
			for (const auto& f: facts) {
				if (f.owns_metadata_bytes) return false;
			}
			return true;
		case Rule::NoGpuModified: // KYTY_DCC_GPU_ALIASED=1
			for (const auto& f: facts) {
				if (f.is_target || f.gpu_modified) return false;
			}
			return true;
	}
	return false;
}

struct Outcome {
	uint32_t accepted       = 0;
	uint32_t wrong_bytes    = 0; // accepted, but the inspection's bytes differ from the newest
	uint32_t wrong_decision = 0; // accepted, but the slice decision differs from the fallback's
	uint32_t target_hit     = 0; // accepted with the target over its metadata (consumption lands in it)
};

Outcome Run(Rule rule, uint32_t seeds) {
	Outcome    out;
	const auto decodable = [](uint8_t code) { return code == 0x00 || code == 0x20; };
	for (uint32_t seed = 1; seed <= seeds; seed++) {
		std::mt19937 rng(seed);
		Model        m;
		const auto   pick = [&](uint32_t n) { return static_cast<uint32_t>(rng() % n); };
		// The target: either just below the metadata (adjacent, the usual layout) or, rarely,
		// covering part of it (a size over-estimate).
		ModelImage target;
		target.begin = 0;
		target.size  = pick(8) == 0 ? kMetaBegin + 1 + pick(kMetaSize) : kMetaBegin;
		m.images.push_back(target);
		// 0-3 transient surfaces placed anywhere (a frame-graph heap).
		const auto others = pick(4);
		for (uint32_t i = 0; i < others; i++) {
			ModelImage img;
			img.begin = pick(kBytes - 8);
			img.size  = 8 + pick(kBytes - img.begin - 7);
			m.images.push_back(img);
		}
		// A frame's worth of writes: surfaces rendered, CPU stores, the compute pass writing the
		// target's keys (uniform clear code or not), sometimes a surface rendered after it.
		const auto steps = 4 + pick(12);
		for (uint32_t s = 0; s < steps; s++) {
			const auto kind = pick(10);
			const auto a    = pick(kBytes - 1);
			const auto n    = 1 + pick(kBytes - a);
			const auto v    = static_cast<uint8_t>(pick(4) == 0 ? 0xff : pick(3) * 0x20);
			if (kind < 3 && m.images.size() > 1) {
				m.GpuImageWrite(1 + pick(static_cast<uint32_t>(m.images.size() - 1)), a, n, v);
			} else if (kind < 5) {
				m.CpuWrite(a, n, v);
			} else if (kind < 8) {
				m.GpuBufferWrite(kMetaBegin, kMetaSize, pick(2) == 0 ? 0x20 : v);
			} else {
				m.GpuBufferWrite(a, n, v);
			}
		}
		const auto facts = m.AliasFacts();
		if (facts.empty() || !Accepts(rule, facts)) {
			continue; // no aliasing images (not this rule's case) or the CPU fallback as today
		}
		out.accepted++;
		const auto gpu   = m.GpuInspectionBytes();
		const auto cpu   = m.CpuFallbackBytes();
		const auto truth = m.TruthBytes();
		if (gpu != truth || cpu != truth) out.wrong_bytes++;
		if (Dae::SliceClears(gpu, decodable) != Dae::SliceClears(cpu, decodable)) {
			out.wrong_decision++;
		}
		if (m.images[0].Overlaps(kMetaBegin, kMetaSize)) out.target_hit++;
	}
	return out;
}

void TestMemoPredicates() {
	using Dae::Mode;
	Check(!Dae::ReuseByWatch(0, Mode::Off), "off and no WIDE: no watch reuse (old path)");
	Check(Dae::ReuseByWatch(0, Mode::On) && Dae::ReuseByWatch(0, Mode::Verify),
	      "exact on / verify: watch reuse");
	Check(Dae::ReuseByWatch(3, Mode::Off), "KYTY_DCC_GPU_WIDE keeps its own watch reuse");
	Check(!Dae::WatchInspection(0, false), "inspection not accepted by the rule: not watched");
	Check(Dae::WatchInspection(0, true), "exact-accepted inspection: watched");
	Check(Dae::WatchInspection(1, false), "WIDE inspections stay watched");
	Check(Dae::CertifyReuse(true, true, false), "exact reuse: certificate");
	Check(!Dae::CertifyReuse(false, true, false), "no reuse: no certificate");
	Check(!Dae::CertifyReuse(true, false, false), "reuse outside the rule: no certificate");
	Check(!Dae::CertifyReuse(true, true, true), "kept keys (video-out): no certificate");
}

// The lookup flow of one aliased DCC target (MaterializeDccClear -> TryMaterializeGpuMetadataClear
// and TryRepeatLookup) over the metadata state the caches keep, composed from the predicates the
// texture cache uses. `watch_after = false` is the first build (ryS3a): no memo after an inspection.
struct LookupModel {
	Dae::Mode mode        = Dae::Mode::On;
	bool      watch_after = true;
	// cache state
	bool gpu_written   = false; // buffer tracker: the metadata is GPU-modified
	bool watched       = false; // BufferCache metadata watch present ...
	bool watch_written = false; // ... and written since
	bool retained      = false; // m_gpu_dcc_inspections entry
	bool alias_cert    = false; // repeat-lookup record: alias certificate
	bool guest_cert    = false; // repeat-lookup record: CPU-owned key certificate (dccguest)
	// counts
	uint32_t inspections = 0, reuses = 0, skips = 0, readbacks = 0, cpu_decisions = 0;

	// The guest's compute pass writes the keys (every frame).
	void KeysWritten() {
		gpu_written   = true;
		watch_written = true;
		guest_cert    = false;
	}
	void Lookup() {
		const bool unwritten = watched && !watch_written;
		if (alias_cert && mode != Dae::Mode::Off && unwritten) {
			skips++; // TryRepeatLookup: MetadataStateHolds + MetadataOwnersHold
			return;
		}
		if (guest_cert && !gpu_written) {
			skips++;
			return;
		}
		alias_cert = false;
		if (!gpu_written) {
			cpu_decisions++; // guest-owned keys: decided from the backing, certificate
			guest_cert = true;
			return;
		}
		Dae::Alias non_owner;
		non_owner.gpu_modified = true;
		const bool accepted =
		    mode != Dae::Mode::Off && Dae::Decide(std::span(&non_owner, 1)) == Dae::Verdict::Accept;
		if (!accepted) {
			readbacks++; // CPU fallback: consumed into guest memory, CPU-owned afterwards
			gpu_written = false;
			return;
		}
		if (retained && Dae::ReuseByWatch(0, mode) && unwritten) {
			reuses++;
			alias_cert = Dae::CertifyReuse(true, true, false);
			return;
		}
		inspections++;
		retained    = true;
		gpu_written = true; // the consumption is a GPU write of the canonical buffer
		if (watch_after && Dae::WatchInspection(0, true)) {
			watched       = true; // set after the inspection's own write
			watch_written = false;
		}
	}
};

void TestMemo() {
	{
		LookupModel m;
		m.KeysWritten();
		for (int i = 0; i < 2000; i++) m.Lookup();
		Check(m.inspections == 1, "2,000 decisions on unchanged keys cost one inspection");
		Check(m.reuses == 1 && m.skips == 1998, "then one reuse (certificate), then skips");
		Check(m.readbacks == 0, "and no CPU readback");
	}
	{
		LookupModel m;
		for (int frame = 0; frame < 10; frame++) {
			m.KeysWritten();
			for (int i = 0; i < 2000; i++) m.Lookup();
		}
		Check(m.inspections == 10, "one inspection per write (per frame)");
	}
	{
		LookupModel old;
		old.mode = Dae::Mode::Off;
		for (int frame = 0; frame < 10; frame++) {
			old.KeysWritten();
			for (int i = 0; i < 2000; i++) old.Lookup();
		}
		Check(old.readbacks == 10 && old.inspections == 0,
		      "old path: one CPU readback per write; the memo matches it 1:1");
	}
	{
		LookupModel first;
		first.watch_after = false; // ryS3a
		first.KeysWritten();
		for (int i = 0; i < 2000; i++) first.Lookup();
		Check(first.inspections == 2000, "mutation 'no watch after an inspection' (ryS3a) is caught");
	}
	{
		LookupModel m;
		m.KeysWritten();
		for (int i = 0; i < 10; i++) m.Lookup();
		m.mode = Dae::Mode::Off; // live switch off with a certificate held
		m.Lookup();
		Check(m.readbacks == 1, "switch off: the certificate lapses, the old path decides");
	}
	{
		LookupModel m;
		m.KeysWritten();
		for (int i = 0; i < 10; i++) m.Lookup();
		m.KeysWritten(); // written again mid-frame
		for (int i = 0; i < 10; i++) m.Lookup();
		Check(m.inspections == 2, "a write ends the memo: one more inspection");
	}
}

void TestModel() {
	constexpr uint32_t seeds = 4000;
	const auto         exact = Run(Rule::Exact, seeds);
	Check(exact.accepted > 200, "the exact rule accepts a fair share of aliased cases");
	Check(exact.wrong_bytes == 0, "exact: accepted inspections read the newest bytes");
	Check(exact.wrong_decision == 0, "exact: the GPU decision equals the CPU fallback's");
	Check(exact.target_hit == 0, "exact: never with the target over its metadata");

	const auto owners = Run(Rule::AcceptOwners, seeds);
	Check(owners.wrong_bytes > 0, "mutation 'accept owners' (=2) reads stale bytes: caught");
	const auto no_target = Run(Rule::IgnoreTarget, seeds);
	Check(no_target.target_hit > 0, "mutation 'ignore the target' is caught");
	const auto strict = Run(Rule::NoGpuModified, seeds);
	Check(strict.wrong_bytes == 0 && strict.target_hit == 0, "=1 rule is safe too");
	Check(strict.accepted < exact.accepted,
	      "the exact rule accepts strictly more than =1 (GPU-modified non-owners)");
	std::printf("DccAliasExactTests: model %u seeds: exact accepted %u, =1 accepted %u, =2 stale %u\n",
	            seeds, exact.accepted, strict.accepted, owners.wrong_bytes);
}

// The model's central claim, directly: after the compute pass rewrote the whole metadata as a
// buffer, no earlier surface owns any of it, so a GPU-modified alias does not block.
void TestComputeWriteDisowns() {
	Model m;
	m.images.push_back(ModelImage {0, kMetaBegin, {}, {}});
	ModelImage transient;
	transient.begin = kMetaBegin - 16;
	transient.size  = 40;
	m.images.push_back(transient);
	m.GpuImageWrite(1, transient.begin, transient.size, 0x40); // rendered earlier in the frame
	auto facts = m.AliasFacts();
	Check(facts.size() == 1 && facts[0].owns_metadata_bytes, "rendered surface owns the bytes");
	Check(Dae::Decide(facts) == Dae::Verdict::RefuseOwner, "so the rule refuses before the pass");
	m.GpuBufferWrite(kMetaBegin, kMetaSize, 0x20); // the keys' compute pass
	facts = m.AliasFacts();
	Check(facts.size() == 1 && facts[0].gpu_modified && !facts[0].owns_metadata_bytes,
	      "after the pass: GPU-modified, owns no metadata byte");
	Check(Dae::Decide(facts) == Dae::Verdict::Accept, "and the rule accepts");
	Check(m.GpuInspectionBytes() == m.TruthBytes() && m.CpuFallbackBytes() == m.TruthBytes(),
	      "both paths read the pass's keys");
	// A surface rendered over the keys after the pass owns them again: refused.
	m.GpuImageWrite(1, kMetaBegin, 4, 0x60);
	Check(Dae::Decide(m.AliasFacts()) == Dae::Verdict::RefuseOwner, "a later render refuses");
}

void TestSiteLedger() {
	using CpGaps::Site;
	CpGaps::SiteLedger ledger;
	const auto         start = ledger.ticks;
	const bool         outer = ledger.Enter(Site::DccReadback);
	Check(outer, "first entry is outermost");
	const bool inner = ledger.Enter(Site::DccReadback);
	Check(!inner, "re-entry is not outermost");
	ledger.Exit(Site::DccReadback, inner, 0);
	ledger.Exit(Site::DccReadback, outer, 500);
	Check(ledger.calls[0] == 1 && ledger.ticks[0] == 500, "a re-entered site counts once");
	Check(ledger.depth[0] == 0, "depth back to zero");
	const bool cmask = ledger.Enter(Site::CmaskReadback);
	ledger.Exit(Site::CmaskReadback, cmask, 70);
	const auto delta = ledger.Since(start);
	Check(delta[0] == 500 && delta[1] == 70, "per-site delta since a snapshot");
	auto later = ledger.ticks;
	ledger.ticks = {}; // interval reset while a snapshot is held
	const auto clipped = ledger.Since(later);
	Check(clipped[0] == 0 && clipped[1] == 0, "a reset never yields a wrapped delta");
	Check(std::string(CpGaps::SiteName(Site::DccReadback)) == "dcc" &&
	          std::string(CpGaps::SiteName(Site::CmaskReadback)) == "cmask" &&
	          std::string(CpGaps::SiteName(Site::CpRead)) == "cpread" &&
	          std::string(CpGaps::SiteName(Site::SrtReady)) == "srt",
	      "site names (the CpPass nested_<name>_ms columns)");
	Check(CpGaps::SiteCount == 4, "four sites");
	// Different sites nest independently: an SRT readiness read inside a CP read counts in both.
	CpGaps::SiteLedger nest;
	const bool         cp  = nest.Enter(Site::CpRead);
	const bool         srt = nest.Enter(Site::SrtReady);
	Check(cp && srt, "each site's first entry is its outermost");
	nest.Exit(Site::SrtReady, srt, 30);
	nest.Exit(Site::CpRead, cp, 40);
	Check(nest.ticks[static_cast<size_t>(Site::CpRead)] == 40 &&
	          nest.ticks[static_cast<size_t>(Site::SrtReady)] == 30,
	      "nested different sites both count");
	// DrawPassTotals carry one slot per site, zero by default.
	CpGaps::DrawPassTotals totals;
	Check(totals.nested_site.size() == CpGaps::SiteCount && totals.nested_site[0] == 0,
	      "pass totals have the site slots");
}

} // namespace

int main() {
	TestParse();
	TestDecideTable();
	TestSliceClears();
	TestCountersAndLine();
	TestMemoPredicates();
	TestMemo();
	TestModel();
	TestComputeWriteDisowns();
	TestSiteLedger();
	std::printf("DccAliasExactTests: %d checks passed\n", g_checks);
	return 0;
}
