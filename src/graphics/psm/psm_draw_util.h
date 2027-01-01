#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_

// psmetal: the parts of psm_draw that need no Metal (tests/psm/psm_draw_util_test.cpp).

#include "graphics/guest_gpu/hardwareContext.h"
#include "graphics/psm/psm.h"
#include "graphics/psm/psm_draw.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm {

// --- scissor (host_gpu/renderer/debug.cpp calc_final_scissor) ------------------------------------

struct Rect {
	int left = 0, top = 0, right = 0, bottom = 0;
	[[nodiscard]] bool Valid() const { return right > left && bottom > top; }
};

inline Rect Intersect(const Rect& a, const Rect& b) {
	return {std::max(a.left, b.left), std::max(a.top, b.top), std::min(a.right, b.right),
	        std::min(a.bottom, b.bottom)};
}

// --- draws that can write nothing ----------------------------------------------------------------

// The programs (a key of the stages' guest programs) found to write no memory, so that the next draw of
// an occlusion query's box is left out before its resources are looked up. One thread adds, another may
// ask. A key that does not fit is never found, which costs only time.
class KnownPrograms {
public:
	static constexpr uint32_t Slots = 512, Probes = 8;

	void Add(uint64_t key) {
		for (uint32_t i = 0; i < Probes && key != 0; i++) {
			uint64_t empty = 0;
			auto&    slot  = m_keys[Slot(key, i)];
			if (slot.compare_exchange_strong(empty, key, std::memory_order_relaxed) || empty == key) {
				return;
			}
		}
	}
	[[nodiscard]] bool Has(uint64_t key) const {
		for (uint32_t i = 0; i < Probes && key != 0; i++) {
			const auto found = m_keys[Slot(key, i)].load(std::memory_order_relaxed);
			if (found == key) return true;
			if (found == 0) return false;
		}
		return false;
	}

private:
	static uint32_t Slot(uint64_t key, uint32_t i) {
		return static_cast<uint32_t>(((key ^ (key >> 32u)) + i) % Slots);
	}
	std::atomic<uint64_t> m_keys[Slots] {};
};

// What a pass lets a draw write, its shaders aside.
[[nodiscard]] inline bool WritesTargets(uint32_t color_mask, bool depth_bound, bool depth_write, bool depth_clear,
                                        bool stencil_write, bool stencil_clear) {
	return color_mask != 0 || (depth_bound && (depth_write || depth_clear || stencil_write || stencil_clear));
}

inline bool ClipRuleMask(uint16_t rule, uint8_t& mask) {
	for (uint32_t candidate = 0; candidate < 16; candidate++) {
		uint16_t bits = 0;
		for (uint32_t combination = 0; combination < 16; combination++) {
			if ((combination & candidate) == candidate) {
				bits |= static_cast<uint16_t>(1u << combination);
			}
		}
		if (bits == rule) {
			mask = static_cast<uint8_t>(candidate);
			return true;
		}
	}
	return false;
}

inline Rect FinalScissor(const HW::ScreenViewport& vp, const HW::ScanModeControl& smc, uint32_t index,
                  uint32_t width, uint32_t height) {
	Rect       final {vp.screen_scissor_left, vp.screen_scissor_top, vp.screen_scissor_right,
	                  vp.screen_scissor_bottom};
	const auto add = [&](Rect r, bool window_offset) {
		if (window_offset) {
			r.left += vp.window_offset_x;
			r.right += vp.window_offset_x;
			r.top += vp.window_offset_y;
			r.bottom += vp.window_offset_y;
		}
		final = Intersect(final, r);
	};
	add({vp.window_scissor_left, vp.window_scissor_top, vp.window_scissor_right,
	     vp.window_scissor_bottom},
	    vp.window_scissor_window_offset_enable);
	add({vp.generic_scissor_left, vp.generic_scissor_top, vp.generic_scissor_right,
	     vp.generic_scissor_bottom},
	    vp.generic_scissor_window_offset_enable);
	const auto& v = vp.viewports[index];
	if (smc.vport_scissor_enable) {
		add({v.viewport_scissor_left, v.viewport_scissor_top, v.viewport_scissor_right,
		     v.viewport_scissor_bottom},
		    v.viewport_scissor_window_offset_enable);
	}
	if (vp.clip_rect_rule == 0) {
		final = {};
	} else if (vp.clip_rect_rule != 0xffffu) {
		uint8_t mask = 0;
		if (ClipRuleMask(vp.clip_rect_rule, mask)) {
			for (uint32_t i = 0; i < 4; i++) {
				if ((mask & (1u << i)) != 0) {
					add({vp.clip_rect_left[i], vp.clip_rect_top[i], vp.clip_rect_right[i],
					     vp.clip_rect_bottom[i]},
					    vp.clip_rect_window_offset_enable[i]);
				}
			}
		} else {
			Unsupported("clip-rect rule");
		}
	}
	const int w  = static_cast<int>(width);
	const int h  = static_cast<int>(height);
	final.left   = std::clamp(final.left, 0, w);
	final.right  = std::clamp(final.right, 0, w);
	final.top    = std::clamp(final.top, 0, h);
	final.bottom = std::clamp(final.bottom, 0, h);
	if (!final.Valid()) {
		final = {};
	}
	return final;
}

// A fan or quad list of `count` vertices as a triangle list (the first vertex of each triangle is
// the one Vulkan calls provoking). guest: the draw's own indices, or empty.
inline void ExpandFans(std::vector<uint32_t>& out, uint32_t count, uint32_t per_fan,
                const std::vector<uint32_t>& guest) {
	out.clear();
	const auto index = [&](uint32_t i) { return guest.empty() ? i : guest[i]; };
	for (uint32_t base = 0; base + per_fan <= count; base += per_fan) {
		for (uint32_t i = 0; i + 2 < per_fan; i++) {
			out.push_back(index(base + i + 1));
			out.push_back(index(base + i + 2));
			out.push_back(index(base));
		}
	}
}

// Whether a draw is an object with a depth of its own (DB_DEPTH_CONTROL: its test, its write, the compare function):
// left out of a frame, it is not there, and what is behind it shows. Any other draw leaves a hole in the picture: what a
// depth pre-pass has drawn already (an equal test, or no depth of its own: nothing behind it is drawn), a pass over the
// whole picture, a light that is added to it. A quad may be as large as the picture.
[[nodiscard]] constexpr bool StandsAlone(bool depth_test, bool depth_write, uint32_t compare, uint32_t vertices) {
	constexpr uint32_t Never = 0, Equal = 2, Always = 7;
	return depth_test && depth_write && compare != Never && compare != Equal && compare != Always && vertices > 6;
}

// How long draws wait for shaders and pipelines that are not built yet. A draw into a target the
// game renders every frame (that StandsAlone) waits only while the frame's budget lasts and is then skipped: the next
// frame draws it again. Anything else (a target younger than RecurrentFrames frames or drawn now and
// then, a small or depth-only target: a cached shadow map, a probe, a lookup table) waits until the
// pipeline is there: skipped, its contents would be missing for good.
class PipelineBudget {
public:
	static constexpr uint32_t RecurrentFrames = 4;
	static constexpr uint32_t SmallPixels     = 1280u * 720u;
	static constexpr uint32_t MostLeftOut     = 16; // draws of a frame; more are not an object but the scene

	explicit PipelineBudget(uint64_t budget_ns): m_budget_ns(budget_ns) {}

	// Once for every draw (cheap while the target stays the same). True: another target or frame.
	bool NoteTarget(uint64_t target, uint64_t frame) {
		if (target == m_target && frame == m_frame) {
			return false;
		}
		if (frame != m_frame) {
			m_frame    = frame;
			m_spent_ns = 0;
			m_left_out = 0;
		}
		m_target = target;
		auto& t  = m_targets[target];
		if (t.streak == 0 || frame > t.last + 1) {
			t.streak = 1;
		} else if (frame == t.last + 1) {
			t.streak++;
		}
		t.last      = frame;
		m_recurrent = t.streak >= RecurrentFrames;
		return true;
	}
	// The noted target's draws must not be lost.
	[[nodiscard]] bool MustWait(uint32_t width, uint32_t height, bool has_color) const {
		return !m_recurrent || !has_color || uint64_t {width} * height < SmallPixels;
	}
	[[nodiscard]] uint64_t RemainingNs() const {
		return m_spent_ns >= m_budget_ns ? 0 : m_budget_ns - m_spent_ns;
	}
	void Spend(uint64_t ns) { m_spent_ns += ns; }
	// A draw of this frame was left out; and whether no other one may be.
	void               NoteLeftOut() { m_left_out++; }
	[[nodiscard]] bool LeftOutEnough() const { return m_left_out >= MostLeftOut; }

private:
	struct Target {
		uint64_t last   = 0;
		uint32_t streak = 0; // consecutive frames that drew to it
	};
	std::unordered_map<uint64_t, Target> m_targets;
	uint64_t m_budget_ns = 0, m_spent_ns = 0;
	uint64_t m_target = 0, m_frame = UINT64_MAX;
	uint32_t m_left_out  = 0; // of the frame's draws
	bool     m_recurrent = false;
};

// The same for dispatches, which may lose far more: a dispatch is left out of a frame only when all
// it writes are pictures of at least SmallPixels that a dispatch has written anew in each of the
// last RecurrentFrames frames, with nothing else in their memory meanwhile (a game's transient
// surfaces share it). What it writes besides pictures, or reads of them, is the caller's to check.
class KernelBudget {
public:
	static constexpr uint32_t RecurrentFrames = 4;
	static constexpr uint64_t SmallPixels     = 1280u * 720u;
	static constexpr uint64_t AnyDraw         = UINT64_MAX; // the shape of a draw's target

	explicit KernelBudget(uint64_t budget_ns): m_budget_ns(budget_ns) {}

	// A picture was written. shape: its size and format.
	void NoteWrite(uint64_t address, uint64_t shape, uint64_t frame) {
		auto& p = m_pictures[address];
		if (p.streak == 0 || p.shape != shape || frame > p.last + 1) {
			p.streak = 1; // new, not last frame, or another surface in the same memory
		} else if (frame == p.last + 1) {
			p.streak++;
		}
		p.shape = shape;
		p.last  = frame;
	}
	// It comes back every frame: missing once, it shows the frame before.
	[[nodiscard]] bool EveryFrame(uint64_t address, uint64_t shape, uint64_t frame) const {
		const auto it = m_pictures.find(address);
		return it != m_pictures.end() && shape != AnyDraw && it->second.shape == shape &&
		       it->second.streak >= RecurrentFrames && frame <= it->second.last + 1;
	}
	[[nodiscard]] uint64_t RemainingNs(uint64_t frame) const {
		return frame != m_frame ? m_budget_ns : m_budget_ns - std::min(m_spent_ns, m_budget_ns);
	}
	void Spend(uint64_t frame, uint64_t ns) {
		if (frame != m_frame) {
			m_frame    = frame;
			m_spent_ns = 0;
		}
		m_spent_ns += ns;
	}

private:
	struct Picture {
		uint64_t shape = 0, last = 0;
		uint32_t streak = 0;
	};
	std::unordered_map<uint64_t, Picture> m_pictures;
	uint64_t m_budget_ns = 0, m_spent_ns = 0, m_frame = UINT64_MAX;
};

// Whether a triangle strip of 4 vertices, or a triangle of 3, covers the whole clip space [-1, 1]^2.
inline bool CornersCoverClipSpace(const float* x, const float* y, uint32_t count) {
	const auto corner = [&](uint32_t i) { return std::fabs(x[i]) == 1.0f && std::fabs(y[i]) == 1.0f; };
	if (count == 4) {
		uint32_t corners = 0;
		for (uint32_t i = 0; i < 4; i++) {
			if (corner(i)) {
				corners |= 1u << ((x[i] > 0 ? 1u : 0u) | (y[i] > 0 ? 2u : 0u));
			}
		}
		// The strip's middle two vertices are opposite corners.
		return corners == 0xfu && x[1] == -x[2] && y[1] == -y[2];
	}
	if (count != 3) {
		return false;
	}
	// A right angle in one corner, with legs of at least twice the clip space.
	for (uint32_t i = 0; i < 3; i++) {
		const uint32_t j = (i + 1u) % 3u, k = (i + 2u) % 3u;
		const auto     legs = [&](uint32_t h, uint32_t v) {
			return y[h] == y[i] && x[v] == x[i] && (x[h] - x[i]) * -x[i] >= 4.0f &&
			       (y[v] - y[i]) * -y[i] >= 4.0f;
		};
		if (corner(i) && (legs(j, k) || legs(k, j))) {
			return true;
		}
	}
	return false;
}

// Which of a few GPU-written copies of an indirect record a draw uses: the newest one the GPU is done
// with, so that nothing waits. done(tick): the GPU has completed that tick.
class DelayedRing {
public:
	static constexpr uint32_t Size   = 4;
	static constexpr uint64_t MaxAge = 8; // frames: an older copy is of another time, not of this draw

	// The copy for a draw of this frame; -1: none (the draw is left out).
	template <class Done>
	[[nodiscard]] int Newest(uint64_t frame, Done done) const {
		int best = -1;
		for (uint32_t i = 0; i < Size; i++) {
			const auto& slot = m_slots[i];
			if (slot.serial != 0 && done(slot.tick) && frame - slot.frame <= MaxAge &&
			    (best < 0 || slot.serial > m_slots[best].serial)) {
				best = static_cast<int>(i);
			}
		}
		return best;
	}
	// Where the next copy goes: never a slot still with the GPU, nor `keep` (Newest's). -1: none.
	template <class Done>
	[[nodiscard]] int Writable(int keep, Done done) const {
		int best = -1;
		for (uint32_t i = 0; i < Size; i++) {
			const auto& slot = m_slots[i];
			if (static_cast<int>(i) != keep && (slot.serial == 0 || done(slot.tick)) &&
			    (best < 0 || slot.serial < m_slots[best].serial)) {
				best = static_cast<int>(i);
			}
		}
		return best;
	}
	// The copy written just before `newest` (the frame before its frame), when the GPU is done with it; -1: none.
	template <class Done>
	[[nodiscard]] int Before(int newest, Done done) const {
		if (newest < 0 || m_slots[newest].serial < 2) {
			return -1;
		}
		for (uint32_t i = 0; i < Size; i++) {
			const auto& slot = m_slots[i];
			if (slot.serial == m_slots[newest].serial - 1 && done(slot.tick)) {
				return static_cast<int>(i);
			}
		}
		return -1;
	}
	void Written(int slot, uint64_t tick, uint64_t frame) { m_slots[slot] = {tick, frame, ++m_serial}; }

private:
	struct Slot {
		uint64_t tick = 0, frame = 0, serial = 0; // serial 0: never written
	};
	Slot     m_slots[Size];
	uint64_t m_serial = 0;
};

// One T for each of at most Max addresses. A new address takes over the T of the one not asked for the
// longest time, when that is IdleFrames ago (a level that is gone). Addresses that only ever come once
// (a ring of records) would never have a result: after Max of those taken over, no more are.
template <class T, uint32_t Max = 16, uint64_t IdleFrames = 120>
class RecentAddresses {
public:
	// Null: no room (the caller does without). *reused: it held another address's contents.
	T* Get(uint64_t address, uint64_t frame, bool* reused) {
		*reused = false;
		if (const auto it = m_entries.find(address); it != m_entries.end()) {
			it->second.used = frame;
			it->second.uses++;
			return &it->second.value;
		}
		if (m_entries.size() < Max) {
			auto& entry = m_entries[address];
			entry.used  = frame;
			return &entry.value;
		}
		auto oldest = m_entries.begin();
		for (auto it = m_entries.begin(); it != m_entries.end(); ++it) {
			if (it->second.used < oldest->second.used) {
				oldest = it;
			}
		}
		if (frame - oldest->second.used < IdleFrames || m_once >= Max) {
			m_refused++;
			return nullptr;
		}
		m_once += oldest->second.uses == 0 ? 1 : 0;
		m_evicted++;
		auto node          = m_entries.extract(oldest);
		node.key()         = address;
		node.mapped().used = frame;
		node.mapped().uses = 0;
		*reused            = true;
		return &m_entries.insert(std::move(node)).position->second.value;
	}
	[[nodiscard]] uint64_t Refused() const { return m_refused; }
	[[nodiscard]] uint64_t Evicted() const { return m_evicted; }

private:
	struct Entry {
		T        value {};
		uint64_t used = 0, uses = 0; // frame; times asked for again
	};
	std::unordered_map<uint64_t, Entry> m_entries;
	uint64_t                            m_refused = 0, m_evicted = 0;
	uint32_t                            m_once = 0;
};

// NPS5_PSM_MESH_STEADY (on with NPS5_PSM_NATIVE_MESH_INDIRECT=3; =0 the old way): what a draw does with the newest converted
// record (one or two frames old) and the one converted the frame before it (null: none). The old result is drawn only while the
// record holds still: a record that changed between two frames (particles that are born, die or move in the game's ring) is read on
// the CPU for this frame, as mode 0 does, because a stale count, first index or index address with this frame's buffers draws
// particles whose data is not there (the black liquid of a broken goo blob, USER playtest 12-13). Two empty results: nothing.
enum class StaleRecord : uint8_t { Nothing, Draw, Cpu };
[[nodiscard]] inline StaleRecord SteadyRecord(const uint32_t newest[10], const uint32_t* before) {
	const bool empty = newest[0] == 0 || newest[1] == 0 || newest[4] == 0;
	if (before == nullptr) {
		return empty ? StaleRecord::Nothing : StaleRecord::Cpu;
	}
	for (uint32_t i = 0; i < 10; i++) {
		if (newest[i] != before[i]) {
			return StaleRecord::Cpu;
		}
	}
	return empty ? StaleRecord::Nothing : StaleRecord::Draw;
}

// The direct draw of a converted record (psm_ngg.h ConvertMeshRecord); false: it draws nothing.
inline bool DirectMeshDraw(const uint32_t out[10], const DrawArgs& indirect, DrawArgs& direct) {
	if (out[0] == 0 || out[1] == 0 || out[4] == 0) {
		return false;
	}
	const bool indexed = indirect.kind == DrawArgs::Kind::IndexedIndirect;
	direct             = {};
	direct.kind        = indexed ? DrawArgs::Kind::Indexed : DrawArgs::Kind::Auto;
	direct.index_count = out[4];
	direct.instance_count = out[1];
	if (indexed) {
		direct.index_addr  = uint64_t {out[8]} | (uint64_t {out[9]} << 32u);
		direct.base_vertex = static_cast<int32_t>(out[5]);
		direct.index_type  = indirect.index_type;
	} else {
		direct.first_vertex = out[5];
	}
	direct.first_instance             = out[6];
	direct.offsets_from_args          = true;
	direct.render_target_slice_offset = indirect.render_target_slice_offset;
	return true;
}

// NPS5_PSM_NATIVE_MESH_INDIRECT=4 (meshdesign 12-13): the record of an indirect mesh draw is converted on the GPU in the
// same frame and drawn from that, no CPU read, once its site has proved itself. A site: one record address (and the
// inputs its conversion was made with). New: first seen, its inputs or writers changed, or no draw of it for idle_ns.
// Then for `prove` draws (NPS5_PSM_MESH_PROVE, 3) the draw reads the record on the CPU, as mode 0, and the GPU's conversion
// of the same record is compared with the CPU twin's of the words the CPU read: all equal -> Trusted (GPU from then on);
// one difference -> Refused (CPU, as mode 0) until the idle restart (a level's end). prove = MeshProveAll: every draw is
// compared and drawn from the CPU (watch). NPS5_PSM_MESH_PROVE_NONZERO=1 (default off): also require at least one
// non-empty equal compare before Trusted. Pure: psm_draw_util_test / psm_mesh4_v2_test.
enum class MeshPath : uint8_t { Gpu, Prove, Cpu };
inline constexpr uint32_t MeshProveAll = UINT32_MAX;
// Whether a converted indirect mesh record (psm_ngg.h ConvertMeshRecord) draws non-empty work.
[[nodiscard]] constexpr bool MeshRecordNonZero(const uint32_t out[10]) {
	return out[0] != 0 && out[1] != 0 && out[4] != 0;
}
struct MeshSite {
	enum class State : uint8_t { New, Proving, Trusted, Refused };
	State    state          = State::New;
	uint64_t inputs         = 0, writers = 0; // what it was proved with
	uint32_t proved         = 0;              // equal compares
	uint32_t gen            = 0;              // a compare of an older generation is not counted
	uint64_t last_ns        = 0;              // its last draw
	bool     nonzero_proved = false;          // at least one non-empty equal compare in this generation
	// A draw of the site at `now`: which path. *gen_out: the generation a Prove compare belongs to.
	MeshPath Draw(uint64_t in, uint64_t wr, uint64_t now, uint64_t idle_ns, uint32_t prove, uint32_t* gen_out = nullptr) {
		const bool idle = last_ns != 0 && now >= last_ns + idle_ns;
		last_ns         = now;
		if (state == State::New || idle || (state != State::Refused && (in != inputs || wr != writers))) {
			state          = prove == 0 ? State::Trusted : State::Proving;
			inputs         = in;
			writers        = wr;
			proved         = 0;
			nonzero_proved = false;
			gen++;
		}
		if (gen_out != nullptr) {
			*gen_out = gen;
		}
		switch (state) {
			case State::Trusted: return MeshPath::Gpu;
			case State::Proving: return MeshPath::Prove;
			default: return MeshPath::Cpu;
		}
	}
	// What a Prove draw's compare found. Returns true when the site went Refused by it.
	// nonzero: the compared record drew non-empty work; require_nonzero: NPS5_PSM_MESH_PROVE_NONZERO=1 (default off).
	bool Result(uint32_t of_gen, bool equal, uint32_t prove, bool nonzero = false, bool require_nonzero = false) {
		if (of_gen != gen || state != State::Proving) {
			return false;
		}
		if (!equal) {
			state = State::Refused;
			return true;
		}
		if (nonzero) {
			nonzero_proved = true;
		}
		if (proved < UINT32_MAX) {
			++proved;
		}
		if (prove != MeshProveAll && proved >= prove && (!require_nonzero || nonzero_proved)) {
			state = State::Trusted;
		}
		return false;
	}
};
// NPS5_PSM_MESH_PROVE: 0..60 draws, "all" (watch), unset or junk: 3.
[[nodiscard]] inline uint32_t MeshProveDraws(const char* word) {
	if (word == nullptr || *word == '\0') {
		return 3;
	}
	if (std::strcmp(word, "all") == 0) {
		return MeshProveAll;
	}
	char*      end   = nullptr;
	const auto value = std::strtoll(word, &end, 10);
	return end != word && *end == '\0' && value >= 0 && value <= 60 ? static_cast<uint32_t>(value) : 3u;
}
// NPS5_PSM_MESH_PROVE_NONZERO: "1" requires at least one non-empty equal compare before Trusted; default off.
[[nodiscard]] inline bool MeshProveNonZero(const char* word) {
	return word != nullptr && std::strcmp(word, "1") == 0;
}
// Which mode-4 draws may take the GPU path at all (the rest read on the CPU, as mode 0). One reason per draw, the first.
enum class MeshRefusal : uint8_t { None, Count, Split, Restart, NoSize, NoRoom, NoKernel, Total };
[[nodiscard]] inline MeshRefusal MeshEligible(uint32_t max_count, uint64_t count_addr, uint32_t split_groups, bool restart,
                                              bool indexed, uint32_t index_buffer_size) {
	if (max_count != 1 || count_addr != 0) return MeshRefusal::Count;
	if (split_groups != 0) return MeshRefusal::Split;
	if (restart) return MeshRefusal::Restart;
	if (indexed && index_buffer_size == 0) return MeshRefusal::NoSize;
	return MeshRefusal::None;
}

// NPS5_PSM_RECT_INDIRECT (psm_draw.mm): what psm_rect_indirect makes of one non-indexed indirect record of a rectangle list
// {vertex count, instances, first vertex, first instance}: six vertices for every three of the guest, the first vertex doubled
// (the rect-list vertex variant divides vertex_id again), nothing for an absurd record. The kernel text is the same arithmetic.
struct RectRecord {
	uint32_t vertices = 0, instances = 0, first = 0, first_instance = 0;
};
[[nodiscard]] constexpr RectRecord RectIndirectRecord(uint32_t vertex_count, uint32_t instance_count, uint32_t first_vertex,
                                                      uint32_t first_instance) {
	const uint32_t rects = vertex_count / 3u;
	const bool     ok    = rects <= 4194304u && instance_count <= 65536u;
	return {ok ? rects * 6u : 0u, ok ? instance_count : 0u, first_vertex * 2u, first_instance};
}

// NPS5_PSM_RECT_INDIRECT: whether an indirect rectangle-list draw is drawn natively (the rect vertex variant, records converted
// on the GPU). Only a non-indexed draw without vertex buffers that is not a mesh draw takes that variant, and the converter needs
// 4-byte aligned records (a single record's stride is not used). Every other indirect rectangle list is refused up front, so the
// caller's CPU read of the record draws it, as before the word (rcreview 12-15: with vertex buffers it was drawn as plain
// triangles; an odd stride dropped it).
[[nodiscard]] constexpr bool RectIndirectNative(bool on, bool indexed, bool mesh, uint32_t vertex_buffers, uint32_t max_count,
                                                uint64_t stride) {
	return on && !indexed && !mesh && vertex_buffers == 0 && (max_count <= 1u || stride % 4u == 0u);
}

// NPS5_PSM_REFUSE_LOG=1 (off, diagnostic): an indirect draw that goes back to its caller (whose CPU read of the record waits
// for the GPU work that wrote it) names why: the first `per_kind` of each (reason, primitive type), `total` lines in all.
// Not thread-safe: the caller holds a lock. `why` is a string literal (compared by pointer).
class RefusalLog {
public:
	explicit RefusalLog(uint32_t per_kind = 3, uint32_t kinds = 24, uint32_t total = 48)
	    : m_per_kind(per_kind), m_kinds(kinds), m_total(total) {}
	[[nodiscard]] bool Take(const char* why, uint32_t primitive) {
		if (m_logged >= m_total) return false;
		for (auto& k: m_seen) {
			if (k.why == why && k.primitive == primitive) {
				if (k.n >= m_per_kind) return false;
				k.n++;
				m_logged++;
				return true;
			}
		}
		if (m_seen.size() >= m_kinds) return false;
		m_seen.push_back({why, primitive, 1u});
		m_logged++;
		return true;
	}

private:
	struct Kind {
		const char* why;
		uint32_t    primitive, n;
	};
	uint32_t          m_per_kind, m_kinds, m_total, m_logged = 0;
	std::vector<Kind> m_seen;
};

// --- target-less pixel shaders without the DB flags that keep them running ------------------------

// NPS5_PSM_NOOP_PS_STORES=1 (default off, diagnostic/title word): a draw with no colour target and no
// depth/stencil whose DB_SHADER_CONTROL keeps none of the flags PixelShaderActive asks for (CB mode 0,
// target mask 0, EXEC_ON_NOOP clear) still gets its pixel program looked up. Only a program that writes
// buffers or images then draws, without attachments (the WritesMemory check further on); one that does
// not is left out as before. Anything other than exactly "1" is off.
inline bool NoopPsStoresOn(const char* v) {
	return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Whether the draw's pixel shader is prepared: the DB flags say so (active), or the word is on and the
// draw has a pixel shader and only lacks targets (not a target the renderer cannot take).
inline bool PixelProgramTried(bool active, bool word, bool pass_empty, bool target_unsupported, uint64_t ps_addr) {
	return active || (word && pass_empty && !target_unsupported && ps_addr != 0);
}

// --- vertex/pixel parameter linking -------------------------------------------------------------

// Whether the draw's vertex stage is linked to its pixel shader (ShaderLinkVertexPixelParameters: the
// relocated parameters and, with KYTY_PS_PER_VERTEX=unpack, the unpacked fields of custom-interpolation
// parameters it exports for the pixel shader). Rectangle lists never are (their vertex stage is not
// linked). Mesh programs were not linked either, so after one the pixel shader read undefined field
// inputs. NPS5_PSM_MESH_FIELDS=1 (default off; Wolverine profile) links them as vertex shaders are.
// Wolverine: the dithered skin prepass read its instance id and LOD fade from those fields and dropped
// most skin pixels.
[[nodiscard]] constexpr bool LinksPixelParameters(bool ps_active, bool mesh, bool rects, bool mesh_fields) {
	return ps_active && !rects && (!mesh || mesh_fields);
}

// --- start-up order -----------------------------------------------------------------------------

// True for the first caller only (thread-safe). psm's SetupCodegen (the recompiler's host state:
// bindless images, subgroups, per-vertex inputs, 64-bit atomics) runs from InitDevice before the
// prepare threads start, and again from the window set-up, where it is then a no-op.
inline bool FirstCall(std::atomic<bool>& done) {
	return !done.exchange(true, std::memory_order_acq_rel);
}

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_DRAW_UTIL_H_
