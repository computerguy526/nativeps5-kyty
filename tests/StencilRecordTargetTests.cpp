// KYTY_STENCIL_RECORD_TO_TARGET (graphics/host_gpu/renderer/cache/stencilRecordTarget.h): the
// decisions, the order of the steps and a small model of the texture cache's stencil association
// (sampled plane -> record at the depth bind -> colour target on the record -> next depth bind),
// with synthetic plane bytes. CPU only, no Vulkan device.

#include "graphics/host_gpu/renderer/cache/stencilRecordTarget.h"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

using namespace Libs::Graphics;
namespace Srt = StencilRecordTarget;

int g_checks = 0;

void Check(bool condition, const char* description) {
	g_checks++;
	if (!condition) {
		std::fprintf(stderr, "StencilRecordTargetTests: failed: %s\n", description);
		std::exit(1);
	}
}

Srt::Facts CopyableRecord() {
	Srt::Facts f;
	f.gate             = true;
	f.render_target    = true;
	f.record           = true;
	f.depth_alive      = true;
	f.plain_r8         = true;
	f.readable_stencil = true;
	f.plane_held       = true;
	return f;
}

void TestParse() {
	Check(!Srt::ParseSwitch(nullptr), "unset is off");
	Check(!Srt::ParseSwitch(""), "empty is off");
	Check(!Srt::ParseSwitch("0"), "0 is off");
	Check(Srt::ParseSwitch("1"), "1 is on");
	Check(!Srt::ParseSwitch("yes"), "other words are off");
}

void TestOverride() {
	const bool from_env = Srt::Enabled();
	Srt::Override().store(1);
	Check(Srt::Enabled(), "override 1 turns the switch on");
	Srt::Override().store(0);
	Check(!Srt::Enabled(), "override 0 turns the switch off");
	Srt::Override().store(-1);
	Check(Srt::Enabled() == from_env, "override -1 follows the environment again");
}

void TestDecide() {
	auto f = CopyableRecord();
	Check(Srt::Decide(f) == Srt::Plan::CopyHeld, "a held plane is copied from the stencil aspect");

	auto off = f;
	off.gate = false;
	Check(Srt::Decide(off) == Srt::Plan::Keep, "switch off: nothing changes (old behaviour)");
	auto texture = f;
	texture.render_target = false;
	Check(Srt::Decide(texture) == Srt::Plan::Keep, "a sampled lookup of a record is not touched");
	auto plain = f;
	plain.record = false;
	Check(Srt::Decide(plain) == Srt::Plan::Keep, "a colour target that is no record is not touched");

	auto guest = f;
	guest.guest_newer = true;
	Check(Srt::Decide(guest) == Srt::Plan::DetachGuest, "newer guest bytes win over the plane");
	guest.plain_r8 = false;
	Check(Srt::Decide(guest) == Srt::Plan::DetachGuest, "newer guest bytes win whatever the shape");

	auto shape = f;
	shape.plain_r8 = false;
	Check(Srt::Decide(shape) == Srt::Plan::DetachOnly, "a backing that cannot take the plane");
	auto gone = f;
	gone.depth_alive = false;
	Check(Srt::Decide(gone) == Srt::Plan::DetachOnly, "a record whose depth image is gone");
	auto msaa = f;
	msaa.readable_stencil = false;
	Check(Srt::Decide(msaa) == Srt::Plan::DetachOnly, "an unreadable stencil aspect");

	auto swapped = f;
	swapped.plane_held = false;
	Check(Srt::Decide(swapped) == Srt::Plan::DetachOnly,
	      "KYTY_PRESERVE_STENCIL: another plane held and no saved copy");
	swapped.saved_plane = true;
	Check(Srt::Decide(swapped) == Srt::Plan::CopySaved,
	      "KYTY_PRESERVE_STENCIL: another plane held, the saved copy is copied");
	swapped.readable_stencil = false;
	Check(Srt::Decide(swapped) == Srt::Plan::CopySaved,
	      "the saved copy does not need a readable stencil aspect");

	for (auto plan: {Srt::Plan::Keep, Srt::Plan::CopyHeld, Srt::Plan::CopySaved,
	                 Srt::Plan::DetachGuest, Srt::Plan::DetachOnly}) {
		Check(std::string(Srt::Name(plan)) != "?", "every plan has a name");
	}
}

void TestKeepApart() {
	// Switch off: exactly KYTY_STENCIL_TARGETS_APART's rule.
	for (bool converted: {false, true}) {
		Check(!Srt::KeepApart(false, false, true, converted), "off/off: a target is taken");
		Check(Srt::KeepApart(true, false, true, converted), "targets apart: a target is kept apart");
		Check(!Srt::KeepApart(true, false, false, converted), "targets apart: a texture is taken");
	}
	// Switch on: a converted image is never taken again, with or without targets apart.
	Check(Srt::KeepApart(false, true, false, true), "converted, not yet a target: kept apart");
	Check(Srt::KeepApart(false, true, true, true), "converted target: kept apart");
	Check(!Srt::KeepApart(false, true, true, false), "an unconverted target follows targets apart");
	Check(!Srt::KeepApart(false, true, false, false), "a sampled image is still taken as the record");
}

void TestStaleAndOverlap() {
	Check(!Srt::StaleColorTarget(true, false, false), "a registered plain image is acquired");
	Check(Srt::StaleColorTarget(true, true, false), "a record exits (the bug)");
	Check(Srt::StaleColorTarget(false, false, false), "an unregistered image exits");
	Check(Srt::StaleColorTarget(true, false, true), "a rebind-pending image exits");
	const auto same = Srt::Overlap(1440, 810, 1440, 810);
	Check(same.width == 1440 && same.height == 810 && same.Bytes() == 1440u * 810u,
	      "equal backings copy everything");
	const auto smaller = Srt::Overlap(1920, 1080, 1440, 810);
	Check(smaller.width == 1440 && smaller.height == 810, "the smaller backing bounds the copy");
	Check(Srt::Overlap(0, 810, 1440, 810).Empty(), "an empty backing copies nothing");
}

struct RecordingOps {
	std::string calls;
	void        Detach() { calls += "D"; }
	void        CopyHeld() { calls += "H"; }
	void        CopySaved() { calls += "S"; }
	void        MarkConverted(Srt::Plan) { calls += "M"; }
};

void TestApplyOrder() {
	RecordingOps keep;
	auto         off = CopyableRecord();
	off.gate         = false;
	Check(Srt::Apply(keep, off) == Srt::Plan::Keep && keep.calls.empty(),
	      "switch off: no step runs");
	RecordingOps held;
	Check(Srt::Apply(held, CopyableRecord()) == Srt::Plan::CopyHeld && held.calls == "DHM",
	      "detach, then copy the stencil aspect, then mark");
	RecordingOps saved;
	auto         swapped = CopyableRecord();
	swapped.plane_held   = false;
	swapped.saved_plane  = true;
	Check(Srt::Apply(saved, swapped) == Srt::Plan::CopySaved && saved.calls == "DSM",
	      "detach, then copy the saved plane, then mark");
	RecordingOps guest;
	auto         newer = CopyableRecord();
	newer.guest_newer  = true;
	Check(Srt::Apply(guest, newer) == Srt::Plan::DetachGuest && guest.calls == "DM",
	      "newer guest bytes: detach and mark, no copy");
}

// A model of the texture cache around one depth/stencil image and its plane P (the cache's own
// rules, reduced to what this switch touches). Images at P are either sampled/colour R8 images
// (found by the exact-backing lookup) or bare records AssociateStencil made (never found by it).
struct Model {
	static constexpr uint32_t W = 16, H = 8, N = W * H;

	struct Img {
		bool                 r8         = true;
		bool                 registered = true;
		bool                 record     = false; // depth_id
		bool                 target     = false; // usage.render_target
		bool                 converted  = false;
		bool                 cpu_dirty  = false;
		std::vector<uint8_t> colour     = std::vector<uint8_t>(N, 0);
	};

	bool                 gate          = false;
	bool                 targets_apart = false;
	bool                 exited        = false;
	std::vector<uint8_t> guest         = std::vector<uint8_t>(N, 0);
	std::vector<uint8_t> stencil       = std::vector<uint8_t>(N, 0); // the depth's stencil aspect
	std::vector<int>     records;                                    // Image::stencil_ids
	std::vector<Img>     images;

	// FindImageWithSameBacking: the last registered R8 image at P.
	int Find() const {
		int found = -1;
		for (int i = 0; i < static_cast<int>(images.size()); i++) {
			if (images[i].r8 && images[i].registered) found = i;
		}
		return found;
	}
	int Insert(bool r8) {
		Img img;
		img.r8     = r8;
		img.colour = guest; // first upload
		images.push_back(img);
		return static_cast<int>(images.size()) - 1;
	}
	int Sample() {
		const int found = Find();
		return found >= 0 ? found : Insert(true);
	}
	// FindDepthTarget -> AssociateStencil -> RefreshImage(record).
	void BindDepth() {
		int association = -1;
		for (int i = 0; i < static_cast<int>(images.size()); i++) {
			if (Srt::KeepApart(targets_apart, gate, images[i].target, images[i].converted)) continue;
			association = i;
		}
		bool fresh = false;
		if (association < 0) {
			association = Insert(false);
			fresh       = true;
		}
		auto& record = images[association];
		if (!record.record) {
			record.record = true;
			records.push_back(association);
		}
		if (fresh || record.cpu_dirty) {
			stencil          = guest; // a new or CPU-dirty record uploads the guest bytes
			record.cpu_dirty = false;
		}
	}
	void DrawStencil(uint8_t value) { stencil.assign(N, value); }
	void CpuWritePlane(uint8_t value) {
		guest.assign(N, value);
		for (auto& img: images) img.cpu_dirty = true;
	}

	struct Ops {
		Model& m;
		int    id;
		void   Detach() {
			  std::vector<int> kept;
			  for (int r: m.records) {
				  if (r != id) kept.push_back(r);
			  }
			  m.records          = kept;
			  m.images[id].record = false;
		}
		void CopyHeld() { m.images[id].colour = m.stencil; }
		void CopySaved() { Check(false, "the model has no saved planes"); }
		void MarkConverted(Srt::Plan) { m.images[id].converted = true; }
	};

	// FindImage(colour target) -> FindRenderTarget. Returns the image, -1 on the exit.
	int BindColour() {
		int id = Find();
		if (id < 0) id = Insert(true);
		auto& img = images[id];
		if (img.record && gate) {
			Srt::Facts f;
			f.gate             = gate;
			f.render_target    = true;
			f.record           = true;
			f.depth_alive      = true;
			f.plain_r8         = img.r8;
			f.readable_stencil = true;
			f.guest_newer      = img.cpu_dirty;
			Ops ops {*this, id};
			(void)Srt::Apply(ops, f);
		}
		if (Srt::StaleColorTarget(images[id].registered, images[id].record, false)) {
			exited = true;
			return -1;
		}
		if (images[id].cpu_dirty) { // the target's RefreshImage(Write)
			images[id].colour    = guest;
			images[id].cpu_dirty = false;
		}
		images[id].target = true;
		return id;
	}
	void DrawColour(int id, uint8_t value) { images[id].colour.assign(N, value); }
};

bool All(const std::vector<uint8_t>& bytes, uint8_t value) {
	for (auto b: bytes) {
		if (b != value) return false;
	}
	return true;
}

void TestScenario(bool targets_apart) {
	Model m;
	m.gate          = true;
	m.targets_apart = targets_apart;
	const int plane = m.Sample(); // the game samples the stencil plane as R8
	m.BindDepth();                // ... and the depth bind takes that image as the record
	Check(m.images[plane].record && m.records.size() == 1, "the sampled image became the record");
	m.DrawStencil(0x5a);
	const int target = m.BindColour(); // the R8 colour target on the plane's memory
	Check(!m.exited && target == plane, "record -> colour-target bind does not exit");
	Check(All(m.images[target].colour, 0x5a), "the stencil contents survive into the target");
	Check(!m.images[target].record && m.records.empty() && m.images[target].converted,
	      "the association is dissolved");
	m.DrawColour(target, 0x33);

	m.BindDepth(); // the next depth bind
	Check(m.records.size() == 1 && m.records[0] != target && !m.images[target].record,
	      "the next depth bind makes a record of its own beside the target");
	Check(All(m.images[target].colour, 0x33), "the depth bind leaves the target's contents");
	m.DrawStencil(0x11);
	Check(m.BindColour() == target && !m.exited, "the target is found again, not the new record");
	Check(All(m.images[target].colour, 0x33), "a later bind does not copy the stencil again");
	m.BindDepth();
	Check(m.records.size() == 1 && !m.images[target].record, "and stays apart");
}

void TestGuestNewer() {
	Model m;
	m.gate          = true;
	m.targets_apart = true;
	m.Sample();
	m.BindDepth();
	m.DrawStencil(0x5a);
	m.CpuWritePlane(0x77); // a CPU write after the last depth bind
	const int target = m.BindColour();
	Check(!m.exited && All(m.images[target].colour, 0x77),
	      "newer guest bytes reach the target through its refresh");
}

void TestSwitchOff() {
	Model m;
	m.gate          = false;
	m.targets_apart = true;
	const int plane = m.Sample();
	m.BindDepth();
	m.DrawStencil(0x5a);
	Check(m.BindColour() == -1 && m.exited, "switch off: the colour bind of a record exits as before");
	Check(m.images[plane].record && m.records.size() == 1, "switch off: the association stays");

	// Switch off, KYTY_STENCIL_TARGETS_APART only: a target made first is kept apart (issue #94).
	Model apart;
	apart.targets_apart = true;
	const int first     = apart.BindColour();
	apart.BindDepth();
	Check(first >= 0 && !apart.exited && !apart.images[first].record && apart.records.size() == 1,
	      "targets apart keeps a prior target apart");
	Check(apart.BindColour() == first && !apart.exited, "and its next colour bind does not exit");
}

} // namespace

int main(int argc, char** argv) {
	(void)argc;
	(void)argv;
	TestParse();
	TestOverride();
	TestDecide();
	TestKeepApart();
	TestStaleAndOverlap();
	TestApplyOrder();
	TestScenario(true);
	TestScenario(false);
	TestGuestNewer();
	TestSwitchOff();
	std::printf("StencilRecordTargetTests: %d checks passed\n", g_checks);
	return 0;
}
