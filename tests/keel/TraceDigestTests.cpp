// Keel render-trace digest and the Renderer wrapper (against src/keel/include/keel/render.h). Synthetic call streams only. Standalone:
//   clang++ -std=c++20 -O1 -I../../src -I../../src/keel/include TraceDigestTests.cpp ../../src/keel/trace/traceRenderer.cpp \
//     -o /tmp/trace_digest_tests
// CMake target: keel_trace_digest_tests.
#include "keel/trace/traceRenderer.h"

#include "CheckMacros.h"

#include <thread>

using namespace Keel::Trace;

namespace {

// A recording inner renderer.
struct Inner {
	static inline int draws = 0, maps = 0, presents = 0, idles = 0;
	static inline uint64_t last_dst = 0;
};
void IDrawAuto(uint64_t, const Keel::Regs&, const Keel::DrawAuto&) { Inner::draws++; }
void IDrawIndex(uint64_t, const Keel::Regs&, const Keel::DrawIndex&) { Inner::draws++; }
bool IDrawIndirect(uint64_t, const Keel::Regs&, const Keel::DrawIndirect&) { Inner::draws++; return true; }
void IDispatch(uint64_t, const Keel::Regs&, const Keel::Dispatch&) { Inner::draws++; }
void IFill(uint64_t, uint64_t, uint32_t, bool) {}
void ICopy(uint64_t, uint64_t, uint64_t, bool, bool) {}
bool IWrite(uint64_t dst, const void*, uint64_t) { Inner::last_dst = dst; return true; }
void IEop(uint64_t, const Keel::EopAction&) {}
void IWaitIdle(Keel::WaitReason) { Inner::idles++; }
void IMap(uint64_t, uint64_t) { Inner::maps++; }
void IPresent(const Keel::PresentInfo&) { Inner::presents++; }
bool INoteWrite(uint64_t, uint64_t) { return true; }

Keel::Renderer MakeInner() {
	Keel::Renderer r {};
	r.draw_auto = IDrawAuto;
	r.draw_index = IDrawIndex;
	r.draw_indirect = IDrawIndirect;
	r.dispatch = IDispatch;
	r.fill = IFill;
	r.copy = ICopy;
	r.write_data = IWrite;
	r.end_of_pipe = IEop;
	r.wait_idle = IWaitIdle;
	r.on_map = IMap;
	r.on_unmap = IMap;
	r.note_cpu_write = INoteWrite;
	r.present = IPresent;
	return r;
}

// One synthetic frame; `variant` changes one argument of one call. The present closes the frame.
void Frame(const Keel::Renderer* r, int variant, bool map_order_swapped) {
	Keel::Regs regs {};
	Keel::DrawAuto da;
	da.vertex_count = 3;
	da.instance_count = 1;
	r->draw_auto(1, regs, da);
	Keel::DrawIndex di;
	di.index_count = 36 + static_cast<uint32_t>(variant == 1);
	di.index_addr = 0x1000;
	di.instance_count = 1;
	r->draw_index(2, regs, di);
	Keel::DrawIndirect dn;
	dn.args_addr = 0x7000;
	dn.stride = 16;
	r->draw_indirect(5, regs, dn);
	Keel::Dispatch d;
	d.groups[0] = 8;
	d.groups[1] = 8;
	r->dispatch(3, regs, d);
	r->fill(0x2000, 64, variant == 2 ? 5u : 4u, false);
	uint32_t data[2] = {1, static_cast<uint32_t>(variant == 3 ? 9 : 2)};
	r->write_data(0x3000, data, 8);
	Keel::EopAction e;
	e.dst = 0x4000;
	e.value = 5;
	e.value_bytes = 4;
	r->end_of_pipe(4, e);
	if (map_order_swapped) {
		r->on_unmap(0x9000, 0x1000);
		r->on_map(0x8000, 0x1000);
	} else {
		r->on_map(0x8000, 0x1000);
		r->on_unmap(0x9000, 0x1000);
	}
	Keel::PresentInfo pi;
	pi.address = 0x5000;
	pi.width = 1920;
	pi.height = 1080;
	pi.pitch = 1920;
	pi.format = 1;
	r->present(pi);
}

} // namespace

int main() {
	// ---- the digest itself ----
	{
		Digest a, b;
		for (Digest* d : {&a, &b}) {
			d->Ordered(1, {1, 2, 3});
			d->Ordered(2, {4});
			d->Unordered(9, {7});
			d->Unordered(9, {8});
			d->EndFrame();
		}
		CHECK(a.Frames() == b.Frames() && a.Frames().size() == 1);
		CHECK(Digest::Compare(a, b).equal);
		// ordered calls: order matters
		Digest c, d2;
		c.Ordered(1, {1}); c.Ordered(2, {2}); c.EndFrame();
		d2.Ordered(2, {2}); d2.Ordered(1, {1}); d2.EndFrame();
		CHECK(c.Frames() != d2.Frames());
		// unordered calls: order does not matter, content does
		Digest e, f, g;
		e.Unordered(1, {1}); e.Unordered(1, {2}); e.EndFrame();
		f.Unordered(1, {2}); f.Unordered(1, {1}); f.EndFrame();
		g.Unordered(1, {2}); g.Unordered(1, {3}); g.EndFrame();
		CHECK(e.Frames() == f.Frames() && e.Frames() != g.Frames());
		// a repeated unordered call is not absorbed
		Digest h1, h2;
		h1.Unordered(1, {1}); h1.EndFrame();
		h2.Unordered(1, {1}); h2.Unordered(1, {1}); h2.EndFrame();
		CHECK(h1.Frames() != h2.Frames());
		// an empty frame hashes the same each time, and frames are independent of earlier ones
		Digest z;
		z.EndFrame(); z.Ordered(1, {1}); z.EndFrame(); z.EndFrame();
		CHECK(z.Frames()[0] != z.Frames()[1]);
		// a frame's hash includes its index: two identical frames differ
		Digest w;
		w.Ordered(1, {1}); w.EndFrame(); w.Ordered(1, {1}); w.EndFrame();
		CHECK(w.Frames()[0] != w.Frames()[1]);
		// bytes
		Digest x, y;
		const uint8_t p1[4] = {1, 2, 3, 4}, p2[4] = {1, 2, 3, 5};
		x.OrderedBytes(5, p1, 4); x.EndFrame();
		y.OrderedBytes(5, p2, 4); y.EndFrame();
		CHECK(x.Frames() != y.Frames());
	}
	// ---- Compare: first differing frame and call ----
	{
		Digest a(true), b(true);
		for (int f = 0; f < 5; ++f) {
			for (int i = 0; i < 6; ++i) {
				a.Ordered(1, {uint64_t(f), uint64_t(i)});
				b.Ordered(1, {uint64_t(f), uint64_t(i + (f == 3 && i == 4 ? 100 : 0))});
			}
			a.EndFrame();
			b.EndFrame();
		}
		const Difference d = Digest::Compare(a, b);
		CHECK(!d.equal && d.frame == 3 && d.call == 4);
		// without call logs only the frame is known
		Digest c, e;
		for (int f = 0; f < 3; ++f) {
			c.Ordered(1, {uint64_t(f)});
			e.Ordered(1, {uint64_t(f + (f == 2))});
			c.EndFrame();
			e.EndFrame();
		}
		const Difference d2 = Digest::Compare(c, e);
		CHECK(!d2.equal && d2.frame == 2 && d2.call == -1);
		// length difference
		Digest s, l;
		s.Ordered(1, {1}); s.EndFrame();
		l.Ordered(1, {1}); l.EndFrame(); l.Ordered(1, {2}); l.EndFrame();
		const Difference d3 = Digest::Compare(s, l);
		CHECK(!d3.equal && d3.frame == 1);
		// unordered-only difference is reported as such
		Digest u1(true), u2(true);
		u1.Ordered(1, {1}); u1.Unordered(2, {1}); u1.EndFrame();
		u2.Ordered(1, {1}); u2.Unordered(2, {2}); u2.EndFrame();
		CHECK(!Digest::Compare(u1, u2).equal && Digest::Compare(u1, u2).call == -1);
	}
	// ---- text round trip ----
	{
		Digest a;
		for (int i = 0; i < 4; ++i) {
			a.Ordered(1, {uint64_t(i)});
			a.EndFrame();
		}
		std::vector<uint64_t> back;
		CHECK(Digest::FromText(a.ToText(), &back) && back == a.Frames());
		CHECK(!Digest::FromText("nope", &back));
		CHECK(!Digest::FromText("keel-digest v1\n1 00\n", &back));
		CHECK(!Digest::FromText("keel-digest v1\n0 0000000000000001", &back)); // no newline
		CHECK(Digest::FromText("keel-digest v1\n", &back) && back.empty());
	}
	// ---- thread independence of the unordered part, determinism across runs ----
	{
		auto run = [](int threads) {
			Digest d;
			std::vector<std::thread> th;
			for (int t = 0; t < threads; ++t) {
				th.emplace_back([&, t] {
					for (int i = t; i < 400; i += threads) {
						d.Unordered(3, {uint64_t(i), 4096});
					}
				});
			}
			for (auto& x : th) {
				x.join();
			}
			d.Ordered(1, {42});
			d.EndFrame();
			return d.Frames()[0];
		};
		const uint64_t h1 = run(1);
		CHECK(run(2) == h1 && run(4) == h1 && run(7) == h1 && run(1) == h1);
	}
	// ---- the renderer wrapper ----
	{
		const Keel::Renderer inner = MakeInner();
		Digest da(true), db(true), dc(true), dd(true);
		const auto* ra = WrapRenderer(&inner, &da);
		CHECK(ra->abi == Keel::kRenderAbi && ra->size == sizeof(Keel::Renderer));
		CHECK(ra->handle_fault == nullptr && ra->shutdown == nullptr); // absent stays absent
		Frame(ra, 0, false);
		Frame(ra, 0, false);
		CHECK(Inner::draws == 8 && Inner::presents == 2 && Inner::maps == 4);
		CHECK(Inner::last_dst == 0x3000);
		CHECK(da.Frames().size() == 2);
		// identical stream -> identical digest; the two frames of one run differ only by their index
		WrapRenderer(&inner, &db);
		Frame(ra, 0, false);
		Frame(ra, 0, false);
		CHECK(da.Frames() == db.Frames());
		// map order is not part of the digest
		WrapRenderer(&inner, &dc);
		Frame(ra, 0, true);
		Frame(ra, 0, true);
		CHECK(da.Frames() == dc.Frames());
		// every kind of one-argument change is seen
		for (int variant = 1; variant <= 3; ++variant) {
			Digest dv(true);
			WrapRenderer(&inner, &dv);
			Frame(ra, 0, false);
			Frame(ra, variant, false);
			CHECK(dv.Frames()[0] == da.Frames()[0]);
			CHECK(dv.Frames()[1] != da.Frames()[1]);
			const Difference df = Digest::Compare(da, dv);
			CHECK(!df.equal && df.frame == 1);
		}
		// stream-control calls are left out by default, in on request
		Digest d1, d2, d3;
		WrapRenderer(&inner, &d1);
		ra->wait_idle(Keel::WaitReason::Idle);
		d1.EndFrame();
		WrapRenderer(&inner, &d2);
		d2.EndFrame();
		CHECK(d1.Frames() == d2.Frames());
		TraceOptions on;
		on.stream_control = true;
		WrapRenderer(&inner, &d3, on);
		ra->wait_idle(Keel::WaitReason::Idle);
		d3.EndFrame();
		CHECK(d3.Frames() != d2.Frames());
		CHECK(Inner::idles == 2); // forwarded in every mode
		// the stream group: barriers and label writes are part of the digest, flush/end_rendering only on request
		{
			Keel::Renderer in2 = inner;
			static int fl = 0;
			in2.barrier = [](Keel::BarrierKind) {};
			in2.label_fill = [](uint64_t, uint64_t, uint32_t) { return true; };
			in2.take_query_clear = [](uint64_t, uint64_t) { return false; };
			in2.flush = [](Keel::FlushCause, bool) { fl++; return uint64_t(1); };
			in2.end_rendering = [] {};
			Digest b1, b2, b3, b4;
			const auto* rr = WrapRenderer(&in2, &b1);
			rr->barrier(Keel::BarrierKind::GfxEop);
			CHECK(rr->label_fill(0x10, 4, 1) && !rr->take_query_clear(0x20, 4));
			rr->flush(Keel::FlushCause::Other, true);
			rr->end_rendering();
			b1.EndFrame();
			CHECK(fl == 1);
			WrapRenderer(&in2, &b2);
			rr->barrier(Keel::BarrierKind::ComputeRelease);
			CHECK(rr->label_fill(0x10, 4, 1) && !rr->take_query_clear(0x20, 4));
			b2.EndFrame();
			CHECK(b1.Frames() != b2.Frames());
			WrapRenderer(&in2, &b3);
			rr->barrier(Keel::BarrierKind::GfxEop);
			CHECK(rr->label_fill(0x10, 4, 1) && !rr->take_query_clear(0x20, 4));
			b3.EndFrame();
			CHECK(b1.Frames() == b3.Frames()); // flush / end_rendering were left out
			TraceOptions on;
			on.stream_control = true;
			WrapRenderer(&in2, &b4, on);
			rr->barrier(Keel::BarrierKind::GfxEop);
			CHECK(rr->label_fill(0x10, 4, 1) && !rr->take_query_clear(0x20, 4));
			rr->flush(Keel::FlushCause::Other, true);
			rr->end_rendering();
			b4.EndFrame();
			CHECK(b4.Frames() != b1.Frames() && fl == 2);
		}
		// a register hasher feeds the digest
		TraceOptions rg;
		rg.regs_hash = [](const Keel::Regs& r, uint64_t* h, uint64_t* n) {
			*h = reinterpret_cast<uint64_t>(r.ctx);
			*n = 8;
		};
		Digest r1, r2;
		WrapRenderer(&inner, &r1, rg);
		Keel::Regs regs {};
		Keel::DrawAuto da1;
		da1.vertex_count = 3;
		ra->draw_auto(1, regs, da1);
		r1.EndFrame();
		WrapRenderer(&inner, &r2, rg);
		regs.ctx = reinterpret_cast<Libs::Graphics::HW::Context*>(uintptr_t(0x10));
		ra->draw_auto(1, regs, da1);
		r2.EndFrame();
		CHECK(r1.Frames() != r2.Frames());
		// the same frame, with the guest-memory notifications arriving from 1, 3 or 8 threads
		auto hash_with_threads = [&](int threads) {
			Digest dd(true);
			const auto* rr = WrapRenderer(&inner, &dd);
			Keel::Regs regs {};
			Keel::DrawAuto a;
			a.vertex_count = 3;
			rr->draw_auto(1, regs, a);
			std::vector<std::thread> th;
			for (int t = 0; t < threads; ++t) {
				th.emplace_back([&, t] {
					for (int i = t; i < 240; i += threads) {
						rr->on_map(0x10000 + uint64_t(i) * 0x1000, 0x1000);
					}
				});
			}
			for (auto& x : th) {
				x.join();
			}
			Keel::PresentInfo pi;
			rr->present(pi);
			return dd.Frames()[0];
		};
		const uint64_t h1 = hash_with_threads(1);
		CHECK(hash_with_threads(3) == h1 && hash_with_threads(8) == h1 && hash_with_threads(1) == h1);
		UnwrapRenderer();
	}
	TEST_DONE("keel trace digest");
}
