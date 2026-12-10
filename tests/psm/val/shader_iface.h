// shader_iface.h: what a Kyty SPIR-V module binds, and how it uses each constant dword (float, small
// integer, pointer half, binding offset byte) - enough to make up plausible inputs for it.
// Plus the vertex capture rewrite. CPU only, no graphics API.
#pragma once

#include <cstdint>
#include <cstring>
#include <map>
#include <set>
#include <string>
#include <vector>

namespace val {

enum class Res { Ssbo, Sampled, Storage, Sampler };

struct Binding {
	uint32_t binding = 0, count = 1, var = 0;
	Res      res   = Res::Ssbo;
	uint32_t dim   = 1; // 0 1D, 1 2D, 2 3D
	bool     depth = false, arrayed = false;
	uint32_t component = 0; // 0 float, 1 uint, 2 sint
	[[nodiscard]] uint32_t Kind() const { return binding % 58u; }
};

struct Attr {
	uint32_t location = 0, components = 4, component = 0; // 0 float, 1 uint, 2 sint
};

enum class Use : uint8_t { Unknown, Float, Int, PtrLo, PtrHi, Zero };

struct Iface {
	bool                  ok = false;
	std::string           error;
	uint32_t              model = 0; // SPIR-V execution model: 0 vertex, 4 fragment, 5 compute, 5365 mesh
	uint32_t              local[3] = {1, 1, 1};
	uint32_t              push_bytes = 0;
	std::vector<Binding>  bindings;
	std::vector<Attr>     inputs, outputs;
	bool                  writes_depth = false, discards = false, subgroups = false;
	std::set<uint32_t>    depth_samplers; // elements of the samplers array used with depth images
	// (binding * 4096 + element) -> dword -> use. Push constants: binding PushKey.
	std::map<uint64_t, std::map<uint32_t, Use>> uses;
	std::map<uint32_t, uint32_t> written;     // binding -> 1 when stored to
	uint32_t              max_imm_read = 0;   // largest immediate dword index read of binding "Buffers"
};

constexpr uint32_t PushKey = 0xfffu;
inline uint64_t    UseKey(uint32_t binding, uint32_t element) { return uint64_t(binding) << 32u | element; }

inline Iface Parse(const std::vector<uint32_t>& w) {
	Iface f;
	if (w.size() < 6 || w[0] != 0x07230203u) {
		f.error = "not SPIR-V";
		return f;
	}
	struct Type {
		uint32_t op = 0, a = 0, b = 0, c = 0, d = 0, e = 0, g = 0;
	};
	struct Var {
		uint32_t type = 0, cls = 0;
	};
	std::map<uint32_t, Type>     types;
	std::map<uint32_t, uint32_t> consts, binding, location, builtin;
	std::map<uint32_t, Var>      vars;
	std::map<uint32_t, uint32_t> type_of;
	std::map<uint32_t, uint32_t> member_off;
	// data flow
	struct Chain {
		uint32_t var = 0, element = 0, dword = 0;
		bool     data = false;
	};
	std::map<uint32_t, Chain>    chains;        // pointer -> element / dword (unknown parts read as 0)
	std::map<uint32_t, uint32_t> value;         // u32 expressions with unknowns as 0
	std::map<uint32_t, Chain>    loaded;        // value -> the dword it came from
	std::map<uint32_t, Chain>    wide;          // u64 value -> the dword it was widened from
	std::map<uint32_t, uint32_t> image_var, sampler_el;
	const auto val = [&](uint32_t id) {
		if (const auto c = consts.find(id); c != consts.end()) return c->second;
		const auto v = value.find(id);
		return v == value.end() ? 0u : v->second;
	};
	const auto note = [&](const Chain& c, Use u) {
		const auto v = vars.find(c.var);
		if (v == vars.end() || c.dword >= 65536) return;
		const uint32_t b = v->second.cls == 9u ? PushKey : binding[c.var];
		auto&          slot = f.uses[UseKey(b, c.element)][c.dword];
		const auto     rank = [](Use x) {
            switch (x) {
                case Use::Zero: return 5;
                case Use::PtrHi: return 4;
                case Use::PtrLo: return 3;
                case Use::Int: return 2;
                case Use::Float: return 1;
                default: return 0;
            }
		};
		if (rank(u) > rank(slot)) slot = u;
	};
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, op = w[i] & 0xffffu;
		if (n == 0 || i + n > w.size()) break;
		const uint32_t* o = &w[i];
		const auto      component = [&](uint32_t t) {
            auto x = types[t];
            while (x.op == 23 || x.op == 28) x = types[x.a];
            return x.op == 21 ? (x.b != 0 ? 2u : 1u) : 0u;
		};
		switch (op) {
			case 15: f.model = o[1]; break;
			case 16:
				if (o[2] == 17 && n >= 6) std::memcpy(f.local, o + 3, 12);
				if (o[2] == 12) f.writes_depth = true;
				break;
			case 17:
				if (o[1] >= 61 && o[1] <= 68) f.subgroups = true;
				break;
			case 71:
				if (o[2] == 33) binding[o[1]] = o[3];
				if (o[2] == 30) location[o[1]] = o[3];
				if (o[2] == 11) builtin[o[1]] = o[3];
				break;
			case 19: case 20: case 26: types[o[1]] = {op}; break;
			case 21: types[o[1]] = {op, o[2], o[3]}; break;
			case 22: types[o[1]] = {op, o[2]}; break;
			case 23: case 24: types[o[1]] = {op, o[2], o[3]}; break;
			case 25: types[o[1]] = {op, o[2], o[3], o[4], o[5], o[6], o[7]}; break;
			case 27: case 29: types[o[1]] = {op, o[2]}; break;
			case 28: types[o[1]] = {op, o[2], o[3]}; break;
			case 30: types[o[1]] = {op, n > 2 ? o[2] : 0u}; break;
			case 32: types[o[1]] = {op, o[2], o[3]}; break;
			case 43: consts[o[2]] = o[3]; break;
			case 59: {
				vars[o[2]] = {o[1], o[3]};
				const uint32_t cls = o[3], pointee = types[o[1]].b;
				if (cls == 9) f.push_bytes = 128;
				if ((cls == 0 || cls == 2 || cls == 12) && binding.contains(o[2])) {
					Binding  b;
					uint32_t t = pointee;
					b.binding  = binding[o[2]];
					b.var      = o[2];
					if (types[t].op == 28) {
						b.count = consts[types[t].b];
						t       = types[t].a;
					}
					const auto& x = types[t];
					if (x.op == 25) {
						b.dim = x.b, b.depth = x.c == 1, b.arrayed = x.d == 1;
						b.component = component(x.a);
						b.res       = x.g == 0 && x.e == 0 ? Res::Sampled : Res::Sampled;
						// Type = {op, sampled type, dim, depth, arrayed, ms, sampled}
						b.res = x.g == 2 ? Res::Storage : Res::Sampled;
						if (x.e != 0) f.error = "multisample";
					} else if (x.op == 26) {
						b.res = Res::Sampler;
					}
					bool dup = false;
					for (auto& y: f.bindings) dup |= y.binding == b.binding;
					if (!dup) f.bindings.push_back(b);
				}
				if ((cls == 1 || cls == 3) && location.contains(o[2])) {
					Attr a;
					a.location = location[o[2]];
					uint32_t t = pointee;
					if (types[t].op == 28) {
						// (the reference's compiler crashes on them behind a plain vertex shader)
						if (cls == 1 && f.model == 4) f.error = "per-vertex inputs";
						t = types[t].a;
					}
					a.components = types[t].op == 23 ? types[t].b : 1u;
					a.component  = component(t);
					(cls == 1 ? f.inputs : f.outputs).push_back(a);
				}
				break;
			}
			case 252: case 4416: case 5380: f.discards = true; break;
			// ---- data flow
			case 65: case 66: { // access chain
				type_of[o[2]] = o[1];
				if (const auto outer = chains.find(o[3]); outer != chains.end() && !outer->second.data) {
					// A chain on an element's chain: (member 0, dword).
					Chain c = outer->second;
					if (n >= 6) {
						c.dword = val(o[5]);
						c.data  = true;
						if (consts.contains(o[5])) f.max_imm_read = std::max(f.max_imm_read, c.dword);
					}
					chains[o[2]] = c;
					break;
				}
				if (!vars.contains(o[3])) break;
				Chain      c;
				c.var          = o[3];
				const auto cls = vars[o[3]].cls;
				if (cls == 9) {
					c.dword = n >= 6 ? val(o[5]) : 0;
					c.data  = n >= 6;
				} else if (cls == 12 || cls == 2) {
					const bool arr = types[types[vars[o[3]].type].b].op == 28;
					c.element      = arr && n >= 5 ? val(o[4]) : 0;
					const uint32_t k = arr ? 6 : 5;
					if (n > k) {
						c.dword = val(o[k]);
						c.data  = true;
						if (consts.contains(o[k])) f.max_imm_read = std::max(f.max_imm_read, c.dword);
					}
				} else if (cls == 0) {
					c.element = n >= 5 ? val(o[4]) : 0;
				} else {
					break;
				}
				chains[o[2]] = c;
				break;
			}
			case 61: { // load
				type_of[o[2]] = o[1];
				const auto c = chains.find(o[3]);
				if (c == chains.end()) {
					if (vars.contains(o[3]) && vars[o[3]].cls == 0) image_var[o[2]] = o[3];
					break;
				}
				if (vars[c->second.var].cls == 0) {
					image_var[o[2]]  = c->second.var;
					sampler_el[o[2]] = c->second.element;
				} else if (c->second.data) {
					loaded[o[2]] = c->second;
					note(c->second, Use::Unknown);
				}
				break;
			}
			case 86: { // sampled image: o[3] image, o[4] sampler
				const auto t = types.find(type_of.contains(o[3]) ? type_of[o[3]] : 0u);
				if (t != types.end() && t->second.op == 25 && t->second.c == 1 && sampler_el.contains(o[4])) {
					f.depth_samplers.insert(sampler_el[o[4]]);
				}
				break;
			}
			case 124: // bitcast
				if (const auto l = loaded.find(o[3]); l != loaded.end()) {
					const auto k = types[o[1]].op;
					if (k == 22 || k == 23) note(l->second, Use::Float);
					else loaded[o[2]] = l->second;
				}
				break;
			case 169: // select (bounds checks, conditional moves)
			case 245: // phi
				if (op == 169) {
					for (uint32_t k = 4; k < n; k++) {
						if (const auto l = loaded.find(o[k]); l != loaded.end()) loaded[o[2]] = l->second;
					}
					value[o[2]] = std::max(val(o[4]), val(o[5]));
				} else {
					for (uint32_t k = 3; k < n; k += 2) {
						if (const auto l = loaded.find(o[k]); l != loaded.end()) loaded[o[2]] = l->second;
					}
				}
				break;
			case 113: // u convert
				if (const auto l = loaded.find(o[3]); l != loaded.end()) {
					if (types[o[1]].op == 21 && types[o[1]].a == 64) {
						wide[o[2]] = l->second;
						note(l->second, Use::PtrLo);
					} else {
						note(l->second, Use::Int);
					}
				}
				break;
			case 203: // bit field u extract
				if (const auto l = loaded.find(o[3]); l != loaded.end()) {
					const bool offsets = val(o[5]) == 8 && (vars[l->second.var].cls == 9 || binding[l->second.var] % 58 == 54);
					note(l->second, offsets ? Use::Zero : Use::Int);
				}
				break;
			default: {
				// Integer expressions with the unknown parts as zero.
				switch (op) {
					case 128: value[o[2]] = val(o[3]) + val(o[4]); break;
					case 130: value[o[2]] = val(o[3]) - val(o[4]); break;
					case 132: value[o[2]] = val(o[3]) * val(o[4]); break;
					case 194: value[o[2]] = val(o[4]) < 32 ? val(o[3]) >> val(o[4]) : 0u; break;
					case 196: value[o[2]] = val(o[4]) < 32 ? val(o[3]) << val(o[4]) : 0u; break;
					case 197: value[o[2]] = val(o[3]) | val(o[4]); break;
					case 199: value[o[2]] = val(o[3]) & val(o[4]); break;
					default: break;
				}
				if (op == 196 && n >= 5 && wide.contains(o[3])) note(wide[o[3]], Use::PtrHi);
				if (op == 62) { // store
					const auto c = chains.find(o[1]);
					if (c != chains.end() && vars[c->second.var].cls == 12) f.written[binding[c->second.var]] = 1;
				} else if (op == 99) { // image write
					if (image_var.contains(o[1])) f.written[binding[image_var[o[1]]]] = 1;
				} else if (op >= 227 && op <= 242) { // atomics
					const uint32_t p = op == 228 ? o[1] : o[3];
					if (const auto c = chains.find(p); c != chains.end()) f.written[binding[c->second.var]] = 1;
				}
				if (op >= 128 && op <= 200 && op != 169 && op != 129 && op != 131 && op != 133) {
					for (uint32_t k = 3; k < n; k++) {
						if (const auto l = loaded.find(o[k]); l != loaded.end()) note(l->second, Use::Int);
					}
				}
				break;
			}
		}
		if (op != 59 && n >= 3 && op >= 61 && op < 400 && op != 62 && !type_of.contains(o[2])) type_of[o[2]] = o[1];
		i += n;
	}
	f.ok = f.error.empty();
	return f;
}

// Compute shaders: made-up data sends many invocations to the same texel (a race, the last one wins)
// or outside the image. So every store is also noted per invocation: 8 dwords at
// (invocation * sites + site) * 8 of the buffer at `binding`: 1, coordinate or dword index (3),
// value (4). Sites: image writes, 32-bit stores to storage buffers and through BDA pointers (those
// without the address). Returns the number of sites (0: none, or not the expected form).
// watch (triage): note the values of `count` intermediate results instead, spread over the candidates
// [lo, hi) (every 32-bit or bool result, in program order): which is the first that differs?
struct Watch {
	uint32_t              lo = 0, hi = 0, count = 0, candidates = 0;
	std::vector<uint32_t> ids, index; // filled in: the result ids and their candidate numbers
};

inline uint32_t CaptureCompute(std::vector<uint32_t>& w, uint32_t binding, uint32_t groups_x, uint32_t local, Watch* watch = nullptr) {
	// Pixel shaders (watch only): the "invocation" is the pixel, groups_x the target's width, local 1.
	uint32_t bool_t = 0, frag_var = 0, v4_t = 0;
	struct Candidate { size_t at; uint32_t id; };
	std::vector<Candidate> all, phis;
	uint32_t bound = w[3], uint_t = 0, float_t = 0, void_t = 0, group_var = 0, index_var = 0, v3_t = 0;
	size_t   first_fn = 0, deco_end = 0;
	struct Vec { uint32_t comp, n; };
	std::map<uint32_t, Vec>      vecs;
	std::map<uint32_t, uint32_t> type_of, builtin, ptr_pointee, ptr_cls, var_cls, index_of, scalars; // scalars: type -> 1 int 2 float
	std::set<uint32_t>           bda;
	std::vector<std::pair<size_t, uint32_t>> sites; // position, op
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, op = w[i] & 0xffffu;
		if (n == 0 || i + n > w.size()) return 0;
		const uint32_t* o = &w[i];
		if (op == 71 || op == 72) deco_end = i + n;
		if (op == 71 && o[2] == 11) builtin[o[1]] = o[3];
		if (op == 19) void_t = o[1];
		if (op == 21 && o[2] == 32) {
			scalars[o[1]] = 1;
			if (o[3] == 0) uint_t = o[1];
		}
		if (op == 22 && o[2] == 32) scalars[o[1]] = 2, float_t = o[1];
		if (op == 23) vecs[o[1]] = {o[2], o[3]};
		if (op == 32) ptr_cls[o[1]] = o[2], ptr_pointee[o[1]] = o[3];
		if (op == 54 && first_fn == 0) first_fn = i;
		if (op == 59) {
			var_cls[o[2]] = o[3];
			if (o[3] == 1 && builtin.contains(o[2]) && builtin[o[2]] == 26) group_var = o[2], v3_t = ptr_pointee[o[1]];
			if (o[3] == 1 && builtin.contains(o[2]) && builtin[o[2]] == 29) index_var = o[2];
			if (o[3] == 1 && builtin.contains(o[2]) && builtin[o[2]] == 15) frag_var = o[2], v4_t = ptr_pointee[o[1]];
		}
		if ((op == 43 || op == 44 || op == 46 || op == 1 || op == 55 || op == 57 || (op >= 61 && op <= 245)) && n >= 3 &&
		    op != 62 && op != 63 && op != 99 && op != 228) {
			if (!type_of.contains(o[2])) type_of[o[2]] = o[1];
		}
		if (op >= 333 && op <= 370 && n >= 3) type_of[o[2]] = o[1];
		if (op == 12) type_of[o[2]] = o[1];
		if (op == 65 || op == 66) {
			const auto c = ptr_cls.find(o[1]);
			if (c != ptr_cls.end() && c->second == 12 && n >= 5) index_of[o[2]] = o[n - 1];
			if (c != ptr_cls.end() && c->second == 5349) bda.insert(o[2]);
		}
		if (op == 120 || op == 124) {
			const auto c = ptr_cls.find(o[1]);
			if (c != ptr_cls.end() && c->second == 5349) bda.insert(o[2]);
		}
		if (op == 20) bool_t = o[1];
		if (watch != nullptr && first_fn != 0) {
			if (op != 245 && !phis.empty()) {
				for (auto& x: phis) all.push_back({i, x.id}); // (after the block's last phi)
				phis.clear();
			}
			if (((op >= 61 && op <= 245 && op != 62 && op != 63 && op != 99 && op != 228) || op == 12 || op == 57) && n >= 3 &&
			    (scalars.contains(o[1]) || (bool_t != 0 && o[1] == bool_t))) {
				if (op == 245) phis.push_back({i, o[2]});
				else all.push_back({i + n, o[2]});
			}
		}
		if (op == 99) sites.push_back({i, 99});
		if (op == 62 && type_of.contains(o[2]) && scalars.contains(type_of[o[2]]) && (index_of.contains(o[1]) || bda.contains(o[1]))) sites.push_back({i, 62});
		i += n;
	}
	std::vector<uint32_t> watched; // per site
	if (watch != nullptr) {
		watch->candidates = uint32_t(all.size());
		const uint32_t lo = std::min(watch->lo, watch->candidates), hi = watch->hi == 0 ? watch->candidates : std::min(watch->hi, watch->candidates);
		const uint32_t step = std::max((hi - lo) / std::max(std::min(watch->count, 256u), 1u), 1u);
		sites.clear();
		for (uint32_t c = lo; c < hi && sites.size() < 256; c += step) {
			sites.push_back({all[c].at, 1000});
			watched.push_back(all[c].id);
			watch->index.push_back(c);
		}
		watch->ids = watched;
	}
	if (sites.empty() || (watch == nullptr && sites.size() > 96) || uint_t == 0 || first_fn == 0 || void_t == 0) return 0;
	const bool pixel = frag_var != 0 && watch != nullptr && float_t != 0;
	if (!pixel && (group_var == 0 || index_var == 0)) return 0;
	(void)float_t;
	const auto put = [](std::vector<uint32_t>& to, uint32_t op, std::vector<uint32_t> a) {
		to.push_back(uint32_t(a.size() + 1) << 16u | op);
		to.insert(to.end(), a.begin(), a.end());
	};
	std::vector<uint32_t> deco, defs, fn;
	const uint32_t rt = bound++, st = bound++, pst = bound++, buf = bound++, fnt = bound++, note = bound++;
	put(deco, 71, {rt, 6, 4});
	put(deco, 72, {st, 0, 35, 0});
	put(deco, 71, {st, 2});
	put(deco, 71, {buf, 34, 0});
	put(deco, 71, {buf, 33, binding});
	put(defs, 29, {rt, uint_t});
	put(defs, 30, {st, rt});
	put(defs, 32, {pst, 12, st});
	put(defs, 59, {pst, buf, 12});
	uint32_t pu = 0;
	for (auto& [t, c]: ptr_cls) if (c == 12 && ptr_pointee[t] == uint_t) pu = t;
	if (pu == 0) pu = bound++, put(defs, 32, {pu, 12, uint_t});
	put(defs, 33, {fnt, void_t, uint_t, uint_t, uint_t, uint_t, uint_t, uint_t, uint_t, uint_t});
	std::map<uint32_t, uint32_t> k;
	const auto konst = [&](uint32_t v) {
		if (!k.contains(v)) k[v] = bound++, put(defs, 43, {uint_t, k[v], v});
		return k[v];
	};
	// void note(site, c0, c1, c2, v0, v1, v2, v3)
	put(fn, 54, {void_t, note, 0, fnt});
	uint32_t p[8];
	for (auto& x: p) x = bound++, put(fn, 55, {uint_t, x});
	put(fn, 248, {bound++});
	const uint32_t g = bound++, gx = bound++, gy = bound++, li = bound++, m1 = bound++, a1 = bound++, m2 = bound++, a2 = bound++,
	               m3 = bound++, a3 = bound++, base = bound++;
	if (pixel) {
		const uint32_t fx = bound++, fy = bound++;
		put(fn, 61, {v4_t, g, frag_var});
		put(fn, 81, {float_t, fx, g, 0});
		put(fn, 81, {float_t, fy, g, 1});
		put(fn, 109, {uint_t, gx, fx});
		put(fn, 109, {uint_t, gy, fy});
		put(fn, 83, {uint_t, li, konst(0)});
	} else {
		put(fn, 61, {v3_t, g, group_var});
		put(fn, 81, {uint_t, gx, g, 0});
		put(fn, 81, {uint_t, gy, g, 1});
		put(fn, 61, {uint_t, li, index_var});
	}
	put(fn, 132, {uint_t, m1, gy, konst(groups_x)});
	put(fn, 128, {uint_t, a1, m1, gx});
	put(fn, 132, {uint_t, m2, a1, konst(local)});
	put(fn, 128, {uint_t, a2, m2, li});
	put(fn, 132, {uint_t, m3, a2, konst(uint32_t(sites.size()))});
	put(fn, 128, {uint_t, a3, m3, p[0]});
	put(fn, 132, {uint_t, base, a3, konst(8)});
	for (uint32_t d = 0; d < 8; d++) {
		const uint32_t at = bound++, q = bound++;
		put(fn, 128, {uint_t, at, base, konst(d)});
		put(fn, 65, {pu, q, buf, konst(0), at});
		put(fn, 62, {q, d == 0 ? konst(1) : p[d]});
	}
	put(fn, 253, {});
	put(fn, 56, {});
	std::vector<uint32_t> body; // everything from the first function on, with the calls
	size_t                next = 0;
	const auto            comps = [&](uint32_t id, uint32_t max, std::vector<uint32_t>& args) {
        const uint32_t t = type_of.contains(id) ? type_of[id] : 0u;
        const auto     one = [&](uint32_t v, uint32_t vt) {
            if (vt == uint_t) return v;
            const uint32_t c = bound++;
            put(body, 124, {uint_t, c, v});
            return c;
        };
        uint32_t got = 0;
        if (const auto v = vecs.find(t); v != vecs.end() && scalars.contains(v->second.comp)) {
            for (; got < std::min(v->second.n, max); got++) {
                const uint32_t e = bound++;
                put(body, 81, {v->second.comp, e, id, got});
                args.push_back(one(e, v->second.comp));
            }
        } else if (scalars.contains(t)) {
            args.push_back(one(id, t));
            got = 1;
        }
        for (; got < max; got++) args.push_back(konst(0));
	};
	for (size_t i = first_fn; i < w.size();) {
		const uint32_t n = w[i] >> 16u;
		while (next < sites.size() && sites[next].first == i) {
			std::vector<uint32_t> args = {void_t, bound++, note, konst(uint32_t(next))};
			if (sites[next].second == 1000) {
				uint32_t id = watched[next];
				if (type_of[id] == bool_t) {
					const uint32_t c = bound++;
					put(body, 169, {uint_t, c, id, konst(1), konst(0)});
					id         = c;
					type_of[c] = uint_t;
				}
				comps(0, 3, args);
				comps(id, 4, args);
			} else if (sites[next].second == 99) {
				comps(w[i + 2], 3, args);
				comps(w[i + 3], 4, args);
			} else {
				if (index_of.contains(w[i + 1])) comps(index_of[w[i + 1]], 3, args);
				else comps(0, 3, args);
				comps(w[i + 2], 4, args);
			}
			put(body, 57, args);
			next++;
		}
		body.insert(body.end(), w.begin() + long(i), w.begin() + long(i + n));
		i += n;
	}
	std::vector<uint32_t> out(w.begin(), w.begin() + 5);
	for (size_t i = 5; i < first_fn;) {
		const uint32_t n = w[i] >> 16u;
		out.insert(out.end(), w.begin() + long(i), w.begin() + long(i + n));
		i += n;
		if (i == deco_end) out.insert(out.end(), deco.begin(), deco.end());
	}
	out.insert(out.end(), defs.begin(), defs.end());
	out.insert(out.end(), body.begin(), body.end());
	out.insert(out.end(), fn.begin(), fn.end());
	out[3] = bound;
	w      = std::move(out);
	return uint32_t(sites.size());
}

// Made-up data can make any loop endless (a linked list with a cycle, a count of 4 billion) and an
// endless loop locks the GPU up for everyone. One iteration counter for the whole invocation
// (Private, so nested loops do not multiply): every loop header counts, every conditional exit of a
// loop is also taken once `cap` is passed. The control flow graph stays as it is, and both sides run
// the same rewritten module. False when a loop has a way round its exits (do not run such a module).
inline bool LimitLoops(std::vector<uint32_t>& w, uint32_t cap, std::string& error) {
	uint32_t uint_t = 0, bool_t = 0, pp_t = 0, bound = w[3];
	size_t   first_fn = 0;
	std::map<uint32_t, uint32_t>              merge_of; // header -> merge
	std::map<uint32_t, std::vector<uint32_t>> succ;
	std::set<uint32_t>                        merges, patched;
	uint32_t                                  block = 0;
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, op = w[i] & 0xffffu;
		if (n == 0 || i + n > w.size()) return error = "bad SPIR-V", false;
		const uint32_t* o = &w[i];
		if (op == 21 && o[2] == 32 && o[3] == 0) uint_t = o[1];
		if (op == 20) bool_t = o[1];
		if (op == 32 && o[2] == 6 && o[3] == uint_t) pp_t = o[1];
		if (op == 54 && first_fn == 0) first_fn = i;
		if (op == 248) block = o[1];
		if (op == 246) merge_of[block] = o[1], merges.insert(o[1]);
		if (op == 249) succ[block] = {o[1]};
		if (op == 250) succ[block] = {o[2], o[3]};
		if (op == 251) {
			succ[block].push_back(o[2]);
			for (uint32_t k = 4; k < n; k += 2) succ[block].push_back(o[k]);
		}
		i += n;
	}
	if (merge_of.empty()) return true;
	if (uint_t == 0 || bool_t == 0 || first_fn == 0) return error = "loops without uint or bool", false;
	for (const auto& [b, s]: succ) {
		if (s.size() == 2 && s[0] != s[1] && (merges.contains(s[0]) || merges.contains(s[1]))) patched.insert(b);
	}
	// Every way from a header back to itself has to pass a patched exit of that very loop.
	for (const auto& [header, merge]: merge_of) {
		std::set<uint32_t>    seen;
		std::vector<uint32_t> todo = {header};
		while (!todo.empty()) {
			const uint32_t b = todo.back();
			todo.pop_back();
			const auto& s = succ[b];
			if (patched.contains(b) && std::find(s.begin(), s.end(), merge) != s.end()) continue;
			for (const auto t: s) {
				if (t == header) return error = "a loop without a certain exit", false;
				if (t != merge && seen.insert(t).second) todo.push_back(t);
			}
		}
	}
	std::vector<uint32_t> out(w.begin(), w.begin() + 5), defs;
	const auto            put = [](std::vector<uint32_t>& to, uint32_t op, std::initializer_list<uint32_t> a) {
        to.push_back(uint32_t(a.size() + 1) << 16u | op);
        to.insert(to.end(), a);
	};
	const uint32_t c0 = bound++, c1 = bound++, ccap = bound++, var = bound++;
	put(defs, 43, {uint_t, c0, 0});
	put(defs, 43, {uint_t, c1, 1});
	put(defs, 43, {uint_t, ccap, cap});
	if (pp_t == 0) pp_t = bound++, put(defs, 32, {pp_t, 6, uint_t});
	put(defs, 59, {pp_t, var, 6, c0});
	size_t last = 0; // where the last instruction starts in `out`
	block       = 0;
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, op = w[i] & 0xffffu;
		if (i == first_fn) out.insert(out.end(), defs.begin(), defs.end());
		if (op == 248) block = w[i + 1];
		uint32_t cond = 0;
		if (op == 246) {
			const uint32_t a = bound++, b = bound++;
			put(out, 61, {uint_t, a, var});
			put(out, 128, {uint_t, b, a, c1});
			put(out, 62, {var, b});
		} else if (op == 250 && patched.contains(block)) {
			// The exit test, before the selection merge that may stand right in front of the branch.
			const uint32_t        a = bound++, over = bound++;
			std::vector<uint32_t> t;
			cond = bound++;
			put(t, 61, {uint_t, a, var});
			put(t, 172, {bool_t, over, a, ccap});
			if (merges.contains(w[i + 2])) {
				put(t, 166, {bool_t, cond, w[i + 1], over}); // leave when the condition holds
			} else {
				const uint32_t in = bound++;
				put(t, 168, {bool_t, in, over});
				put(t, 167, {bool_t, cond, w[i + 1], in});
			}
			const uint32_t lop = out[last] & 0xffffu;
			out.insert(lop == 247 || lop == 246 ? out.begin() + long(last) : out.end(), t.begin(), t.end());
		}
		last = out.size();
		out.insert(out.end(), w.begin() + long(i), w.begin() + long(i + n));
		if (cond != 0) out[last + 1] = cond;
		if (op == 15 && w[1] >= 0x10400u) {
			out.push_back(var); // 1.4: the interface lists every global variable
			out[last] += 1u << 16u;
		}
		i += n;
	}
	out[3] = bound;
	w      = std::move(out);
	return true;
}

// Vertex shaders: every output (position first, then the locations in order) is also stored to a
// storage buffer at `binding` (dword (vertex index % vertices) * stride + n), by a new entry point
// that calls the old one. Returns the stride in dwords, 0 when the module has not the expected form.
struct Capture {
	uint32_t stride = 0;
	std::vector<std::string> names; // of each dword
};

inline Capture CaptureVertex(std::vector<uint32_t>& w, uint32_t binding, uint32_t vertices) {
	Capture cap;
	uint32_t bound = w[3];
	uint32_t void_t = 0, fn_t = 0, uint_t = 0, float_t = 0, old_main = 0, vertex_index = 0, instance = 0;
	std::map<uint32_t, uint32_t> location, builtin, vec_n; // vec type -> n
	std::map<uint32_t, std::pair<uint32_t, uint32_t>> ptr; // ptr type -> (class, pointee)
	std::map<uint32_t, uint32_t> vecs, vec_comp;
	struct Var { uint32_t id, type, cls; };
	std::vector<Var> vars;
	std::set<uint32_t> structs;
	std::map<uint32_t, uint32_t> struct_first;
	size_t entry_at = 0, first_fn = 0, deco_end = 0;
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, op = w[i] & 0xffffu;
		if (n == 0) return cap;
		const uint32_t* o = &w[i];
		if (op == 15) entry_at = i, old_main = o[2];
		if (op == 71 && o[2] == 30) location[o[1]] = o[3];
		if (op == 71 && o[2] == 11) builtin[o[1]] = o[3];
		if (op == 71 || op == 72) deco_end = i + n;
		if (op == 19) void_t = o[1];
		if (op == 21 && o[2] == 32 && o[3] == 0) uint_t = o[1];
		if (op == 22 && o[2] == 32) float_t = o[1];
		if (op == 23) vecs[o[1]] = o[3], vec_comp[o[1]] = o[2];
		if (op == 30) structs.insert(o[1]), struct_first[o[1]] = n > 2 ? o[2] : 0;
		if (op == 33 && n == 3) fn_t = o[1];
		if (op == 32) ptr[o[1]] = {o[2], o[3]};
		if (op == 59) vars.push_back({o[2], o[1], o[3]});
		if (op == 54 && first_fn == 0) first_fn = i;
		i += n;
	}
	for (const auto& v: vars) {
		if (v.cls == 1 && builtin.contains(v.id) && builtin[v.id] == 42) vertex_index = v.id;
		if (v.cls == 1 && builtin.contains(v.id) && builtin[v.id] == 43) instance = v.id;
	}
	(void)instance;
	if (fn_t == 0 || uint_t == 0 || float_t == 0 || vertex_index == 0 || first_fn == 0) return cap;
	// The outputs to capture.
	struct Out { uint32_t var, vec, n; bool block; std::string name; };
	std::vector<Out> outs;
	uint32_t vec4 = 0;
	for (auto& [t, n]: vecs) if (n == 4 && vec_comp[t] == float_t) vec4 = t;
	for (const auto& v: vars) {
		if (v.cls != 3) continue;
		const uint32_t p = ptr[v.type].second;
		if (structs.contains(p) && struct_first[p] == vec4) outs.insert(outs.begin(), {v.id, vec4, 4, true, "position"});
	}
	std::map<uint32_t, Var> by_loc;
	for (const auto& v: vars) if (v.cls == 3 && location.contains(v.id)) by_loc[location[v.id]] = v;
	for (auto& [loc, v]: by_loc) {
		const uint32_t p = ptr[v.type].second;
		if (vecs.contains(p) && vec_comp[p] == float_t) outs.push_back({v.id, p, vecs[p], false, "param" + std::to_string(loc)});
	}
	if (outs.empty()) return cap;
	std::vector<uint32_t> deco, defs, fn;
	const auto op = [](std::vector<uint32_t>& to, uint32_t o, std::initializer_list<uint32_t> a) {
		to.push_back(uint32_t(a.size() + 1) << 16u | o);
		to.insert(to.end(), a);
	};
	const uint32_t rt = bound++, st = bound++, pst = bound++, pu = bound++, buf = bound++, arr = bound++, one = bound++;
	op(deco, 71, {rt, 6, 4});
	op(deco, 72, {st, 0, 35, 0});
	op(deco, 71, {st, 2});
	op(deco, 71, {buf, 34, 0});
	op(deco, 71, {buf, 33, binding});
	(void)arr, (void)one;
	op(defs, 29, {rt, uint_t});
	op(defs, 30, {st, rt});
	op(defs, 32, {pst, 12, st});
	op(defs, 59, {pst, buf, 12});
	uint32_t pu_t = 0;
	for (auto& [t, p]: ptr) if (p.first == 12 && p.second == uint_t) pu_t = t;
	if (pu_t == 0) pu_t = pu, op(defs, 32, {pu, 12, uint_t});
	uint32_t pout = 0;
	for (auto& [t, p]: ptr) if (p.first == 3 && p.second == vec4) pout = t;
	if (pout == 0) pout = bound++, op(defs, 32, {pout, 3, vec4});
	std::map<uint32_t, uint32_t> k;
	const auto konst = [&](uint32_t v) {
		if (!k.contains(v)) {
			k[v] = bound++;
			op(defs, 43, {uint_t, k[v], v});
		}
		return k[v];
	};
	uint32_t stride = 0;
	for (const auto& x: outs) stride += x.n;
	const uint32_t nm = bound++;
	op(fn, 54, {void_t, nm, 0, fn_t});
	op(fn, 248, {bound++});
	op(fn, 57, {void_t, bound++, old_main});
	// The vertex index may be an int variable: load as its own type.
	uint32_t vi_type = 0;
	for (const auto& v: vars) if (v.id == vertex_index) vi_type = ptr[v.type].second;
	uint32_t vi = bound++;
	op(fn, 61, {vi_type, vi, vertex_index});
	if (vi_type != uint_t) {
		const uint32_t c = bound++;
		op(fn, 124, {uint_t, c, vi});
		vi = c;
	}
	const uint32_t row = bound++, base = bound++;
	op(fn, 137, {uint_t, row, vi, konst(vertices)});
	op(fn, 132, {uint_t, base, row, konst(stride)});
	uint32_t at = 0;
	for (const auto& x: outs) {
		uint32_t p = x.var;
		if (x.block) {
			p = bound++;
			op(fn, 65, {pout, p, x.var, konst(0)});
		}
		const uint32_t v = bound++;
		op(fn, 61, {x.vec, v, p});
		for (uint32_t c = 0; c < x.n; c++, at++) {
			const uint32_t e = bound++, u = bound++, idx = bound++, q = bound++;
			op(fn, 81, {float_t, e, v, c});
			op(fn, 124, {uint_t, u, e});
			op(fn, 128, {uint_t, idx, base, konst(at)});
			op(fn, 65, {pu_t, q, buf, konst(0), idx});
			op(fn, 62, {q, u});
			cap.names.push_back(x.name + "." + "xyzw"[c]);
		}
	}
	op(fn, 253, {});
	op(fn, 56, {});
	// Assemble: entry point and execution modes name the new function.
	std::vector<uint32_t> out(w.begin(), w.begin() + 5);
	for (size_t i = 5; i < w.size();) {
		const uint32_t n = w[i] >> 16u, o = w[i] & 0xffffu;
		if (i == first_fn) out.insert(out.end(), defs.begin(), defs.end());
		const size_t to = out.size();
		out.insert(out.end(), w.begin() + i, w.begin() + i + n);
		if (o == 15) out[to + 2] = nm;
		if (o == 16 && out[to + 1] == old_main) out[to + 1] = nm;
		i += n;
		if (i == deco_end) out.insert(out.end(), deco.begin(), deco.end());
	}
	out.insert(out.end(), fn.begin(), fn.end());
	out[3] = bound;
	w          = std::move(out);
	cap.stride = stride;
	(void)entry_at;
	return cap;
}

} // namespace val
