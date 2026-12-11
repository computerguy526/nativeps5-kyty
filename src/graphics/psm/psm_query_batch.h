#ifndef EMULATOR_SRC_GRAPHICS_PSM_PSM_QUERY_BATCH_H_
#define EMULATOR_SRC_GRAPHICS_PSM_PSM_QUERY_BATCH_H_

// psm: the memory of occlusion queries as they leave it, for one kernel to write in one go
// (NPS5_PSM_QUERY_BATCH, psm_sync.mm).
//
// A game that culls with occlusion queries clears each query's 256 bytes with a WRITE_DATA and has a begin
// and an end count written into them, thousands of times in a row. Nothing is drawn in between (the boxes
// are left out), so only what the memory holds at the end counts: the clears and the counts are put
// together here, in order, per 256-byte piece of memory. Plain C++ (tests/psm/psm_query_batch_test.cpp).

#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstring>
#include <unordered_map>
#include <vector>

namespace Libs::Graphics::Psm {

class QueryBatch {
public:
	static constexpr uint64_t PieceBytes  = 256;
	static constexpr uint32_t PieceDwords = 64;
	static constexpr uint64_t MostBytes   = 1024; // of one write
	static constexpr uint32_t MostPieces  = MostBytes / PieceBytes + 1u;

	// What the kernel reads.
	struct Piece {
		uint64_t address = 0; // the GPU's
		uint64_t mask    = 0; // the dwords that are written
		uint32_t data[PieceDwords] {};
	};
	static_assert(sizeof(Piece) == 272);

	[[nodiscard]] static constexpr uint64_t FirstPiece(uint64_t address) { return address / PieceBytes; }
	[[nodiscard]] static constexpr uint32_t PieceCount(uint64_t address, uint64_t bytes) {
		return static_cast<uint32_t>((address + bytes - 1u) / PieceBytes - address / PieceBytes + 1u);
	}

	// [address, +bytes) becomes `data` (null: zeros). Dwords; gpu: where its pieces are for the GPU.
	void Write(uint64_t address, uint64_t bytes, const uint32_t* data, const uint64_t* gpu) {
		const uint64_t first = FirstPiece(address);
		for (uint64_t done = 0; done < bytes;) {
			const uint64_t at    = address + done;
			const uint32_t dword = static_cast<uint32_t>(at % PieceBytes) / 4u;
			const uint32_t count = static_cast<uint32_t>(std::min<uint64_t>(PieceDwords - dword, (bytes - done) / 4u));
			auto&          piece = Get(FirstPiece(at), gpu[FirstPiece(at) - first]);
			if (data != nullptr) {
				std::memcpy(piece.data + dword, reinterpret_cast<const char*>(data) + done, count * 4u);
			} else {
				std::memset(piece.data + dword, 0, count * 4u);
			}
			piece.mask |= (count == 64u ? ~uint64_t {0} : (uint64_t {1} << count) - 1u) << dword;
			done += count * 4u;
		}
	}
	// A query's count: `value` into `pairs` qwords 16 bytes apart.
	void Count(uint64_t address, uint32_t pairs, uint64_t value, const uint64_t* gpu) {
		for (uint32_t i = 0; i < pairs; i++) {
			const uint64_t at = address + uint64_t {i} * 16u;
			Write(at, 8, reinterpret_cast<const uint32_t*>(&value), gpu + (FirstPiece(at) - FirstPiece(address)));
		}
	}
	// Whether something of the range is in here / all of it.
	[[nodiscard]] bool Touches(uint64_t address, uint64_t bytes) const {
		const uint64_t first = FirstPiece(address);
		for (uint32_t i = 0; i < PieceCount(address, bytes); i++) {
			if (m_index.contains(first + i)) {
				return true;
			}
		}
		return false;
	}
	[[nodiscard]] bool Covers(uint64_t address, uint64_t bytes) const {
		for (uint64_t done = 0; done < bytes; done += 4u) {
			const auto found = m_index.find(FirstPiece(address + done));
			if (found == m_index.end() ||
			    (m_pieces[found->second].mask >> ((address + done) % PieceBytes / 4u) & 1u) == 0) {
				return false;
			}
		}
		return true;
	}
	[[nodiscard]] bool   Empty() const { return m_pieces.empty(); }
	[[nodiscard]] size_t Size() const { return m_pieces.size(); }

	struct Taken {
		std::vector<Piece>    pieces;
		std::vector<uint64_t> guests; // their guest addresses

		// f(address, bytes) for the guest memory they write, neighbours together.
		template <typename F>
		void ForEachRange(F&& f) const {
			std::vector<uint32_t> order(guests.size());
			for (uint32_t i = 0; i < order.size(); i++) {
				order[i] = i;
			}
			std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return guests[a] < guests[b]; });
			uint64_t lo = 0, hi = 0;
			for (const auto i: order) {
				const uint64_t mask = pieces[i].mask;
				const uint64_t from = guests[i] + uint64_t {static_cast<uint32_t>(std::countr_zero(mask))} * 4u;
				const uint64_t to   = guests[i] + uint64_t {64u - static_cast<uint32_t>(std::countl_zero(mask))} * 4u;
				if (from != hi) {
					if (hi != lo) {
						f(lo, hi - lo);
					}
					lo = from;
				}
				hi = to;
			}
			if (hi != lo) {
				f(lo, hi - lo);
			}
		}
	};
	[[nodiscard]] Taken Take() {
		Taken taken {std::move(m_pieces), std::move(m_guests)};
		m_pieces.clear();
		m_guests.clear();
		m_index.clear();
		return taken;
	}

private:
	Piece& Get(uint64_t piece, uint64_t gpu) {
		const auto [found, added] = m_index.try_emplace(piece, static_cast<uint32_t>(m_pieces.size()));
		if (added) {
			m_pieces.emplace_back().address = gpu;
			m_guests.push_back(piece * PieceBytes);
		}
		return m_pieces[found->second];
	}

	std::vector<Piece>                     m_pieces;
	std::vector<uint64_t>                  m_guests;
	std::unordered_map<uint64_t, uint32_t> m_index; // piece -> m_pieces
};

} // namespace Libs::Graphics::Psm

#endif // EMULATOR_SRC_GRAPHICS_PSM_PSM_QUERY_BATCH_H_
