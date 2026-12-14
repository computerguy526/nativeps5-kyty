#ifndef EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTGAMEFILE_H_
#define EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTGAMEFILE_H_

#include "common/archive.h"

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <span>
#include <system_error>

#if !defined(_WIN32)
#include <dlfcn.h>
#include <sys/types.h>
#endif

namespace Libs::Graphics {

// The host process's files that stand in for a missing game file (ps5recomp runtime,
// kernel/vfs/nps5_segfile.h): <file>.nps5seg/ beside the missing <file>, either segments on disk
// ("nps5seg/1", tools-host/gamepack.py) or a member of the player's PS5 package read through the
// nps5-pkgfsd helper ("nps5pkgref/1", the game folder nps5 makes for a .pkg: only the executables
// are real files there). The guest reads its data files this way; the list loader reads the same
// bytes the same way, so a list whose shaders sit in data files resolves from any form of the dump
// (folder, segmented, package) and nothing is copied out. Resolved once with dlsym: a process
// without the runtime (the list tools) has none, and a missing file stays missing.
struct PipelineListHostFiles {
	using LookupFn = void* (*)(const char* host);
	using SizeFn   = uint64_t (*)(const void* file);
	using PreadFn  = long (*)(void* file, void* buf, size_t n, uint64_t off, void* reader); // ssize_t; reader NULL = pread(2)
	LookupFn lookup = nullptr;
	SizeFn   size   = nullptr;
	PreadFn  pread  = nullptr;

	[[nodiscard]] bool Usable() const { return lookup != nullptr && size != nullptr && pread != nullptr; }
};

// Tests: replace the runtime's functions (nullptr = the runtime's again).
inline const PipelineListHostFiles*& PipelineListHostFilesOverride() {
	static const PipelineListHostFiles* api = nullptr;
	return api;
}

inline const PipelineListHostFiles& PipelineListHostFilesApi() {
	if (const auto* api = PipelineListHostFilesOverride(); api != nullptr) return *api;
	static const PipelineListHostFiles runtime = [] {
		PipelineListHostFiles r;
#if !defined(_WIN32)
		r.lookup = reinterpret_cast<PipelineListHostFiles::LookupFn>(dlsym(RTLD_DEFAULT, "nps5_segfile_lookup"));
		r.size   = reinterpret_cast<PipelineListHostFiles::SizeFn>(dlsym(RTLD_DEFAULT, "nps5_segfile_size"));
		r.pread  = reinterpret_cast<PipelineListHostFiles::PreadFn>(dlsym(RTLD_DEFAULT, "nps5_segfile_pread"));
#endif
		return r;
	}();
	return runtime;
}

// A file of the game that the pipeline list reads shader code from (KYTY_PIPELINE_LIST,
// pipelineCache.cpp; NPS5_PSM_LIST, psm_cache_translate.cpp): a host file, read with a stream, a
// member of a game archive ("game.zar!/eboot.bin", common/archive.h), which a stream cannot open,
// or, when there is no such host file, the host process's stand-in for it (PipelineListHostFiles:
// a package member or a segmented file). A plain file always wins, as in the guest's VFS.
class PipelineListGameFile {
public:
	explicit PipelineListGameFile(const std::filesystem::path& path): m_path(path) {
		if (Common::IsArchivePath(path)) {
			m_member = Common::OpenArchiveFile(path);
		} else {
			m_stream.open(path, std::ios::binary);
			if (!m_stream.is_open() && !path.empty()) {
				const auto& host = PipelineListHostFilesApi();
				if (host.Usable()) {
					m_host      = host;
					m_host_file = host.lookup(path.c_str());
				}
			}
		}
	}

	// A host file: whether it was opened and its last read was complete (the stream's state).
	[[nodiscard]] bool Ok() const {
		return m_member != nullptr || m_host_file != nullptr || (m_stream.is_open() && !m_stream.fail());
	}

	// Read through the host process (a package member or a segmented file), not from a host file.
	[[nodiscard]] bool ThroughHost() const { return m_host_file != nullptr; }

	// False when the size is not known.
	[[nodiscard]] bool Size(uint64_t& size) const {
		if (m_member != nullptr) {
			size = m_member->Size();
			return true;
		}
		if (m_host_file != nullptr) {
			size = m_host.size(m_host_file);
			return true;
		}
		std::error_code error;
		size = std::filesystem::file_size(m_path, error);
		return !error;
	}

	// Fills `out` with the bytes at `offset`; false when the file does not hold them all.
	bool Read(uint64_t offset, std::span<uint8_t> out) {
		if (m_host_file != nullptr) {
			if (offset > m_host.size(m_host_file) || out.size() > m_host.size(m_host_file) - offset) return false;
			size_t done = 0;
			while (done < out.size()) {
				const long got = m_host.pread(m_host_file, out.data() + done, out.size() - done, offset + done, nullptr);
				if (got <= 0) return false;
				done += static_cast<size_t>(got);
			}
			return true;
		}
		if (m_member == nullptr) {
			m_stream.clear();
			m_stream.seekg(static_cast<std::streamoff>(offset));
			return static_cast<bool>(m_stream.read(reinterpret_cast<char*>(out.data()),
			                                       static_cast<std::streamsize>(out.size())));
		}
		if (!m_member->Seek(offset)) return false;
		size_t done = 0;
		while (done < out.size()) {
			const auto step =
			    static_cast<uint32_t>(std::min<size_t>(out.size() - done, size_t {64} << 20u));
			uint32_t got = 0;
			m_member->Read(out.data() + done, step, &got);
			if (got == 0) return false;
			done += got;
		}
		return true;
	}

private:
	std::filesystem::path                m_path;
	std::ifstream                        m_stream;
	std::unique_ptr<Common::ArchiveFile> m_member;
	PipelineListHostFiles                m_host;
	void*                                m_host_file = nullptr;
};

} // namespace Libs::Graphics

#endif /* EMULATOR_SRC_GRAPHICS_HOST_GPU_RENDERER_PIPELINE_PIPELINELISTGAMEFILE_H_ */
