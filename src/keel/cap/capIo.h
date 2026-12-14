// SPDX-License-Identifier: GPL-2.0-only
// Keel capture file writer and reader (format: capFormat.h). Needs libzstd.
#pragma once

#include "keel/cap/capFormat.h"

#include <zstd.h>

#include <cstdio>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <unistd.h>

#include <atomic>
#include <condition_variable>
#include <memory>
#include <mutex>
#define KEEL_CAP_HAS_DISPATCH_IO 1
#endif

namespace Keel::Cap {

namespace Detail {
inline void Put32(std::vector<uint8_t>& o, uint32_t v) {
	for (unsigned i = 0; i < 4; ++i) {
		o.push_back(static_cast<uint8_t>(v >> (8u * i)));
	}
}
inline void Put64(std::vector<uint8_t>& o, uint64_t v) {
	for (unsigned i = 0; i < 8; ++i) {
		o.push_back(static_cast<uint8_t>(v >> (8u * i)));
	}
}
inline uint32_t Get32(const uint8_t* p) {
	return static_cast<uint32_t>(p[0]) | static_cast<uint32_t>(p[1]) << 8 |
	       static_cast<uint32_t>(p[2]) << 16 | static_cast<uint32_t>(p[3]) << 24;
}
inline uint64_t Get64(const uint8_t* p) {
	return static_cast<uint64_t>(Get32(p)) | static_cast<uint64_t>(Get32(p + 4)) << 32;
}
inline uint32_t Check(const std::vector<uint8_t>& raw) {
	return static_cast<uint32_t>(Hash64(raw.data(), raw.size()));
}
} // namespace Detail

class Writer {
public:
	~Writer() { Close(); }

	// path == nullptr: keep the bytes in memory (MemoryData), for tests and tools.
	// Chunk writes of a file capture go through dispatch_io on a serial queue when SetAsync(true) was
	// called before Open (Apple only; compression moves off the calling thread too). The bytes are the
	// same as the synchronous path writes; each chunk is ONE dispatch_io_write, so a process killed
	// mid-write leaves whole chunks followed by at most one cut chunk (the reader stops there).
	void SetAsync(bool on) { async_ = on; }
	void SetMaxInflight(size_t bytes) { max_inflight_ = bytes; }
	bool AsyncActive() const { return io_active_; }

	bool Open(const char* path, const Header& h) {
		Close();
		if (path != nullptr) {
#if defined(KEEL_CAP_HAS_DISPATCH_IO)
			if (async_) {
				if (!OpenAsync(path)) {
					return false;
				}
			} else
#endif
			{
				f_ = std::fopen(path, "wb");
				if (f_ == nullptr) {
					return false;
				}
			}
		}
		memory_ = path == nullptr;
		open_   = true;
		std::vector<uint8_t> hd;
		hd.insert(hd.end(), kMagic, kMagic + 8);
		Detail::Put32(hd, h.version);
		Detail::Put32(hd, kHeaderSize);
		Detail::Put32(hd, h.abi);
		Detail::Put32(hd, h.flags);
		Detail::Put64(hd, h.created_unix);
		Detail::Put32(hd, h.frames);
		Detail::Put32(hd, h.skip);
		hd.resize(kHeaderSize, 0);
		return Emit(hd.data(), hd.size());
	}

	bool Append(Kind kind, uint16_t thread, const std::vector<uint8_t>& payload) {
		if (!open_ || payload.size() > kMaxRecord) {
			return false;
		}
		Detail::Put32(raw_, static_cast<uint32_t>(kind) | static_cast<uint32_t>(thread) << 16);
		Detail::Put32(raw_, static_cast<uint32_t>(payload.size()));
		raw_.insert(raw_.end(), payload.begin(), payload.end());
		++records_;
		return raw_.size() >= chunk_target_ ? Flush() : true;
	}

	// Writes the pending records as one chunk (so a crash loses at most what came after).
	bool Flush() {
		if (!open_ || raw_.empty()) {
			return true;
		}
#if defined(KEEL_CAP_HAS_DISPATCH_IO)
		if (io_active_) {
			return FlushAsync();
		}
#endif
		std::vector<uint8_t> comp(ZSTD_compressBound(raw_.size()));
		const size_t         n = ZSTD_compress(comp.data(), comp.size(), raw_.data(), raw_.size(), 3);
		const bool           stored = ZSTD_isError(n) || n >= raw_.size();
		std::vector<uint8_t> hd;
		Detail::Put32(hd, kChunkMagic);
		Detail::Put32(hd, static_cast<uint32_t>(raw_.size()));
		Detail::Put32(hd, stored ? 0u : static_cast<uint32_t>(n));
		Detail::Put32(hd, Detail::Check(raw_));
		bool ok = Emit(hd.data(), hd.size());
		ok      = (stored ? Emit(raw_.data(), raw_.size()) : Emit(comp.data(), n)) && ok;
		raw_.clear();
		return ok;
	}

	bool Close() {
		if (!open_) {
			return true;
		}
		bool ok = Flush();
		open_   = false;
#if defined(KEEL_CAP_HAS_DISPATCH_IO)
		if (io_active_) {
			ok = CloseAsync() && ok;
		}
#endif
		if (f_ != nullptr) {
			std::fclose(f_);
			f_ = nullptr;
		}
		return ok;
	}

	void                        SetChunkTarget(size_t bytes) { chunk_target_ = bytes; }
	uint64_t                    Records() const { return records_; }
	const std::vector<uint8_t>& MemoryData() const { return mem_; }
	bool                        IsOpen() const { return open_; }

private:
#if defined(KEEL_CAP_HAS_DISPATCH_IO)
	struct Async {
		std::mutex              mu;
		std::condition_variable cv;
		size_t                  inflight = 0;
		int                     error    = 0;
	};
	bool OpenAsync(const char* path) {
		const int fd = ::open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
		if (fd < 0) {
			return false;
		}
		as_     = std::make_shared<Async>();
		q_      = dispatch_queue_create("keel.cap.writer", DISPATCH_QUEUE_SERIAL);
		done_   = dispatch_semaphore_create(0);
		auto sem = done_;
		io_     = dispatch_io_create(DISPATCH_IO_STREAM, fd, q_, ^(int) {
            ::close(fd);
            dispatch_semaphore_signal(sem);
		});
		if (io_ == nullptr) {
			::close(fd);
			dispatch_release(q_);
			dispatch_release(done_);
			q_ = nullptr;
			done_ = nullptr;
			return false;
		}
		io_active_ = true;
		return true;
	}
	void WriteAsync(std::shared_ptr<std::vector<uint8_t>> bytes, size_t accounted) {
		auto as = as_;
		dispatch_data_t d = dispatch_data_create(bytes->data(), bytes->size(), q_, DISPATCH_DATA_DESTRUCTOR_DEFAULT);
		dispatch_io_write(io_, 0, d, q_, ^(bool done, dispatch_data_t, int err) {
			if (done) {
				std::lock_guard lock(as->mu);
				if (err != 0 && as->error == 0) {
					as->error = err;
				}
				as->inflight -= accounted;
				as->cv.notify_all();
			}
		});
		dispatch_release(d);
	}
	bool EmitAsync(const void* p, size_t n) {
		auto b = std::make_shared<std::vector<uint8_t>>(static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
		WriteAsync(std::move(b), 0);
		return true;
	}
	bool FlushAsync() {
		auto raw = std::make_shared<std::vector<uint8_t>>(std::move(raw_));
		raw_.clear();
		const size_t n = raw->size();
		{
			std::unique_lock lock(as_->mu);
			as_->cv.wait(lock, [&] { return as_->inflight == 0 || as_->inflight + n <= max_inflight_; });
			as_->inflight += n;
		}
		dispatch_async(q_, ^{
			std::vector<uint8_t> comp(ZSTD_compressBound(raw->size()));
			const size_t         c = ZSTD_compress(comp.data(), comp.size(), raw->data(), raw->size(), 3);
			const bool           stored = ZSTD_isError(c) || c >= raw->size();
			auto                 out    = std::make_shared<std::vector<uint8_t>>();
			Detail::Put32(*out, kChunkMagic);
			Detail::Put32(*out, static_cast<uint32_t>(raw->size()));
			Detail::Put32(*out, stored ? 0u : static_cast<uint32_t>(c));
			Detail::Put32(*out, Detail::Check(*raw));
			if (stored) {
				out->insert(out->end(), raw->begin(), raw->end());
			} else {
				out->insert(out->end(), comp.begin(), comp.begin() + c);
			}
			WriteAsync(out, n);
		});
		std::lock_guard lock(as_->mu);
		return as_->error == 0;
	}
	bool CloseAsync() {
		dispatch_sync(q_, ^{}); // every chunk block has issued its write
		dispatch_io_close(io_, 0);
		dispatch_semaphore_wait(done_, DISPATCH_TIME_FOREVER); // the channel finished its writes and closed the file
		bool ok;
		{
			std::lock_guard lock(as_->mu);
			ok = as_->error == 0;
		}
		dispatch_release(io_);
		dispatch_release(q_);
		dispatch_release(done_);
		io_ = nullptr;
		q_ = nullptr;
		done_ = nullptr;
		io_active_ = false;
		as_.reset();
		return ok;
	}
	std::shared_ptr<Async> as_;
	dispatch_queue_t       q_    = nullptr;
	dispatch_io_t          io_   = nullptr;
	dispatch_semaphore_t   done_ = nullptr;
#endif
	bool   async_        = false;
	bool   io_active_    = false;
	size_t max_inflight_ = 64u << 20;

	bool Emit(const void* p, size_t n) {
#if defined(KEEL_CAP_HAS_DISPATCH_IO)
		if (io_active_) {
			return EmitAsync(p, n);
		}
#endif
		if (memory_) {
			const auto* b = static_cast<const uint8_t*>(p);
			mem_.insert(mem_.end(), b, b + n);
			return true;
		}
		return f_ != nullptr && std::fwrite(p, 1, n, f_) == n;
	}
	FILE*                f_      = nullptr;
	bool                 memory_ = false;
	bool                 open_   = false;
	size_t               chunk_target_ = 1u << 20;
	uint64_t             records_      = 0;
	std::vector<uint8_t> raw_;
	std::vector<uint8_t> mem_;
};

class Reader {
public:
	bool LoadFile(const char* path) {
		FILE* f = std::fopen(path, "rb");
		if (f == nullptr) {
			err_ = "cannot open file";
			return false;
		}
		std::vector<uint8_t> all;
		uint8_t              tmp[1 << 16];
		size_t               n;
		while ((n = std::fread(tmp, 1, sizeof(tmp), f)) != 0) {
			all.insert(all.end(), tmp, tmp + n);
		}
		std::fclose(f);
		return LoadMemory(std::move(all));
	}

	bool LoadMemory(std::vector<uint8_t> bytes) {
		data_ = std::move(bytes);
		pos_ = 0;
		chunk_.clear();
		chunk_pos_ = 0;
		truncated_ = false;
		err_.clear();
		if (data_.size() < kHeaderSize || std::memcmp(data_.data(), kMagic, 8) != 0) {
			err_ = "not a keel capture";
			return false;
		}
		const uint8_t* p = data_.data();
		hdr_.version     = Detail::Get32(p + 8);
		const uint32_t hs = Detail::Get32(p + 12);
		if (hdr_.version != kVersion || hs < kHeaderSize || hs > data_.size()) {
			err_ = "unsupported capture version";
			return false;
		}
		hdr_.abi          = Detail::Get32(p + 16);
		hdr_.flags        = Detail::Get32(p + 20);
		hdr_.created_unix = Detail::Get64(p + 24);
		hdr_.frames       = Detail::Get32(p + 32);
		hdr_.skip         = Detail::Get32(p + 36);
		pos_              = hs;
		return true;
	}

	const Header& Hdr() const { return hdr_; }

	// false at the end of the file, or at the first damaged / cut chunk (Truncated() tells).
	bool Next(Record* r) {
		while (chunk_pos_ >= chunk_.size()) {
			if (!NextChunk()) {
				return false;
			}
		}
		if (chunk_.size() - chunk_pos_ < kRecordHdrSize) {
			return Fail("cut record header");
		}
		const uint8_t* p   = chunk_.data() + chunk_pos_;
		const uint32_t kt  = Detail::Get32(p);
		const uint32_t len = Detail::Get32(p + 4);
		if (len > chunk_.size() - chunk_pos_ - kRecordHdrSize) {
			return Fail("record longer than its chunk");
		}
		r->kind   = static_cast<Kind>(kt & 0xffffu);
		r->thread = static_cast<uint16_t>(kt >> 16);
		r->payload.assign(p + kRecordHdrSize, p + kRecordHdrSize + len);
		chunk_pos_ += kRecordHdrSize + len;
		return true;
	}

	bool               Truncated() const { return truncated_; }
	const std::string& Error() const { return err_; }

private:
	bool Fail(const char* why) {
		truncated_ = true;
		err_       = why;
		chunk_.clear();
		chunk_pos_ = 0;
		pos_       = data_.size();
		return false;
	}
	bool NextChunk() {
		chunk_.clear();
		chunk_pos_ = 0;
		if (pos_ == data_.size()) {
			return false; // clean end
		}
		if (data_.size() - pos_ < kChunkHdrSize) {
			return Fail("cut chunk header");
		}
		const uint8_t* p    = data_.data() + pos_;
		const uint32_t raw  = Detail::Get32(p + 4);
		const uint32_t comp = Detail::Get32(p + 8);
		const uint32_t chk  = Detail::Get32(p + 12);
		if (Detail::Get32(p) != kChunkMagic || raw > kMaxChunk) {
			return Fail("bad chunk header");
		}
		const uint32_t stored = comp == 0 ? raw : comp;
		if (data_.size() - pos_ - kChunkHdrSize < stored) {
			return Fail("cut chunk payload");
		}
		const uint8_t* body = p + kChunkHdrSize;
		chunk_.resize(raw);
		if (comp == 0) {
			std::memcpy(chunk_.data(), body, raw);
		} else {
			const size_t n = ZSTD_decompress(chunk_.data(), raw, body, comp);
			if (ZSTD_isError(n) || n != raw) {
				return Fail("chunk does not decompress");
			}
		}
		if (Detail::Check(chunk_) != chk) {
			return Fail("chunk checksum");
		}
		pos_ += kChunkHdrSize + stored;
		return true;
	}

	std::vector<uint8_t> data_;
	size_t               pos_ = 0;
	std::vector<uint8_t> chunk_;
	size_t               chunk_pos_ = 0;
	Header               hdr_;
	bool                 truncated_ = false;
	std::string          err_;
};

} // namespace Keel::Cap
