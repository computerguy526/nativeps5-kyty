// psm_spirv_tool: offline check of the psm shader converter (graphics/psm/psm_spirv.h).
//   psm_spirv_tool <dir|file.spv>... [--out DIR (write .metal)] [--flags N] [--jobs N] [--no-compile]
//                  [--pipelines (also build compute pipeline states)] [--max-words N]
//                  [--salt TEXT (a comment line first: Metal's own cache misses)] [--times FILE (name, stage, words,
//                  convert ms, library ms, pipeline ms per shader)]
// Every .spv -> MSL -> newLibraryWithSource on the local GPU; prints the pass count and the reasons
// of the failures by count. Local shader dumps only; nothing it writes belongs in git.
#include "graphics/psm/psm_spirv.h"

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

using namespace Libs::Graphics;
namespace fs = std::filesystem;

namespace {

ShaderType StageOf(const std::vector<uint32_t>& w) {
	for (size_t i = 5; i < w.size() && (w[i] >> 16u) != 0; i += w[i] >> 16u) {
		if ((w[i] & 0xffffu) == 15u) { // OpEntryPoint
			switch (w[i + 1]) {
				case 0: return ShaderType::Vertex;
				case 4: return ShaderType::Pixel;
				case 5: return ShaderType::Compute;
				case 5365: return ShaderType::Mesh;
				default: return ShaderType::Unknown;
			}
		}
	}
	return ShaderType::Unknown;
}

std::string FirstError(const std::string& text) {
	auto at = text.find("error:");
	if (at == std::string::npos) at = 0;
	auto line = text.substr(at, text.find('\n', at) - at);
	for (auto& c: line) {
		if (c >= '0' && c <= '9') c = '#';
	}
	return line.substr(0, 160);
}

} // namespace

int main(int argc, char** argv) {
	std::vector<fs::path> files;
	std::string           out, salt, times_path;
	uint32_t              flags = 0, jobs = 2, math = 1, missing = 0;
	uint64_t              max_words = 0;
	bool                  compile = true, pipelines = false;
	for (int i = 1; i < argc; i++) {
		const std::string a = argv[i];
		if (a == "--out" && i + 1 < argc) out = argv[++i];
		else if (a == "--flags" && i + 1 < argc) flags = std::strtoul(argv[++i], nullptr, 0);
		else if (a == "--missing" && i + 1 < argc) missing = std::strtoul(argv[++i], nullptr, 0);
		else if (a == "--jobs" && i + 1 < argc) jobs = std::strtoul(argv[++i], nullptr, 0);
		else if (a == "--math" && i + 1 < argc) math = std::strtoul(argv[++i], nullptr, 0);
		else if (a == "--max-words" && i + 1 < argc) max_words = std::strtoull(argv[++i], nullptr, 0);
		else if (a == "--no-compile") compile = false;
		else if (a == "--salt" && i + 1 < argc) salt = argv[++i];
		else if (a == "--times" && i + 1 < argc) times_path = argv[++i];
		else if (a == "--pipelines") pipelines = true;
		else if (fs::is_directory(a)) {
			for (const auto& e: fs::directory_iterator(a)) {
				if (e.path().extension() == ".spv") files.push_back(e.path());
			}
		} else files.push_back(a);
	}
	std::ranges::sort(files);
	if (!out.empty()) fs::create_directories(out);
	id<MTLDevice>      device = compile ? MTLCreateSystemDefaultDevice() : nil; // (--no-compile: no Metal at all)
	if (device != nil) {
		device.shouldMaximizeConcurrentCompilation = YES; // (as psm_shader.mm)
		std::printf("Metal: %lu compile tasks at once\n", static_cast<unsigned long>(device.maximumConcurrentCompilationTaskCount));
	}
	// A vertex function that writes the locations a pixel shader reads.
	std::mutex                          pass_mutex;
	std::map<uint32_t, id<MTLFunction>> pass_functions;
	const auto pass_vertex_for = [&](uint32_t locations) {
		std::scoped_lock lock(pass_mutex);
		id<MTLFunction>  function = pass_functions[locations];
		if (function == nil) {
			NSMutableString* text = [NSMutableString stringWithString:@"#include <metal_stdlib>\nusing namespace metal;\nstruct O { float4 p [[position]];\n"];
			for (int k = 0; k < 32; k++) {
				if ((locations >> k & 1u) != 0) [text appendFormat:@"float4 a%d [[user(locn%d)]];\n", k, k];
			}
			[text appendString:@"};\nvertex O vs() { return {}; }\n"];
			function = [[device newLibraryWithSource:text options:nil error:nil] newFunctionWithName:@"vs"];
			pass_functions[locations] = function;
		}
		return function;
	};
	std::atomic<size_t> next {0}, passed {0}, skipped {0};
	std::atomic<uint64_t> convert_ns {0}, compile_ns {0}, pipeline_ns {0};
	std::FILE*            times = times_path.empty() ? nullptr : std::fopen(times_path.c_str(), "w");
	std::mutex         mutex;
	std::map<std::string, std::vector<std::string>> failures;
	const auto work = [&] {
		for (size_t i; (i = next++) < files.size();) @autoreleasepool {
			std::ifstream         in(files[i], std::ios::binary);
			std::string           bytes((std::istreambuf_iterator<char>(in)), {});
			std::vector<uint32_t> words(bytes.size() / 4);
			std::memcpy(words.data(), bytes.data(), words.size() * 4);
			if (max_words != 0 && words.size() > max_words) {
				skipped++;
				continue;
			}
			const auto name  = files[i].stem().string();
			const auto stage = StageOf(words);
			const auto fail  = [&](const std::string& why) {
				std::scoped_lock lock(mutex);
				failures[why].push_back(name);
			};
			const auto t0 = std::chrono::steady_clock::now();
			auto       r  = Psm::SpirvToMsl(words, stage, stage == ShaderType::Vertex ? flags : flags & ~uint32_t(Psm::ShaderFlagRectList),
			                          stage == ShaderType::Pixel ? missing : 0u);
			if (!r.ok && r.error.starts_with("rect list") && (flags & Psm::ShaderFlagRectList) != 0) {
				skipped++; // (a vertex shader with attributes)
				continue;
			}
			const auto t1 = std::chrono::steady_clock::now();
			convert_ns += (t1 - t0).count();
			if (!r.ok) {
				fail("convert: " + r.error);
				continue;
			}
			Psm::ShaderReflection back;
			if (!Psm::DecodeReflection(Psm::EncodeReflection(r.refl), back) ||
			    back.bindings.size() != r.refl.bindings.size() || back.slot_count != r.refl.slot_count) {
				fail("reflection codec");
				continue;
			}
			if (!salt.empty()) r.msl = "// " + salt + "\n" + r.msl;
			if (!out.empty()) {
				std::ofstream o(fs::path(out) / (name + ".metal"), std::ios::binary);
				o << r.msl;
			}
			const auto note = [&](std::chrono::steady_clock::time_point library_end) {
				if (times == nullptr) return;
				const auto now = std::chrono::steady_clock::now();
				std::scoped_lock lock(mutex);
				std::fprintf(times, "%s\t%u\t%zu\t%.1f\t%.1f\t%.1f\n", name.c_str(), static_cast<uint32_t>(stage), words.size(),
				             std::chrono::duration<double, std::milli>(t1 - t0).count(), std::chrono::duration<double, std::milli>(library_end - t1).count(),
				             std::chrono::duration<double, std::milli>(now - library_end).count());
			};
			if (!compile) {
				note(t1);
				passed++;
				continue;
			}
			MTLCompileOptions* options = [MTLCompileOptions new];
			options.languageVersion    = MTLLanguageVersion3_2;
			options.mathMode           = static_cast<MTLMathMode>(math);
			options.preserveInvariance = YES;
			NSError* error             = nil;
			id<MTLLibrary> library = [device newLibraryWithSource:@(r.msl.c_str()) options:options error:&error];
			const auto t2 = std::chrono::steady_clock::now();
			compile_ns += (t2 - t1).count();
			if (library == nil) {
				const std::string text = error.localizedDescription.UTF8String;
				fail("msl: " + FirstError(text));
				if (!out.empty()) {
					std::ofstream o(fs::path(out) / (name + ".err"), std::ios::binary);
					o << text;
				}
				continue;
			}
			if (pipelines) {
				id<MTLFunction> function = [library newFunctionWithName:@"main0"];
				id              pso      = nil;
				if (stage == ShaderType::Compute) {
					pso = [device newComputePipelineStateWithFunction:function error:&error];
				} else if (stage == ShaderType::Mesh) {
					MTLMeshRenderPipelineDescriptor* d = [MTLMeshRenderPipelineDescriptor new];
					d.meshFunction                     = function;
					d.rasterizationEnabled             = NO;
					d.maxTotalThreadsPerMeshThreadgroup =
					    r.refl.workgroup[0] * r.refl.workgroup[1] * r.refl.workgroup[2];
					pso = [device newRenderPipelineStateWithMeshDescriptor:d options:0 reflection:nil error:&error];
				} else {
					MTLRenderPipelineDescriptor* d = [MTLRenderPipelineDescriptor new];
					if (stage == ShaderType::Vertex) {
						MTLVertexDescriptor* v = [MTLVertexDescriptor vertexDescriptor];
						for (uint32_t a = 0; a < 31; a++) {
							if ((r.refl.attributes >> a & 1u) == 0) continue;
							const auto t            = r.refl.attribute_type[a];
							v.attributes[a].format  = t == Psm::OutputType::Uint   ? MTLVertexFormatUInt4
							                          : t == Psm::OutputType::Sint ? MTLVertexFormatInt4
							                                                       : MTLVertexFormatFloat4;
							v.attributes[a].bufferIndex = Psm::VertexBufferTop;
							v.attributes[a].offset      = 0;
							v.layouts[Psm::VertexBufferTop].stride = 16;
						}
						d.vertexDescriptor     = v;
						d.inputPrimitiveTopology = MTLPrimitiveTopologyClassTriangle;
						d.vertexFunction       = function;
						d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
					} else {
						d.vertexFunction   = pass_vertex_for(r.refl.input_locations);
						d.fragmentFunction = function;
						for (uint32_t c = 0; c < 8; c++) {
							const auto t = r.refl.color_type[c];
							if (t == Psm::OutputType::None || (r.refl.dual_source && c > 0)) continue;
							d.colorAttachments[c].pixelFormat = t == Psm::OutputType::Uint   ? MTLPixelFormatRGBA16Uint
							                                    : t == Psm::OutputType::Sint ? MTLPixelFormatRGBA16Sint
							                                                                 : MTLPixelFormatRGBA16Float;
						}
						d.depthAttachmentPixelFormat = MTLPixelFormatDepth32Float;
					}
					pso = [device newRenderPipelineStateWithDescriptor:d error:&error];
				}
				pipeline_ns += (std::chrono::steady_clock::now() - t2).count();
				if (pso == nil) {
					fail(std::string("pipeline: ") + FirstError(error.localizedDescription.UTF8String));
					continue;
				}
			}
			note(t2);
			passed++;
		}
	};
	std::vector<std::thread> threads;
	for (uint32_t t = 0; t < std::max(jobs, 1u); t++) threads.emplace_back(work);
	for (auto& t: threads) t.join();
	std::vector<std::pair<std::string, std::vector<std::string>>> sorted(failures.begin(), failures.end());
	std::ranges::sort(sorted, [](const auto& a, const auto& b) { return a.second.size() > b.second.size(); });
	for (const auto& [why, names]: sorted) {
		std::printf("%5zu  %s\n       e.g.", names.size(), why.c_str());
		for (size_t i = 0; i < std::min<size_t>(names.size(), 4); i++) std::printf(" %s", names[i].c_str());
		std::printf("\n");
	}
	if (times != nullptr) std::fclose(times);
	std::printf("%zu/%zu pass (%zu skipped), convert %.2f ms avg, compile %.1f ms avg, pipeline %.1f ms avg\n", passed.load(), files.size(),
	            skipped.load(), double(convert_ns) / 1e6 / double(std::max<size_t>(files.size(), 1)),
	            double(compile_ns) / 1e6 / double(std::max<size_t>(files.size(), 1)),
	            double(pipeline_ns) / 1e6 / double(std::max<size_t>(files.size(), 1)));
	return sorted.empty() ? 0 : 1;
}
