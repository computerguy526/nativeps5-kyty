cmake_minimum_required(VERSION 3.19...4.3)

if(CMAKE_VERSION VERSION_GREATER_EQUAL 4.0)
	set(CMAKE_POLICY_VERSION_MINIMUM 3.10 CACHE STRING "Minimum policy version for bundled dependencies")
endif()

get_property(KYTY_GENERATOR_IS_MULTI_CONFIG GLOBAL PROPERTY GENERATOR_IS_MULTI_CONFIG)
if(NOT KYTY_GENERATOR_IS_MULTI_CONFIG AND NOT CMAKE_BUILD_TYPE)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Choose the type of build" FORCE)
	set_property(CACHE CMAKE_BUILD_TYPE PROPERTY STRINGS Debug Release RelWithDebInfo MinSizeRel)
endif()

project(Kyty)

find_program(SCCACHE_PROGRAM sccache)
find_program(CCACHE_PROGRAM ccache)

foreach(lang IN ITEMS C CXX)
    # An explicitly empty launcher disables caching for this language.
    if(NOT DEFINED CMAKE_${lang}_COMPILER_LAUNCHER)
        if(SCCACHE_PROGRAM)
            set(CMAKE_${lang}_COMPILER_LAUNCHER "${SCCACHE_PROGRAM}")
            message(STATUS "sccache enabled for ${lang}: ${SCCACHE_PROGRAM}")
        elseif(CCACHE_PROGRAM)
            set(CMAKE_${lang}_COMPILER_LAUNCHER "${CCACHE_PROGRAM}")
            message(STATUS "ccache enabled for ${lang}: ${CCACHE_PROGRAM}")
        endif()
    endif()
endforeach()

set(KYTY_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src")
set(KYTY_TESTS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/tests")
set(KYTY_THIRD_PARTY_DIR "${CMAKE_CURRENT_SOURCE_DIR}/3rdparty")

if(CMAKE_SYSTEM_NAME MATCHES ".*Linux")
	set(LINUX TRUE)
endif()

if (NOT (WIN32 OR LINUX OR APPLE))
    message(FATAL_ERROR "only Windows, Linux, and macOS builds are supported")
endif()

if(WIN32)
	# Prevent Windows headers from defining min/max macros in all targets.
	add_compile_definitions(NOMINMAX)
endif()

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_SCAN_FOR_MODULES OFF)

include("${KYTY_SOURCE_DIR}/utils.cmake")
include(CTest)

option(KYTY_ENABLE_CLANG_TIDY "Run clang-tidy checks during builds" OFF)

set(KYTY_BUILD_ORIGIN "Source" CACHE STRING "Build provenance shown in diagnostics")
set_property(CACHE KYTY_BUILD_ORIGIN PROPERTY STRINGS Source Official Fork)
if(NOT KYTY_BUILD_ORIGIN STREQUAL "Source" AND NOT KYTY_BUILD_ORIGIN STREQUAL "Official" AND
   NOT KYTY_BUILD_ORIGIN STREQUAL "Fork")
	message(FATAL_ERROR "KYTY_BUILD_ORIGIN must be Source, Official, or Fork")
endif()

set(KYTY_RELEASE_TAG "" CACHE STRING "Release tag embedded in official builds")
set(KYTY_BUILD_REPOSITORY "" CACHE STRING "GitHub repository embedded in fork builds")
set(KYTY_OFFICIAL_BUILD OFF)
set(KYTY_FORK_BUILD OFF)
if(KYTY_BUILD_ORIGIN STREQUAL "Official")
	if(KYTY_RELEASE_TAG STREQUAL "")
		message(FATAL_ERROR "Official builds require KYTY_RELEASE_TAG")
	endif()
	set(KYTY_OFFICIAL_BUILD ON)
elseif(KYTY_BUILD_ORIGIN STREQUAL "Fork")
	if(KYTY_BUILD_REPOSITORY STREQUAL "")
		message(FATAL_ERROR "Fork builds require KYTY_BUILD_REPOSITORY")
	endif()
	set(KYTY_FORK_BUILD ON)
endif()

set(CMAKE_WINDOWS_EXPORT_ALL_SYMBOLS ON)

if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
	message(FATAL_ERROR "only 64-bit builds are supported")
endif()

if(CMAKE_BUILD_TYPE MATCHES Debug)
	set(KYTY_BUILD KYTY_BUILD_DEBUG)
else()
	set(KYTY_BUILD KYTY_BUILD_RELEASE)
endif()

if(LINUX OR APPLE)
	# macOS rides the POSIX/Linux code paths until it gets a dedicated platform
	set(KYTY_PLATFORM KYTY_PLATFORM_LINUX)
else()
	set(KYTY_PLATFORM KYTY_PLATFORM_WINDOWS)
endif()

set(CLANG FALSE)
set(GCC FALSE)
set(KYTY_CLANG_CL FALSE)
get_filename_component(KYTY_CXX_COMPILER_NAME "${CMAKE_CXX_COMPILER}" NAME_WE)
string(TOLOWER "${KYTY_CXX_COMPILER_NAME}" KYTY_CXX_COMPILER_NAME)

if(CMAKE_CXX_COMPILER_ID MATCHES "^(Apple)?Clang$")
	set(CLANG TRUE)
	set(KYTY_COMPILER CLANG)
	if(WIN32 AND KYTY_CXX_COMPILER_NAME STREQUAL "clang-cl")
		set(KYTY_CLANG_CL TRUE)
		set(KYTY_LINKER LLD_LINK)
	elseif(APPLE)
		set(KYTY_LINKER LD64) # Apple's default linker; lld flags don't apply
	else()
		set(KYTY_LINKER LLD)
	endif()
	if ((CMAKE_AR MATCHES "llvm") AND (CMAKE_CXX_COMPILER_VERSION VERSION_LESS 12.0.0) AND (CMAKE_CXX_COMPILER MATCHES "winlibs"))
		string(REPLACE "llvm-ar.exe" "ar.exe" CMAKE_AR ${CMAKE_AR}) # llvm-ar.exe 11.0.0 from winlibs is broken
	endif()
elseif(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
	set(GCC TRUE)
	set(KYTY_COMPILER GCC)
	set(KYTY_LINKER LD)
else()
	message(FATAL_ERROR "only Clang and GCC are supported; found ${CMAKE_CXX_COMPILER_ID}")
endif()

set(KYTY_PROJECT_NAME "Emulator" CACHE STRING "Project name suffix")

string(TOLOWER ${KYTY_COMPILER} KYTY_COMPILER_ID)
string(TOLOWER ${KYTY_LINKER} KYTY_LINKER_ID)

if (CLANG AND (KYTY_LINKER STREQUAL LLD))
	set(KYTY_LD_OPTIONS "-fuse-ld=lld")
endif()

if (KYTY_LINKER STREQUAL LD AND NOT LINUX)
	set(KYTY_LD_OPTIONS "-Wl,--image-base=0x100000000000")
endif()

project(Kyty${KYTY_PROJECT_NAME}${CMAKE_BUILD_TYPE}${KYTY_COMPILER} VERSION 0.3.0)

include_directories(
	${KYTY_THIRD_PARTY_DIR}/gtest/include
	${KYTY_THIRD_PARTY_DIR}/gtest
	${KYTY_THIRD_PARTY_DIR}/fmt/include
	${KYTY_THIRD_PARTY_DIR}/magic_enum/include/magic_enum
	${PROJECT_BINARY_DIR}
	${KYTY_SOURCE_DIR}
)

set(KYTY_VERSION "${PROJECT_VERSION}")

configure_file(
  ${KYTY_SOURCE_DIR}/cmake_config.h.in
  ${PROJECT_BINARY_DIR}/cmake_config.h
  )

find_package(Git)

add_custom_target(KytyGitVersion
	COMMAND ${CMAKE_COMMAND}
		-D INPUT_FILE=${KYTY_SOURCE_DIR}/kytyGitVersion.h.in
		-D OUTPUT_FILE=${PROJECT_BINARY_DIR}/kytyGitVersion.h
		-D GIT_EXECUTABLE=${GIT_EXECUTABLE}
		-D GIT_WORKING_DIRECTORY=${CMAKE_CURRENT_SOURCE_DIR}
		-P ${KYTY_SOURCE_DIR}/generate_version.cmake
	BYPRODUCTS ${PROJECT_BINARY_DIR}/kytyGitVersion.h
	COMMENT "Generate kytyGitVersion.h"
)

add_library(kyty_git_version INTERFACE)
add_dependencies(kyty_git_version KytyGitVersion)

if (CMAKE_CXX_COMPILER_VERSION VERSION_GREATER_EQUAL 12.0.0)
	list(APPEND KYTY_IWYU
		kyty_emulator
		common
		#launcher
	)
	list(APPEND KYTY_CLANG_TIDY
		kyty_emulator
		#common
		launcher
	)
endif()

option(KYTY_BUILD_LAUNCHER "Build Qt launcher" ON)

config_compiler_and_linker()

# Host CPU baseline for every target (clang, clang-cl, gcc). Empty: the compiler's default
# (x86-64, SSE2: no POPCNT/BMI/AVX2). x86-64-v3 (AVX2, FMA, BMI1/2, LZCNT, MOVBE) suits releases:
# every CPU that can run PS5 guest code natively (Zen 2 instructions) has it. native or znver4 is
# for a build that only runs on the PC that built it. Floating-point contraction stays off, so
# host float math (constant folding in the recompiler, format conversions) gives the same results
# as the default build. A compile option, not CMAKE_CXX_FLAGS: the codegen version stays.
set(KYTY_MARCH "" CACHE STRING "Host -march (empty: compiler default; x86-64-v3 for releases; native for this PC only)")
if(KYTY_MARCH)
	if(KYTY_CLANG_CL)
		add_compile_options("/clang:-march=${KYTY_MARCH}" "/clang:-ffp-contract=off")
	else()
		add_compile_options("-march=${KYTY_MARCH}" "-ffp-contract=off")
	endif()
	message(STATUS "Host code for -march=${KYTY_MARCH}")
endif()
# The x86-64 level the host code needs (common/cpuCheck.h): kyty_emulator and kyty_launcher check
# the CPU for it at start-up. 0 (no check) for the baseline and for -march values that name no level
# (native, znver4: such builds run on the PC that built them).
set(KYTY_CPU_CHECK_LEVEL 0)
if(KYTY_MARCH MATCHES "^x86-64-v([234])$")
	set(KYTY_CPU_CHECK_LEVEL ${CMAKE_MATCH_1})
elseif(KYTY_X86_64_V3 AND NOT KYTY_MARCH)
	set(KYTY_CPU_CHECK_LEVEL 3)
endif()

# zstd enables ASM. The first configure detects clang-cl's ASM as MSVC-like, but CMake does not save that
# (CMakeASMCompiler.cmake.in). On every later CMake run in the same directory the Ninja generator then
# takes the compiler for a GNU one and writes all paths with forward slashes: a full rebuild, and new
# anonymous-namespace names (they hash the source path, see PGO below). Keep the first run's answer.
if(KYTY_CLANG_CL)
	set(CMAKE_ASM_SIMULATE_ID MSVC)
	set(CMAKE_ASM_COMPILER_FRONTEND_VARIANT MSVC)
endif()

add_subdirectory("${KYTY_THIRD_PARTY_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/3rdparty")

# nps5: native arm64 (kyty_gpu.dylib on Apple silicon). Kyty's own targets (declared below) find
# x86 intrinsic headers in src/compat/arm64 first; third-party code keeps the compiler's.
set(KYTY_HOST_ARM64 OFF)
if(CMAKE_OSX_ARCHITECTURES STREQUAL "arm64" OR (NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(arm64|aarch64|ARM64)$"))
	set(KYTY_HOST_ARM64 ON)
	include_directories(BEFORE "${KYTY_SOURCE_DIR}/compat/arm64")
	message(STATUS "nps5: arm64 host, x86 intrinsic shims from src/compat/arm64")
endif()

# Profile-guided optimization (clang and clang-cl). Use a separate build directory for each step:
# 1. KYTY_PGO_GENERATE=ON builds an instrumented emulator. Run it with KYTY_PGO_FILE=<x.profraw>:
#    it writes its counters every KYTY_PGO_DUMP_SECONDS (default 20) to that file (main.cpp), so a
#    run stopped with TerminateProcess keeps its last complete dump.
# 2. llvm-profdata merge -o <x.profdata> <dumps>, with the llvm-profdata next to the compiler.
# 3. KYTY_PGO_USE=<x.profdata> builds the optimized emulator. Use a new file name for a new
#    profile: a compiler cache (sccache) does not see the profile's contents.
# Steps 1 and 3 need the same compile flags: with /Z7 (debug info) clang-cl names and hashes some
# lambdas differently, and their profile data then does not match. Releases build without /Z7.
# The profile finds functions by name, and clang-cl names a function in an anonymous namespace after
# a hash of the compiled .cpp file's path as written on the command line (?A0x<hash>). A profile
# fully matches only a build from the same path, spelled the same way. So both steps configure from
# KYTY_PGO_SOURCE_DIR, a directory junction to the checkout (mklink /J C:\kyty-src19 <checkout>;
# cmake -S C:\kyty-src19): CMake and clang-cl keep the junction's path. The release workflow does the same.
# Only Kyty's own targets (declared below: common, emulator, tests, launcher) get the flags.
# Third-party code that a training run does not exercise (the SPIR-V optimizer, ...) keeps its
# normal optimization instead of being treated as cold. The flags are compile options, not
# CMAKE_CXX_FLAGS, so the codegen version (program cache key, src/codegen_version.cmake) stays.
option(KYTY_PGO_GENERATE "Instrumented build for profile-guided optimization (clang)" OFF)
set(KYTY_PGO_USE "" CACHE FILEPATH "llvm-profdata output to optimize with (clang; empty: none)")
if(KYTY_PGO_GENERATE OR KYTY_PGO_USE)
	if(NOT CLANG)
		message(FATAL_ERROR "KYTY_PGO_GENERATE/KYTY_PGO_USE need clang or clang-cl")
	endif()
	if(KYTY_PGO_GENERATE AND KYTY_PGO_USE)
		message(FATAL_ERROR "KYTY_PGO_GENERATE and KYTY_PGO_USE are separate builds")
	endif()
endif()
set(KYTY_PGO_SOURCE_DIR "C:/kyty-src19" CACHE PATH "Source path that PGO profiles are recorded and used from (clang-cl)")
if((KYTY_PGO_GENERATE OR KYTY_PGO_USE) AND KYTY_CLANG_CL AND NOT CMAKE_SOURCE_DIR STREQUAL KYTY_PGO_SOURCE_DIR)
	message(WARNING "PGO: configured from ${CMAKE_SOURCE_DIR}, not from KYTY_PGO_SOURCE_DIR "
	                "(${KYTY_PGO_SOURCE_DIR}): functions in anonymous namespaces get other names than in "
	                "the profile and lose it. Configure with -S ${KYTY_PGO_SOURCE_DIR}, a junction to this checkout.")
endif()
if(KYTY_PGO_GENERATE)
	add_compile_options(-fprofile-instr-generate)
	add_compile_definitions(KYTY_PGO_GENERATE=1)
	if(KYTY_CLANG_CL)
		# lld-link is called directly, so the profile runtime has to be named.
		cmake_path(GET CMAKE_CXX_COMPILER PARENT_PATH kyty_llvm_bin)
		file(GLOB kyty_profile_runtime "${kyty_llvm_bin}/../lib/clang/*/lib/windows/clang_rt.profile-x86_64.lib")
		if(NOT kyty_profile_runtime)
			message(FATAL_ERROR "KYTY_PGO_GENERATE: clang_rt.profile-x86_64.lib not found next to ${CMAKE_CXX_COMPILER}")
		endif()
		list(GET kyty_profile_runtime 0 kyty_profile_runtime)
		link_libraries("${kyty_profile_runtime}")
	else()
		add_link_options(-fprofile-instr-generate)
	endif()
	message(STATUS "PGO: instrumented build (run with KYTY_PGO_FILE=<file.profraw>)")
elseif(KYTY_PGO_USE)
	if(NOT EXISTS "${KYTY_PGO_USE}")
		message(FATAL_ERROR "KYTY_PGO_USE: ${KYTY_PGO_USE} does not exist")
	endif()
	# No warnings for sources without profile data (launcher, tests) or per function.
	add_compile_options("-fprofile-instr-use=${KYTY_PGO_USE}" -Wno-profile-instr-unprofiled -Wno-backend-plugin)
	message(STATUS "PGO: optimizing with ${KYTY_PGO_USE}")
endif()

add_subdirectory("${KYTY_SOURCE_DIR}/common" "${CMAKE_CURRENT_BINARY_DIR}/common")

file(GLOB kyty_emulator_src CONFIGURE_DEPENDS
	"${KYTY_SOURCE_DIR}/libs/*.cpp"
	"${KYTY_SOURCE_DIR}/libs/*.h"
	"${KYTY_SOURCE_DIR}/graphics/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/*.h"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/*.h"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/command_processor/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/command_processor/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/cache/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/cache/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/drawPrep/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/drawPrep/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/image/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/image/*.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/cfg/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/cfg/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/translate/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/translate/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/spirv/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/spirv/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/msl/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/msl/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/*.inc"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/*.h"
	"${KYTY_SOURCE_DIR}/graphics/presentation/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/presentation/*.h"
	"${KYTY_SOURCE_DIR}/graphics/presentation/window/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/presentation/window/*.h"
	"${KYTY_SOURCE_DIR}/kernel/*.cpp"
	"${KYTY_SOURCE_DIR}/kernel/*.h"
	"${KYTY_SOURCE_DIR}/loader/*.cpp"
	"${KYTY_SOURCE_DIR}/loader/*.h"
)

find_program(KYTY_GLSLANG_VALIDATOR NAMES glslangValidator glslang REQUIRED)
set(gpu_tiler_shader_dir "${KYTY_SOURCE_DIR}/graphics/host_gpu/shaders")
set(gpu_tiler_generated_dir "${PROJECT_BINARY_DIR}/gpu_tiler_shaders")
set(gpu_tiler_shader_names
	standard256
	standard4
	standard4_3d
	standard64
	standard64_3d
	prt
	prt_3d
	render_target
	depth
	promote_d16
	demote_d16
	color_transform
)
file(GLOB gpu_tiler_shader_includes CONFIGURE_DEPENDS "${gpu_tiler_shader_dir}/gpu_tiler_*.inc")
foreach(shader_name IN LISTS gpu_tiler_shader_names)
	set(shader_source "${gpu_tiler_shader_dir}/gpu_tiler_${shader_name}.comp")
	set(shader_spv "${gpu_tiler_generated_dir}/gpu_tiler_${shader_name}.spv")
	set(shader_header "${gpu_tiler_generated_dir}/gpu_tiler_${shader_name}_spv.h")
	string(TOUPPER "GPU_TILER_${shader_name}_SPV" shader_symbol)
	add_custom_command(
		OUTPUT "${shader_header}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
		COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
		        "-I${gpu_tiler_shader_dir}" -o "${shader_spv}" "${shader_source}"
		COMMAND ${CMAKE_COMMAND} -DINPUT=${shader_spv} -DOUTPUT=${shader_header}
		        -DSYMBOL=${shader_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
		DEPENDS "${shader_source}" ${gpu_tiler_shader_includes}
		VERBATIM
	)
	list(APPEND gpu_tiler_shader_headers "${shader_header}")
endforeach()
# Image variants of the 2D tile families (TileManager::DetileToImage / TileFromImage): the same
# sources with the linear side in a native image instead of a buffer.
set(gpu_tiler_image_family_names
	standard256
	standard4
	standard64
	prt
	render_target
	depth
)
foreach(shader_name IN LISTS gpu_tiler_image_family_names)
	foreach(direction IN ITEMS store load)
		string(TOUPPER "${direction}" direction_upper)
		set(shader_source "${gpu_tiler_shader_dir}/gpu_tiler_${shader_name}.comp")
		set(shader_spv "${gpu_tiler_generated_dir}/gpu_tiler_image_${direction}_${shader_name}.spv")
		set(shader_header
		    "${gpu_tiler_generated_dir}/gpu_tiler_image_${direction}_${shader_name}_spv.h")
		string(TOUPPER "GPU_TILER_IMAGE_${direction}_${shader_name}_SPV" shader_symbol)
		add_custom_command(
			OUTPUT "${shader_header}"
			COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
			COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
			        "-DTILER_IMAGE_${direction_upper}" "-I${gpu_tiler_shader_dir}"
			        -o "${shader_spv}" "${shader_source}"
			COMMAND ${CMAKE_COMMAND} -DINPUT=${shader_spv} -DOUTPUT=${shader_header}
			        -DSYMBOL=${shader_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
			DEPENDS "${shader_source}" ${gpu_tiler_shader_includes}
			VERBATIM
		)
		list(APPEND gpu_tiler_shader_headers "${shader_header}")
	endforeach()
endforeach()

set(fault_buffer_shader_source "${gpu_tiler_shader_dir}/fault_buffer_process.comp")
set(fault_buffer_shader_spv "${gpu_tiler_generated_dir}/fault_buffer_process.spv")
set(fault_buffer_shader_header "${gpu_tiler_generated_dir}/fault_buffer_process_spv.h")
add_custom_command(
	OUTPUT "${fault_buffer_shader_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -DCACHING_PAGEBITS=14 -DMAX_PAGE_FAULTS=1024
	        -o "${fault_buffer_shader_spv}" "${fault_buffer_shader_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${fault_buffer_shader_spv} -DOUTPUT=${fault_buffer_shader_header}
	        -DSYMBOL=FAULT_BUFFER_PROCESS_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${fault_buffer_shader_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${fault_buffer_shader_header}")
# KYTY_BDA_WRITES: the same compaction over the written-page bitmap, with room for 64Ki pages
# (1 GiB) per settle.
set(bda_write_pages_shader_spv "${gpu_tiler_generated_dir}/bda_write_pages_process.spv")
set(bda_write_pages_shader_header "${gpu_tiler_generated_dir}/bda_write_pages_process_spv.h")
add_custom_command(
	OUTPUT "${bda_write_pages_shader_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -DCACHING_PAGEBITS=14 -DMAX_PAGE_FAULTS=65536
	        -o "${bda_write_pages_shader_spv}" "${fault_buffer_shader_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${bda_write_pages_shader_spv}
	        -DOUTPUT=${bda_write_pages_shader_header}
	        -DSYMBOL=BDA_WRITE_PAGES_PROCESS_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${fault_buffer_shader_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${bda_write_pages_shader_header}")
# KYTY_NAN_SCRUB (NanScrubber): rewrites the float fields of image words that are not finite.
set(nan_scrub_shader_source "${gpu_tiler_shader_dir}/nan_scrub.comp")
set(nan_scrub_shader_spv "${gpu_tiler_generated_dir}/nan_scrub.spv")
set(nan_scrub_shader_header "${gpu_tiler_generated_dir}/nan_scrub_spv.h")
add_custom_command(
	OUTPUT "${nan_scrub_shader_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -o "${nan_scrub_shader_spv}" "${nan_scrub_shader_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${nan_scrub_shader_spv} -DOUTPUT=${nan_scrub_shader_header}
	        -DSYMBOL=NAN_SCRUB_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${nan_scrub_shader_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${nan_scrub_shader_header}")
list(APPEND kyty_emulator_src ${gpu_tiler_shader_headers})

set(gpu_blit_generated_dir "${PROJECT_BINARY_DIR}/gpu_blit_shaders")
function(add_gpu_blit_shader shader_name shader_file)
	set(shader_source "${gpu_tiler_shader_dir}/${shader_file}")
	set(shader_spv "${gpu_blit_generated_dir}/${shader_name}.spv")
	set(shader_header "${gpu_blit_generated_dir}/${shader_name}_spv.h")
	string(TOUPPER "${shader_name}_SPV" shader_symbol)
	add_custom_command(
		OUTPUT "${shader_header}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_blit_generated_dir}"
		COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os ${ARGN}
		        "-I${gpu_tiler_shader_dir}" -o "${shader_spv}" "${shader_source}"
		COMMAND ${CMAKE_COMMAND} -DINPUT=${shader_spv} -DOUTPUT=${shader_header}
		        -DSYMBOL=${shader_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
		DEPENDS "${shader_source}" "${gpu_tiler_shader_dir}/gpu_video_out_hdr10_to_sdr.inc"
		VERBATIM
	)
	set(gpu_blit_shader_headers ${gpu_blit_shader_headers} "${shader_header}" PARENT_SCOPE)
endfunction()
add_gpu_blit_shader(gpu_blit_fs_triangle gpu_blit_fs_triangle.vert)
add_gpu_blit_shader(gpu_blit_color_to_ms_depth gpu_blit_color_to_ms_depth.frag)
add_gpu_blit_shader(gpu_blit_depth_to_color32 gpu_blit_depth_to_color32.comp)
add_gpu_blit_shader(gpu_blit_color32_to_depth gpu_blit_color32_to_depth.frag)
add_gpu_blit_shader(gpu_blit_ms_depth_sample0 gpu_blit_ms_depth_sample0.frag)
add_gpu_blit_shader(gpu_blit_ms_stencil_sample0 gpu_blit_ms_stencil_sample0.frag)
add_gpu_blit_shader(gpu_video_out_overlay gpu_video_out_overlay.frag)
add_gpu_blit_shader(gpu_video_out_downscale gpu_video_out_downscale.frag)
add_gpu_blit_shader(gpu_fg_clamp gpu_fg_clamp.frag)
add_gpu_blit_shader(gpu_imgui_hdr gpu_video_out_overlay.frag -DIMGUI_HDR=1)
add_gpu_blit_shader(gpu_pssr_linear gpu_pssr_linear.comp)
# v149sharp KYTY_SHARPEN (renderer/sharpen.cpp): contrast-adaptive sharpen of the temporal upscale output.
add_gpu_blit_shader(gpu_cas_sharpen gpu_cas_sharpen.comp)
add_gpu_blit_shader(gpu_cas_sharpen_r11 gpu_cas_sharpen.comp -DCAS_R11G11B10)
# At SPIR-V 1.6 glslang declares a task shader's workgroup size with LocalSizeId, which needs maintenance4.
add_gpu_blit_shader(gpu_mesh_indirect gpu_mesh_indirect.task --target-env spirv1.5)
list(APPEND kyty_emulator_src ${gpu_blit_shader_headers})

set(gpu_dcc_generated_dir "${PROJECT_BINARY_DIR}/gpu_dcc_shaders")
set(gpu_dcc_shader_names validate clear occlusion occlusion_batch)
foreach(shader_name IN LISTS gpu_dcc_shader_names)
	set(shader_source "${gpu_tiler_shader_dir}/gpu_dcc_${shader_name}.comp")
	set(shader_spv "${gpu_dcc_generated_dir}/gpu_dcc_${shader_name}.spv")
	set(shader_header "${gpu_dcc_generated_dir}/gpu_dcc_${shader_name}_spv.h")
	string(TOUPPER "GPU_DCC_${shader_name}_SPV" shader_symbol)
	add_custom_command(
		OUTPUT "${shader_header}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_dcc_generated_dir}"
		COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
		        -o "${shader_spv}" "${shader_source}"
		COMMAND ${CMAKE_COMMAND} -DINPUT=${shader_spv} -DOUTPUT=${shader_header}
		        -DSYMBOL=${shader_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
		DEPENDS "${shader_source}"
		VERBATIM
	)
	list(APPEND kyty_emulator_src "${shader_header}")
endforeach()

# Native indirect mesh draws (renderer/meshIndirect.h): guest argument record -> mesh dispatches.
set(gpu_mesh_generated_dir "${PROJECT_BINARY_DIR}/gpu_mesh_shaders")
set(gpu_mesh_indirect_source "${gpu_tiler_shader_dir}/gpu_mesh_indirect.comp")
set(gpu_mesh_indirect_spv "${gpu_mesh_generated_dir}/gpu_mesh_indirect.spv")
set(gpu_mesh_indirect_header "${gpu_mesh_generated_dir}/gpu_mesh_indirect_spv.h")
add_custom_command(
	OUTPUT "${gpu_mesh_indirect_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_mesh_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -o "${gpu_mesh_indirect_spv}" "${gpu_mesh_indirect_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${gpu_mesh_indirect_spv} -DOUTPUT=${gpu_mesh_indirect_header}
	        -DSYMBOL=GPU_MESH_INDIRECT_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${gpu_mesh_indirect_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${gpu_mesh_indirect_header}")
# KYTY_INDIRECT_GUARD (renderer/dispatchGuard.h): sanitises GPU-produced DispatchIndirect counts.
set(gpu_dispatch_guard_source "${gpu_tiler_shader_dir}/gpu_dispatch_guard.comp")
set(gpu_dispatch_guard_spv "${gpu_mesh_generated_dir}/gpu_dispatch_guard.spv")
set(gpu_dispatch_guard_header "${gpu_mesh_generated_dir}/gpu_dispatch_guard_spv.h")
add_custom_command(
	OUTPUT "${gpu_dispatch_guard_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_mesh_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -o "${gpu_dispatch_guard_spv}" "${gpu_dispatch_guard_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${gpu_dispatch_guard_spv} -DOUTPUT=${gpu_dispatch_guard_header}
	        -DSYMBOL=GPU_DISPATCH_GUARD_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${gpu_dispatch_guard_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${gpu_dispatch_guard_header}")

# Call splitting (shader/recompiler/CallSplit.h, renderer/callSplitDispatch.cpp): the bin pass.
set(gpu_call_bin_source "${gpu_tiler_shader_dir}/gpu_call_bin.comp")
set(gpu_call_bin_spv "${gpu_mesh_generated_dir}/gpu_call_bin.spv")
set(gpu_call_bin_header "${gpu_mesh_generated_dir}/gpu_call_bin_spv.h")
add_custom_command(
	OUTPUT "${gpu_call_bin_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_mesh_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -o "${gpu_call_bin_spv}" "${gpu_call_bin_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${gpu_call_bin_spv} -DOUTPUT=${gpu_call_bin_header}
	        -DSYMBOL=GPU_CALL_BIN_SPV -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${gpu_call_bin_source}"
	VERBATIM
)
list(APPEND kyty_emulator_src "${gpu_call_bin_header}")
# Native ray tracing (KYTY_RT_HW, renderer/nativeRayTracing.h): the guest BVH walks that build the
# host acceleration structures.
foreach(rt_walk IN ITEMS rt_tlas_walk rt_blas_walk)
	set(rt_walk_source "${gpu_tiler_shader_dir}/${rt_walk}.comp")
	set(rt_walk_spv "${gpu_tiler_generated_dir}/${rt_walk}.spv")
	set(rt_walk_header "${gpu_tiler_generated_dir}/${rt_walk}_spv.h")
	string(TOUPPER "${rt_walk}_SPV" rt_walk_symbol)
	add_custom_command(
		OUTPUT "${rt_walk_header}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_tiler_generated_dir}"
		COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os -DCACHING_PAGEBITS=14
		        "-I${gpu_tiler_shader_dir}" -o "${rt_walk_spv}" "${rt_walk_source}"
		COMMAND ${CMAKE_COMMAND} -DINPUT=${rt_walk_spv} -DOUTPUT=${rt_walk_header}
		        -DSYMBOL=${rt_walk_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
		DEPENDS "${rt_walk_source}" "${gpu_tiler_shader_dir}/rt_common.inc"
		VERBATIM
	)
	list(APPEND kyty_emulator_src "${rt_walk_header}")
endforeach()

# Persistent program cache (KYTY_PROGRAM_CACHE, pipeline/programDiskCache.h): the codegen version
# (recompiler/CodegenFingerprint.h) hashes these files, the code that determines what translating
# a program produces. src/codegen_version.cmake fails the build when one of them includes a
# project header outside this set (unless the script exempts it).
file(GLOB_RECURSE kyty_codegen_sources CONFIGURE_DEPENDS
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.inc"
)
list(APPEND kyty_codegen_sources
	"${KYTY_SOURCE_DIR}/graphics/shader/shader.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderBindings.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderCompiler.h"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderStaticKey.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_defs.h"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.h"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/viewportTransform.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/programDiskCache.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/programDiskCache.cpp"
)
list(SORT kyty_codegen_sources)
string(REPLACE ";" "\n" kyty_codegen_source_lines "${kyty_codegen_sources}")
file(CONFIGURE OUTPUT "${PROJECT_BINARY_DIR}/kytyCodegenSources.txt"
	CONTENT "${kyty_codegen_source_lines}\n")
set(kyty_codegen_header "${PROJECT_BINARY_DIR}/kytyCodegenVersion.h")
add_custom_command(
	OUTPUT "${kyty_codegen_header}"
	COMMAND ${CMAKE_COMMAND}
	        "-DSOURCE_ROOT=${KYTY_SOURCE_DIR}"
	        "-DFILE_LIST=${PROJECT_BINARY_DIR}/kytyCodegenSources.txt"
	        "-DOUTPUT_FILE=${kyty_codegen_header}"
	        "-DCOMPILER=${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION} ${CMAKE_BUILD_TYPE} ${CMAKE_CXX_FLAGS} ${CMAKE_CXX_FLAGS_RELEASE}"
	        -P "${KYTY_SOURCE_DIR}/codegen_version.cmake"
	DEPENDS ${kyty_codegen_sources} "${PROJECT_BINARY_DIR}/kytyCodegenSources.txt"
	        "${KYTY_SOURCE_DIR}/codegen_version.cmake"
	COMMENT "Generate kytyCodegenVersion.h"
	VERBATIM
)
list(APPEND kyty_emulator_src "${kyty_codegen_header}")

list(APPEND kyty_emulator_src
	"${KYTY_SOURCE_DIR}/emulator.h"
	"${KYTY_SOURCE_DIR}/emulator.cpp"
	# Psr BVH walkers and snapshots for KYTY_RT_DUMP_BVH; the rest of host_gpu/rt is test-only.
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/psrBvh.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/psrBvh.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/bvhDump.h"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/bvhDump.cpp"
)
list(REMOVE_DUPLICATES kyty_emulator_src)

if (KYTY_CLANG_CL)
	set_source_files_properties(${kyty_emulator_src} PROPERTIES COMPILE_FLAGS "-Wno-pragma-pack -Wno-deprecated-declarations -D_TIMESPEC_DEFINED")
endif()

# KYTY_AFTERMATH=1 GPU crash dumps (graphics/host_gpu/aftermath.h): only with an extracted NVIDIA Nsight
# Aftermath SDK (not part of this repository). Its headers build aftermath.cpp; the library is loaded at run
# time from the emulator's folder.
set(KYTY_AFTERMATH_SDK "" CACHE PATH "Extracted NVIDIA Nsight Aftermath SDK (optional, Windows)")
if (WIN32 AND KYTY_AFTERMATH_SDK AND EXISTS "${KYTY_AFTERMATH_SDK}/include/GFSDK_Aftermath_GpuCrashDump.h")
	set_source_files_properties("${KYTY_SOURCE_DIR}/graphics/host_gpu/aftermath.cpp" PROPERTIES
		INCLUDE_DIRECTORIES "${KYTY_AFTERMATH_SDK}/include"
		COMPILE_DEFINITIONS KYTY_HAVE_AFTERMATH=1)
	message(STATUS "Nsight Aftermath: GPU crash dumps available (KYTY_AFTERMATH=1), SDK ${KYTY_AFTERMATH_SDK}")
endif()

set(kyty_emulator_link_libraries common Vulkan::Headers spirv-tools-opt spirv-tools SDL3::SDL3-static imgui xxhash FFmpeg::ffmpeg fmt::fmt nlohmann_json::nlohmann_json LibAtrac9 kyty_git_version Zydis::Zydis xbyak::xbyak opus libzstd_static OpenXR::openxr_loader)

# Linux system libraries.
if(LINUX)
	find_package(Threads REQUIRED)
	list(APPEND kyty_emulator_link_libraries m ${CMAKE_DL_LIBS} Threads::Threads)
endif()

set(inc_headers
	${KYTY_SOURCE_DIR}
	${KYTY_THIRD_PARTY_DIR}/VulkanMemoryAllocator/include
	${KYTY_THIRD_PARTY_DIR}/SPIRV-Tools/include
	${KYTY_THIRD_PARTY_DIR}/SPIRV-Headers/include
	${KYTY_THIRD_PARTY_DIR}/fmt/include
	${KYTY_THIRD_PARTY_DIR}/xxHash
	${KYTY_THIRD_PARTY_DIR}/cpuinfo/include
	${KYTY_THIRD_PARTY_DIR}/renderdoc
	${KYTY_THIRD_PARTY_DIR}/stb
)

if (KYTY_CLANG_CL)
	list(APPEND kyty_emulator_link_libraries winpthread)
	list(APPEND inc_headers
		${KYTY_THIRD_PARTY_DIR}/winpthread/include
	)
endif()

list(APPEND check_headers
	${KYTY_SOURCE_DIR}
)

function(add_kyty_full_emulator_test target source)
	add_executable(${target} EXCLUDE_FROM_ALL ${source} ${kyty_emulator_src})
	target_link_libraries(${target} ${kyty_emulator_link_libraries})
	target_include_directories(${target} PRIVATE ${inc_headers})
	if (WIN32)
		target_link_libraries(${target} iphlpapi dxgi)
	endif()
	if (KYTY_CLANG_CL)
		target_link_libraries(${target} onecore)
		add_custom_command(TARGET ${target} POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${KYTY_THIRD_PARTY_DIR}/winpthread/bin/libwinpthread-1.dll" $<TARGET_FILE_DIR:${target}>/libwinpthread-1.dll)
	endif()
	# The macOS x86_64 guest address space needs its .zerofill segments anchored
	# by linker flags, or the kernel kills the binary on load (posix_spawn EIO).
	configure_macos_guest_address_space(${target})
endfunction()

function(configure_macos_guest_address_space target)
	if(APPLE AND (CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64" OR
			(NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")))
		target_sources(${target} PRIVATE "${KYTY_SOURCE_DIR}/kernel/macosGuestAddressSpace.cpp")
		target_compile_definitions(${target} PRIVATE KYTY_LINKED_GUEST_ADDRESS_SPACE=1)
		target_link_options(${target} PRIVATE
			-Wl,-ld_classic,-no_pie,-no_fixup_chains,-no_huge,-pagezero_size,0x40000,-segaddr,SYSTEM_MANAGED,0x40000,-segaddr,SYSTEM_RESERVED,0x7ffffc000,-segaddr,USER_AREA,0x7000000000,-image_base,0x700000000000)
	endif()
endfunction()

add_kyty_full_emulator_test(shader_cfg_tests "${KYTY_TESTS_DIR}/shaderCfgTests.cpp")
# Offline batch translation of shaders extracted from game files (Senaxx 5250bc5d4); a tool, not a
# test: EXCLUDE_FROM_ALL, no add_test, built only on request.
add_kyty_full_emulator_test(shader_batch_tool "${KYTY_TESTS_DIR}/ShaderBatchTool.cpp")
add_kyty_full_emulator_test(null_texture_desc_tests "${KYTY_TESTS_DIR}/NullTextureDescTests.cpp")
add_kyty_full_emulator_test(guest_barrier_scope_tests "${KYTY_TESTS_DIR}/GuestBarrierScopeTests.cpp")
add_kyty_full_emulator_test(sparse_residency_stress_tests "${KYTY_TESTS_DIR}/SparseResidencyStressTests.cpp")
# KYTY_GPU_HAZARD: the dispatch hazard tracker and chain rules (hazardTracker.h, header only).
add_executable(gpu_hazard_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GpuHazardTests.cpp")
target_link_libraries(gpu_hazard_tests Vulkan::Headers)
target_include_directories(gpu_hazard_tests PRIVATE ${inc_headers})

# Times the driver's compile of SPIR-V modules (KYTY_DUMP_SPIRV_MIN_WORDS dumps), offline; a tool, not a test.
add_executable(pipeline_build_timer EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineBuildTimer.cpp")
target_link_libraries(pipeline_build_timer Vulkan::Headers)
# The driver's statistics (registers, binary size, spill) of SPIR-V modules, offline; a tool, not a test.
add_executable(pipeline_stats_tool EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineStatsTool.cpp")
target_link_libraries(pipeline_stats_tool Vulkan::Headers)

add_executable(scalar_provenance_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ScalarProvenanceTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ReadLaneElimination.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
)
target_link_libraries(scalar_provenance_tests common fmt::fmt xbyak::xbyak)
target_include_directories(scalar_provenance_tests PRIVATE ${inc_headers})

# nps5 kprogress: window-title compile progress formatting and throttle (header only), no GPU.
add_executable(compile_progress_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CompileProgressTests.cpp")
target_include_directories(compile_progress_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 cpusurvey/cplreview: KYTY_CP_LEAD_MAX_MS bookkeeping (cpLeadBound.h, header only), no GPU.
# keelcap (Keel workstream B): capture format / recorder / replayer / render-trace digest, plus the keelreplay tool.
# Standalone sources: no Vulkan, no emulator objects. The round-trip test and the tool are arm64 macOS only.
set(KEEL_CAP_TEST_SRC "${KYTY_SOURCE_DIR}/keel/cap/capRecorder.cpp")
add_executable(keel_cap_format_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/CapFormatTests.cpp" ${KEEL_CAP_TEST_SRC})
target_include_directories(keel_cap_format_tests PRIVATE "${KYTY_SOURCE_DIR}")
target_link_libraries(keel_cap_format_tests libzstd_static)
add_executable(keel_trace_digest_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/TraceDigestTests.cpp"
	"${KYTY_SOURCE_DIR}/keel/trace/traceRenderer.cpp")
target_include_directories(keel_trace_digest_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
if(APPLE AND CMAKE_SYSTEM_PROCESSOR MATCHES "arm64|aarch64")
	set(KEEL_CAP_FULL_SRC ${KEEL_CAP_TEST_SRC} "${KYTY_SOURCE_DIR}/keel/cap/capApi.cpp" "${KYTY_SOURCE_DIR}/keel/cap/capReplay.cpp")
	add_executable(keel_cap_roundtrip_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/CapRoundTripTests.cpp" ${KEEL_CAP_FULL_SRC})
	target_include_directories(keel_cap_roundtrip_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_TESTS_DIR}/keel")
	target_link_libraries(keel_cap_roundtrip_tests libzstd_static)
	add_executable(keel_cap_async_io_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/CapAsyncIoTests.cpp" ${KEEL_CAP_TEST_SRC})
	target_include_directories(keel_cap_async_io_tests PRIVATE "${KYTY_SOURCE_DIR}")
	target_link_libraries(keel_cap_async_io_tests libzstd_static)
	add_executable(keelreplay EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/tools/keel/keelreplay.cpp" ${KEEL_CAP_FULL_SRC})
	target_include_directories(keelreplay PRIVATE "${KYTY_SOURCE_DIR}")
	target_link_libraries(keelreplay libzstd_static ${CMAKE_DL_LIBS})
endif()
add_executable(cp_lead_bound_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CpLeadBoundTests.cpp")
target_include_directories(cp_lead_bound_tests PRIVATE "${KYTY_SOURCE_DIR}")

# Keel diagnostics module (src/keel: config registry, exit reasons, live switches, watchdog, flight recorder, thread roles).
# Standalone, POSIX + the standard library; tests need no GPU and no game data.
if(APPLE)
	add_library(keel_diag STATIC EXCLUDE_FROM_ALL
		"${KYTY_SOURCE_DIR}/keel/diag/cfg.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/diag.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/live.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/watchdog.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/flightrec.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/threads.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/runtime.cpp"
		"${KYTY_SOURCE_DIR}/keel/diag/stall.cpp")
	target_link_libraries(keel_diag PUBLIC "-framework CoreAudio" "-framework CoreFoundation")
	target_include_directories(keel_diag PUBLIC "${KYTY_SOURCE_DIR}/keel/include" PRIVATE "${KYTY_SOURCE_DIR}/keel/diag")
	target_compile_options(keel_diag PRIVATE -fexceptions) # watchdog.cpp uses try/catch; the project default is -fno-exceptions
	foreach(keel_test KeelCfgTests KeelThreadsTests KeelDiagTests KeelStallTests)
		string(TOLOWER "${keel_test}" keel_target)
		add_executable(${keel_target} EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/${keel_test}.cpp")
		target_include_directories(${keel_target} PRIVATE "${KYTY_SOURCE_DIR}")
		target_link_libraries(${keel_target} keel_diag)
	endforeach()
endif()

# keel_gmem (workstream E): guest memory for the GPU (range table, watch folding, CPU access, shadow). Standalone,
# the tests need no GPU library and no game data (KeelGmemArenaTests.mm also drives a Metal fill when a device exists).
# tests/keel/build_gmem_tests.sh builds and runs the same sources without cmake.
if(APPLE)
	add_library(keel_gmem STATIC EXCLUDE_FROM_ALL "${KYTY_SOURCE_DIR}/keel/gmem/gmem.cpp")
	target_include_directories(keel_gmem PUBLIC "${KYTY_SOURCE_DIR}/keel/include" PRIVATE "${KYTY_SOURCE_DIR}/keel/gmem")
	foreach(gmem_test KeelGmemRangesTests KeelGmemWatchTests KeelGmemShadowTests)
		string(TOLOWER "${gmem_test}" gmem_target)
		add_executable(${gmem_target} EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/${gmem_test}.cpp")
		target_include_directories(${gmem_target} PRIVATE "${KYTY_SOURCE_DIR}/keel/gmem" "${KYTY_TESTS_DIR}/keel")
		target_link_libraries(${gmem_target} keel_gmem)
	endforeach()
	add_executable(keelgmemarenatests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelGmemArenaTests.mm")
	target_include_directories(keelgmemarenatests PRIVATE "${KYTY_TESTS_DIR}/keel")
	target_compile_options(keelgmemarenatests PRIVATE -fobjc-arc)
	target_link_libraries(keelgmemarenatests keel_gmem "-framework Metal" "-framework Foundation")
endif()

# keel_agc (workstream D): differential test of src/keel/agc against Kyty's libs/agc.cpp. Kyty's object is linked with
# stubs (tests/keel/KeelAgcStubs.cpp) for the process services its other functions use, hence dynamic_lookup.
# tests/keel/build_agc_tests.sh builds and runs the same sources without cmake (this is the path run on b1).
if(APPLE)
	file(GLOB keel_agc_test_src "${KYTY_SOURCE_DIR}/keel/agc/*.cpp")
	add_executable(keel_agc_diff_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelAgcDiffTests.cpp"
		"${KYTY_TESTS_DIR}/keel/KeelAgcStubs.cpp" ${keel_agc_test_src}
		"${KYTY_SOURCE_DIR}/libs/agc.cpp" "${KYTY_SOURCE_DIR}/common/guestAddress.cpp")
	target_include_directories(keel_agc_diff_tests PRIVATE ${inc_headers})
	# libs/agc.cpp includes vulkan/vulkan_core.h and tracy/Tracy.hpp (via common/profiler.h): take both from their targets.
	target_link_libraries(keel_agc_diff_tests fmt::fmt Vulkan::Headers TracyClient)
	target_link_options(keel_agc_diff_tests PRIVATE -Wl,-undefined,dynamic_lookup)
	add_test(NAME keel_agc_diff COMMAND $<TARGET_FILE:keel_agc_diff_tests>) # needs the target built first (ninja keel_agc_diff_tests)
endif()

# keel_cp (workstream cp): our own command processor. keel_cp = the pure parts (src/keel/cp/*.cpp, threads.mm) as a static
# library that links into keel_gpu; shadow_kyty.cpp and ports_kyty.cpp are the only files that include Kyty CP / VideoOut headers
# and are compiled straight into keel_gpu. Tests build standalone (tests/keel/cp/build_cp_tests.sh, no cmake) or as the
# targets below. Tests do not link keel_gpu.
if(APPLE)
	file(GLOB keel_cp_src CONFIGURE_DEPENDS "${KYTY_SOURCE_DIR}/keel/cp/*.cpp")
	list(FILTER keel_cp_src EXCLUDE REGEX "/(shadow_kyty|ports_kyty)\\.cpp$")
	list(APPEND keel_cp_src "${KYTY_SOURCE_DIR}/keel/cp/threads.mm" "${KYTY_SOURCE_DIR}/keel/trace/traceRenderer.cpp") # rig.cpp wraps the renderer with the trace digest
	add_library(keel_cp STATIC EXCLUDE_FROM_ALL ${keel_cp_src})
	target_include_directories(keel_cp PUBLIC "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" PRIVATE ${inc_headers})
	target_link_libraries(keel_cp PUBLIC keel_diag "-framework Foundation")
	# The copy linked into keel_gpu: stats regions route through CpGaps::Scope so the "CpGaps 10s:" and limiter lines keep their text.
	add_library(keel_cp_gpu STATIC EXCLUDE_FROM_ALL ${keel_cp_src})
	target_compile_definitions(keel_cp_gpu PRIVATE KEEL_CP_CPGAPS=1)
	target_include_directories(keel_cp_gpu PUBLIC "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" PRIVATE ${inc_headers})
	target_link_libraries(keel_cp_gpu PUBLIC keel_diag "-framework Foundation")
	file(GLOB keel_cp_gen_src CONFIGURE_DEPENDS "${KYTY_TESTS_DIR}/keel/cp/gen/*.cpp")
	add_library(keel_cp_gen STATIC EXCLUDE_FROM_ALL ${keel_cp_gen_src})
	target_include_directories(keel_cp_gen PUBLIC "${KYTY_TESTS_DIR}/keel/cp/gen" "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" PRIVATE ${inc_headers})
	foreach(keel_cp_test cp_decode_test cp_front_test cp_front_diff_test cp_labels_test cp_waits_test cp_flip_test cp_back_test cp_back_core_test cp_rig_test cp_sched_test cp_gen_test cp_config_test cp_glue_test cp_bench)
		add_executable(${keel_cp_test} EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/cp/${keel_cp_test}.cpp")
		target_include_directories(${keel_cp_test} PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" ${inc_headers})
		target_link_libraries(${keel_cp_test} keel_cp keel_cp_gen)
	endforeach()
	add_executable(cpdiff EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/tools/keel/cpdiff.cpp")
	target_include_directories(cpdiff PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
	target_link_libraries(cpdiff keel_cp)
endif()

# KYTY_LIMITER: per-frame limiter verdict, median, GPU-interval clipping, event packing (renderer/limiterLogic.h, header only), no GPU.
add_executable(limiter_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LimiterTests.cpp")
target_include_directories(limiter_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_FRAME_TIMES_LOG: rows written by a writer thread, never by the thread that presents; the present/flip stall sequence
# with a stalled sink and its negative control (common/frameTimesLog.h, header only), no GPU.
add_executable(frame_times_log_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FrameTimesLogTests.cpp")
target_include_directories(frame_times_log_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_MOVIE_LEAN: movie state word, gate, keep/drop decisions and pass tally on synthetic command streams
# (renderer/movieLean.h, header only), no GPU.
add_executable(movie_lean_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MovieLeanTests.cpp")
target_include_directories(movie_lean_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_CERT_SETTLE: steady-state settle of certificate-refused reads on a synthetic buffer-ownership model
# (renderer/drawPrep/certSettle.h + cache/settleBufferBytes.h, header only), no GPU.
add_executable(cert_settle_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CertSettleTests.cpp")
target_include_directories(cert_settle_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_STREAM_COPY_AUDIT: unmap ring, byte compare, race classification and a deferred-copy model
# (renderer/cache/streamCopyAudit.h, header-only part), no GPU.
add_executable(stream_copy_audit_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/StreamCopyAuditTests.cpp")
target_include_directories(stream_copy_audit_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_DMA_PREFAULT_EXTENT_KB: switch, mapped-extent rule, memo and a first-touch model of a deep-indexed table
# (renderer/cache/dmaPrefaultExtent.h, header only), no GPU.
add_executable(dma_prefault_extent_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DmaPrefaultExtentTests.cpp")
target_include_directories(dma_prefault_extent_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 lazyset P0: GPU wait naming (gpuwait.bda category, Limiter bucket, GpuWaitSites ledger and line;
# renderer/drawPrep/gpuWaitSites.h + cpGaps.h mapping, header only), no GPU.
add_executable(gpu_wait_sites_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GpuWaitSitesTests.cpp")
target_include_directories(gpu_wait_sites_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 lazyset: KYTY_BDA_LAZY_SETTLE decisions and ordering on a synthetic GPU / guest model
# (renderer/cache/bdaLazySettle.h, header only), no GPU.
add_executable(bda_lazy_settle_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BdaLazySettleTests.cpp")
target_include_directories(bda_lazy_settle_tests PRIVATE "${KYTY_SOURCE_DIR}")

# perfmode: scenery keys + scene-gated draw skip (renderer/sceneSkip.h, header only core), no GPU.
add_executable(scene_skip_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/SceneSkipTests.cpp")
target_include_directories(scene_skip_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 foliage still (opt-in frozen wind; renderer/foliageLever.h core + the
# static-key words in shaderStaticKey.cpp), no GPU.
add_executable(foliage_lever_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FoliageLeverTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/foliageLever.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderStaticKey.cpp")
target_include_directories(foliage_lever_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 wind detail (renderer/windSteps.h: the step-count load of a synthetic program), decoder only, no GPU.
add_executable(wind_steps_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/WindStepsTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ExportOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ImageOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp"
)
target_link_libraries(wind_steps_tests common fmt::fmt)
target_include_directories(wind_steps_tests PRIVATE ${inc_headers})

# Cheat keys (opt-in) (renderer/cheatKeys.h, header only core), no GPU.
add_executable(cheat_keys_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CheatKeysTests.cpp")
target_include_directories(cheat_keys_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 playtest: the live physics mode key 9 (renderer/physLiveKey.h, header only), no GPU.
add_executable(phys_live_key_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PhysLiveKeyTests.cpp")
target_include_directories(phys_live_key_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 playtest: the live patch key Shift+6 (renderer/patchLiveKey.h, header only), no GPU.
add_executable(patch_live_key_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PatchLiveKeyTests.cpp")
target_include_directories(patch_live_key_tests PRIVATE "${KYTY_SOURCE_DIR}")
# KYTY_FLIGHTREC EvDraw a2 word with the draw's index count (renderer/flightRecDrawPack.h, header only), no GPU.
add_executable(flightrec_draw_pack_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FlightRecDrawPackTests.cpp")
target_include_directories(flightrec_draw_pack_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryrtfault KYTY_DEVLOST_RING: the last draws/dispatches printed on a device loss (renderer/devlostRing.h, header only), no GPU.
add_executable(devlost_ring_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DevlostRingTests.cpp")
target_include_directories(devlost_ring_tests PRIVATE "${KYTY_SOURCE_DIR}")
find_package(Threads REQUIRED)
target_link_libraries(devlost_ring_tests PRIVATE Threads::Threads)
# nps5 ryrtfault2 KYTY_COPY_GUARD: transfer-region bounds rules (renderer/copyGuardLogic.h, header only), no GPU.
add_executable(copy_guard_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CopyGuardTests.cpp")
target_include_directories(copy_guard_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 texov KYTY_TEXCACHE_OVERLAP_RESOLVE: equal-address overlap of two declared level counts = separate guest layouts
# (renderer/cache/overlapResolve.h, header only), no GPU.
add_executable(overlap_resolve_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OverlapResolveTests.cpp")
target_include_directories(overlap_resolve_tests PRIVATE "${KYTY_SOURCE_DIR}")

# manalive: KYTY_HELPER_PREWARM colour32 -> depth blit pipelines (renderer/image/blitPrewarmPlan.h, header only), no GPU.
add_executable(blit_prewarm_plan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BlitPrewarmPlanTests.cpp")
target_include_directories(blit_prewarm_plan_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_RT_HW prewarm plan: switch, vk_meta copy chunk coverage (renderer/rtPrewarmPlan.h, header only), no GPU.
add_executable(rt_prewarm_plan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/RtPrewarmPlanTests.cpp")
target_include_directories(rt_prewarm_plan_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_RT_HW host decisions: user data pointer, header hint, prefault ranges, TLAS capacity,
# once-per-frame reuse, BLAS table layout (renderer/rtHostPlan.h, header only), no GPU.
add_executable(rt_host_plan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/RtHostPlanTests.cpp")
target_include_directories(rt_host_plan_tests PRIVATE "${KYTY_SOURCE_DIR}")

# indirectfix: SET_BASE persistence + skip-not-exit verdicts (command_processor/indirectBase.h, header only), no GPU.
add_executable(indirect_base_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/IndirectBaseTests.cpp")
target_include_directories(indirect_base_tests PRIVATE "${KYTY_SOURCE_DIR}")

# ryindirect: KYTY_INDIRECT_GPU_ARGS decisions, overlap hazard chain, writer log (renderer/indirectGpuArgs.h,
# header only), no GPU.
add_executable(indirect_gpu_args_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/IndirectGpuArgsTests.cpp")
target_link_libraries(indirect_gpu_args_tests Vulkan::Headers)
target_include_directories(indirect_gpu_args_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})

# nps5 rylight: KYTY_CS_PREFILL list parser and scratch substitution model, the alias-supersede and
# stale-HTILE-key decisions with the scene-colour alias-pair model (renderer/metaReadState.h,
# header only), no GPU.
add_executable(cs_prefill_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CsPrefillTests.cpp")
target_link_libraries(cs_prefill_tests Vulkan::Headers)
target_include_directories(cs_prefill_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})

# nps5 rylight5: KYTY_HTILE_SLICE_CLEAR decisions (renderer/cache/htileSliceClear.h, header only:
# the per-layer HTILE clear of TextureCache::ClearMetaRange and a shadow-array model), no GPU.
add_executable(htile_slice_clear_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HtileSliceClearTests.cpp")
target_include_directories(htile_slice_clear_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})

# nps5 layerclr: KYTY_CMASK_FILL_CLEAR decisions (renderer/cache/cmaskFillClear.h, header only: the
# aliased CMASK slice cleared from the recorded fills, the take rule, a frame model with mutants), no GPU.
add_executable(cmask_fill_clear_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CmaskFillClearTests.cpp")
target_include_directories(cmask_fill_clear_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})

# onereg: KYTY_PREDICATION_NO_DRAIN decision (command_processor/predicationDrain.h, header only), no GPU.
add_executable(predication_drain_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PredicationDrainTests.cpp")
target_include_directories(predication_drain_tests PRIVATE "${KYTY_SOURCE_DIR}")

# sarosbundle: CPU HLE of the shader-bundle compaction kernel (command_processor/bundleCompact.h), no GPU.
add_executable(bundle_compact_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BundleCompactTests.cpp")
target_include_directories(bundle_compact_tests PRIVATE "${KYTY_SOURCE_DIR}")

# naniteshade: KYTY_SAROS_NANITE_SHADE_STATS counters (header only), no GPU.
add_executable(nanite_shade_stats_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/NaniteShadeStatsTests.cpp")
target_include_directories(nanite_shade_stats_tests PRIVATE "${KYTY_SOURCE_DIR}")

# c2acct: KYTY_CP_OP_STATS "MeshIndirect 10s" counter line (header only), no GPU.
add_executable(mesh_indirect_stats_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MeshIndirectStatsTests.cpp")
target_include_directories(mesh_indirect_stats_tests PRIVATE "${KYTY_SOURCE_DIR}")

# c2acct: KYTY_NATIVE_INDIRECT_MESH values vs CodegenOptions::mesh_indirect_params (codegen fingerprint), no GPU.
add_executable(mesh_indirect_env_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MeshIndirectEnvTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp")
target_link_libraries(mesh_indirect_env_tests common fmt::fmt)
target_include_directories(mesh_indirect_env_tests PRIVATE "${KYTY_SOURCE_DIR}")

# mfxlayer: FSR 3.1 constant-block detector of the UE upscaler-slot MetalFX adapter (header only), no GPU.
add_executable(metalfx_ue_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MetalFxUeTests.cpp")
target_include_directories(metalfx_ue_tests PRIVATE "${KYTY_SOURCE_DIR}")

# MetalFX frame generation: environment parsing, pacing and projection detection (header only), no GPU.
add_executable(metalfx_logic_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MetalFxLogicTests.cpp")
target_include_directories(metalfx_logic_tests PRIVATE "${KYTY_SOURCE_DIR}")

# v149sharp: KYTY_SHARPEN parsing, eligibility and the CAS kernel's CPU reference (renderer/sharpenLogic.h, header only), no GPU.
add_executable(sharpen_logic_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/SharpenLogicTests.cpp")
target_include_directories(sharpen_logic_tests PRIVATE "${KYTY_SOURCE_DIR}")

# macOS menu bar: switch, saved-choice rules and environment precedence (header only), no window.
add_executable(macos_menu_config_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MacosMenuConfigTests.cpp")
target_include_directories(macos_menu_config_tests PRIVATE "${KYTY_SOURCE_DIR}")
# Time left of shader builds, the box gate and where the progress shows (progressEta.h, header only), no GPU.
add_executable(progress_eta_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ProgressEtaTests.cpp")
target_include_directories(progress_eta_tests PRIVATE "${KYTY_SOURCE_DIR}")
# The window's title: version, name, frame rate (window/windowTitle.h, header only), no window.
add_executable(window_title_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/WindowTitleTests.cpp")
target_include_directories(window_title_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryvel: KYTY_DRAW_VERIFY_VSB_TRIGGER / _DEREF parsing, window selection and arming (vsbDeref.h, header only), no GPU.
add_executable(vsb_deref_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/VsbDerefTests.cpp")
target_include_directories(vsb_deref_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 rylevels: KYTY_KILL_EXITS_VERIFY limits, budget, texel compare and report (killExitVerify.h, header only), no GPU.
add_executable(kill_exit_verify_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/KillExitVerifyTests.cpp")
target_include_directories(kill_exit_verify_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 ryflick3: KYTY_STENCIL_WRITE_PARTIAL decisions (graphics/host_gpu/renderer/cache/stencilWritePartial.h, header only), no GPU.
add_executable(stencil_write_partial_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/StencilWritePartialTests.cpp")
target_include_directories(stencil_write_partial_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 rynan: KYTY_NAN_SCAN v2 census + row / slice spread (graphics/host_gpu/renderer/cache/nanScan.h, header only), no GPU.
add_executable(nan_scan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/NanScanTests.cpp")
target_include_directories(nan_scan_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 rynan: KYTY_BACK_ADDRESS_BASES address choice (graphics/host_gpu/renderer/cache/addressBases.h, header only), no GPU.
add_executable(address_bases_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AddressBasesTests.cpp")
target_include_directories(address_bases_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryvx3: KYTY_FAULT_ATTRIB reader attribution of first-touch faults (graphics/host_gpu/renderer/cache/faultAttrib.h, header only), no GPU.
add_executable(fault_attrib_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FaultAttribTests.cpp")
target_include_directories(fault_attrib_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryvx3: KYTY_DMA_PREFAULT_BASES_KB / KYTY_BDA_FAULT_NEIGHBOURS_KB decisions (graphics/host_gpu/renderer/cache/dmaPrefaultBases.h, header only), no GPU.
add_executable(dma_prefault_bases_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DmaPrefaultBasesTests.cpp")
target_include_directories(dma_prefault_bases_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryflick4: KYTY_STENCIL_SAME_PLANE decisions (graphics/host_gpu/renderer/cache/stencilSamePlane.h, header only), no GPU.
add_executable(stencil_same_plane_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/StencilSamePlaneTests.cpp")
target_include_directories(stencil_same_plane_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 kprogress2: on-screen compile progress state/animation timing (header only), no GPU.
add_executable(progress_overlay_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ProgressOverlayTests.cpp")
target_include_directories(progress_overlay_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5: load card self-present watchdog state machine (header only), no GPU.
add_executable(nps5_frame_exit_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/Nps5FrameExitTests.cpp")
target_include_directories(nps5_frame_exit_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(load_card_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LoadCardTests.cpp")
target_include_directories(load_card_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(launch_phase_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LaunchPhaseTests.cpp")
target_include_directories(launch_phase_tests PRIVATE "${KYTY_SOURCE_DIR}")
# psm foliage lever counters (graphics/psm/psm_foliage_counts.h), header only, no GPU.
add_executable(psm_foliage_counts_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PsmFoliageCountsTests.cpp")
target_include_directories(psm_foliage_counts_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 levelprep: shader level database, save-slot tiers, background prepare queue (header only), no GPU.
add_executable(level_db_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LevelDbTests.cpp")
target_include_directories(level_db_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(level_tier_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LevelTierTests.cpp")
target_include_directories(level_tier_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(bg_queue_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BgQueueTests.cpp")
target_include_directories(bg_queue_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(level_schedule_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LevelScheduleTests.cpp")
target_include_directories(level_schedule_tests PRIVATE "${KYTY_SOURCE_DIR}")
# v1.4 review M6: the HTile prefix rebind guard (htilePrefixRebind.h, KYTY_HTILE_PREFIX_REBIND, default off). Run with and without an argument.
add_executable(htile_prefix_rebind_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HtilePrefixRebindTests.cpp")
target_include_directories(htile_prefix_rebind_tests PRIVATE "${KYTY_SOURCE_DIR}")
# KYTY_STENCIL_RECORD_TO_TARGET: a colour target on a stencil association record (stencilRecordTarget.h, header only, CPU).
add_executable(stencil_record_target_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/StencilRecordTargetTests.cpp")
target_include_directories(stencil_record_target_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 ryS3: KYTY_DCC_ALIAS_EXACT rule + CpGaps site ledger (header-only, synthetic data).
add_executable(dcc_alias_exact_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DccAliasExactTests.cpp")
target_include_directories(dcc_alias_exact_tests PRIVATE "${KYTY_SOURCE_DIR}")
# KYTY_UNMAP_DRAIN_SKIP=2 / =verify and KYTY_UNMAP_GPU_FIRST: the precise unmap drain decisions, models of the
# staging copier and the recorder, the =verify counts and the hosted unregister order (unmapDrainDecision.h,
# kernel/hostedRanges.h; header only, CPU, threads).
add_executable(unmap_drain_precise_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/UnmapDrainPreciseTests.cpp")
target_include_directories(unmap_drain_precise_tests PRIVATE "${KYTY_SOURCE_DIR}")
find_package(Threads)
target_link_libraries(unmap_drain_precise_tests PRIVATE Threads::Threads)
# v1.4 review M4/M5: the tier-1 hold state machine of the journal replay (tierGate.h), threaded fake Replay.
add_executable(tier_gate_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/TierGateTests.cpp")
target_include_directories(tier_gate_tests PRIVATE "${KYTY_SOURCE_DIR}")
find_package(Threads)
target_link_libraries(tier_gate_tests PRIVATE Threads::Threads)

# nps5 v14prep: shader-cache upgrade decision + stamp files (header only).
add_executable(cache_upgrade_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CacheUpgradeTests.cpp")
target_include_directories(cache_upgrade_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5: per-page per-frame served-read-fault counter (header only).
add_executable(read_fault_frame_burst_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ReadFaultFrameBurstTests.cpp")
target_include_directories(read_fault_frame_burst_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5: occlusion query-only draw skip verdicts (header only).
add_executable(occlusion_draw_skip_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OcclusionDrawSkipTests.cpp")
target_include_directories(occlusion_draw_skip_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5: the hosted guest-memory seam without the kernel or the renderer (header only): the reader
# slots, the range map (cut ranges lose their alias, one-step replace) and the bridge's pre-start
# notification queue, self memory limit and main-queue shutdown gate.
add_executable(hosted_guard_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HostedGuardTests.cpp")
target_include_directories(hosted_guard_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(hosted_ranges_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HostedRangesTests.cpp")
target_include_directories(hosted_ranges_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(hybrid_seam_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HybridSeamTests.cpp")
target_include_directories(hybrid_seam_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 kytyone: one Kyty for ASTRO/SAROS/Sparta: per-title seam export lists, title switch defaults (header only).
add_executable(kyty_one_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/KytyOneTests.cpp")
target_include_directories(kyty_one_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_TESTS_DIR}")
# nps5 uetrans: KYTY_WAVE64_WARPS_DENY/_ALLOW gate (CodegenOptions only, no GPU).
add_executable(wave64_warps_acl_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/Wave64WarpsAclTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp")
target_include_directories(wave64_warps_acl_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 wolvperf15: KYTY_CFG_ONLY/_DENY gate of the CFG words (CodegenOptions only, no GPU).
add_executable(cfg_words_acl_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CfgWordsAclTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp")
target_link_libraries(cfg_words_acl_tests common fmt::fmt)
target_include_directories(cfg_words_acl_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})
# ovguard: KYTY_FAST_MATH_DENY must load (loud start-up ERROR otherwise) and deny-listed shaders never get fast math (CodegenOptions only, no GPU).
add_executable(fast_math_deny_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FastMathDenyTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp")
target_link_libraries(fast_math_deny_tests common fmt::fmt)
target_include_directories(fast_math_deny_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})
if(LINUX)
	target_link_libraries(hosted_guard_tests Threads::Threads)
	target_link_libraries(hosted_ranges_tests Threads::Threads)
	target_link_libraries(hybrid_seam_tests Threads::Threads)
endif()

# nps5 kmem: trimmed native images of partially resident textures (residentTrim.h), no GPU.
add_executable(resident_trim_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ResidentTrimTests.cpp"
)
target_include_directories(resident_trim_tests PRIVATE ${inc_headers})

# nps5 shmem16: KYTY_DRIVER_CACHE_PERSIST_MAP read-only driver cache mapping (driverCachePersistMap.h), no GPU.
add_executable(driver_cache_persist_map_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DriverCachePersistMapTests.cpp")
target_include_directories(driver_cache_persist_map_tests PRIVATE "${KYTY_SOURCE_DIR}")
target_link_libraries(driver_cache_persist_map_tests xxhash)

# nps5 mipclamp: clamp T# mip levels to the extent (mipClamp.h), no GPU.
add_executable(mip_clamp_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/MipClampTests.cpp"
)
target_include_directories(mip_clamp_tests PRIVATE ${inc_headers})

# nps5 mipstream: adaptive mip residency table and policies (mipStream.h), no GPU.
add_executable(mip_stream_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/MipStreamTests.cpp"
)
target_include_directories(mip_stream_tests PRIVATE ${inc_headers})

# nps5 sarosnanite: KYTY_SAROS_NANITE_RAW switch parsing (sarosHandShaders.h), no GPU. Run it with and without an argument.
add_executable(saros_nanite_raw_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SarosNaniteRawTests.cpp"
)
target_include_directories(saros_nanite_raw_tests PRIVATE ${inc_headers})

# v1.4 review M15: KYTY_SAROS_PROGRAM_CACHE gate and variant (sarosProgramCache.h), no GPU. Run it with off, default and cache.
add_executable(saros_program_cache_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SarosProgramCacheTests.cpp"
)
target_include_directories(saros_program_cache_tests PRIVATE ${inc_headers})

# nps5 decalfix: KYTY_GBCOPY_REMAP pair parsing / derivation / remap (gbCopyRemap.h), no GPU.
add_executable(gbcopy_remap_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/GbCopyRemapTests.cpp"
)
target_include_directories(gbcopy_remap_tests PRIVATE ${inc_headers})

# nps5 skipfix: replay skip-reason counters (replaySkipStats.h), no GPU.
add_executable(replay_skip_stats_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ReplaySkipStatsTests.cpp"
)
target_include_directories(replay_skip_stats_tests PRIVATE ${inc_headers})

# nps5 prepfast S1: prepare archive wait (flush on demand vs the fixed sleep), header only, no GPU.
add_executable(prepare_archive_flush_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PrepareArchiveFlushTests.cpp")
target_include_directories(prepare_archive_flush_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 archfix T4: end-of-replay order (flush, save, release the launch hold), header only, no GPU.
add_executable(upgrade_completion_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/UpgradeCompletionTests.cpp")
target_include_directories(upgrade_completion_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 archfix T5: AutoCap shared state survives exit() (static destructors) while the window loop keeps publishing, no GPU.
add_executable(autocap_exit_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AutoCapExitTests.cpp")
target_include_directories(autocap_exit_tests PRIVATE "${KYTY_SOURCE_DIR}/graphics/presentation")

# Keel host (workstream C, keel/* only): pacing plan, card policy, pad relay (headers + padrelay.cpp, no GPU, no SDL).
add_executable(keel_pace_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelPaceTests.cpp")
target_include_directories(keel_pace_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_cards_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelCardsTests.cpp")
target_include_directories(keel_cards_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_padrelay_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelPadRelayTests.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp")
target_include_directories(keel_padrelay_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_host_select_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelHostSelectTests.cpp")
target_include_directories(keel_host_select_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_vsync_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelVsyncTests.cpp")
target_include_directories(keel_vsync_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" "${KYTY_SOURCE_DIR}/graphics/psm")
add_executable(keel_ticker_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelTickerTests.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp")
target_include_directories(keel_ticker_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_padgcd_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelPadGcdTests.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp")
target_include_directories(keel_padgcd_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_pad_thread_tests EXCLUDE_FROM_ALL "${KYTY_SOURCE_DIR}/graphics/presentation/window/padThreadTests.cpp")
target_compile_definitions(keel_pad_thread_tests PRIVATE KEEL_PAD_THREAD_TEST)
target_link_libraries(keel_pad_thread_tests SDL3::SDL3-static)
target_include_directories(keel_pad_thread_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" "${KYTY_SOURCE_DIR}/graphics/presentation/window")
add_executable(keel_signpost_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelSignpostTests.cpp")
target_include_directories(keel_signpost_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_signpost_on_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelSignpostOnTests.cpp")
target_include_directories(keel_signpost_on_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_link_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelLinkTests.cpp")
target_include_directories(keel_link_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_rate_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelRateTests.cpp")
target_include_directories(keel_rate_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include" "${KYTY_SOURCE_DIR}/graphics/psm")
add_executable(keel_keyboard_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelKeyboardTests.cpp")
target_link_libraries(keel_keyboard_tests SDL3::SDL3-static)
target_include_directories(keel_keyboard_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_screen_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelScreenTests.cpp")
target_include_directories(keel_screen_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
add_executable(keel_keys_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelKeysTests.cpp")
target_link_libraries(keel_keys_tests SDL3::SDL3-static)
target_include_directories(keel_keys_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")
# Quit from the Dock / Cmd+Q / the menu reaches the window loop's shutdown (hostQuit.h), header only.
add_executable(host_quit_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HostQuitTests.cpp")
target_link_libraries(host_quit_tests SDL3::SDL3-static)
target_include_directories(host_quit_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(keel_menu_layer_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/keel/KeelMenuLayerTests.cpp")
target_include_directories(keel_menu_layer_tests PRIVATE "${KYTY_SOURCE_DIR}" "${KYTY_SOURCE_DIR}/keel/include")

# nps5 pacer: KYTY_PACER target selection / due times / switch parsing / summary, header only, no GPU.
add_executable(pacer_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PacerTests.cpp")
target_include_directories(pacer_tests PRIVATE "${KYTY_SOURCE_DIR}/graphics/presentation")

# nps5 kshaders: KosmicKrisp fallbacks (64-bit buffer atomic forms, min-LOD view range), no GPU.
add_executable(kk_lowering_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/KkLoweringTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Block.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Value.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Type.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Program.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
)
target_link_libraries(kk_lowering_tests common fmt::fmt)
target_include_directories(kk_lowering_tests PRIVATE ${inc_headers})

# nps5 foliage fast wind: IR::EliminateDeadCycles on hand-built IR (synthetic), no GPU.
add_executable(dead_cycle_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/DeadCycleTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Block.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Value.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Type.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Program.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/DeadCodeElimination.cpp"
)
target_link_libraries(dead_cycle_tests common fmt::fmt)
target_include_directories(dead_cycle_tests PRIVATE ${inc_headers})

# nps5 kart: raw-vertex pixel inputs through a generated geometry stage (KYTY_PS_PER_VERTEX=gs) and, kart2,
# as unpacked smooth fields without one (KYTY_PS_PER_VERTEX=unpack); no GPU.
add_executable(per_vertex_geometry_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PerVertexGeometryTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/perVertexShader.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/spirv/SpirvBuilder.cpp"
	# KYTY_PS_PER_VERTEX=unpack (kart2): the pass and the IR it works on.
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/RawVertexUnpack.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Block.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Value.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Type.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/Program.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/ValueOpcodes.cpp"
)
target_link_libraries(per_vertex_geometry_tests common fmt::fmt SPIRV-Tools-static)
target_include_directories(per_vertex_geometry_tests PRIVATE ${inc_headers})

# KYTY_LANE_LOCAL: the wave64 lane-locality proof on hand-assembled programs (chenxiao07/KytyPS5 9907780e1).
add_executable(lane_local_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/LaneLocalTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/cfg/ShaderCFG.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ExportOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ImageOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/translate/LaneLocal.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(lane_local_tests common fmt::fmt)
target_include_directories(lane_local_tests PRIVATE ${inc_headers})
# nps5 foliage feedback-store detector (graphics/host_gpu/renderer/feedbackStore.h): synthetic instructions and
# hand-assembled MUBUF words through the decoder.
add_executable(feedback_store_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/FeedbackStoreTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/cfg/ShaderCFG.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ExportOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ImageOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(feedback_store_tests common fmt::fmt)
target_include_directories(feedback_store_tests PRIVATE ${inc_headers})

if(KYTY_X86_64_V3)
	add_executable(build_flags_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BuildFlagsTests.cpp")
endif()

add_executable(page_manager_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PageManagerTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/pageManager.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/faultCost.cpp"
)
target_link_libraries(page_manager_tests common)
target_include_directories(page_manager_tests PRIVATE ${inc_headers})

add_executable(archive_file_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ArchiveFileTests.cpp"
)
target_link_libraries(archive_file_tests common ZArchive::zarchive)
target_include_directories(archive_file_tests PRIVATE ${inc_headers})

add_executable(trophy_system_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/TrophySystemTests.cpp"
)
target_link_libraries(trophy_system_tests common Vulkan::Headers nlohmann_json::nlohmann_json fmt::fmt)
target_include_directories(trophy_system_tests PRIVATE ${inc_headers})

add_executable(avplayer_file_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AvPlayerFileTests.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(avplayer_file_tests common FFmpeg::ffmpeg ZArchive::zarchive)
target_include_directories(avplayer_file_tests PRIVATE ${inc_headers})

add_executable(vdecsw_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/VdecswTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/videoDec2Decoder.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(vdecsw_tests common FFmpeg::ffmpeg)
target_include_directories(vdecsw_tests PRIVATE ${inc_headers})

add_executable(bit_array_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/BitArrayTests.cpp"
)
target_include_directories(bit_array_tests PRIVATE ${inc_headers})

add_executable(f32_flush_selftest_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/F32FlushSelfTestTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/F32FlushSelfTest.cpp"
)
target_include_directories(f32_flush_selftest_tests PRIVATE ${inc_headers})

add_executable(gpu_safety_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GpuSafetyTests.cpp")
target_link_libraries(gpu_safety_tests common)
target_include_directories(gpu_safety_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(gpu_safety_tests Threads::Threads)
endif()

add_executable(rt_budget_guard_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/RtBudgetGuardTests.cpp")
target_include_directories(rt_budget_guard_tests PRIVATE ${inc_headers})

add_executable(hang_watchdog_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HangWatchdogTests.cpp")
target_link_libraries(hang_watchdog_tests common)
target_include_directories(hang_watchdog_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(hang_watchdog_tests Threads::Threads)
endif()

# Compile-wait console lines (common/compileWatch.h): blocked waits, the periodic summary, frame stalls.
add_executable(compile_watch_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CompileWatchTests.cpp")
target_link_libraries(compile_watch_tests common)
target_include_directories(compile_watch_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(compile_watch_tests Threads::Threads)
endif()

# Guest console lines and KYTY_EVENT lines (common/kytyEvents.h).
add_executable(kyty_events_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/KytyEventsTests.cpp")
target_link_libraries(kyty_events_tests common)
target_include_directories(kyty_events_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(kyty_events_tests Threads::Threads)
endif()

# Per-thread profiler counters (common/profiler.h); also prints a timing of the counting paths.
add_executable(profiler_counter_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ProfilerCounterTests.cpp"
)
target_link_libraries(profiler_counter_tests common)
target_include_directories(profiler_counter_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(profiler_counter_tests Threads::Threads)
endif()

# KYTY_CPU_RESERVE (common/cpuPlacement.h): layout choice, live placement on this machine (Windows),
# and --bench (off against cp in child processes).
add_executable(cpu_placement_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CpuPlacementTests.cpp"
)
target_link_libraries(cpu_placement_tests common)
target_include_directories(cpu_placement_tests PRIVATE ${inc_headers})

# KYTY_SEGMENT_HEAP (common/processHeap.h): the heap kind read back, plain and with the manifest.
if(WIN32)
	add_executable(process_heap_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ProcessHeapTests.cpp")
	target_include_directories(process_heap_tests PRIVATE ${inc_headers})
	add_executable(process_heap_segment_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ProcessHeapTests.cpp"
		"${KYTY_SOURCE_DIR}/segmentHeap.manifest")
	target_include_directories(process_heap_segment_tests PRIVATE ${inc_headers})
	target_compile_definitions(process_heap_segment_tests PRIVATE KYTY_EXPECT_SEGMENT_HEAP=1)
endif()
if(LINUX)
	target_link_libraries(cpu_placement_tests Threads::Threads)
endif()

# KYTY_CORE_BUDGET / KYTY_SPIN_BUDGET / KYTY_CPU_RESERVE_SCALE (common/coreBudget.h, spinGate.h,
# cpuPlacement.h): the core budget, the budget spin gate's decision and the small-CPU placement rules on
# synthetic CPU set tables.
add_executable(core_budget_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CoreBudgetTests.cpp"
)
target_link_libraries(core_budget_tests common)
target_include_directories(core_budget_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(core_budget_tests Threads::Threads)
endif()

# KYTY_STREAM_COPY_REUSE (streamCopyMemo.h): reuse only within one tick and epoch.
add_executable(stream_copy_memo_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/StreamCopyMemoTests.cpp"
)
target_include_directories(stream_copy_memo_tests PRIVATE ${inc_headers})

# KYTY_PCACHE_SAVE_MAPPED (pipelineCacheMappedFile.h): the mapped temporary file of a driver cache save.
add_executable(pipeline_cache_mapped_file_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PipelineCacheMappedFileTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCacheMappedFile.cpp"
)
target_include_directories(pipeline_cache_mapped_file_tests PRIVATE ${inc_headers})

# Live switches (common/liveSwitch.h, KYTY_LIVE_FILE): parsing, application at the flip, the
# synthetic CP spin and the live-control thread.
add_executable(live_switch_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/LiveSwitchTests.cpp"
)
target_link_libraries(live_switch_tests common)
target_include_directories(live_switch_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(live_switch_tests Threads::Threads)
endif()

# KYTY_GUEST_PROBE (common/guestProbe.h): probes retiring while other threads run through them, and a
# deferred probe sharing a normal probe's address.
add_executable(guest_probe_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/GuestProbeTests.cpp"
)
target_link_libraries(guest_probe_tests common)
target_include_directories(guest_probe_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(guest_probe_tests Threads::Threads)
endif()

add_executable(lod_stats_report_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/LodStatsReportTests.cpp"
)
target_include_directories(lod_stats_report_tests PRIVATE ${inc_headers})

add_executable(game_patch_filter_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/GamePatchFilterTests.cpp"
)
target_include_directories(game_patch_filter_tests PRIVATE ${inc_headers})

# u59-preset.json (common/u59Preset.h): parsing and lookup for the launcher, the emulator's startup
# warnings, the shipped tools/u59-preset.json, and the code defaults that make it optional.
add_executable(u59_preset_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/U59PresetTests.cpp"
)
target_link_libraries(u59_preset_tests common)
target_include_directories(u59_preset_tests PRIVATE ${inc_headers})
target_compile_definitions(u59_preset_tests PRIVATE
	KYTY_U59_PRESET_DIR="${CMAKE_CURRENT_SOURCE_DIR}/tools")
if(LINUX)
	target_link_libraries(u59_preset_tests Threads::Threads)
endif()
add_executable(lru_cache_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/LruCacheTests.cpp"
)
target_include_directories(lru_cache_tests PRIVATE ${inc_headers})

# KYTY_FUNCTION_ARRAY_SHRINK: the SPIR-V pass that shrinks Function-storage arrays to their proven
# index bound (graphics/host_gpu/spirvLocalArrays.h).
add_executable(spirv_local_arrays_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SpirvLocalArraysTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/spirvLocalArrays.cpp"
)
target_link_libraries(spirv_local_arrays_tests spirv-tools)
target_include_directories(spirv_local_arrays_tests PRIVATE ${inc_headers})

add_executable(spirv_cache_salt_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/SpirvCacheSaltTests.cpp")
target_link_libraries(spirv_cache_salt_tests spirv-tools)
target_include_directories(spirv_cache_salt_tests PRIVATE ${inc_headers})

add_executable(pipeline_compile_queue_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineCompileQueueTests.cpp")
target_include_directories(pipeline_compile_queue_tests PRIVATE ${inc_headers})

# Software RT kernels: dispatch decision and first-dispatch wait budgets (pipeline/rtSession.h).
add_executable(rt_session_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/RtSessionTests.cpp")
target_include_directories(rt_session_tests PRIVATE ${inc_headers})

# ThreadQos (NPS5_QOS_GPU governor, default off): mode parsing, one process per case (common/threadQos.h).
add_executable(thread_qos_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ThreadQosTests.cpp")
target_include_directories(thread_qos_tests PRIVATE ${inc_headers})

# Shader precompile (KYTY_SHADER_PRECOMPILE): the journal file and the replay driver.
add_executable(shader_precompile_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ShaderPrecompileTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(shader_precompile_tests xxhash)
target_include_directories(shader_precompile_tests PRIVATE ${inc_headers})

# KYTY_PIPELINE_FAST_FIRST: scheduling, retirement and accounting (pipeline/pipelineFastFirst.h).
add_executable(pipeline_fast_first_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineFastFirstTests.cpp")
target_include_directories(pipeline_fast_first_tests PRIVATE ${inc_headers})

# KYTY_PIPELINE_JOURNAL / KYTY_PIPELINE_KNOWN: graphics pipeline snapshot serialization
# (pipeline/pipelineLibrary.h, pipelineSnapshot.cpp).
add_executable(pipeline_snapshot_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PipelineSnapshotTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineFeedback.cpp"
)
target_link_libraries(pipeline_snapshot_tests Vulkan::Headers fmt::fmt)
target_include_directories(pipeline_snapshot_tests PRIVATE ${inc_headers})

# KYTY_PIPELINE_LIST: the KYPLST1 pipeline list (pipeline/pipelineList.h): format, export, merge,
# resolve against game files, no-code verification.
add_executable(pipeline_list_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PipelineListTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(pipeline_list_tests Vulkan::Headers xxhash libzstd_static common ZArchive::zarchive)
target_include_directories(pipeline_list_tests PRIVATE ${inc_headers})

# Generated stages (pipeline/generatedStage.h, KYTY_JOURNAL_GENERATED_STAGES): recipe identities and the list's
# GeneratedPipelines section. Synthetic data only.
add_executable(generated_stage_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/GeneratedStageTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(generated_stage_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(generated_stage_tests PRIVATE ${inc_headers})

# nps5 cachekeys: the shader caches' codegen identity without diagnostic switches (pipeline/cacheIdentity.h,
# header only). Synthetic fingerprints.
add_executable(cache_identity_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CacheIdentityTests.cpp")
target_include_directories(cache_identity_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 cachekeys: pipeline key padding hygiene (snapshot words, journal payload, permutation identity) and
# KYTY_DIAG_LIVE_KEYS (pipeline/liveKeyDiag.h: record words named, nearest row, differing fields). Synthetic data only.
add_executable(cache_keys_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CacheKeysTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(cache_keys_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(cache_keys_tests PRIVATE ${inc_headers})

# kyty_pipeline_list predict (tools/pipeline-list/predictClone.h) and the predicted list level ("~pred"). Synthetic data only.
add_executable(pipeline_predict_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PipelinePredictTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(pipeline_predict_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(pipeline_predict_tests PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")

# kyty_pipeline_list: exports recorded journals to a KYPLST1 list, merges, checks and verifies lists
# (tools/pipeline-list/kytyPipelineList.cpp). Built on request only.
add_executable(kyty_pipeline_list EXCLUDE_FROM_ALL
	"${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list/kytyPipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCodeStore.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(kyty_pipeline_list xxhash libzstd_static nlohmann_json::nlohmann_json ZArchive::zarchive)
target_include_directories(kyty_pipeline_list PRIVATE ${inc_headers})

# The list-builder compile probe (tools/pipeline-list/listProbe.h): one program per child process, fake translator; no game data.
add_executable(list_probe_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ListProbeTests.cpp")
target_include_directories(list_probe_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")

# The `<runtime>` shaders of a list (UE5 titles): the KYCODE1 per-player code store (pipeline/pipelineCodeStore.h), the
# library group split (pipeline/ue5Group.h), Resolve with a ReadHashFn, and the tool's runtime helpers
# (tools/pipeline-list/runtimeCode.h). Synthetic data only.
add_executable(pipeline_ue5warm_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PipelineUe5WarmTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCodeStore.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(pipeline_ue5warm_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(pipeline_ue5warm_tests PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")

# nps5 UE5 warm list, the loader side (pipeline/ue5CodeWarm.h): env words, host seam with a fake host, collector, card unit,
# the guest_ready flow and every failure path. Synthetic data only, no GPU.
add_executable(ue5_code_warm_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/Ue5CodeWarmTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCodeStore.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(ue5_code_warm_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(ue5_code_warm_tests PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")
# The header-diff test reads src/hybrid/kytyGpuApi.h and tests/fixtures/recomp_kytyGpuApi.h from the source tree.
target_compile_definitions(ue5_code_warm_tests PRIVATE KYTY_SOURCE_ROOT="${CMAKE_CURRENT_SOURCE_DIR}")

# nps5 UE5 warm list, the ABI 1.8 bridge (src/hybrid/ue5HostBridge.h): extract trampolines, guest reader and main-thread hop
# against a fake host, plus the guest_ready flow over them. The closest buildable equivalent of loading kyty_gpu.dylib (no GPU).
add_executable(ue5_bridge_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/Ue5BridgeTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineList.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineCodeStore.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineSnapshot.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(ue5_bridge_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(ue5_bridge_tests PRIVATE ${inc_headers})

# export --programs (tools/pipeline-list/programsSource.h): program cache -> list sources; synthetic caches, no game.
add_executable(pipeline_list_programs_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineListProgramsTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/shaderPrecompile.cpp"
)
target_link_libraries(pipeline_list_programs_tests Vulkan::Headers xxhash libzstd_static)
target_include_directories(pipeline_list_programs_tests PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list" "${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump")

# The game files of the two tools above: a game folder or its .zar (tools/pipeline-list/gameFiles.h).
add_executable(pipeline_list_game_files_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PipelineListGameFilesTests.cpp")
target_link_libraries(pipeline_list_game_files_tests nlohmann_json::nlohmann_json ZArchive::zarchive)
target_include_directories(pipeline_list_game_files_tests PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")

# kyty_shaderlist_export: a window for players that runs kyty_pipeline_list export + verify on their
# recorded journals (tools/pipeline-list/kytyShaderListExport.cpp). Windows only, built on request.
if(WIN32)
	add_executable(kyty_shaderlist_export WIN32 EXCLUDE_FROM_ALL
		"${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list/kytyShaderListExport.cpp"
	)
	target_link_libraries(kyty_shaderlist_export nlohmann_json::nlohmann_json ZArchive::zarchive ole32 shell32 comctl32)
	target_include_directories(kyty_shaderlist_export PRIVATE ${inc_headers})
endif()

# The start-up CPU check (common/cpuCheck.h), linked into kyty_emulator and kyty_launcher. Compiled for
# the x86-64 baseline whatever KYTY_MARCH is (this option comes after the global -march on the
# command line, so it wins): the check must run on the CPUs it rejects.
add_library(kyty_cpu_check OBJECT "${KYTY_SOURCE_DIR}/common/cpuCheck.cpp")
target_include_directories(kyty_cpu_check PRIVATE ${KYTY_SOURCE_DIR})
target_compile_definitions(kyty_cpu_check PRIVATE KYTY_CPU_CHECK_LEVEL=${KYTY_CPU_CHECK_LEVEL})
if(KYTY_CLANG_CL)
	target_compile_options(kyty_cpu_check PRIVATE "/clang:-march=x86-64" "/clang:-mtune=generic")
elseif((CLANG OR GCC) AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
	target_compile_options(kyty_cpu_check PRIVATE "-march=x86-64" "-mtune=generic")
endif()
if(KYTY_CPU_CHECK_LEVEL GREATER 0)
	message(STATUS "Start-up CPU check for x86-64-v${KYTY_CPU_CHECK_LEVEL}")
endif()
add_executable(cpu_check_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CpuCheckTests.cpp" $<TARGET_OBJECTS:kyty_cpu_check>)
target_include_directories(cpu_check_tests PRIVATE ${KYTY_SOURCE_DIR})
if(WIN32)
	# The check itself, for x86-64-v3 in every build: it must end the program before a static
	# initializer of another translation unit runs.
	add_library(kyty_cpu_check_v3 OBJECT "${KYTY_SOURCE_DIR}/common/cpuCheck.cpp")
	target_include_directories(kyty_cpu_check_v3 PRIVATE ${KYTY_SOURCE_DIR})
	target_compile_definitions(kyty_cpu_check_v3 PRIVATE KYTY_CPU_CHECK_LEVEL=3)
	if(KYTY_CLANG_CL)
		target_compile_options(kyty_cpu_check_v3 PRIVATE "/clang:-march=x86-64" "/clang:-mtune=generic")
	elseif(CLANG OR GCC)
		target_compile_options(kyty_cpu_check_v3 PRIVATE "-march=x86-64" "-mtune=generic")
	endif()
	add_executable(cpu_check_startup_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CpuCheckStartupTests.cpp"
		$<TARGET_OBJECTS:kyty_cpu_check_v3>)
	target_link_libraries(cpu_check_startup_tests user32)
endif()

# kyty_msl_dump: Kyty's direct MSL back end (recompiler/backend/msl) for one shader of a program cache
# (tools/msl-dump/kytyMslDump.cpp). nativeps5's `nps5 cache prepare` runs it to generate the verified Metal kernels on the
# player's Mac (keys list games/<id>/metal-shaders.tsv). Standalone: recompiler + MSL back end, SPIR-V back end stubbed.
file(GLOB kyty_msl_dump_src CONFIGURE_DEPENDS
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/*/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/opcodes/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/*.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/backend/msl/*.cpp"
)
add_executable(kyty_msl_dump EXCLUDE_FROM_ALL
	"${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump/kytyMslDump.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump/spirvStubs.cpp"
	${kyty_msl_dump_src}
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${kyty_codegen_header}" # CodegenFingerprint.cpp includes it: a kyty_msl_dump-only build must generate it too
)
target_compile_definitions(kyty_msl_dump PRIVATE KYTY_MSL_STANDALONE=1)
target_link_libraries(kyty_msl_dump common fmt::fmt Zydis::Zydis xbyak::xbyak Vulkan::Headers xxhash)
target_include_directories(kyty_msl_dump PRIVATE ${inc_headers})
if (APPLE)
	target_link_libraries(kyty_msl_dump "-framework CoreFoundation" "-framework IOKit")
endif()

# msl_core_tests: the MSL back end's unit tests (tests/MslCoreTests.cpp: ALU snippets, builder, whole programs; each snippet is
# also compiled with `xcrun metal` when it exists). Same sources as kyty_msl_dump without its main.
add_executable(msl_core_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/MslCoreTests.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump/spirvStubs.cpp"
	${kyty_msl_dump_src}
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${kyty_codegen_header}"
)
target_compile_definitions(msl_core_tests PRIVATE KYTY_MSL_STANDALONE=1)
target_link_libraries(msl_core_tests common fmt::fmt Zydis::Zydis xbyak::xbyak Vulkan::Headers xxhash)
target_include_directories(msl_core_tests PRIVATE ${inc_headers} "${KYTY_TESTS_DIR}")
if (APPLE)
	target_link_libraries(msl_core_tests "-framework CoreFoundation" "-framework IOKit")
endif()

# kill_exit_split_tests: KYTY_KILL_EXITS_SHADERS, the kill-exit rewrite of pixel programs
# (graphics/host_gpu/renderer/pipeline/killExitSplit.h) on hand-assembled programs, with the MSL back
# end (same sources as kyty_msl_dump without its main). CPU only.
add_executable(kill_exit_split_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/KillExitSplitTests.cpp"
	"${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump/spirvStubs.cpp"
	${kyty_msl_dump_src}
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${kyty_codegen_header}"
)
target_compile_definitions(kill_exit_split_tests PRIVATE KYTY_MSL_STANDALONE=1)
target_link_libraries(kill_exit_split_tests common fmt::fmt Zydis::Zydis xbyak::xbyak Vulkan::Headers xxhash)
target_include_directories(kill_exit_split_tests PRIVATE ${inc_headers} "${KYTY_TESTS_DIR}")
if (APPLE)
	target_link_libraries(kill_exit_split_tests "-framework CoreFoundation" "-framework IOKit")
endif()

# kprc_loader_tests: the program-cache reader of kyty_msl_dump (tools/msl-dump/kprcLoader.h), std only.
add_executable(kprc_loader_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/KprcLoaderTests.cpp")
target_include_directories(kprc_loader_tests PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump")
target_include_directories(kyty_msl_dump PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}/tools/msl-dump")

add_executable(shader_code_snapshot_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ShaderCodeSnapshotTests.cpp")
target_link_libraries(shader_code_snapshot_tests xxhash)
target_include_directories(shader_code_snapshot_tests PRIVATE ${inc_headers})

# KYTY_VRAM_GC_BUDGET: the budget-relative collection marks (graphics/host_gpu/vramBudget.h).
add_executable(vram_budget_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/VramBudgetTests.cpp")
target_include_directories(vram_budget_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 gta-exitflush: KYTY_PROGRAM_CACHE_SAVE_ON_EXIT (pipeline/exitProgramFlush.h) on a stand-in and on the real
# ProgramDiskCache (synthetic records, temp dir): exit flush, reload, a cut write never damages the file. No GPU.
add_executable(exit_program_flush_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ExitProgramFlushTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/programDiskCache.cpp")
target_link_libraries(exit_program_flush_tests common fmt::fmt xxhash libzstd_static)
target_include_directories(exit_program_flush_tests PRIVATE ${inc_headers} "${KYTY_SOURCE_DIR}")
# nps5 prepresume: KYTY_PREPARE_CARD_NOTE, the loading card's resume line (graphics/prepareCardNote.h), header only.
add_executable(prepare_card_note_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PrepareCardNoteTests.cpp")
target_include_directories(prepare_card_note_tests PRIVATE "${KYTY_SOURCE_DIR}")
# nps5 mem16: 16 GB Mac rule of the self memory limit (hybrid/compressedCount.h), header only.
add_executable(compressed_count_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CompressedCountTests.cpp")
target_include_directories(compressed_count_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 memgov: KYTY_FOOTPRINT_GOVERNOR state machine (hybrid/footprintGovernor.h), header only.
add_executable(footprint_governor_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/FootprintGovernorTests.cpp")
target_include_directories(footprint_governor_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 level release: KYTY_LEVEL_RELEASE window state machine (hybrid/levelRelease.h), header only.
add_executable(level_release_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/LevelReleaseTests.cpp")
target_include_directories(level_release_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 side-host-readback: KYTY_SIDE_HOST_READBACK decision (renderer/cache/sideHostReadback.h), header only.
add_executable(side_host_readback_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/SideHostReadbackTests.cpp")
target_include_directories(side_host_readback_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 ryrestart: KYTY_CP_FAULT_WRITERS raw-read sites (graphics/host_gpu/watchRange.h).
add_executable(cp_read_site_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CpReadSiteTests.cpp")
target_include_directories(cp_read_site_tests PRIVATE "${KYTY_SOURCE_DIR}")

# nps5 ryrestart: KYTY_BDA_FENCE_EXACT (renderer/cache/bdaFenceExact.h + bdaLazySettle.h RecordPending), no GPU.
add_executable(bda_fence_exact_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BdaFenceExactTests.cpp")
target_include_directories(bda_fence_exact_tests PRIVATE "${KYTY_SOURCE_DIR}")

# Device-capability choices for AMD, Intel and older NVIDIA GPUs (graphics/host_gpu/deviceCompat.h).
add_executable(device_compat_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/DeviceCompatTests.cpp")
target_link_libraries(device_compat_tests Vulkan::Headers)
target_include_directories(device_compat_tests PRIVATE ${inc_headers})

add_executable(common_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CommonTests.cpp")
target_link_libraries(common_tests common kyty_test_gtest)

add_executable(ime_dialog_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ImeDialogTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/imeCommon.cpp"
	"${KYTY_SOURCE_DIR}/libs/imeDialog.cpp"
)
target_include_directories(ime_dialog_tests PRIVATE ${inc_headers})

add_executable(range_set_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/RangeSetTests.cpp")
target_link_libraries(range_set_tests fmt::fmt common)
target_include_directories(range_set_tests PRIVATE ${inc_headers})

add_executable(bda_scan_walk_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BdaScanWalkTests.cpp")
target_include_directories(bda_scan_walk_tests PRIVATE ${inc_headers})

add_executable(memory_tracker_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/MemoryTrackerTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/pageManager.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/memoryTracker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/faultCost.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/watchRange.cpp"
)
target_link_libraries(memory_tracker_tests fmt::fmt common)
target_include_directories(memory_tracker_tests PRIVATE ${inc_headers})

# KYTY_UNMAP_HOT_DROP: hot pages of a guest unmap (unmapHotDrop.h; a SettleHotPages SIGBUS on
# unmapped pages as a regression test). CPU-only, runs on 16 KiB-page hosts.
add_executable(unmap_hot_drop_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/UnmapHotDropTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/pageManager.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/memoryTracker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/faultCost.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/watchRange.cpp"
)
target_link_libraries(unmap_hot_drop_tests fmt::fmt common)
target_include_directories(unmap_hot_drop_tests PRIVATE ${inc_headers})
if(NOT WIN32)
	target_link_libraries(unmap_hot_drop_tests Threads::Threads)
endif()

# nps5 host overwrite discard (KytyGpuApi.discard_memory, hostOverwriteDiscard.h): the tracker
# half of handing whole pages a host write overwrites to the CPU without a download. CPU-only,
# runs on 16 KiB-page hosts.
add_executable(host_overwrite_discard_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/HostOverwriteDiscardTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/pageManager.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/memoryTracker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/faultCost.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/watchRange.cpp"
)
target_link_libraries(host_overwrite_discard_tests fmt::fmt common)
target_include_directories(host_overwrite_discard_tests PRIVATE ${inc_headers})
if(NOT WIN32)
	target_link_libraries(host_overwrite_discard_tests Threads::Threads)
endif()

# KYTY_BDA_REACH: the reach of device-address reads and the spans the renderer synchronizes.
add_executable(bda_reach_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/BdaReachTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceTracking.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ShaderInfoCollection.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/BindingLayout.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(bda_reach_tests common fmt::fmt xbyak::xbyak)
target_include_directories(bda_reach_tests PRIVATE ${inc_headers})
if(NOT KYTY_CLANG_CL)
	target_compile_options(bda_reach_tests PRIVATE -fexceptions)
endif()
# KYTY_WRITE_RANGE_GATHER: the host evaluation of gather descriptions on hand-built tapes
# (renderer/pipeline/writeRangeGather.h, header only) and the recompiler's second write-range phase
# end to end on synthetic IR (WriteRangeAnalysis.cpp AddGatherDescriptions). No GPU.
# KYTY_TESTS_SANITIZE=ON (test targets only; CMAKE_CXX_FLAGS and the codegen version unchanged):
# both with AddressSanitizer and UndefinedBehaviorSanitizer.
option(KYTY_TESTS_SANITIZE "Build the write-range gather tests with ASan and UBSan" OFF)
add_executable(write_range_gather_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/WriteRangeGatherTests.cpp")
target_include_directories(write_range_gather_tests PRIVATE ${inc_headers})
target_link_libraries(write_range_gather_tests fmt::fmt)
add_executable(write_range_gather_ir_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/WriteRangeGatherIrTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceTracking.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ShaderInfoCollection.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/BindingLayout.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(write_range_gather_ir_tests common fmt::fmt xbyak::xbyak)
target_include_directories(write_range_gather_ir_tests PRIVATE ${inc_headers})
if(NOT KYTY_CLANG_CL)
	target_compile_options(write_range_gather_ir_tests PRIVATE -fexceptions)
endif()
if(KYTY_TESTS_SANITIZE AND NOT KYTY_CLANG_CL)
	foreach(t write_range_gather_tests write_range_gather_ir_tests)
		target_compile_options(${t} PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
		target_link_options(${t} PRIVATE -fsanitize=address,undefined)
	endforeach()
endif()
# nps5 ryfence (KYTY_BDA_FENCE, rysettle design E rule F0): the V# selection slice of a BDA-writing
# program on synthetic IR (ir/passes/BdaWriteSlice.cpp), with mutants. No GPU.
add_executable(bda_write_slice_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/BdaWriteSliceTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/hostMemory.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceTracking.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ShaderInfoCollection.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/BindingLayout.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/BdaWriteSlice.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(bda_write_slice_tests common fmt::fmt xbyak::xbyak)
target_include_directories(bda_write_slice_tests PRIVATE ${inc_headers})
if(NOT KYTY_CLANG_CL)
	target_compile_options(bda_write_slice_tests PRIVATE -fexceptions)
endif()
if(KYTY_TESTS_SANITIZE AND NOT KYTY_CLANG_CL)
	target_compile_options(bda_write_slice_tests PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
	target_link_options(bda_write_slice_tests PRIVATE -fsanitize=address,undefined)
endif()
# nps5 ryfence (KYTY_BDA_FENCE): V# extents, witness, certificate, fence and miss check
# (renderer/cache/bdaFence.h + recompiler/ir/BdaFenceInfo.h, header only), with mutants. No GPU.
# nps5 ryhitch2 (KYTY_UNMAP_HOST_READBACK): the unmap's writer-wait / host-copy / drop decision
# (renderer/cache/unmapHostReadback.h, header only): golden table, GPU timeline model, mutants. No GPU.
# nps5 ryhitch2 (KYTY_WRITE_RANGE_GATHER_GPU_READS): where a gather Load reads what the dispatch reads
# (renderer/pipeline/gatherGpuReads.h, header only): truth table, page model, mutants. No GPU.
add_executable(gather_gpu_reads_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GatherGpuReadsTests.cpp")
target_include_directories(gather_gpu_reads_tests PRIVATE "${KYTY_SOURCE_DIR}")
add_executable(unmap_host_readback_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/UnmapHostReadbackTests.cpp")
target_include_directories(unmap_host_readback_tests PRIVATE "${KYTY_SOURCE_DIR}")
if(KYTY_TESTS_SANITIZE AND NOT KYTY_CLANG_CL)
	target_compile_options(unmap_host_readback_tests PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
	target_link_options(unmap_host_readback_tests PRIVATE -fsanitize=address,undefined)
endif()
add_executable(bda_fence_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BdaFenceTests.cpp")
target_include_directories(bda_fence_tests PRIVATE "${KYTY_SOURCE_DIR}")
if(KYTY_TESTS_SANITIZE AND NOT KYTY_CLANG_CL)
	target_compile_options(bda_fence_tests PRIVATE -fsanitize=address,undefined -fno-sanitize-recover=undefined -fno-omit-frame-pointer)
	target_link_options(bda_fence_tests PRIVATE -fsanitize=address,undefined)
endif()
add_executable(inplace_candidates_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/InplaceCandidatesTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/cache/inplaceCandidates.cpp"
)
target_include_directories(inplace_candidates_tests PRIVATE ${inc_headers})
# KYTY_BDA_LIVE_PAGES: bookkeeping of the imported guest-backing windows.
add_executable(bda_live_windows_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/BdaLiveWindowsTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/cache/bdaLiveWindows.cpp"
)
target_include_directories(bda_live_windows_tests PRIVATE ${inc_headers})

add_executable(shader_vertex_metadata_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ShaderVertexMetadataTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderVertexMetadata.cpp"
)
target_include_directories(shader_vertex_metadata_tests PRIVATE ${inc_headers})

add_executable(resource_materialization_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ResourceMaterializationTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
	# The IR it includes (Program.cpp, Value.cpp) reads KYTY_IR_LINEAR_USES from the codegen options.
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(resource_materialization_tests common fmt::fmt xxhash xbyak::xbyak)
if(LINUX)
	# The shared-plan evaluation case runs std::thread workers.
	target_link_libraries(resource_materialization_tests Threads::Threads)
endif()
target_include_directories(resource_materialization_tests PRIVATE ${inc_headers})

add_executable(resource_tracking_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ResourceTrackingTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/gpu_format.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/shaderPixelParameter.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/SrtWalker.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceTracking.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ResourceMaterialization.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/NullTrace.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/ShaderInfoCollection.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/BindingLayout.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/ir/passes/WriteRangeAnalysis.cpp"
	# BindingLayout asks LoopGuardApplies (KYTY_LOOP_GUARD) whether a program binds GDS.
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/CodegenOptions.cpp"
)
target_link_libraries(resource_tracking_tests common fmt::fmt xbyak::xbyak)
target_include_directories(resource_tracking_tests PRIVATE ${inc_headers})

add_executable(audio_out2_port_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AudioOut2PortTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/libAudio2.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(audio_out2_port_tests common fmt::fmt)
target_include_directories(audio_out2_port_tests PRIVATE ${inc_headers})

add_executable(audio_diag_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AudioDiagTests.cpp")
target_include_directories(audio_diag_tests PRIVATE ${inc_headers})

add_executable(owned_rebuild_plan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OwnedRebuildPlanTests.cpp")
target_link_libraries(owned_rebuild_plan_tests common)
target_include_directories(owned_rebuild_plan_tests PRIVATE ${inc_headers})

add_executable(tiler_trace_buffer_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/TilerTraceBufferTests.cpp")
target_include_directories(tiler_trace_buffer_tests PRIVATE ${inc_headers})

add_executable(astro_tile_grid_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AstroTileGridTests.cpp")
target_include_directories(astro_tile_grid_tests PRIVATE ${inc_headers})

add_executable(audio_mix_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AudioMixTests.cpp")
target_include_directories(audio_mix_tests PRIVATE ${inc_headers})

add_executable(audio_out_timing_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AudioOutTimingTests.cpp")
target_link_libraries(audio_out_timing_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(audio_out_timing_tests PRIVATE ${inc_headers})

add_executable(ngs2_sampler_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/Ngs2SamplerTests.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(ngs2_sampler_tests common fmt::fmt LibAtrac9)
target_include_directories(ngs2_sampler_tests PRIVATE ${inc_headers})

# AJM batch jobs run at sceAjmBatchStart (KYTY_AJM_DEFER; libs/ajm.cpp compiled into the test).
add_executable(ajm_defer_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AjmDeferTests.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(ajm_defer_tests common fmt::fmt LibAtrac9 FFmpeg::ffmpeg opus)
target_include_directories(ajm_defer_tests PRIVATE ${inc_headers})

# libSceAudioPropagation HLE state (libs/audioPropagation.h): handles and the direct-sound render.
add_executable(audio_propagation_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AudioPropagationTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/audioPropagation.cpp"
)
target_include_directories(audio_propagation_tests PRIVATE ${inc_headers})

# Which unresolved-import calls are reported (loader/unresolvedImportLog.h).
add_executable(unresolved_import_log_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/UnresolvedImportLogTests.cpp"
)
target_include_directories(unresolved_import_log_tests PRIVATE ${inc_headers})

add_executable(ajm_resample_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AjmResampleTests.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(ajm_resample_tests common fmt::fmt FFmpeg::ffmpeg LibAtrac9 opus)
target_include_directories(ajm_resample_tests PRIVATE ${inc_headers})

add_executable(pad_haptics_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PadHapticsTests.cpp"
)
target_link_libraries(pad_haptics_tests common fmt::fmt SDL3::SDL3-static opus)
target_include_directories(pad_haptics_tests PRIVATE ${inc_headers})

add_executable(controller_settings_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ControllerSettingsTests.cpp"
)
target_link_libraries(controller_settings_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(controller_settings_tests PRIVATE ${inc_headers})

# End to end gyro regression: SDL virtual DualSense / Switch Pro -> real event drain -> production controller.cpp.
add_executable(pad_motion_e2e_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PadMotionE2ETests.cpp")
target_link_libraries(pad_motion_e2e_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(pad_motion_e2e_tests PRIVATE ${inc_headers})

# Mouse as the touch pad (NPS5_MOUSE_TOUCHPAD): settings, window -> pad mapping, finger life (headers only).
add_executable(mouse_touch_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/MouseTouchTests.cpp")
target_include_directories(mouse_touch_tests PRIVATE "${KYTY_SOURCE_DIR}")

# Touch pad: Kyty pad space -> host touch pad, slot map, NPS5_PAD_NET wire v1/v2 (headers only, no SDL).
add_executable(pad_touch_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PadTouchTests.cpp")
target_include_directories(pad_touch_tests PRIVATE "${KYTY_SOURCE_DIR}")

# End to end touch: SDL virtual DualSense touch pad -> event drain -> controller.cpp -> relay slot map;
# NPS5_PAD_NET listener with v1 and v2 senders over loopback.
add_executable(pad_touch_e2e_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PadTouchE2ETests.cpp")
target_link_libraries(pad_touch_e2e_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(pad_touch_e2e_tests PRIVATE ${inc_headers})

add_executable(host_input_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HostInputTests.cpp")
target_link_libraries(host_input_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(host_input_tests PRIVATE ${inc_headers})

# Motion relay helpers (hybrid/padMotion.h): conversion per controller type, rate, trace replay. SDL headers only.
add_executable(pad_motion_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PadMotionTests.cpp")
target_include_directories(pad_motion_tests PRIVATE "${KYTY_SOURCE_DIR}" ${inc_headers})
target_link_libraries(pad_motion_tests SDL3::SDL3-static)
target_compile_definitions(pad_motion_tests PRIVATE PAD_MOTION_TRACE="${KYTY_TESTS_DIR}/data/pad_motion_trace.txt")

add_executable(save_data_memory_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SaveDataMemoryTests.cpp"
)
target_link_libraries(save_data_memory_tests common fmt::fmt)
target_include_directories(save_data_memory_tests PRIVATE ${inc_headers})

add_executable(png_enc_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PngEncTests.cpp")
target_link_libraries(png_enc_tests common fmt::fmt)
target_include_directories(png_enc_tests PRIVATE ${inc_headers})

add_executable(jpeg_dec_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/JpegDecTests.cpp")
target_link_libraries(jpeg_dec_tests common fmt::fmt)
target_include_directories(jpeg_dec_tests PRIVATE ${inc_headers})

add_executable(jpeg_enc_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/JpegEncTests.cpp")
target_link_libraries(jpeg_enc_tests common fmt::fmt)
target_include_directories(jpeg_enc_tests PRIVATE ${inc_headers})

add_executable(ces_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CesTests.cpp")
target_link_libraries(ces_tests common fmt::fmt SDL3::SDL3-static)
target_include_directories(ces_tests PRIVATE ${inc_headers})

add_executable(save_data_dialog_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SaveDataDialogTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/dialog.cpp"
)
target_link_libraries(save_data_dialog_tests common fmt::fmt)
target_include_directories(save_data_dialog_tests PRIVATE ${inc_headers})

add_kyty_full_emulator_test(http_uri_parse_tests
	"${KYTY_TESTS_DIR}/HttpUriParseTests.cpp")

add_executable(rtc_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/RtcTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/libRtc.cpp"
	"${KYTY_SOURCE_DIR}/loader/symbolDatabase.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp")
target_link_libraries(rtc_tests common kyty_test_gtest)
target_include_directories(rtc_tests PRIVATE ${inc_headers})

add_executable(event_queue_lifetime_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EventQueueLifetimeTests.cpp"
	"${KYTY_SOURCE_DIR}/kernel/eventQueue.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(event_queue_lifetime_tests common fmt::fmt)
target_include_directories(event_queue_lifetime_tests PRIVATE ${inc_headers})

# Kernel event delivery semantics: kqueue-style coalescing, EV_CLEAR/EV_ONESHOT, delivery order.
add_executable(event_queue_semantics_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EventQueueSemanticsTests.cpp"
	"${KYTY_SOURCE_DIR}/kernel/eventQueue.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(event_queue_semantics_tests common fmt::fmt)
target_include_directories(event_queue_semantics_tests PRIVATE ${inc_headers})

# Service-thread priority, sched_yield and the pending-signal fast path.
add_executable(thread_service_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ThreadServiceTests.cpp"
)
target_link_libraries(thread_service_tests common)
target_include_directories(thread_service_tests PRIVATE ${inc_headers})

add_kyty_full_emulator_test(kernel_file_system_tests
	"${KYTY_TESTS_DIR}/KernelFileSystemTests.cpp")
target_link_libraries(kernel_file_system_tests ZArchive::zarchive)

add_executable(sync_on_address_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SyncOnAddressTests.cpp"
	"${KYTY_SOURCE_DIR}/kernel/syncOnAddress.cpp"
)
target_link_libraries(sync_on_address_tests common)
target_include_directories(sync_on_address_tests PRIVATE ${inc_headers})

# Kernel semaphores: queue order, counts, cancel/delete/timeout, targeted wake-ups.
add_executable(semaphore_wake_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/SemaphoreWakeTests.cpp"
	"${KYTY_SOURCE_DIR}/kernel/semaphore.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp"
)
target_link_libraries(semaphore_wake_tests common fmt::fmt)
target_include_directories(semaphore_wake_tests PRIVATE ${inc_headers})

# Kernel event flags: wait modes, clear patterns, cancel/delete, a waiter arriving during a Cancel.
add_executable(event_flag_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EventFlagTests.cpp"
	"${KYTY_SOURCE_DIR}/kernel/eventFlag.cpp"
)
target_link_libraries(event_flag_tests common fmt::fmt)
target_include_directories(event_flag_tests PRIVATE ${inc_headers})

# NPS5_CRASH_JOBDIAG: sync-event ring, fault report from synthetic memory, PC range, start delay.
add_executable(job_diag_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/JobDiagTests.cpp")
target_link_libraries(job_diag_tests common fmt::fmt)
target_include_directories(job_diag_tests PRIVATE ${inc_headers})

add_executable(image_page_table_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ImagePageTableTests.cpp"
)
target_link_libraries(image_page_table_tests common fmt::fmt)
target_include_directories(image_page_table_tests PRIVATE ${inc_headers})

add_executable(texel_image_lookup_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/TexelImageLookupTests.cpp"
)
target_link_libraries(texel_image_lookup_tests common fmt::fmt)
target_include_directories(texel_image_lookup_tests PRIVATE ${inc_headers})

add_executable(texture_set_cache_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/TextureSetCacheTests.cpp"
)
target_link_libraries(texture_set_cache_tests common fmt::fmt xxhash)
target_include_directories(texture_set_cache_tests PRIVATE ${inc_headers})

add_executable(image_cache_gc_policy_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/ImageCacheGcPolicyTests.cpp"
)
target_include_directories(image_cache_gc_policy_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(image_clear_range_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ImageClearRangeTests.cpp")
target_include_directories(image_clear_range_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_IMAGE_GPU_KEEP range arithmetic (image/keptRanges.h); no Vulkan device.
add_executable(image_gpu_keep_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ImageGpuKeepTests.cpp")
target_include_directories(image_gpu_keep_tests PRIVATE "${KYTY_SOURCE_DIR}")

# uppick4: D16 copy pair and MSAA resolve extent decisions (image/copyResolvePlan.h, header only), no GPU.
add_executable(copy_resolve_plan_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/CopyResolvePlanTests.cpp")
target_include_directories(copy_resolve_plan_tests PRIVATE "${KYTY_SOURCE_DIR}")

# Register clear decoding (imageInfo.h, KYTY_CLEAR_REGISTER_WIDE); no Vulkan device.
add_executable(clear_register_decode_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ClearRegisterDecodeTests.cpp")
target_link_libraries(clear_register_decode_tests common fmt::fmt Vulkan::Headers)
target_include_directories(clear_register_decode_tests PRIVATE ${inc_headers})

add_executable(host_input_pulse_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/HostInputPulseTests.cpp")
target_include_directories(host_input_pulse_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(present_geometry_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PresentGeometryTests.cpp")
target_include_directories(present_geometry_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(eop_timestamp_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EopTimestampTests.cpp"
)
target_include_directories(eop_timestamp_tests PRIVATE "${KYTY_SOURCE_DIR}")
if(LINUX)
	target_link_libraries(eop_timestamp_tests Threads::Threads)
endif()

add_executable(guest_tsc_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GuestTscTests.cpp")
target_include_directories(guest_tsc_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(gpu_write_ranges_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/GpuWriteRangesTests.cpp")
target_include_directories(gpu_write_ranges_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(draw_prep_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/DrawPrepTests.cpp"
)
target_include_directories(draw_prep_tests PRIVATE ${inc_headers})
# ReadSet digest certificates hash with XXH3.
target_link_libraries(draw_prep_tests xxhash)
if(LINUX)
	target_link_libraries(draw_prep_tests Threads::Threads)
endif()

# KYTY_CP_COMMIT_STATS change classes (drawPrep/changeClass.h).
add_executable(change_class_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ChangeClassTests.cpp")
target_include_directories(change_class_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_DRAW_RUN_TEXDELTA key split and record marks (drawPrep/texDelta.h).
add_executable(tex_delta_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/TexDeltaTests.cpp")
target_include_directories(tex_delta_tests PRIVATE "${KYTY_SOURCE_DIR}")
target_link_libraries(tex_delta_tests xxhash)

# KYTY_IMG_* image-side switches: parser, second-level way choice, counters (drawPrep/imgSide.h).
add_executable(img_side_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/ImgSideTests.cpp")
target_include_directories(img_side_tests PRIVATE "${KYTY_SOURCE_DIR}")

# KYTY_BK_* per-draw bookkeeping switches: parser, ready run, counters (drawPrep/bookkeep.h).
add_executable(bookkeep_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/BookkeepTests.cpp")
target_include_directories(bookkeep_tests PRIVATE "${KYTY_SOURCE_DIR}")
if(LINUX)
	target_link_libraries(bookkeep_tests Threads::Threads)
endif()

add_executable(ampr_counter_bank_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/AmprCounterBankTests.cpp"
)
target_include_directories(ampr_counter_bank_tests PRIVATE "${KYTY_SOURCE_DIR}")

# AMM submission order (libs/amprOrder.h).
add_executable(ampr_order_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/AmprOrderTests.cpp")
target_include_directories(ampr_order_tests PRIVATE "${KYTY_SOURCE_DIR}")

add_executable(occlusion_reset_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OcclusionResetTests.cpp")
target_include_directories(occlusion_reset_tests PRIVATE ${inc_headers})
target_link_libraries(occlusion_reset_tests common)
add_test(NAME occlusion_reset COMMAND $<TARGET_FILE:occlusion_reset_tests>)

add_executable(occlusion_pairs_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OcclusionPairsTests.cpp")
target_include_directories(occlusion_pairs_tests PRIVATE ${inc_headers})
add_test(NAME occlusion_pairs COMMAND $<TARGET_FILE:occlusion_pairs_tests>)

# The occlusion counter's query bookkeeping (occlusionQueryState.h): a scope left open and a full
# pool are recovered, and a re-entrant end ends one query (rocket_hourglass exit, int19).
add_executable(occlusion_query_state_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OcclusionQueryStateTests.cpp")
target_include_directories(occlusion_query_state_tests PRIVATE ${inc_headers})
add_test(NAME occlusion_query_state COMMAND $<TARGET_FILE:occlusion_query_state_tests>)

# Pure helpers of the texture/descriptor binding path; no Vulkan device is created.
add_executable(binding_path_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/BindingPathTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/descriptorSetReuse.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/pipeline/pipelineLayoutCache.cpp"
)
target_link_libraries(binding_path_tests common fmt::fmt xxhash Vulkan::Headers)
target_include_directories(binding_path_tests PRIVATE ${inc_headers})

# CP recorder command stream (renderer/commandStream.h): ring, encoder, replay and verify mode,
# without a Vulkan device (KYTY_CP_RECORDER).
add_executable(cp_recorder_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CpRecorderTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
)
target_link_libraries(cp_recorder_tests common fmt::fmt Vulkan::Headers)
target_include_directories(cp_recorder_tests PRIVATE ${inc_headers})

# The draw encode (renderer/drawEncode.h): shadow comparisons and the builder into a command-stream
# encoder, without a Vulkan device.
add_executable(draw_encode_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/DrawEncodeTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
)
target_link_libraries(draw_encode_tests common fmt::fmt Vulkan::Headers)
target_include_directories(draw_encode_tests PRIVATE ${inc_headers})

# KYTY_EMIT_SPLIT resolved draws (renderer/commandStream.h ResolvedDrawPacket): encode/expand round
# trip, the consumer's shadow and the verify model, without a device.
add_executable(emit_split_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EmitSplitTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
)
target_link_libraries(emit_split_tests common fmt::fmt Vulkan::Headers)
target_include_directories(emit_split_tests PRIVATE ${inc_headers})

# KYTY_ENC_OFFLOAD hand-over and command-stream splice (renderer/encodeOffload.h), without a device.
add_executable(encode_offload_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/EncodeOffloadTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/encodeOffload.cpp"
)
target_link_libraries(encode_offload_tests common fmt::fmt Vulkan::Headers)
target_include_directories(encode_offload_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(encode_offload_tests Threads::Threads)
endif()
if(LINUX)
	target_link_libraries(cp_recorder_tests Threads::Threads)
endif()

# P3 op stream (command_processor/cpOps.h): every op kind through the op ring, wrap-around and a
# producer/consumer thread pair, without a Vulkan device (KYTY_CP_SEQ).
add_executable(cp_sequencer_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CpSequencerTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/command_processor/cpOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
)
target_link_libraries(cp_sequencer_tests common fmt::fmt Vulkan::Headers xxhash)
target_include_directories(cp_sequencer_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(cp_sequencer_tests Threads::Threads)
endif()

# The sequencer thread's waits (KYTY_CP_SEQ_WAKE): no lost wake-up, order, stopping while it sleeps. No Vulkan device.
add_executable(cp_sequencer_wait_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/CpSequencerWaitTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/guest_gpu/command_processor/cpSequencer.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/commandStream.cpp"
)
target_link_libraries(cp_sequencer_wait_tests common fmt::fmt Vulkan::Headers xxhash)
target_include_directories(cp_sequencer_wait_tests PRIVATE ${inc_headers})
if(LINUX)
	target_link_libraries(cp_sequencer_wait_tests Threads::Threads)
endif()

add_kyty_full_emulator_test(shader_recompiler_compute_tests "${KYTY_TESTS_DIR}/ShaderRecompilerComputeTests.cpp")

set(gpu_test_generated_dir "${PROJECT_BINARY_DIR}/gpu_test_shaders")
set(gpu_test_ms_depth_source
	"${gpu_tiler_shader_dir}/gpu_test_ms_depth.comp")
set(gpu_test_ms_depth_spv
	"${gpu_test_generated_dir}/gpu_test_ms_depth.spv")
set(gpu_test_ms_depth_header
	"${gpu_test_generated_dir}/gpu_test_ms_depth_spv.h")
add_custom_command(
	OUTPUT "${gpu_test_ms_depth_header}"
	COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_test_generated_dir}"
	COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os
	        -o "${gpu_test_ms_depth_spv}" "${gpu_test_ms_depth_source}"
	COMMAND ${CMAKE_COMMAND} -DINPUT=${gpu_test_ms_depth_spv}
	        -DOUTPUT=${gpu_test_ms_depth_header} -DSYMBOL=GPU_TEST_MS_DEPTH_SPV
	        -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
	DEPENDS "${gpu_test_ms_depth_source}"
	VERBATIM
)
target_sources(shader_recompiler_compute_tests PRIVATE
	"${gpu_test_ms_depth_header}")

# Optional hardware ray tracing (study): Psr BVH conversion and ray-query kernels, and their
# standalone tests. Not linked into the emulator.
set(rt_hw_headers)
foreach(rt_hw_kernel IN ITEMS convert trace_sw trace_hw trace_hw_tri exact_test)
	set(rt_hw_source "${rt_hw_kernel}")
	set(rt_hw_flags)
	if(rt_hw_kernel STREQUAL "trace_hw_tri")
		set(rt_hw_source "trace_hw")
		set(rt_hw_flags "-DTRIANGLES")
	endif()
	string(TOUPPER "RT_PSR_${rt_hw_kernel}_SPV" rt_hw_symbol)
	set(rt_hw_spv "${gpu_test_generated_dir}/rt_psr_${rt_hw_kernel}.spv")
	set(rt_hw_header "${gpu_test_generated_dir}/rt_psr_${rt_hw_kernel}_spv.h")
	add_custom_command(
		OUTPUT "${rt_hw_header}"
		COMMAND ${CMAKE_COMMAND} -E make_directory "${gpu_test_generated_dir}"
		COMMAND "${KYTY_GLSLANG_VALIDATOR}" -V --target-env vulkan1.3 -Os ${rt_hw_flags}
		        "-I${gpu_tiler_shader_dir}" -o "${rt_hw_spv}"
		        "${gpu_tiler_shader_dir}/rt_psr_${rt_hw_source}.comp"
		COMMAND ${CMAKE_COMMAND} -DINPUT=${rt_hw_spv} -DOUTPUT=${rt_hw_header}
		        -DSYMBOL=${rt_hw_symbol} -P "${KYTY_SOURCE_DIR}/embed_spirv.cmake"
		DEPENDS "${gpu_tiler_shader_dir}/rt_psr_${rt_hw_source}.comp"
		        "${gpu_tiler_shader_dir}/rt_psr_common.inc"
		VERBATIM
	)
	list(APPEND rt_hw_headers "${rt_hw_header}")
endforeach()
add_executable(rt_hardware_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/RtHardwareTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/psrBvh.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/bvhDump.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/rt/rtAccel.cpp"
	${rt_hw_headers}
)
target_link_libraries(rt_hardware_tests common fmt::fmt Vulkan::Headers)
target_include_directories(rt_hardware_tests PRIVATE ${inc_headers}
	"${gpu_test_generated_dir}" "${KYTY_TESTS_DIR}")

add_kyty_full_emulator_test(virtual_memory_allocation_tests "${KYTY_TESTS_DIR}/VirtualMemoryAllocationTests.cpp")
add_kyty_full_emulator_test(repeat_trace_tests "${KYTY_TESTS_DIR}/RepeatTraceTests.cpp")

add_library(kyty_test_gtest STATIC EXCLUDE_FROM_ALL
	"${KYTY_THIRD_PARTY_DIR}/fmt/test/gtest/gmock-gtest-all.cc")
target_include_directories(kyty_test_gtest PUBLIC "${KYTY_THIRD_PARTY_DIR}/fmt/test/gtest")
target_sources(virtual_memory_allocation_tests PRIVATE "${KYTY_TESTS_DIR}/TrinityTests.cpp")
target_link_libraries(virtual_memory_allocation_tests kyty_test_gtest)

add_kyty_full_emulator_test(net_resolver_tests "${KYTY_TESTS_DIR}/NetResolverTests.cpp")
target_link_libraries(net_resolver_tests kyty_test_gtest)

add_executable(dlss_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/DlssTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/host_gpu/renderer/dlss.cpp")
target_link_libraries(dlss_tests common Vulkan::Headers SDL3::SDL3-static kyty_test_gtest)
target_include_directories(dlss_tests PRIVATE ${inc_headers})

add_executable(psml_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/PsmlTests.cpp"
	"${KYTY_SOURCE_DIR}/libs/libPsml.cpp"
	"${KYTY_SOURCE_DIR}/loader/symbolDatabase.cpp"
	"${KYTY_SOURCE_DIR}/loader/timer.cpp")
target_link_libraries(psml_tests common kyty_test_gtest)
target_include_directories(psml_tests PRIVATE ${inc_headers})
# Native ray tracing patch (KYTY_RT_HW, frontend/decode/RayTracingPatch.h) on a synthetic program:
# the patch and the decoder only (as lane_local_tests), so it builds on arm64 too (the full-emulator
# form did not: x86-only guest code) and runs from .nps5-check-tests.
add_executable(rt_patch_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/RtPatchTests.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/RayTracingPatch.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ExportOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ImageOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/MemoryOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ScalarAluOps.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/ShaderDecoder.cpp"
	"${KYTY_SOURCE_DIR}/graphics/shader/recompiler/frontend/decode/VectorAluOps.cpp"
)
target_link_libraries(rt_patch_tests common fmt::fmt)
target_include_directories(rt_patch_tests PRIVATE ${inc_headers})
target_compile_definitions(virtual_memory_allocation_tests PRIVATE
	KYTY_VIRTUAL_MEMORY_ALLOCATION_TESTS=1)

add_executable(gpu_blit_shader_tests EXCLUDE_FROM_ALL
	"${KYTY_TESTS_DIR}/GpuBlitShaderTests.cpp"
	"${gpu_blit_generated_dir}/gpu_mesh_indirect_spv.h")
target_link_libraries(gpu_blit_shader_tests kyty_test_gtest)
target_include_directories(gpu_blit_shader_tests PRIVATE ${inc_headers})

# These tests use exceptions.
if(NOT KYTY_CLANG_CL)
	foreach(kyty_exception_test scalar_provenance_tests lane_local_tests resource_tracking_tests shader_precompile_tests
			virtual_memory_allocation_tests shader_recompiler_compute_tests)
		target_compile_options(${kyty_exception_test} PRIVATE -fexceptions)
	endforeach()
endif()

if(BUILD_TESTING)
	add_test(NAME generate_version_sha
	         COMMAND ${CMAKE_COMMAND} -D SRC=${KYTY_SOURCE_DIR} -D GIT=${GIT_EXECUTABLE} -D REPO=${CMAKE_CURRENT_SOURCE_DIR}
	                 -P ${CMAKE_CURRENT_SOURCE_DIR}/tests/generate_version_sha_test.cmake)
	add_test(NAME emulator_user_name_cli
	         COMMAND $<TARGET_FILE:kyty_emulator> --help --user-name 1234567890123456)
	add_test(NAME emulator_user_name_too_long
	         COMMAND $<TARGET_FILE:kyty_emulator> --help --user-name 12345678901234567)
	set_tests_properties(emulator_user_name_too_long PROPERTIES WILL_FAIL TRUE)
	add_test(NAME emulator_present_mode_cli
	         COMMAND $<TARGET_FILE:kyty_emulator> --help --present-mode Immediate)
	add_test(NAME emulator_present_mode_invalid
	         COMMAND $<TARGET_FILE:kyty_emulator> --help --present-mode Invalid)
	set_tests_properties(emulator_present_mode_invalid PROPERTIES WILL_FAIL TRUE)
	add_test(NAME ime_dialog COMMAND $<TARGET_FILE:ime_dialog_tests>)
	add_test(NAME upsync2_shader_ir COMMAND $<TARGET_FILE:shader_cfg_tests> --upsync2-only)
	# KYTY_IR_LINEAR_USES (Senaxx 5145dc1f9): every test compilation with the switch off and on gives
	# the same SPIR-V word for word (KYTY_TEST_COMPARE_LINEAR_USES compiles each one both ways).
	add_test(NAME upsync2_shader_ir_linear_uses COMMAND $<TARGET_FILE:shader_cfg_tests> --upsync2-only)
	set_tests_properties(upsync2_shader_ir_linear_uses PROPERTIES
		ENVIRONMENT "KYTY_TEST_COMPARE_LINEAR_USES=1")
	add_test(NAME wave_reductions_linear_uses COMMAND $<TARGET_FILE:shader_cfg_tests> --wave-reduction-only)
	set_tests_properties(wave_reductions_linear_uses PROPERTIES
		ENVIRONMENT "KYTY_TEST_COMPARE_LINEAR_USES=1")
	add_test(NAME isa_accuracy_linear_uses COMMAND $<TARGET_FILE:shader_cfg_tests> --isa-accuracy-only)
	set_tests_properties(isa_accuracy_linear_uses PROPERTIES
		ENVIRONMENT "KYTY_TEST_COMPARE_LINEAR_USES=1")
	add_test(NAME upsync2_opcodes COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --new-opcodes-only)
	add_test(NAME shader_cfg COMMAND $<TARGET_FILE:shader_cfg_tests>)
	# KYTY_CB_SHADER_MASK_EXPORTS=1 (the preset's value): upstream 21a1346e2's compact export ordinals.
	add_test(NAME shader_cfg_cb_shader_mask_exports COMMAND $<TARGET_FILE:shader_cfg_tests>)
	set_tests_properties(shader_cfg_cb_shader_mask_exports PROPERTIES ENVIRONMENT "KYTY_CB_SHADER_MASK_EXPORTS=1")
	add_test(NAME null_texture_desc COMMAND $<TARGET_FILE:null_texture_desc_tests>)
	add_test(NAME guest_barrier_scope COMMAND $<TARGET_FILE:guest_barrier_scope_tests>)
	add_test(NAME gpu_hazard COMMAND $<TARGET_FILE:gpu_hazard_tests>)
	# Bug A: sparse residency textures grown, retired and created while dispatches sample them.
	add_test(NAME sparse_residency_stress COMMAND $<TARGET_FILE:sparse_residency_stress_tests> --iterations 400)
	add_test(NAME unused_pixel_inputs COMMAND $<TARGET_FILE:shader_cfg_tests> --unused-pixel-inputs-only)
	add_test(NAME pixel_interface COMMAND $<TARGET_FILE:shader_cfg_tests> --pixel-interface-only)
	add_test(NAME registered_shader_code_on COMMAND $<TARGET_FILE:shader_cfg_tests> --registered-shader-code-only)
	set_tests_properties(registered_shader_code_on PROPERTIES ENVIRONMENT "KYTY_REGISTERED_SHADER_CODE=1")
	add_test(NAME registered_shader_code_off COMMAND $<TARGET_FILE:shader_cfg_tests> --registered-shader-code-only)
	set_tests_properties(registered_shader_code_off PROPERTIES ENVIRONMENT "KYTY_REGISTERED_SHADER_CODE=0")
	add_test(NAME registered_shader_code_cert COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-code-cert-only)
	add_test(NAME call_split COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --call-split-only)
	add_test(NAME rt_hardware_cpu COMMAND $<TARGET_FILE:rt_hardware_tests> --cpu-only)
	add_test(NAME rt_hardware_gpu COMMAND $<TARGET_FILE:rt_hardware_tests>)
	add_test(NAME rt_patch COMMAND $<TARGET_FILE:rt_patch_tests>)
	set_tests_properties(registered_shader_code_cert PROPERTIES ENVIRONMENT "KYTY_REGISTERED_SHADER_CODE=1")
	add_test(NAME scalar_provenance COMMAND $<TARGET_FILE:scalar_provenance_tests>)
	add_test(NAME lane_local COMMAND $<TARGET_FILE:lane_local_tests>)
	add_test(NAME image_page_table COMMAND $<TARGET_FILE:image_page_table_tests>)
	add_test(NAME texel_image_lookup COMMAND $<TARGET_FILE:texel_image_lookup_tests>)
	add_test(NAME texture_set_cache COMMAND $<TARGET_FILE:texture_set_cache_tests>)
	add_test(NAME image_cache_gc_policy COMMAND $<TARGET_FILE:image_cache_gc_policy_tests>)
	add_test(NAME image_clear_range COMMAND $<TARGET_FILE:image_clear_range_tests>)
	add_test(NAME image_gpu_keep COMMAND $<TARGET_FILE:image_gpu_keep_tests>)
	add_test(NAME clear_register_decode COMMAND $<TARGET_FILE:clear_register_decode_tests>)
	add_test(NAME copy_resolve_plan COMMAND $<TARGET_FILE:copy_resolve_plan_tests>)
	add_test(NAME ampr_counter_bank COMMAND $<TARGET_FILE:ampr_counter_bank_tests>)
	add_test(NAME ampr_order COMMAND $<TARGET_FILE:ampr_order_tests>)
	add_test(NAME draw_prep COMMAND $<TARGET_FILE:draw_prep_tests>)
	add_test(NAME change_class COMMAND $<TARGET_FILE:change_class_tests>)
	add_test(NAME tex_delta COMMAND $<TARGET_FILE:tex_delta_tests>)
	add_test(NAME bookkeep COMMAND $<TARGET_FILE:bookkeep_tests>)
	add_test(NAME img_side COMMAND $<TARGET_FILE:img_side_tests>)
	add_test(NAME eop_timestamp COMMAND $<TARGET_FILE:eop_timestamp_tests>)
	add_test(NAME guest_tsc COMMAND $<TARGET_FILE:guest_tsc_tests>)
	add_test(NAME gpu_write_ranges COMMAND $<TARGET_FILE:gpu_write_ranges_tests>)
	add_test(NAME host_input_pulse COMMAND $<TARGET_FILE:host_input_pulse_tests>)
	add_test(NAME present_geometry COMMAND $<TARGET_FILE:present_geometry_tests>)
	add_test(NAME repeat_trace COMMAND $<TARGET_FILE:repeat_trace_tests>)
	add_test(NAME binding_path COMMAND $<TARGET_FILE:binding_path_tests>)
	add_test(NAME cp_recorder COMMAND $<TARGET_FILE:cp_recorder_tests>)
	add_test(NAME draw_encode COMMAND $<TARGET_FILE:draw_encode_tests>)
	add_test(NAME encode_offload COMMAND $<TARGET_FILE:encode_offload_tests>)
	add_test(NAME emit_split COMMAND $<TARGET_FILE:emit_split_tests>)
	add_test(NAME cp_sequencer COMMAND $<TARGET_FILE:cp_sequencer_tests>)
	add_test(NAME side_host_readback COMMAND $<TARGET_FILE:side_host_readback_tests>)
	add_test(NAME cp_read_site COMMAND $<TARGET_FILE:cp_read_site_tests>)
	add_test(NAME bda_fence_exact COMMAND $<TARGET_FILE:bda_fence_exact_tests> --mutants)
	add_test(NAME unmap_hot_drop COMMAND $<TARGET_FILE:unmap_hot_drop_tests>)
	add_test(NAME image_exact_lookup
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-exact-lookup-only)
	add_test(NAME image_pressure_retirement
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-pressure-retirement-only)
	add_test(NAME present_box_downscale
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --present-box-downscale-only)
	add_test(NAME range_set COMMAND $<TARGET_FILE:range_set_tests>)
	add_test(NAME image_gpu_keep_device
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-keep-only)
	add_test(NAME memory_tracker COMMAND $<TARGET_FILE:memory_tracker_tests>)
	add_test(NAME host_overwrite_discard COMMAND $<TARGET_FILE:host_overwrite_discard_tests>)
	add_test(NAME stencil_record_target COMMAND $<TARGET_FILE:stencil_record_target_tests>)
	add_test(NAME dcc_alias_exact COMMAND $<TARGET_FILE:dcc_alias_exact_tests>)
	add_test(NAME unmap_drain_precise COMMAND $<TARGET_FILE:unmap_drain_precise_tests>)
	add_test(NAME unmap_host_readback COMMAND $<TARGET_FILE:unmap_host_readback_tests>)
	add_test(NAME gather_gpu_reads COMMAND $<TARGET_FILE:gather_gpu_reads_tests>)
	add_test(NAME movie_lean COMMAND $<TARGET_FILE:movie_lean_tests>)
	add_test(NAME cert_settle COMMAND $<TARGET_FILE:cert_settle_tests>)
	add_test(NAME stream_copy_audit COMMAND $<TARGET_FILE:stream_copy_audit_tests>)
	add_test(NAME dma_prefault_extent COMMAND $<TARGET_FILE:dma_prefault_extent_tests>)
	add_test(NAME gpu_wait_sites COMMAND $<TARGET_FILE:gpu_wait_sites_tests>)
	add_test(NAME bda_lazy_settle COMMAND $<TARGET_FILE:bda_lazy_settle_tests> --model-mutants)
	add_test(NAME inplace_candidates COMMAND $<TARGET_FILE:inplace_candidates_tests>)
	add_test(NAME bda_live_windows COMMAND $<TARGET_FILE:bda_live_windows_tests>)
	add_test(NAME bda_reach COMMAND $<TARGET_FILE:bda_reach_tests>)
	add_test(NAME write_range_gather COMMAND $<TARGET_FILE:write_range_gather_tests>)
	add_test(NAME write_range_gather_ir COMMAND $<TARGET_FILE:write_range_gather_ir_tests>)
	add_test(NAME page_manager COMMAND $<TARGET_FILE:page_manager_tests>)
	if(KYTY_X86_64_V3)
		add_test(NAME build_flags COMMAND $<TARGET_FILE:build_flags_tests>)
	endif()
	add_test(NAME archive_file COMMAND $<TARGET_FILE:archive_file_tests>)
	add_test(NAME trophy_system COMMAND $<TARGET_FILE:trophy_system_tests>)
	add_test(NAME avplayer_file COMMAND $<TARGET_FILE:avplayer_file_tests>)
	add_test(NAME vdecsw COMMAND $<TARGET_FILE:vdecsw_tests>)
	add_test(NAME bit_array COMMAND $<TARGET_FILE:bit_array_tests>)
	add_test(NAME f32_flush_selftest COMMAND $<TARGET_FILE:f32_flush_selftest_tests>)
	add_test(NAME hang_watchdog COMMAND $<TARGET_FILE:hang_watchdog_tests>)
	add_test(NAME compile_watch COMMAND $<TARGET_FILE:compile_watch_tests>)
	add_test(NAME kyty_events COMMAND $<TARGET_FILE:kyty_events_tests>)
	add_test(NAME hang_watchdog_fire COMMAND $<TARGET_FILE:hang_watchdog_tests> --fire)
	add_test(NAME hang_watchdog_fatal_shutdown COMMAND $<TARGET_FILE:hang_watchdog_tests> --fatal-shutdown)
	set_tests_properties(hang_watchdog_fire hang_watchdog_fatal_shutdown PROPERTIES TIMEOUT 15)
	add_test(NAME profiler_counters COMMAND $<TARGET_FILE:profiler_counter_tests>)
	add_test(NAME core_budget COMMAND $<TARGET_FILE:core_budget_tests>)
	add_test(NAME cpu_placement COMMAND $<TARGET_FILE:cpu_placement_tests>)
	if(WIN32)
		add_test(NAME process_heap COMMAND $<TARGET_FILE:process_heap_tests>)
		add_test(NAME process_heap_segment COMMAND $<TARGET_FILE:process_heap_segment_tests>)
	endif()
	add_test(NAME cpu_placement_recorder COMMAND $<TARGET_FILE:cpu_placement_tests> --mode cp+recorder)
	add_test(NAME cpu_placement_vcache_sets COMMAND $<TARGET_FILE:cpu_placement_tests> --vcache sets)
	add_test(NAME cpu_placement_vcache_affinity
	         COMMAND $<TARGET_FILE:cpu_placement_tests> --vcache affinity)
	add_test(NAME cpu_placement_vcache_pending
	         COMMAND $<TARGET_FILE:cpu_placement_tests> --vcache pending)
	add_test(NAME live_switch COMMAND $<TARGET_FILE:live_switch_tests>)
	add_test(NAME stream_copy_memo COMMAND $<TARGET_FILE:stream_copy_memo_tests>)
	add_test(NAME pipeline_cache_mapped_file COMMAND $<TARGET_FILE:pipeline_cache_mapped_file_tests>)
	add_test(NAME guest_probe_retire COMMAND $<TARGET_FILE:guest_probe_tests>)
	add_test(NAME guest_probe_shared COMMAND $<TARGET_FILE:guest_probe_tests> --shared)
	add_test(NAME guest_probe_equals COMMAND $<TARGET_FILE:guest_probe_tests> --equals)
	set_tests_properties(guest_probe_retire guest_probe_shared guest_probe_equals PROPERTIES TIMEOUT 60)
	add_test(NAME lod_stats_report COMMAND $<TARGET_FILE:lod_stats_report_tests>)
	add_test(NAME game_patch_filter COMMAND $<TARGET_FILE:game_patch_filter_tests>)
	add_test(NAME u59_preset COMMAND $<TARGET_FILE:u59_preset_tests>)
	add_test(NAME shader_codegen
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --codegen-only)
	add_test(NAME lod_stats_codegen
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --lod-stats-codegen-only)
	# KYTY_EQAA_MIXED: per-pixel copies of pixel shaders that read SampleId (pixelRateVariant.h).
	add_test(NAME pixel_rate_variant
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --pixel-rate-only)
	# Bindless images: a T# read from a descriptor heap at a key loaded per lane (Miles' RT kernels).
	add_test(NAME bindless_codegen
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bindless-codegen-only)
	add_test(NAME gi_probe_codegen
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gi-probe-codegen-only)
	add_test(NAME gi_probe
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gi-probe-only)
	# S_MEMREALTIME reads the host GPU clock (KYTY_REALTIME_CLOCK): codegen and a timed GPU wait.
	add_test(NAME s_memrealtime_clock
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --s-memrealtime-only)
	# KYTY_DISPATCHER_CAP: an endless loop in a dispatcher-fallback shader ends on the GPU.
	add_test(NAME dispatcher_cap
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --dispatcher-cap-only)
	# KYTY_WAVE32_CLUSTERS: where wave32 programs keep their own 32 lanes of a wider host subgroup
	# (AMD vertex/mesh/pixel), and the shader and wave-branch cases with the cluster code forced on (the
	# wave-reduction codegen checks expect native reductions, which clusters replace by the scan).
	add_test(NAME wave32_clusters
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --wave32-clusters-only)
	add_test(NAME wave32_clusters_shader_cases
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --shader-cases-only)
	add_test(NAME wave32_clusters_wave_branch
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --wave-branch-only)
	set_tests_properties(wave32_clusters_shader_cases wave32_clusters_wave_branch PROPERTIES ENVIRONMENT "KYTY_WAVE32_CLUSTERS=force")
	# Buffer ADD_TID in vertex and pixel shaders (wave64, wave32, wave32 clusters): codegen only.
	add_test(NAME graphics_buffer_add_tid
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --graphics-add-tid-only)
	# KYTY_SPEC_UNMAPPED_NULL: garbage V#s with unmapped bases specialize as one null permutation.
	add_test(NAME unmapped_buffer_null
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --unmapped-buffer-null-only)
	# KYTY_LDS_DEVICE_BUFFER: compute LDS above the device limit (48 KiB in some Astro Bot shaders,
	# 32 KiB on AMD) in a device buffer. The 48 KiB exchange natively, through the AMD limit
	# (KYTY_LDS_LIMIT_OVERRIDE) and forced, in the harness and the renderer; and every shader case
	# with its LDS forced into the buffer.
	add_test(NAME lds_device_buffer
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --lds-device-buffer-only)
	add_test(NAME lds_device_buffer_shader_cases
	         COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --shader-cases-only)
	set_tests_properties(lds_device_buffer_shader_cases PROPERTIES ENVIRONMENT "KYTY_LDS_DEVICE_BUFFER=force")
	add_test(NAME lru_cache COMMAND $<TARGET_FILE:lru_cache_tests>)
	add_test(NAME spirv_local_arrays COMMAND $<TARGET_FILE:spirv_local_arrays_tests>)
	add_test(NAME spirv_cache_salt COMMAND $<TARGET_FILE:spirv_cache_salt_tests>)
	add_test(NAME pipeline_compile_queue COMMAND $<TARGET_FILE:pipeline_compile_queue_tests>)
	add_test(NAME rt_session COMMAND $<TARGET_FILE:rt_session_tests>)
	add_test(NAME thread_qos_math COMMAND $<TARGET_FILE:thread_qos_tests> --math)
	add_test(NAME thread_qos_off COMMAND $<TARGET_FILE:thread_qos_tests> 0)
	add_test(NAME thread_qos_qos COMMAND $<TARGET_FILE:thread_qos_tests> 1)
	add_test(NAME thread_qos_rt COMMAND $<TARGET_FILE:thread_qos_tests> 2)
	add_test(NAME thread_qos_killed COMMAND $<TARGET_FILE:thread_qos_tests> 0)
	add_test(NAME thread_qos_group_off COMMAND $<TARGET_FILE:thread_qos_tests> 2 PRESENT)
	set_tests_properties(thread_qos_qos PROPERTIES ENVIRONMENT "NPS5_QOS_GPU=qos")
	set_tests_properties(thread_qos_rt PROPERTIES ENVIRONMENT "NPS5_QOS_GPU=rt")
	set_tests_properties(thread_qos_killed PROPERTIES ENVIRONMENT "NPS5_QOS_GPU=rt;NPS5_THREAD_QOS=0")
	set_tests_properties(thread_qos_group_off PROPERTIES ENVIRONMENT "NPS5_QOS_GPU=rt;NPS5_QOS_GPU_PRESENT=0")
	add_test(NAME shader_code_snapshot COMMAND $<TARGET_FILE:shader_code_snapshot_tests>)
	add_test(NAME shader_precompile COMMAND $<TARGET_FILE:shader_precompile_tests>)
	set_tests_properties(shader_precompile PROPERTIES TIMEOUT 60)
	set_tests_properties(pipeline_compile_queue PROPERTIES TIMEOUT 30)
	add_test(NAME pipeline_fast_first COMMAND $<TARGET_FILE:pipeline_fast_first_tests>)
	set_tests_properties(pipeline_fast_first PROPERTIES TIMEOUT 60)
	add_test(NAME pipeline_list COMMAND $<TARGET_FILE:pipeline_list_tests>)
	add_test(NAME generated_stage COMMAND $<TARGET_FILE:generated_stage_tests>)
	add_test(NAME pipeline_predict COMMAND $<TARGET_FILE:pipeline_predict_tests>)
	add_test(NAME pipeline_list_programs COMMAND $<TARGET_FILE:pipeline_list_programs_tests>)
	add_test(NAME pipeline_ue5warm COMMAND $<TARGET_FILE:pipeline_ue5warm_tests>)
	add_test(NAME list_probe COMMAND $<TARGET_FILE:list_probe_tests>)
	set_tests_properties(list_probe PROPERTIES TIMEOUT 60)
	set_tests_properties(pipeline_ue5warm PROPERTIES TIMEOUT 60)
	add_test(NAME ue5_code_warm COMMAND $<TARGET_FILE:ue5_code_warm_tests>)
	set_tests_properties(ue5_code_warm PROPERTIES TIMEOUT 60)
	add_test(NAME ue5_bridge COMMAND $<TARGET_FILE:ue5_bridge_tests>)
	set_tests_properties(ue5_bridge PROPERTIES TIMEOUT 60)
	set_tests_properties(pipeline_list PROPERTIES TIMEOUT 60)
	add_test(NAME pipeline_list_game_files COMMAND $<TARGET_FILE:pipeline_list_game_files_tests>)
	set_tests_properties(pipeline_list_game_files PROPERTIES TIMEOUT 60)
	add_test(NAME cpu_check COMMAND $<TARGET_FILE:cpu_check_tests>)
	if(WIN32)
		# Runs on a CPU with x86-64-v3 (every PC that runs the emulator's guest code natively).
		add_test(NAME cpu_check_startup_pass COMMAND $<TARGET_FILE:cpu_check_startup_tests>)
		set_tests_properties(cpu_check_startup_pass PROPERTIES TIMEOUT 30
			ENVIRONMENT "KYTY_TEST_CPU_CHECK=" PASS_REGULAR_EXPRESSION "static initializer ran[\r\n]+main ran")
		# The failure path: the message on standard error (a pipe here, so no message box), exit
		# code 3, and neither the static initializer nor main has run.
		add_test(NAME cpu_check_startup_fail COMMAND ${CMAKE_COMMAND} -DPROGRAM=$<TARGET_FILE:cpu_check_startup_tests>
			-P "${KYTY_TESTS_DIR}/CpuCheckStartupFail.cmake")
		set_tests_properties(cpu_check_startup_fail PROPERTIES TIMEOUT 30)
	endif()
	add_test(NAME pipeline_snapshot COMMAND $<TARGET_FILE:pipeline_snapshot_tests>)
	set_tests_properties(pipeline_snapshot PROPERTIES TIMEOUT 30)
	# KYTY_PIPELINE_JOURNAL: a recording run, then a run that rebuilds the journaled pipelines at
	# start-up (forced: tests have no driver cache) and must rebuild every record exactly and find
	# every pipeline it creates in the journal (KYTY_PIPELINE_JOURNAL_VERIFY=2).
	add_test(NAME pipeline_journal_clean COMMAND ${CMAKE_COMMAND} -E rm -f pipeline-journal-test.pipelines
		pipeline-journal-test.shaders)
	set_tests_properties(pipeline_journal_clean PROPERTIES FIXTURES_SETUP pipeline_journal_files)
	set(kyty_pipeline_journal_env "KYTY_PIPELINE_FAST_FIRST=1;KYTY_PIPELINE_JOURNAL=1;KYTY_PIPELINE_JOURNAL_PATH=pipeline-journal-test.pipelines;KYTY_SHADER_PRECOMPILE=1;KYTY_SHADER_PRECOMPILE_PATH=pipeline-journal-test.shaders;KYTY_PIPELINE_PREWARM_COMPUTE=1;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_VERIFY=exit;KYTY_PIPELINE_COLD_SALT=133")
	add_test(NAME pipeline_journal_record COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(pipeline_journal_record PROPERTIES
		FIXTURES_REQUIRED pipeline_journal_files FIXTURES_SETUP pipeline_journal_recorded
		ENVIRONMENT "${kyty_pipeline_journal_env}" TIMEOUT 180)
	add_test(NAME pipeline_journal_replay COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(pipeline_journal_replay PROPERTIES
		FIXTURES_REQUIRED "pipeline_journal_files;pipeline_journal_recorded"
		ENVIRONMENT "${kyty_pipeline_journal_env};KYTY_PIPELINE_KNOWN=1;KYTY_PIPELINE_JOURNAL_FORCE=1;KYTY_PIPELINE_JOURNAL_WAIT=1;KYTY_SHADER_PRECOMPILE_WAIT=1;KYTY_PIPELINE_JOURNAL_VERIFY=2"
		TIMEOUT 180)
	add_test(NAME pipeline_fast_first_rendering COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(pipeline_fast_first_rendering PROPERTIES
		ENVIRONMENT "KYTY_PIPELINE_FAST_FIRST=1;KYTY_PIPELINE_FAST_FIRST_PROBE=0;KYTY_PIPELINE_FAST_FIRST_RETIRE_S=1;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_VERIFY=exit;KYTY_PIPELINE_COLD_SALT=130"
		TIMEOUT 180)
	add_test(NAME pipeline_fast_first_draw_run COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(pipeline_fast_first_draw_run PROPERTIES
		ENVIRONMENT "KYTY_PIPELINE_FAST_FIRST=1;KYTY_DRAW_RUN=exit;KYTY_PIPELINE_COLD_SALT=131"
		TIMEOUT 180)
	add_test(NAME pipeline_prefetch_rendering COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(pipeline_prefetch_rendering PROPERTIES
		ENVIRONMENT "KYTY_PIPELINE_PREFETCH=1;KYTY_PIPELINE_PREFETCH_THREADS=2;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_VERIFY=exit;KYTY_PIPELINE_COLD_SALT=127"
		TIMEOUT 180)
	add_test(NAME pipeline_prefetch_programs COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(pipeline_prefetch_programs PROPERTIES
		ENVIRONMENT "KYTY_PIPELINE_PREFETCH=1;KYTY_PIPELINE_PREFETCH_PROGRAMS=1;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_VERIFY=exit;KYTY_PIPELINE_COLD_SALT=129"
		TIMEOUT 180)
	add_test(NAME pipeline_prefetch_draw_run COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(pipeline_prefetch_draw_run PROPERTIES
		ENVIRONMENT "KYTY_PIPELINE_PREFETCH=1;KYTY_DRAW_RUN=exit;KYTY_PIPELINE_COLD_SALT=128"
		TIMEOUT 180)
	add_test(NAME vram_budget COMMAND $<TARGET_FILE:vram_budget_tests>)
	add_test(NAME exit_program_flush COMMAND $<TARGET_FILE:exit_program_flush_tests>)
	add_test(NAME prepare_card_note COMMAND $<TARGET_FILE:prepare_card_note_tests>)
	add_test(NAME footprint_governor COMMAND $<TARGET_FILE:footprint_governor_tests>)
	add_test(NAME compressed_count COMMAND $<TARGET_FILE:compressed_count_tests>)
	add_test(NAME level_release COMMAND $<TARGET_FILE:level_release_tests>)
	add_test(NAME device_compat COMMAND $<TARGET_FILE:device_compat_tests>)
	add_test(NAME common COMMAND $<TARGET_FILE:common_tests>)
	# Upstream's gtest targets (not registered upstream; built by name here).
	add_test(NAME dlss COMMAND $<TARGET_FILE:dlss_tests>)
	add_test(NAME net_resolver COMMAND $<TARGET_FILE:net_resolver_tests>)
	add_test(NAME gpu_blit_shader COMMAND $<TARGET_FILE:gpu_blit_shader_tests>)
	add_test(NAME shader_vertex_metadata COMMAND $<TARGET_FILE:shader_vertex_metadata_tests>)
	add_test(NAME resource_materialization COMMAND $<TARGET_FILE:resource_materialization_tests>)
	add_test(NAME resource_tracking COMMAND $<TARGET_FILE:resource_tracking_tests>)
	add_test(NAME event_queue_lifetime COMMAND $<TARGET_FILE:event_queue_lifetime_tests>)
	add_test(NAME event_queue_semantics COMMAND $<TARGET_FILE:event_queue_semantics_tests>)
	add_test(NAME thread_service COMMAND $<TARGET_FILE:thread_service_tests>)
	add_test(NAME kernel_file_system COMMAND $<TARGET_FILE:kernel_file_system_tests>)
	add_test(NAME sync_on_address COMMAND $<TARGET_FILE:sync_on_address_tests>)
	add_test(NAME semaphore_wake COMMAND $<TARGET_FILE:semaphore_wake_tests>)
	add_test(NAME event_flag COMMAND $<TARGET_FILE:event_flag_tests>)
	add_test(NAME job_diag COMMAND $<TARGET_FILE:job_diag_tests>)
	add_test(NAME audio_out2_port COMMAND $<TARGET_FILE:audio_out2_port_tests>)
	add_test(NAME audio_diag COMMAND $<TARGET_FILE:audio_diag_tests>)
	add_test(NAME audio_mix COMMAND $<TARGET_FILE:audio_mix_tests>)
	add_test(NAME audio_out_timing COMMAND $<TARGET_FILE:audio_out_timing_tests>)
	add_test(NAME ngs2_sampler COMMAND $<TARGET_FILE:ngs2_sampler_tests>)
	add_test(NAME ajm_defer COMMAND $<TARGET_FILE:ajm_defer_tests>)
	add_test(NAME audio_propagation COMMAND $<TARGET_FILE:audio_propagation_tests>)
	add_test(NAME unresolved_import_log COMMAND $<TARGET_FILE:unresolved_import_log_tests>)
	add_test(NAME ajm_resample COMMAND $<TARGET_FILE:ajm_resample_tests>)
	add_test(NAME pad_haptics COMMAND $<TARGET_FILE:pad_haptics_tests>)
	add_test(NAME controller_settings COMMAND $<TARGET_FILE:controller_settings_tests>)
	add_test(NAME controller_settings_coalesce COMMAND $<TARGET_FILE:controller_settings_tests>)
	set_tests_properties(controller_settings_coalesce PROPERTIES ENVIRONMENT "KYTY_PAD_STATE_COALESCE=1")
	add_test(NAME host_input COMMAND $<TARGET_FILE:host_input_tests>)
	add_test(NAME pad_motion COMMAND $<TARGET_FILE:pad_motion_tests>)
	add_test(NAME save_data_memory COMMAND $<TARGET_FILE:save_data_memory_tests>)
	add_test(NAME png_enc COMMAND $<TARGET_FILE:png_enc_tests>)
	add_test(NAME jpeg_dec COMMAND $<TARGET_FILE:jpeg_dec_tests>)
	add_test(NAME jpeg_enc COMMAND $<TARGET_FILE:jpeg_enc_tests>)
	add_test(NAME ces COMMAND $<TARGET_FILE:ces_tests>)
	add_test(NAME save_data_dialog COMMAND $<TARGET_FILE:save_data_dialog_tests>)
	add_test(NAME http_uri_parse COMMAND $<TARGET_FILE:http_uri_parse_tests>)
	add_test(NAME rtc COMMAND $<TARGET_FILE:rtc_tests>)
	add_test(NAME shader_recompiler_compute COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	add_test(NAME shader_recompiler_tessellation
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --tessellation-only)
	add_test(NAME shader_recompiler_relaxed_float
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --relaxed-float-only)
	add_test(NAME shader_recompiler_cmp_u_f16
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cmp-u-f16-only)
	add_test(NAME shader_recompiler_vop3_conversions
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --vop3-conversions-only)
	add_test(NAME shader_recompiler_quadmask
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --quadmask-only)
	add_test(NAME shader_recompiler_integer16_ternary
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --integer16-ternary-only)
	add_test(NAME shader_recompiler_mad_u16
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mad-u16-only)
	add_test(NAME shader_recompiler_mul_hi24
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mul-hi24-only)
	add_test(NAME shader_recompiler_alignbyte
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --alignbyte-only)
	add_test(NAME graphics_pipeline_rasterization
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --polygon-mode-only)
	# KYTY_SKIP_INACTIVE_PS (upstream 6956b454f): a stale PS whose exports are all disabled.
	add_test(NAME graphics_pipeline_rasterization_skip_inactive_ps
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --polygon-mode-only)
	set_tests_properties(graphics_pipeline_rasterization_skip_inactive_ps PROPERTIES
		ENVIRONMENT "KYTY_SKIP_INACTIVE_PS=1")
	# KYTY_BLEND_ALPHA_REMAP (upstream 0bef3fc0d, 94e7d239d, 96011cc5c): logical alpha from the
	# second blend source, opt-in here.
	add_test(NAME graphics_pipeline_rasterization_blend_alpha_remap
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --polygon-mode-only)
	set_tests_properties(graphics_pipeline_rasterization_blend_alpha_remap PROPERTIES
		ENVIRONMENT "KYTY_BLEND_ALPHA_REMAP=1")
	add_test(NAME graphics_draw_offsets
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-offset-only)
	add_test(NAME guest_stack_exit
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests> --guest-stack-exit-only)
	add_test(NAME virtual_memory_allocation
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests>)
	# Guest FP environment (upstream f399d4818): fibers start with the console's MXCSR and carry
	# their own across switches.
	add_test(NAME guest_fp_env_fibers
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests> --fiber-fp-env-only)
	if(WIN32)
		add_test(NAME virtual_memory_allocation_lazy_backing
			COMMAND $<TARGET_FILE:virtual_memory_allocation_tests>)
		set_tests_properties(virtual_memory_allocation_lazy_backing PROPERTIES
			ENVIRONMENT "KYTY_GUEST_BACKING_LAZY_COMMIT=1")
		add_test(NAME virtual_memory_allocation_lazy_zero
			COMMAND $<TARGET_FILE:virtual_memory_allocation_tests>)
		set_tests_properties(virtual_memory_allocation_lazy_zero PROPERTIES
			ENVIRONMENT "KYTY_GUEST_BACKING_LAZY_COMMIT=1;KYTY_GUEST_BACKING_LAZY_ZERO=1")
	endif()
	# KYTY_CLAMP_RANGE_MEMO: verify mode and off.
	add_test(NAME virtual_memory_allocation_clamp_memo_verify
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests>)
	set_tests_properties(virtual_memory_allocation_clamp_memo_verify PROPERTIES
		ENVIRONMENT "KYTY_CLAMP_RANGE_MEMO_VERIFY=exit")
	add_test(NAME virtual_memory_allocation_clamp_memo_off
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests>)
	set_tests_properties(virtual_memory_allocation_clamp_memo_off PROPERTIES
		ENVIRONMENT "KYTY_CLAMP_RANGE_MEMO=0")
	add_test(NAME trinity_mode
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests> --trinity-only)
	add_test(NAME psml COMMAND $<TARGET_FILE:psml_tests>)
	# Experimental Pro mode: the PSSR host pass and the Trinity BVH8/BVH stack instructions on the GPU.
	add_test(NAME pssr COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --pssr-only)
	add_test(NAME trinity_ray_tracing
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --trinity-rt-only)
	add_test(NAME guest_red_zone_patcher
		COMMAND $<TARGET_FILE:virtual_memory_allocation_tests> --red-zone-patcher-only)
	add_test(NAME command_scheduler_timeline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --scheduler-only)
	# Draw-path pops that wait for the priority runner again, and the runner wait's spin.
	add_test(NAME command_scheduler_ready_ops_wait
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --scheduler-only)
	set_tests_properties(command_scheduler_ready_ops_wait PROPERTIES
		ENVIRONMENT "KYTY_PENDING_OPS_NOWAIT=0")
	# KYTY_GPU_OP_PROFILE_STAMPS: a per-op capture and a pass-stamp capture of the same work.
	add_test(NAME gpu_op_profiler_stamps
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-op-profile-only)
	add_test(NAME command_scheduler_priority_spin
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --scheduler-only)
	set_tests_properties(command_scheduler_priority_spin PROPERTIES
		ENVIRONMENT "KYTY_PRIORITY_WAIT_SPIN_US=500")
	add_test(NAME stream_buffer_ring
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --stream-buffer-only)
	# KYTY_OCCLUSION_BATCH: the batch reduction shader against the per-dump reduction, and the
	# scheduler's pre-submit hook it flushes from.
	add_test(NAME occlusion_batch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --occlusion-batch-only)
	add_test(NAME stream_buffer_ring_small_upload
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --stream-buffer-only)
	set_tests_properties(stream_buffer_ring_small_upload PROPERTIES
		ENVIRONMENT "KYTY_RAM_SMALL_UPLOAD_RING=1")
	add_test(NAME stream_buffer_ring_small_upload_queued
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --stream-buffer-only)
	set_tests_properties(stream_buffer_ring_small_upload_queued PROPERTIES
		ENVIRONMENT "KYTY_RAM_SMALL_UPLOAD_RING=1;KYTY_SUBMISSION_MODE=queued;KYTY_SUBMISSION_COALESCE=1")
	add_test(NAME gpu_command_lane
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-command-lane-only)
	add_test(NAME pm4_context_state
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --context-state-only)
	add_test(NAME gpu_tiler
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-tiler-only)
	# KYTY_TILER_CAS: the same GPU/CPU tiler parity with 8- and 16-bit elements merged by a
	# compare-and-swap loop instead of atomicAnd + atomicOr.
	add_test(NAME gpu_tiler_cas
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-tiler-only)
	set_tests_properties(gpu_tiler_cas PROPERTIES ENVIRONMENT "KYTY_TILER_CAS=1")
	add_test(NAME tiler_scratch_hold
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --tiler-scratch-hold-only)
	add_test(NAME tile_layout
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --tile-layout-only)
	add_test(NAME image_transfer_layout
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-layout-only)

	add_test(NAME texture_cache_layered_image
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --layered-image-only)
	add_test(NAME host_image_allocation
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --host-image-allocation-only)
	add_test(NAME texture_cache_image_views
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-view-cache-only)
	add_test(NAME texture_cache_storage_sampled
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --storage-sampled-only)
	add_test(NAME texture_cache_depth_readback
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --depth-readback-only)
	add_test(NAME compute_meta_clear_classification
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --compute-meta-clear-only)
	add_test(NAME cpu_copy_page_skip_ranges
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-cache-range-only)
	add_test(NAME cpu_copy_page_skip_alias_bytes
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --alias-bytes-only)
	add_test(NAME cpu_copy_page_skip_dirty_gc
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-cache-gc-only)
	set_tests_properties(cpu_copy_page_skip_ranges cpu_copy_page_skip_alias_bytes cpu_copy_page_skip_dirty_gc
		PROPERTIES ENVIRONMENT "KYTY_CPU_COPY_PAGE_SKIP=1")
	add_test(NAME buffer_cache_dirty_gc
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-cache-gc-only)
	add_test(NAME draw_prep_code_cert
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-code-cert-only)
	add_test(NAME draw_prep_code_cert_bytes
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-code-cert-only)
	set_tests_properties(draw_prep_code_cert_bytes PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP_CODE_DIGEST=0")
	# KYTY_BUFFER_RANGE_MEMO and KYTY_HOT_PAGE_CHECK_LIMIT: default, verify mode, both off.
	add_test(NAME buffer_range_memo
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	add_test(NAME buffer_range_memo_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	set_tests_properties(buffer_range_memo_verify PROPERTIES
		ENVIRONMENT "KYTY_BUFFER_RANGE_MEMO_VERIFY=exit")
	add_test(NAME buffer_range_memo_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	set_tests_properties(buffer_range_memo_off PROPERTIES
		ENVIRONMENT "KYTY_BUFFER_RANGE_MEMO=0;KYTY_HOT_PAGE_CHECK_LIMIT=0")
	# KYTY_BUFFER_DIRTY_QUERY_COMBINED=0: the small-read decision from the two separate queries.
	add_test(NAME buffer_range_memo_separate_queries
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	set_tests_properties(buffer_range_memo_separate_queries PROPERTIES
		ENVIRONMENT "KYTY_BUFFER_RANGE_MEMO=0;KYTY_BUFFER_DIRTY_QUERY_COMBINED=0;KYTY_TRACKER_RELAXED_QUERIES=0")
	# KYTY_TRACKER_RELAXED_QUERIES: verify mode (every lock-free answer checked against the locked
	# queries), and the locked queries with the range memo.
	add_test(NAME buffer_range_memo_relaxed_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	set_tests_properties(buffer_range_memo_relaxed_verify PROPERTIES
		ENVIRONMENT "KYTY_TRACKER_RELAXED_VERIFY=exit")
	add_test(NAME buffer_range_memo_locked_queries
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-range-memo-only)
	set_tests_properties(buffer_range_memo_locked_queries PROPERTIES
		ENVIRONMENT "KYTY_TRACKER_RELAXED_QUERIES=0")
	# KYTY_BDA_SYNC_EPOCH: default, with incremental synchronization (as the product runs), verify
	# mode (it needs the fault epoch of incremental synchronization), off.
	add_test(NAME bda_sync_epoch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	add_test(NAME bda_sync_epoch_incremental
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_epoch_incremental PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1")
	add_test(NAME bda_sync_epoch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_epoch_verify PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1;KYTY_BDA_SYNC_EPOCH_VERIFY=exit")
	add_test(NAME bda_sync_epoch_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_epoch_off PROPERTIES
		ENVIRONMENT "KYTY_BDA_SYNC_EPOCH=0")
	# KYTY_BDA_SYNC_PER_SUBMISSION (the check turns it on itself): plain and incremental passes.
	add_test(NAME bda_sync_per_submission
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-per-submission-only)
	add_test(NAME bda_sync_per_submission_incremental
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-per-submission-only)
	set_tests_properties(bda_sync_per_submission_incremental PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1")
	# KYTY_BDA_ACCESS_TAGS (the check sets the codegen option and the live policy itself): plain and
	# incremental passes.
	add_test(NAME bda_access_tags
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-access-tags-only)
	add_test(NAME bda_access_tags_incremental
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-access-tags-only)
	set_tests_properties(bda_access_tags_incremental PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1")
	add_test(NAME bda_access_tags_shader
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-access-tags-shader-only)
	# KYTY_BDA_LIVE_PAGES (the check sets the variable for the device and switches the policy itself):
	# page-table state machine with a shader read through a redirected entry, plain and incremental
	# passes.
	add_test(NAME bda_live_pages
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-live-pages-only)
	add_test(NAME bda_live_pages_incremental
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-live-pages-only)
	set_tests_properties(bda_live_pages_incremental PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1")
	# Written uploads staged in a reservation of the staging ring (KYTY_RENDERER_BATCH=1): the restore
	# of a redirected page must not write its page-table entries into that reservation (step 12).
	add_test(NAME bda_live_pages_batch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-live-pages-only)
	set_tests_properties(bda_live_pages_batch PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1;KYTY_RENDERER_BATCH=1")
	# KYTY_BDA_DIRTY_LOG (with incremental BDA synchronization): verify mode and off.
	add_test(NAME bda_sync_dirty_log_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_dirty_log_verify PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1;KYTY_BDA_DIRTY_LOG_VERIFY=exit;KYTY_BDA_HOT_SYNC_VERIFY=exit")
	add_test(NAME bda_sync_dirty_log_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_dirty_log_off PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1;KYTY_BDA_DIRTY_LOG=0")
	# KYTY_BDA_REGISTER_LOG: the pass after a new buffer synchronizes it from the log (verified).
	add_test(NAME bda_sync_register_log_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-sync-epoch-only)
	set_tests_properties(bda_sync_register_log_verify PROPERTIES
		ENVIRONMENT "KYTY_BDA_INCREMENTAL_SYNC=1;KYTY_BDA_REGISTER_LOG=1;KYTY_BDA_DIRTY_LOG_VERIFY=exit;KYTY_BDA_HOT_SYNC_VERIFY=exit")
	# KYTY_BINDING_EPOCH_MEMO: default, verify mode, off, and off through KYTY_SYNC_EPOCH=0.
	add_test(NAME binding_epoch_memo
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	add_test(NAME binding_epoch_memo_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	set_tests_properties(binding_epoch_memo_verify PROPERTIES
		ENVIRONMENT "KYTY_BINDING_EPOCH_MEMO_VERIFY=exit")
	add_test(NAME binding_epoch_memo_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	set_tests_properties(binding_epoch_memo_off PROPERTIES
		ENVIRONMENT "KYTY_BINDING_EPOCH_MEMO=0")
	add_test(NAME binding_epoch_memo_no_sync_epoch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	set_tests_properties(binding_epoch_memo_no_sync_epoch PROPERTIES
		ENVIRONMENT "KYTY_SYNC_EPOCH=0")
	add_test(NAME binding_epoch_memo_cross_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	set_tests_properties(binding_epoch_memo_cross_off PROPERTIES
		ENVIRONMENT "KYTY_BINDING_MEMO_CROSS_EPOCH=0")
	add_test(NAME binding_epoch_memo_touch_lean
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-epoch-memo-only)
	set_tests_properties(binding_epoch_memo_touch_lean PROPERTIES
		ENVIRONMENT "KYTY_BINDING_MEMO_TOUCH=1;KYTY_BINDING_LEAN_MISS=1")
	# KYTY_BINDING_MEMO_TOUCH / KYTY_BINDING_LEAN_MISS (live): default table, the bindslots table,
	# and with the memo's verify mode.
	add_test(NAME binding_memo_lookup
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-memo-lookup-only)
	add_test(NAME binding_memo_lookup_bindslots
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-memo-lookup-only)
	set_tests_properties(binding_memo_lookup_bindslots PROPERTIES
		ENVIRONMENT "KYTY_CP_COMMIT=bindslots")
	add_test(NAME binding_memo_lookup_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --binding-memo-lookup-only)
	set_tests_properties(binding_memo_lookup_verify PROPERTIES
		ENVIRONMENT "KYTY_BINDING_EPOCH_MEMO_VERIFY=exit")
	# KYTY_WRITTEN_SYNC_SKIP: default, verify mode, off.
	add_test(NAME written_sync_skip
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --written-sync-skip-only)
	add_test(NAME written_sync_skip_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --written-sync-skip-only)
	set_tests_properties(written_sync_skip_verify PROPERTIES
		ENVIRONMENT "KYTY_WRITTEN_SYNC_SKIP_VERIFY=exit")
	add_test(NAME written_sync_skip_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --written-sync-skip-only)
	set_tests_properties(written_sync_skip_off PROPERTIES
		ENVIRONMENT "KYTY_WRITTEN_SYNC_SKIP=0")
	# KYTY_FALSE_SHARING_WRITES: off (default), on, on with the verify mode.
	add_test(NAME false_sharing_writes_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --false-sharing-writes-only)
	add_test(NAME false_sharing_writes
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --false-sharing-writes-only)
	set_tests_properties(false_sharing_writes PROPERTIES
		ENVIRONMENT "KYTY_FALSE_SHARING_WRITES=1")
	add_test(NAME false_sharing_writes_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --false-sharing-writes-only)
	set_tests_properties(false_sharing_writes_verify PROPERTIES
		ENVIRONMENT "KYTY_FALSE_SHARING_WRITES=1;KYTY_FALSE_SHARING_WRITES_VERIFY=1")
	# KYTY_UPLOAD_DEDUP_TABLE: off (default, the site's last upload only) and on.
	add_test(NAME shader_upload_dedup
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --shader-upload-dedup-only)
	add_test(NAME shader_upload_dedup_table
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --shader-upload-dedup-only)
	set_tests_properties(shader_upload_dedup_table PROPERTIES
		ENVIRONMENT "KYTY_UPLOAD_DEDUP_TABLE=1")
	# KYTY_GPU_WRITE_IMAGE_SKIP: default, verify mode (stops on a mismatch), off.
	add_test(NAME gpu_write_image_skip
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-write-image-skip-only)
	add_test(NAME gpu_write_image_skip_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-write-image-skip-only)
	set_tests_properties(gpu_write_image_skip_verify PROPERTIES
		ENVIRONMENT "KYTY_GPU_WRITE_IMAGE_SKIP_VERIFY=exit")
	add_test(NAME gpu_write_image_skip_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-write-image-skip-only)
	set_tests_properties(gpu_write_image_skip_off PROPERTIES
		ENVIRONMENT "KYTY_GPU_WRITE_IMAGE_SKIP=0")
	# KYTY_DCC_GPU_REFRESH: the refreshed native inspection (with its verify mode) against the
	# CPU fallback, for a buffer-modified and a CPU-dirty image (the check sets the switches).
	add_test(NAME dcc_gpu_refresh
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --dcc-gpu-refresh-only)
	# KYTY_IMAGE_LRU_SKIP: the same LRU order with the touch skip on and off, its verify mode on
	# every decision, and the switch.
	add_test(NAME image_lru_skip
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-lru-skip-only)
	add_test(NAME image_lru_skip_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-lru-skip-only)
	set_tests_properties(image_lru_skip_verify PROPERTIES
		ENVIRONMENT "KYTY_IMAGE_LRU_SKIP_VERIFY=exit")
	add_test(NAME image_lru_skip_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-lru-skip-only)
	set_tests_properties(image_lru_skip_off PROPERTIES
		ENVIRONMENT "KYTY_IMAGE_LRU_SKIP=0")
	# KYTY_IMAGE_TRANSIT_SKIP: the no-op pre-check against GetBarriers, and Transit's skips (or
	# verify checks).
	add_test(NAME image_transit_skip
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-transit-skip-only)
	add_test(NAME image_transit_skip_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-transit-skip-only)
	set_tests_properties(image_transit_skip_verify PROPERTIES
		ENVIRONMENT "KYTY_IMAGE_TRANSIT_SKIP_VERIFY=exit")
	add_test(NAME image_transit_skip_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-transit-skip-only)
	set_tests_properties(image_transit_skip_off PROPERTIES
		ENVIRONMENT "KYTY_IMAGE_TRANSIT_SKIP=0")
	# Tracker-gap detectors: the page states they classify host writes by.
	add_test(NAME tracker_gap_detectors
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --tracker-gap-detectors-only)
	add_test(NAME tracker_gap_host_write_tracking_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --tracker-gap-detectors-only)
	set_tests_properties(tracker_gap_host_write_tracking_off PROPERTIES
		ENVIRONMENT "KYTY_HOST_WRITE_TRACKING=0")
	# KYTY_NATIVE_INDIRECT_MESH: the GPU conversion against the CPU path (default mode, and the
	# completion verify with exit), and the mesh shaders' parameter-block codegen.
	add_test(NAME mesh_indirect
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mesh-indirect-only)
	add_test(NAME mesh_indirect_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mesh-indirect-only)
	set_tests_properties(mesh_indirect_verify PROPERTIES
		ENVIRONMENT "KYTY_NATIVE_INDIRECT_MESH=exit")
	add_test(NAME mesh_indirect_on
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mesh-indirect-only)
	set_tests_properties(mesh_indirect_on PROPERTIES
		ENVIRONMENT "KYTY_NATIVE_INDIRECT_MESH=1")
	add_test(NAME mesh_indirect_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --mesh-indirect-only)
	set_tests_properties(mesh_indirect_off PROPERTIES
		ENVIRONMENT "KYTY_NATIVE_INDIRECT_MESH=0")
	add_test(NAME mesh_indirect_codegen
		COMMAND $<TARGET_FILE:shader_cfg_tests> --mesh-indirect-only)
	# DPP row scans read by V_READLANE become native subgroup reductions (KYTY_LANE_REDUCTIONS);
	# the GPU checks of the reductions and of DPP inactive sources are --wave-reductions-only.
	add_test(NAME wave_row_reduction_codegen
		COMMAND $<TARGET_FILE:shader_cfg_tests> --wave-reduction-only)
	add_test(NAME wave_reductions
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --wave-reductions-only)
	# KYTY_FOLD_LANE_MASKS (Senaxx 5189ea360): the row reductions with the fold off and on (the
	# S_ORN2_SAVEEXEC work-list shape among them), and wave64 mask logic folded without growing.
	add_test(NAME fold_lane_masks_codegen
		COMMAND $<TARGET_FILE:shader_cfg_tests> --fold-lane-masks-only)
	# The GPU wave-reduction checks with the fold on.
	add_test(NAME wave_reductions_fold_lane_masks
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --wave-reductions-only)
	set_tests_properties(wave_reductions_fold_lane_masks PROPERTIES
		ENVIRONMENT "KYTY_FOLD_LANE_MASKS=1")
	# The set-associative sampler memo; KYTY_SET_REUSE_FRESH: default, off, verify.
	add_test(NAME sampler_memo
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --sampler-memo-only)
	add_test(NAME set_reuse_fresh
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --set-reuse-fresh-only)
	add_test(NAME set_reuse_fresh_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --set-reuse-fresh-only)
	set_tests_properties(set_reuse_fresh_off PROPERTIES ENVIRONMENT "KYTY_SET_REUSE_FRESH=0")
	add_test(NAME set_reuse_fresh_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --set-reuse-fresh-only)
	set_tests_properties(set_reuse_fresh_verify PROPERTIES ENVIRONMENT "KYTY_SET_REUSE_FRESH=verify")
	# KYTY_TEXTURE_MEMO_REVALIDATE: default, verify mode, off.
	add_test(NAME texture_memo_revalidate
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --texture-memo-revalidate-only)
	add_test(NAME texture_memo_revalidate_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --texture-memo-revalidate-only)
	set_tests_properties(texture_memo_revalidate_verify PROPERTIES
		ENVIRONMENT "KYTY_TEXTURE_MEMO_REVALIDATE_VERIFY=exit")
	add_test(NAME texture_memo_revalidate_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --texture-memo-revalidate-only)
	set_tests_properties(texture_memo_revalidate_off PROPERTIES
		ENVIRONMENT "KYTY_TEXTURE_MEMO_REVALIDATE=0")
	# KYTY_DRAW_SEQUENCE_FAST: default, off, and the verify mode over the whole compute/renderer
	# suite (every repeated target lookup and stage texture set is checked against the full path).
	# The same run verifies KYTY_RENDER_STATE_FAST (every partial copy and target entry resolved
	# without value-initialisation against the full one).
	add_test(NAME draw_sequence
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-sequence-only)
	add_test(NAME draw_sequence_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-sequence-only)
	set_tests_properties(draw_sequence_off PROPERTIES
		ENVIRONMENT "KYTY_DRAW_SEQUENCE_FAST=0")
	add_test(NAME draw_sequence_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(draw_sequence_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_SEQUENCE_VERIFY=exit;KYTY_RENDER_STATE_VERIFY=exit")
	# KYTY_CP_COMMIT (renderer/cpCommit.h): every part on, alone and with the draw-sequence verify
	# mode over the whole compute/renderer suite.
	add_test(NAME cp_commit
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-sequence-only)
	set_tests_properties(cp_commit PROPERTIES
		ENVIRONMENT "KYTY_CP_COMMIT=all")
	add_test(NAME cp_commit_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(cp_commit_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_COMMIT=all;KYTY_DRAW_SEQUENCE_VERIFY=exit;KYTY_RENDER_STATE_VERIFY=exit")
	# KYTY_UPLOAD_DMA_HOST_COPY: the DMA worker copies staged guest bytes (default) or the command
	# processor does.
	add_test(NAME upload_dma
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --upload-dma-only)
	add_test(NAME upload_dma_host_copy_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --upload-dma-only)
	set_tests_properties(upload_dma_host_copy_off PROPERTIES
		ENVIRONMENT "KYTY_UPLOAD_DMA_HOST_COPY=0")
	# KYTY_RENDER_STATE_FAST: default and off.
	add_test(NAME render_state
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --render-state-only)
	add_test(NAME render_state_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --render-state-only)
	set_tests_properties(render_state_off PROPERTIES
		ENVIRONMENT "KYTY_RENDER_STATE_FAST=0")
	# KYTY_DRAW_RUN (drawPrep/drawRun.h): run-level commit of structure-sharing draws against the
	# serial draws, off, on and verified, inline and parallel; and the engine suite with runs on.
	add_test(NAME draw_run_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_off PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline")
	add_test(NAME draw_run_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1")
	add_test(NAME draw_run_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=exit")
	add_test(NAME draw_run_parallel_bindings
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1")
	add_test(NAME draw_run_parallel_bindings_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit")
	add_test(NAME draw_prep_engine_parallel_run
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_run PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1")
	add_test(NAME draw_prep_engine_parallel_run_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_run_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit")
	# KYTY_DRAW_RUN_ACQUIRE: draws that keep their predecessor's attachment acquisition.
	add_test(NAME draw_run_inline_acquire
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_acquire PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1")
	add_test(NAME draw_run_inline_acquire_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_acquire_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_ACQUIRE=1")
	add_test(NAME draw_run_parallel_bindings_acquire
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_acquire PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1")
	add_test(NAME draw_run_parallel_bindings_acquire_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_acquire_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_ACQUIRE=1")
	add_test(NAME draw_prep_engine_parallel_run_acquire
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_run_acquire PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1")
	# KYTY_DRAW_RUN_TARGETS: draws that do not continue keep the record's targets (the alternating
	# S# variants draw without a depth target); on and verified, inline and parallel.
	add_test(NAME draw_run_inline_targets
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_targets PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_TARGETS=1")
	add_test(NAME draw_run_inline_targets_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_targets_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_TARGETS=exit")
	add_test(NAME draw_run_parallel_bindings_targets
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_targets PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_TARGETS=1")
	# KYTY_DRAW_RUN_PIPESWAP on and verified (these streams swap no vertex program: no change).
	add_test(NAME draw_run_inline_pipeswap
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_pipeswap PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PIPESWAP=1")
	add_test(NAME draw_run_inline_pipeswap_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_pipeswap_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PIPESWAP=1")
	# KYTY_DRAW_RUN_WRITES: draws that store through a V# form runs (and one storing over its own
	# texture never continues); off, on, verified, inline and parallel.
	add_test(NAME draw_run_writes_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_writes_off PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1")
	add_test(NAME draw_run_writes_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_writes_inline PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_WRITES=1")
	add_test(NAME draw_run_writes_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_writes_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_WRITES=1")
	add_test(NAME draw_run_writes_parallel_all
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_writes_parallel_all PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1")
	add_test(NAME draw_run_writes_parallel_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_writes_parallel_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1")
	# KYTY_DRAW_RUN_RECALL: draws alternating between two textures recall the earlier record.
	add_test(NAME draw_run_recall_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_recall_off PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1")
	add_test(NAME draw_run_recall_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_recall_inline PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_RECALL=1")
	add_test(NAME draw_run_recall_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_recall_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_RECALL=1")
	add_test(NAME draw_run_recall_parallel_all
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_recall_parallel_all PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1")
	add_test(NAME draw_run_recall_parallel_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_recall_parallel_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1")
	# KYTY_DRAW_RUN_IMAGE_EPOCH: continuations skip the image check while the image-state epoch holds
	# (on), and the verify mode checks every skip (exit at a change without an epoch bump).
	add_test(NAME draw_run_image_epoch_run_on
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_image_epoch_run_on PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=1")
	add_test(NAME draw_run_image_epoch_run_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_image_epoch_run_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=exit")
	add_test(NAME draw_run_image_epoch_writes_on
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_image_epoch_writes_on PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=1")
	add_test(NAME draw_run_image_epoch_writes_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-writes-only)
	set_tests_properties(draw_run_image_epoch_writes_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=exit")
	add_test(NAME draw_run_image_epoch_recall_on
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_image_epoch_recall_on PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=1")
	add_test(NAME draw_run_image_epoch_recall_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-recall-only)
	set_tests_properties(draw_run_image_epoch_recall_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1;KYTY_DRAW_RUN_WRITES=1;KYTY_DRAW_RUN_RECALL=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_IMAGE_EPOCH=exit")
	# The KYTY_DRAW_RUN* flags switched live (common/liveSwitch.h): on, then off again.
	add_test(NAME draw_run_live
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-live)
	set_tests_properties(draw_run_live PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1")
	# KYTY_DRAW_RUN_PUSH: continuations push only their per-draw descriptors.
	add_test(NAME draw_run_inline_push
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_inline_push PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_PUSH=1")
	add_test(NAME draw_run_parallel_bindings_push_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_push_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=exit;KYTY_DRAW_RUN_PUSH=1")
	add_test(NAME draw_run_parallel_bindings_all
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_bindings_all PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1")
	add_test(NAME draw_prep_engine_parallel_run_all
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_run_all PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_RUN_ACQUIRE=1;KYTY_DRAW_RUN_PUSH=1")
	# Draw-prep end to end: serial vs command-processor draws, in each engine mode.
	add_test(NAME draw_prep_engine
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	add_test(NAME draw_prep_engine_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_fence
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_fence PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_REG_INDIRECT_WINDOW=0")
	# Value certificates (byte and digest comparisons), and the log-mode audit on top of them.
	add_test(NAME draw_prep_engine_parallel_value
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_value PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT=value")
	add_test(NAME draw_prep_engine_parallel_value_audit
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_value_audit PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT=value;KYTY_DRAW_PREP_LOG_AUDIT=1")
	# KYTY_BACKING_INPLACE and KYTY_DRAW_PREP_LOCKFREE_HINT: verify modes, and both off.
	add_test(NAME draw_prep_engine_parallel_inplace_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_inplace_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_BACKING_INPLACE_VERIFY=exit;KYTY_DRAW_PREP_LOCKFREE_HINT_VERIFY=exit;KYTY_TRACKER_RELAXED_VERIFY=exit;KYTY_BINDING_EPOCH_MEMO_VERIFY=exit;KYTY_DRAW_SEQUENCE_VERIFY=exit;KYTY_RENDER_STATE_VERIFY=exit")
	add_test(NAME draw_prep_engine_render_state_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_render_state_off PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_RENDER_STATE_FAST=0")
	add_test(NAME draw_prep_engine_parallel_copied
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_copied PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_BACKING_INPLACE=0;KYTY_DRAW_PREP_LOCKFREE_HINT=0")
	# KYTY_DRAW_PREP_BINDINGS (P4b): binding plans with every item compared (inline: plans computed
	# on the command processor, counted exactly; parallel, and parallel with one stealing worker),
	# plans used as they are, and the whole compute/renderer suite under the verify mode.
	add_test(NAME draw_prep_engine_inline_bindings_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	add_test(NAME draw_prep_engine_inline_bindings
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1")
	add_test(NAME draw_prep_engine_parallel_bindings_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_bindings_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_bindings
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_bindings PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1")
	add_test(NAME draw_prep_engine_parallel_steal_bindings_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_steal_bindings_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_STEAL=1;KYTY_DRAW_PREP_WORKERS=1;KYTY_DRAW_PREP_HOT=1;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	add_test(NAME draw_prep_engine_inline_bindings_parts
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_parts PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=buffers,userdata,samplers,textures;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	# P4b-1b parts alone: the check verdict and the dynamic viewports, used and verified.
	add_test(NAME draw_prep_engine_inline_bindings_checks
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_checks PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=hwcheck,dynamic")
	add_test(NAME draw_prep_engine_inline_bindings_checks_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_checks_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=hwcheck,dynamic;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	# P4b-2 texture memo hints and runs: alone, verified, and with the draw-sequence texture
	# repeats off (the view runs then take every view).
	add_test(NAME draw_prep_engine_inline_bindings_texturememo
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_texturememo PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=texturememo")
	add_test(NAME draw_prep_engine_inline_bindings_texturememo_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_texturememo_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=texturememo;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	add_test(NAME draw_prep_engine_inline_bindings_texturememo_nosequence
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_bindings_texturememo_nosequence PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=texturememo;KYTY_DRAW_SEQUENCE_FAST=0")
	add_test(NAME draw_prep_engine_parallel_bindings_texturememo_nosequence_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_bindings_texturememo_nosequence_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit;KYTY_DRAW_SEQUENCE_FAST=0")
	add_test(NAME shader_recompiler_compute_bindings_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_bindings_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_PREP_BINDINGS_VERIFY=exit")
	# KYTY_DESCRIPTOR_OFFSET_AUDIT (P4b-D0, a measurement): the whole suite with the audit's digests.
	add_test(NAME shader_recompiler_compute_offset_audit
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_offset_audit PROPERTIES
		ENVIRONMENT "KYTY_DESCRIPTOR_OFFSET_AUDIT=1;KYTY_DESCRIPTOR_SET_REUSE_AUDIT=1")
	# KYTY_DRAW_PREP_STEAL (off by default): the command processor stealing whenever a slot waits,
	# with six workers and with a single one (a held head with unclaimed slots behind it, where it
	# steals most).
	add_test(NAME draw_prep_engine_parallel_steal
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_steal PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_STEAL=1")
	add_test(NAME draw_prep_engine_parallel_steal_one_worker
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_steal_one_worker PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_STEAL=1;KYTY_DRAW_PREP_WORKERS=1;KYTY_DRAW_PREP_HOT=1")
	# KYTY_DRAW_PREP_CERT_RANGES: the preparing thread's certificate ranges checked against the
	# commit-time list (parallel, inline, and the log audit over value certificates), the commit-time
	# path (=commit), and the whole compute/renderer suite under the verify mode.
	add_test(NAME draw_prep_engine_parallel_cert_ranges_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cert_ranges_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT_RANGES_VERIFY=exit")
	add_test(NAME draw_prep_engine_inline_cert_ranges_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_cert_ranges_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT_RANGES_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_value_audit_cert_ranges_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_value_audit_cert_ranges_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT=value;KYTY_DRAW_PREP_LOG_AUDIT=1;KYTY_DRAW_PREP_CERT_RANGES_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_cert_ranges_commit
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cert_ranges_commit PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT_RANGES=commit")
	add_test(NAME shader_recompiler_compute_cert_ranges_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cert_ranges_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CERT_RANGES_VERIFY=exit")
	# KYTY_CP_SEQ=inline (cpOps.h): every op through the op ring, executed at once; with
	# KYTY_CP_SEQ_VERIFY the reference front compares every op (exit: stop at the first
	# difference; count mode also checks that a front-state difference is detected). The PM4 and
	# lane checks, the whole compute/renderer suite (also with the draw-prep and CP recorder verify
	# modes), draw prep parallel and inline, and the EOP timestamp modes.
	add_test(NAME cp_seq_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_inline PROPERTIES ENVIRONMENT "KYTY_CP_SEQ=inline")
	add_test(NAME cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME cp_seq_inline_verify_count
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_inline_verify_count PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=1")
	add_test(NAME cp_seq_direct
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	add_test(NAME shader_recompiler_compute_cp_seq_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_inline PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=inline")
	add_test(NAME shader_recompiler_compute_cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit;KYTY_DRAW_PREP_VERIFY=exit")
	add_test(NAME shader_recompiler_compute_cp_seq_inline_recorder
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_inline_recorder PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_RECORDER=1;KYTY_CP_RECORDER_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_prep_engine_inline_cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME eop_timestamps_gpu_cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu_cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu;KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME eop_timestamps_gpu_deferred_cp_seq_inline_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu_deferred_cp_seq_inline_verify PROPERTIES
		ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu;KYTY_LABEL_MODE=completion;KYTY_CP_SEQ=inline;KYTY_CP_SEQ_VERIFY=exit")
	# KYTY_CP_SEQ=1 (cpSequencer.h): the graphics front on the sequencer thread, the GPU thread
	# resolving its ops. The PM4 checks and GuestGpu submissions (the lane test: waits, the frame
	# fence, interrupts), the draw-prep engine's draws sequenced with parallel (published per op),
	# inline and off draw prep (register snapshots), the whole suite with the verify modes, with
	# the CP recorder, and the EOP timestamp modes.
	add_test(NAME cp_seq_thread
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_thread PROPERTIES ENVIRONMENT "KYTY_CP_SEQ=1")
	add_test(NAME cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	# The park/wake protocol: no spinning on either side, a 2-slot window and 4 snapshots, so the
	# sequencer parks at every barrier, full window and full snapshot ring.
	add_test(NAME cp_seq_thread_park_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_thread_park_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_SPIN_US=0;KYTY_CP_SEQ_RESOLVER_SPIN_US=0;KYTY_CP_SEQ_SNAPSHOTS=4")
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_park
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_park PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_WINDOW=2;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_SPIN_US=0;KYTY_CP_SEQ_RESOLVER_SPIN_US=0;KYTY_CP_SEQ_SNAPSHOTS=4")
	add_test(NAME gpu_command_lane_cp_seq_thread_park
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-command-lane-only)
	set_tests_properties(gpu_command_lane_cp_seq_thread_park PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_SPIN_US=0;KYTY_CP_SEQ_RESOLVER_SPIN_US=0;KYTY_CP_SEQ_SNAPSHOTS=4")
	add_test(NAME gpu_command_lane_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-command-lane-only)
	set_tests_properties(gpu_command_lane_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_steal_cp_seq_thread
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_steal_cp_seq_thread PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_STEAL=1;KYTY_DRAW_PREP_WORKERS=1;KYTY_CP_SEQ=1")
	add_test(NAME draw_prep_engine_inline_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_inline_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=inline;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_prep_engine_off_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_off_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=off;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	# KYTY_CP_SEQ_PREFETCH (P3c): draws after a "wait for idle" published speculatively and
	# adopted, dropped (mismatch: retired unused), with a 2-slot window and no spinning (the
	# speculative parse waits for window space), and the lane and whole-suite checks with it on.
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_prefetch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_prefetch_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_PREFETCH=1")
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_prefetch_mismatch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_prefetch_mismatch PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_PREFETCH=mismatch")
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_park_prefetch
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_park_prefetch PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_WINDOW=2;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_SPIN_US=0;KYTY_CP_SEQ_RESOLVER_SPIN_US=0;KYTY_CP_SEQ_SNAPSHOTS=4;KYTY_CP_SEQ_PREFETCH=1")
	add_test(NAME cp_seq_thread_prefetch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-seq-only)
	set_tests_properties(cp_seq_thread_prefetch_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_PREFETCH=1")
	add_test(NAME gpu_command_lane_cp_seq_thread_prefetch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --gpu-command-lane-only)
	set_tests_properties(gpu_command_lane_cp_seq_thread_prefetch_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_PREFETCH=1")
	add_test(NAME shader_recompiler_compute_cp_seq_thread_prefetch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_thread_prefetch_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ_PREFETCH=1")
	# KYTY_SUBMIT_MIN_INTERVAL_US: optional submits (idle flushes, end-of-pipe batches) at most every
	# 2 ms; the results are those of every other mode (the lane check predicts tick advances per
	# flush request and is not run with it).
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_submit_interval
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_submit_interval PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_SUBMIT_MIN_INTERVAL_US=2000")
	add_test(NAME shader_recompiler_compute_cp_seq_thread_submit_interval
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_thread_submit_interval PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_SUBMIT_MIN_INTERVAL_US=2000")
	add_test(NAME shader_recompiler_compute_submit_interval
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_submit_interval PROPERTIES
		ENVIRONMENT "KYTY_SUBMIT_MIN_INTERVAL_US=2000")
	add_test(NAME shader_recompiler_compute_cp_seq_thread
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_thread PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1")
	add_test(NAME shader_recompiler_compute_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_DRAW_PREP_VERIFY=exit")
	# KYTY_DRAW_PREP_CLEAN_SINCE: log-mode certificates take page verdicts found since the
	# preparation began; verified (exit on a read it would call clean that is not) and on.
	add_test(NAME draw_prep_engine_parallel_clean_since_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_clean_since_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_CLEAN_SINCE=exit;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_run_parallel_clean_since
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-run-only)
	set_tests_properties(draw_run_parallel_clean_since PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_BINDINGS=1;KYTY_DRAW_RUN=1;KYTY_DRAW_PREP_CLEAN_SINCE=exit")
	# KYTY_DRAW_PREP_DISPATCH: direct dispatches prepared in window slots by the draw-prep workers,
	# every accepted preparation compared with the serial lookup.
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_dispatch_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_dispatch_verify PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_DISPATCH=1;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	add_test(NAME draw_prep_engine_parallel_cp_seq_thread_dispatch_park
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_parallel_cp_seq_thread_dispatch_park PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_WINDOW=2;KYTY_DRAW_PREP_VERIFY=exit;KYTY_DRAW_PREP_DISPATCH=1;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_SEQ_SPIN_US=0;KYTY_CP_SEQ_RESOLVER_SPIN_US=0;KYTY_CP_SEQ_SNAPSHOTS=4")
	add_test(NAME shader_recompiler_compute_cp_seq_thread_recorder
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_seq_thread_recorder PROPERTIES
		ENVIRONMENT "KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit;KYTY_CP_RECORDER=1;KYTY_CP_RECORDER_VERIFY=exit")
	add_test(NAME eop_timestamps_gpu_cp_seq_thread_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu_cp_seq_thread_verify PROPERTIES
		ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu;KYTY_CP_SEQ=1;KYTY_CP_SEQ_VERIFY=exit")
	# KYTY_EOP_TIMESTAMPS: record time (default), GPU times, their verify mode, and GPU times
	# delivered by deferred label writes (every label deferred).
	add_test(NAME eop_timestamps
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	add_test(NAME eop_timestamps_gpu
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu PROPERTIES ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu")
	add_test(NAME eop_timestamps_gpu_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu_verify PROPERTIES
		ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu-verify")
	add_test(NAME eop_timestamps_gpu_deferred
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --eop-timestamps-only)
	set_tests_properties(eop_timestamps_gpu_deferred PROPERTIES
		ENVIRONMENT "KYTY_EOP_TIMESTAMPS=gpu;KYTY_LABEL_MODE=completion")
	add_test(NAME draw_prep_code_cert_copied
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-code-cert-only)
	set_tests_properties(draw_prep_code_cert_copied PROPERTIES
		ENVIRONMENT "KYTY_BACKING_INPLACE=0")
	add_test(NAME buffer_cache_eager_readback
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --readback-eager-only)
	# KYTY_READBACK_FLUSH_SIDE: a guest read of the unsubmitted recording's bytes is a side copy.
	add_test(NAME buffer_cache_readback_flush_side
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --readback-flush-side-only)
	set_tests_properties(buffer_cache_readback_flush_side PROPERTIES
		ENVIRONMENT "KYTY_READBACK_FLUSH_SIDE=1;KYTY_READBACK_SIDE_WRITES=1")
	# A storage descriptor is prepared on tick N, an upload submits N, and its producer is
	# recorded on N+1. The control deliberately observes the old value; the fix must observe
	# the producer. Turning off side readback also removes the stale-value race.
	foreach(mode IN ITEMS fixed control queued_fixed queued_control no_side no_gpu_side)
		set(write_mode --late-storage-write-only)
		set(write_env KYTY_SHADER_WRITE_RETICK=1 KYTY_READBACK_SIDE_GPU_THREAD=1)
		if(mode MATCHES "control")
			set(write_mode --late-storage-write-control)
			set(write_env KYTY_SHADER_WRITE_RETICK=0 KYTY_READBACK_SIDE_GPU_THREAD=1)
		elseif(mode STREQUAL "no_side")
			set(write_env KYTY_SHADER_WRITE_RETICK=0 KYTY_READBACK_SIDE_COPY=0)
		elseif(mode STREQUAL "no_gpu_side")
			set(write_env KYTY_SHADER_WRITE_RETICK=0 KYTY_READBACK_SIDE_GPU_THREAD=0)
		endif()
		if(mode MATCHES "^queued_")
			list(APPEND write_env KYTY_CP_RECORDER=1 KYTY_CP_RECORDER_VERIFY=1
				KYTY_RECORDER_DESCRIPTOR_SETS=1 KYTY_SUBMISSION_MODE=queued)
		endif()
		add_test(NAME buffer_cache_late_storage_${mode}
			COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${write_mode})
		set_tests_properties(buffer_cache_late_storage_${mode} PROPERTIES
			ENVIRONMENT "${write_env}")
	endforeach()
	# KYTY_ALIAS_BYTES: byte ownership across partially overlapping writes (default), with image
	# writebacks on, and off (whole-image ownership: the checks' failures are only reported).
	add_test(NAME texture_cache_alias_bytes
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --alias-bytes-only)
	add_test(NAME texture_cache_alias_bytes_writeback
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --alias-bytes-only)
	set_tests_properties(texture_cache_alias_bytes_writeback PROPERTIES
		ENVIRONMENT "KYTY_IMAGE_WRITEBACK_ON_GPU_WRITE=1")
	add_test(NAME texture_cache_alias_bytes_off
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --alias-bytes-only)
	set_tests_properties(texture_cache_alias_bytes_off PROPERTIES
		ENVIRONMENT "KYTY_ALIAS_BYTES=0")
	add_test(NAME texture_cache_texel_sync_gpu_dirty
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --texel-sync-gpu-dirty-only)
	add_test(NAME texture_cache_texel_sync_gpu_dirty_whole_images
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --texel-sync-gpu-dirty-only)
	set_tests_properties(texture_cache_texel_sync_gpu_dirty_whole_images PROPERTIES
		ENVIRONMENT "KYTY_ALIAS_BYTES=0")
	# KYTY_SRT_VARIANT_READS: loop-variant scalar reads and runtime S_BUFFER_LOAD V#s through BDA.
	add_test(NAME srt_variant_reads
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --srt-variant-only)
	# KYTY_PROGRAM_CACHE (pipeline/programDiskCache.h): source keys, codegen fingerprint and cache
	# file (truncation, corruption, identity, verification); programs reloaded from the file
	# render what translated ones render, with and without verify mode; and the renderer suites
	# with the cache on and every reloaded program compared with a fresh translation (the files
	# stay in the build directory, so later runs start warm).
	add_test(NAME program_cache
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-only)
	# The compute cases compiled on several threads at once, from fresh and from shared copied
	# translations (the precompile replay's pattern), against single-threaded compiles; no
	# compiled program may name an instruction specialization made dead (CPU only).
	add_test(NAME shader_parallel_compile
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --parallel-compile-only)
	add_test(NAME program_cache_gpu
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-gpu-only)
	add_test(NAME program_cache_gpu_verify
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-gpu-only)
	set_tests_properties(program_cache_gpu_verify PROPERTIES
		ENVIRONMENT "KYTY_PROGRAM_CACHE_VERIFY=exit")
	add_test(NAME program_cache_gpu_background
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-gpu-only)
	set_tests_properties(program_cache_gpu_background PROPERTIES
		ENVIRONMENT "KYTY_PROGRAM_CACHE_VERIFY=background")
	# Verify catches a stored record that differs from a fresh translation, and heals it.
	add_test(NAME program_cache_verify_tamper
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-tamper-only)
	set_tests_properties(program_cache_verify_tamper PROPERTIES
		ENVIRONMENT "KYTY_PROGRAM_CACHE_VERIFY=1")
	add_test(NAME program_cache_verify_tamper_background
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --program-cache-tamper-only)
	set_tests_properties(program_cache_verify_tamper_background PROPERTIES
		ENVIRONMENT "KYTY_PROGRAM_CACHE_VERIFY=background")
	add_test(NAME shader_recompiler_compute_program_cache
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_program_cache PROPERTIES
		ENVIRONMENT "KYTY_PROGRAM_CACHE=1;KYTY_PROGRAM_CACHE_PATH=program-cache-suite.bin;KYTY_PROGRAM_CACHE_VERIFY=exit")
	add_test(NAME draw_prep_engine_program_cache
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --draw-prep-engine-only)
	set_tests_properties(draw_prep_engine_program_cache PROPERTIES
		ENVIRONMENT "KYTY_DRAW_PREP=parallel;KYTY_DRAW_PREP_VERIFY=exit;KYTY_PROGRAM_CACHE=1;KYTY_PROGRAM_CACHE_PATH=program-cache-draw-prep.bin;KYTY_PROGRAM_CACHE_VERIFY=exit")

	# KYTY_CP_RECORDER (renderer/commandRecorder.h): the recorder's own GPU checks (recorder
	# thread, 1 MiB ring, verify log mode), and the renderer and compute suites with the recorder
	# thread or the inline replay under verify=exit (per-packet argument hashes, command-buffer
	# digests, ownership hooks), with synchronous submission (the tests' default) and through
	# the submission broker (KYTY_SUBMISSION_MODE=queued, as the game runs).
	set(cp_recorder_env KYTY_CP_RECORDER=1 KYTY_CP_RECORDER_VERIFY=exit)
	set(cp_recorder_inline_env KYTY_CP_RECORDER=inline KYTY_CP_RECORDER_VERIFY=exit)
	add_test(NAME cp_recorder_gpu
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-recorder-only)
	add_test(NAME cp_recorder_gpu_queued
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-recorder-only)
	set_tests_properties(cp_recorder_gpu_queued PROPERTIES
		ENVIRONMENT "KYTY_SUBMISSION_MODE=queued")
	add_test(NAME cp_recorder_gpu_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --cp-recorder-only)
	set_tests_properties(cp_recorder_gpu_inline PROPERTIES
		ENVIRONMENT "KYTY_CP_RECORDER=inline")
	add_test(NAME shader_recompiler_compute_cp_recorder
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_recorder PROPERTIES
		ENVIRONMENT "${cp_recorder_env}")
	add_test(NAME shader_recompiler_compute_cp_recorder_queued
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_recorder_queued PROPERTIES
		ENVIRONMENT "${cp_recorder_env};KYTY_SUBMISSION_MODE=queued")
	add_test(NAME shader_recompiler_compute_cp_recorder_inline
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests>)
	set_tests_properties(shader_recompiler_compute_cp_recorder_inline PROPERTIES
		ENVIRONMENT "${cp_recorder_inline_env}")
	# Thread (queued submission) and inline variants of a focused mode; extra arguments are extra
	# environment entries.
	function(add_cp_recorder_variants test_name mode_arg)
		set(thread_env KYTY_CP_RECORDER=1 KYTY_CP_RECORDER_VERIFY=exit KYTY_SUBMISSION_MODE=queued
			${ARGN})
		set(inline_env KYTY_CP_RECORDER=inline KYTY_CP_RECORDER_VERIFY=exit ${ARGN})
		add_test(NAME ${test_name}_cp_recorder
			COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${mode_arg})
		set_tests_properties(${test_name}_cp_recorder PROPERTIES ENVIRONMENT "${thread_env}")
		add_test(NAME ${test_name}_cp_recorder_inline
			COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${mode_arg})
		set_tests_properties(${test_name}_cp_recorder_inline PROPERTIES ENVIRONMENT "${inline_env}")
	endfunction()
	add_cp_recorder_variants(draw_prep_engine --draw-prep-engine-only
		KYTY_DRAW_PREP=parallel KYTY_DRAW_PREP_VERIFY=exit)
	add_cp_recorder_variants(draw_prep_engine_bindings --draw-prep-engine-only
		KYTY_DRAW_PREP=parallel KYTY_DRAW_PREP_VERIFY=exit KYTY_DRAW_PREP_BINDINGS=1
		KYTY_DRAW_PREP_BINDINGS_VERIFY=exit)
	add_cp_recorder_variants(graphics_pipeline_rasterization --polygon-mode-only)
	add_cp_recorder_variants(command_scheduler_timeline --scheduler-only)
	add_cp_recorder_variants(gpu_command_lane --gpu-command-lane-only)
	add_cp_recorder_variants(pm4_context_state --context-state-only)
	add_cp_recorder_variants(stream_buffer_ring --stream-buffer-only)
	add_cp_recorder_variants(texture_cache_layered_image --layered-image-only)
	add_cp_recorder_variants(compute_meta_clear_classification --compute-meta-clear-only)
	add_cp_recorder_variants(buffer_cache_dirty_gc --buffer-cache-gc-only)
	add_cp_recorder_variants(buffer_cache_eager_readback --readback-eager-only)
	# KYTY_EOP_TIMESTAMPS=gpu with the recorder: its query writes and slot resets are recorder
	# packets (WriteTimestamp2, ResetQueryPool); the clock writes drain nothing. gpu-verify checks
	# the published values.
	add_cp_recorder_variants(eop_timestamps_gpu --eop-timestamps-only KYTY_EOP_TIMESTAMPS=gpu)
	add_cp_recorder_variants(eop_timestamps_gpu_verify --eop-timestamps-only
		KYTY_EOP_TIMESTAMPS=gpu-verify)
	# The recorder under VK_LAYER_KHRONOS_validation (KYTY_TEST_VULKAN_VALIDATION=1: core and
	# thread-safety checks, i.e. command-pool, descriptor-pool, command-buffer and queue use from
	# two threads at once, and descriptor sets updated while a recorded or pending buffer binds
	# them). Each test fails on any validation error; <name>_validation is the same mode with the
	# recorder off (the baseline). Label: validation.
	function(add_cp_recorder_validation test_name mode_arg)
		set(off_env KYTY_CP_RECORDER=0 KYTY_TEST_VULKAN_VALIDATION=1 ${ARGN})
		set(thread_env KYTY_CP_RECORDER=1 KYTY_CP_RECORDER_VERIFY=exit KYTY_SUBMISSION_MODE=queued
			KYTY_TEST_VULKAN_VALIDATION=1 ${ARGN})
		set(inline_env KYTY_CP_RECORDER=inline KYTY_CP_RECORDER_VERIFY=exit
			KYTY_TEST_VULKAN_VALIDATION=1 ${ARGN})
		# --cp-recorder-only needs a recorder: no baseline.
		if(NOT test_name STREQUAL "cp_recorder_gpu")
			add_test(NAME ${test_name}_validation
				COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${mode_arg})
			set_tests_properties(${test_name}_validation PROPERTIES
				ENVIRONMENT "${off_env}" LABELS validation)
		endif()
		add_test(NAME ${test_name}_cp_recorder_validation
			COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${mode_arg})
		set_tests_properties(${test_name}_cp_recorder_validation PROPERTIES
			ENVIRONMENT "${thread_env}" LABELS validation)
		add_test(NAME ${test_name}_cp_recorder_inline_validation
			COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> ${mode_arg})
		set_tests_properties(${test_name}_cp_recorder_inline_validation PROPERTIES
			ENVIRONMENT "${inline_env}" LABELS validation)
	endfunction()
	add_cp_recorder_validation(cp_recorder_gpu --cp-recorder-only)
	add_cp_recorder_validation(draw_prep_engine --draw-prep-engine-only
		KYTY_DRAW_PREP=parallel KYTY_DRAW_PREP_VERIFY=exit)
	add_cp_recorder_validation(gpu_command_lane --gpu-command-lane-only)
	add_cp_recorder_validation(stream_buffer_ring --stream-buffer-only)
	add_cp_recorder_validation(texture_cache_layered_image --layered-image-only)
	add_cp_recorder_validation(buffer_cache_eager_readback --readback-eager-only)
	# KYTY_BDA_WRITES: stores and atomics through runtime V#s via BDA.
	add_test(NAME bda_writes
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-writes-only)
	set_tests_properties(bda_writes PROPERTIES
		ENVIRONMENT "KYTY_BDA_WRITES=1;KYTY_SRT_VARIANT_READS=1")
	# KYTY_INDIRECT_FORMAT_STORES: formatted stores through runtime V#s via BDA.
	add_test(NAME bda_format_stores
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --bda-writes-only)
	set_tests_properties(bda_format_stores PROPERTIES
		ENVIRONMENT "KYTY_BDA_WRITES=1;KYTY_SRT_VARIANT_READS=1;KYTY_INDIRECT_FORMAT_STORES=1")

	add_test(NAME texture_cache_image_overlap
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --image-overlap-only)
	add_test(NAME texture_cache_htile_clear
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --htile-clear-only)
	add_test(NAME texture_cache_depth_grow
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --depth-grow-only)
	add_test(NAME buffer_cache_ranges
		COMMAND $<TARGET_FILE:shader_recompiler_compute_tests> --buffer-cache-range-only)
	add_cp_recorder_variants(texture_cache_image_overlap --image-overlap-only)
	add_cp_recorder_variants(texture_cache_htile_clear --htile-clear-only)
	add_cp_recorder_variants(buffer_cache_ranges --buffer-cache-range-only)

	# A failed check fails its test from its message too, not only from the exit status (which
	# a harness can lose, or a process exit can overtake when the check runs on another thread).
	# The failure formats of the test programs: "<Suite>: failed: ...", "<Suite>: <case> failed
	# ...", "FAILED: ...", "... test failed: ..." and "SaveDataMemoryTests:<line>: ...".
	# failure_message_fails_test checks the expression itself: a program that prints a failure
	# and exits with status 0 must fail (inverted by WILL_FAIL).
	add_test(NAME failure_message_fails_test
		COMMAND ${CMAKE_COMMAND} -E echo "SelfTests: failed: a check failed, the process exited 0")
	set_tests_properties(failure_message_fails_test PROPERTIES WILL_FAIL TRUE)
	get_property(kyty_test_names DIRECTORY PROPERTY TESTS)
	set_tests_properties(${kyty_test_names} PROPERTIES FAIL_REGULAR_EXPRESSION
		"Tests: failed: ;Tests: [^\n]* failed at ;Tests: [^\n]* failed: ;FAILED: ;test failed: ;SaveDataMemoryTests:[0-9]+: ")

	add_custom_target(kyty_tests DEPENDS
		nps5_frame_exit_tests
		hang_watchdog_tests
		ime_dialog_tests
		shader_cfg_tests
		scalar_provenance_tests
		lane_local_tests
		image_page_table_tests
		image_clear_range_tests
		image_gpu_keep_tests
		stencil_record_target_tests
		dcc_alias_exact_tests
		unmap_drain_precise_tests
		movie_lean_tests
		cert_settle_tests
		stream_copy_audit_tests
		dma_prefault_extent_tests
		gpu_wait_sites_tests
		bda_lazy_settle_tests
		clear_register_decode_tests
		copy_resolve_plan_tests
		range_set_tests
		memory_tracker_tests
		page_manager_tests
		archive_file_tests
		trophy_system_tests
		avplayer_file_tests
		vdecsw_tests
		bit_array_tests
		f32_flush_selftest_tests
		lod_stats_report_tests
		occlusion_pairs_tests
		occlusion_query_state_tests
		game_patch_filter_tests
		u59_preset_tests
		lru_cache_tests
		spirv_local_arrays_tests
		pipeline_fast_first_tests
		pipeline_snapshot_tests
		pipeline_list_tests
		generated_stage_tests
		pipeline_predict_tests
		pipeline_list_programs_tests
		pipeline_ue5warm_tests
		list_probe_tests
		ue5_code_warm_tests
		ue5_bridge_tests
		pipeline_list_game_files_tests
		vram_budget_tests
		exit_program_flush_tests
		prepare_card_note_tests
		footprint_governor_tests
		compressed_count_tests
		device_compat_tests
		shader_precompile_tests
		common_tests
		shader_vertex_metadata_tests
		resource_materialization_tests
		resource_tracking_tests
		binding_path_tests
		rt_hardware_tests
		cp_recorder_tests
		draw_encode_tests
		encode_offload_tests
		event_queue_lifetime_tests
		kernel_file_system_tests
		sync_on_address_tests
		semaphore_wake_tests
		event_flag_tests
		job_diag_tests
		shader_recompiler_compute_tests
		virtual_memory_allocation_tests
		audio_diag_tests
		audio_mix_tests
		audio_out2_port_tests
		audio_out_timing_tests
		ngs2_sampler_tests
		ajm_defer_tests
		audio_propagation_tests
		unresolved_import_log_tests
		ajm_resample_tests
		pad_haptics_tests
		controller_settings_tests
		host_input_tests
		pad_motion_tests
		present_geometry_tests
		save_data_memory_tests
		png_enc_tests
		jpeg_dec_tests
		jpeg_enc_tests
		ces_tests
		save_data_dialog_tests
		http_uri_parse_tests
		rtc_tests
		cpu_check_tests
	)
	if(WIN32)
		add_dependencies(kyty_tests cpu_check_startup_tests)
	endif()
endif()

# Test Darwin signal-context restoration for SSE4a instructions.
if(APPLE AND (CMAKE_OSX_ARCHITECTURES STREQUAL "x86_64" OR
		(NOT CMAKE_OSX_ARCHITECTURES AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")))
	add_executable(macos_sse4a_tests EXCLUDE_FROM_ALL
		"${KYTY_TESTS_DIR}/macosSse4aTests.cpp"
		"${KYTY_SOURCE_DIR}/loader/x64InstructionEmulator.cpp"
		"${KYTY_SOURCE_DIR}/loader/guestInstructionPatcher.cpp"
	)
	target_link_libraries(macos_sse4a_tests common fmt::fmt Zydis::Zydis xbyak::xbyak)
	target_include_directories(macos_sse4a_tests PRIVATE ${inc_headers})
	if(BUILD_TESTING)
		add_test(NAME macos_sse4a COMMAND $<TARGET_FILE:macos_sse4a_tests>)
		set_tests_properties(macos_sse4a PROPERTIES TIMEOUT 15)
		add_dependencies(kyty_tests macos_sse4a_tests)
	endif()
endif()

# Windows: the runtime #UD emulator and the --amd-cpu patch against the AMD CPU (or the AMD manual),
# CONTEXT write-back, and the guest red zone across a trap.
if(WIN32 AND CMAKE_SYSTEM_PROCESSOR MATCHES "^(x86_64|AMD64)$")
	add_executable(amd_cpu_emulation_tests EXCLUDE_FROM_ALL
		"${KYTY_TESTS_DIR}/AmdCpuEmulationTests.cpp"
		"${KYTY_SOURCE_DIR}/loader/x64InstructionEmulator.cpp"
		"${KYTY_SOURCE_DIR}/loader/guestInstructionPatcher.cpp"
	)
	target_link_libraries(amd_cpu_emulation_tests common fmt::fmt Zydis::Zydis xbyak::xbyak)
	target_include_directories(amd_cpu_emulation_tests PRIVATE ${inc_headers})
	if(BUILD_TESTING)
		add_test(NAME amd_cpu_emulation COMMAND $<TARGET_FILE:amd_cpu_emulation_tests>)
		set_tests_properties(amd_cpu_emulation PROPERTIES TIMEOUT 120)
		add_dependencies(kyty_tests amd_cpu_emulation_tests)
	endif()
endif()

add_executable(kyty_emulator "${KYTY_SOURCE_DIR}/main.cpp" ${kyty_emulator_src})
configure_macos_guest_address_space(kyty_emulator)
# The start-up CPU check (common/cpuCheck.h), linked as an object file so that it is never dropped.
target_sources(kyty_emulator PRIVATE $<TARGET_OBJECTS:kyty_cpu_check>)

# Windows: the process heap (and so malloc/new) as the Segment Heap, through the executable's
# manifest (based on chenxiao07/KytyPS5 d36975759, where the Segment Heap manifest measured level
# with mimalloc for parallel translation: 57.7 against 58.1 fps, CRT heap 36.1). Process-wide: the
# drivers' allocations move too. A build option, so an A/B is two executables. Default OFF.
option(KYTY_SEGMENT_HEAP "Windows: the process heap as the Segment Heap (executable manifest)" OFF)
if(KYTY_SEGMENT_HEAP)
	if(NOT WIN32)
		message(FATAL_ERROR "KYTY_SEGMENT_HEAP is Windows-only")
	endif()
	target_sources(kyty_emulator PRIVATE "${KYTY_SOURCE_DIR}/segmentHeap.manifest")
	target_compile_definitions(kyty_emulator PRIVATE KYTY_SEGMENT_HEAP=1)
endif()

option(KYTY_EMULATOR_IPO "Enable release interprocedural optimization for the emulator target" OFF)
if(KYTY_EMULATOR_IPO)
	set_property(TARGET kyty_emulator PROPERTY INTERPROCEDURAL_OPTIMIZATION_RELEASE TRUE)
endif()
# OFF compiles out the command processor's per-draw diagnostics (KYTY_CP_COMMIT_STATS,
# KYTY_BUFFER_LOOKUP_STATS; commitStats.h). Only the emulator target: the tests keep them.
option(KYTY_CP_DIAGNOSTICS "Command-processor per-draw diagnostics (KYTY_CP_COMMIT_STATS, KYTY_BUFFER_LOOKUP_STATS)" ON)
if(NOT KYTY_CP_DIAGNOSTICS)
	target_compile_definitions(kyty_emulator PRIVATE KYTY_CP_DIAGNOSTICS=0)
endif()
set(KYTY_TROPHY_UNLOCK_SOUND "${CMAKE_CURRENT_SOURCE_DIR}/assets/sounds/trophy-unlock.wav")
add_custom_target(kyty_trophy_sound
	COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:kyty_emulator>/assets/sounds"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different "${KYTY_TROPHY_UNLOCK_SOUND}"
		"$<TARGET_FILE_DIR:kyty_emulator>/assets/sounds/trophy-unlock.wav"
	VERBATIM)
add_dependencies(kyty_emulator kyty_trophy_sound)
install(FILES "${KYTY_TROPHY_UNLOCK_SOUND}" DESTINATION assets/sounds)
# Shader lists shipped with the release (KYTY_PIPELINE_LIST, docs/EXPERIMENTAL.md): the
# emulator and the launcher's Precompile button look for PipelineLists/<title>.kyplst next to the
# emulator. Keys and hashes only, no game code (kyty_pipeline_list verify).
# (not in the public tree: the lists are game-derived metadata that a source checkout does not carry)
if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/tools/PipelineLists")
	install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/tools/PipelineLists/" DESTINATION PipelineLists
		FILES_MATCHING PATTERN "*.kyplst")
endif()

add_custom_target(kyty_touch_cursors
	COMMAND ${CMAKE_COMMAND} -E copy_directory
		"${CMAKE_CURRENT_SOURCE_DIR}/assets/cursors"
		"$<TARGET_FILE_DIR:kyty_emulator>/assets/cursors"
	VERBATIM)
add_dependencies(kyty_emulator kyty_touch_cursors)
install(DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/assets/cursors" DESTINATION assets)

set(KYTY_NOTO_SANS_FONTS
	"${KYTY_NOTO_SANS_DIR}/NotoSans-Regular.ttf"
	"${KYTY_NOTO_SANS_DIR}/NotoSans-Bold.ttf"
	"${KYTY_NOTO_SANS_DIR}/NotoSans-Italic.ttf"
	"${KYTY_NOTO_SANS_DIR}/NotoSans-BoldItalic.ttf")
add_custom_target(kyty_noto_sans_fonts
	COMMAND ${CMAKE_COMMAND} -E make_directory "$<TARGET_FILE_DIR:kyty_emulator>/assets/fonts"
	COMMAND ${CMAKE_COMMAND} -E copy_if_different ${KYTY_NOTO_SANS_FONTS}
		"$<TARGET_FILE_DIR:kyty_emulator>/assets/fonts"
	VERBATIM)
add_dependencies(kyty_emulator kyty_noto_sans_fonts)
install(FILES ${KYTY_NOTO_SANS_FONTS} DESTINATION assets/fonts)

target_link_libraries(kyty_emulator ${kyty_emulator_link_libraries})
if (WIN32)
	target_link_libraries(kyty_emulator opengl32)
	target_link_libraries(kyty_emulator iphlpapi)
	target_link_libraries(kyty_emulator setupapi)
	target_link_libraries(kyty_emulator ws2_32)
	target_link_libraries(kyty_emulator dxgi)
endif()
if (KYTY_CLANG_CL)
	target_link_libraries(kyty_emulator onecore)
endif()
if (CLANG AND NOT KYTY_CLANG_CL)
	target_link_libraries(kyty_emulator pthread)
endif()
# dlopen/dlsym/dladdr for RenderDoc.
target_link_libraries(kyty_emulator ${CMAKE_DL_LIBS})
# AstroHybrid: NVIDIA DLSS Super Resolution through NGX (renderer/dlss.cpp). Set to the NGX SDK
# folder (include/, lib/Windows_x86_64/nvsdk_ngx_d.lib) to build it in; empty: not built in.
set(KYTY_NGX_SDK_DIR "" CACHE PATH "NVIDIA NGX SDK folder (DLSS); empty to build without it")
if(KYTY_NGX_SDK_DIR)
	target_compile_definitions(kyty_emulator PRIVATE KYTY_NGX=1)
	target_include_directories(kyty_emulator PRIVATE "${KYTY_NGX_SDK_DIR}/include")
	target_link_libraries(kyty_emulator "${KYTY_NGX_SDK_DIR}/lib/Windows_x86_64/nvsdk_ngx_d.lib")
endif()
# AstroHybrid: DLSS Frame Generation through Streamline (renderer/frameGen.cpp), headers only;
# sl.interposer.dll is loaded at run time. Empty: not built in.
set(KYTY_STREAMLINE_DIR "" CACHE PATH "NVIDIA Streamline SDK folder (DLSS-G); empty to build without it")
if(KYTY_STREAMLINE_DIR)
	target_compile_definitions(kyty_emulator PRIVATE KYTY_STREAMLINE=1)
	target_include_directories(kyty_emulator PRIVATE "${KYTY_STREAMLINE_DIR}/include")
endif()
target_include_directories(kyty_emulator PRIVATE ${inc_headers})

clang_tidy_check(kyty_emulator "" "${check_headers}" "${inc_headers}")

include_what_you_use(kyty_emulator "${inc_headers}")

set(KYTY_EMULATOR_MAP_NAME "kyty_emulator_${KYTY_COMPILER_ID}_${KYTY_LINKER_ID}.map")

set(KYTY_EMULATOR_MAP_LINK_PATH "${CMAKE_CURRENT_BINARY_DIR}/${KYTY_EMULATOR_MAP_NAME}")
set(KYTY_EMULATOR_PDB_LINK_PATH "${CMAKE_CURRENT_BINARY_DIR}/kyty_emulator.pdb")

if(KYTY_CLANG_CL)
	target_link_options(kyty_emulator PRIVATE
		"/DYNAMICBASE:NO"
		"/DEBUG:FULL"
		"/PDB:${KYTY_EMULATOR_PDB_LINK_PATH}"
		"/lldmap:${KYTY_EMULATOR_MAP_LINK_PATH}"
	)
	add_custom_command(TARGET kyty_emulator POST_BUILD COMMAND ${CMAKE_COMMAND} -E copy_if_different "${KYTY_THIRD_PARTY_DIR}/winpthread/bin/libwinpthread-1.dll" $<TARGET_FILE_DIR:kyty_emulator>/libwinpthread-1.dll)
elseif(WIN32 OR LINUX)
	set_target_properties(kyty_emulator PROPERTIES LINK_FLAGS "${KYTY_LD_OPTIONS}")
	# LINK_FLAGS is a space-delimited string: a -Map path containing spaces would
	# be split into bogus arguments, so pass it as a discrete link option instead.
	target_link_options(kyty_emulator PRIVATE "-Wl,-Map=${KYTY_EMULATOR_MAP_LINK_PATH}")
endif()

if(LINUX)
    target_link_options(kyty_emulator PRIVATE
        $<$<CONFIG:Release>:-Wl,--strip-all>
    )
endif()

if(APPLE)
	# The emulator writes x86-64 trampolines/PLT stubs into memory and executes them, and
	# runs guest code under Rosetta. That requires the JIT / unsigned-executable-memory
	# entitlements, so re-sign the binary after every link (an unsigned/relinked binary
	# reverts to the hardened defaults and aborts when it first executes written code).
	add_custom_command(TARGET kyty_emulator POST_BUILD
		COMMAND codesign -s - --force --options runtime
			--entitlements "${KYTY_SOURCE_DIR}/macos_jit.entitlements"
			$<TARGET_FILE:kyty_emulator>
		COMMENT "Codesign kyty_emulator with JIT entitlements (macOS)")
endif()

# nps5: kyty_gpu.dylib, Kyty's GPU stack for a host process (AstroHybrid's kyty_gpu.dll, built here
# as a native arm64 macOS dylib for the nativeps5 runtime). It links kyty_emulator's objects with
# the hybrid bridge, as tools/hybrid/build_kyty_gpu.py does on Windows, minus main.cpp and the
# sources that only make sense with x86-64 guest code in the process (KYTY_GPU_X86_ONLY_SOURCES);
# src/hybrid/arm64Stubs.cpp stands in for what the rest still references from them.
#   cmake --build <dir> --target kyty_gpu
if(APPLE)
	set(KYTY_GPU_X86_ONLY_SOURCES
		"${KYTY_SOURCE_DIR}/libs/guestPrintf.cpp"
		"${KYTY_SOURCE_DIR}/libs/libC.cpp"
		"${KYTY_SOURCE_DIR}/loader/guestInstructionPatcher.cpp"
		"${KYTY_SOURCE_DIR}/loader/x64InstructionEmulator.cpp"
	)
	set(kyty_gpu_src ${kyty_emulator_src})
	if(KYTY_HOST_ARM64)
		list(REMOVE_ITEM kyty_gpu_src ${KYTY_GPU_X86_ONLY_SOURCES})
		list(APPEND kyty_gpu_src "${KYTY_SOURCE_DIR}/hybrid/arm64Stubs.cpp")
	endif()
	# keelcap: the capture recorder (KEEL_CAP=<file>[,frames[,skip]]), off unless that word is set.
	set(keel_cap_src "${KYTY_SOURCE_DIR}/keel/cap/capRecorder.cpp" "${KYTY_SOURCE_DIR}/keel/cap/capApi.cpp")
	list(APPEND kyty_gpu_src ${keel_cap_src})
	# keel/* only: public Keel headers (keel/host.h ...) for the bridge and the gpu libraries
	include_directories("${KYTY_SOURCE_DIR}/keel/include")
	add_library(kyty_gpu SHARED EXCLUDE_FROM_ALL "${KYTY_SOURCE_DIR}/hybrid/kytyGpuBridge.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/kyty_pad_backend.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp" ${kyty_gpu_src})
	target_compile_definitions(kyty_gpu PRIVATE KYTY_GPU_BUILDING_DLL=1 KYTY_GPU_DYLIB=1)
	# nps5: the host process already carries an SDL3 (Homebrew libSDL3 through sdl2-compat for the pad):
	# a second, static copy in the dylib duplicates its Objective-C classes. KYTY_GPU_SDL3_DYLIB
	# (default: Homebrew's) links that shared library instead; set it empty for the static one.
	set(KYTY_GPU_SDL3_DYLIB "/opt/homebrew/lib/libSDL3.0.dylib" CACHE FILEPATH "shared SDL3 for kyty_gpu.dylib")
	set(kyty_gpu_link_libraries ${kyty_emulator_link_libraries})
	if(KYTY_GPU_SDL3_DYLIB AND EXISTS "${KYTY_GPU_SDL3_DYLIB}")
		list(REMOVE_ITEM kyty_gpu_link_libraries SDL3::SDL3-static)
		list(APPEND kyty_gpu_link_libraries SDL3::Headers "${KYTY_GPU_SDL3_DYLIB}")
	endif()
	target_link_libraries(kyty_gpu PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS})
	target_include_directories(kyty_gpu PRIVATE ${inc_headers})
	set_target_properties(kyty_gpu PROPERTIES PREFIX "" OUTPUT_NAME "kyty_gpu" SUFFIX ".dylib")
	target_link_options(kyty_gpu PRIVATE -Wl,-undefined,error)
	# ovguard: key-stability unit test of the SPIR-V back end (deny-listed shader: SPIR-V identical at low and high KYTY_GPU_ACCURACY).
	# The compute-test harness needs the x86 emulator; this target is the same sources as the dylib plus a main, so it builds and runs on arm64.
	add_executable(ovguard_spirv_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/OvguardSpirvTests.cpp" "${KYTY_SOURCE_DIR}/hybrid/kytyGpuBridge.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/kyty_pad_backend.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp" ${kyty_gpu_src})
	target_compile_definitions(ovguard_spirv_tests PRIVATE KYTY_GPU_DYLIB=1)
	target_link_libraries(ovguard_spirv_tests PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS})
	target_include_directories(ovguard_spirv_tests PRIVATE ${inc_headers})
	# precise: MadMode::Position's contract on the SPIR-V of synthetic guest programs (vertex, vertex through LDS, mesh, pixel, compute)
	# and the precision census golden (tests/data/precision_census.golden; `precision_spirv_tests --update` rewrites it on purpose).
	# Links the dylib's own objects plus a main (no second compile of the sources): what it pins is what kyty_gpu.dylib emits.
	add_executable(precision_spirv_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/PrecisionSpirvTests.cpp" $<TARGET_OBJECTS:kyty_gpu>)
	target_compile_definitions(precision_spirv_tests PRIVATE KYTY_GPU_DYLIB=1 PRECISION_GOLDEN="${KYTY_TESTS_DIR}/data/precision_census.golden")
	target_link_libraries(precision_spirv_tests PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS})
	target_include_directories(precision_spirv_tests PRIVATE ${inc_headers} "${KYTY_TESTS_DIR}")
	# KYTY_KILL_EXITS_SHADERS: the kill-exit rewrite of a pixel program through the SPIR-V back end (spirv-val of the dispatcher
	# and the structured module; tests/KillExitSpirvTests.cpp). The dylib's objects plus a main, like precision_spirv_tests.
	add_executable(kill_exit_spirv_tests EXCLUDE_FROM_ALL "${KYTY_TESTS_DIR}/KillExitSpirvTests.cpp" $<TARGET_OBJECTS:kyty_gpu>)
	target_compile_definitions(kill_exit_spirv_tests PRIVATE KYTY_GPU_DYLIB=1)
	target_link_libraries(kill_exit_spirv_tests PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS})
	target_include_directories(kill_exit_spirv_tests PRIVATE ${inc_headers} "${KYTY_TESTS_DIR}")
	# keyfit: kyty_spv_dump = the SPIR-V of one permutation of a program cache under the process env (tools/spirv-dump/kytySpvDump.cpp).
	# Same sources as the dylib plus a main, like the arm64 unit-test executables, so KYTY_* codegen words act exactly as in the title.
	add_executable(kyty_spv_dump EXCLUDE_FROM_ALL "${CMAKE_CURRENT_SOURCE_DIR}/tools/spirv-dump/kytySpvDump.cpp" "${KYTY_SOURCE_DIR}/hybrid/kytyGpuBridge.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/kyty_pad_backend.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp" ${kyty_gpu_src})
	target_compile_definitions(kyty_spv_dump PRIVATE KYTY_GPU_DYLIB=1)
	target_link_libraries(kyty_spv_dump PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS})
	target_include_directories(kyty_spv_dump PRIVATE ${inc_headers} "${CMAKE_CURRENT_SOURCE_DIR}/tools/pipeline-list")
	# KYTY_GPU_IPO=ON (default off): ThinLTO of the kyty_gpu dylib (the emulator-only KYTY_EMULATOR_IPO
	# never reached it). With KYTY_PGO_GENERATE the dylib dumps its profile from a thread started at
	# load (kytyGpuBridge.cpp, KYTY_PGO_FILE / KYTY_PGO_DUMP_SECONDS).
	option(KYTY_GPU_IPO "ThinLTO for kyty_gpu.dylib (clang)" OFF)
	if(KYTY_GPU_IPO)
		target_compile_options(kyty_gpu PRIVATE -flto=thin)
		target_link_options(kyty_gpu PRIVATE -flto=thin)
	endif()

	# psmetal prototype (branch psm-proto): kyty_gpu_psm.dylib = the same front end (guest_gpu, shader,
	# libs, kernel, loader, videoOut, window/input) + src/graphics/psm (direct Metal) in place of the
	# Vulkan renderer. host_gpu sources that need no Vulkan device stay (KYTY_PSM_HOST_KEEP); what the
	# front end still references from the rest is defined in psm_seam*.mm or stubbed in
	# psm_seam_stubs.S (generated: work/psmetal/gen_stubs.py; each stub counts "[psm] unsupported: stub").
	#   cmake --build <dir> --target kyty_gpu_psm
	enable_language(ASM)
	set(kyty_gpu_psm_src ${kyty_gpu_src})
	list(FILTER kyty_gpu_psm_src EXCLUDE REGEX "/graphics/host_gpu/.*\\.cpp$")
	list(FILTER kyty_gpu_psm_src EXCLUDE REGEX "/graphics/presentation/(window/(vulkanWindow|swapchain|f32FlushSelfTest|lowLatency)|openxrHeadset|systemOverlay|performanceOverlay|ddsImage|renderDoc)\\.cpp$")
	foreach(keep IN ITEMS
			aftermath
			faultCost
			hostMemory
			memoryTracker
			pageManager
			spirvLocalArrays
			vramBudget
			vramStats
			watchRange
			renderer/cache/bdaLiveWindows
			renderer/cache/bufferLookupStats
			renderer/cache/inplaceCandidates
			renderer/cache/inplaceStats
			renderer/cache/streamCopyAudit
			renderer/cheatKeys
			renderer/commandStream
			renderer/cpCommit
			renderer/csCapture
			renderer/csCaptureGmem
			renderer/debug
			renderer/drawPrep/commitStats
			renderer/drawPrep/cpGaps
			renderer/drawPrep/drawRun
			renderer/drawPrep/imgSide
			renderer/drawPrep/xframeReuse
			renderer/encodeOffload
			renderer/foliageLever
			renderer/frameGen
			renderer/image/tilerTrace
			renderer/koCtl
			renderer/patchLiveKey
			renderer/pipeline/blendMapping
			renderer/pipeline/descriptorSetReuse
			renderer/pipeline/kkPipeTag
			renderer/pipeline/pipelineCacheMappedFile
			renderer/pipeline/pipelineCodeStore
			renderer/pipeline/pipelineList
			renderer/pipeline/pipelineSnapshot
			renderer/pipeline/programDiskCache
			renderer/pipeline/shaderPrecompile
			renderer/pipeline/stagePrepWorker
			renderer/pixHist
			renderer/rtBvhDump
			renderer/sceneSkip
			renderer/threadSampler
			rt/bvhDump
			rt/psrBvh
			rt/sdBvh)
		if(EXISTS "${KYTY_SOURCE_DIR}/graphics/host_gpu/${keep}.cpp")
			list(APPEND kyty_gpu_psm_src "${KYTY_SOURCE_DIR}/graphics/host_gpu/${keep}.cpp")
		endif()
	endforeach()
	file(GLOB kyty_psm_own CONFIGURE_DEPENDS
		"${KYTY_SOURCE_DIR}/graphics/psm/*.cpp"
		"${KYTY_SOURCE_DIR}/graphics/psm/*.mm"
		"${KYTY_SOURCE_DIR}/graphics/psm/*.S"
		"${KYTY_SOURCE_DIR}/graphics/psm/*.h")
	# Files not ready to link yet (one path fragment per line in psm_seam_exclude.txt).
	if(EXISTS "${KYTY_SOURCE_DIR}/graphics/psm/psm_seam_exclude.txt")
		file(STRINGS "${KYTY_SOURCE_DIR}/graphics/psm/psm_seam_exclude.txt" kyty_psm_exclude)
		foreach(ex IN LISTS kyty_psm_exclude)
			if(ex)
				list(FILTER kyty_psm_own EXCLUDE REGEX "/${ex}$")
			endif()
		endforeach()
		set_property(DIRECTORY APPEND PROPERTY CMAKE_CONFIGURE_DEPENDS "${KYTY_SOURCE_DIR}/graphics/psm/psm_seam_exclude.txt")
	endif()
	set(kyty_psm_own_all ${kyty_psm_own})
	list(FILTER kyty_psm_own EXCLUDE REGEX "/psm_keel\\.mm$") # keel_gpu only (KEEL_GPU)
	add_library(kyty_gpu_psm SHARED EXCLUDE_FROM_ALL "${KYTY_SOURCE_DIR}/hybrid/kytyGpuBridge.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/kyty_pad_backend.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp" ${kyty_gpu_psm_src} ${kyty_psm_own})
	target_compile_definitions(kyty_gpu_psm PRIVATE KYTY_GPU_BUILDING_DLL=1 KYTY_GPU_DYLIB=1 KYTY_PSM=1)
	target_include_directories(kyty_gpu_psm BEFORE PRIVATE "${KYTY_SOURCE_DIR}/graphics/psm/shadow")
	target_include_directories(kyty_gpu_psm PRIVATE ${inc_headers} "${KYTY_SOURCE_DIR}/keel/include" /opt/homebrew/opt/spirv-cross/include)
	set(kyty_psm_cxx ${kyty_psm_own_all})
	list(FILTER kyty_psm_cxx INCLUDE REGEX "\\.(cpp|mm)$")
	set_source_files_properties(${kyty_psm_cxx} PROPERTIES COMPILE_OPTIONS "-Wno-error;-fexceptions;-Wno-unused-function;-Wno-unused-variable")
	set(kyty_psm_objcxx ${kyty_psm_own_all})
	list(FILTER kyty_psm_objcxx INCLUDE REGEX "\\.mm$")
	set_source_files_properties(${kyty_psm_objcxx} PROPERTIES LANGUAGE CXX COMPILE_OPTIONS "-x;objective-c++;-Wno-error;-fexceptions;-fobjc-arc;-Wno-unused-function;-Wno-unused-variable")
	target_link_libraries(kyty_gpu_psm PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS}
		/opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a
		/opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
		"-framework Metal" "-framework MetalFX" "-framework Foundation" "-framework QuartzCore" "-framework AppKit" "-framework IOSurface" "-framework CoreGraphics" compression) # compression: psm_ptrcap_format (Apple's libcompression)
	set_target_properties(kyty_gpu_psm PROPERTIES PREFIX "" OUTPUT_NAME "kyty_gpu_psm" SUFFIX ".dylib")
	if(KYTY_GPU_IPO) # ThinLTO, as for kyty_gpu
		target_compile_options(kyty_gpu_psm PRIVATE -flto=thin)
		target_link_options(kyty_gpu_psm PRIVATE -flto=thin)
	endif()
	set(KYTY_PSM_UNDEFINED "error" CACHE STRING "kyty_gpu_psm: error | dynamic_lookup (to list what is still undefined)")
	target_link_options(kyty_gpu_psm PRIVATE -Wl,-undefined,${KYTY_PSM_UNDEFINED})

	# keel (side branch keel/*): keel_gpu.dylib = kyty_gpu_psm's sources with KEEL_GPU defined, so the front end reaches psm
	# through keel/render.h (src/keel/include/keel/render.h, filled by psm_keel.mm); the generated weak stubs are replaced by
	# strong, counted definitions (keel_legacy_stats.S, tools/keel/gen_legacy_stats.py) and the library links -undefined error
	# with no weak symbol. Same entry symbol (KytyGpuGetApi), same ABI: NPS5_KYTY_GPU_LIB may name either library.
	#   cmake --build <dir> --target keel_gpu
	set(kyty_keel_own ${kyty_psm_own_all})
	list(FILTER kyty_keel_own EXCLUDE REGEX "/psm_seam_stubs\\.S$")
	file(GLOB keel_agc_src "${KYTY_SOURCE_DIR}/keel/agc/*.cpp")
	list(APPEND kyty_keel_own "${KYTY_SOURCE_DIR}/keel/cp/shadow_kyty.cpp" "${KYTY_SOURCE_DIR}/keel/cp/ports_kyty.cpp")
	list(APPEND kyty_keel_own ${keel_agc_src} "${KYTY_SOURCE_DIR}/keel/front/render_registry.cpp"
		"${KYTY_SOURCE_DIR}/keel/front/keel_legacy_stats.S")
	add_library(keel_gpu SHARED EXCLUDE_FROM_ALL "${KYTY_SOURCE_DIR}/hybrid/kytyGpuBridge.cpp" "${KYTY_SOURCE_DIR}/keel/host/padrelay.cpp" "${KYTY_SOURCE_DIR}/keel/host/kyty_pad_backend.cpp" "${KYTY_SOURCE_DIR}/keel/host/ticker.cpp" ${kyty_gpu_psm_src} ${kyty_keel_own})
	target_compile_definitions(keel_gpu PRIVATE KYTY_GPU_BUILDING_DLL=1 KYTY_GPU_DYLIB=1 KYTY_PSM=1 KEEL_GPU=1)
	target_include_directories(keel_gpu BEFORE PRIVATE "${KYTY_SOURCE_DIR}/graphics/psm/shadow")
	target_include_directories(keel_gpu PRIVATE ${inc_headers} "${KYTY_SOURCE_DIR}/keel/include" /opt/homebrew/opt/spirv-cross/include)
	set_source_files_properties("${KYTY_SOURCE_DIR}/keel/front/render_registry.cpp" PROPERTIES COMPILE_OPTIONS "-Wno-error")
	target_link_libraries(keel_gpu PRIVATE ${kyty_gpu_link_libraries} ${CMAKE_DL_LIBS}
		/opt/homebrew/opt/spirv-cross/lib/libspirv-cross-msl.a /opt/homebrew/opt/spirv-cross/lib/libspirv-cross-glsl.a
		/opt/homebrew/opt/spirv-cross/lib/libspirv-cross-core.a
		"-framework Metal" "-framework MetalFX" "-framework Foundation" "-framework QuartzCore" "-framework AppKit" "-framework IOSurface" "-framework CoreGraphics" compression) # compression: psm_ptrcap_format (Apple's libcompression)
	set_target_properties(keel_gpu PROPERTIES PREFIX "" OUTPUT_NAME "keel_gpu" SUFFIX ".dylib")
	if(KYTY_GPU_IPO)
		target_compile_options(keel_gpu PRIVATE -flto=thin)
		target_link_options(keel_gpu PRIVATE -flto=thin)
	endif()
	target_link_libraries(keel_gpu PRIVATE keel_diag keel_gmem)
	target_link_libraries(keel_gpu PRIVATE keel_cp_gpu)
	target_link_options(keel_gpu PRIVATE -Wl,-undefined,error)
endif()

install(TARGETS kyty_emulator DESTINATION .)
if(KYTY_BUILD_LAUNCHER)
	add_subdirectory("${KYTY_SOURCE_DIR}/launcher" "${CMAKE_CURRENT_BINARY_DIR}/launcher")

	if(LINUX)
		target_link_options(launcher PRIVATE $<$<CONFIG:Release>:-Wl,--strip-all>)
		target_link_options(kyty_updater PRIVATE $<$<CONFIG:Release>:-Wl,--strip-all>)
	endif()
endif()
if(KYTY_CLANG_CL)
	install(FILES "${KYTY_THIRD_PARTY_DIR}/winpthread/bin/libwinpthread-1.dll" DESTINATION .)
endif()
