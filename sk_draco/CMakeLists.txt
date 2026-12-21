cmake_minimum_required(VERSION 3.19)
project(sk_draco VERSION 0.1.0 DESCRIPTION "Draco mesh decoder in C11")

# Standing alone, an unset CMAKE_BUILD_TYPE means no optimization at all, which
# is not what anyone configuring it directly wants. As a subdirectory the
# parent's choice is left alone.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
	set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
	message(STATUS "sk_draco: no CMAKE_BUILD_TYPE set, defaulting to Release")
endif()

option(SK_DRACO_BUILD_TESTS "Build the sk_draco reference runner" OFF)
# Measured: -O2 decodes large meshes as fast as -O3, small ones about 5%
# slower, in a quarter less code. Off leaves Release at whatever the parent set.
option(SK_DRACO_RELEASE_O2 "Build Release at -O2 rather than the parent's level" ON)

add_library(sk_draco)
set_target_properties(sk_draco PROPERTIES
	C_STANDARD          11
	C_STANDARD_REQUIRED ON
	POSITION_INDEPENDENT_CODE ON)

target_include_directories(sk_draco PUBLIC include)
target_sources(sk_draco PRIVATE
	include/sk_draco.h
	draco_internal.h
	draco_stream.c
	draco_connectivity.c
	draco_traverse.c
	draco_predict.c
	draco_decode.c
)

if(MSVC)
	target_compile_options(sk_draco PRIVATE /W4 /wd4100 /wd4127 /wd4204 /wd4221)
else()
	target_compile_options(sk_draco PRIVATE -fvisibility=hidden -Wall -Wextra
		-Wno-unused-parameter)
	target_link_libraries(sk_draco PRIVATE m)
	# Appended after CMAKE_C_FLAGS_RELEASE, so it's the level that wins
	if(SK_DRACO_RELEASE_O2)
		target_compile_options(sk_draco PRIVATE $<$<CONFIG:Release>:-O2>)
	endif()
endif()

if(SK_DRACO_BUILD_TESTS)
	enable_testing()
	add_subdirectory(tests)
endif()
