# Compares sk_draco against the reference decoder's output. The corpus isn't
# vendored: point SK_DRACO_CORPUS_DIR at a folder of .drc files with a .ply
# beside each, written by the reference `draco_decoder -i x.drc -o x.ply`.
# tests/make_corpus.py builds one from the Khronos glTF sample models.
set(SK_DRACO_CORPUS_DIR "" CACHE PATH "Folder of .drc files with reference .ply files beside them")

add_executable(draco_ref ref_runner.c)
set_target_properties(draco_ref PROPERTIES
	C_STANDARD          11
	C_STANDARD_REQUIRED ON)
target_link_libraries(draco_ref PRIVATE sk_draco)
# POSIX for opendir, strdup and clock_gettime, so this runner is Linux and macOS only
target_compile_definitions(draco_ref PRIVATE _POSIX_C_SOURCE=200809L)
if(NOT MSVC)
	target_compile_options(draco_ref PRIVATE -Wall -Wextra)
	target_link_libraries(draco_ref PRIVATE m)
endif()

add_executable(draco_fuzz fuzz_runner.c)
set_target_properties(draco_fuzz PROPERTIES
	C_STANDARD          11
	C_STANDARD_REQUIRED ON)
target_link_libraries(draco_fuzz PRIVATE sk_draco)
target_compile_definitions(draco_fuzz PRIVATE _POSIX_C_SOURCE=200809L)

add_executable(draco_craft craft_test.c)
set_target_properties(draco_craft PROPERTIES
	C_STANDARD          11
	C_STANDARD_REQUIRED ON)
target_link_libraries(draco_craft PRIVATE sk_draco)
target_compile_definitions(draco_craft PRIVATE _POSIX_C_SOURCE=200809L)
add_test(NAME draco_craft COMMAND draco_craft)

if(SK_DRACO_CORPUS_DIR)
	add_test(NAME draco_reference COMMAND draco_ref  ${SK_DRACO_CORPUS_DIR})
	add_test(NAME draco_fuzz      COMMAND draco_fuzz ${SK_DRACO_CORPUS_DIR} 50)
endif()
