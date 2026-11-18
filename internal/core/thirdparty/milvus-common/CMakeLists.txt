# Build from source to match segcore's ResourceUsage ABI.
include(FetchContent)
find_package(Git REQUIRED)
FetchContent_Declare(milvus_common_dax
    URL https://github.com/zilliztech/milvus-common/archive/refs/tags/v1.0.0-45fca32.tar.gz
    URL_HASH SHA256=d508b483e83d4c66d30e25f5366b00c260c2d014fdbf94b2e36e83ae96624e3e
    SOURCE_DIR ${CMAKE_CURRENT_BINARY_DIR}/src
    BINARY_DIR ${CMAKE_CURRENT_BINARY_DIR}/build)
FetchContent_GetProperties(milvus_common_dax)
if(NOT milvus_common_dax_POPULATED)
    FetchContent_Populate(milvus_common_dax)
    set(_patch ${CMAKE_CURRENT_SOURCE_DIR}/patches/dax-resource.patch)
    execute_process(COMMAND ${GIT_EXECUTABLE} apply --check ${_patch}
        WORKING_DIRECTORY ${milvus_common_dax_SOURCE_DIR}
        RESULT_VARIABLE _apply ERROR_QUIET)
    if(_apply EQUAL 0)
        execute_process(COMMAND ${GIT_EXECUTABLE} apply ${_patch}
            WORKING_DIRECTORY ${milvus_common_dax_SOURCE_DIR}
            COMMAND_ERROR_IS_FATAL ANY)
    else()
        execute_process(COMMAND ${GIT_EXECUTABLE} apply --reverse --check ${_patch}
            WORKING_DIRECTORY ${milvus_common_dax_SOURCE_DIR}
            RESULT_VARIABLE _applied ERROR_QUIET)
        if(NOT _applied EQUAL 0)
            message(FATAL_ERROR "milvus-common DAX resource patch does not match pinned source")
        endif()
    endif()
    add_subdirectory(${milvus_common_dax_SOURCE_DIR} ${milvus_common_dax_BINARY_DIR})
    add_library(milvus-common::milvus-common ALIAS milvus-common)
    set_target_properties(milvus-common PROPERTIES
        LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
    target_include_directories(milvus-common PUBLIC ${milvus_common_dax_SOURCE_DIR}/include)
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux")
        # ResourceUsage atomics exceed the native double-word CAS width.
        target_link_libraries(milvus-common PUBLIC atomic)
    endif()
endif()
set(milvus-common_INCLUDE_DIRS ${milvus_common_dax_SOURCE_DIR}/include PARENT_SCOPE)
set(milvus-common_DIR ${CMAKE_CURRENT_SOURCE_DIR} CACHE PATH
    "milvus-common with the segcore resource ABI" FORCE)
