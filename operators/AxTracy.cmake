# Copyright Axelera AI, 2026
#
# [tracy] Resolve the Tracy client that the operator libraries link.
#
# A process must map exactly one libTracyClient.so. Every copy starts its own
# profiler worker and listen socket, so a second copy records a second capture that
# nothing correlates with the first, and nothing reports an error. That sets the
# order of the search:
#
#   1. A runtime built with Tracy (axelera-runtime with AX_ENABLE_TRACY) ships its
#      client in AXELERA_RUNTIME_DIR/lib. When it is there, link that one, so the
#      runtime's own zones and the operator zones share one capture.
#   2. Otherwise, for runtime2 (AX_TRACY_REUSE_LIBDIR), the client the operators
#      built, when they record one: runtime2 installs a copy of that very file next
#      to its own libraries. The two copies share a soname, so a process that loads
#      both trees maps the first one it loads and only that one, with one set of
#      options, and runtime2 keeps working when the operators are rebuilt without
#      Tracy.
#   3. Otherwise build Tracy here, at configure time, into the build tree, and
#      install only libTracyClient.so into lib/, next to libaxstreamer.so, where
#      the $ORIGIN RPATH of the operator libraries finds it. The operators record
#      it there (AxTracyClient.cmake) for step 2.
#
# Step 3 downloads the Tracy source from github.com. Where there is no network,
# build the client once elsewhere with the options below and pass
# -DCMAKE_PREFIX_PATH=<its install prefix>: a client found there is used instead.
#
# A caller may set, before including this file:
#   AX_TRACY_BUILD_ROOT            where step 3 builds (default: the build tree). A
#                                  build tree that is thrown away after each build,
#                                  as a scikit-build editable install's is, would
#                                  download and build the client every time.
#   AX_TRACY_INSTALL_DESTINATION   where steps 2 and 3 install the client (default:
#                                  lib), next to the libraries that link it.
#   AX_TRACY_REUSE_LIBDIR          the operators' lib directory, for step 2.
#
# The client is built on demand (TRACY_ON_DEMAND): it records nothing until a
# profiler connects, so a process that nobody profiles keeps no zones and pays only
# for a check per zone. A capture carries no source code, source file, function
# name, call stack or sample: the client is built without them (the options in
# _ax_tracy_hide_options) and the zones of this tree name no file or function
# (AxTracy.hpp). The zone names and the line numbers remain.
#
# Defines the imported target Tracy::TracyClient. Linking it propagates
# TRACY_ENABLE, TRACY_IMPORTS and TRACY_ON_DEMAND, which AxTracy.hpp requires.

set(AX_TRACY_VERSION 0.14.0)
set(AX_TRACY_SHA256 a932cf2a90adbf63f87b449fa4374a52f18a36c4a3858d4d69d3e75d62fa5f6a)

# Search from scratch on every configure. A Tracy_DIR cached by step 2 or 3 would
# otherwise satisfy step 1, skip the install below, and keep this client after
# the runtime starts shipping its own.
unset(Tracy_DIR CACHE)
find_package(Tracy CONFIG QUIET
    PATHS $ENV{AXELERA_RUNTIME_DIR}
    NO_SYSTEM_ENVIRONMENT_PATH NO_CMAKE_SYSTEM_PATH
    NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY
)

# The client options that keep a capture to timing. TRACY_NO_CALLSTACK does not
# cover the call stacks of context switches, TRACY_NO_CONTEXT_SWITCH does; without
# TRACY_NO_CRASH_HANDLER the client would install its own crash signal handlers in
# the application's process.
set(_ax_tracy_hide_options
    TRACY_NO_CODE_TRANSFER TRACY_NO_CALLSTACK TRACY_NO_SAMPLING TRACY_NO_CONTEXT_SWITCH
    TRACY_SYMBOL_OFFLINE_RESOLVE TRACY_NO_CRASH_HANDLER)
set(_ax_tracy_required_options TRACY_ON_DEMAND ${_ax_tracy_hide_options})

# The options above that the client in `config_dir` was built without, into `out`.
function(_ax_tracy_missing_options config_dir out)
    set(_missing "")
    # TracyTargets.cmake records the client's public compile definitions.
    file(GLOB _targets "${config_dir}/TracyTargets*.cmake")
    set(_text "")
    foreach(_f IN LISTS _targets)
        file(READ "${_f}" _part)
        string(APPEND _text "${_part}")
    endforeach()
    foreach(_opt IN LISTS _ax_tracy_required_options)
        string(FIND "${_text}" "${_opt}" _at)
        if(_at EQUAL -1)
            list(APPEND _missing ${_opt})
        endif()
    endforeach()
    set(${out} "${_missing}" PARENT_SCOPE)
endfunction()

# Check a client that is not this file's own (step 1, or CMAKE_PREFIX_PATH).
# TRACY_ON_DEMAND changes the layout of the zone context and of Tracy's profiler
# state, which the code compiled against the client reads, so a process that loads
# runtime2's client (built with it) and the operators' must agree on it: refuse a
# client without it. Warn about the others.
function(_ax_tracy_check_client)
    _ax_tracy_missing_options("${Tracy_DIR}" _missing)
    if("TRACY_ON_DEMAND" IN_LIST _missing)
        message(FATAL_ERROR "operators: the Tracy client in ${Tracy_DIR} is built without "
            "TRACY_ON_DEMAND. Use a client built with the options in "
            "operators/AxTracy.cmake (docs/tutorials/tracy-profiling.md, offline build).")
    endif()
    if(_missing)
        string(JOIN ", " _missing ${_missing})
        message(WARNING "operators: the Tracy client in ${Tracy_DIR} is built without "
            "${_missing}, so a capture can carry source code, call stacks, samples or "
            "context switches, or the client can install crash handlers.")
    endif()
endfunction()

message(STATUS "operators: Tracy is compiled in (AX_ENABLE_TRACY=ON). A process records "
    "zones only while a profiler is connected; build with AX_ENABLE_TRACY=OFF to "
    "leave the client out.")

# Remove the copy of the client that an earlier configure installed into
# AX_TRACY_INSTALL_DESTINATION, and its record, when this configure resolved a client
# that lives elsewhere (`keep_lib`, its lib directory). An install never removes a
# file, and the $ORIGIN RPATH searches there first, so that copy would load instead
# of the resolved one, or beside it: the two-client failure above.
function(_ax_tracy_remove_installed_copy keep_lib)
    install(CODE "
        set(_ax_tracy_dir \"${AX_TRACY_INSTALL_DESTINATION}\")
        if(NOT IS_ABSOLUTE \"\${_ax_tracy_dir}\")
            set(_ax_tracy_dir \"\${CMAKE_INSTALL_PREFIX}/\${_ax_tracy_dir}\")
        endif()
        get_filename_component(_ax_tracy_dir \"\${_ax_tracy_dir}\" REALPATH)
        if(NOT _ax_tracy_dir STREQUAL \"${keep_lib}\")
            file(GLOB _ax_tracy_stale
                \"\${_ax_tracy_dir}/libTracyClient.so*\"
                \"\${_ax_tracy_dir}/AxTracyClient.cmake\")
            if(_ax_tracy_stale)
                file(REMOVE \${_ax_tracy_stale})
                message(STATUS \"Removed the Tracy client of an earlier build, superseded by ${keep_lib}: \${_ax_tracy_stale}\")
            endif()
        endif()
    ")
endfunction()

if(NOT DEFINED AX_TRACY_BUILD_ROOT)
    set(AX_TRACY_BUILD_ROOT ${CMAKE_BINARY_DIR})
endif()
if(NOT DEFINED AX_TRACY_INSTALL_DESTINATION)
    set(AX_TRACY_INSTALL_DESTINATION lib)
endif()

if(Tracy_FOUND)
    _ax_tracy_check_client()
    message(STATUS "operators: Tracy client from ${Tracy_DIR}")
    get_filename_component(_ax_tracy_found_lib "${Tracy_DIR}/../.." REALPATH)
    _ax_tracy_remove_installed_copy("${_ax_tracy_found_lib}")
    return()
endif()

# The client's options. AX_TRACY_NETWORK (default OFF): the client listens on
# localhost only and does not announce itself, and a profiler on another machine
# reaches it through an SSH tunnel. ON makes it listen on every interface and
# announce itself on the network, so a profiler elsewhere connects directly; so can
# any host on the LAN, which can then read the capture: the zone names and timings,
# thread names and the process name.
# A client built with other options is rebuilt: the options are recorded next to
# it. Every value is always passed: the client's build tree is reused, and its
# cache would keep an option this leaves out.
option(AX_TRACY_NETWORK "Tracy client: accept profiler connections from other hosts" OFF)
if(AX_TRACY_NETWORK)
    set(_ax_tracy_local_only OFF)
else()
    set(_ax_tracy_local_only ON)
endif()

# Step 2: the operators' client. Not for a wheel, which carries its own client and
# must not depend on this checkout.
set(_ax_tracy_record "${AX_TRACY_REUSE_LIBDIR}/AxTracyClient.cmake")
if(DEFINED AX_TRACY_REUSE_LIBDIR AND NOT SKBUILD_STATE STREQUAL "wheel"
   AND EXISTS "${_ax_tracy_record}")
    include("${_ax_tracy_record}")  # AX_TRACY_RECORDED_{DIR,VERSION,NETWORK}
    # A client an earlier version of this file built, without the options above, is
    # not reused.
    set(_ax_tracy_recorded_missing "")
    if(EXISTS "${AX_TRACY_RECORDED_DIR}/TracyConfig.cmake")
        _ax_tracy_missing_options("${AX_TRACY_RECORDED_DIR}" _ax_tracy_recorded_missing)
    endif()
    if(AX_TRACY_RECORDED_VERSION STREQUAL AX_TRACY_VERSION
       AND EXISTS "${AX_TRACY_RECORDED_DIR}/TracyConfig.cmake"
       AND NOT _ax_tracy_recorded_missing)
        find_package(Tracy CONFIG REQUIRED PATHS "${AX_TRACY_RECORDED_DIR}" NO_DEFAULT_PATH)
        message(STATUS "operators: Tracy client of the operators, ${Tracy_DIR}, "
            "AX_TRACY_NETWORK=${AX_TRACY_RECORDED_NETWORK}")
        if(DEFINED AX_TRACY_NETWORK AND NOT AX_TRACY_NETWORK STREQUAL AX_TRACY_RECORDED_NETWORK)
            message(WARNING "AX_TRACY_NETWORK=${AX_TRACY_NETWORK} has no effect here: this "
                "build uses the operators' Tracy client, built with "
                "AX_TRACY_NETWORK=${AX_TRACY_RECORDED_NETWORK}. Rebuild the operators with "
                "the value you want: make operators AX_TRACY_NETWORK=...")
        endif()
        # A copy next to this tree's libraries, found by their $ORIGIN RPATH.
        install(FILES $<TARGET_FILE:Tracy::TracyClient> DESTINATION ${AX_TRACY_INSTALL_DESTINATION})
        return()
    endif()
    message(STATUS "operators: ${_ax_tracy_record} names no Tracy ${AX_TRACY_VERSION} "
        "client built with ${_ax_tracy_required_options}; building one. Rebuild the "
        "operators to share theirs.")
endif()

set(_ax_tracy_root ${AX_TRACY_BUILD_ROOT}/tracy-${AX_TRACY_VERSION})
set(_ax_tracy_prefix ${_ax_tracy_root}/install)

set(_ax_tracy_options
    -DCMAKE_BUILD_TYPE=Release
    -DBUILD_SHARED_LIBS=ON
    -DTRACY_STATIC=OFF
    -DTRACY_ENABLE=ON
    -DTRACY_ON_DEMAND=ON
    -DTRACY_ONLY_LOCALHOST=${_ax_tracy_local_only}
    -DTRACY_NO_BROADCAST=${_ax_tracy_local_only}
)
foreach(_opt IN LISTS _ax_tracy_hide_options)
    list(APPEND _ax_tracy_options -D${_opt}=ON)
endforeach()
message(STATUS "operators: Tracy client network access AX_TRACY_NETWORK=${AX_TRACY_NETWORK}")
set(_ax_tracy_stamp ${_ax_tracy_prefix}/ax_tracy_options.txt)
set(_ax_tracy_built_options "")
if(EXISTS ${_ax_tracy_stamp})
    file(READ ${_ax_tracy_stamp} _ax_tracy_built_options)
endif()

if(NOT EXISTS ${_ax_tracy_prefix}/lib/cmake/Tracy/TracyConfig.cmake
   OR NOT _ax_tracy_built_options STREQUAL "${_ax_tracy_options}")
    message(STATUS "operators: building the Tracy ${AX_TRACY_VERSION} client")
    set(_ax_tracy_tgz ${_ax_tracy_root}/tracy-${AX_TRACY_VERSION}.tar.gz)
    set(_ax_tracy_offline "Without network access, build the client elsewhere and "
        "pass -DCMAKE_PREFIX_PATH=<its install prefix> (docs/tutorials/tracy-profiling.md)")
    file(DOWNLOAD
        https://github.com/wolfpld/tracy/archive/refs/tags/v${AX_TRACY_VERSION}.tar.gz
        ${_ax_tracy_tgz}
        EXPECTED_HASH SHA256=${AX_TRACY_SHA256}
        STATUS _ax_tracy_status
    )
    list(GET _ax_tracy_status 0 _ax_tracy_rc)
    if(_ax_tracy_rc)
        file(REMOVE ${_ax_tracy_tgz})
        message(FATAL_ERROR "operators: Tracy download failed: ${_ax_tracy_status}. "
            "${_ax_tracy_offline}")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} -E tar xzf ${_ax_tracy_tgz}
        WORKING_DIRECTORY ${_ax_tracy_root}
        RESULT_VARIABLE _ax_tracy_rc
    )
    if(_ax_tracy_rc)
        message(FATAL_ERROR "operators: Tracy extract failed")
    endif()
    # A separate project, so it builds with Tracy's own flags and not this tree's
    # -Werror. BUILD_SHARED_LIBS: a static client would give every library that
    # links it its own copy, which is the two-client failure described above.
    # From an empty tree: one configured with another compiler makes CMake drop
    # its cache and configure again without the options below.
    file(REMOVE_RECURSE ${_ax_tracy_root}/build)
    execute_process(
        COMMAND ${CMAKE_COMMAND}
            -S ${_ax_tracy_root}/tracy-${AX_TRACY_VERSION}
            -B ${_ax_tracy_root}/build
            -G ${CMAKE_GENERATOR}
            -DCMAKE_CXX_COMPILER=${CMAKE_CXX_COMPILER}
            -DCMAKE_INSTALL_PREFIX=${_ax_tracy_prefix}
            -DCMAKE_INSTALL_LIBDIR=lib
            ${_ax_tracy_options}
        RESULT_VARIABLE _ax_tracy_rc
    )
    if(_ax_tracy_rc)
        message(FATAL_ERROR "operators: Tracy configure failed")
    endif()
    execute_process(
        COMMAND ${CMAKE_COMMAND} --build ${_ax_tracy_root}/build --target install
        RESULT_VARIABLE _ax_tracy_rc
    )
    if(_ax_tracy_rc)
        message(FATAL_ERROR "operators: Tracy build failed")
    endif()
    file(WRITE ${_ax_tracy_stamp} "${_ax_tracy_options}")
endif()

find_package(Tracy CONFIG REQUIRED PATHS ${_ax_tracy_prefix} NO_DEFAULT_PATH)
_ax_tracy_check_client()
message(STATUS "operators: Tracy client built in ${_ax_tracy_prefix}")
# The soname is libTracyClient.so.<version>, the file TARGET_FILE names.
install(FILES $<TARGET_FILE:Tracy::TracyClient> DESTINATION ${AX_TRACY_INSTALL_DESTINATION})
# The record step 2 reads, next to the client. Only from the operators: a tree that
# reuses theirs records nothing.
if(NOT DEFINED AX_TRACY_REUSE_LIBDIR)
    file(WRITE ${CMAKE_BINARY_DIR}/AxTracyClient.cmake
        "# Written by operators/AxTracy.cmake: the Tracy client installed here.\n"
        "set(AX_TRACY_RECORDED_DIR \"${_ax_tracy_prefix}/lib/cmake/Tracy\")\n"
        "set(AX_TRACY_RECORDED_VERSION \"${AX_TRACY_VERSION}\")\n"
        "set(AX_TRACY_RECORDED_NETWORK \"${AX_TRACY_NETWORK}\")\n")
    install(FILES ${CMAKE_BINARY_DIR}/AxTracyClient.cmake
        DESTINATION ${AX_TRACY_INSTALL_DESTINATION})
endif()
