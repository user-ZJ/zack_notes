cmake_minimum_required(VERSION 3.20)
project(DesignPatterns LANGUAGES CXX)

enable_testing()
find_package(Threads REQUIRED)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
option(BUILD_EXERCISES "Also build the C++20 exercises under code/" OFF)

function(add_example target source standard group)
    add_executable("${target}" "${source}")
    set_property(TARGET "${target}" PROPERTY CXX_STANDARD "${standard}")
    target_link_libraries("${target}" PRIVATE Threads::Threads)
    if(MSVC)
        target_compile_options("${target}" PRIVATE /utf-8 /W4)
    elseif(group STREQUAL "chapter")
        target_compile_options("${target}" PRIVATE -Wall -Wextra -Wpedantic -Werror)
    endif()
    add_test(NAME "${target}" COMMAND "${target}")
    set_tests_properties("${target}" PROPERTIES LABELS "${group}" TIMEOUT 10)
endfunction()

file(GLOB chapters CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "examples/*.cpp")
foreach(source IN LISTS chapters)
    get_filename_component(name "${source}" NAME_WE)
    add_example("${name}" "${source}" 17 chapter)
    list(APPEND chapter_programs "$<TARGET_FILE:${name}>")
endforeach()

# Python is optional for readers who only have a C++ toolchain.
find_package(Python3 3.8 QUIET COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    add_test(NAME documented_output
             COMMAND "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/check_output.py" ${chapter_programs})
    set_tests_properties(documented_output PROPERTIES LABELS documentation TIMEOUT 90)
endif()

if(BUILD_EXERCISES)
    file(GLOB_RECURSE exercises CONFIGURE_DEPENDS RELATIVE "${CMAKE_CURRENT_SOURCE_DIR}" "code/*.cpp")
    foreach(source IN LISTS exercises)
        if(source MATCHES "^code/Facade/")
            continue() # These two programs each require a compiled module interface.
        endif()
        string(REGEX REPLACE "\\.cpp$" "" name "${source}")
        string(MAKE_C_IDENTIFIER "${name}" name)
        add_example("${name}" "${source}" 20 exercise)
    endforeach()

    # Build module interfaces first, in the build tree. Never reuse a checked-in BMI.
    find_program(MODULE_GXX NAMES g++-16 g++-15 g++-14 g++-13 g++-12 g++ REQUIRED)
    execute_process(COMMAND "${MODULE_GXX}" --version
                    OUTPUT_VARIABLE gxx_banner OUTPUT_STRIP_TRAILING_WHITESPACE)
    execute_process(COMMAND "${MODULE_GXX}" -dumpversion
                    OUTPUT_VARIABLE gcc_version OUTPUT_STRIP_TRAILING_WHITESPACE)
    if(gxx_banner MATCHES "[Cc]lang" OR NOT gcc_version MATCHES "^[0-9]+" OR gcc_version VERSION_LESS 12)
        message(FATAL_ERROR "Set -DMODULE_GXX=/path/to/g++ (GCC 12 or newer; got ${MODULE_GXX}).")
    elseif(gcc_version VERSION_LESS 15)
        set(modules_flag -fmodules-ts)
    else()
        set(modules_flag -fmodules)
    endif()

    function(add_module_demo name dir)
        set(inputs ${ARGN} App.cpp)
        list(TRANSFORM inputs PREPEND "${CMAKE_CURRENT_SOURCE_DIR}/code/Facade/${dir}/")
        set(work "${CMAKE_CURRENT_BINARY_DIR}/modules/${name}")
        file(MAKE_DIRECTORY "${work}")
        set(exe "${work}/demo${CMAKE_EXECUTABLE_SUFFIX}")
        add_custom_command(OUTPUT "${exe}" DEPENDS ${inputs}
            COMMAND "${MODULE_GXX}" -std=c++20 ${modules_flag} ${inputs} -o "${exe}"
            WORKING_DIRECTORY "${work}" VERBATIM)
        add_custom_target("${name}" ALL DEPENDS "${exe}")
        add_test(NAME "${name}" COMMAND "${exe}")
        set_tests_properties("${name}" PROPERTIES LABELS exercise TIMEOUT 10)
    endfunction()
    add_module_demo(code_Facade_crm Facade-Module CrmDAL.cxx CrmDAL_impl.cxx)
    add_module_demo(code_Facade_hide module-hide MyClass.cxx)
endif()
