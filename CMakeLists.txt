cmake_minimum_required(VERSION 4.1)
project(balloon_detection_project)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Load the FindPkgConfig module
find_package(PkgConfig REQUIRED)
pkg_check_modules(GST REQUIRED IMPORTED_TARGET
    gstreamer-1.0
    gstreamer-app-1.0
    gstreamer-video-1.0
    gstreamer-analytics-1.0)

find_package(OpenCV REQUIRED)

add_executable(my_app main.cpp)

target_link_libraries(my_app PRIVATE
    PkgConfig::GST
    ${OpenCV_LIBS})


set_target_properties(my_app PROPERTIES
    BUILD_RPATH "${MAMBA_ENV}/lib"
    INSTALL_RPATH "${MAMBA_ENV}/lib"
)