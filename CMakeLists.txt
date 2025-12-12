cmake_minimum_required(VERSION 3.16)
project(VisionProyecto)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(OpenCV REQUIRED)
find_package(ITK REQUIRED)
include(${ITK_USE_FILE})

include_directories(${OpenCV_INCLUDE_DIRS})
add_executable(VisionProyecto 
    src/main.cpp
    src/processing/log.cpp
    src/services/processing_service.cpp

)
target_link_libraries(VisionProyecto ${OpenCV_LIBS} ${ITK_LIBRARIES})
