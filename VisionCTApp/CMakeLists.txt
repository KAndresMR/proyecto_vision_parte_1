cmake_minimum_required(VERSION 3.16)

set(Qt6_DIR "/Users/andresmorocho/Qt/6.10.1/macos/lib/cmake/Qt6")

project(VisionCTApp VERSION 0.1 LANGUAGES CXX)


find_package(OpenCV REQUIRED)
include_directories(${OpenCV_INCLUDE_DIRS})

find_package(ITK REQUIRED)
include(${ITK_USE_FILE})

# --- ARCHIVOS DEL BACKEND ---
set(BACKEND_DIR ${CMAKE_CURRENT_SOURCE_DIR}/../src)

include_directories(
    ${BACKEND_DIR}
    ${BACKEND_DIR}/core
    ${BACKEND_DIR}/core/io
    ${BACKEND_DIR}/core/image
    ${BACKEND_DIR}/core/dnn
    ${BACKEND_DIR}/core/logic
    ${BACKEND_DIR}/processing
    ${BACKEND_DIR}/utils
    ${BACKEND_DIR}/services
)


set(CMAKE_AUTOUIC ON)
set(CMAKE_AUTOMOC ON)
set(CMAKE_AUTORCC ON)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

find_package(QT NAMES Qt6 Qt5 REQUIRED COMPONENTS Widgets)
find_package(Qt${QT_VERSION_MAJOR} REQUIRED COMPONENTS Widgets)

# file(GLOB_RECURSE BACKEND_SOURCES
    #${BACKEND_DIR}/*.cpp
#)

set(PROJECT_SOURCES
        main.cpp
        mainwindow.cpp
        mainwindow.h
        mainwindow.ui
        ${BACKEND_DIR}/services/processing_service.cpp
        ${BACKEND_DIR}/processing/log.cpp
        #${BACKEND_SOURCES}
)

if(${QT_VERSION_MAJOR} GREATER_EQUAL 6)
    qt_add_executable(VisionCTApp
        MANUAL_FINALIZATION
        ${PROJECT_SOURCES}
    )
else()
    add_executable(VisionCTApp ${PROJECT_SOURCES})
endif()

target_link_libraries(VisionCTApp PRIVATE
    Qt${QT_VERSION_MAJOR}::Widgets
    ${OpenCV_LIBS}
    ${ITK_LIBRARIES}
)

if(QT_VERSION_MAJOR EQUAL 6)
    qt_finalize_executable(VisionCTApp)
endif()
