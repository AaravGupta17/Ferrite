# acousticferrite/firmware/CMakeLists.txt -- AcousticLeakNet-Micro on ESP32.
#
#   cd acousticferrite/firmware
#   idf.py set-target esp32
#   idf.py build
#
# The Ferrite component lives in the repository's idf/ tree; this project
# only supplies the app and the compiled model header.
cmake_minimum_required(VERSION 3.16)

set(EXTRA_COMPONENT_DIRS "${CMAKE_CURRENT_LIST_DIR}/../../idf/ferrite")

include($ENV{IDF_PATH}/tools/cmake/project.cmake)
project(acoustic_micro)
