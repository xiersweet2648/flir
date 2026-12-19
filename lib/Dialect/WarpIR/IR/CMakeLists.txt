add_triton_library(WarpIRIR
  WarpIRAttrs.cpp
  WarpIRDialect.cpp
  WarpIROps.cpp

  DEPENDS
  WarpIRTableGen
  WarpIRAttrDefsIncGen
  WarpIRTypesIncGen

  LINK_LIBS PUBLIC
  MLIRIR
  MLIRLLVMDialect
  TritonIR
)

target_include_directories(WarpIRIR PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../../include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../../include
)
