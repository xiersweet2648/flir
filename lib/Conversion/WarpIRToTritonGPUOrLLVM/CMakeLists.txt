add_triton_library(WarpIRToTritonGPUOrLLVM
  WarpIRToTritonGPUPasses.cpp
  WarpIRToLLVMPasses.cpp
  LoadStoreOpConversion.cpp

  DEPENDS
  WarpIRToTritonGPUOrLLVMConversionPassIncGen

  LINK_LIBS PUBLIC
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRLLVMCommonConversion
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
  MLIRSupport
  TritonIR
  TritonTransforms
  TritonGPUIR
  WarpIRIR
)

target_include_directories(WarpIRToTritonGPUOrLLVM PUBLIC
  ${CMAKE_CURRENT_SOURCE_DIR}/../../../include
  ${CMAKE_CURRENT_BINARY_DIR}/../../../include
)
