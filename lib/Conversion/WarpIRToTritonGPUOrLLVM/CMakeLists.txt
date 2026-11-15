add_triton_library(WarpIRToTritonGPUOrLLVM
  WarpIRToTritonGPUPasses.cpp
  WarpIRToLLVMPasses.cpp
  LoadStoreOpConversion.cpp

  DEPENDS
  WarpIRToTritonGPUOrLLVMConversionPassIncGen
  WarpIRTableGen
  WarpIRAttrDefsIncGen
  WarpIRTypesIncGen

  LINK_LIBS PUBLIC
  CommonIRToWarpIR
  WarpIRIR
  MLIRArithDialect
  MLIRDialectUtils
  MLIRIR
  MLIRMathDialect
  MLIRPass
  MLIRTensorDialect
  MLIRTransforms
  MLIRSupport
  TritonIR
  TritonGPUIR
  TritonTransforms
)
