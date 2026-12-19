add_triton_library(WarpIRTransforms
  Coalesce.cpp

  LINK_LIBS PUBLIC
  MLIRAnalysis
  MLIRArithDialect
  MLIRPass
  MLIRTransforms
  TritonIR
  WarpIRIR
)
