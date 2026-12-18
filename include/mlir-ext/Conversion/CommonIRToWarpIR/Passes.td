
include "mlir/Pass/PassBase.td"

class WarpConversionPass<string name> : Pass<name, "mlir::ModuleOp"> {
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::warp::WarpIRDialect",
                           "mlir::triton::tile::CommonIRDialect"];
  list<Option> layoutOptions = [
      Option<"target", "target",
            "std::string", /*default*/"\"\"",
            "the GPU target, e.g., cuda:80, hip:gfx942">,
      Option<"numWarps", "num-warps",
             "int32_t", /*default*/"4",
             "number of warps">,
      Option<"threadsPerWarp", "threads-per-warp",
             "int32_t", /*default*/"32",
             "number of threads per warp">,
      Option<"numCTAs", "num-ctas",
             "int32_t", /*default*/"1",
            "number of ctas in a cga">
  ];
}

def CommonIRToWarpIR : WarpConversionPass<"convert-commonir-to-warpir"> {
  let summary = "Convert CommonIR to WarpIR";
  let options = !listconcat(layoutOptions, [
      Option<"enableSourceRemat", "enable-source-remat",
             "bool", /*default*/"false",
             "enable trivial source rematerialization">
  ]);
}

def TritonSIMTToWarpIR : WarpConversionPass<"convert-triton-simt-to-warpir"> {
  let summary = "Convert the supported single-warp SIMT chain to WarpIR";
  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::math::MathDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::warp::WarpIRDialect",
                           "mlir::triton::tile::CommonIRDialect"];
  let options = layoutOptions;
}
