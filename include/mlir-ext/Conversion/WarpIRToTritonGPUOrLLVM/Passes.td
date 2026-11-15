
include "mlir/Pass/PassBase.td"

def WarpIRToLLVM : Pass<"convert-warpir-to-llvm", "mlir::ModuleOp"> {
  let summary = "Convert WarpIR to LLVM";

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::tile::CommonIRDialect",
                           "mlir::triton::warp::WarpIRDialect"];
}


def WarpIRToTritonGPU : Pass<"convert-warpir-to-ttgir", "mlir::ModuleOp"> {
  let summary = "Convert WarpIR to TritonGPU";
  let description = [{
    Rebuilds full-size tensors from the warp tiles of the WarpIR module and
    replaces `#warp.distributed` by `#ttg.blocked`. `warp.load` becomes
    `tt.load`. Also sets the ttg.* module attributes.
  }];

  let dependentDialects = ["mlir::arith::ArithDialect",
                           "mlir::triton::TritonDialect",
                           "mlir::triton::gpu::TritonGPUDialect",
                           "mlir::triton::tile::CommonIRDialect",
                           "mlir::triton::warp::WarpIRDialect"];
  let options = [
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
             "number of ctas in a cga">,
   ];
}
