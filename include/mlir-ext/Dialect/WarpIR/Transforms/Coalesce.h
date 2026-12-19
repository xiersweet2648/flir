#ifndef MLIR_EXT_DIALECT_WARPIR_TRANSFORMS_COALESCE_H
#define MLIR_EXT_DIALECT_WARPIR_TRANSFORMS_COALESCE_H

#include "mlir/Pass/Pass.h"

namespace mlir::triton::warp {

std::unique_ptr<Pass> createWarpCoalescePass(int numWarps = 1);

} // namespace mlir::triton::warp

#endif
