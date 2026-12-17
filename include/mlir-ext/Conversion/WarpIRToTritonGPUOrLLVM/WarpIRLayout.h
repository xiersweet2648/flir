#ifndef TRITON_CONVERSION_WARP_IR_LAYOUT_H
#define TRITON_CONVERSION_WARP_IR_LAYOUT_H

#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::warp {

/// Express a WarpIR distribution as the equivalent single-warp GPU layout.
inline gpu::BlockedEncodingAttr asBlockedEncoding(DistributionAttr layout) {
  auto *context = layout.getContext();
  SmallVector<unsigned> warpsPerCTA(layout.getOrder().size(), 1);
  return gpu::BlockedEncodingAttr::get(
      context, layout.getElementsPerThread(), layout.getThreadsPerWarp(),
      warpsPerCTA, layout.getOrder(),
      gpu::CTAEncodingAttr::getDefault(context, warpsPerCTA.size()));
}

} // namespace mlir::triton::warp

#endif
