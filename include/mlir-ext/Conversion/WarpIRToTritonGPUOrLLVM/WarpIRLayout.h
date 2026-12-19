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

inline RankedTensorType asBlockedTensorType(RankedTensorType type) {
  if (auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding()))
    return type.cloneWithEncoding(asBlockedEncoding(layout));
  return type;
}

inline bool isSingleWarpLayout(RankedTensorType type) {
  auto encoding = type.getEncoding();
  if (isa_and_nonnull<DistributionAttr>(encoding))
    return true;
  return isa_and_nonnull<gpu::DistributedEncodingTrait>(encoding) &&
         gpu::getNumCTAs(encoding) == 1 &&
         llvm::all_of(gpu::getWarpsPerCTA(type),
                      [](unsigned count) { return count == 1; });
}

} // namespace mlir::triton::warp

#endif
