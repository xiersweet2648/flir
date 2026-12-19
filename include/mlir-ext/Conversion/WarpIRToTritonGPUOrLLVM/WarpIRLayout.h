#ifndef TRITON_CONVERSION_WARP_IR_LAYOUT_H
#define TRITON_CONVERSION_WARP_IR_LAYOUT_H

#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::warp {

/// Supply CTA placement while keeping the WarpIR lane and register layout.
inline gpu::BlockedEncodingAttr
asBlockedEncoding(DistributionAttr layout, ArrayRef<int64_t> shape,
                  unsigned numWarps = 1) {
  auto *context = layout.getContext();
  auto cta = gpu::CTAEncodingAttr::getDefault(context, shape.size());
  SmallVector<unsigned> warpsPerCTA(layout.getOrder().size(), 1);
  if (numWarps > 1) {
    auto native = gpu::BlockedEncodingAttr::get(
        context, shape, layout.getElementsPerThread(), layout.getOrder(),
        numWarps, layout.getWarpSize(), cta);
    warpsPerCTA.assign(native.getWarpsPerCTA().begin(),
                      native.getWarpsPerCTA().end());
  }
  return gpu::BlockedEncodingAttr::get(
      context, layout.getElementsPerThread(), layout.getThreadsPerWarp(),
      warpsPerCTA, layout.getOrder(), cta);
}

inline RankedTensorType asBlockedTensorType(RankedTensorType type,
                                            unsigned numWarps = 1) {
  if (auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding()))
    return type.cloneWithEncoding(asBlockedEncoding(layout, type.getShape(),
                                                   numWarps));
  return type;
}

inline bool isSingleCTALayout(RankedTensorType type) {
  auto encoding = type.getEncoding();
  if (isa_and_nonnull<DistributionAttr>(encoding))
    return true;
  return isa_and_nonnull<gpu::DistributedEncodingTrait>(encoding) &&
         gpu::getNumCTAs(encoding) == 1;
}

} // namespace mlir::triton::warp

#endif
