#ifndef WARP_IR_TO_TRITON_GPU_CONVERSION_H
#define WARP_IR_TO_TRITON_GPU_CONVERSION_H

#include "mlir/IR/MLIRContext.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Transforms/DialectConversion.h"

namespace mlir {
namespace triton {
namespace warp {

/// Maps a tensor that carries `#warp.distributed` to its TritonGPU form:
///
///   tensor<tile x T, #warp.distributed<{..., logical_shape = S}>>
///     -> tensor<S x T, #ttg.blocked<{...}>>
///
/// sizePerThread, order come from the WarpIR attribute; warpsPerCTA and the CTA
/// layout are derived from the pass options exactly as Triton's own
/// `convert-triton-to-tritongpu` does, so the result matches the baseline path.
/// Every other type is left untouched.
class WarpToTritonGPUTypeConverter : public TypeConverter {
public:
  WarpToTritonGPUTypeConverter(MLIRContext *context, int numWarps,
                               int threadsPerWarp, int numCTAs);

  int getNumWarps() const { return numWarps; }
  int getThreadsPerWarp() const { return threadsPerWarp; }
  int getNumCTAs() const { return numCTAs; }

private:
  int numWarps;
  int threadsPerWarp;
  int numCTAs;
};

/// warp.load -> tt.load
void populateWarpLoadStorePatterns(RewritePatternSet &patterns,
                                   TypeConverter &typeConverter);

/// warp.expand_dims, warp.broadcast, tt.make_range, tensor arith.constant
void populateWarpTensorPatterns(RewritePatternSet &patterns,
                                TypeConverter &typeConverter);

} // namespace warp
} // namespace triton
} // namespace mlir

#endif // WARP_IR_TO_TRITON_GPU_CONVERSION_H
