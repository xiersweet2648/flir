#include "mlir-ext/Conversion/CommonIRToWarpIR/WarpTypeConverter.h"
#include "mlir-ext/Conversion/CommonIRToWarpIR/InferWarpDistribution.h"

using namespace mlir;
using namespace mlir::triton::warp;

WarpTypeConverter::WarpTypeConverter(MLIRContext *context, int numWarps,
                                     int threadsPerWarp, int numCTAs,
                                     TileShape tileShape)
    : context(context), numWarps(numWarps), threadsPerWarp(threadsPerWarp),
      numCTAs(numCTAs) {
  addConversion([](Type type) { return type; });
  addConversion([this, tileShape](RankedTensorType type) -> Type {
    if (type.getEncoding() || type.getRank() == 0)
      return type;

    auto layout = inferDistribution(this->context, type.getShape(),
                                    this->numWarps, this->threadsPerWarp,
                                    this->numCTAs);
    // With one warp and one CTA, the warp owns the whole tile, including any
    // repetitions beyond sizePerThread * threadsPerWarp.
    if (tileShape == TileShape::WholeTile)
      return type.cloneWithEncoding(layout);

    SmallVector<int64_t> shape;
    for (auto [elements, threads] : llvm::zip(layout.getElementsPerThread(),
                                               layout.getThreadsPerWarp()))
      shape.push_back(elements * threads);
    return RankedTensorType::get(shape, type.getElementType(), layout);
  });

}
