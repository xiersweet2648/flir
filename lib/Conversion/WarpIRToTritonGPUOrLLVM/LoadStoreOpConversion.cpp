#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToTritonGPU.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "triton/Dialect/Triton/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace warp {
namespace {

/// warp.load -> tt.load.
///
/// The lane distribution is carried by the encoding of the result type, so once
/// the type converter has mapped `#warp.distributed` to `#ttg.blocked` the op is
/// simply re-created: every attribute of warp.load mirrors tt.load.
class WarpLoadOpPattern : public OpConversionPattern<warp::LoadOp> {
public:
  using OpConversionPattern<warp::LoadOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getResult().getType());
    if (!resultType)
      return failure();
    rewriter.replaceOpWithNewOp<triton::LoadOp>(
        op, TypeRange{resultType}, adaptor.getOperands(),
        op->getAttrDictionary().getValue());
    return success();
  }
};

} // namespace

void populateWarpLoadStorePatterns(RewritePatternSet &patterns,
                                   TypeConverter &typeConverter) {
  patterns.add<WarpLoadOpPattern>(typeConverter, patterns.getContext());
}

} // namespace warp
} // namespace triton
} // namespace mlir
