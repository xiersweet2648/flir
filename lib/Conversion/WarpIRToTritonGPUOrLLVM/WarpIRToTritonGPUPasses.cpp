#include "mlir-ext/Conversion/CommonIRToWarpIR/CommonIRToWarpIR.h"
#include "mlir-ext/Conversion/CommonIRToWarpIR/GenericOpConversion.h"
#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/Passes.h"
#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToTritonGPU.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/BuiltinAttributes.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Transforms/DialectConversion.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir {
namespace triton {
namespace warp {
#define GEN_PASS_DEF_WARPIRTOTRITONGPU
#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/Passes.h.inc"
} // namespace warp
} // namespace triton
} // namespace mlir

#define DEBUG_TYPE "warpir-to-ttgir-conversion"

namespace mlir {
namespace triton {
namespace warp {

//===----------------------------------------------------------------------===//
// Type converter
//===----------------------------------------------------------------------===//

WarpToTritonGPUTypeConverter::WarpToTritonGPUTypeConverter(
    MLIRContext *context, int numWarps, int threadsPerWarp, int numCTAs)
    : numWarps(numWarps), threadsPerWarp(threadsPerWarp), numCTAs(numCTAs) {
  addConversion([](Type type) { return type; });

  addConversion([context, numWarps, threadsPerWarp,
                 numCTAs](RankedTensorType type) -> std::optional<Type> {
    auto dist = dyn_cast_or_null<DistributionAttr>(type.getEncoding());
    if (!dist)
      return type;

    ArrayRef<int64_t> shape = dist.getLogicalShape();
    if (static_cast<int64_t>(shape.size()) != type.getRank())
      return Type(); // inconsistent attribute: fail the conversion

    if (dist.getThreadsPerWarp().size() != shape.size() ||
        dist.getWarpsPerCTA().size() != shape.size())
      return Type();

    // Rebuild exactly the layout WarpIR recorded (lane AND warp distribution).
    // It must not be re-derived from the shape: e.g. a broadcast result keeps
    // the layout of its operand, which is not the default layout of its shape.
    // Only the CTA layout is taken from Triton's default derivation.
    auto defaultBlocked = gpu::getDefaultBlockedEncoding(
        context, shape, numWarps, threadsPerWarp, numCTAs);
    auto blocked = gpu::BlockedEncodingAttr::get(
        context, dist.getElementsPerThread(), dist.getThreadsPerWarp(),
        dist.getWarpsPerCTA(), dist.getOrder(), defaultBlocked.getCTALayout());

    return RankedTensorType::get(shape, type.getElementType(), blocked);
  });
}

//===----------------------------------------------------------------------===//
// Patterns
//===----------------------------------------------------------------------===//
namespace {

/// Re-creates `SrcOp` as `DstOp` with converted result types; attributes are
/// carried over unchanged.
template <class SrcOp, class DstOp>
class RetypeOpPattern : public OpConversionPattern<SrcOp> {
public:
  using OpConversionPattern<SrcOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(SrcOp op, typename SrcOp::Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    SmallVector<Type> resultTypes;
    if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      resultTypes)))
      return failure();
    rewriter.replaceOpWithNewOp<DstOp>(op, resultTypes, adaptor.getOperands(),
                                       op->getAttrDictionary().getValue());
    return success();
  }
};

/// WarpIR shrinks `tt.make_range` to the warp tile. Restore the logical extent.
class MakeRangeRestorePattern : public OpConversionPattern<triton::MakeRangeOp> {
public:
  using OpConversionPattern<triton::MakeRangeOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!newType || newType == op.getType())
      return failure();
    int32_t start = op.getStart();
    int32_t end = start + static_cast<int32_t>(newType.getDimSize(0));
    rewriter.replaceOpWithNewOp<triton::MakeRangeOp>(op, newType, start, end);
    return success();
  }
};

/// Tensor-typed arith.constant follows the type converter (splat only).
class ArithConstantRestorePattern
    : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern<arith::ConstantOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!newType || newType == op.getType())
      return failure();
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (!value || !value.isSplat())
      return rewriter.notifyMatchFailure(
          op, "only splat tensor constants are supported for now");
    rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, newType,
                                                   value.resizeSplat(newType));
    return success();
  }
};

/// warp.convert_layout -> ttg.convert_layout.
class WarpConvertLayoutPattern
    : public OpConversionPattern<warp::ConvertLayoutOp> {
public:
  using OpConversionPattern<warp::ConvertLayoutOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::ConvertLayoutOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    Type resultType = getTypeConverter()->convertType(op.getType());
    if (!resultType)
      return failure();
    rewriter.replaceOpWithNewOp<gpu::ConvertLayoutOp>(op, resultType,
                                                      adaptor.getSrc());
    return success();
  }
};

/// warp.expand_dims -> tt.expand_dims.
/// TritonGPU requires the operand of tt.expand_dims to carry a slice encoding
/// of the result layout; same approach as Triton's own TritonExpandDimsPattern.
class WarpExpandDimsPattern : public OpConversionPattern<warp::ExpandDimsOp> {
public:
  using OpConversionPattern<warp::ExpandDimsOp>::OpConversionPattern;

  LogicalResult
  matchAndRewrite(warp::ExpandDimsOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto retTy = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    auto srcTy = dyn_cast<RankedTensorType>(adaptor.getSrc().getType());
    if (!retTy || !srcTy)
      return failure();
    auto parent = dyn_cast_or_null<gpu::BlockedEncodingAttr>(retTy.getEncoding());
    if (!parent)
      return failure();
    Attribute sliceEnc =
        gpu::SliceEncodingAttr::get(getContext(), op.getAxis(), parent);
    auto newSrcTy = srcTy.cloneWithEncoding(sliceEnc);
    Value src = adaptor.getSrc();
    if (newSrcTy != srcTy)
      src = gpu::ConvertLayoutOp::create(rewriter, op.getLoc(), newSrcTy, src);
    rewriter.replaceOpWithNewOp<triton::ExpandDimsOp>(op, src, op.getAxis());
    return success();
  }
};

} // namespace

void populateWarpTensorPatterns(RewritePatternSet &patterns,
                                TypeConverter &typeConverter) {
  MLIRContext *context = patterns.getContext();
  patterns.add<WarpExpandDimsPattern, WarpConvertLayoutPattern,
               RetypeOpPattern<warp::BroadcastOp, triton::BroadcastOp>,
               MakeRangeRestorePattern, ArithConstantRestorePattern>(
      typeConverter, context);
}

//===----------------------------------------------------------------------===//
// Pass
//===----------------------------------------------------------------------===//

class WarpIRToTritonGPUPass
    : public impl::WarpIRToTritonGPUBase<WarpIRToTritonGPUPass> {
public:
  using impl::WarpIRToTritonGPUBase<
      WarpIRToTritonGPUPass>::WarpIRToTritonGPUBase;

  void runOnOperation() override {
    if (target.getValue().empty()) {
      mlir::emitError(getOperation().getLoc(),
                      "'convert-warpir-to-ttgir' requires 'target' option to "
                      "be set");
      return signalPassFailure();
    }

    MLIRContext *context = &getContext();
    ModuleOp mod = getOperation();

    WarpToTritonGPUTypeConverter typeConverter(context, numWarps, threadsPerWarp,
                                               numCTAs);

    RewritePatternSet patterns(context);
    populateWarpLoadStorePatterns(patterns, typeConverter);
    populateWarpTensorPatterns(patterns, typeConverter);
    // Same arith / triton re-typing patterns that CommonIRToWarpIR uses.
    populateGenericPatterns(patterns, typeConverter);
    // scf.for/scf.yield: reuse the same structural pattern as
    // CommonIRToWarpIR (declared in CommonIRToWarpIR.h); this pass has the
    // symmetric gap for the same reason.
    populateSCFPatterns(patterns, typeConverter);

    ConversionTarget convTarget(*context);
    convTarget.addLegalOp<ModuleOp>();
    // Every warp.* op must be gone afterwards.
    convTarget.addIllegalDialect<WarpIRDialect>();
    convTarget.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp f) {
      return typeConverter.isSignatureLegal(f.getFunctionType()) &&
             typeConverter.isLegal(&f.getBody());
    });
    // Anything else is legal once none of its types carries #warp.distributed.
    convTarget.markUnknownOpDynamicallyLegal(
        [&](Operation *op) { return typeConverter.isLegal(op); });

    Builder b(context);
    mod->setAttr(triton::gpu::AttrNumWarpsName,
                 b.getI32IntegerAttr(numWarps));
    mod->setAttr(triton::gpu::AttrNumThreadsPerWarp,
                 b.getI32IntegerAttr(threadsPerWarp));
    mod->setAttr(triton::gpu::AttrNumCTAsName, b.getI32IntegerAttr(numCTAs));
    mod->setAttr(triton::gpu::AttrTargetName,
                 b.getStringAttr(target.getValue()));

    if (failed(applyPartialConversion(mod, convTarget, std::move(patterns))))
      return signalPassFailure();
  }
};

} // namespace warp
} // namespace triton
} // namespace mlir
