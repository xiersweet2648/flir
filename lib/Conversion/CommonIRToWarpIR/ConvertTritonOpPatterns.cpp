#include "mlir-ext/Conversion/CommonIRToWarpIR/GenericOpConversion.h"
#include "mlir-ext/Conversion/CommonIRToWarpIR/Passes.h"
#include "mlir/Dialect/SCF/IR/SCF.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/Attributes.h"
#include "mlir/Pass/Pass.h"
#include "mlir/Pass/PassManager.h"
#include "mlir/Transforms/DialectConversion.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "mlir/Transforms/Passes.h"
#include "triton/Dialect/Triton/IR/Dialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"
#include "mlir-ext/Dialect/CommonIR/IR/CommonIRDialect.h"
#include "llvm/ADT/StringRef.h"
#include "llvm/Support/LogicalResult.h"


namespace mlir {
namespace triton {
namespace warp {

using namespace mlir::triton;

class ExpandDimsOpConversionPattern
    : public OpConversionPattern<triton::ExpandDimsOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(
      triton::ExpandDimsOp op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto src = adaptor.getSrc();
  
    auto resultType =
        getTypeConverter()->convertType(op.getType());

    if (!resultType)
      return failure();

    auto newOp = rewriter.create<warp::ExpandDimsOp>(
        op.getLoc(), resultType, src, op.getAxisAttr()
    );
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};



class BroadcastOpConversionPattern
    : public OpConversionPattern<triton::BroadcastOp> {

public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(
      triton::BroadcastOp op,
      OpAdaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {

    auto src = adaptor.getSrc();

    // The type converter independently computes a distribution from each
    // tensor's own shape, which is wrong for broadcast: the operand and the
    // broadcasted result must carry the *same* distribution (that's what
    // SameOperandsAndResultEncoding on warp.broadcast requires), since
    // broadcasting only replicates values, it never repartitions them.
    // Instead, take the already-converted operand's encoding and attach it
    // directly to the (still TTIR-shaped) result type. Mirrors FlagTree's own
    // TritonBroadcastPattern in TritonToTritonGPUPass.cpp ("This creates a
    // tensor with the new shape but the argument's layout").
    auto srcType = dyn_cast<RankedTensorType>(src.getType());
    auto srcDist = srcType ? dyn_cast_or_null<DistributionAttr>(srcType.getEncoding())
                           : DistributionAttr();
    if (!srcDist)
      return failure();
    // Same warp tile and same lane/warp distribution as the operand; only the
    // logical shape grows to the broadcasted shape.
    auto logicalShape = cast<RankedTensorType>(op.getType()).getShape();
    auto resDist = DistributionAttr::get(
        getContext(), srcDist.getWarpSize(), srcDist.getThreadsPerWarp(),
        srcDist.getElementsPerThread(), srcDist.getWarpsPerCTA(),
        srcDist.getOrder(), logicalShape);
    auto resultType = RankedTensorType::get(
        srcType.getShape(), srcType.getElementType(), resDist);

    auto newOp = rewriter.create<warp::BroadcastOp>(
        op.getLoc(), resultType, src
    );
    rewriter.replaceOp(op, newOp->getResults());
    return success();
  }
};


class MakeRangeOpConversionPattern : public OpConversionPattern<triton::MakeRangeOp> {
    using OpConversionPattern::OpConversionPattern;
    public:
    MakeRangeOpConversionPattern(TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern<triton::MakeRangeOp>(typeConverter, context){}
    
    LogicalResult
    matchAndRewrite(triton::MakeRangeOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
        SmallVector<Type> retTypes;
        if (failed(this->getTypeConverter()->convertTypes(op->getResultTypes(),
                                                      retTypes)))
                return failure();
        auto resultTensorType = dyn_cast<RankedTensorType>(retTypes[0]);
        auto _prod = 1;
        for (auto dim : resultTensorType.getShape()) {
            _prod *= dim;
        }
        rewriter.modifyOpInPlace(op, [&]() {
            op.setEndAttr(rewriter.getI32IntegerAttr(_prod));
        });
        rewriter.replaceOpWithNewOp<triton::MakeRangeOp>(op, retTypes, adaptor.getOperands(),
                                    op->getAttrs());
        return success();
    }
};

class LoadOpConversionPattern : public OpConversionPattern<triton::LoadOp> {
  using OpConversionPattern::OpConversionPattern;
  public:
 
  LoadOpConversionPattern(TypeConverter &typeConverter, MLIRContext *context)
      : OpConversionPattern<triton::LoadOp>(typeConverter, context) {}

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto tensorTy = dyn_cast<RankedTensorType>(op.getResult().getType());
    auto resultTy = getTypeConverter()->convertType(op.getResult().getType());
    auto newOp = rewriter.create<warp::LoadOp>(
        op.getLoc(), TypeRange{resultTy}, 
        adaptor.getPtr(), adaptor.getMask(), adaptor.getOther(),
        op.getBoundaryCheckAttr(), op.getPaddingAttr(), op.getCacheAttr(),
        op.getEvictAttr(), op.getIsVolatileAttr(), op.getFlagtreeHintsAttr()
    );
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, newOp->getResults());
    return success();
}
};

// Tensor-typed arith.constant must follow the type converter, otherwise its
// users (already converted to the per-warp tile type) see a type mismatch.
// Mirrors ArithConstantPattern in Triton's TritonToTritonGPU.
class ArithConstantPattern : public OpConversionPattern<arith::ConstantOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(arith::ConstantOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto retType = dyn_cast_or_null<RankedTensorType>(
        getTypeConverter()->convertType(op.getType()));
    if (!retType)
      return failure();
    auto value = dyn_cast<DenseElementsAttr>(adaptor.getValue());
    if (!value)
      return rewriter.notifyMatchFailure(op, "expected a dense tensor constant");
    if (!value.isSplat())
      return rewriter.notifyMatchFailure(
          op, "only splat tensor constants are supported for now");
    value = value.resizeSplat(retType);
    auto newOp = rewriter.replaceOpWithNewOp<arith::ConstantOp>(op, retType, value);
    newOp->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    return success();
  }
};

void populateTritonPatterns(RewritePatternSet &patterns,
                            TypeConverter &typeConverter, 
                            int numWarps, int threadsPerWarp, int numCTAs){
    MLIRContext *context = patterns.getContext();
    patterns.add<LoadOpConversionPattern, MakeRangeOpConversionPattern, 
                 ExpandDimsOpConversionPattern, BroadcastOpConversionPattern,
                 ArithConstantPattern>(typeConverter,context);

}

// scf.for is "structurally agnostic" to the element types flowing through
// it: it just needs (a) the region's block arguments (induction var +
// iter_args) and (b) its own result types updated to match the
// already-converted operands. Adapted from FlagTree's own SCFForPattern
// (lib/Conversion/TritonToTritonGPU/TritonToTritonGPUPass.cpp), which in
// turn borrows from upstream MLIR's ConvertForOpTypes.
class WarpSCFForPattern : public OpConversionPattern<scf::ForOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(scf::ForOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    auto newOp =
        cast<scf::ForOp>(rewriter.cloneWithoutRegions(*op.getOperation()));
    rewriter.inlineRegionBefore(op.getRegion(), newOp.getRegion(),
                                newOp.getRegion().end());
    if (failed(rewriter.convertRegionTypes(&newOp.getRegion(),
                                           *getTypeConverter())))
      return rewriter.notifyMatchFailure(op, "could not convert body types");

    newOp->setOperands(adaptor.getOperands());

    SmallVector<Type> newResultTypes;
    if (failed(getTypeConverter()->convertTypes(op.getResultTypes(),
                                                newResultTypes)))
      return rewriter.notifyMatchFailure(op, "not a 1:1 type conversion");
    for (auto it : llvm::zip(newOp.getResults(), newResultTypes))
      std::get<0>(it).setType(std::get<1>(it));

    rewriter.replaceOp(op, newOp.getResults());
    return success();
  }
};

void populateSCFPatterns(RewritePatternSet &patterns,
                         TypeConverter &typeConverter) {
  MLIRContext *context = patterns.getContext();
  patterns.add<WarpSCFForPattern, GenericOpPattern<scf::YieldOp>>(
      typeConverter, context);
}

} // namespace warp
} // namespace triton
} // namespace mlir