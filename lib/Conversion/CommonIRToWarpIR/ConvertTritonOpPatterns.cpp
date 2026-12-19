#include "mlir-ext/Conversion/CommonIRToWarpIR/Passes.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"

namespace mlir::triton::warp {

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
  
    auto resultType =
        getTypeConverter()->convertType(op.getType());

    if (!resultType)
      return failure();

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

bool isGlobalTensorMemoryAccess(Type valueType, Value ptr) {
  auto value = dyn_cast<RankedTensorType>(valueType);
  auto pointers = dyn_cast<RankedTensorType>(ptr.getType());
  if (!value || !pointers || value.getRank() == 0 || value.getEncoding() ||
      pointers.getEncoding())
    return false;
  auto pointer = dyn_cast<triton::PointerType>(pointers.getElementType());
  return pointer && pointer.getAddressSpace() == 1;
}

class LoadOpConversionPattern : public OpConversionPattern<triton::LoadOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::LoadOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isa<RankedTensorType>(op.getType()))
      return failure();

    Type resultType = getTypeConverter()->convertType(op.getType());
    auto load = warp::LoadOp::create(
        rewriter, op.getLoc(), resultType, adaptor.getPtr(), adaptor.getMask(),
        adaptor.getOther(), op.getBoundaryCheckAttr(), op.getPaddingAttr(),
        op.getCacheAttr(), op.getEvictAttr(), op.getIsVolatileAttr(),
        op.getFlagtreeHintsAttr(), /*distribution=*/nullptr);
    load->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.replaceOp(op, load.getResult());
    return success();
  }
};

class StoreOpConversionPattern : public OpConversionPattern<triton::StoreOp> {
public:
  using OpConversionPattern::OpConversionPattern;

  LogicalResult
  matchAndRewrite(triton::StoreOp op, OpAdaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (!isGlobalTensorMemoryAccess(op.getValue().getType(), op.getPtr()))
      return failure();

    auto store = warp::StoreOp::create(
        rewriter, op.getLoc(), adaptor.getValue(), adaptor.getPtr(),
        adaptor.getMask(), op.getBoundaryCheckAttr(), op.getCacheAttr(),
        op.getEvictAttr(), op->getAttrOfType<BoolAttr>("tt.is_volatile"),
        op->getAttrOfType<StringAttr>("tt.flagtree_hints"),
        /*distribution=*/nullptr, /*layout=*/nullptr);
    store->setDiscardableAttrs(op->getDiscardableAttrDictionary());
    rewriter.eraseOp(op);
    return success();
  }
};

void populateTritonMemoryPatterns(RewritePatternSet &patterns,
                                  TypeConverter &typeConverter) {
  patterns.add<LoadOpConversionPattern, StoreOpConversionPattern>(
      typeConverter, patterns.getContext(), PatternBenefit(2));
}

void populateSIMTViewPatterns(RewritePatternSet &patterns,
                              ConversionTarget &target,
                              TypeConverter &typeConverter) {
  target.addDynamicallyLegalOp<triton::ExpandDimsOp, triton::BroadcastOp>(
      [&](Operation *op) { return typeConverter.isLegal(op); });
  patterns.add<ExpandDimsOpConversionPattern, BroadcastOpConversionPattern>(
      typeConverter, patterns.getContext());
}

void populateTritonPatterns(RewritePatternSet &patterns,
                            TypeConverter &typeConverter, int numWarps,
                            int threadsPerWarp, int numCTAs) {
  patterns.add<MakeRangeOpConversionPattern, ExpandDimsOpConversionPattern,
               BroadcastOpConversionPattern>(typeConverter,
                                             patterns.getContext());
  populateTritonMemoryPatterns(patterns, typeConverter);
}

} // namespace mlir::triton::warp
