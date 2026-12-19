#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRLayout.h"
#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToLLVM.h"

namespace mlir::triton::warp {
namespace {

bool hasSingleCTA(Operation *op) {
  auto module = op->getParentOfType<ModuleOp>();
  return module && gpu::TritonGPUDialect::getNumCTAs(module) == 1;
}

template <typename Op>
class LayoutViewConversion : public ConvertOpToLLVMPattern<Op> {
  using Adaptor = typename Op::Adaptor;
  using Lower = std::function<LogicalResult(
      Op, Adaptor, ConversionPatternRewriter &)>;

public:
  LayoutViewConversion(LLVMTypeConverter &converter, PatternBenefit benefit,
                        Lower lower)
      : ConvertOpToLLVMPattern<Op>(converter, benefit),
        lower(std::move(lower)) {}

  LogicalResult matchAndRewrite(
      Op op, Adaptor adaptor,
      ConversionPatternRewriter &rewriter) const override {
    if (!hasSingleCTA(op) ||
        !isSingleCTALayout(cast<RankedTensorType>(op.getSrc().getType())) ||
        !isSingleCTALayout(cast<RankedTensorType>(op.getType())))
      return rewriter.notifyMatchFailure(op, "requires two single-CTA layouts");
    return lower(op, adaptor, rewriter);
  }

private:
  Lower lower;
};

template <typename Op>
class MemoryOpConversion : public ConvertOpToLLVMPattern<Op> {
  using Adaptor = typename Op::Adaptor;
  using Lower = std::function<LogicalResult(
      Op, Adaptor, ConversionPatternRewriter &)>;

public:
  MemoryOpConversion(LLVMTypeConverter &converter, PatternBenefit benefit,
                     Lower lower)
      : ConvertOpToLLVMPattern<Op>(converter, benefit),
        lower(std::move(lower)) {}

  LogicalResult
  matchAndRewrite(Op op, Adaptor adaptor,
                  ConversionPatternRewriter &rewriter) const override {
    if (auto pointer = dyn_cast<RankedTensorType>(op.getPtr().getType());
        pointer && hasSingleCTA(op) && isSingleCTALayout(pointer))
      return lower(op, adaptor, rewriter);
    return rewriter.notifyMatchFailure(
        op, "expected a single-CTA layout on the pointer tensor");
  }

private:
  Lower lower;
};

} // namespace

void populateWarpIRToLLVMConvertLayoutPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    PatternBenefit benefit, LowerWarpConvertLayout lowerConvertLayout) {
  patterns.add<LayoutViewConversion<ConvertLayoutOp>>(converter, benefit,
                                          std::move(lowerConvertLayout));
}

void populateWarpIRToLLVMViewPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    PatternBenefit benefit, LowerWarpExpandDims lowerExpandDims,
    LowerWarpBroadcast lowerBroadcast) {
  patterns.add<LayoutViewConversion<ExpandDimsOp>>(
      converter, benefit, std::move(lowerExpandDims));
  patterns.add<LayoutViewConversion<BroadcastOp>>(
      converter, benefit, std::move(lowerBroadcast));
}

void addWarpTensorToLLVMTypeConversion(LLVMTypeConverter &converter,
                                      unsigned numWarps) {
  converter.addConversion(
      [&converter, numWarps](RankedTensorType type) -> std::optional<Type> {
        auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding());
        if (!layout)
          return std::nullopt;
        auto blocked = type.cloneWithEncoding(
            asBlockedEncoding(layout, type.getShape(), numWarps));
        Type element = converter.convertType(type.getElementType());
        if (!element)
          return Type{};
        SmallVector<Type> fields(gpu::getTotalElemsPerThread(blocked), element);
        return LLVM::LLVMStructType::getLiteral(type.getContext(), fields);
      });
}

void populateWarpIRToLLVMMemoryPatterns(LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns,
                                        PatternBenefit benefit,
                                        LowerWarpLoad lowerLoad,
                                        LowerWarpStore lowerStore) {
  patterns.add<MemoryOpConversion<LoadOp>>(converter, benefit,
                                           std::move(lowerLoad));
  patterns.add<MemoryOpConversion<StoreOp>>(converter, benefit,
                                            std::move(lowerStore));
}

} // namespace mlir::triton::warp
