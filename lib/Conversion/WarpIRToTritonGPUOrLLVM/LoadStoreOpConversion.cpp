#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRLayout.h"
#include "mlir-ext/Conversion/WarpIRToTritonGPUOrLLVM/WarpIRToLLVM.h"

namespace mlir::triton::warp {
namespace {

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
    if (!isSingleWarpLayout(cast<RankedTensorType>(op.getSrc().getType())) ||
        !isSingleWarpLayout(cast<RankedTensorType>(op.getType())))
      return rewriter.notifyMatchFailure(op, "requires two single-warp layouts");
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
    if (auto pointer = dyn_cast<RankedTensorType>(op.getPtr().getType())) {
      Attribute encoding = pointer.getEncoding();
      if (isa_and_nonnull<DistributionAttr>(encoding))
        return lower(op, adaptor, rewriter);
      auto blocked = dyn_cast_or_null<gpu::BlockedEncodingAttr>(encoding);
      if (blocked && llvm::all_of(blocked.getWarpsPerCTA(),
                                  [](unsigned count) { return count == 1; }))
        return lower(op, adaptor, rewriter);
    }
    return rewriter.notifyMatchFailure(
        op, "expected a single-warp layout on the pointer tensor");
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

void addWarpTensorToLLVMTypeConversion(LLVMTypeConverter &converter) {
  converter.addConversion(
      [&converter](RankedTensorType type) -> std::optional<Type> {
        auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding());
        if (!layout)
          return std::nullopt;
        auto blocked = type.cloneWithEncoding(asBlockedEncoding(layout));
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
