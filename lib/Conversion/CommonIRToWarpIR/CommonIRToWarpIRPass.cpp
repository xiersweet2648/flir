#include "mlir-ext/Conversion/CommonIRToWarpIR/Passes.h"
#include "mlir-ext/Conversion/CommonIRToWarpIR/WarpTypeConverter.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "triton/Dialect/TritonGPU/IR/Dialect.h"

namespace mlir::triton::warp {

#define GEN_PASS_DEF_COMMONIRTOWARPIR
#define GEN_PASS_DEF_TRITONSIMTTOWARPIR
#include "mlir-ext/Conversion/CommonIRToWarpIR/Passes.h.inc"

static void setLegalityForTarget(ConversionTarget &target,
                                 const WarpTypeConverter &typeConverter) {
  target.addLegalDialect<WarpIRDialect>();
  target.addLegalOp<ModuleOp, arith::ConstantOp>();
  target.addDynamicallyLegalDialect<math::MathDialect, TritonDialect,
                                    arith::ArithDialect>(
      [&](Operation *op) { return typeConverter.isLegal(op); });
  target.addDynamicallyLegalOp<triton::FuncOp>([&](triton::FuncOp op) {
    return typeConverter.isSignatureLegal(op.getFunctionType()) &&
           typeConverter.isLegal(&op.getBody());
  });
  target.addDynamicallyLegalOp<triton::LoadOp>([](triton::LoadOp op) {
    return !isa<RankedTensorType>(op.getType());
  });
  target.addDynamicallyLegalOp<triton::StoreOp>([&](triton::StoreOp op) {
    return !isGlobalTensorMemoryAccess(op.getValue().getType(), op.getPtr()) &&
           typeConverter.isLegal(op);
  });
}

class CommonIRToWarpIRPass
    : public impl::CommonIRToWarpIRBase<CommonIRToWarpIRPass> {
public:
  using CommonIRToWarpIRBase::CommonIRToWarpIRBase;

  void runOnOperation() override {
    MLIRContext &context = getContext();
    WarpTypeConverter typeConverter(&context, numWarps, threadsPerWarp, numCTAs);
    RewritePatternSet patterns(&context);
    ConversionTarget target(context);
    populateTritonPatterns(patterns, typeConverter, numWarps, threadsPerWarp,
                           numCTAs);
    populateGenericPatterns(patterns, typeConverter);
    populateCommonIRPatterns(patterns, typeConverter);
    setLegalityForTarget(target, typeConverter);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

static void setMemoryLegalityForTarget(ConversionTarget &target) {
  target.addLegalDialect<WarpIRDialect>();
  target.addLegalOp<ModuleOp, UnrealizedConversionCastOp>();
  target.addDynamicallyLegalOp<triton::LoadOp>([](triton::LoadOp op) {
    return !isGlobalTensorMemoryAccess(op.getType(), op.getPtr());
  });
  target.addDynamicallyLegalOp<triton::StoreOp>([](triton::StoreOp op) {
    return !isGlobalTensorMemoryAccess(op.getValue().getType(), op.getPtr());
  });
}

class TritonSIMTToWarpIRPass
    : public impl::TritonSIMTToWarpIRBase<TritonSIMTToWarpIRPass> {
public:
  using TritonSIMTToWarpIRBase::TritonSIMTToWarpIRBase;

  void runOnOperation() override {
    // Splitting the address calculation across warps or CTAs requires offsets
    // in the pointer expression. Only convert where the CTA is a single warp.
    if (numWarps != 1 || numCTAs != 1)
      return;

    MLIRContext &context = getContext();
    WarpTypeConverter typeConverter(&context, numWarps, threadsPerWarp, numCTAs,
                                    WarpTypeConverter::TileShape::WholeTile);
    // Resolve boundaries with the surrounding TTIR during TTGIR conversion.
    auto materialize = [](OpBuilder &builder, RankedTensorType type,
                          ValueRange inputs, Location loc) -> Value {
      return UnrealizedConversionCastOp::create(builder, loc, type, inputs)
          .getResult(0);
    };
    typeConverter.addSourceMaterialization(materialize);
    typeConverter.addTargetMaterialization(materialize);
    RewritePatternSet patterns(&context);
    ConversionTarget target(context);
    populateTritonMemoryPatterns(patterns, typeConverter);
    setMemoryLegalityForTarget(target);
    populateSIMTValuePatterns(patterns, target, typeConverter);
    populateSIMTViewPatterns(patterns, target, typeConverter);
    if (failed(applyPartialConversion(getOperation(), target,
                                      std::move(patterns))))
      signalPassFailure();
  }
};

} // namespace mlir::triton::warp
