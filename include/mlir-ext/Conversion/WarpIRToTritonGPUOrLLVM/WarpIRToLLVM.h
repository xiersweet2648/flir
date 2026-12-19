#ifndef WARP_IR_TO_LLVM_H
#define WARP_IR_TO_LLVM_H

#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Conversion/LLVMCommon/Pattern.h"

#include <functional>

namespace mlir::triton::warp {

/// Target-specific emission using the already converted per-thread operands.
using LowerWarpLoad = std::function<LogicalResult(
    LoadOp, LoadOp::Adaptor, ConversionPatternRewriter &)>;
using LowerWarpStore = std::function<LogicalResult(
    StoreOp, StoreOp::Adaptor, ConversionPatternRewriter &)>;
using LowerWarpConvertLayout = std::function<LogicalResult(
    ConvertLayoutOp, ConvertLayoutOp::Adaptor, ConversionPatternRewriter &)>;

void populateWarpIRToLLVMConvertLayoutPatterns(
    LLVMTypeConverter &converter, RewritePatternSet &patterns,
    PatternBenefit benefit, LowerWarpConvertLayout lowerConvertLayout);

void addWarpTensorToLLVMTypeConversion(LLVMTypeConverter &converter);

void populateWarpIRToLLVMMemoryPatterns(LLVMTypeConverter &converter,
                                        RewritePatternSet &patterns,
                                        PatternBenefit benefit,
                                        LowerWarpLoad lowerLoad,
                                        LowerWarpStore lowerStore);

} // namespace mlir::triton::warp

#endif
