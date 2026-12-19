//===- WarpIROps.cpp - WarpIR operation implementations -------------------===//
//
// Part of the LLVM Project, under the Apache License v2.0 with LLVM Exceptions.
// See https://llvm.org/LICENSE.txt for license information.
// SPDX-License-Identifier: Apache-2.0 WITH LLVM-exception
//
//===----------------------------------------------------------------------===//
//
// This file implements WarpIR operations with their verification logic.
//
//===----------------------------------------------------------------------===//

#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"

#include "mlir/IR/Builders.h"
#include "mlir/IR/BuiltinTypes.h"
#include "mlir/IR/OpImplementation.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/STLExtras.h"
#include "llvm/ADT/SmallBitVector.h"
#include "llvm/Support/MathExtras.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::triton::warp;

OpFoldResult ConvertLayoutOp::fold(FoldAdaptor) {
  if (getSrc().getType() == getType())
    return getSrc();
  return {};
}

namespace {
struct ComposeWarpLayoutConversions : OpRewritePattern<ConvertLayoutOp> {
  using OpRewritePattern::OpRewritePattern;

  LogicalResult matchAndRewrite(ConvertLayoutOp op,
                                PatternRewriter &rewriter) const override {
    auto previous = op.getSrc().getDefiningOp<ConvertLayoutOp>();
    if (!previous)
      return failure();
    auto source = cast<RankedTensorType>(previous.getSrc().getType());
    auto result = cast<RankedTensorType>(op.getType());
    if (source == result) {
      rewriter.replaceOp(op, previous.getSrc());
      return success();
    }
    // Compose before the backend classifies the transfer. Two legal shuffles
    // in target layouts may require shared memory when combined.
    if (!isa<DistributionAttr>(source.getEncoding()) ||
        !isa<DistributionAttr>(result.getEncoding()))
      return failure();
    rewriter.modifyOpInPlace(op, [&] { op->setOperand(0, previous.getSrc()); });
    return success();
  }
};
} // namespace

void ConvertLayoutOp::getCanonicalizationPatterns(RewritePatternSet &patterns,
                                                   MLIRContext *context) {
  patterns.add<ComposeWarpLayoutConversions>(context);
}

LogicalResult ConvertLayoutOp::verify() {
  auto src = dyn_cast<RankedTensorType>(getSrc().getType());
  auto dst = dyn_cast<RankedTensorType>(getType());
  if (!src || !dst || !src.getEncoding() || !dst.getEncoding())
    return emitOpError("requires encoded source and result tensors");
  auto srcLayout = dyn_cast<DistributionAttr>(src.getEncoding());
  auto dstLayout = dyn_cast<DistributionAttr>(dst.getEncoding());
  if ((srcLayout && srcLayout.getOrder().size() != src.getRank()) ||
      (dstLayout && dstLayout.getOrder().size() != dst.getRank()))
    return emitOpError("requires each warp distribution order to match its tensor rank");
  if (srcLayout && dstLayout && srcLayout.getWarpSize() != dstLayout.getWarpSize())
    return emitOpError("requires the same warp size on both distributions");
  return success();
}
//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

void LoadOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  effects.emplace_back(MemoryEffects::Read::get(), &getPtrMutable(),
                       triton::GlobalMemory::get());
  if (getIsVolatile())
    effects.emplace_back(MemoryEffects::Write::get());
}

static LogicalResult verifyGlobalTensorAccess(Operation *op, Type valueType,
                                              Value ptr, Value mask,
                                              DistributionAttr distribution) {
  auto valueTensor = dyn_cast<RankedTensorType>(valueType);
  auto ptrTensor = dyn_cast<RankedTensorType>(ptr.getType());
  if (!valueTensor || !ptrTensor || valueTensor.getRank() == 0 ||
      valueTensor.getShape() != ptrTensor.getShape() ||
      valueTensor.getEncoding() != ptrTensor.getEncoding())
    return op->emitOpError(
        "expected value and pointer tensors with matching shape and encoding");

  Attribute encoding = valueTensor.getEncoding();
  if (!encoding && !distribution)
    return op->emitOpError("expected a distributed tensor or layout attribute");
  if (auto warpEncoding = dyn_cast_or_null<DistributionAttr>(encoding)) {
    if (warpEncoding.getOrder().size() != valueTensor.getRank() ||
        (distribution && distribution != warpEncoding))
      return op->emitOpError("inconsistent warp distribution");
  }

  auto pointer = dyn_cast<triton::PointerType>(ptrTensor.getElementType());
  if (!pointer || pointer.getAddressSpace() != 1 ||
      pointer.getPointeeType() != valueTensor.getElementType())
    return op->emitOpError("expected global pointers to the value element type");

  if (mask && mask.getType() != RankedTensorType::get(
                                    valueTensor.getShape(),
                                    IntegerType::get(op->getContext(), 1), encoding))
    return op->emitOpError("expected an i1 mask with matching shape and encoding");
  return success();
}

LogicalResult LoadOp::verify() {
  // The original CommonIR conversion also accepts non-global tensor loads
  // and tensor pointers. The global tensor form has lane-matched operands.
  auto pointers = dyn_cast<RankedTensorType>(getPtr().getType());
  auto pointer = pointers
                     ? dyn_cast<triton::PointerType>(pointers.getElementType())
                     : triton::PointerType{};
  if (!getDistributionAttr() &&
      (!pointer || pointer.getAddressSpace() != 1))
    return success();
  if (Value other = getOther(); other && other.getType() != getType())
    return emitOpError("expected the fallback value to match the result type");
  return verifyGlobalTensorAccess(*this, getType(), getPtr(), getMask(),
                                  getDistributionAttr());
}

void StoreOp::getEffects(
    SmallVectorImpl<SideEffects::EffectInstance<MemoryEffects::Effect>>
        &effects) {
  if (isa<PtrType>(getPtr().getType())) {
    effects.emplace_back(MemoryEffects::Write::get(), &getPtrMutable());
    return;
  }
  effects.emplace_back(MemoryEffects::Write::get(), &getPtrMutable(),
                       triton::GlobalMemory::get());
}

LogicalResult StoreOp::verify() {
  if (isa<RegType>(getValue().getType()) || isa<PtrType>(getPtr().getType())) {
    if (!isa<RegType>(getValue().getType()) ||
        !isa<PtrType>(getPtr().getType()) || getMask())
      return emitOpError("expected a warp register and pointer for a legacy store");
    if (getDistributionAttr())
      return emitOpError("legacy stores use the layout attribute");
    return success();
  }

  if (getLayoutAttr())
    return emitOpError("tensor stores use the distribution attribute");

  return verifyGlobalTensorAccess(*this, getValue().getType(), getPtr(),
                                  getMask(), getDistributionAttr());
}
LogicalResult ExpandDimsOp::verify() {
  auto src = cast<RankedTensorType>(getSrc().getType());
  auto dst = cast<RankedTensorType>(getType());
  if (!src.getEncoding() || !dst.getEncoding())
    return emitOpError("requires encoded source and result tensors");
  int64_t axis = getAxis();
  if (dst.getRank() != src.getRank() + 1 || axis < 0 || axis >= dst.getRank())
    return emitOpError("requires an axis within the result rank");
  auto shape = llvm::to_vector(src.getShape());
  shape.insert(shape.begin() + axis, 1);
  if (ArrayRef<int64_t>(shape) != dst.getShape())
    return emitOpError("result must insert a size-one dimension at axis");
  return success();
}

LogicalResult BroadcastOp::verify() {
  auto src = cast<RankedTensorType>(getSrc().getType());
  auto dst = cast<RankedTensorType>(getType());
  if (!src.getEncoding() || !dst.getEncoding())
    return emitOpError("requires encoded source and result tensors");
  if (src.getRank() != dst.getRank())
    return emitOpError("requires matching ranks");
  for (auto [in, out] : llvm::zip(src.getShape(), dst.getShape()))
    if (in != 1 && in != out)
      return emitOpError("can only broadcast dimensions of size one");
  if (!isa<DistributionAttr>(src.getEncoding()) &&
      !isa<DistributionAttr>(dst.getEncoding()) &&
      src.getEncoding() != dst.getEncoding())
    return emitOpError("requires compatible source and result encodings");
  return success();
}

LogicalResult RegToTensorOp::verify() {
  return success();
}

LogicalResult DistributionAttr::verify(
    function_ref<InFlightDiagnostic()> emitError,
    int64_t warpSize,
    ArrayRef<unsigned int> threadsPerWarp,
    ArrayRef<unsigned int> elementsPerThread,
    ArrayRef<unsigned int> order) {
  if (warpSize <= 0 || threadsPerWarp.empty() ||
      threadsPerWarp.size() != elementsPerThread.size() ||
      order.size() != threadsPerWarp.size())
    return emitError() << "expected consistent non-empty warp distribution dimensions";
  uint64_t numThreads = 1;
  llvm::SmallBitVector seen(order.size());
  for (auto [threads, elements, axis] :
       llvm::zip(threadsPerWarp, elementsPerThread, order)) {
    if (!llvm::isPowerOf2_32(threads) || !llvm::isPowerOf2_32(elements) ||
        axis >= order.size() || seen.test(axis) ||
        numThreads > static_cast<uint64_t>(warpSize) / threads)
      return emitError() << "invalid thread counts, element counts or dimension order";
    seen.set(axis);
    numThreads *= threads;
  }
  if (numThreads != static_cast<uint64_t>(warpSize))
    return emitError() << "thread counts do not match the warp size";
  return success();
}


// LogicalResult MmaAttr::verify(
//     llvm::function_ref<mlir::InFlightDiagnostic()> emitError,
//     MmaKind kind,
//     llvm::ArrayRef<int64_t> instrShape,
//     MmaOperand operand,
//     int64_t elemBitWidth,
//     llvm::ArrayRef<int64_t> repeatOrder,
//     int64_t warpSize) {
//     return success();
// }
