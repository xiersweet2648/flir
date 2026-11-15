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
#include "mlir/Interfaces/SideEffectInterfaces.h"

#include "triton/Tools/Sys/GetEnv.hpp"
#include "llvm/ADT/STLExtras.h"
#include <cstdint>

using namespace mlir;
using namespace mlir::triton::warp;
//===----------------------------------------------------------------------===//
// LoadOp
//===----------------------------------------------------------------------===//

LogicalResult LoadOp::verify() {
  return success();
}

LogicalResult StoreOp::verify() {
  return success();
}
LogicalResult ExpandDimsOp::verify() {
  return success();
}

LogicalResult BroadcastOp::verify() {
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  auto dstTy = cast<RankedTensorType>(getResult().getType());
  if (srcTy.getRank() != dstTy.getRank())
    return emitOpError("source and result must have the same rank");
  auto s = dyn_cast_or_null<DistributionAttr>(srcTy.getEncoding());
  auto d = dyn_cast_or_null<DistributionAttr>(dstTy.getEncoding());
  if (!s && !d)
    return success();
  if (!s || !d)
    return emitOpError("source and result must both carry a distribution");
  // Broadcast only replicates values: the lane/warp distribution must not
  // change. Only the logical shape may differ (size-1 dims grow).
  if (s.getWarpSize() != d.getWarpSize() ||
      s.getThreadsPerWarp() != d.getThreadsPerWarp() ||
      s.getElementsPerThread() != d.getElementsPerThread() ||
      s.getWarpsPerCTA() != d.getWarpsPerCTA() || s.getOrder() != d.getOrder())
    return emitOpError("requires the same distribution (apart from "
                       "logical_shape) for source and result");
  for (auto [sl, dl] : llvm::zip(s.getLogicalShape(), d.getLogicalShape()))
    if (sl != dl && sl != 1)
      return emitOpError("can only broadcast logical dimensions of size 1");
  return success();
}

LogicalResult ConvertLayoutOp::verify() {
  auto srcTy = cast<RankedTensorType>(getSrc().getType());
  auto dstTy = cast<RankedTensorType>(getResult().getType());
  if (srcTy.getRank() != dstTy.getRank())
    return emitOpError("source and result must have the same rank");
  auto s = dyn_cast_or_null<DistributionAttr>(srcTy.getEncoding());
  auto d = dyn_cast_or_null<DistributionAttr>(dstTy.getEncoding());
  if (s && d && s.getLogicalShape() != d.getLogicalShape())
    return emitOpError("logical shape must not change");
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
    ArrayRef<unsigned int> warpsPerCTA,
    ArrayRef<unsigned int> order,
    ArrayRef<int64_t> logicalShape) {
  size_t rank = logicalShape.size();
  if (threadsPerWarp.size() != rank || elementsPerThread.size() != rank ||
      warpsPerCTA.size() != rank || order.size() != rank)
    return emitError() << "threadsPerWarp, elements_per_thread, order and "
                          "logical_shape must have the same rank";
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