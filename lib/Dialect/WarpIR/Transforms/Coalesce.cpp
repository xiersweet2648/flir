#include "mlir-ext/Dialect/WarpIR/Transforms/Coalesce.h"
#include "mlir-ext/Dialect/WarpIR/IR/WarpIRDialect.h"
#include "mlir/Analysis/SliceAnalysis.h"
#include "mlir/Dialect/Arith/IR/Arith.h"
#include "mlir/IR/PatternMatch.h"
#include "mlir/IR/TypeUtilities.h"
#include "mlir/Transforms/GreedyPatternRewriteDriver.h"
#include "llvm/ADT/MapVector.h"
#include "llvm/ADT/bit.h"
#include <numeric>
#include <optional>

namespace mlir::triton::warp {
namespace {

struct Axis {
  uint64_t contiguous = 1;
  uint64_t alignment = 1;
  uint64_t constantRun = 1;
};

struct ValueFacts {
  SmallVector<Axis> axes;
  std::optional<uint64_t> constant;
};

constexpr uint64_t maxAlignment = uint64_t{1} << 62;

uint64_t powerOfTwoDivisor(uint64_t value) {
  return std::min(maxAlignment, value ? value & -value : maxAlignment);
}

uint64_t multiplyAlignment(uint64_t lhs, uint64_t rhs) {
  return lhs > maxAlignment / rhs ? maxAlignment : lhs * rhs;
}

ArrayRef<int64_t> getShape(Value value) {
  if (auto type = dyn_cast<RankedTensorType>(value.getType()))
    return type.getShape();
  return {};
}

void applyHint(MutableArrayRef<Axis> axes, Attribute hint,
               uint64_t Axis::*field) {
  if (auto integer = dyn_cast_or_null<IntegerAttr>(hint)) {
    if (axes.size() == 1 && integer.getInt() > 0)
      axes.front().*field = integer.getInt();
  } else if (auto dense = dyn_cast_or_null<DenseIntElementsAttr>(hint)) {
    if (dense.getNumElements() != axes.size())
      return;
    for (auto [axis, value] : llvm::zip(axes, dense.getValues<APInt>()))
      if (value.isStrictlyPositive())
        axis.*field = value.getLimitedValue(maxAlignment);
  }
}

// Track only facts needed for the memory pointer DAG. Unknown values contribute
// unit contiguity and alignment, and explicit Triton hints refine these facts.
class PointerAnalysis {
public:
  ValueFacts get(Value value) {
    if (auto it = cache.find(value); it != cache.end())
      return it->second;
    ValueFacts facts = infer(value);
    auto getHint = [&](StringRef name) -> Attribute {
      if (Operation *def = value.getDefiningOp())
        return def->getDiscardableAttr(name);
      auto arg = cast<BlockArgument>(value);
      if (arg.getOwner()->isEntryBlock())
        if (auto func = dyn_cast<triton::FuncOp>(arg.getOwner()->getParentOp()))
          return func.getArgAttr(arg.getArgNumber(), name);
      return {};
    };
    applyHint(facts.axes, getHint("tt.contiguity"), &Axis::contiguous);
    applyHint(facts.axes, getHint("tt.divisibility"), &Axis::alignment);
    applyHint(facts.axes, getHint("tt.constancy"), &Axis::constantRun);
    cache.try_emplace(value, facts);
    return facts;
  }

private:
  ValueFacts infer(Value value) {
    auto shape = getShape(value);
    ValueFacts facts{SmallVector<Axis>(std::max<size_t>(shape.size(), 1)), {}};
    Operation *def = value.getDefiningOp();
    if (!def)
      return facts;

    if (auto range = dyn_cast<triton::MakeRangeOp>(def)) {
      facts.axes[0] = {static_cast<uint64_t>(range.getEnd() - range.getStart()),
                       powerOfTwoDivisor(range.getStart()), 1};
    } else if (auto constant = dyn_cast<arith::ConstantOp>(def)) {
      if (auto integer = dyn_cast<IntegerAttr>(constant.getValue()))
        facts.constant = integer.getValue().zextOrTrunc(64).getZExtValue();
      if (auto dense = dyn_cast<DenseIntElementsAttr>(constant.getValue());
          dense && dense.isSplat())
        facts.constant =
            dense.getSplatValue<APInt>().zextOrTrunc(64).getZExtValue();
      if (facts.constant) {
        for (auto [dim, axis] : llvm::enumerate(facts.axes))
          axis = {1, powerOfTwoDivisor(*facts.constant),
                  shape.empty() ? 1 : static_cast<uint64_t>(shape[dim])};
      }
    } else if (auto splat = dyn_cast<triton::SplatOp>(def)) {
      auto src = get(splat.getSrc());
      facts.constant = src.constant;
      for (auto [axis, extent] : llvm::zip(facts.axes, shape))
        axis = {1, src.axes.front().alignment, static_cast<uint64_t>(extent)};
    } else if (auto expand = dyn_cast<ExpandDimsOp>(def)) {
      facts = get(expand.getSrc());
      uint64_t alignment = facts.constant ? powerOfTwoDivisor(*facts.constant) : 0;
      if (!facts.constant)
        for (Axis axis : facts.axes)
          alignment =
              std::gcd(alignment, axis.contiguous > 1 ? 1 : axis.alignment);
      if (getShape(expand.getSrc()).empty())
        facts.axes.clear();
      facts.axes.insert(facts.axes.begin() + expand.getAxis(), {1, alignment, 1});
    } else if (auto broadcast = dyn_cast<BroadcastOp>(def)) {
      facts = get(broadcast.getSrc());
      for (auto [axis, extent, oldExtent] :
           llvm::zip(facts.axes, shape, getShape(broadcast.getSrc())))
        if (oldExtent == 1)
          axis.constantRun = extent;
    } else if (auto convert = dyn_cast<ConvertLayoutOp>(def)) {
      return get(convert.getSrc());
    } else if (isa<arith::AddIOp, arith::MulIOp, triton::AddPtrOp>(def)) {
      auto lhs = get(def->getOperand(0));
      auto rhs = get(def->getOperand(1));
      if (lhs.axes.size() != facts.axes.size() ||
          rhs.axes.size() != facts.axes.size())
        return facts;
      if (isa<arith::MulIOp>(def)) {
        for (auto [axis, l, r] : llvm::zip(facts.axes, lhs.axes, rhs.axes)) {
          axis.contiguous = std::max(rhs.constant == 1 ? l.contiguous : 1,
                                     lhs.constant == 1 ? r.contiguous : 1);
          axis.alignment = multiplyAlignment(
              l.contiguous > 1 && rhs.constant != 1 ? 1 : l.alignment,
              r.contiguous > 1 && lhs.constant != 1 ? 1 : r.alignment);
          axis.constantRun = std::gcd(l.constantRun, r.constantRun);
        }
        if (lhs.constant && rhs.constant)
          facts.constant = *lhs.constant * *rhs.constant;
      } else {
        uint64_t elementBytes = 1;
        if (isa<triton::AddPtrOp>(def)) {
          Type element = getElementTypeOrSelf(value.getType());
          auto pointee = cast<triton::PointerType>(element).getPointeeType();
          if (!pointee.isIntOrFloat())
            return facts;
          elementBytes = std::max(pointee.getIntOrFloatBitWidth() / 8, 1u);
        }
        for (auto [axis, l, r] : llvm::zip(facts.axes, lhs.axes, rhs.axes)) {
          axis.contiguous = std::max(std::gcd(l.contiguous, r.constantRun),
                                     std::gcd(l.constantRun, r.contiguous));
          axis.alignment =
              std::gcd(l.alignment, multiplyAlignment(r.alignment, elementBytes));
          axis.constantRun = std::gcd(l.constantRun, r.constantRun);
        }
        if (lhs.constant && rhs.constant)
          facts.constant = *lhs.constant + *rhs.constant * elementBytes;
      }
    }
    return facts;
  }

  DenseMap<Value, ValueFacts> cache;
};

struct Access {
  RankedTensorType pointer;
  DistributionAttr original;
  SmallVector<unsigned> order;
  uint64_t vectorWidth;
};

Value getPointer(Operation *op) {
  if (auto load = dyn_cast<LoadOp>(op))
    return load.getPtr();
  return cast<StoreOp>(op).getPtr();
}

std::optional<Access> analyzeAccess(Operation *op, PointerAnalysis &analysis) {
  Value ptr = getPointer(op);
  auto type = dyn_cast<RankedTensorType>(ptr.getType());
  if (!type || !type.hasStaticShape() || type.getRank() == 0 ||
      llvm::any_of(type.getShape(), [](int64_t n) { return n <= 0; }))
    return std::nullopt;
  auto pointer = dyn_cast<triton::PointerType>(type.getElementType());
  auto layout = dyn_cast_or_null<DistributionAttr>(type.getEncoding());
  if (!pointer || pointer.getAddressSpace() != 1 || !layout)
    return std::nullopt;
  Type element = pointer.getPointeeType();
  if (!element.isIntOrFloat())
    return std::nullopt;
  uint64_t bits = element.getIntOrFloatBitWidth();
  if (!bits || bits > 128)
    return std::nullopt;
  auto facts = analysis.get(ptr);
  SmallVector<unsigned> order(type.getRank());
  std::iota(order.begin(), order.end(), 0);
  llvm::stable_sort(order, [&](unsigned lhs, unsigned rhs) {
    return facts.axes[lhs].contiguous > facts.axes[rhs].contiguous;
  });
  unsigned inner = order.front();
  uint64_t aligned =
      facts.axes[inner].alignment / std::max<uint64_t>(bits / 8, 1);
  uint64_t width =
      std::min({aligned, facts.axes[inner].contiguous, 128 / bits,
                static_cast<uint64_t>(type.getDimSize(inner))});
  return Access{type, layout, std::move(order), std::max<uint64_t>(width, 1)};
}

DistributionAttr
inferLayout(Operation *op, const Access &access, unsigned numWarps,
            const llvm::MapVector<Operation *, Access> &accesses) {
  auto shape = access.pointer.getShape();
  uint64_t width = access.vectorWidth;
  // Like Triton coalescing, loads may share the widest compatible vector
  // layout in their slice. Stores are limited by their own pointer alignment.
  if (isa<LoadOp>(op) && getPointer(op).getDefiningOp())
    for (Operation *neighbor : mlir::getSlice(op)) {
      auto found = accesses.find(neighbor);
      if (found != accesses.end() && found->second.pointer.getShape() == shape &&
          found->second.order == access.order)
        width = std::max(width, found->second.vectorWidth);
    }
  unsigned warpSize = access.original.getWarpSize();
  uint64_t remainingThreads = uint64_t{warpSize} * numWarps;
  width = std::min(
      width,
      std::max<uint64_t>(access.pointer.getNumElements() / remainingThreads, 1));
  SmallVector<unsigned> elements(shape.size(), 1);
  elements[access.order.front()] = llvm::bit_floor(width);
  SmallVector<unsigned> threads(shape.size(), 1);
  unsigned remaining = warpSize;
  for (unsigned dim : ArrayRef(access.order).drop_back()) {
    auto extent = std::max<int64_t>(shape[dim] / elements[dim], 1);
    auto threadsOnDim =
        llvm::bit_floor(std::min<uint64_t>(extent, remainingThreads));
    threads[dim] = std::min<uint64_t>(threadsOnDim, remaining);
    remaining /= threads[dim];
    remainingThreads /= threadsOnDim;
  }
  threads[access.order.back()] = remaining;
  return DistributionAttr::get(op->getContext(), warpSize, threads, elements,
                               access.order);
}

void setLayout(Operation *op, DistributionAttr layout,
               SmallVectorImpl<Operation *> &conversions) {
  OpBuilder builder(op);
  for (OpOperand &operand : op->getOpOperands()) {
    Value value = operand.get();
    auto type = dyn_cast<RankedTensorType>(value.getType());
    if (!type || type.getEncoding() == layout)
      continue;
    auto convert = ConvertLayoutOp::create(builder, op->getLoc(),
                                           type.cloneWithEncoding(layout), value);
    conversions.push_back(convert);
    operand.set(convert.getResult());
  }
  if (auto load = dyn_cast<LoadOp>(op)) {
    if (load.getDistributionAttr())
      load.setDistributionAttr(layout);
    auto result = load.getResult();
    auto type = cast<RankedTensorType>(result.getType());
    result.setType(type.cloneWithEncoding(layout));
    // Share a restoration across blocks without sinking it into a loop.
    Value crossBlockValue;
    auto restoreLayout = [&] {
      auto convert = ConvertLayoutOp::create(builder, load.getLoc(), type, result);
      conversions.push_back(convert);
      return convert.getResult();
    };
    DenseMap<Operation *, Value> convertedByUser;
    for (OpOperand &use : llvm::make_early_inc_range(result.getUses())) {
      if (use.getOwner()->getBlock() != load->getBlock()) {
        if (!crossBlockValue) {
          builder.setInsertionPointAfter(load);
          crossBlockValue = restoreLayout();
        }
        use.set(crossBlockValue);
        continue;
      }
      // Keep independent address calculations in place within the block.
      auto [entry, inserted] = convertedByUser.try_emplace(use.getOwner());
      if (inserted) {
        builder.setInsertionPoint(use.getOwner());
        entry->second = restoreLayout();
      }
      use.set(entry->second);
    }
  } else if (auto store = cast<StoreOp>(op); store.getDistributionAttr()) {
    store.setDistributionAttr(layout);
  }
}

class WarpCoalescePass
    : public PassWrapper<WarpCoalescePass, OperationPass<ModuleOp>> {
public:
  MLIR_DEFINE_EXPLICIT_INTERNAL_INLINE_TYPE_ID(WarpCoalescePass)

  explicit WarpCoalescePass(int numWarps) : numWarps(numWarps) {}

  StringRef getArgument() const override { return "warp-coalesce"; }

  void runOnOperation() override {
    if (numWarps < 1) {
      getOperation().emitError("warp-coalesce requires a positive warp count");
      return signalPassFailure();
    }
    PointerAnalysis analysis;
    llvm::MapVector<Operation *, Access> accesses;
    getOperation().walk([&](Operation *op) {
      if (isa<LoadOp, StoreOp>(op))
        if (auto access = analyzeAccess(op, analysis))
          accesses.insert({op, std::move(*access)});
    });
    SmallVector<std::pair<Operation *, DistributionAttr>> layouts;
    for (const auto &[op, access] : accesses) {
      auto layout = inferLayout(op, access, numWarps, accesses);
      if (layout != access.original)
        layouts.emplace_back(op, layout);
    }
    SmallVector<Operation *> conversions;
    for (auto [op, layout] : layouts)
      setLayout(op, layout, conversions);
    if (conversions.empty())
      return;

    RewritePatternSet patterns(&getContext());
    ConvertLayoutOp::getCanonicalizationPatterns(patterns, &getContext());
    GreedyRewriteConfig config;
    config.setStrictness(GreedyRewriteStrictness::ExistingAndNewOps);
    if (failed(applyOpPatternsGreedily(conversions, std::move(patterns), config)))
      signalPassFailure();
  }

private:
  int numWarps;
};

} // namespace

std::unique_ptr<Pass> createWarpCoalescePass(int numWarps) {
  return std::make_unique<WarpCoalescePass>(numWarps);
}

} // namespace mlir::triton::warp
