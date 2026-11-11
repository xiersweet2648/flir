"""WarpIR issue report: CommonIRToWarpIR does not handle scf.for.

What this shows
----------------
A Triton kernel whose body contains a `for` loop that carries a tensor value
(an `acc` accumulated across iterations) compiles fine on the normal path
(TTIR -> TTGIR), but fails inside `convert-commonir-to-warpir` when the
WarpIR stage is enabled.

Root cause (from reading CommonIRToWarpIR's patterns): the pass's type
converter shrinks every tensor to its single-warp tile (e.g. 1024 -> 32
elements per lane) and rewrites the ops that produce/consume those tensors.
But there is no pattern for `scf.for`: the loop's `iter_args`, its region's
block arguments, and its `scf.yield` terminator are never touched, so they
keep the old (full-size) tensor type while the values flowing into/out of
them have already been converted to the shrunk type. The two types disagree
and the conversion framework reports it as an unresolved materialization.

This is not about this specific kernel -- any kernel with a loop that
carries a tensor (reductions, k-loops in matmul-style kernels, etc.) hits
the same failure. Triton's tutorial 03 (matrix-multiplication.py) is a
real-world example: its `scf.for` carries three tensors (a_ptrs, b_ptrs,
accumulator) and fails the same way.

How to run
----------
Needs a FlagTree build with WarpIR enabled and a GPU:

    FLAGTREE_COMMON_IR=1 USE_FLAGCX=OFF pip install -e . --no-build-isolation
    python warpir_scf_for_not_supported.py

Verified on the unmodified flir add_warp_dialect branch (PR #81,
commit f234d9bb) + FlagTree PR #126 (commit c97852e), with no local changes
on top. Output:

    [normal path  TTIR -> TTGIR          ] OK, result correct
    [WarpIR path  TTIR -> WarpIR -> TTGIR] FAILED in pass: CommonIRToWarpIR
        error: failed to legalize unresolved materialization from
        ('tensor<32xf32, #warp.distributed<...>>') to ('tensor<1024xf32>')
        that remained live after conversion

Note: `--convert-commonir-to-warpir` is also not reachable from the
`triton-opt` command-line tool on this branch (it is only ever invoked
through the Python compiler pipeline's `pm.addPass`), so this script is
the only way to reproduce the failure standalone; there is no lit test
for it yet.
"""
import os
import re
import subprocess
import sys


def child(mode):
    import torch
    import triton
    import triton.language as tl

    def hook(backend, stages, options, language, capability):
        if mode == "normal":
            stages.pop("warpir", None)          # skip the WarpIR stage

    triton.knobs.runtime.add_stages_inspection_hook = hook

    @triton.jit
    def kernel(x_ptr, y_ptr, n, BLOCK: tl.constexpr):
        off = tl.arange(0, BLOCK)
        acc = tl.load(x_ptr + off, mask=off < n)
        for i in range(2):                      # <- a loop that carries a tensor
            acc += tl.load(x_ptr + off, mask=off < n)
        tl.store(y_ptr + off, acc, mask=off < n)

    n = 1024
    x = torch.arange(n, device="cuda", dtype=torch.float32)
    y = torch.zeros_like(x)
    kernel[(1,)](x, y, n, BLOCK=1024)
    torch.cuda.synchronize()
    print("RESULT", "OK" if torch.equal(y, 3 * x) else "WRONG")


def run(mode):
    env = dict(os.environ, TRITON_ALWAYS_COMPILE="1")
    p = subprocess.run([sys.executable, __file__, "--child", mode],
                       capture_output=True, text=True, env=env)
    return p.stdout + p.stderr


def short(msg):
    msg = re.sub(r"#warp\.distributed<[^>]*>", "#warp.distributed<...>", msg)
    msg = re.sub(r"^\S+:\d+:\d+: ", "", msg)
    return msg.strip()


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--child":
        child(sys.argv[2])
        sys.exit(0)

    out = run("normal")
    print("[normal path  TTIR -> TTGIR          ]",
          "OK, result correct" if "RESULT OK" in out else "FAILED")

    out = run("warp")
    if "RESULT OK" in out:
        print("[WarpIR path  TTIR -> WarpIR -> TTGIR] OK, result correct")
    else:
        stage = re.search(r"Pipeline failed while executing \[`(\w+)`", out)
        errs = [short(l) for l in out.splitlines()
                if "error:" in l and "Failures have been" not in l]
        print("[WarpIR path  TTIR -> WarpIR -> TTGIR] FAILED in pass:",
              stage.group(1) if stage else "?")
        for e in dict.fromkeys(errs):
            print("   ", e)
