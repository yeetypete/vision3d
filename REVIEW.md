# Review instructions

## Do not report

- Anything CI already enforces deterministically: lint, formatting, and
  type errors.
- Breaking API changes. While vision3d is in alpha we prefer a cleaner
  API over backwards compatibility.

## Always check

- Changes follow the code conventions in [AGENTS.md](AGENTS.md) and the pull
  request checklist in [CONTRIBUTING.md](CONTRIBUTING.md).

### Approach

- The high-level approach is sound and consistent with how torchvision,
  PyTorch, and established 3D perception frameworks solve the same problem.
  Flag a simpler or more standard alternative.

### Correctness

- Edge cases such as empty tensors, zero boxes, and batches of one.
- Device and dtype handling. Code must run on both CPU and CUDA without
  hardcoded devices, and avoid implicit host-device syncs (such as `.item()` or
  `.cpu()`) in hot paths.
- Input validation in public APIs, such as for shapes, value ranges, and box
  formats.

### Tests

- Tests check vision3d behavior, not upstream APIs such as PyTorch or
  torchvision. Flag tests that duplicate existing coverage or add little value.

### Simplicity

- Dead code, such as unused functions, parameters, or branches that can
  never run.
- Overengineering, such as abstractions, options, or generality that the
  change does not need.
- Bloated comments and docstrings that restate the code or add little value.
