# Instructions for AI agents

vision3d is a 3D extension of [torchvision](https://github.com/pytorch/vision)
providing datasets, tensor types, transforms, ops, metrics, and visualization
utilities for 3D perception.

## Follow other guidelines

Read the vision3d [README](README.md). Follow the
[CONTRIBUTING.md](CONTRIBUTING.md) guidelines for contribution.

## Commits

Use [conventional commit](https://www.conventionalcommits.org/en/v1.0.0/)
prefixes (e.g. `feat:`, `fix:`) with a short imperative summary.

## Attribution

Human review is required for all code that is generated or assisted by a large
language model.

You SHOULD add an `Assisted-by: AI` trailer when a commit contains substantial
assistance, and `Generated-by: AI` when the commit is effectively entirely
generated. Do NOT add `Co-developed-by`, and do NOT reference specific tools or
model names, because that can be considered a form of advertising.

## Code conventions

- Follow the patterns established by
  [torchvision](https://github.com/pytorch/vision) (API design, module layout,
  naming).
- Transforms and ops must not make assumptions about the scene (e.g. symmetrical
  sensor rigs, fixed camera count, specific axis conventions). Keep them general
  so they work across datasets.
- All transforms must support the full 9-DoF bounding box parameterization (xyz
  center + xyz size + roll/pitch/yaw), not just the 7-DoF (yaw-only) subset.
- Use upstream APIs from PyTorch, torchvision, and other dependencies instead of
  reimplementing them. Use their established terminology for names,
  docstrings, and comments.
- Prefer quaternions over Euler angles for internal rotation math, such as
  composing rotations, to avoid gimbal lock and angle wrapping. Reuse the
  helpers in `ops/_rotation.py`.
- New C++/CUDA custom ops have a fake kernel registered with
  `torch.library.register_fake` in `ops/_meta_registrations.py` so they work
  with `torch.compile`.
- Private modules use a leading underscore (e.g. `_box3d_iou.py`). Public APIs
  are re-exported from each submodule's `__init__.py` without the underscore.

### Python style

- Use idiomatic Python 3.12+, such as `X | None` and built-in generics.
- Prefer strong typing. Use precise types such as `Literal`, enums,
  dataclasses, or `TypedDict` instead of `Any`, bare strings, or loosely typed
  dicts.
- Public APIs accept abstract types such as `Sequence` and `Mapping` from
  `collections.abc` instead of `list` and `dict`, and prefer `tuple` for
  fixed-size or immutable values.

### Documentation and comments

- Write Google-style docstrings, parsed by Sphinx via the
  [Napoleon](https://www.sphinx-doc.org/en/master/usage/extensions/napoleon.html)
  extension and enforced by ruff's `D`/`DOC` rules. Document constructor args in
  the class docstring rather than `__init__` (`D107` is ignored).
- Tensor arguments and return values state their shape, dtype, and units or
  coordinate frame where relevant.
- Docstrings describe how to use the API, not internal implementation details,
  unless those details are relevant to how the API is used.
- Comments describe the current state rather than past changes.
- Documentation and comments use American English and follow the
  [Google developer documentation style guide](https://developers.google.com/style),
  including sentence-case headings.
