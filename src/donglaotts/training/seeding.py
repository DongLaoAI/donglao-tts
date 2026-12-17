"""Seed a shallower student from a deeper teacher (depth distillation).

Every tensor outside the backbone is copied unchanged; the backbone keeps the teacher's bottom and top layers
(`select_layers`). Starting from the teacher's own layers converges far faster than a random backbone.
"""

import re

import torch

Tensors = dict[str, torch.Tensor]

_LAYER = re.compile(r"^transformer\.layers\.(\d+)\.(.*)$")


def select_layers(n_teacher: int, n_student: int) -> list[int]:
    """Which teacher layers the student starts from: the bottom half and the top half of the stack
    ("ends": top-heavy seeds reach teacher parity sooner than bottom-heavy ones)."""
    assert 0 < n_student <= n_teacher, f"cannot shrink {n_teacher} -> {n_student}"
    head = (n_student + 1) // 2
    tail = n_student - head
    return list(range(head)) + list(range(n_teacher - tail, n_teacher))


def seed_student(teacher: Tensors, student: Tensors) -> tuple[Tensors, list[int]]:
    """Flow-LM tensors of the student seeded from the teacher's (same width, fewer layers).

    Returns (tensors with the student's names and shapes, the teacher layers that were kept)."""
    depth = max((int(m.group(1)) for m in map(_LAYER.match, teacher) if m), default=-1) + 1
    n_student = max((int(m.group(1)) for m in map(_LAYER.match, student) if m), default=-1) + 1
    assert depth > 0 and n_student > 0, "no transformer layers found"
    keep = select_layers(depth, n_student)
    remap = {old: new for new, old in enumerate(keep)}
    out: Tensors = {}
    for k, v in teacher.items():
        m = _LAYER.match(k)
        if m:
            if int(m.group(1)) not in remap:
                continue
            k = f"transformer.layers.{remap[int(m.group(1))]}.{m.group(2)}"
        if k in student and student[k].shape == v.shape:
            out[k] = v
    return out, keep
