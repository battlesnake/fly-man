"""Tensor-resident selective template restoration; CPU synthetic checks only.

The adapter must supply exactly the schema-declared world fields (not infer world
axes from coincidental array lengths). It must call the pinned upstream reset via
reset_fn(mask), on the same ordered stream, before restoring templates. This
module does not import Warp, integrate physics, or qualify a GPU reset backend.
Shared contact slots remain holes until collision rebuild; consumers must exclude
worldid=-1. Failure after reset_fn starts requires an external partial-work audit.
"""
import torch


@torch.no_grad()
def restore_worlds(fields, templates, worlds, choices, *, contact_worldids,
                   contact_count, reset_fn, max_temporary_bytes):
    """Snapshot selected template rows before reset, then restore on-device.

worlds and choices are equally sized int64 vectors; each destination world occurs
once, but source templates may repeat. Temporary payload includes selected rows,
contact-owner/count snapshots, a world mask and contact masks. It budgets planned
tensor payload, excluding operator workspaces and allocator/runtime VRAM. Validation may
synchronize scalar predicates; it does not download full world/contact arrays.
"""
    if not fields or fields.keys() != templates.keys():
        raise ValueError('World-field schema mismatch')
    first = next(iter(fields.values()))
    if first.ndim < 1 or first.shape[0] < 1:
        raise ValueError('Empty world axis')
    n, device = first.shape[0], first.device
    for indices in (worlds, choices):
        if indices.ndim != 1 or indices.dtype != torch.int64 or indices.device != device:
            raise ValueError('Require resident int64 index vectors')
    if worlds.shape != choices.shape or len(torch.unique(worlds)) != len(worlds):
        raise ValueError('Duplicate or mismatched destination worlds')
    if ((worlds < 0) | (worlds >= n)).any():
        raise ValueError('World index outside batch')
    template_count = None
    selected_bytes = 0
    largest_row_gather = 0
    for name, target in fields.items():
        source = templates[name]
        if (target.ndim < 1 or source.ndim != target.ndim or target.shape[0] != n
                or target.shape[1:] != source.shape[1:] or target.dtype != source.dtype
                or target.device != device or source.device != device):
            raise ValueError('Invalid template layout: ' + name)
        if template_count is None:
            template_count = source.shape[0]
        if source.shape[0] != template_count:
            raise ValueError('Inconsistent template bank')
        gathered = len(worlds) * (target.numel() // n) * target.element_size()
        selected_bytes += gathered
        largest_row_gather = max(largest_row_gather, gathered)
    if ((choices < 0) | (choices >= template_count)).any():
        raise ValueError('Template index outside bank')
    if (contact_worldids.ndim != 1 or contact_worldids.dtype not in (torch.int32, torch.int64)
            or contact_count.shape != (1,) or contact_count.dtype != contact_worldids.dtype
            or contact_worldids.device != device or contact_count.device != device
            or (contact_count < 0).any() or (contact_count > len(contact_worldids)).any()):
        raise ValueError('Invalid shared contact layout/count')
    m = len(contact_worldids)
    # Resident arange(int64), owner snapshot, count and bounded mask intermediates.
    required = selected_bytes + contact_worldids.numel()*contact_worldids.element_size()
    required += contact_count.element_size() + n + m*24 + 3*largest_row_gather
    if type(max_temporary_bytes) is not int or required > max_temporary_bytes:
        raise ValueError(f'Reset requires {required} temporary payload bytes')
    if not len(worlds):
        return dict(reset_worlds=0, planned_payload_bytes=required)
    occupied = torch.arange(m, device=device) < contact_count[0]
    valid_owners = (contact_worldids >= -1) & (contact_worldids < n)
    if (occupied & ~valid_owners).any():
        raise ValueError('Invalid occupied contact owner')
    mask = torch.zeros(n, dtype=torch.bool, device=device)
    mask[worlds] = True
    # Clamp only for safe gathering; unused slots and existing holes are not reset.
    removed = occupied & (contact_worldids >= 0) & mask[contact_worldids.clamp(0, n-1).long()]
    owners = contact_worldids.clone()
    count = contact_count.clone()
    saved = {name: source.index_select(0, choices) for name, source in templates.items()}
    if any(value.is_floating_point() and not torch.isfinite(value).all() for value in saved.values()):
        raise ValueError('Nonfinite selected template')
    # Upstream reset may clear shared nacon when world zero is reset, and writes
    # owner zero into cleared contact slots. Preserve other worlds and old holes.
    reset_fn(mask)
    for name, target in fields.items():
        target.index_copy_(0, worlds, saved[name])
    owners.masked_fill_(removed, -1)
    contact_worldids.copy_(owners)
    contact_count.copy_(count)
    return dict(reset_worlds=len(worlds), planned_payload_bytes=required)
