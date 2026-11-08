"""Warp/Torch adapter for resident resets; native GPU parity is still required.

Uses schema-declared world axes and shared contact metadata, never .numpy().
Explicit cross-library synchronization favors correctness over throughput; this
does not qualify the new path for daytime pacing. Templates are caller-owned,
immutable resident tensors with the same field schema as the destination.
"""
import torch

from human_fly.batched_reset import restore_worlds
from human_fly.warp_batch import world_arrays


class ResidentResetBank:
    def __init__(self, wp, mjw, model, data, templates, *, max_temporary_bytes):
        self.wp, self.mjw, self.model, self.data = wp, mjw, model, data
        self.failed = False
        arrays = dict(world_arrays(data, wp))
        if not arrays or arrays.keys() != templates.keys():
            raise ValueError('Template schema differs from Warp world fields')
        wp.synchronize()
        self.fields = {name: wp.to_torch(value) for name, value in arrays.items()}
        self.templates = dict(templates)
        self.device = next(iter(self.fields.values())).device
        for name, value in self.fields.items():
            template = self.templates[name]
            if (value.shape[0] != data.nworld or value.device != self.device
                    or template.device != self.device or template.dtype != value.dtype
                    or template.ndim != value.ndim or template.shape[1:] != value.shape[1:]):
                raise ValueError('Invalid resident template: '+name)
        self.owners = wp.to_torch(data.contact.worldid)
        self.count = wp.to_torch(data.nacon)
        self.budget = max_temporary_bytes

    def _sync_torch(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    @torch.no_grad()
    def reset(self, worlds, choices):
        if self.failed:
            raise RuntimeError('Reset adapter failed previously; audit before reuse')
        try:
            # Finish producer Warp work before reading zero-copy Torch views.
            self.wp.synchronize()
            def upstream(mask):
                # Finish mask construction/snapshots before Warp consumes them.
                self._sync_torch()
                warp_mask = self.wp.from_torch(mask, dtype=self.wp.bool)
                self.mjw.reset_data(self.model, self.data, reset=warp_mask)
                # Keep mask alive and finish writes before Torch restores rows.
                self.wp.synchronize()
            result = restore_worlds(self.fields, self.templates, worlds, choices,
                contact_worldids=self.owners, contact_count=self.count,
                reset_fn=upstream, max_temporary_bytes=self.budget)
            # A following Warp kernel may run on a different stream.
            self._sync_torch()
            return result
        except BaseException:
            self.failed = True
            raise
