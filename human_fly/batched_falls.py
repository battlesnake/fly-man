"""Resident equivalent of the current task's 20 ms physical-fall sampling.

Use refreshed current-state positions/contacts, not lagged solver caches. The
native rule samples at initialization and each decision: low and tilted for
0.24 seconds, or pelvis/sacrum/skull contact, or task pelvis height below0.4m.
Integer decision ticks avoid accumulated float32 simulation-clock roundoff.
"""
import torch


class BatchedFalls:
    def __init__(self, worlds, device, *, floor, fall_geoms):
        if worlds < 1 or not fall_geoms:
            raise ValueError('Require worlds and fall geometry IDs')
        self.floor = floor
        self.fall_geoms = torch.tensor(tuple(fall_geoms),device=device,dtype=torch.int64)
        self.low_since = torch.full((worlds,),-1,device=device,dtype=torch.int64)
        self.fallen = torch.zeros(worlds,device=device,dtype=torch.bool)

    def reset(self, indices):
        self.low_since[indices] = -1
        self.fallen[indices] = False

    def sample(self, height, upright, ticks, owners, geoms, count, indices=None):
        n = len(self.fallen)
        if indices is None:
            indices = torch.arange(n,device=self.fallen.device)
        if (height.shape != (n,) or upright.shape != (n,) or ticks.shape != (n,)
                or ticks.dtype != torch.int64 or (ticks < 0).any()
                or not torch.isfinite(height).all() or not torch.isfinite(upright).all()
                or owners.ndim != 1 or geoms.shape != (len(owners),2)
                or count < 0 or count > len(owners)):
            raise ValueError('Malformed fall sample')
        occupied = torch.arange(len(owners),device=owners.device) < count
        if (occupied & ((owners < -1)|(owners >= n))).any():
            raise ValueError('Invalid occupied contact owner')
        valid = occupied & (owners >= 0) & (owners < n)
        # Ignore reset holes and unused payload slots; never attribute them to0.
        floor_pair = geoms == self.floor
        fall_pair = (geoms[:,:,None] == self.fall_geoms).any(2)
        hit = valid & ((floor_pair[:,0]&fall_pair[:,1]) | (floor_pair[:,1]&fall_pair[:,0]))
        contact = torch.zeros_like(self.fallen)
        contact[owners[hit].long()] = True
        low = (height[indices] < .55) & (upright[indices] < .5)
        old = self.low_since[indices]
        start = torch.where(low,torch.where(old < 0,ticks[indices],old),-1)
        self.low_since[indices] = start
        # Native tolerance1e-9 at .24s => exactly12 20ms intervals.
        sustained = (start >= 0) & ((ticks[indices]-start) >= 12)
        self.fallen[indices] |= contact[indices] | sustained | (height[indices] < .4)
        return self.fallen.clone()
