"""Reference-motion features, imitation reward and the reference-input student
for the motion tracker (GPU night plan, T1). One torch implementation is used
for the native clip bank, the Warp training loop and the native evaluator, so
all three agree by construction.

Pose description of one state (sim or reference), heading-invariant:
- yaw: heading of the pelvis (its x-axis projected on the floor);
- markers: the 17 LANDMARKS bodies relative to the pelvis, rotated into the
  heading frame (17 x 3);
- velocity: pelvis linear velocity in the heading frame (3);
- height: pelvis height above the floor;
- joints: the 79 joint coordinates after the free root (qpos[7:]).
"""
import torch
from torch import nn

FUTURE = (1, 2, 5, 10)          # reference ticks ahead given to the policy
POSE = 17*3+3+1                  # markers, velocity, height per frame
REF_DIM = len(FUTURE)*(POSE+2)+79  # + relative heading (cos, sin) per frame, + joints at +1


def yaw_of(xmat_pelvis):
    """Heading angle from pelvis rotation matrices (..., 3, 3) or (..., 9)."""
    m = xmat_pelvis.reshape(*xmat_pelvis.shape[:-1], 3, 3) if xmat_pelvis.shape[-1] == 9 else xmat_pelvis
    return torch.atan2(m[..., 1, 0], m[..., 0, 0])


def rotate_into(vectors, yaw):
    """Rotate world vectors (..., k, 3) into the frame with heading `yaw` (...)."""
    c, s = torch.cos(yaw)[..., None], torch.sin(yaw)[..., None]
    x, y, z = vectors[..., 0], vectors[..., 1], vectors[..., 2]
    return torch.stack((c*x+s*y, -s*x+c*y, z), -1)


def pose(markers, pelvis_xmat, pelvis_velocity, floor=0.):
    """markers (n, 17, 3) world, pelvis first; returns (yaw (n,), features (n, POSE))."""
    yaw = yaw_of(pelvis_xmat)
    rel = rotate_into(markers-markers[:, :1], yaw)
    vel = rotate_into(pelvis_velocity[:, None], yaw)[:, 0]
    height = markers[:, 0, 2:3]-floor
    return yaw, torch.cat((rel.reshape(len(rel), -1), vel, height), 1)


def policy_features(table_pose, table_yaw, table_joints, rows, sim_yaw, sim_pose=None, sim_joints=None):
    """Reference input for the policy. table_*: the clip bank on device; rows
    (n, len(FUTURE)) indices of the future reference frames; sim_yaw (n,).
    Absolute mode (default): the reference frames themselves. Error mode (sim_pose (n, POSE)
    and sim_joints (n, 79) given): each reference frame minus the current simulated pose,
    heading as (cos d - 1, sin d), joints minus the current joints, so the input is zero
    on track (13 Nov: with absolute inputs every reference weight perturbs the walk all
    the time, and the walk collapsed once the layer's noise-driven weights grew)."""
    error = sim_pose is not None
    parts = []
    for j in range(len(FUTURE)):
        r = rows[:, j]
        d = table_yaw[r]-sim_yaw
        parts += [table_pose[r]-sim_pose if error else table_pose[r],
                  torch.stack((torch.cos(d)-1 if error else torch.cos(d), torch.sin(d)), 1)]
    parts.append(table_joints[rows[:, 0]]-sim_joints if error else table_joints[rows[:, 0]])
    return torch.cat(parts, 1)


HEADING = [j*(POSE+2)+k for j in range(len(FUTURE)) for k in (POSE, POSE+1)]  # (cos, sin) columns


def imitation_reward(sim_pose, sim_joints, ref_pose, ref_joints, fallen):
    """DeepMimic-style terms; returns (reward (n,), terms dict, mean marker error (n,))."""
    n = len(sim_pose)
    m_sim, m_ref = sim_pose[:, :51].reshape(n, 17, 3), ref_pose[:, :51].reshape(n, 17, 3)
    marker_err = (m_sim-m_ref).norm(dim=-1)[:, 1:].mean(1)
    terms = dict(
        markers=.4*torch.exp(-10.*(m_sim-m_ref).square().sum(-1)[:, 1:].mean(1)),
        joints=.2*torch.exp(-1.*(sim_joints-ref_joints).square().mean(1)*10.),
        velocity=.2*torch.exp(-2.*(sim_pose[:, 51:53]-ref_pose[:, 51:53]).square().sum(1)),
        height=.1*torch.exp(-40.*(sim_pose[:, 54]-ref_pose[:, 54]).square()),
        alive=torch.full((n,), .1, device=sim_pose.device))
    total = sum(terms.values())
    total = torch.where(fallen, torch.full_like(total, -1.), total)
    return total, terms, marker_err


class ReferenceStudent(nn.Module):
    """A graph CommonStudent plus reference-feature inputs through a zero-initialised
    linear map added to the graph's sensory encoder signal (the same pattern as
    graph_policy's balance_encoder). With zero weights it is exactly the student."""
    def __init__(self, student, ref_mean=None, ref_scale=None):
        super().__init__()
        if student.kind != 'graph':
            raise ValueError('ReferenceStudent wraps the graph student')
        self.student = student
        encoder = student.core.encoder
        self.ref_encoder = nn.Linear(REF_DIM, encoder.out_features, bias=False)
        nn.init.zeros_(self.ref_encoder.weight)
        self.register_buffer('ref_mean', torch.zeros(REF_DIM) if ref_mean is None else torch.as_tensor(ref_mean, dtype=torch.float32))
        self.register_buffer('ref_scale', torch.ones(REF_DIM) if ref_scale is None else torch.as_tensor(ref_scale, dtype=torch.float32))
        self._ref = None
        encoder.register_forward_hook(self._inject)

    def _inject(self, module, inputs, output):
        if self._ref is None:
            return output
        return output+self.ref_encoder(self._ref)

    def pre_tanh(self, raw, ref, memory=None, temporal=None):
        from scripts.ppo_finetune import pre_tanh
        self._ref = torch.clamp((ref-self.ref_mean)/self.ref_scale, -10., 10.)
        try:
            return pre_tanh(self.student, raw, memory=memory, temporal=temporal)
        finally:
            self._ref = None
