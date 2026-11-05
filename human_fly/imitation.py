"""Bounded teacher-action imitation experiments with episode-disjoint validation."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import shutil
import time

import numpy as np
from scipy import sparse
import torch

from human_fly.connectome import PROCESSED
from human_fly.graph_policy import ConnectomePolicy, MLPPolicy
from human_fly.runtime import ROOT, ZONE
from human_fly.stage0 import sha256


def load_demonstrations(root):
    return load_datasets([root])


def load_datasets(roots):
    """Allocate once across episodes/roots instead of retaining concatenation copies."""
    if isinstance(roots, Path):
        roots = [roots]
    entries = []
    for root in roots:
        paths = sorted(root.glob('seed-*/traces.npz'))
        if not paths:
            raise ValueError(f'No demonstration episodes in {root}')
        for path in paths:
            metrics = json.loads((path.parent/'metrics.json').read_text())
            query = metrics['mode']=='teacher_query' and metrics.get('label_controller')=='teacher'
            if (metrics['mode']!='teacher' and not query) or metrics['kinematic_play']:
                raise ValueError('Imitation labels must come from the physical teacher')
            count = metrics.get('steps')
            if count is None:  # Older fixtures did not record row counts.
                with np.load(path) as data:
                    count = len(data['policy_observation'])
            if not isinstance(count,int) or count<=0:
                raise ValueError('Invalid demonstration row count')
            entries.append((path,metrics,query,count))
    if not entries:
        raise ValueError('No demonstration datasets')
    total = sum(row[3] for row in entries)
    observations = actions = None
    provenance = []
    offset = 0
    for path,metrics,query,count in entries:
        with np.load(path) as data:
            x = data['policy_observation'].astype(np.float32,copy=False)
            y = data['expert_action' if query else 'policy_action'].astype(np.float32,copy=False)
            if x.ndim!=2 or y.ndim!=2 or len(x)!=count or len(y)!=count or not np.isfinite(x).all() or not np.isfinite(y).all():
                raise ValueError('Invalid demonstration arrays or recorded row count')
            if observations is None:
                observations = np.empty((total,x.shape[1]),dtype=np.float32)
                actions = np.empty((total,y.shape[1]),dtype=np.float32)
            if x.shape[1]!=observations.shape[1] or y.shape[1]!=actions.shape[1]:
                raise ValueError('Demonstration body dimensions differ')
            observations[offset:offset+count] = x
            actions[offset:offset+count] = y
        offset += count
        provenance.append({'seed':metrics['seed'],'steps':count,'mode':metrics['mode'],
                           'path':str(path),'sha256':sha256(path)})
    return torch.from_numpy(observations),torch.from_numpy(actions),provenance


def make_policy(kind, config=None, backend=None):
    if kind == "graph":
        config = dict(config or {})
        if backend is not None:
            config["backend"] = backend
        return ConnectomePolicy(sparse.load_npz(PROCESSED / "incoming_l2.npz"), **config)
    if kind == "mlp":
        return MLPPolicy(**(config or {}))
    raise ValueError(f"Unknown policy kind: {kind}")


def checkpoint_policy(saved, backend=None):
    config = dict(saved["config"])
    if saved["kind"] == "graph":
        if sha256(PROCESSED / "incoming_l2.npz") != saved["graph_sha256"]:
            raise ValueError("Checkpoint graph differs from the local operator")
        for name in ("input_nodes", "output_nodes"):
            config[name] = saved["state_dict"][name].cpu().numpy()
    policy = make_policy(saved["kind"], config, backend)
    policy.load_state_dict(saved["state_dict"])
    return policy


def losses(predicted, target, weights=None):
    action = (predicted - target).square()
    activation = (torch.sigmoid(5 * (predicted - .5)) - torch.sigmoid(5 * (target - .5))).square()
    if weights is not None:
        action,activation = action*weights,activation*weights
    action,activation = action.mean(),activation.mean()
    return action, activation


@torch.no_grad()
def evaluate(policy, observations, target, batch_size=32, pacer=None):
    from contextlib import nullcontext
    total_action, total_activation = 0., 0.
    policy.eval()
    device = next(policy.parameters()).device
    for start in range(0, len(observations), batch_size):
        with pacer.block() if pacer else nullcontext():
            x = observations[start:start + batch_size].to(device)
            y = target[start:start + batch_size].to(device)
            action, activation = losses(policy(x), y)
            total_action += float(action) * len(x)
            total_activation += float(activation) * len(x)
    return {"action_mse": total_action / len(observations),
            "activation_mse": total_activation / len(observations)}


def train(args):
    if args.steps <= 0 or args.batch <= 0 or args.report_every <= 0:
        raise ValueError("Positive training steps, batch size and report interval required")
    device = getattr(args, "device", "cpu")
    if device not in ("cpu", "cuda:0"):
        raise ValueError("Only CPU or the supervised local CUDA device is supported")
    from human_fly.pacing import CudaPacer
    pacer = CudaPacer(torch, device)
    cuda_budget = None
    if device == "cuda:0":
        from human_fly.cuda import configure_allocator
        cuda_budget = configure_allocator(torch, limit_bytes=2_000_000_000)
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    generator = torch.Generator().manual_seed(args.seed + 1)
    train_x, train_y, train_provenance = load_datasets(args.train_data)
    val_x, val_y, val_provenance = load_datasets(args.validation_data)
    from human_fly.correction_mixture import mixture_count, sample_batch, verify_split
    correction_path = getattr(args,'correction_data',None)
    correction_validation_path = getattr(args,'correction_validation_data',None)
    correction_fraction = getattr(args,'correction_fraction',0.)
    correction_count = mixture_count(args.batch,correction_fraction)
    if not bool(correction_path)==bool(correction_validation_path)==bool(correction_count):
        raise ValueError('Correction mixing requires fitting data, separate validation data and a positive fraction')
    correction_x=correction_y=correction_val_x=correction_val_y=None
    correction_provenance=[];correction_val_provenance=[]
    if correction_count:
        correction_x,correction_y,correction_provenance=load_datasets(correction_path)
        correction_val_x,correction_val_y,correction_val_provenance=load_datasets(correction_validation_path)
        if any(x.shape[1]!=train_x.shape[1] or y.shape[1]!=train_y.shape[1] for x,y in
               ((correction_x,correction_y),(correction_val_x,correction_val_y))):
            raise ValueError('Correction observation/action dimensions differ from original training data')
    verify_split(train_provenance,val_provenance,correction_provenance,correction_val_provenance)
    saved = torch.load(args.resume, map_location="cpu", weights_only=True) if args.resume else None
    if saved and saved.get('algorithm','imitation') != 'imitation':
        raise ValueError('Use the matching trainer to resume an RL checkpoint')
    behavior_weight = getattr(args,'behavior_weight',0.)
    behavior_path = getattr(args,'behavior_data',None)
    if not np.isfinite(behavior_weight) or behavior_weight<0 or bool(behavior_weight)!=bool(behavior_path):
        raise ValueError('Behavior preservation requires both an archive and positive finite weight')
    behavior_x=behavior_y=None;behavior_provenance=None
    if behavior_weight:
        from human_fly.behavior_anchor import load_behavior_anchor
        if saved is None:
            raise ValueError('Behavior-preserving correction requires a retained initializer')
        behavior_x,behavior_y,behavior_provenance=load_behavior_anchor(behavior_path,train_x.shape[1],train_y.shape[1])
        expected_anchor=saved.get('behavior_anchor_checkpoint_sha256') or sha256(args.resume)
        if behavior_provenance['checkpoint_sha256']!=expected_anchor:
            raise ValueError('For this pilot the behavior anchor must match the exact initializer')
        if (saved.get('behavior_archive_sha256') or behavior_provenance['data_sha256'])!=behavior_provenance['data_sha256']:
            raise ValueError('Resume behavior archive differs from the preserved initializer archive')
    if saved and (saved["kind"] != args.kind or args.steps <= saved["step"]):
        raise ValueError("Resume requires the same policy kind and a later final step")
    if saved and args.kind == "graph" and sha256(PROCESSED / "incoming_l2.npz") != saved["graph_sha256"]:
        raise ValueError("Resume graph differs from checkpoint")
    backend = getattr(args, "graph_backend", None)
    dimensions = {"observation_dim": train_x.shape[1], "action_dim": train_y.shape[1]}
    if val_x.shape[1] != dimensions["observation_dim"] or val_y.shape[1] != dimensions["action_dim"]:
        raise ValueError("Training and validation body dimensions differ")
    policy = checkpoint_policy(saved, backend) if saved else make_policy(args.kind, config=dimensions, backend=backend)
    if any(policy.config[key] != value for key, value in dimensions.items()):
        raise ValueError("Checkpoint dimensions differ from this body dataset")
    policy.to(device)
    leg_share = getattr(args,'leg_loss_share',None)
    if leg_share is None and saved:
        leg_share = saved.get('leg_loss_share')
    action_weights = None
    within_group_target_difference = None
    group_path = ROOT/'configs/fullbody-actuator-groups.json'
    if leg_share is not None:
        if dimensions['action_dim'] != 700 or not 0 < leg_share < 1:
            raise ValueError('Leg loss share requires the 700-action body and a value strictly between zero and one')
        groups = json.loads(group_path.read_text())
        pins = json.loads((ROOT/'configs/assets.json').read_text())
        if groups['model_commit'] != pins['msgym']['model_submodule_commit'] or len(groups['actuator_names']) != 700:
            raise ValueError('Actuator groups differ from the pinned body')
        indices = groups['leg_indices']
        if len(indices)!=100 or len(set(indices))!=100 or min(indices)<0 or max(indices)>=700:
            raise ValueError('Invalid leg actuator indices')
        action_weights = torch.full((700,),(1.-leg_share)*700/600,device=device)
        action_weights[indices] = leg_share*700/100
    elif policy.config.get('muscle_groups'):
        # Every independently commanded group gets equal weight, rather than
        # making a many-segment spinal muscle dominate the objective by duplication.
        groups = policy.config['muscle_groups']
        within_group_target_difference = max(float((train_y[:,members]-train_y[:,members[0],None]).abs().max()) for members in groups)
        if within_group_target_difference != 0.:
            raise ValueError('This fixed grouping requires identical teacher commands within each group')
        if correction_count:
            for labels in (correction_y,correction_val_y):
                if any(not torch.equal(labels[:,members],labels[:,members[0],None].expand(-1,len(members))) for members in groups):
                    raise ValueError('Correction teacher targets violate the fixed muscle grouping')
        action_weights = torch.empty(dimensions['action_dim'],device=device)
        for members in groups:
            action_weights[members] = dimensions['action_dim']/(len(groups)*len(members))
    optimizer = torch.optim.Adam(policy.parameters(), lr=args.learning_rate or 3e-4)
    start_step = 0
    if saved:
        optimizer.load_state_dict(saved["optimizer"])
        generator.set_state(saved["sampling_rng"])
        torch.set_rng_state(saved["torch_rng"])
        if device == "cuda:0" and saved.get("cuda_rng") is not None:
            torch.cuda.set_rng_state(saved["cuda_rng"], 0)
        start_step = saved["step"]
        if args.learning_rate is not None:
            for group in optimizer.param_groups:
                group["lr"] = args.learning_rate
    args.output.mkdir(parents=True, exist_ok=False)
    for source in [*sorted((ROOT / "human_fly").glob("*.py")), ROOT / "requirements-graph.lock",
                   *([ROOT / "requirements-cuda.lock"] if device == "cuda:0" else []),
                   *([group_path] if leg_share is not None else []),
                   ROOT / "configs/assets.json", ROOT / "configs/connectome-assets.json"]:
        target = args.output / "source_snapshot" / source.relative_to(ROOT)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    graph_manifest = json.loads((PROCESSED / "manifest.json").read_text()) if args.kind == "graph" else None
    metadata = {
        "kind": args.kind, "started_at": datetime.now(ZONE).isoformat(), "seed": args.seed,
        "device": device, "cuda_allocator": cuda_budget, "pacing": pacer.report(),
        "torch_version": torch.__version__, "cuda_build": torch.version.cuda,
        "cuda_dependency_lock_sha256": sha256(ROOT / "requirements-cuda.lock") if device == "cuda:0" else None,
        "torch_threads": 2, "steps_requested": args.steps,
        "batch_size": args.batch, "learning_rate": optimizer.param_groups[0]["lr"],
        "start_step": start_step,
        "parent_checkpoint": {"path": str(args.resume), "sha256": sha256(args.resume)} if saved else None,
        "loss": "normalized policy-action MSE plus applied-activation MSE",
        "leg_loss_share": leg_share,
        "training_weighting": 'explicit leg/upper shares' if leg_share is not None else 'equal muscle groups' if policy.config.get('muscle_groups') else 'equal muscle channels',
        "actuator_groups_sha256": sha256(group_path) if leg_share is not None else None,
        "validation_weighting": "unweighted per-action errors, regardless of training weights",
        "maximum_within_group_training_target_difference": within_group_target_difference,
        "behavior_anchor": behavior_provenance, "behavior_weight": behavior_weight,
        "behavior_objective": 'Same command/activation MSE weighting on initializer actions; not teacher labels' if behavior_weight else None,
        "train_rows": len(train_x), "validation_rows": len(val_x),
        "train_episodes": train_provenance, "validation_episodes": val_provenance,
        "correction_mixture": {'rows_per_batch':correction_count,'original_rows_per_batch':args.batch-correction_count,
            'requested_fraction':correction_fraction,'train_rows':len(correction_x) if correction_count else 0,
            'validation_rows':len(correction_val_x) if correction_count else 0,
            'train_episodes':correction_provenance,'validation_episodes':correction_val_provenance},
        "parameters": sum(p.numel() for p in policy.parameters()),
        "policy_config": policy.config,
        "graph_manifest": graph_manifest,
        "source_sha256": {str(p.relative_to(ROOT)): sha256(p) for p in sorted((ROOT / "human_fly").glob("*.py"))},
        "scope": "supervised imitation, not reinforcement learning or a locomotion success claim",
    }
    (args.output / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
    subset = torch.randperm(len(val_x), generator=torch.Generator().manual_seed(99))[:256]
    history = []
    started = time.perf_counter()
    with (args.output / "history.jsonl").open("x") as log:
        for step in range(start_step, args.steps + 1):
            if step > start_step:
                with pacer.block():
                    policy.train()
                    batch_x,batch_y = sample_batch(train_x,train_y,correction_x,correction_y,args.batch,correction_count,generator)
                    optimizer.zero_grad(set_to_none=True)
                    action_loss, activation_loss = losses(policy(batch_x.to(device)), batch_y.to(device), action_weights)
                    loss = action_loss + activation_loss
                    if behavior_weight:
                        bi=torch.randint(len(behavior_x),(args.batch,),generator=generator)
                        a,e=losses(policy(behavior_x[bi].to(device)),behavior_y[bi].to(device),action_weights)
                        loss=loss+behavior_weight*(a+e)
                    if not torch.isfinite(loss):
                        raise RuntimeError("Non-finite imitation loss")
                    loss.backward()
                    gradient = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0)
                    if not torch.isfinite(gradient):
                        raise RuntimeError("Non-finite gradient")
                    optimizer.step()
            if step % args.report_every == 0 or step in (start_step, args.steps):
                metrics = evaluate(policy, val_x[subset], val_y[subset], pacer=pacer)
                entry = {"step": step, "elapsed_seconds": time.perf_counter() - started,
                         "validation_subset": metrics, "pacing": pacer.report()}
                if behavior_weight:
                    entry['initializer_action_drift']=evaluate(policy,behavior_x,behavior_y,pacer=pacer)
                if correction_count:
                    entry['correction_validation']=evaluate(policy,correction_val_x,correction_val_y,pacer=pacer)
                history.append(entry)
                line = json.dumps(entry)
                log.write(line + "\n")
                log.flush()
                print(line, flush=True)
                if step > start_step:
                    checkpoint = {
                        "kind": args.kind, "config": metadata["policy_config"],
                        "state_dict": policy.state_dict(), "optimizer": optimizer.state_dict(),
                        "step": step, "sampling_rng": generator.get_state(),
                        "leg_loss_share": leg_share,
                        "torch_rng": torch.get_rng_state(),
                        "cuda_rng": torch.cuda.get_rng_state(0) if device == "cuda:0" else None,
                        "behavior_anchor_checkpoint_sha256": behavior_provenance['checkpoint_sha256'] if behavior_provenance else None,
                        "behavior_archive_sha256": behavior_provenance['data_sha256'] if behavior_provenance else None,
                        "graph_sha256": graph_manifest["processed_files"]["incoming_l2.npz"]["sha256"] if graph_manifest else None,
                    }
                    torch.save(checkpoint, args.output / f"checkpoint-{step:06}.pt")
    final = evaluate(policy, val_x, val_y, pacer=pacer)
    baseline_action, baseline_activation = losses(train_y.mean(dim=0).expand_as(val_y), val_y)
    report = {"kind": args.kind, "steps": args.steps, "full_validation": final,
              "constant_training_mean": {"action_mse": float(baseline_action),
                                         "activation_mse": float(baseline_activation)},
              "elapsed_seconds": time.perf_counter() - started, "pacing": pacer.report(),
              "checkpoint": f"checkpoint-{args.steps:06}.pt", "history": history}
    if correction_count:
        report['correction_validation']=evaluate(policy,correction_val_x,correction_val_y,pacer=pacer)
    (args.output / "result.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "history"}), flush=True)


class Student:
    def __init__(self, checkpoint, silence_readout=False, backend=None):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if saved["kind"] == "graph" and sha256(PROCESSED / "incoming_l2.npz") != saved["graph_sha256"]:
            raise ValueError("Student graph operator differs from training")
        self.policy = checkpoint_policy(saved, backend)
        self.policy.eval()
        self.balance_feature_version = self.policy.config.get('balance_feature_version')
        self.controller_type = saved["kind"]
        self.training_steps = saved["step"]
        self.algorithm = saved.get('algorithm','imitation')
        self.silence_readout = silence_readout
        self.checkpoint = str(checkpoint)

    @torch.no_grad()
    def predict(self, observation, deterministic=True):
        if not deterministic:
            raise ValueError("This student is a deterministic action-imitation policy")
        x = torch.as_tensor(observation, dtype=torch.float32)
        single = x.ndim == 1
        action = self.policy(x[None] if single else x, silence_readout=self.silence_readout).numpy()
        return (action[0] if single else action), None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kind", choices=("graph", "mlp"), required=True)
    parser.add_argument("--device", choices=("cpu", "cuda:0"), default="cpu",
                        help="CUDA requires the overnight runtime --gpu path and a verified CUDA environment")
    parser.add_argument("--train-data", type=Path, nargs="+", default=[Path("artifacts/imitation/teacher-train")])
    parser.add_argument("--validation-data", type=Path, default=Path("artifacts/imitation/teacher-validation"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--resume", type=Path, help="Continue optimizer and RNG state into a new output directory")
    parser.add_argument('--behavior-data',type=Path,help='Provenance-checked actions of this exact initializer on calm training states')
    parser.add_argument('--behavior-weight',type=float,default=0.,help='Optional preservation MSE multiplier; distinct from teacher imitation')
    parser.add_argument('--correction-data',type=Path,help='Separate teacher-label fitting windows, sampled at a declared batch fraction')
    parser.add_argument('--correction-validation-data',type=Path,help='Episode-disjoint correction labels for reporting only')
    parser.add_argument('--correction-fraction',type=float,default=0.,help='Fraction of each fitting batch drawn from correction-data; requires both correction paths')
    parser.add_argument("--graph-backend", choices=("full", "compiled"), help="Execution backend; defaults to the checkpoint choice")
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--report-every", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, help="Defaults to 3e-4, or the resumed optimizer value")
    parser.add_argument("--leg-loss-share",type=float,help="Optional full-body initialization weighting; e.g. .5 shares loss equally between 100 legs and 600 upper-body channels. Inherited on resume.")
    parser.add_argument("--seed", type=int, default=0)
    train(parser.parse_args())
