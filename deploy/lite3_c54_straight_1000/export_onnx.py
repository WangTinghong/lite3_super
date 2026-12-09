from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys
import types
import numpy as np
import onnx
import torch

if importlib.util.find_spec("torch.optim._muon") is None:
    def unavailable(*args, **kwargs):
        raise RuntimeError("This process only exports the policy")
    shim = types.ModuleType("torch.optim._muon")
    shim._adjust_lr = shim._zeropower_via_newtonschulz = unavailable
    sys.modules[shim.__name__] = shim

from agents.supermimic.config import SuperMimicConfig
from agents.supermimic.export import _prepare_policy, _write_onnx
from agents.supermimic.interfaces import AlgorithmSpec
from agents.supermimic.policy import make_actor

p, out = map(Path, sys.argv[1:])
snap_path = p.with_name("task_config.json")
snapshot = json.loads(snap_path.read_text())
cfg = snapshot["config"]
ck = torch.load(p, map_location="cpu", weights_only=True)
spec = AlgorithmSpec(**ck["spec"])
assert ck["iteration"] == 1000 and ck["spec_hash"] == snapshot["spec_hash"]
assert spec.history_length == 5 and spec.observation_dim == 49 and spec.action_dim == 12
assert spec.semantic_id.endswith(":imu_relative_heading_v1")
assert ck["format"] == spec.model_id == "supermimic_moe_velocity_v1"
gait = cfg["reward"]["gait"]
dt = cfg["sim"]["timestep"] * cfg["control"]["decimation"]
assert cfg["experiment"]["actor_phase"] and not cfg["experiment"]["actor_foot_phase"]
assert gait["period"] == .54 and gait["command_threshold"] == .1
assert not (gait["speed_period_points"] or gait["bound_switch_speeds"] or gait["train_fixed_bound"])
assert dt == .02 and cfg["reward"]["tracking_linear_frame"] == "body"
joint_kinds = ("HipX","HipY","Knee")
joints = [f"{leg}_{name}_joint" for leg in ("FL","FR","HL","HR") for name in joint_kinds]
init = [cfg["init_state"]["default_joint"][k] for k in joints]
ctrl = cfg["control"]
assert init == [0., -1., 1.8]*4
assert [(ctrl["action_scales"][k], ctrl["stiffness"][k], ctrl["damping"][k]) for k in joint_kinds] == [(.25,20.,.7)]*3
assert cfg["env"]["num_observations"] == 47 and cfg["env"]["num_obs_history"] == 5
layout = [("base_angular_velocity_body",3),("projected_gravity_body",3),
          ("joint_position_offset_with_encoder_bias",12),("joint_velocity",12),
          ("previous_unscaled_action",12),("velocity_command_body_xy_world_yaw",3),
          ("gait_phase_sin_cos",2),("relative_heading_error_sin",1),
          ("relative_heading_error_cos_minus_one",1)]
actor = make_actor(spec, SuperMimicConfig(**ck["config"]), tuple(w for _,w in layout))
actor.load_state_dict(ck["actor"],strict=True)
meta = {
    "spec_hash": ck["spec_hash"], "source_checkpoint_sha256": sha256(p.read_bytes()).hexdigest(),
    "source_task_config_sha256": sha256(snap_path.read_bytes()).hexdigest(),
    "source_sim_interactions": ck["real_steps"],
    "source_network_precision": "bf16" if ck["execution"]["actor_bf16"] else "fp32",
    "command_frame": "body_xy_world_yaw", "joint_names": joints,
    "action_joint_names": joints, "default_joint_positions": init, "action_scales": [.25]*12,
    "stiffness": [20.]*12, "damping": [.7]*12,
    "control_dt_seconds": dt, "observation_layout": [{"name": n,"width":w} for n,w in layout],
    "gait_phase": {"clock":"episode_elapsed_time","period_seconds":.54,"columns":[45,46],
                   "ticks":27,"feature_order":["sin","cos"],"standing_command_threshold":.1},
    "heading_reference": {"columns":[47,48],"source":"IMU angular rate projected on world vertical",
                          "error":"target minus heading; trapezoidal integration",
                          "forward_minimum_mps":.55,"near_zero_tolerance":.001,
                          "retain_in_stand":True,"reset_in_manual_turn_or_lateral_motion":True,
                          "modifies_velocity_command":False},
    "joint_target_formula":"default_joint_positions + actions * action_scales",
    "inference_action":"deterministic_mean",
}
module, metadata = _prepare_policy(actor, ck["iteration"], meta)
onnx_path = out/"lite3_c54_straight_1000.onnx"
_write_onnx(module, onnx_path, metadata)
(out/"policy_1000.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+"\n")
onnx.checker.check_model(str(onnx_path),full_check=True)
rng = torch.Generator().manual_seed(1000)
normalizer = module.normalizer
cases = normalizer.mean + torch.randn(256,245,generator=rng) * normalizer.var.sqrt()
# Physical standing histories and forward command transitions in addition to normalized stress cases.
frames = torch.zeros(96,5,49)
frames[...,5] = -1
frames[:32,2:,42] = .7
frames[32:64,:,42] = 1.
phase = torch.arange(96*5).view(96,5) * (2*torch.pi/27)
frames[...,45] = torch.sin(phase)*(frames[...,42]>.1)
frames[...,46] = torch.cos(phase)*(frames[...,42]>.1)
offset = torch.linspace(-.25,.25,96)[:,None]
frames[...,47] = offset.sin()
frames[...,48] = offset.cos()-1
cases = torch.cat([torch.zeros(1,245), frames.reshape(-1,245), cases])
with torch.inference_mode():
    expected = module(cases).numpy()
try:
    import onnxruntime as ort
except ImportError:
    from onnx.reference import ReferenceEvaluator
    evaluator = ReferenceEvaluator(onnx.load(onnx_path))
    runtime = "ONNX ReferenceEvaluator"
else:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    evaluator = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    runtime = f"ONNX Runtime CPU {ort.__version__}"
def run(x):
    return evaluator.run(["actions"], {"obs_history": x.numpy()})[0]
output = run(cases)
np.testing.assert_allclose(output,expected,rtol=1e-4,atol=1e-5)
np.testing.assert_allclose(run(cases[50:51]),expected[50:51],rtol=1e-4,atol=1e-5)
stats = dict(runtime=runtime, cases=len(cases), max_absolute_action_error=float(np.abs(output-expected).max()),
             max_absolute_target_error_rad=.25*float(np.abs(output-expected).max()),
             sha256_onnx=sha256(onnx_path.read_bytes()).hexdigest())
(out/"onnx_verification.json").write_text(json.dumps(stats,indent=2)+"\n")
print(stats,flush=True)
