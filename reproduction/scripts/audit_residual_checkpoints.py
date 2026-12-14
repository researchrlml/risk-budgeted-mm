"""Compare the saved pacing and order-aware checkpoints and December decisions."""

import argparse
import concurrent.futures
import json
import multiprocessing
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

import run_d3_pilot as d3
from run_d3_batch import use_order_manager_lookup

LABELS = tuple(d3.ARMS)[1:]
ACTIONS = [f'action_{i}' for i in range(4)]
EPS = 1e-8


def first_step(a, b):
    mismatch = np.not_equal(a, b)
    rows = np.flatnonzero(mismatch.reshape(len(mismatch), -1).any(axis=1))
    return int(rows[0] + 1) if len(rows) else None


def audit_weights(scope, seed, hashes, cfg):
    labels = LABELS
    episode = cfg['branch_episodes']
    payloads = [scope['torch_load_compat'](scope['snapshot_checkpoint_path'](seed, label, episode))
                for label in labels]
    bundles = [scope['load_snapshot_bundle'](seed, label, episode) for label in labels]
    for label, payload, bundle in zip(labels, payloads, bundles):
        assert payload['seed'] == seed and payload['label'] == label
        assert payload['arm_spec'] == cfg['arms'][label]
        for name, actual in (('actor', bundle.actor.state_dict()), ('state_encoder', bundle.se.state_dict())):
            expected = payload['bundle'][name]
            assert actual.keys() == expected.keys()
            assert all(torch.equal(actual[key], expected[key]) for key in actual)

    assert payloads[0]['initial_fingerprint'] == payloads[1]['initial_fingerprint']
    a, b = [p['bundle'] for p in payloads]
    diffs = {
        module: {key: (a[module][key] - b[module][key]).abs().max().item()
                 for key in a[module] if not torch.equal(a[module][key], b[module][key])}
        for module in ('actor', 'state_encoder', 'target_actor', 'target_state_encoder',
                       'reward_critics', 'cost_critics', 'target_reward_critics', 'target_cost_critics')
    }
    w_a, w_b = [p['bundle']['actor']['net.0.weight'] for p in payloads]
    recent = []
    for label, payload in zip(labels, payloads):
        replay = payload['replay']
        assert replay['pos'] == replay['size'] and replay['size'] < replay['capacity']
        count = payload['branch_env_step']
        assert 0 < count <= replay['size']
        recent.append({name: replay[name][-count:] for name in ('state_idx', 'next_state_idx',
                      'action', 'private', 'next_private', 'reward', 'cost', 'done')})
    rp, ro = recent
    assert len(rp['action']) == len(ro['action'])
    alarm_train = ro['private'][:, -1]
    assert np.count_nonzero(rp['private'][:, -1]) == 0
    assert np.all(alarm_train >= 0)
    step = first_step(rp['action'], ro['action'])
    new_end = scope['D3_CFG']['controller_block_steps']
    first_context_alarm = first_step(alarm_train, np.zeros_like(alarm_train))
    first_action_delta = (ro['action'][step - 1] - rp['action'][step - 1]).tolist() if step else None
    return {
        'seed': seed,
        'checkpoint_sha256': {label: hashes[label] for label in labels},
        'payload_identity_and_loaded_actor_encoder_verified': True,
        'training_transitions_per_arm': len(rp['action']),
        'arm_specs': {p['label']: p['arm_spec'] for p in payloads},
        'max_abs_weight_difference_per_tensor': diffs,
        'actor_max_abs_difference_without_fill_alarm_column': max(
            (a['actor'][key] - b['actor'][key]).abs().max().item()
            for key in a['actor'] if key != 'net.0.weight'
        ) if torch.equal(w_a[:, :-1], w_b[:, :-1]) else max(
            (w_a[:, :-1] - w_b[:, :-1]).abs().max().item(),
            *(delta for key, delta in diffs['actor'].items() if key != 'net.0.weight')
        ),
        'pacing_fill_alarm_actor_column_max_abs': w_a[:, -1].abs().max().item(),
        'order_aware_fill_alarm_actor_column_max_abs': w_b[:, -1].abs().max().item(),
        'order_aware_training_alarm_max': float(alarm_train.max()),
        'order_aware_training_alarm_nonzero': int(np.count_nonzero(alarm_train)),
        'order_aware_training_alarm_above_1e_minus_8': int(np.count_nonzero(alarm_train > EPS)),
        'first_positive_training_context_alarm_step': first_context_alarm,
        'first_training_controller_block_end_step': new_end,
        'first_training_action_difference_step': step,
        'first_training_action_difference_order_aware_minus_pacing': first_action_delta,
        'first_training_reward_difference_step': first_step(rp['reward'], ro['reward']),
        'first_training_risk_cost_difference_step': first_step(rp['cost'], ro['cost']),
        'first_training_snapshot_index_difference_step': first_step(rp['state_idx'], ro['state_idx']),
    }


def audit_decisions(repo, reference, runtime, config, manifest, seed, window):
    scope = d3.load_pilot_window(repo, runtime, config, manifest)
    use_order_manager_lookup()
    pre = []
    frames = []
    start = manifest['pilot']['start_idx'] - manifest['pilot']['segment_start_idx']
    episode = config['branch_episodes']
    for label in LABELS:
        bundle = scope['load_snapshot_bundle'](seed, label, episode)
        assert isinstance(bundle.actor.net[-1], torch.nn.Tanh)
        pre_tanh = []

        def observe(_module, args):
            pre_tanh.append(args[0][0].detach().cpu().numpy().copy())

        with bundle.actor.net[-1].register_forward_pre_hook(observe):
            _, frame = scope['rollout_d3'](bundle, start, manifest['pilot']['split'], label, episode)
        frame['seed'] = seed
        frame['start_idx'] = manifest['pilot']['start_idx']
        ref = pd.read_parquet(reference / 'runs' / window / str(seed) / f'{label.lower()}_trace.parquet')
        pd.testing.assert_frame_equal(frame, ref, check_exact=True)
        pre.append(np.stack(pre_tanh))
        frames.append(frame)
    a, b = pre
    p, o = [frame[ACTIONS].to_numpy() for frame in frames]
    alarms = frames[1].context_fill_alarm.to_numpy()
    print(window, seed, 'pre-tanh max delta', np.max(np.abs(b - a)), 'action differences',
          np.count_nonzero(np.any(p != o, axis=1)), flush=True)
    return {
        'window': window,
        'seed': seed,
        'steps': len(a),
        'saved_traces_match_exactly': True,
        'max_abs_pre_tanh_difference': float(np.max(np.abs(b - a))),
        'decisions_with_any_pre_tanh_difference': int(np.count_nonzero(np.any(a != b, axis=1))),
        'decisions_with_any_action_difference': int(np.count_nonzero(np.any(p != o, axis=1))),
        'pacing_components_strictly_inside_minus_one_and_one': int(np.sum(np.abs(p) < 1)),
        'order_aware_max_gap_N': float(frames[1].latent_gap_N.max()),
        'order_aware_max_context_alarm': float(alarms.max()),
        'order_aware_alarm_above_1e_minus_8': int(np.count_nonzero(alarms > EPS)),
        'max_residual_after_difference': float(np.max(np.abs(frames[0].residual_after - frames[1].residual_after))),
        'first_decision': {
            'pacing_logits': a[0].tolist(),
            'order_aware_logits': b[0].tolist(),
            'pacing_actions': p[0].tolist(),
            'order_aware_actions': o[0].tolist(),
            'order_aware_alarm': float(alarms[0]),
        },
    }


def audit(repo, prepared, archive, reference, output, workers):
    if output.exists():
        raise FileExistsError(output)
    plan = json.loads((reference / "manifest.json").read_text())
    manifest = json.loads((prepared / "manifest.json").read_text())
    config = json.loads((repo / d3.CONFIG).read_text())
    d3.configure_worker()
    with TemporaryDirectory(prefix='d3-explain-') as name:
        shared = Path(name)
        hashes = {s: d3.restore_checkpoints(archive, shared, s, config['branch_episodes'])
                  for s in config['seeds']}
        assert {str(s): digests for s, digests in hashes.items()} == plan['checkpoint_sha256']
        window_manifests = {}
        for window in plan['windows']:
            key = window['window']
            one = {**manifest, 'pilot': window['pilot']}
            window_manifests[key] = one
            d3.slice_inputs(repo, prepared, shared / key, one)
            (shared / key / 'checkpoints').symlink_to(shared / 'checkpoints', target_is_directory=True)
        scope = d3.load_evaluation(repo, shared / plan['windows'][0]['window'], config)
        checkpoints = [audit_weights(scope, seed, hashes[seed], config) for seed in config['seeds']]
        with concurrent.futures.ProcessPoolExecutor(max_workers=workers,
            mp_context=multiprocessing.get_context('spawn'), initializer=d3.configure_worker) as pool:
            jobs = [pool.submit(audit_decisions, repo, reference, shared / key, config, one, seed, key)
                    for key, one in window_manifests.items() for seed in config['seeds']]
            decision_checks = [job.result() for job in concurrent.futures.as_completed(jobs)]
        decision_checks.sort(key=lambda row: (row['window'], row['seed']))
    july = pd.read_csv(repo / 'results/d3/seed_level_primary_ablation.csv')
    calibration = config['fill_calibration']
    report = {
        'symbol': plan['symbol'],
        'scope': 'D3 final checkpoint and receipt-clock rollout audit',
        'checkpoint_episode': config['branch_episodes'],
        'method_digest': config['method_digest'],
        'fill_alarm_latent_gap_cutoff_in_quote_sizes': calibration['alarm_threshold'] * config['target_budget'] / calibration['conversion_factor'],
        'reading': 'The actor pre-tanh inputs were read during an instrumented replay and the complete generated traces compared with the stored December traces.',
        'checkpoints':checkpoints,
        'december_pairwise_decisions':decision_checks,
        'july_published_paired_risk':july.to_dict('records'),
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x") as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write("\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo-root", "prepared", "checkpoints", "reference", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=5)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    audit(args.repo_root.resolve(), args.prepared.resolve(), args.checkpoints.resolve(),
          args.reference.resolve(), args.output.resolve(), args.workers)



if __name__ == '__main__':
    main()
