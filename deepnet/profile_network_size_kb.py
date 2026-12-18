"""Measure how much GPU memory each APT network uses for training.

For every network (and backbone) offered by the front end, and for a grid of batch sizes and
(square) network input sizes, a dummy training set is created and a few training iterations
are run with APT_interface in a separate process. The peak GPU memory of that process is
recorded. The results are used by matlab/get_network_size.m to estimate the memory needed
for training.

Usage (on a machine with an otherwise idle GPU):
  python profile_network_size_kb.py list
      lists the network variants and their indices
  python profile_network_size_kb.py profile [--networks mdn_joint_fpn:hrnet,multi_dekr] [--batchsizes 1,2,4,8]
                                            [--imsizes 256,512,1024] [--restart]
      profiles the networks, writing one csv per network variant into --outdir
  python profile_network_size_kb.py collect
      merges the csvs in --outdir into data/network_memory.csv, which the front end reads

The base config (--base_conf) is the conf_nocrop.json of any two-stage head-tail trn pack. Its
first stage parameters are used for the multi-animal networks and its second stage parameters
for the single animal networks.
"""

import argparse
import collections
import copy
import csv
import glob
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time

this_dir = os.path.dirname(os.path.abspath(__file__))
nets_yaml_file = os.path.join(this_dir, '..', 'matlab', 'trackers', 'dt', 'nets.yaml')
default_base_conf = '/groups/branson/home/kabram/temp/ma_expts/alice/trn_packdir_07122023/2stageHT/conf_nocrop.json'
default_out_dir = os.path.join(this_dir, 'network_memory_profile')
default_collect_file = os.path.join(this_dir, 'data', 'network_memory.csv')
default_batch_sizes = [1, 2, 4, 8, 16]
default_im_sizes = [128, 256, 512, 1024, 2048]
n_keypoints = 10
n_iterations = 20
result_prefix = 'PROFILE_RESULT:'

# backbone is '' for the networks whose backbone cannot be chosen
Network = collections.namedtuple('Network', ['net_type', 'backbone', 'is_multi', 'params'])

grone_backbones = ['resnet50', 'hrnet', 'vit', 'convnext', 'swin', 'hrformer', 'davit']
dekr_backbones = ['hrnet', 'hrformer']

# Networks in nets.yaml that cannot be profiled
skipped_networks = {'dpk': 'training is not implemented in APT_interface (dpk not implemented)',
                    'mdn': 'deprecated, hidden by the front end'}


def make_network_list():
    """All the network variants to profile."""
    nets = []
    for backbone in grone_backbones:
        nets.append(Network('mdn_joint_fpn', backbone, False, {'mdn_backbone': backbone}))
    for backbone in grone_backbones:
        params = {'mdn_backbone': backbone}
        if backbone == 'vit':
            # training fails in the loss function with the loss mask on
            params['multi_loss_mask'] = False
        nets.append(Network('multi_mdn_joint_torch', backbone, True, params))
    for backbone in dekr_backbones:
        nets.append(Network('multi_dekr', backbone, True, {'mmpose_net': 'dekr', 'mmpose_dekr_backbone': backbone}))
    nets += [
        Network('multi_cid', '', True, {'mmpose_net': 'cid', 'multi_loss_mask': False}),
        Network('multi_openpose', '', True, {}),
        Network('detect_mmdetect', '', True, {'mmdetect_net': 'detr'}),
        Network('detect_frcnn', '', True, {'mmdetect_net': 'frcnn'}),
        Network('detect_rtmdet', '', True, {'mmdetect_net': 'rtmdet'}),
        Network('mmpose', '', False, {'mmpose_net': 'mspn'}),
        Network('hrformer', '', False, {'mmpose_net': 'hrformer'}),
        Network('hrnet', '', False, {'mmpose_net': 'hrnet'}),
        Network('vitpose', '', False, {'mmpose_net': 'vitpose'}),
        Network('deeplabcut', '', False, {'dlc_override_dlsteps': True}),
        Network('openpose', '', False, {}),
        Network('unet', '', False, {}),
    ]
    return nets


networks = make_network_list()


def front_end_network_types():
    """Names of the networks defined in the front end's nets.yaml."""
    with open(nets_yaml_file) as f:
        return re.findall(r'^(\w+):\s*$', f.read(), flags=re.MULTILINE)


def check_network_list():
    """Error out if the front end and this script disagree on the set of networks."""
    front_end = set(front_end_network_types())
    listed = {n.net_type for n in networks} | set(skipped_networks)
    assert front_end == listed, (f'Network list is out of date. In nets.yaml but not here: {front_end - listed}. '
                                 f'Here but not in nets.yaml: {listed - front_end}')


def network_id(net):
    """Identifier of a network variant, eg 'mdn_joint_fpn:hrnet' or 'unet'."""
    return f'{net.net_type}:{net.backbone}' if net.backbone else net.net_type


def select_networks(selection):
    """Network variants matching a comma separated list of ids or net types. All if None."""
    if selection is None:
        return networks
    selected = []
    for name in selection.split(','):
        matches = [n for n in networks if name in (n.net_type, network_id(n))]
        assert matches, f'Unknown network {name}'
        selected += matches
    return selected


def add_default_params(dt_params, net_type):
    """Fill in the network specific parameters missing from the base config with the front end defaults."""
    params_file = os.path.join(os.path.dirname(nets_yaml_file), f'params_deeptrack_{net_type}.json')
    if not os.path.exists(params_file):
        return
    with open(params_file) as f:
        sections = json.load(f)
    for section_name, section in sections.items():
        if not isinstance(section, dict):
            continue
        target = dt_params['DeepTrack'].setdefault(section_name, {})
        for name, param in section.items():
            if isinstance(param, dict) and 'DefaultValue' in param:
                target.setdefault(name, param['DefaultValue'])


def make_dummy_trn_pack(pack_dir, base_conf, net, im_sz, n_images):
    """Create a trn pack (conf json, loc json and images) with random images and labels."""
    import numpy as np
    import cv2

    stage_idx = 0 if net.is_multi else 1
    tracker_data = copy.deepcopy(base_conf['TrackerData'][stage_idx])
    tracker_data['trnNetTypeString'] = net.net_type
    add_default_params(tracker_data['sPrmAll']['ROOT'], net.net_type)
    conf = {k: v for k, v in base_conf.items() if k not in ('TrackerData', 'MovieCropRois')}
    conf['ProjName'] = 'memory_profile'
    conf['Config'] = dict(base_conf['Config'], MultiAnimal=int(net.is_multi), NumViews=1,
                          NumLabelPoints=n_keypoints, NumChans=3, HasTrx=False, HasCrops=False)
    conf['MovieInfo'] = {'NumRows': im_sz, 'NumCols': im_sz}
    conf['MovieCropRois'] = []
    conf['TrackerData'] = tracker_data

    os.makedirs(os.path.join(pack_dir, 'im'), exist_ok=True)
    rng = np.random.default_rng(0)
    loc_data = []
    for ndx in range(n_images):
        im_name = f'im/{ndx:05d}.png'
        cv2.imwrite(os.path.join(pack_dir, im_name), rng.integers(0, 256, (im_sz, im_sz, 3), dtype=np.uint8))
        # 1-based, [x for all points, y for all points]
        locs = rng.uniform(0.25 * im_sz, 0.75 * im_sz, (2, n_keypoints)) + 1
        (x0, y0), (x1, y1) = locs.min(axis=1), locs.max(axis=1)
        loc_data.append({'img': [im_name], 'imov': 1, 'frm': ndx + 1, 'itgt': 1, 'ntgt': 1, 'split': 1,
                         'roi': [x0, x0, x1, x1, y0, y1, y1, y0], 'extra_roi': [],
                         'pabs': locs.flatten().tolist(), 'occ': [0] * n_keypoints})

    conf_file = os.path.join(pack_dir, 'conf.json')
    loc_file = os.path.join(pack_dir, 'loc.json')
    with open(conf_file, 'w') as f:
        json.dump(conf, f)
    with open(loc_file, 'w') as f:
        json.dump({'movies': ['dummy.avi'], 'splitnames': ['trn'], 'locdata': loc_data}, f)
    return conf_file, loc_file


def train_once(net, batch_size, im_sz, base_conf_file):
    """Run a short training in this process and print its peak memory use."""
    work_dir = tempfile.mkdtemp(prefix='apt_memory_profile_')
    try:
        with open(base_conf_file) as f:
            base_conf = json.load(f)
        conf_file, loc_file = make_dummy_trn_pack(work_dir, base_conf, net, im_sz, max(8, 2 * batch_size))

        # imports are here so that the parent process does not use the GPU
        import APT_interface as apt
        import torch
        import tensorflow as tf

        params = dict(net.params)
        params.update({'batch_size': batch_size, 'rescale': 1, 'dl_steps': n_iterations,
                       'display_step': n_iterations, 'save_step': n_iterations})
        # the skeleton and flip pairs in the base config are for its own keypoints
        params.update({'flipLandmarkMatches': {}, 'op_affinity_graph': [[i, i + 1] for i in range(n_keypoints - 1)]})
        if net.is_multi:
            params['multi_crop_ims'] = False
        conf_params = [s for k, v in params.items() for s in (k, repr(v))]
        apt.main([conf_file, '-name', 'memory_profile', '-json_trn_file', loc_file, '-conf_params', *conf_params,
                  '-type', net.net_type, '-cache', os.path.join(work_dir, 'cache'), '-no_except',
                  'train', '-use_cache'])

        # nan if the framework did not use the GPU
        peak = torch.cuda.max_memory_reserved()
        try:
            peak = max(peak, tf.config.experimental.get_memory_info('GPU:0')['peak'])
        except (ValueError, RuntimeError):
            pass
        print(f'{result_prefix}{peak}', flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


def gpu_memory_used():
    """Bytes used on the GPU that the training runs on, from all processes."""
    device = os.environ.get('CUDA_VISIBLE_DEVICES', '0').split(',')[0]
    out = subprocess.run(['nvidia-smi', f'--id={device}', '--query-gpu=memory.used', '--format=csv,noheader,nounits'],
                         capture_output=True, text=True, check=True).stdout
    return int(out) * 1024 ** 2


def measure(net_index, batch_size, im_sz, base_conf_file, log_file, timeout):
    """Profile one network, batch size and image size in a subprocess.

    Returns (peak bytes, was out of memory). The peak is nan if the training failed.
    """
    baseline = gpu_memory_used()
    cmd = [sys.executable, os.path.abspath(__file__), 'profilesingle', '--net_index', str(net_index),
           '--batchsizes', str(batch_size), '--imsizes', str(im_sz), '--base_conf', base_conf_file]
    max_used = baseline
    with open(log_file, 'w') as log:
        # so that the cuda and nvidia-smi device numbers agree
        # and so that tensorflow does not grab the whole GPU
        env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', TF_FORCE_GPU_ALLOW_GROWTH='true')
        process = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=this_dir, env=env)
        start = time.time()
        while process.poll() is None:
            max_used = max(max_used, gpu_memory_used())
            if time.time() - start > timeout:
                process.kill()
                process.wait()
            time.sleep(0.1)

    with open(log_file, errors='replace') as log:
        output = log.read()
    results = re.findall(f'^{result_prefix}(.*)$', output, flags=re.MULTILINE)
    if process.returncode != 0 or not results:
        is_oom = re.search('OutOfMemory|out of memory|ResourceExhausted', output) is not None
        return math.nan, is_oom
    return max(max_used - baseline, float(results[-1])), False


def read_results(csv_file):
    """Dict from (network, backbone, batch size, image size) to peak bytes."""
    with open(csv_file, newline='') as f:
        return {(r['network'], r['backbone'], int(r['batch_size']), int(r['image_size'])): float(r['peak_bytes'])
                for r in csv.DictReader(f)}


def write_results(csv_file, results):
    """Write the dict returned by read_results to a csv file."""
    with open(csv_file, 'w', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(['network', 'backbone', 'batch_size', 'image_size', 'peak_bytes'])
        for key in sorted(results):
            writer.writerow([*key, results[key]])


def profile(nets, batch_sizes, im_sizes, out_dir, base_conf_file, restart, timeout):
    """Profile the networks over the grid of batch and image sizes."""
    os.makedirs(os.path.join(out_dir, 'log'), exist_ok=True)
    for net in nets:
        name = network_id(net).replace(':', '_')
        out_file = os.path.join(out_dir, f'network_memory_{name}.csv')
        results = read_results(out_file) if restart and os.path.exists(out_file) else {}
        oom_sizes = []
        for batch_size in sorted(batch_sizes):
            for im_sz in sorted(im_sizes):
                key = (net.net_type, net.backbone, batch_size, im_sz)
                if key in results and not math.isnan(results[key]):
                    continue
                if any(batch_size >= b and im_sz >= s for b, s in oom_sizes):
                    results[key] = math.nan
                    continue
                log_file = os.path.join(out_dir, 'log', f'{name}_bs{batch_size}_im{im_sz}.log')
                peak, is_oom = measure(networks.index(net), batch_size, im_sz, base_conf_file, log_file, timeout)
                if is_oom:
                    oom_sizes.append((batch_size, im_sz))
                results[key] = peak
                status = 'out of memory' if is_oom else f'failed, see {log_file}' if math.isnan(peak) else \
                    f'{peak / 1024 ** 3:.2f} GB'
                print(f'{network_id(net)} batch size {batch_size}, image size {im_sz}: {status}', flush=True)
                write_results(out_file, results)
        write_results(out_file, results)


def collect(out_dir, collect_file):
    """Merge the per network csvs into the file that the front end reads."""
    results = read_results(collect_file) if os.path.exists(collect_file) else {}
    for csv_file in glob.glob(os.path.join(out_dir, 'network_memory_*.csv')):
        results.update({k: v for k, v in read_results(csv_file).items() if not math.isnan(v)})
    write_results(collect_file, results)
    print(f'Wrote {len(results)} measurements to {collect_file}')
    have_data = {(k[0], k[1]) for k in results}
    missing = [network_id(n) for n in networks if (n.net_type, n.backbone) not in have_data]
    if missing:
        print(f'No data for: {", ".join(missing)}')


def int_list(s):
    """Parse a comma separated list of integers."""
    return [int(x) for x in s.split(',')]


def main(argv):
    """Command line entry point."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('action', choices=['list', 'profile', 'profilesingle', 'collect'])
    parser.add_argument('--networks', help='Comma separated net types or net_type:backbone. Default all')
    parser.add_argument('--net_index', type=int, help='Index of the network, for profilesingle')
    parser.add_argument('--batchsizes', type=int_list, default=default_batch_sizes)
    parser.add_argument('--imsizes', type=int_list, default=default_im_sizes)
    parser.add_argument('--base_conf', default=default_base_conf)
    parser.add_argument('--outdir', default=default_out_dir)
    parser.add_argument('--collect_file', default=default_collect_file)
    parser.add_argument('--restart', action='store_true', help='Keep existing measurements, redo only the missing and failed')
    parser.add_argument('--timeout', type=int, default=900, help='Seconds allowed per measurement')
    args = parser.parse_args(argv)

    check_network_list()
    if args.action == 'list':
        for ndx, net in enumerate(networks):
            print(ndx, network_id(net))
        for net_type, reason in skipped_networks.items():
            print(f'- {net_type} not profiled: {reason}')
    elif args.action == 'profile':
        profile(select_networks(args.networks), args.batchsizes, args.imsizes, args.outdir, args.base_conf,
                args.restart, args.timeout)
    elif args.action == 'profilesingle':
        train_once(networks[args.net_index], args.batchsizes[0], args.imsizes[0], args.base_conf)
    elif args.action == 'collect':
        collect(args.outdir, args.collect_file)


if __name__ == '__main__':
    main(sys.argv[1:])
