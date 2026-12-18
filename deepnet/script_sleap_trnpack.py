"""
Creates training packs (loc.json and conf_nocrop.json) for the SLEAP datasets in the layout that run_apt_ma_expts.py
uses, and compares the configs and coco databases that APT_interface makes from them with the ones that
script_deeplabcut_dataset.py uses for the SLEAP models.

python script_sleap_trnpack.py make --out <dir>            create the training packs
python script_sleap_trnpack.py conf --out <dir>            compare configs, and list the -conf_params still needed
python script_sleap_trnpack.py db --out <dir> --names fly13 --algs grone
                                                           run APT_interface -only_aug and compare the coco databases
"""

import argparse
import copy
import json
import os
import subprocess
import sys

import cv2
import numpy as np

import PoseTools as pt
import APT_interface as apt

deepnet_dir = os.path.dirname(os.path.abspath(__file__))
template_dir = '/groups/branson/home/kabram/temp/ma_expts/chimpact/trn_packdir_01122026'
splits = ['trn', 'trnval']  # trn: train on train, validate on val. trnval: train on train+val

# alg name as in run_apt_ma_expts -> sleap network name(s), one per stage
algs = {
    'grone': ['grone'],
    'grone_hrnet': ['grone_hrnet'],
    'grone_hrformer': ['grone_hrformer'],
    'cid': ['cid'],
    'dekr': ['dekr'],
    'dekr_hrformer': ['dekr_hrformer'],
    'openpose': ['openpose'],
    'openpose_4x': ['openpose_4x'],
    '2stageBBox': ['detr', 'mdn_bbox'],
    '2stageBBox_hrformer': ['detr', 'hrformer_bbox'],
    '2stageBBox_grone_hrnet': ['detr', 'mdn_bbox_hrnet'],
    '2stageBBox_frcnn': ['frcnn', 'mdn_bbox'],
    '2stageBBox_frcnn_hrformer': ['frcnn', 'hrformer_bbox'],
    '2stageHT': ['td_grone', 'mdn_ht'],
    '2stageHT_hrnet_grone_hrnet': ['td_grone_hrnet', 'mdn_ht_hrnet'],
    '2stageHT_hrnet_hrformer': ['td_grone_hrnet', 'hrformer_ht'],
}
# conf directory -> alg whose settings go into conf_nocrop.json. The other algs using the directory need -conf_params
base_algs = ['grone', 'cid', 'dekr', 'openpose', '2stageBBox', '2stageHT']


def conf_dir_of(alg):
    for base in ['2stageBBox', '2stageHT', 'grone', 'dekr', 'openpose', 'cid']:
        if alg.startswith(base):
            return base
    raise ValueError(alg)


def net_type_of(alg, stage):
    """APT network type, following ma_expt.get_settings"""
    if alg.startswith('2stage'):
        if stage == 0:
            return 'detect_mmdetect' if 'BBox' in alg else 'multi_mdn_joint_torch'
        return 'mmpose' if alg.endswith('hrformer') else 'mdn_joint_fpn'
    return {'grone': 'multi_mdn_joint_torch', 'cid': 'multi_cid', 'dekr': 'multi_dekr',
            'openpose': 'multi_openpose'}[conf_dir_of(alg)]


def load_sleap_defs():
    """The definitions of the LEAP DATASETS section of script_deeplabcut_dataset.py"""
    src = open(os.path.join(deepnet_dir, 'script_deeplabcut_dataset.py')).read()
    start = src.index('## LEAP DATASETS')
    end = src.index('## Train bottom up\n', start)
    defs = {'pt': pt, 'apt': apt, 'cv2': cv2, 'np': np}
    exec(src[start:end], defs)
    return defs


def sleap_target(defs, name, net_name, split):
    """The conf that script_deeplabcut_dataset.py trains this network with"""
    net = {n[1]: n for n in defs['all_sleap_nets']()}[net_name]
    is_bottom_up = net_name in [n[1] for n in defs['nets']]
    full_split = 'val' if split == 'trn' else 'full'
    conf, train_name = (defs['sleap_conf'] if is_bottom_up else defs['sleap_td_conf'])(name, net, full_split)
    if net_name.startswith('td_grone'):
        # the sleap script reads files that already have only the head and tail. APT makes them itself
        conf.multi_only_ht = True
    return conf, train_name


# ---------------- loc.json

def coco_files(defs, name, split):
    cdir = f"{defs['bdir']}/{name}"
    if split == 'trn':
        return [(f'{cdir}/train_TF.json', 1), (f'{cdir}/val_TF.json', 2)]
    if split == 'trnval':
        return [(f'{cdir}/train_full_TF.json', 1)]
    return [(f'{cdir}/test_TF.json', 1)]


def make_loc(defs, name, split, box_files=''):
    """APT training pack dict from the coco files. Coordinates are 1-based, unlabeled points are nan.
    The animal boxes of the full frame files are padded. The two stage networks use the tight boxes of the first
    stage files: box_files is '_stage1' or '_stage1_ht' for them, and '' otherwise"""
    movies = []
    locdata = []
    split_names = ['trn', 'val'] if split == 'trn' else [split]
    categories = None
    for imov, (coco_file, split_id) in enumerate(coco_files(defs, name, split), start=1):
        coco = pt.json_load(coco_file)
        categories = coco['categories'][0]
        npts = len(categories['keypoints'])
        movies.append(coco_file)
        if box_files:
            box_coco = pt.json_load(coco_file.replace('_TF.json', f'{box_files}_TF.json'))
            assert [a['image_id'] for a in box_coco['annotations']] == [a['image_id'] for a in coco['annotations']]
            for ann, box_ann in zip(coco['annotations'], box_coco['annotations']):
                ann['bbox'] = box_ann['bbox']
        annotations = {}
        for ann in coco['annotations']:
            annotations.setdefault(ann['image_id'], []).append(ann)
        for frame, image in enumerate(coco['images'], start=1):
            anns = annotations.get(image['id'], [])
            if not anns:
                continue
            target_count = len(anns)
            keypoints = np.array([a['keypoints'] for a in anns], dtype=float).reshape([target_count, npts, 3])
            is_labeled = keypoints[..., 2] > 0
            locs = keypoints[..., :2] + 1
            locs[~is_labeled] = np.nan
            roi = np.zeros([2, 4, target_count])
            for ndx, ann in enumerate(anns):
                x, y, w, h = ann['bbox']
                roi[0, :, ndx] = np.array([x, x + w, x + w, x]) + 1
                roi[1, :, ndx] = np.array([y, y, y + h, y + h]) + 1
            frame_id = f'mov{imov:04d}_frm{frame:08d}'
            locdata.append({'id': frame_id, 'idmovfrm': frame_id, 'img': [image['file_name']], 'imov': imov,
                            'mov': coco_file, 'frm': frame, 'ntgt': target_count, 'split': [split_id] * target_count,
                            'itgt': list(range(1, target_count + 1)),
                            'roi': roi.reshape([8, target_count]).tolist(),
                            'pabs': locs.transpose([2, 1, 0]).reshape([2 * npts, target_count]).tolist(),
                            'occ': np.zeros([npts, target_count], dtype=int).tolist(),
                            'nextra_roi': 0, 'extra_roi': []})
    skeleton = [[int(a) + 1, int(b) + 1] for a, b in categories['skeleton']]
    return {'movies': movies, 'splitnames': split_names, 'locdata': locdata, 'info': {},
            'kpt_info': {'skeleton': skeleton, 'keypoint_names': categories['keypoints']}}


# ---------------- conf json

def pairs_to_string(pairs):
    return ','.join(f'{int(a) + 1} {int(b) + 1}' for a, b in pairs)


def flip_to_string(flips):
    done = sorted({tuple(sorted((int(k), int(v)))) for k, v in flips.items()})
    return pairs_to_string(done)


def plain(value):
    """numpy and tuple values as plain python ones"""
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, (list, tuple)):
        return [plain(v) for v in value]
    return value


def set_leaves(params, target, skip):
    """Sets every leaf of params whose name is an attribute of target"""
    for key, value in params.items():
        if isinstance(value, dict):
            set_leaves(value, target, skip)
        elif key not in skip and hasattr(target, key):
            new_value = plain(getattr(target, key))
            if new_value is not None:
                params[key] = new_value


def fill_params(params, target, net_type):
    """Puts the settings of the sleap conf target into the ROOT parameters of one stage"""
    deep_track = params['DeepTrack']
    special = {'brange', 'crange', 'scale', 'normalize', 'display_step', 'flipLandmarkMatches', 'affinity_graph',
               'ht_pts', 'ManualRadius', 'AlignUsingTrxTheta', 'adjustContrast', 'mmpose_net', 'mmdetect_net',
               'max_n_animals', 'max_n_animals_user', 'is_multi'}
    for section in ['DataAugmentation', 'GradientDescent', 'ImageProcessing', 'LossFunction', 'Saving']:
        if section in deep_track:
            set_leaves(deep_track[section], target, special)
    set_leaves(params['MultiAnimal'], target, special)
    net_section = {'detect_mmdetect': 'MMDetect', 'mdn_joint_fpn': 'GRONe', 'multi_mdn_joint_torch': 'MultiAnimalGRONe',
                   'mmpose': 'MSPN', 'multi_cid': 'CiD', 'multi_dekr': 'DeKR', 'multi_openpose': 'MultiAnimalOpenPose'}
    set_leaves(deep_track[net_section[net_type]], target, special)
    deep_track[net_section[net_type]]['predict_occluded'] = bool(target.predict_occluded)
    # some template confs choose other backbones, so always state it
    deep_track[net_section[net_type]]['mdn_backbone'] = getattr(target, 'mdn_backbone', 'resnet50')

    augmentation = deep_track['DataAugmentation']
    augmentation['brange'] = float(target.brange[1])
    augmentation['crange'] = float(round(target.crange[1] - 1, 6))
    augmentation['flipLandmarkMatches'] = flip_to_string(target.flipLandmarkMatches)
    image_processing = deep_track['ImageProcessing']
    image_processing['scale'] = target.rescale
    image_processing['normalize'] = bool(target.normalize_img_mean)
    image_processing['adjustContrast'] = bool(target.adjust_contrast)
    deep_track['Saving']['display_step'] = target.display_step
    if len(target.op_affinity_graph) > 0:
        deep_track['OpenPose']['affinity_graph'] = pairs_to_string(target.op_affinity_graph)

    target_crop = params['MultiAnimal']['TargetCrop']
    target_crop['AlignUsingTrxTheta'] = bool(target.trx_align_theta)
    target_crop['multi_scale_by_bbox'] = bool(target.multi_scale_by_bbox)
    # APT computes max_n_animals as ceil(1.25 * max_n_animals_user)
    params['MultiAnimal']['Track']['max_n_animals_user'] = (int(target.max_n_animals) - 0.5) / 1.25
    params['MultiAnimal']['Track']['max_n_animals'] = int(target.max_n_animals)
    params['MultiAnimal']['Track']['min_n_animals'] = int(target.min_n_animals)
    params['MultiAnimalDetect']['ht_pts'] = [int(p) + 1 for p in target.ht_pts]


def make_conf_json(defs, name, base_alg):
    """conf_nocrop.json contents, made from a chimpact one"""
    stages = algs[base_alg]
    conf_json = pt.json_load(f'{template_dir}/{base_alg}/conf_nocrop.json')
    targets = [sleap_target(defs, name, net, 'trnval')[0] for net in stages]
    first = targets[0]
    coco = pt.json_load(f"{defs['bdir']}/{name}/train_TF.json")
    image = coco['images'][0]
    npts = len(coco['categories'][0]['keypoints'])
    skeleton = coco['categories'][0]['skeleton']

    conf_json['ProjName'] = f'sleap_{name}'
    conf_json['ProjectFile'] = ''
    conf_json['Config'].update({'MultiAnimal': 1, 'NumViews': 1, 'NumLabelPoints': npts, 'NumChans': 3, 'HasTrx': 0,
                                'HasCrops': False})
    conf_json['MovieInfo'] = {'NumRows': image['height'], 'NumCols': image['width']}
    conf_json['MovieCropRois'] = []

    trackers = conf_json['TrackerData'] if len(stages) == 2 else [conf_json['TrackerData']]
    for stage, (tracker, target) in enumerate(zip(trackers, targets)):
        net_type = net_type_of(base_alg, stage)
        tracker['trnNetTypeString'] = net_type
        params = tracker['sPrmAll']['ROOT']
        fill_params(params, target, net_type)
        # The two stage targets have no skeleton, which leaves the template's. mmpose second stages need edges
        # between the points of the dataset
        if len(target.op_affinity_graph) == 0:
            params['DeepTrack']['OpenPose']['affinity_graph'] = pairs_to_string(skeleton)
        # the second stage crop size. For other stages the frame size is used
        crop_size = targets[-1].imsz[0] if len(stages) == 2 else min(first.imsz)
        params['MultiAnimal']['TargetCrop']['ManualRadius'] = int(crop_size // 2)
        params['MultiAnimalDetect']['multi_only_ht'] = base_alg.startswith('2stageHT')
        params['MultiAnimal']['multi_crop_ims'] = False
        params['MultiAnimal']['multi_loss_mask'] = False
    return conf_json


def make_packs(defs, out_dir, names):
    for name in names:
        for split in splits + ['test']:
            if split == 'test':
                pack_dir = f'{out_dir}/sleap_{name}/gt_packdir_sleap'
            else:
                pack_dir = f'{out_dir}/sleap_{name}/trn_packdir_{split}'
            os.makedirs(pack_dir, exist_ok=True)
            with open(f'{pack_dir}/loc.json', 'w') as fid:
                json.dump(make_loc(defs, name, split), fid)
            if split == 'test':
                continue
            for base in base_algs:
                os.makedirs(f'{pack_dir}/{base}', exist_ok=True)
                with open(f'{pack_dir}/{base}/conf_nocrop.json', 'w') as fid:
                    json.dump(make_conf_json(defs, name, base), fid, indent=1)
                box_files = {'2stageBBox': '_stage1', '2stageHT': '_stage1_ht'}.get(base, '')
                loc_file = f'{pack_dir}/{base}/loc.json'
                if os.path.lexists(loc_file):
                    os.remove(loc_file)
                if box_files:
                    with open(loc_file, 'w') as fid:
                        json.dump(make_loc(defs, name, split, box_files), fid)
                else:
                    os.symlink('../loc.json', loc_file)
                link = f'{pack_dir}/{base}/loc_neg.json'
                if not os.path.lexists(link):
                    os.symlink('loc.json', link)
        print(f'made packs for {name}')


# ---------------- config comparison

# bookkeeping attributes that are expected to differ
ignore_attrs = {'cachedir', 'expname', 'project_file', 'labelfile', 'json_trn_file', 'stage', 'view', 'selpts',
                'mdn_groups', 'coco_im_dir', 'trainfilename', 'valfilename', 'sel_sz', 'multi_frame_sz',
                # not used in training these networks: ID linking crop sizes, the front end's animal count, the
                # tensorboard step and the old unet downsampling
                'multi_animal_crop_sz', 'link_id_cropsz_width', 'link_id_cropsz_height', 'max_n_animals_user',
                'save_td_step', 'unet_rescale'}


def canonical(value):
    value = plain(value)
    if isinstance(value, bool):
        return float(value)
    if isinstance(value, (int, float)):
        return round(float(value), 6)
    if isinstance(value, list):
        return [canonical(v) for v in value]
    if isinstance(value, dict):
        return {str(k): canonical(v) for k, v in value.items()}
    return value


def generated_conf(out_dir, name, alg, stage, split, conf_params=()):
    pack_dir = f'{out_dir}/sleap_{name}/trn_packdir_{split}/{conf_dir_of(alg)}'
    two_stage = len(algs[alg]) == 2
    return apt.create_conf(f'{pack_dir}/conf_nocrop.json', 0, 'conf_check', cache_dir=f'{out_dir}/conf_check_cache',
                           net_type=net_type_of(alg, stage), conf_params=list(conf_params),
                           json_trn_file=f'{pack_dir}/loc.json', first_stage=two_stage and stage == 0,
                           second_stage=two_stage and stage == 1, quiet=True)


def differences(target, conf):
    """Attributes that both confs have, with different values"""
    result = {}
    for key, value in target.__dict__.items():
        if key in ignore_attrs or key not in conf.__dict__:
            continue
        if canonical(value) != canonical(conf.__dict__[key]):
            result[key] = (plain(value), plain(conf.__dict__[key]))
    return result


def needed_params(defs, out_dir, name, alg, stage, split):
    """-conf_params that make the APT conf match the sleap one, and the differences left after applying them"""
    target = sleap_target(defs, name, algs[alg][stage], split)[0]
    conf = generated_conf(out_dir, name, alg, stage, split)
    # the first stage of a head-tail tracker switches to 2 points when training starts
    is_ht_first = alg.startswith('2stageHT') and stage == 0
    if is_ht_first:
        # APT doesn't read multi_only_ht from the conf json
        params_forced = {'multi_only_ht': True}
        conf = generated_conf(out_dir, name, alg, stage, split, ['multi_only_ht', 'True'])
        for key in ['n_classes', 'flipLandmarkMatches', 'op_affinity_graph']:
            target.__dict__.pop(key, None)
    if len(algs[alg]) == 2:
        # the skeleton isn't used by the two stage networks
        target.__dict__.pop('op_affinity_graph', None)
        if stage == 1:
            # single animal networks set this to 1 themselves
            target.__dict__.pop('max_n_animals', None)
            target.__dict__.pop('min_n_animals', None)
    params = dict(params_forced) if is_ht_first else {}
    for key, (wanted, _) in differences(target, conf).items():
        params[key] = wanted
    # network choices that the sleap script leaves at their defaults don't need to be set
    args = []
    for key, value in params.items():
        args += [key, repr(value)]
    final = generated_conf(out_dir, name, alg, stage, split, args)
    remaining = differences(target, final)
    extra = {key: plain(value) for key, value in final.__dict__.items()
             if key not in target.__dict__ and key not in ignore_attrs}
    return params, remaining, extra


def compare_confs(defs, out_dir, names, sel_algs):
    summary = {}
    extras = {}
    for name in names:
        for split in splits:
            for alg in sel_algs:
                for stage in range(len(algs[alg])):
                    params, remaining, extra = needed_params(defs, out_dir, name, alg, stage, split)
                    for key, value in extra.items():
                        extras.setdefault(key, (f'{alg} stage {stage}', value))
                    summary[f'{name}|{split}|{alg}|{stage}'] = params
                    if remaining:
                        print(f'{name} {split} {alg} stage {stage}: STILL DIFFERENT {remaining}')
    with open(f'{out_dir}/conf_params.json', 'w') as fid:
        json.dump(summary, fid, indent=1)
    by_param = {}
    for case, params in summary.items():
        for key, value in params.items():
            by_param.setdefault(key, []).append((case, value))
    print(f'\n{len(summary)} cases. Parameters needed through -conf_params, and in how many cases:')
    for key, cases in sorted(by_param.items(), key=lambda kv: -len(kv[1])):
        example_case, example_value = cases[0]
        print(f'  {key:28s} {len(cases):4d}  e.g. {example_case} -> {str(example_value)[:60]}')
    print(f'\nSettings only in the APT confs ({len(extras)}):')
    for key, (case, value) in sorted(extras.items()):
        print(f'  {key:34s} {str(value)[:40]:40s} {case}')


# ---------------- database comparison

def load_by_source(coco_file, source_of_image):
    """annotations and image file of every image of a coco file, keyed by source_of_image(image)"""
    coco = pt.json_load(coco_file)
    annotations = {}
    for ann in coco['annotations']:
        if ann.get('iscrowd', 0):
            continue
        annotations.setdefault(ann['image_id'], []).append(ann)
    return coco, {source_of_image(im): (im['file_name'], annotations.get(im['id'], [])) for im in coco['images']}


def compare_db(defs, name, alg, stage, split, target, apt_dir):
    """Compares the training (and validation) coco files that APT made with the sleap ones"""
    pairs = [('train_TF', target.trainfilename)]
    if split == 'trn':
        pairs.append(('val_TF', target.valfilename))
    source_files = coco_files(defs, name, split)
    for (apt_name, sleap_name), (source_file, _) in zip(pairs, source_files):
        apt_file = f'{apt_dir}/{apt_name}.json'
        if not os.path.exists(apt_file):
            apt_file = f'{apt_dir}/{apt_name.replace("_TF", "_db")}.json'
        new = pt.json_load(apt_file)
        old = pt.json_load(f"{defs['bdir']}/{name}/{sleap_name}.json")
        if len(algs[alg]) == 2:
            # match the animals of the two files by their index in the full frame file
            source = pt.json_load(source_file)['annotations']
            in_new = list(range(len(source)))
            in_old = list(range(len(source)))
            if alg.startswith('2stageHT'):
                # APT leaves out animals with no labeled head and tail (stage 1), or without both (stage 2)
                # stage 2 falls back to the labeled points when head or tail is missing (as sleap does)
                if stage == 0:
                    in_new = [i for i in in_new if any(source[i]['keypoints'][3 * p + 2] > 0 for p in target.ht_pts)]
                else:
                    in_new = [i for i in in_new if any(v > 0 for v in source[i]['keypoints'][2::3])]
            if stage == 1:
                # the sleap second stage files leave out animals whose box has no area
                # the zero area boxes are those of the bbox first stage file, for the head-tail files too
                boxes = pt.json_load(source_file.replace('_TF.json', '_stage1_TF.json'))['annotations']
                in_old = [i for i in in_old if boxes[i]['area'] >= 0.1]
                if len(old['annotations']) == len(source):
                    in_old = list(range(len(source)))
            assert len(new['annotations']) == len(in_new) and len(old['annotations']) == len(in_old)
            common = sorted(set(in_new) & set(in_old))
            if len(common) < len(source):
                print(f'  {sleap_name}: of {len(source)} animals, APT has {len(in_new)} and sleap has {len(in_old)}; '
                      f'comparing the {len(common)} in both')
            new['annotations'] = [new['annotations'][in_new.index(i)] for i in common]
            old['annotations'] = [old['annotations'][in_old.index(i)] for i in common]
        print(f'  {apt_name} vs {sleap_name}: annotations {len(new["annotations"])}/{len(old["annotations"])}, '
              f'keypoint names same: {new["categories"][0]["keypoints"] == old["categories"][0]["keypoints"]}')
        if len(new['annotations']) != len(old['annotations']):
            continue
        # both are written in the order of the source file
        count = len(new['annotations'])
        new_kpts = np.array([a['keypoints'] for a in new['annotations']], dtype=float).reshape([count, -1, 3])
        old_kpts = np.array([a['keypoints'] for a in old['annotations']], dtype=float).reshape([count, -1, 3])
        if new_kpts.shape != old_kpts.shape:
            print(f'    keypoint arrays differ in shape {new_kpts.shape} {old_kpts.shape}')
            continue
        is_visibility_same = (new_kpts[..., 2] > 0) == (old_kpts[..., 2] > 0)
        both = (new_kpts[..., 2] > 0) & (old_kpts[..., 2] > 0)
        offset = new_kpts[..., :2] - old_kpts[..., :2]
        distance = np.linalg.norm(offset, axis=-1)
        box_difference = np.abs(np.array([a['bbox'] for a in new['annotations']], dtype=float)
                                - np.array([a['bbox'] for a in old['annotations']], dtype=float)).max()
        print(f'    labeled/unlabeled mismatches {np.count_nonzero(~is_visibility_same)}; median keypoint offset (x, y) '
              f'{np.median(offset[both], axis=0).round(3)}; max keypoint distance {distance[both].max():.4f} px; '
              f'max bbox difference {box_difference:.4f} px')
        new_files = {im['id']: im['file_name'] for im in new['images']}
        old_files = {im['id']: im['file_name'] for im in old['images']}
        image_differences = []
        for ndx in np.unique(np.linspace(0, count - 1, 20).astype(int)):
            new_im = cv2.imread(new_files[new['annotations'][ndx]['image_id']])
            old_im = cv2.imread(old_files[old['annotations'][ndx]['image_id']])
            is_same_shape = new_im.shape == old_im.shape
            image_differences.append(np.abs(new_im.astype(float) - old_im.astype(float)).mean() if is_same_shape else np.inf)
        print(f'    mean abs pixel difference over {len(image_differences)} images: max {max(image_differences):.3f}')


def check_dbs(defs, out_dir, names, sel_algs, sel_splits):
    all_params = pt.json_load(f'{out_dir}/conf_params.json')
    for name in names:
        for split in sel_splits:
            for alg in sel_algs:
                for stage in range(len(algs[alg])):
                    params = all_params[f'{name}|{split}|{alg}|{stage}']
                    pack_dir = f'{out_dir}/sleap_{name}/trn_packdir_{split}/{conf_dir_of(alg)}'
                    train_name = f'{alg}_nocrop_nomask_{split}'
                    # APT_interface.py run as a program insists on a GPU, which making a database doesn't need
                    run_main = 'import sys, APT_interface; APT_interface.main(sys.argv[1:])'
                    cmd = [sys.executable, '-c', run_main, f'{pack_dir}/conf_nocrop.json',
                           '-name', train_name, '-json_trn_file', f'{pack_dir}/loc.json']
                    if params:
                        cmd += ['-conf_params']
                        for key, value in params.items():
                            cmd += [key, repr(value)]
                    cmd += ['-cache', f'{out_dir}/cache']
                    if len(algs[alg]) == 2:
                        cmd += ['-stage', ['first', 'second'][stage]]
                        train_name = f'{alg}_nocrop_nomask_{["first", "second"][stage]}_{split}'
                        cmd[cmd.index('-name') + 1] = train_name
                    cmd += ['-type', net_type_of(alg, stage), 'train', '-use_cache', '-only_aug']
                    log_file = f'{out_dir}/{name}_{train_name}.log'
                    with open(log_file, 'w') as fid:
                        status = subprocess.call(cmd, stdout=fid, stderr=subprocess.STDOUT, cwd=deepnet_dir)
                    apt_dir = f'{out_dir}/cache/sleap_{name}/{net_type_of(alg, stage)}/view_0/{train_name}'
                    # main logs errors without a failing exit status
                    is_failed = status != 0 or 'APT_interface errored' in open(log_file).read()
                    print(f'{name} {train_name}: APT_interface {"FAILED" if is_failed else "finished"}')
                    if is_failed:
                        print(f'  see {log_file}')
                        continue
                    target = sleap_target(defs, name, algs[alg][stage], split)[0]
                    compare_db(defs, name, alg, stage, split, target, apt_dir)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=['make', 'conf', 'db'])
    parser.add_argument('--out', required=True)
    parser.add_argument('--names', nargs='*')
    parser.add_argument('--algs', nargs='*')
    parser.add_argument('--splits', nargs='*', default=splits)
    args = parser.parse_args()
    sleap_defs = load_sleap_defs()
    sel_names = args.names or sleap_defs['names']
    sel_algs = args.algs or list(algs)
    if args.action == 'make':
        make_packs(sleap_defs, args.out, sel_names)
    elif args.action == 'conf':
        compare_confs(sleap_defs, args.out, sel_names, sel_algs)
    else:
        check_dbs(sleap_defs, args.out, sel_names, sel_algs, args.splits)
