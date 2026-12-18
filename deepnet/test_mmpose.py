# Copyright (c) OpenMMLab. All rights reserved.
import argparse
import os
import os.path as osp
import warnings

import mmcv
import torch
from mmcv import Config, DictAction
from mmcv.cnn import fuse_conv_bn
from mmcv.parallel import MMDataParallel, MMDistributedDataParallel
from mmcv.runner import get_dist_info, init_dist, load_checkpoint

from mmpose.apis import multi_gpu_test, single_gpu_test
from mmpose.datasets import build_dataloader, build_dataset
from mmpose.models import build_posenet
from mmpose.utils import setup_multi_processes

try:
    from mmcv.runner import wrap_fp16_model
except ImportError:
    warnings.warn('auto_fp16 from mmpose will be deprecated from v0.15.0'
                  'Please install mmcv>=1.1.4')
    from mmpose.core import wrap_fp16_model



def merge_configs(cfg1, cfg2):
    # Merge cfg2 into cfg1
    # Overwrite cfg1 if repeated, ignore if value is None.
    cfg1 = {} if cfg1 is None else cfg1.copy()
    cfg2 = {} if cfg2 is None else cfg2
    for k, v in cfg2.items():
        if v:
            cfg1[k] = v
    return cfg1


cfg_file = '/schtuff/pinned-ampere-env/lib/python3.10/site-packages/mmpose/.mim/configs/body/2d_kpt_sview_rgb_img/dekr/crowdpose/hrnet_w32_crowdpose_512x512.py'
model_file = '/groups/branson/home/kabram/.cache/torch/hub/checkpoints/kpt_rescore_crowdpose-300c7efe.pth'
db_file = '/groups/branson/bransonlab/mayank/data/crowdpose/val/val_TF.json'

cfg = Config.fromfile(cfg_file)
cfg.data.test.ann_file = db_file
cfg.data.test.img_prefix = ''


# set multi-process settings
setup_multi_processes(cfg)

# set cudnn_benchmark
if cfg.get('cudnn_benchmark', False):
    torch.backends.cudnn.benchmark = True
cfg.model.pretrained = None
cfg.data.test.test_mode = True

# work_dir is determined in this priority: CLI > segment in file > filename

    # update configs according to CLI args if args.work_dir is not None
cfg.work_dir = '/groups/branson/home/kabram/del'

mmcv.mkdir_or_exist(osp.abspath(cfg.work_dir))

# init distributed env first, since logger depends on the dist info.
distributed = False

# build the dataloader
dataset = build_dataset(cfg.data.test, dict(test_mode=True))
# step 1: give default values and override (if exist) from cfg.data
loader_cfg = {
    **dict(seed=cfg.get('seed'), drop_last=False, dist=distributed),
    **({} if torch.__version__ != 'parrots' else dict(
           prefetch_num=2,
           pin_memory=False,
       )),
    **dict((k, cfg.data[k]) for k in [
               'seed',
               'prefetch_num',
               'pin_memory',
               'persistent_workers',
           ] if k in cfg.data)
}
# step2: cfg.data.test_dataloader has higher priority
test_loader_cfg = {
    **loader_cfg,
    **dict(shuffle=False, drop_last=False),
    **dict(workers_per_gpu=cfg.data.get('workers_per_gpu', 1)),
    **dict(samples_per_gpu=cfg.data.get('samples_per_gpu', 1)),
    **cfg.data.get('test_dataloader', {})
}
data_loader = build_dataloader(dataset, **test_loader_cfg)

# build the model and load checkpoint
model = build_posenet(cfg.model)
fp16_cfg = cfg.get('fp16', None)
if fp16_cfg is not None:
    wrap_fp16_model(model)
load_checkpoint(model, model_file, map_location='cpu')

model = MMDataParallel(model, device_ids=[0])
outputs = single_gpu_test(model, data_loader)

rank, _ = get_dist_info()
eval_config = cfg.get('evaluation', {})
eval_config = merge_configs(eval_config, dict(metric=None))

# if args.out:
#     print(f'\nwriting results to {args.out}')
#     mmcv.dump(outputs, args.out)

results = dataset.evaluate(outputs, cfg.work_dir, **eval_config)
for k, v in sorted(results.items()):
    print(f'{k}: {v}')

