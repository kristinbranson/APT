from Pose_mmpose import Pose_mmpose
import poseConfig
from mmcv import Config
import os
import matplotlib
import torch
matplotlib.use('TkAgg')
conf = poseConfig.config()
conf.expname = 'coco'
conf.dl_steps = 1600000
conf.save_step = 100000
name = 'test_mmpose'
ss = Pose_mmpose(conf,name,False)

coco_config = os.path.join('mmpose', 'configs/bottom_up/hrnet/coco/hrnet_w32_coco_512x512.py')
cfg = Config.fromfile(coco_config)
ss.cfg = cfg
ss.cfg.gpus = 1
ss.cfg.gpu_ids = range(1)
ss.cfg.seed = None
ss.cfg.work_dir = '/nrs/branson/mayank/apt_cache_2/mmpose/epoch_test_apt'
default_samples = ss.cfg.data.samples_per_gpu
# ss.cfg.data.samples_per_gpu = 12
ss.cfg.data.train.ann_file = '/groups/branson/bransonlab/mayank/coco/annotations/person_keypoints_train2017.json'
ss.cfg.data.train.img_prefix = '/groups/branson/bransonlab/mayank/coco/train2017'

ss.cfg.data.val.ann_file = '/groups/branson/bransonlab/mayank/coco/annotations/person_keypoints_val2017.json'
ss.cfg.data.val.img_prefix = '/groups/branson/bransonlab/mayank/coco/val2017'

ss.cfg.model.pretrained = 'mmpose/models/pytorch/imagenet/hrnet_w32-36af842e.pth'

ss.cfg.evaluation.interval = 1
ss.cfg.optimizer.lr = ss.cfg.optimizer.lr*len(ss.cfg.gpu_ids)*ss.cfg.data.samples_per_gpu/8/default_samples

ss.train_wrapper(False)

##
