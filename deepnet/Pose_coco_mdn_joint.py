import os
coco_dir = '/groups/branson/bransonlab/mayank'
os.environ['DETECTRON2_DATASETS'] = coco_dir
from Pose_multi_mdn_joint_torch import Pose_multi_mdn_joint_torch, mdn_joint
import detectron2
import poseConfig

from detectron2 import data
from detectron2.config import get_cfg
from detectron2.structures import  ImageList
import torch
import PoseTools as pt
import numpy as np

def detectron2_2_apt(input,conf,distort):
    images = [x['image'] for x in input]
    images = ImageList.from_tensors(images)
    images = images.tensor.cpu().numpy().astype('float')
    images = np.transpose(images, [0, 2, 3, 1])

    locs = np.ones([len(input),conf.max_n_animals, conf.n_classes, 2]) * np.nan
    occ = np.ones([len(input), conf.max_n_animals,  conf.n_classes])
    fnames = []
    for ndx, x in enumerate(input):
        if 'instances' not in x.keys():
            continue
        curl = x['instances'].get('gt_keypoints').tensor.cpu().numpy()
        cur_occ = curl[:, :, 2]
        curl = curl[:, :, :2]
        curl[cur_occ < 2, :] = np.nan
        locs[ndx, :curl.shape[0], ...] = curl
        occ[ndx, :curl.shape[0], ...] = cur_occ < 2
        fnames.append(x['file_name'])

    images, locs = pt.preprocess_ims(images, locs, conf, distort, conf.rescale)
    images = images/255.
    images = np.transpose(images,[0,3,1,2])

    images = torch.tensor(images)
    locs = torch.tensor(locs)
    occ = torch.tensor(occ)
    return {'images':images,'locs':locs, 'occ':occ, 'fnames':fnames}

class Pose_coco_mdn_joint(Pose_multi_mdn_joint_torch):

    def __init__(self,outdir,name='deepnet',rescale=1):
        conf = poseConfig.config()
        conf.cachedir = outdir
        conf.imsz = (800,800)
        conf.max_n_animals = 25
        conf.n_classes = 17
        conf.rescale = 1
        conf.is_multi = True
        conf.perturb_color = True
        conf.expname = 'coco'
        self.rescale = rescale


        super(Pose_coco_mdn_joint,self).__init__(conf,name=name)


    def create_data_gen(self, **kwargs):
        tdset = 'keypoints_coco_2017_train'
        cfg = get_cfg()
        cfg.DATASETS.TRAIN = (tdset,)
        cfg.MODEL.KEYPOINT_ON = True
        cfg.SOLVER.IMS_PER_BATCH = 4
        rescale = self.rescale
        cfg.INPUT.MIN_SIZE_TRAIN = (int(cfg.INPUT.MIN_SIZE_TRAIN[0]/rescale),)
        cfg.INPUT.MAX_SIZE_TRAIN = int(cfg.INPUT.MAX_SIZE_TRAIN/rescale)
        cfg.INPUT.MIN_SIZE_TEST = int(cfg.INPUT.MIN_SIZE_TEST/rescale)
        cfg.INPUT.MAX_SIZE_TEST = int(cfg.INPUT.MAX_SIZE_TEST/rescale)
        cfg.DATALOADER.NUM_WORKERS = 4*torch.cuda.device_count()
        cfg.MODEL.ROI_KEYPOINT_HEAD.MIN_KEYPOINTS_PER_IMAGE = 5
        tdata = data.build_detection_train_loader(cfg)
        mtrain = lambda x: detectron2_2_apt(x,self.conf,True)
        tdata = map(mtrain,tdata)

        tdset = 'keypoints_coco_2017_val'
        cfg.DATASETS.TRAIN = (tdset,)
        cfg.MODEL.KEYPOINT_ON = True
        valdata = data.build_detection_train_loader(cfg)
        mval = lambda x: detectron2_2_apt(x,self.conf,False)
        valdata = map(mval,valdata)

        return  tdata,valdata

