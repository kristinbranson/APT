from pycocotools.coco import COCO
import numpy as np
import skimage.io as io
import matplotlib.pyplot as plt
import pylab
import matplotlib
matplotlib.use('TkAgg')
pylab.rcParams['figure.figsize'] = (8.0, 10.0)
dataDir='/groups/branson/bransonlab/mayank/coco'
dataType='val2017'
annFile='{}/annotations/instances_{}.json'.format(dataDir,dataType)

coco=COCO(annFile)

##
cats = coco.loadCats(coco.getCatIds())
nms=[cat['name'] for cat in cats]
print('COCO categories: \n{}\n'.format(' '.join(nms)))

nms = set([cat['supercategory'] for cat in cats])
print('COCO supercategories: \n{}'.format(' '.join(nms)))

##
catIds = coco.getCatIds(catNms=['person','dog','skateboard'])
imgIds = coco.getImgIds(catIds=catIds )
imgIds = coco.getImgIds(imgIds = [324158])
img = coco.loadImgs(imgIds[np.random.randint(0,len(imgIds))])[0]
##

I = io.imread(img['coco_url'])
plt.axis('off')
plt.imshow(I)
plt.show()
##

annFile = '{}/annotations/person_keypoints_{}.json'.format(dataDir,dataType)
coco_kps=COCO(annFile)

##
plt.imshow(I); plt.axis('off')
ax = plt.gca()
annIds = coco_kps.getAnnIds(imgIds=img['id'], catIds=catIds, iscrowd=None)
anns = coco_kps.loadAnns(annIds)
coco_kps.showAnns(anns)

## create pytorch dataloader
import poseConfig
import os
import APT_interface as apt
import multiResData
import torch
import torch.utils.data as data

cache_dir = '/nrs/branson/mayank/apt_cache'
conf = poseConfig.config()
net_type = 'multi_mdn_joint_torch'
view = 0
exp_name = 'apt'
conf.cachedir = os.path.join(cache_dir,'coco_2017',net_type,'view_0',exp_name)
os.makedirs(conf.cachedir,exist_ok=True)
tf_file = os.path.join(conf.cachedir,conf.trainfilename + '.tfrecords')

conf.n_classes = 17
envs = multiResData.create_envs(conf,False)
out_fns = [lambda data: envs[0].write(apt.tf_serialize(data)),
           lambda data: envs[1].write(apt.tf_serialize(data))]

dataDir='/groups/branson/bransonlab/mayank/coco'
dataType='val2017'

# annFile='{}/annotations/instances_{}.json'.format(dataDir,dataType)
# coco=COCO(annFile)

class CocoDataset(data.dataset):
    def __init__(self,dataDir,dataType,nmax,im_sz):
        annFile = '{}/annotations/person_keypoints_{}.json'.format(dataDir,dataType)
        coco_kps=COCO(annFile)

        sks = np.array(coco_kps.loadCats(1)[0]['skeleton']) - 1

        catIds = coco_kps.getCatIds(catNms=['person'])
        imgIds = coco_kps.getImgIds(catIds=catIds )
        self.sks = sks
        self.imgImds  = imgIds
        self.coco_kps = coco_kps
        self.npts = 17
        self.nmax = nmax
        self.im_sz = im_sz

    def __getitem__(self, item):

        coco_kps = self.coco_kps
        img = coco_kps.loadImgs(imgIds[item])[0]
        I = io.imread(os.path.join(dataDir,dataType,img['file_name']))

        annIds = coco_kps.getAnnIds(imgIds=img['id'], catIds=catIds, iscrowd=None)
        anns = coco_kps.loadAnns(annIds)

        locs = np.ones([self.nmax,self.npts,2])
        occ = np.ones([self.nmax,self.npts])
        for idx,ann in enumerate(anns):
            kp = np.array(ann['keypoints'])
            x = kp[0::3]
            y = kp[1::3]
            v = kp[2::3]
            x[v==0] = np.nan
            y[v==0] = np.nan
            locs[idx,:,0] = x
            locs[idx,:,1] = y
            cur_occ = np.zeros_like(x)
            cur_occ[v>0] = 1
            occ[idx,:] = cur_occ

        return I, locs, occ



##
# Install detectron using precompiled linux package.
import os
os.environ['DETECTRON2_DATASETS'] = '/groups/branson/bransonlab/mayank'
from detectron2 import data
from detectron2.config import get_cfg
import torch

tdset = 'keypoints_coco_2017_train'
cfg = get_cfg()
cfg.DATASETS.TRAIN = (tdset,)
cfg.MODEL.KEYPOINT_ON = True
tr_info = data.DatasetCatalog.get(tdset)
tdata = data.build_detection_train_loader(cfg)

imsz = [640,640]



has_person  = [any([b['category_id']==1 for b in a['annotations']]) for a in  tr_info]
rep_freq = torch.tensor([1. if hh else 0. for hh in has_person])
dataset = data.DatasetFromList(tr_info)
sampler = data.samplers.RepeatFactorTrainingSampler(rep_freq)
rr = data.build_batch_data_loader(dataset,sampler,8)

##

def mym(x):
    return len(x)

##
from pycocotools.coco import COCO
import numpy as np
import skimage.io as io
import matplotlib.pyplot as plt
import pylab
import matplotlib
import os
matplotlib.use('TkAgg')
pylab.rcParams['figure.figsize'] = (8.0, 10.0)
dataDir='/groups/branson/bransonlab/mayank/code/CenterNet/data/roian'
dataType='train'
annFile = '/groups/branson/bransonlab/mayank/code/CenterNet/data/roian/train_annotations.json'
coco=COCO(annFile)

idir = os.path.join(dataDir,dataType)
##

img = coco.loadImgs(np.random.randint(1000))[0]
ifile = os.path.join(idir,img['file_name'])
ii = io.imread(ifile)
plt.cla()
plt.imshow(ii)

annIds = coco.getAnnIds(imgIds=img['id'])
anns = coco.loadAnns(annIds)

npts = anns[0]['num_keypoints']
nmax = len(anns)
locs = np.ones([nmax, npts, 2])
occ = np.ones([nmax, npts])
for idx, ann in enumerate(anns):
    kp = np.array(ann['keypoints'])
    x = kp[0::3]
    y = kp[1::3]
    v = kp[2::3]
    x[v == 0] = np.nan
    y[v == 0] = np.nan
    locs[idx, :, 0] = x
    locs[idx, :, 1] = y
    cur_occ = np.zeros_like(x)
    cur_occ[v > 0] = 1
    occ[idx, :] = cur_occ

plt.scatter(locs[:,:,0],locs[:,:,1],color=np.array([0,0,1]),marker='.')
