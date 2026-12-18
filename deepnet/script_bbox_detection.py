## Classify 2 stage
## bbox tracking
from reuse import *
reload(apt)
lbl_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl'
conf_top = apt.create_conf(lbl_file,0,'roian_bbox','/nrs/branson/mayank/apt_cache_2','detect_mmdetect')
conf_top.mmdetect_net = 'frcnn'
conf_top.rescale = 2.56
conf_top.max_n_animals = 2
conf_top.is_multi = True
conf_top.db_format = 'coco'
conf_top.img_dim = 3

conf_single = apt.create_conf(lbl_file,0,'roian_bbox','/nrs/branson/mayank/apt_cache_2','mdn_joint_fpn')
conf_single.trx_align_theta=False
conf_single.use_bbox_trx=True
conf_single.imsz = (352,352)
conf_single.max_n_animals = 2

db_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json'
preds = apt.classify_db_2stage(['detect_mmdetect','mdn_joint_fpn'],[conf_top,conf_single],db_file)

ll = preds[1]
ll[ll<-100] = np.nan
dd = np.linalg.norm(preds[0][1][:,:,None]-ll[:,None],axis=-1);
dd.shape
ddm = find_dist_match(dd)

H = pt.json_load(db_file)

# Allens results
A = pt.json_load('/groups/branson/home/leea30/det/nor010/val.json.mdl20210416T022130.predval_nopp.pred.json')

hh = np.ones([len(A['boxes']), 3, 2, 2]) * np.nan
for ndx in range(len(A['boxes'])):
    nt = len(A['boxes'][ndx])
    hh[ndx, :nt] = np.array(A['boxes'][ndx]).reshape([-1, 2, 2])

ss = np.linalg.norm(hh[:, None, :2, ...] - preds[0][0][:, :, None], axis=-1)
ss = find_dist_match(ss)

# Distance between ctr of bbox prediction and label
hhb = np.array([ji['bbox'] for ji in H['annotations']]).reshape([-1,2,2,2])
hhb[:,:,1,:] += hhb[:,:,0,:]
ddk = np.linalg.norm(hhb[:,None].mean(-2)-preds[0][0][:,:,None].mean(-2),axis=-1)
ddk = ddk.min(axis=-1)
##
errs= np.where(ddm>25)[0]
# errs = np.where(ss>30)[0]
errs = np.where(ddk>20)[0]
sel = np.random.choice(errs)
im = cv2.imread(H['images'][sel]['file_name'],cv2.IMREAD_UNCHANGED)

plt.figure(41)
plt.cla()
imshow(im,'gray')
msctr(ll[sel],marker='+')
msctr(preds[0][1][sel])
mdskl(preds[0][0][sel],[[0,1]])
bl = np.array(A['boxes'][sel]).reshape([-1,2,2])
# mdskl(bl,[[0,1]],cc=[0,1,0])
mdskl(hhb[sel],[[0,1]],cc=[0,1,0])
ax = plt.gca()
ax.set_xlim([preds[0][0][sel][...,0].min(),preds[0][0][sel][...,0].max()])
ax.set_ylim([preds[0][0][sel][...,1].min(),preds[0][0][sel][...,1].max()])
plt.show()

## coco overlap
from reuse import *
import sys
sys.path.append('mmdetection')
from mmdet.core.bbox import bbox_overlaps
import torch
C =pt.json_load('/groups/branson/bransonlab/mayank/coco/annotations/instances_val2017.json')
bbs = [[] for i in range(len(C['images']))]
iid = [cc['id'] for cc in C['images']]

for an in C['annotations']:
    ix = iid.index(an['image_id'])
    bbs[ix].append(an['bbox'])

bbs = [np.array(bb) for bb in bbs]
ovc = []
for bb in bbs:
    if bb.size>0:
        bb[:,2] += bb[:,0]
        bb[:,3] += bb[:,1]
        cur_ov = bbox_overlaps(torch.tensor(bb),torch.tensor(bb)).cpu().numpy()
        cur_ov[np.diag_indices(cur_ov.shape[0])]=0.
        gg = cur_ov.max(axis=0)
        ovc.extend(gg.tolist())

w1 = np.ones(np.array(ovc).shape)/len(ovc)
w2 = np.ones(np.array(ov).shape)/len(ov)
plt.hist([ovc,ov],np.arange(0,1.01,0.05),weights=[w1,w2])
## Change bbox size based on overlap

from reuse import *
in_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/loc_neg_tight.json'
# in_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json'
##
H = pt.json_load(in_file)
k = [hh['keypoints'] for hh in H['annotations'] if hh['category_id']==1]
k = np.array(k).reshape([-1,2,4,3])[...,:2]
b = [hh['bbox'] for hh in H['annotations'] if hh['category_id']==1]
b = np.array(b).reshape([-1,2,2,2])
b[:,:,1] += b[:,:,0]
b = b.reshape([-1,2,4])
from mmdet.core.bbox import bbox_overlaps
import torch
ov = bbox_overlaps(torch.tensor(b[:,0,:]),torch.tensor(b[:,1,:]),is_aligned=True).cpu().numpy()

min_aspect = 0.3
sz = 0
bn = np.zeros([k.shape[0],2,4])
bn[:,:,:2] = np.min(k,axis=-2)
bn[...,2:] = np.max(k,axis=-2)
bn = np.reshape(bn,[-1,4])
for bb in bn:
    dy = bb[3]-bb[1]
    dym = (bb[3]+bb[1])/2
    dx = bb[2] - bb[0]
    dxm = (bb[2]+bb[0])/2
    if dy/dx < min_aspect:
        dy = dx*min_aspect
        bb[3] = dym + dy/2
        bb[1] = dym - dy/2
    elif dx/dy < min_aspect:
        dx = dy*min_aspect
        bb[2] = dxm + dx/2
        bb[0] = dxm - dx/2

# plt.hist((bn[...,1]-bn[...,3])/(bn[...,0]-bn[...,2]))
bn = np.reshape(bn,[-1,2,4])

ovn = bbox_overlaps(torch.tensor(bn[:,0,:]),torch.tensor(bn[:,1,:]),is_aligned=True).cpu().numpy()

## show the top overlaps
miss = np.where(ovn>np.percentile(ovn,98))[0]

sel = np.random.choice(miss)

im = cv2.imread(H['images'][sel]['file_name'],cv2.IMREAD_UNCHANGED)

plt.figure(48)
plt.cla()
bk = np.reshape(b,[-1,2,2,2])
bkn = np.reshape(bn,[-1,2,2,2])
imshow(im,'gray')
msctr(bk[sel],marker='+')
msctr(bkn[sel])
plt.show()
plt.title(f'+ Overlap:{ov[sel]:.2f}, . overlap: {ovn[sel]:.2f}')

## Plot the heavy overlap example

sel = 826
im = cv2.imread(H['images'][sel]['file_name'],cv2.IMREAD_UNCHANGED)

plt.figure(48)
plt.cla()
imshow(im,'gray')
draw_bbox(b[sel][:1],color='r')
draw_bbox(b[sel][1:],color='g')
plt.show()
mm = b[sel].reshape([-1,2,2]).mean(axis=1)
plt.scatter(mm[0,0],mm[0,1],marker='+',color='r')
plt.scatter(mm[1,0],mm[1,1],marker='+',color='g')

## Update the labels

bout = bn.copy().reshape([-1,2,2,2])
bout[:,:,1]-=bout[:,:,0]
bout = bout.reshape([-1,4])
for ndx in range(len(H['annotations'])):
    if H['annotations'][ndx]['category_id'] ==2:
        continue
    H['annotations'][ndx]['bbox'] = bout[ndx].flatten().tolist()

import json
out_file = in_file.replace('.json','_tight.json')
with open(out_file,'w') as f:
    json.dump(H,f)

## Analyse results.
cmd = 'PYTHONPATH=. python tools/test.py configs/APT/roian.py ~/nrs/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox/latest.pth --out apt_roian_out.pkl --cfg-options model.test_cfg.rpn.nms.iou_threshold=0.8 model.test_cfg.rcnn.nms.iou_threshold=0.85 model.test_cfg.rcnn.score_thr=0.5'

# valfile = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json'
# pred_file = 'mmdetection/apt_roian_out.pkl'
valfile = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/detr_no_negs/val_TF.json'
pred_file = 'mmdetection/apt_detr_autoaug_20k_mask_no_rand_neg.pkl'#apt_detr_mask_20k.pkl'#apt_detr_autoaug_20k_nomask.pkl' #apt_frcnn_finetune_20k_nomask.pkl' #
max_n = 2
# Alice
valfile = '/groups/branson/home/kabram//nrs/apt_cache_2/alice_ma/detect_mmdetect/view_0/alice_split_bbox_mmdetect_multi/val_TF.json'
pred_file = 'mmdetection/alice_detr_autoaug_20k_no_rand_neg.pkl'
pred_file = 'mmdetection/alice_frcnn_800sz.pkl'
max_n = 10
from reuse import *
H = pt.json_load(valfile)
J = pt.pickle_load(pred_file)

min = [hh['bbox'] for hh in H['annotations'] if hh['area']>2]
iid = [hh['image_id'] for hh in H['annotations'] if hh['area']>2]
m = np.ones([max(iid)+1,max_n,2,2])*np.nan
dd = np.zeros([max(iid)+1,]).astype('uint')
for mx,ii in zip(min,iid):
    m[ii,dd[ii]] = np.array(mx).reshape([2,2])
    dd[ii] +=1
m[:,:,1] += m[:,:,0]

maxp = max([len(jj[0]) for jj in J])
jj = np.ones([len(J),maxp,2,2])*np.nan
sc = np.zeros([len(J),maxp])
for ndx in range(len(J)):
    for ix in range(len(J[ndx][0])):
        jj[ndx,ix,:,:] =J[ndx][0][ix][:4].reshape([2,2])
        sc[ndx,ix] = J[ndx][0][ix,4]

dd = np.abs(m[:,None,...]-jj[:,:,None,...]).sum(-1).sum(-1)
mind = np.nanmin(dd,axis=1)

##
tr = np.nanpercentile(mind.flat,99)
miss = np.where(mind>tr)[0]
sel = np.random.choice(miss)

im = cv2.imread(H['images'][sel]['file_name'],cv2.IMREAD_UNCHANGED)

plt.figure(43)
plt.cla()
imshow(im,'gray')
mdskl(jj[sel][sc[sel]>0.5],((0,1),),cc='b')
mdskl(m[sel],((0,1),),cc='r')
plt.title(f'{sel}')
plt.show()


## Show results on image
import movies
from Pose_detect_mmdetect2x import Pose_detect_mmdetect
from reuse import *
mov = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/200918_m170234vocpb_m170234_odor_m170232_f0180322.mjpg'
fr_num = 65432
lbl_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl'
name = 'roian_bbox'
conf = apt.create_conf(lbl_file,0,name,cache_dir='/groups/branson/home/kabram/nrs/apt_cache_2',net_type='detect_mmdetect')
conf.max_n_animals = 10
conf.mmdetect_net = 'frcnn'
conf.is_multi = True
conf.rescale = 2.56
M = movies.Movie(mov)
fr = M.get_frame(fr_num)[0]

self = Pose_detect_mmdetect(conf,'deepnet')
self.cfg.model.test_cfg.rcnn.score_thr = 0.01
pfn = self.get_pred_fn()[0]
conf.batch_size = 1
pfn(fr[None,...,None],show=True)

## Command for single animal tracking
cmd = ' APT_interface.py /nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl -conf_params trx_align_theta False use_bbox_trx True imsz \(352,352\) max_n_animals 10 -json_trn_file /nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split.json -type mdn_joint_fpn -name roian_bbox -cache /nrs/branson/mayank/apt_cache_2 track -mov /groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/200918_m170234vocpb_m170234_odor_m170232_f0180322.mjpg -start_frame 65350 -end_frame 65600 -trx /groups/branson/home/kabram/temp/re_80322_bbox_raw.trk -out /groups/branson/home/kabram/temp/re_80322_bbox_raw_pose.trk'
from reuse import *
reload(apt);cmd = cmd.replace('\\','');apt.main(cmd.split()[1:])

## Command for bbox tracking
from reuse import *
cmd = 'APT_interface.py /nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl -conf_params n_classes 2 is_multi True rescale 2.56 max_n_animals 10 mmdetect_net \"frcnn\" -json_trn_file /nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split.json -type detect_mmdetect -no_except -name roian_bbox -cache /nrs/branson/mayank/apt_cache_2 track -mov /groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/200918_m170234vocpb_m170234_odor_m170232_f0180322.mjpg -start_frame 65350 -end_frame 65600 -out /groups/branson/home/kabram/temp/re_80322_bbox.trk'
reload(apt);cmd = cmd.replace('\\','');apt.main(cmd.split()[1:])

## Training single animal pose-esitmation with rois
# Max bbox in 300. Since it is a bit tight, I'm using 352
# trange has to be really tight
from reuse import *
cmd = 'APT_interface.py /nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl -conf_params db_format \\"tfrecord\\" dl_steps 100000 rrange 180 trange 5 imsz \\(352,352\\) use_bbox_trx True img_dim 1 -json_trn_file /nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split.json -type mdn_joint_fpn -name roian_bbox -cache /nrs/branson/mayank/apt_cache_2  train -use_cache -skip_db'
# reload(apt);cmd = cmd.replace('\\','');apt.main(cmd.split()[1:])
pt.submit_job('roian_single_mdn', cmd, '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff',run_dir='/groups/branson/home/kabram/bransonlab/APT/deepnet',sing_image='/groups/branson/bransonlab/mayank/singularity/tf23_mmdetection.sif',numcores=2)


## Testing predictions
from importlib import reload
import Pose_detect_mmdetect2x as mmdetect_file
reload(mmdetect_file)
from Pose_detect_mmdetect2x import Pose_detect_mmdetect
from poseConfig import conf
import PoseTools as pt
import cv2
import numpy as np
conf.mmpose_use_epoch_runner = True
conf.mmdetect_net = 'test'
conf.cachedir = '/groups/branson/bransonlab/mayank/APT/deepnet/mmdetection/test_apt_neg'
conf.dl_steps = 24*550
conf.imsz = [2048,2048]
conf.rescale = 2.56
conf.max_n_animals = 2
self = Pose_detect_mmdetect(conf, 'deepnet')
self.cfg.seed = 3
self.cfg.model.train_cfg.rpn.assigner.type = 'APTMaxIoUAssigner'
self.cfg.model.train_cfg.rpn.assigner.ignore_iof_thr = 0.85
self.cfg.train_pipeline[-1]['keys'].append('gt_bboxes_ignore')
self.cfg.data.train.pipeline[-1]['keys'].append('gt_bboxes_ignore')
self.cfg.data.train.ann_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn_neg.json'
self.cfg.model.test_cfg.rcnn.max_per_img = 3*conf.max_n_animals

model_file = '/groups/branson/bransonlab/mayank/APT/deepnet/mmdetection/test_apt/latest.pth'
T = pt.json_load('/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json')
# self.cfg.model.rpn_head.anchor_generator.strides = [19,25,32,43,56]
pdfn,clsfn,mf = self.get_pred_fn(model_file)
aout = []
for t in T['images']:
    cur_frame = cv2.imread(t['file_name'], cv2.IMREAD_UNCHANGED)
    cur_frame = np.tile(cur_frame[None,...,None],[1,1,1,3])
    out = pdfn(cur_frame)
    aout.append(out)

## APT training command. multi_loss_mask is false since there are no neg boxes
cmd = 'APT_interface.py /nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl -conf_params db_format \"coco\" multi_crop_ims False is_multi True rescale 2.56 multi_loss_mask False max_n_animals 6 mmdetect_net \"frcnn\" -json_trn_file /nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split.json -type detect_mmdetect -name roian_bbox -cache /nrs/branson/mayank/apt_cache_2 train -use_cache -skip_db'
from reuse import *
# cmd = cmd.replace('\\','');apt.main(cmd.split()[1:])
cmd = cmd.replace('"','\\\"')
precmd = 'rm -f /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/train_TF.json; rm -f /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/val_TF.json; ln -s /nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn.json /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/train_TF.json; ln -s /nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/val_TF.json; '
precmd = precmd.replace('roian_bbox_neg','roian_bbox')
pt.submit_job('roian_detection_train', cmd, '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff',run_dir='/groups/branson/home/kabram/bransonlab/APT/deepnet',sing_image='/groups/branson/bransonlab/mayank/singularity/tf23_mmdetection.sif',precmd=precmd,numcores=2)

## APT training command with neg bboxes
cmd = 'APT_interface.py /nrs/branson/mayank/apt_cache_2/four_points_180806/20210326T070533_20210326T070535.lbl -conf_params db_format \"coco\" multi_crop_ims False is_multi True rescale 2.56 multi_loss_mask True max_n_animals 6 mmdetect_net \"frcnn\" -json_trn_file /nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split_neg.json -type detect_mmdetect -name roian_bbox_neg -cache /nrs/branson/mayank/apt_cache_2 train -use_cache -skip_db'
from reuse import *
# cmd = cmd.replace('\\','');apt.main(cmd.split()[1:])
cmd = cmd.replace('"','\\\"')
precmd = 'rm -f /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/train_TF.json; rm -f /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/val_TF.json; ln -s /nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn_neg.json /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/train_TF.json; ln -s /nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json /nrs/branson/mayank/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox_neg/val_TF.json; '
pt.submit_job('roian_detection_train_neg', cmd, '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff',run_dir='/groups/branson/home/kabram/bransonlab/APT/deepnet',sing_image='/groups/branson/bransonlab/mayank/singularity/tf23_mmdetection.sif',precmd=precmd,numcores=2)

## Training with neg APT
from importlib import reload
import Pose_detect_mmdetect2x as mmdetect_file
reload(mmdetect_file)
from Pose_detect_mmdetect2x import Pose_detect_mmdetect
from poseConfig import conf
conf.mmpose_use_epoch_runner = True
conf.mmdetect_net = 'frcnn'
conf.cachedir = '/groups/branson/bransonlab/mayank/APT/deepnet/mmdetection/test_apt_neg'
conf.dl_steps = 24*550
conf.multi_loss_mask = True
conf.imsz = (1024*2,1024*2)
conf.rescale = 2.56
self = Pose_detect_mmdetect(conf, 'deepnet')
self.cfg.seed = 3
# self.cfg.model.train_cfg.rpn.assigner.type = 'APTMaxIoUAssigner'
# self.cfg.model.train_cfg.rpn.assigner.ignore_iof_thr = 0.85
# self.cfg.train_pipeline[-1]['keys'].append('gt_bboxes_ignore')
# self.cfg.data.train.pipeline[-1]['keys'].append('gt_bboxes_ignore')
self.cfg.data.train.ann_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn_neg.json'

self.train_wrapper()


## Training using APT

from importlib import reload
import Pose_detect_mmdetect2x as mmdetect_file
reload(mmdetect_file)
from Pose_detect_mmdetect2x import Pose_detect_mmdetect
from poseConfig import conf
conf.mmpose_use_epoch_runner = True
conf.mmdetect_net = 'frcnn'
conf.cachedir = '/groups/branson/bransonlab/mayank/APT/deepnet/mmdetection/test_apt'
conf.multi_loss_mask = False
conf.dl_steps = 24*550
conf.imsz = (1024*2,1024*2)
conf.rescale = 2.56
self = Pose_detect_mmdetect(conf, 'deepnet')
self.cfg.seed = 3

self.cfg.data.train.ann_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn_neg.json'
self.cfg.data.val.ann_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json'
self.cfg.data.test.ann_file = '/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/val_fixed.json'

self.train_wrapper()

## Add neg regions to trnpack
from reuse import *
import json
B = pt.json_load('/nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split.json')

for ndx in range(len(B['locdata'])):
    B['locdata'][ndx]['extra_roi'] = [2.,2.,1024.,1024.,2.,1024.,1024.,2.]

with open('/nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split_neg.json', 'w') as f:
    json.dump(B, f)

## Add neg regions
from reuse import *
import json
B = pt.json_load('/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn.json')
ann = {'iscrowd': 1, 'segmentation': [0, 0, 1024, 1024], 'area': 1, 'image_id': 0, 'id': 0, 'num_keypoints': 4,
       'bbox': [0, 0, 1024, 1024], 'keypoints': np.zeros([4, 3]).flatten().tolist(), 'category_id': 2}
for ndx in range(len(B['images'])):
    cnn = ann.copy()
    cnn['image_id'] = ndx
    cnn['id'] = 2198 + ndx
    B['annotations'].append(cnn)

B['categories'].append({'id': 2,
  'super_category': 'neg_box',
  'name': 'neg_box'})
with open('/nrs/branson/mayank/apt_cache_2/four_points_180806/detection_cache/trn_neg.json', 'w') as f:
    json.dump(B, f)

## command line testing debug
import importlib.util
import sys
sys.path.append('/groups/branson/bransonlab/mayank/APT/deepnet/mmdetection')
import os
os.chdir('/groups/branson/bransonlab/mayank/APT/deepnet/')
spec = importlib.util.spec_from_file_location("module.name", "/groups/branson/home/kabram/bransonlab/APT/deepnet/mmdetection/tools/test.py")
mmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmt)
mf = '/nrs/branson/mayank/apt_cache_2/mmpose/epoch_test_multigpu_tesla/epoch_300.pth'
# mf = '/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-70000'
# cmd = f'tools/test.py configs/APT/roian.py test_apt/latest.pth --eval bbox --cfg-options model.test_cfg.rpn.nms.iou_threshold=0.8 model.test_cfg.rcnn.nms.iou_threshold=0.85 model.test_cfg.rcnn.score_thr=0.8'.split()
cmd = f'tools/test.py configs/APT/roian.py /groups/branson/home/kabram/nrs/apt_cache_2/four_points_180806/detect_mmdetect/view_0/roian_bbox/latest.pth --eval bbox --cfg-options model.test_cfg.rpn.nms.iou_threshold=0.8 model.test_cfg.rcnn.nms.iou_threshold=0.85 model.test_cfg.rcnn.score_thr=0.8'.split()
from unittest.mock import patch
import sys
import os
os.chdir('mmdetection')
with patch.object(sys, 'argv', cmd):
    mmt.main()

## mmdetection Command line Training with lr
cmd = 'python tools/train.py configs/APT/roian.py --work-dir test_apt_lr --cfg-options data.samples_per_gpu=8 optimizer.lr=0.01 --no-validate'

## MMdetection from command line
import importlib.util
spec = importlib.util.spec_from_file_location("module.name", "/groups/branson/home/kabram/bransonlab/APT/deepnet/mmdetection/tools/train.py")
mmt = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mmt)
mf = '/nrs/branson/mayank/apt_cache_2/mmpose/epoch_test_multigpu_tesla/epoch_300.pth'
# mf = '/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-70000'
cmd = f'tools/train.py configs/APT/roian.py --work-dir temp'.split()
from unittest.mock import patch
import sys
import os
os.chdir('mmdetection')
with patch.object(sys, 'argv', cmd):
    mmt.main()


