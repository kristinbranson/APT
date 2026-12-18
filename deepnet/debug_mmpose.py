


## check out coco AE results

if False:
    import importlib.util
    spec = importlib.util.spec_from_file_location("module.name", "/groups/branson/home/kabram/bransonlab/APT/deepnet/mmpose/tools/train.py")
    mmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mmt)
    mf = '/nrs/branson/mayank/apt_cache_2/mmpose/epoch_test_multigpu_tesla/epoch_300.pth'
    # mf = '/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-70000'
    cmd = f'tools/train.py configs/bottom_up/hrnet/coco/hrnet_w32_coco_512x512.py --gpus 1 --no-validate --work-dir coco_test --options data.samples_per_gpu=3 optimizer.lr=2.9e-9 load_from=/nrs/branson/mayank/apt_cache_2/mmpose/epoch_test_multigpu_tesla/epoch_50.pth'.split()
    import unittest
    import sys
    import os
    os.chdir('mmpose')
    with unittest.mock.patch.object(sys, 'argv', cmd):
        mmt.main()

## Common setup, multi alice
from mmcv import Config, DictAction
import APT_interface as apt
import os
import numpy as np
import poseConfig
import matplotlib
matplotlib.use('TkAgg')
from Pose_multi_mmpose import Pose_multi_mmpose

n_grid = 4
sz = np.round(1024 / n_grid).astype('int')
fill_value = 255
bb_ex = 10  # extra pixels around bb
buffer = 60  # roughly half the animal size + bb_ex
max_n = 6

lbl_file = '/groups/branson/home/kabram/APT_projects/alice_touch_stripped.lbl'
conf = apt.create_conf(lbl_file,0,'deepnet','/nrs/branson/mayank/apt_cache_2','multi_mmpose')
conf.max_n_animals = max_n
conf.imsz = [sz+2*buffer,sz+2*buffer]#(sz+2*buffer,sz+2*buffer)
sz32 = np.ceil( (sz+2*buffer)/32)*32
conf.rescale = (sz+2*buffer)/sz32
conf.rrange = 180
conf.trange = 50
conf.save_step = 10000
conf.dl_steps = 100000
conf.flipLandmarkMatches = {'11': 16, '16': 11, '1': 2, '2': 1, '3': 4, '4': 3, '7': 9, '9': 7, '8': 10, '10': 8, '12': 15, '15': 12, '13': 14, '14': 13}
conf.mmpose_use_apt_augmentation = False
ss = Pose_multi_mmpose(conf,'fixed_lr_mmpose_aug_push10')
ss.cfg.model.loss_pose.push_loss_factor = [0.01]
# ss.cfg.model.loss_pose.pull_loss_factor = [0.01]
ss.train_wrapper(restore=True)

## single animal debug
if True:
    import importlib.util
    spec = importlib.util.spec_from_file_location("module.name", "/groups/branson/home/kabram/bransonlab/APT/deepnet/mmpose/tools/train.py")
    mmt = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mmt)
    mf = '/groups/branson/bransonlab/mayank/code/mmpose/alice_test/epoch_20.pth'
    # mf = '/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-70000'
    cmd = f'tools/train.py configs/top_down/hrnet/coco/hrnet_w32_coco_256x192_alice_touch_single_animal.py --gpus 1 --no-validate --work-dir alice_test --options data.samples_per_gpu=3 optimizer.lr=2.9e-9 load_from=/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-10000'.split()
    import unittest
    import sys
    import os
    os.chdir('mmpose')
    with unittest.mock.patch.object(sys, 'argv', cmd):
        mmt.main()

##
# import PoseTools
# import re
# import h5py
# import numpy as np
# import APT_interface as apt
# import torch
# import matplotlib
# matplotlib.use('TkAgg')
# import os
#
# exp_name = 'alice' #'roian'
# net_type = 'multi_mmpose' #'multi_openpose'#'multi_mdn_joint_torch'
# scale = 1
# if exp_name == 'alice':
#     lbl_file = '/groups/branson/home/kabram/APT_projects/alice_touch_stripped.lbl'
#     n_grid = 4
#     sz = np.round(1024 / n_grid).astype('int')
#     fill_value = 255
#     bb_ex = 10  # extra pixels around bb
#     buffer = 60  # roughly half the animal size + bb_ex
#     max_n = 6
#     af_graph = ((0,1),(1,2),(0,5),(5,3),(3,16),(3,4),(4,11),(5,9),(9,10),(10,15),(5,14),(5,6),(5,13),(5,7),(7,8),(8,12))
#     isz = sz+2*buffer
#     if net_type == 'multi_mdn_joint_torch':
#         name = '?'
#         batch_size = 6
#     elif net_type == 'multi_openpose':
#         name= '50k_resnet'
#         batch_size = 4
#     elif net_type == 'multi_mmpose':
#         name = 'fixed_lr_mmpose_aug'
#         scale = isz/384
# elif exp_name == 'roian':
#     lbl_file = '/groups/branson/bransonlab/apt/experiments/data/four_points_all_mouse_linux_tracker_updated20200423_new_skl_20200817.lbl_mdn.lbl'
#     n_grid = 8
#     sz = np.round(2048 / n_grid).astype('int')
#     fill_value = 255
#     bb_ex = 40  # extra pixels around bb
#     buffer = 170  # roughly half the animal size + bb_ex
#     max_n = 2
#     af_graph = ((0,1),(0,2),(0,3),(2,3))
#     isz = sz+2*buffer
#     if net_type == 'multi_mdn_joint_torch':
#         name = 'try_1'
#         batch_size = 6
#     elif net_type == 'multi_openpose':
#         name= '50k_resnet'
#         batch_size = 6
#
# conf = apt.create_conf(lbl_file,0,'deepnet',net_type=net_type,cache_dir='/nrs/branson/mayank/apt_cache_2')
# conf.rrange = 180
# conf.trange = 50
# conf.max_n_animals = max_n
# conf.imsz = (isz,isz)
# conf.mdn_use_unet_loss = False
# conf.img_dim = 3
# conf.op_affinity_graph = af_graph
# conf.mdn_joint_use_fpn = True
# conf.batch_size = 1
# conf.rescale = scale
# conf.flipLandmarkMatches = {'11': 16, '16': 11, '1': 2, '2': 1, '3': 4, '4': 3, '7': 9, '9': 7, '8': 10, '10': 8, '12': 15, '15': 12, '13': 14, '14': 13}
#
# if net_type == 'multi_mmpose':
#     db_file = os.path.join(conf.cachedir.replace('multi_mmpose','multi_mdn_joint_torch'), 'val_TF.tfrecords')
# else:
#     db_file = os.path.join(conf.cachedir,'val_TF.tfrecords')
# out = apt.classify_db_all(net_type,conf,db_file,classify_fcn=apt.classify_db_multi,name=name)
# torch.cuda.empty_cache()
# # net_type = 'multi_openpose'; train_name =  '50k_resnet'
# # conf.cachedir = '/nrs/branson/mayank/apt_cache_2/multitarget_bubble/multi_openpose/view_0/deepnet/'
# # out1 = apt.classify_db_all(net_type,conf,db_file,classify_fcn=apt.classify_db_multi,name=train_name)
#
# def find_dist_match(dd):
#     dout = np.ones_like(dd[:,:,0,:])*np.nan
#     yy = np.nanmean(dd,axis=-1)
#     for a in range(dd.shape[0]):
#         for ndx in range(dd.shape[2]):
#             if np.all(np.isnan(yy[a,:,ndx])):
#                 continue
#             r = np.nanargmin(yy[a,:,ndx])
#             dout[a,ndx,:] = dd[a,r,ndx,:]
#     return dout
#
#
# pp1 = out[0]
# ll1 = out[1]
# dd1 = np.linalg.norm(pp1[:,:,np.newaxis,...]-ll1[:,np.newaxis,...],axis=-1)
# dd1 = find_dist_match(dd1)
# valid = ll1[:,:,0,0]>-1000
# dd1_val = dd1[valid,:]
# np.nanpercentile(dd1_val,[50,75,90,95,97],axis=0)
#
#
#
## Common setup, single animal alice
from mmcv import Config, DictAction
import APT_interface as apt
import os
import numpy as np
import poseConfig
import matplotlib
matplotlib.use('TkAgg')
from Pose_mmpose import Pose_mmpose

lbl_file = '/groups/branson/home/kabram/APT_projects/alice_touch_stripped.lbl'
conf = apt.create_conf(lbl_file,0,'deepnet','/nrs/branson/mayank/apt_cache_2','mmpose')
conf.batch_size = 3
conf.imsz = [768,768]#(sz+2*buffer,sz+2*buffer)
conf.rescale = 1.
conf.save_step = 10000
conf.dl_steps = 100000 + 5
conf.flipLandmarkMatches = {'11': 16, '16': 11, '1': 2, '2': 1, '3': 4, '4': 3, '7': 9, '9': 7, '8': 10, '10': 8, '12': 15, '15': 12, '13': 14, '14': 13}
conf.mmpose_use_apt_augmentation = False
ss = Pose_mmpose(conf,'mmpose_aug')
# ss.cfg.model.pretrained='/nrs/branson/mayank/apt_cache_2/multitarget_bubble/mmpose/view_0/deepnet/mmpose_aug-100000'
ss.train_wrapper(False)


## Test dataloader and train pipeline

from mmpose.datasets import build_dataset, build_dataloader
from mmpose.datasets.pipelines import Compose

cfg = ss.cfg
tcfg = cfg.data.train
tcfg.pipeline = [tcfg.pipeline[0],{'type':'APTtransform','distort':True},*tcfg.pipeline[3:]]
datasets = [build_dataset(tcfg)]
dataloader_setting = dict(
    samples_per_gpu=cfg.data.get('samples_per_gpu', {}),
    workers_per_gpu=cfg.data.get('workers_per_gpu', {}),
    # cfg.gpus will be ignored if distributed
    num_gpus=len(cfg.gpu_ids),
    dist=False,
    seed=cfg.seed)

dataloader = build_dataloader(datasets[0],**dataloader_setting)
tr_pipe = Compose(cfg.train_pipeline[1:])
##
aa = iter(dataloader)
bb = next(aa)





##
conf.max_n_animals = max_n
conf.imsz = (sz+2*buffer,sz+2*buffer)
conf.rrange = 180
conf.trange = 50
conf.flipLandmarkMatches = {'11': 16, '16': 11, '1': 2, '2': 1, '3': 4, '4': 3, '7': 9, '9': 7, '8': 10, '10': 8, '12': 15, '15': 12, '13': 14, '14': 13}

poseConfig.conf = conf

data_bdir = '/groups/branson/bransonlab/mayank/code/CenterNet/data/alice'

## Test config preparation.
coco_config = '/groups/branson/bransonlab/mayank/code/mmpose/configs/bottom_up/hrnet/coco/hrnet_w32_coco_512x512.py'

cfg = Config.fromfile(coco_config)
cfg.data_cfg.image_size = conf.imsz[0]
cfg.data_cfg.num_joints = conf.n_classes
cfg.data_cfg.dataset_channel = [list(range(conf.n_classes))]
cfg.data_cfg.inference_channel = list(range(conf.n_classes))
cfg.data_cfg.heatmap_size = [conf.imsz[0]//4]

for ttype in ['train','val','test']:
    name = ttype if ttype is not 'test' else 'val'
    cfg.data[ttype].ann_file = os.path.join(data_bdir,f'{name}_annotations.json')
    cfg.data[ttype].img_prefix = os.path.join(data_bdir,name)
    cfg.data[ttype].data_cfg = cfg.data_cfg
    cfg.data[ttype].type = 'BottomUpAPTDataset'

cfg.gpu_ids = ['0']
cfg.seed = 11

cfg.model.keypoint_head.num_joints = conf.n_classes
cfg.model.train_cfg.num_joints = conf.n_classes
cfg.model.test_cfg.num_joints = conf.n_classes
cfg.model.test_cfg.max_num_people = conf.max_n_animals
cfg.model.loss_pose.num_joints = conf.n_classes
cfg.model.train_cfg.img_size = conf.imsz[0]

##

## multi GPU Results -200 epochs
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.556
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.829
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.607
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.472
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.687
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.629
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.862
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.670
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.525
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.771
# OrderedDict([('AP', 0.5557424076259062), ('AP .5', 0.8289518055096107), ('AP .75', 0.6066125335591033), ('AP (M)', 0.4723747221110774), ('AP (L)', 0.6870080597527719), ('AR', 0.6286681360201511), ('AR .5', 0.8624055415617129), ('AR .75', 0.6701826196473551), ('AR (M)', 0.5250751160885003), ('AR (L)', 0.7710888145670756)])

## multi GPU -300 epochs
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.577
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.838
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.630
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.494
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.708
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.650
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.872
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.694
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.546
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.793
# OrderedDict([('AP', 0.5773396868395422), ('AP .5', 0.837622353323899), ('AP .75', 0.6302087378549105), ('AP (M)', 0.49366851112033244), ('AP (L)', 0.7083724888571585), ('AR', 0.6498425692695216), ('AR .5', 0.8720088161209067), ('AR .75', 0.6942695214105793), ('AR (M)', 0.5459710461622509), ('AR (L)', 0.7925678186547752)])

## single GPU 250 epochs
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.577
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.820
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.636
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.494
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.707
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.655
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.870
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.702
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.551
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.797
# OrderedDict([('AP', 0.5765797287490908), ('AP .5', 0.8203240093034956), ('AP .75', 0.6361370432323387), ('AP (M)', 0.4942751327926412), ('AP (L)', 0.707201364316249), ('AR', 0.6547701511335012), ('AR .5', 0.8698047858942065), ('AR .75', 0.701668765743073), ('AR (M)', 0.5512155148866429), ('AR (L)', 0.796989966555184)])

## single GPU 150 epochs
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.555
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.809
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.608
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.471
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.686
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.630
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.853
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.676
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.525
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.775
# OrderedDict([('AP', 0.5548928066785026), ('AP .5', 0.8089915286797865), ('AP .75', 0.6084735012417912), ('AP (M)', 0.47136725557654596), ('AP (L)', 0.6862370198651431), ('AR', 0.6303841309823677), ('AR .5', 0.8526448362720404), ('AR .75', 0.6756926952141058), ('AR (M)', 0.5252663206774105), ('AR (L)', 0.7750650315867708)])
# Singularity>

## APT single GPU 200
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.580
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.841
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.637
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.498
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.714
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.653
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.875
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.699
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.553
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.791
# OrderedDict([('AP', 0.5804796648789939), ('AP .5', 0.8406303278737857), ('AP .75', 0.6373326660743726), ('AP (M)', 0.49841574704318614), ('AP (L)', 0.7143936240009906), ('AR', 0.653117128463476), ('AR .5', 0.8746851385390428), ('AR .75', 0.6993073047858942), ('AR (M)', 0.5529363561868343), ('AR (L)', 0.7912671869193608)])


## MMpose default batch size autoscale-lr Tesla 4 gpu
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.576
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.834
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.628
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.493
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.708
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.646
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.868
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.689
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.546
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.784
# OrderedDict([('AP', 0.5763369117736156), ('AP .5', 0.8337280453989275), ('AP .75', 0.6280696741033069), ('AP (M)', 0.4928437738323653), ('AP (L)', 0.7080233029837502), ('AR', 0.6459068010075568), ('AR .5', 0.8682304785894207), ('AR .75', 0.6890743073047859), ('AR (M)', 0.5455340071018847), ('AR (L)', 0.7841694537346712)])

## MMpose default Tesla 4 GPU fixed lr 100 epoch
# Average
# Precision(AP) @ [IoU = 0.50:0.95 | type = all | maxDets = 20] = 0.580
# Average
# Precision(AP) @ [IoU = 0.50 | type = all | maxDets = 20] = 0.840
# Average
# Precision(AP) @ [IoU = 0.75 | type = all | maxDets = 20] = 0.637
# Average
# Precision(AP) @ [IoU = 0.50:0.95 | type = medium | maxDets = 20] = 0.501
# Average
# Precision(AP) @ [IoU = 0.50:0.95 | type = large | maxDets = 20] = 0.706
# Average
# Recall(AR) @ [IoU = 0.50:0.95 | type = all | maxDets = 20] = 0.647
# Average
# Recall(AR) @ [IoU = 0.50 | type = all | maxDets = 20] = 0.871
# Average
# Recall(AR) @ [IoU = 0.75 | type = all | maxDets = 20] = 0.694
# Average
# Recall(AR) @ [IoU = 0.50:0.95 | type = medium | maxDets = 20] = 0.549
# Average
# Recall(AR) @ [IoU = 0.50:0.95 | type = large | maxDets = 20] = 0.781

## MMpose default Tesla 4 GPU fixed lr1 300 epoch

# Average Precision  (AP) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.605
#  Average Precision  (AP) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.852
#  Average Precision  (AP) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.666
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.520
#  Average Precision  (AP) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.738
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=   all | maxDets= 20 ] = 0.672
#  Average Recall     (AR) @[ IoU=0.50      | type=   all | maxDets= 20 ] = 0.885
#  Average Recall     (AR) @[ IoU=0.75      | type=   all | maxDets= 20 ] = 0.721
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type=medium | maxDets= 20 ] = 0.571
#  Average Recall     (AR) @[ IoU=0.50:0.95 | type= large | maxDets= 20 ] = 0.811
