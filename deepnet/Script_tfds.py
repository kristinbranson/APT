## Alice
# lbl_file = '/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_expandedbehavior_20180425_FxdErrs_OptoParams20200317_stripped20200403.lbl'
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_expandedbehavior_20180425_FxdErrs_OptoParams20200317_stripped20200403_new_skl_20200817.lbl'
gt_lbl = '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_allGT_stripped.lbl'
n_views = 1
name = 'fly_bowl'
gt_db = ['/nrs/branson/mayank/apt_cache/multitarget_bubble/gtdata/gtdata_view0.tfrecords']
npts = 17

## Stephen
# lbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updated20200317_stripped_mdn.lbl'
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updated20200317_stripped_mdn.lbl'
gt_lbl = lbl_file
n_views = 2
name = 'fly_headfixed'
gt_db = ['/nrs/branson/mayank/apt_cache/sh_trn4992_gtcomplete_cacheddata_updatedAndPpdbManuallyCopied20190402/gtdata/gtdata_view0.tfrecords','/nrs/branson/mayank/apt_cache/sh_trn4992_gtcomplete_cacheddata_updatedAndPpdbManuallyCopied20190402/gtdata/gtdata_view1.tfrecords']
npts = 5

## Create the tfrecord dbs
import APT_interface as apt
import os
import shutil
base_dir = '/groups/branson/bransonlab/mayank/tfds/APT_dbs'
out_dir = os.path.join(base_dir,name)
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

exp_name = 'tfds'
cache_dir = '/nrs/branson/mayank/apt_cache'
redo = False
train_type = 'mdn'
for view in range(n_views):
    if os.path.exists(os.path.join(out_dir,'view{}'.format(view),'train_TF.tfrecords')) and not redo:
        print('View {}:DB file already exist. Not creating them!!!!!'.format(view))
        continue
    conf = apt.create_conf(lbl_file, view, exp_name, cache_dir, train_type)
    cur_out = os.path.join(out_dir,'view{}'.format(view))
    if not os.path.exists(cur_out):
        os.makedirs(cur_out)
    cur_out0 = os.path.join(out_dir,'view{}'.format(0))
    conf.cachedir = cur_out
    apt.create_tfrecord(conf, split=False, use_cache=True)
    shutil.copyfile(gt_db[view],os.path.join(cur_out,'gtdata.tfrecords'))

## make a tar file
import tarfile
import PoseTools as pt
dstr = pt.get_datestr()
tar_file = os.path.join(base_dir,name + '_' + dstr + '.tar.gz')
tar = tarfile.open(tar_file,'w:gz')
tar.add(out_dir,arcname='')
tar.close()

## Create the coco dbs
import APT_interface as apt
import os
import shutil
import PoseTools as pt

base_dir = '/groups/branson/bransonlab/mayank/APT/deepnet/APT_dbs'
out_dir = os.path.join(base_dir,name)
prev_outdir = os.path.join('/groups/branson/bransonlab/mayank/tfds/APT_dbs',name)
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

exp_name = 'tfds'
cache_dir = '/nrs/branson/mayank/apt_cache'
redo = False
train_type = 'openpose'
for view in range(n_views):
    # if os.path.exists(os.path.join(out_dir,'view{}'.format(view),'train_TF.tfrecords')) and not redo:
    #     print('View {}:DB file already exist. Not creating them!!!!!'.format(view))
    #     continue
    conf = apt.create_conf(lbl_file, view, exp_name, cache_dir, train_type)
    skl = apt.to_mat(conf.op_affinity_graph)
    cur_out = os.path.join(out_dir,'view{}'.format(view))
    if not os.path.exists(cur_out):
        os.makedirs(cur_out)
    tf_file = os.path.join(prev_outdir,'view{}'.format(view),'train_TF.tfrecords')
    imdir = os.path.join(cur_out,'train')
    os.makedirs(imdir,exist_ok=True)
    train_file = os.path.join(cur_out,'train_annotations.json')
    pt.tfrecord_to_coco(tf_file,conf.n_classes,imdir,train_file,skeleton=skl)

    gt_imdir = os.path.join(cur_out,'test')
    os.makedirs(gt_imdir,exist_ok=True)
    gt_file = os.path.join(cur_out,'test_annotations.json')
    pt.tfrecord_to_coco(gt_db[view],conf.n_classes,gt_imdir,gt_file,skeleton=skl)

## make a tar file
import tarfile
import PoseTools as pt
dstr = pt.get_datestr()
tar_file = os.path.join(base_dir,name + '_' + dstr + '.tar.gz')
tar = tarfile.open(tar_file,'w:gz')
tar.add(out_dir,arcname='')
tar.close()

## test coco dataset if pycocotools are installed
import os
from pycocotools.coco import COCO
import numpy as np
import skimage.io as io
import matplotlib.pyplot as plt
plt.ion()
import pylab
import matplotlib
matplotlib.use('TkAgg')
pylab.rcParams['figure.figsize'] = (8.0, 10.0)
view = 0
on_train = True
out_dir = UNTAR_DIR
cur_out = os.path.join(out_dir, 'view{}'.format(view))
if on_train:
    train_file = os.path.join(cur_out, 'train_annotations.json')
    imdir = os.path.join(cur_out, 'train')
else:
    gt_file = os.path.join(cur_out, 'test_annotations.json')
    gt_imdir = os.path.join(cur_out, 'test')

coco=COCO(train_file)

imgIds = coco.getImgIds()
img = coco.loadImgs(imgIds[np.random.randint(0,len(imgIds))])[0]

I = io.imread(os.path.join(imdir,img['file_name']))
plt.axis('off')

if I.ndim == 2:
    plt.imshow(I,'gray')
else:
    plt.imshow(I)
plt.show()
ax = plt.gca()
annIds = coco.getAnnIds(imgIds=img['id'], iscrowd=None)
anns = coco.loadAnns(annIds)
coco.showAnns(anns)

## Create example images for the documentation webpage.

import APT_interface as apt
import os
import shutil
import PoseTools as pt

base_dir = '/groups/branson/bransonlab/mayank/APT/deepnet/APT_dbs'
out_dir = os.path.join(base_dir,name)
prev_outdir = os.path.join('/groups/branson/bransonlab/mayank/tfds/APT_dbs',name)
if not os.path.exists(out_dir):
    os.makedirs(out_dir)

exp_name = 'tfds'
cache_dir = '/nrs/branson/mayank/apt_cache'
redo = False
train_type = 'openpose'
cc = pt.get_cmap(npts,'cool')
for view in range(n_views):
    cur_out = os.path.join(out_dir,'view{}'.format(view))
    imdir = os.path.join(cur_out,'train')
    train_file = os.path.join(cur_out,'train_annotations.json')
    B = cv2.imread(f'{imdir}/000000000000.png')
    A = pt.json_load(f'{cur_out}/train_annotations.json')
    ll = np.reshape(np.array(A['annotations'][0]['keypoints']),[npts,3])
    plt.cla()
    plt.imshow(B)
    plt.gcf().set_size_inches([8,6])
    plt.scatter(ll[:,0],ll[:,1],c=cc)
    for ix in range(npts):
        plt.text(ll[ix,0]+2,ll[ix,1]+2,f'{ix+1}',c=cc[ix,:])
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(os.path.join(base_dir,f'{name}_view{view}_example.png'),bbox_inches='tight')

##

