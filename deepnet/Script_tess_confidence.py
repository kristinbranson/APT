
##
import APT_interface as apt
import numpy as np
from matplotlib import pyplot as plt
lbl_file = '/groups/branson/bransonlab/mayank/data/cardlab/cluster-deeplab_stripped.lbl'
raw_lbl_file ='/groups/branson/bransonlab/mayank/data/cardlab/cluster-deeplab_raw.lbl'
cache_dir = '/nrs/branson/mayank/apt_cache'

##
conf = apt.create_conf(lbl_file,0,'confidence',cache_dir=cache_dir,net_type='mdn')
conf.dl_steps = 40000
conf.save_step = 5000
conf.adjust_contrast = True

## create the db
# apt.create_tfrecord(conf,use_cache=True)

##
import easydict
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
args = easydict.EasyDict()
args.skip_db = True
args.train_name = 'deepnet'
# apt.train_mdn(conf,args,False,True)


## setup for the occluded
conf = apt.create_conf(lbl_file,0,'occ_nan',cache_dir=cache_dir,net_type='mdn')
conf.dl_steps = 40000
conf.save_step = 5000
conf.adjust_contrast = True
conf.mdn_pred_dist = False
conf.ignore_occluded = True

## occ db
conf.splitType = 'predefined'
# apt.create_tfrecord(conf,split_file='/nrs/branson/mayank/apt_cache/cluster-deeplab/mdn/view_0/confidence/splitdata.json',use_cache=True)

## occ training

import easydict
import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
args = easydict.EasyDict()
args.skip_db = True
args.train_name = 'deepnet'
# apt.train_mdn(conf,args,False,True)


##

import os
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
import h5py
import multiResData
import PoseUNet_resnet

self = PoseUNet_resnet.PoseUMDN_resnet(conf,'deepnet')
# self.train_data_name = 'cluster-deeplab_dist_traindata'
self.conf.batch_size = 1
ret = self.classify_val(do_unet=True)
ims = ret[1]
mdn_preds = ret[3]
labels = ret[4]
mdn_hmaps = ret[2]
mdn_conf1 = np.max(mdn_hmaps,axis=(1,2))
mdn_conf = np.max(ret[5][2],axis=1)
unet_hmaps = ret[6][0]
unet_preds = ret[6][1]
unet_conf = np.max(unet_hmaps,axis=(1,2))
mdn_dist = ret[5][-1]
aa = np.argmax(ret[5][2],axis=1)
mdn_dist = mdn_dist[np.arange(mdn_dist.shape[0])[:,None],aa,np.arange(mdn_dist.shape[2])]
if conf.ignore_occluded:
    occ_pred = ret[-1]
    occ_pred = occ_pred[np.arange(occ_pred.shape[0])[:,None],aa,np.arange(occ_pred.shape[2])]
else:
    None

db_file = '/nrs/branson/mayank/apt_cache/cluster-deeplab/mdn/view_0/confidence/val_TF.tfrecords'
A = multiResData.read_and_decode_without_session(db_file,conf,())
ims1 = np.array(A[0])
labels1 = np.array(A[1])
info = np.array(A[2])

lbl = h5py.File(lbl_file,'r')
pts = np.array(lbl['labeledpostag'])

occ_arr = np.zeros(mdn_preds.shape[:2])
for ndx in range(pts.shape[1]):
    if np.array(lbl[pts[0, ndx]]['idx']).ndim < 2:
        continue
    sz = np.array(lbl[pts[0, ndx]]['size'])[:, 0].astype('int')
    cur_pts = np.zeros(sz).flatten()
    idx = np.array(lbl[pts[0, ndx]]['idx'])[0, :].astype('int') - 1
    val = 1
    cur_pts[idx] = val
    cur_pts = cur_pts.reshape(np.flipud(sz))
    fr = np.where(np.any(cur_pts>0.5,1))[0]
    for f in fr:
        mndx = (info==[ndx,f,0]).all(axis=1).nonzero()[0]
        if mndx.size>0:
            for pndx in cur_pts[f,:].nonzero()[0]:
                occ_arr[mndx,pndx] = 1

import PoseTools as pt
pims,_ = pt.preprocess_ims(ims,labels,conf,False,1.)

##
cc = mdn_conf
cc = np.sqrt(np.sum(mdn_preds**2,axis=-1))
cc = occ_pred
# kk = np.percentile(mdn_dist.flat,90)
# cc = np.clip(mdn_dist,0,kk)
pp = mdn_preds

dd = np.sqrt(np.sum((pp-labels1)**2,axis=-1))
aa = occ_arr>0.5
bb = occ_arr<0.5
dd_occ = dd[aa]
dd_vis = dd[bb]
conf_occ = cc[aa]
conf_vis = cc[bb]

f,ax = plt.subplots(1,3)
ax = ax.flatten()
ax[0].scatter(dd_vis,conf_vis,c=[0,0,1,0.2],marker='.')
ax[0].scatter(dd_occ,conf_occ,c=[1,0,0,0.5],marker='.')
ax[1].hist(conf_vis,density=True,color=[0,0,1,0.5])
ax[1].hist(conf_occ,density=True,color=[1,0,0,0.5])
ax[2].hist(dd_vis,density=True,bins=range(0,80,4),color=[0,0,1,0.5])
ax[2].hist(dd_occ,density=True,bins=range(0,80,4),color=[1,0,0,0.5])
ax[1].set_title('Error distribution')
ax[1].set_title('Confidence distribution')
ax[2].set_title('Error distribution')
ax[0].set_xlabel('Error')
ax[0].set_ylabel('Confidence')
##

##

import PoseTools as pt
cc = occ_pred

pp = mdn_preds
dd = np.sqrt(np.sum((pp-labels1)**2,axis=-1))
ii = pt.get_colors(mdn_conf.shape[1])
gg = (occ_arr < 0.5) & (cc > 0.5)
sel = gg.any(axis=1).nonzero()[0]
rr = np.random.choice(sel)
plt.figure()
plt.imshow(pims[rr,:,:,0],'gray')
plt.scatter(pp[rr,:,0],pp[rr,:,1],c=ii,marker='.')
plt.scatter(labels1[rr,:,0],labels1[rr,:,1],c=ii,marker='+')
plt.title('{},label:{},pred:{}'.format(rr,(occ_arr[rr,:]>0.5).nonzero()[0],(occ_pred[rr,:]>0.5).nonzero()[0]))
print(dd[rr,:])
print(occ_pred[rr,:])

##

plt.figure();
mm = (occ_arr>0.5).any(axis=1)
plt.scatter(dd[mm,:].max(axis=1),cc[mm,:].min(axis=1),c='r')
plt.scatter(dd[np.invert(mm),:].max(axis=1),cc[np.invert(mm),:].min(axis=1),c='b')


##

