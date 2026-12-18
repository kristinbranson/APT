# model_file = '/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn/view_0/apt_expt/deepnet-100000'
import APT_interface as apt
import run_apt_expts as rae
import PoseUNet_resnet
import tensorflow as tf
import os
import multiResData
import numpy as np
import PoseTools as pt

rae.setup('alice','0')
conf = apt.create_conf(rae.lbl_file,0,'apt_expt',rae.cache_dir,'mdn')
self = PoseUNet_resnet.PoseUMDN_resnet(conf,'deepnet')
db_file  = os.path.join(conf.cachedir,'train_TF.tfrecords')
# pred_fn,close_fn,mm = self.get_pred_fn()
sess, latest_model_file = self.restore_net()

A = multiResData.read_and_decode_without_session(db_file,conf,())
ims = np.array(A[0])
locs = np.array(A[1])

# Use the first image in the training db
in_im = ims[:8,:,:,:]
xs,_ = pt.preprocess_ims(in_im,locs[:8,...],conf,False,conf.rescale)

jj = self.pred + [self.unet_pred, self.i_locs,self.resnet_out]
self.fd[self.inputs[0]] = xs
self.fd[self.ph['phase_train']] = False
self.fd[self.ph['learning_rate']] = 0
oo = sess.run(jj,self.fd)

##
os.makedirs('/groups/branson/home/kabram/temp/mdn_fig',exist_ok=True)
dd = pt.get_datestr()
plt.imshow(oo[-1][0,:,:,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/resnet_out_{}.png'.format(dd),bbox_inches='tight')

locs = oo[0]
locs = locs.reshape([8,6,6,2,17,2])
plt.cla()
plt.imshow(locs[0,:,:,0,0,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/locs_x_final_{}.png'.format(dd))
plt.cla()
plt.imshow(locs[0,:,:,0,0,1])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/locs_y_final_{}.png'.format(dd))

locs = oo[-2]
locs = locs.reshape([8,6,6,2,17,2])
plt.cla()
plt.imshow(locs[0,:,:,0,0,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig_locs_x_int_{}.png'.format(dd))
plt.cla()
plt.imshow(locs[0,:,:,0,0,1])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig_locs_y_int_{}.png'.format(dd))

wts = oo[2]
wts = wts.reshape([8,6,6,2,17])
plt.cla()
plt.imshow(wts[0,:,:,0,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/wts_{}.png'.format(dd))

n_x = 6; n_y = 6
x_off, y_off = np.meshgrid(np.arange(n_x), np.arange(n_y))
x_off = np.tile(x_off[np.newaxis, :, :, np.newaxis], [8, 1, 1, 1])
y_off = np.tile(y_off[np.newaxis, :, :, np.newaxis], [8, 1, 1, 1])

plt.cla()
plt.imshow(x_off[0,:,:,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/x_offset_{}.png'.format(dd))
plt.cla()
plt.imshow(y_off[0,:,:,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/y_offset_{}.png'.format(dd))

##
imst = 40
from PoseUMDN_dataset import softmax
ww = softmax(oo[2],1)
cc = pt.get_colors(17)
plt.cla()
plt.imshow(ims[0,imst:-imst,imst:-imst,0],'gray')
zz = oo[0]*32
for ndx,pp in enumerate(range(0,17)):
    plt.scatter(zz[0,:,pp,0]-imst,zz[0,:,pp,1]-imst,marker='.',color=cc[ndx,:])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/scatter_{}.svg'.format(dd))

##
from PoseUMDN_dataset import softmax
ww = softmax(oo[2],1)
cc = pt.get_colors(17)
plt.cla()
plt.imshow(ims[0,imst:-imst,imst:-imst,0],'gray')
zz = oo[0]*32
for ndx,pp in enumerate(range(0,17)):
    rr = np.argmax(ww[0,:,pp])
    plt.scatter(zz[0,rr,pp,0]-imst,zz[0,rr,pp,1]-imst,marker='.',color=cc[ndx,:],s=120)
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/prediction_{}.svg'.format(dd))

##
from PoseUMDN_dataset import softmax
ww = softmax(oo[2],1)
cc = pt.get_colors(17)
plt.cla()
plt.imshow(ims[0,imst:-imst,imst:-imst,0],'gray')
zz = oo[0]*32
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/input_{}.png'.format(dd))

##
import PoseTools as pt
unet_pred = oo[-3]
plt.cla()
plt.imshow(unet_pred[0,:,:,0])
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/unet_{}.svg'.format(dd))

plt.cla()
ss = pt.get_pred_locs(oo[-3])
plt.imshow(ims[0,imst:-imst,imst:-imst,0],'gray')
for ndx,pp in enumerate(range(0,17)):
    plt.scatter(ss[0,pp,0]-imst,ss[0,pp,1]-imst,marker='.',color=cc[ndx,:],s=120)

plt.axis('off')
plt.axis('tight')
plt.axis('equal')
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/unet_pred_{}.svg'.format(dd))

##

zz = oo[0] * 32
plt.cla()
plt.imshow(ims[0, imst:-imst,imst:-imst, 0], 'gray')
mm = np.zeros([17, 2])
for ndx, pp in enumerate(range(0, 17)):
    rr = np.argmax(ww[0, :, pp])
    mm[ndx, :] = zz[0, rr, pp, :]
    plt.scatter(ss[0, ndx, 0]-imst, ss[0, ndx, 1]-imst, marker='.',color=cc[ndx,:],s=600)
    plt.scatter(mm[ndx, 0]-imst, mm[ndx, 1]-imst, marker='+',color=cc[ndx,:],s=600,linewidth=3)

ptt = 13
c = plt.Circle(mm[ptt, :]-imst, 6, color=cc[ptt, :], fill=False,linewidth=6)
aa = plt.gca()
aa.add_patch(c)
xlim = np.round(mm[ptt,0])-imst
xlim = [xlim-8,xlim+8]
ylim = np.round(mm[ptt,1])-imst
ylim = [ylim+8,ylim-8]
plt.axis('off')
plt.axis('tight')
plt.axis('equal')
plt.xlim(xlim)
plt.ylim(ylim)
f = plt.gcf()
f.set_size_inches([5,5])
plt.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/mdn_fig/unet_mdn_{}.svg'.format(dd),bbox_inches='tight',pad_inches=0)

