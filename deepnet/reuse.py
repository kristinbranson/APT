import os
#os.environ['CUDA_VISIBLE_DEVICES'] ='0'
from importlib import reload
import APT_interface as apt
reload(apt)
import matplotlib
try:
    matplotlib.use('TkAgg')
except:
    pass
from matplotlib import pyplot as plt
plt.ion()
import PoseTools as pt
import numpy as np
import cv2
from matplotlib.pyplot import imshow
import scipy.optimize as opt
import pathlib
import tqdm
import logging
logging.getLogger('PIL').setLevel(logging.INFO)

def find_dist_match(dd):
    dout = np.ones_like(dd[:,0,:,:])*np.nan
    yy = np.nanmean(dd,axis=-1)
    for a in range(dd.shape[0]):
        sel2 = np.any(~np.isnan(yy[a]),axis=0)
        sel1 = np.any(~np.isnan(yy[a]),axis=1)
        cmat = yy[a,sel1]
        cmat = cmat[:,sel2]
        if cmat.size ==0:
            continue
        idx1, idx2 = opt.linear_sum_assignment(cmat)
        sel_ndx1 = np.where(sel1)[0]
        sel_ndx2 = np.where(sel2)[0]
        orig_idx1 = sel_ndx1[idx1]
        orig_idx2 = sel_ndx2[idx2]
        for ix in range(len(idx1)):
            dout[a,orig_idx2[ix],:] = dd[a,orig_idx1[ix],orig_idx2[ix],:]

        #
        # done = np.zeros(dd.shape[1])>0.5
        # for ndx in range(dd.shape[2]):
        #     if np.all(np.isnan(dd[a,:,ndx])):
        #         continue
        #     if np.all(np.isnan(yy[a,~done,ndx])):
        #         continue
        #     r = np.nanargmin(yy[a,~done,ndx])
        #     done_idx = np.where(~done)[0]
        #     r = done_idx[r]
        #     done[r] = True
        #     dout[a,ndx,:] = dd[a,r,ndx,:]
    return dout

def find_dist_match_occ(dd,oo):
    dout = np.ones_like(dd[:,:,0,:])*np.nan
    oo_out = np.zeros_like(dout)
    yy = np.nanmean(dd,axis=-1)
    for a in range(dd.shape[0]):
        for ndx in range(dd.shape[2]):
            if np.all(np.isnan(yy[a,:,ndx])):
                continue
            r = np.nanargmin(yy[a,:,ndx])
            dout[a,ndx,:] = dd[a,r,ndx,:]
            oo_out[a,ndx,:] = oo[a,r]
    return dout, oo_out

def sctr(ll,ax=None,marker='.',color=None,**kwargs):
    if ax is None:
        plt.scatter(ll[...,0],ll[...,1],marker=marker,color=color,**kwargs)
    else:
        ax.scatter(ll[..., 0], ll[..., 1],marker=marker,color=color,**kwargs)

def msctr(ll,**kwargs):
    for ix in range(len(ll)):
        sctr(ll[ix,...],**kwargs)

def dskl(ll,skl,ax=None,cc=None, **kwargs):
    if ax is None:
        ax = plt
    if cc is None:
        cc = [1,0,0]
    for e in skl:
        ax.plot([ll[e[0],0],ll[e[1],0]],[ll[e[0],1],ll[e[1],1]],c=cc,**kwargs)

def mdskl(ll,skl,**kwargs):
    for ix in range(len(ll)):
        dskl(ll[ix,...],skl,**kwargs)

def draw_bbox(bb,**kwargs):
    for b in bb:
        xx = [b[0],b[2],b[2],b[0],b[0]]
        yy = [b[1],b[1],b[3],b[3],b[1]]
        plt.plot(xx,yy,**kwargs)

def tn(x):
    return x.cpu().numpy()

def ff(**kwargs):
    plt.figure(**kwargs)

def fa(x,y):
    f,ax = plt.subplots(x,y)
    ax = ax.flatten()
    return ax

def savefig(fname,ax_type=['off','tight','image'],ax=None):
    f = plt.gcf()
    if ax is None:
        ax = plt
    for a in ax_type:
        ax.axis(a)
    ax.savefig(fname)

def run_avg(x,n=50):
    z = np.nancumsum(x)
    y = (z[n:]-z[:-n])/n
    return y