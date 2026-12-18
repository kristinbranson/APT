import os
import numpy as np
import TrkFile
from scipy import io as sio
Z = np.load('/groups/branson/home/kabram/Downloads/train.npy',allow_pickle=True)
Z = Z.item()
out_fldr = '/groups/branson/home/kabram/temp/mabe'

##
os.makedirs(out_fldr,exist_ok=True)

for seq in Z['sequences'].keys():
    curdir = os.path.join(out_fldr, seq)
    os.makedirs(curdir,exist_ok=True)
    dat = Z['sequences'][seq]['keypoints']
    dat = np.transpose(dat,[3,2,0,1])
    ts = np.ones_like(dat[:, 0, ...])
    tag = np.zeros(ts.shape).astype('bool')  # tag which is always
    trk = TrkFile.Trk(p=dat,pTrkTS=ts,pTrkTag=tag)
    trk.save(os.path.join(curdir,'in.trk'),saveformat='tracklet',trkInfo={'params':{'imsz':(1024,570)}})


##

kk = list(Z['sequences'].keys())
cur_d = {}
for curk in kk:
    cur_d['a'+curk] = Z['sequences'][curk]
sio.savemat(os.path.join(out_fldr,f'data.mat'),{'Z':cur_d},long_field_names=True)
##

