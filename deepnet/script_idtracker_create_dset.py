## Use id tracker fragments as tracklets to do id linking
import TrkFile
import PoseTools as pt
import numpy as np

dat_file = '/groups/branson/home/kabram/Downloads/idstuff/idTrackerVideos/NatureMethods/VideoRatonesDespeinaos3/iddat_frag.pkl'
mov_file = '/groups/branson/bransonlab/mayank/data/idtracker/four_black_mice_3/all_joined.mp4'
# out_trk = '/groups/branson/home/kabram/temp/ar_pure_truncated.trk'
out_trk = '/groups/branson/home/kabram/temp/ar_pure.trk' # for the whole movie
out_trk_gt_id = '/groups/branson/home/kabram/temp/ar_gt.trk'
# out_id = '/groups/branson/home/kabram/temp/ar_id_truncated.trk'
out_id = '/groups/branson/home/kabram/temp/ar_id.trk' # for the whole movie

fr_keys = ['bbox','ctr','theta','len','start_ends']

wt_file = '/groups/branson/home/kabram/temp/ar_id_idwts.p'
# wt_file = '/groups/branson/home/kabram/temp/ar_id_truncated_idwts.p'

id_dat = pt.pickle_load(dat_file)

gt_id = id_dat['gt_id']

## create pure linked file to reflect id tracker fragments
dat = []
sfr = np.array([d[4][0][0] for d in id_dat['trklets']])
efr = np.array([d[4][0][1] for d in id_dat['trklets']])-1
time_thresh = 1000000000 #33738

nsfr = []
nefr = []
ngt_id = []
for ndx in range(len(id_dat['trklets'])):
    if sfr[ndx]>time_thresh:
        continue
    curef = min(time_thresh,efr[ndx])
    cursf = sfr[ndx]
    nfr = curef-cursf+1
    ctr = id_dat['trklets'][ndx][1][:nfr]
    theta = id_dat['trklets'][ndx][2][:nfr] + 45
    blen = id_dat['trklets'][ndx][3][:nfr]
    dx = np.cos(theta)*blen/2
    dy = np.sin(theta)*blen/2
    head = ctr + np.stack([dx,dy]).T
    tail = ctr - np.stack([dx,dy]).T
    pts = np.stack([head,tail])
    pts = np.transpose(pts,[0,2,1])
    dat.append(pts)
    nsfr.append(cursf)
    nefr.append(curef)
    ngt_id.append(gt_id[ndx])

nsfr = np.array(nsfr)
nefr = np.array(nefr)
pTrk = TrkFile.Tracklet(ntargets=len(dat),size_rest=(2,2))
pTrk.setdata(data=dat,startframes=nsfr,endframes=nefr)
pTrkTag = TrkFile.Tracklet(ntargets=len(dat),size_rest=(2,),dtype=bool,defaultval=False)
pTrkTag.setdata(data=[np.ones_like(dd[0])>0 for dd in dat],startframes=nsfr,endframes=nefr)

trk = TrkFile.Trk(p=pTrk,pTrkTag=pTrkTag)

trk.save(out_trk,saveformat='tracklet')

ss, ee = trk.get_startendframes()
cur_id = TrkFile.Tracklet(defaultval=-1, size=(1, trk.ntargets, trk.T))
cur_id.allocate((1,), ss - trk.T0, ee - trk.T0)

for ndx in range(trk.ntargets):
    cur_p = np.ones(ee[ndx] - ss[ndx] + 1) * (ngt_id[ndx]-1)
    cur_id.settarget(cur_p, ndx, ss[ndx] -trk.T0, ee[ndx] - trk.T0)

gt_trk = trk.copy()
gt_trk.apply_ids(cur_id)
gt_trk.save(out_trk_gt_id,saveformat='tracklet')

## link using id
all_len =[]
for ndx in range(len(id_dat['trklets'])):
    all_len.extend(id_dat['trklets'][ndx][3].tolist())

import link_trajectories as lnk

all_len = np.array(all_len)
trk_p = [TrkFile.Trk(out_trk)]

crop_sz = int(np.percentile(all_len,99))

# do id tracking
from poseConfig import conf

conf.has_trx_file = False
conf.use_bbox_trx = False
conf.use_ht_trx = True
conf.img_dim = 3
conf.trx_align_theta = True
conf.link_id = True
conf.ht_pts = (0,1)
conf.link_id_min_tracklet_len = 1

conf.imsz = [crop_sz,crop_sz]

trk_i = lnk.link_id(trk_p, [out_trk], [mov_file], conf, [out_id])
trk_i[0].save(out_id,saveformat='tracklet')

## compare to gt. based on trk file  -- 5032024

import PoseTools as pt
dat_file = '/groups/branson/home/kabram/Downloads/idstuff/idTrackerVideos/NatureMethods/VideoRatonesDespeinaos3/iddat_frag.pkl'
id_dat = pt.pickle_load(dat_file)
gtt = np.array(id_dat['gt_id'])
ptt = np.array(id_dat['pred_id'])
trk = TrkFile.Trk(out_id)
ss, ee = trk.get_startendframes()
time_thresh = 33738
discard = ee>time_thresh
ndiff = []
pdiff = []
for ndx in range(4):
    cur_gt = np.where(gtt==(ndx+1))[0]
    cur_pred = np.where(ptt==(ndx+1))[0]
    sf = [len(np.setdiff1d(cur_gt,gg)) for gg in grs]
    match_ndx = np.argmin(sf)

    mgg = grs[match_ndx]
    diff_ndx = np.setdiff1d(np.union1d(cur_gt,mgg),np.intersect1d(cur_gt,mgg))
    diff_ndx = np.setdiff1d(diff_ndx,np.where(discard)[0])
    curd = 0
    for dd in diff_ndx:
        curd += ee[dd] - ss[dd] +1
    ndiff.append(curd)

    diff_ndx = np.setdiff1d(np.union1d(cur_gt,cur_pred),np.intersect1d(cur_gt,cur_pred))
    diff_ndx = np.setdiff1d(diff_ndx,np.where(discard)[0])
    curd = 0
    for dd in diff_ndx:
        curd += ee[dd] - ss[dd] +1
    pdiff.append(curd)



## compare to gt. Currently based on groups that are saved during debugging

import PoseTools as pt
dat_file = '/groups/branson/home/kabram/Downloads/idstuff/idTrackerVideos/NatureMethods/VideoRatonesDespeinaos3/iddat_frag.pkl'
id_dat = pt.pickle_load(dat_file)
gtt = np.array(id_dat['gt_id'])
ptt = np.array(id_dat['pred_id'])
kgg = pt.pickle_load('/groups/branson/home/kabram/temp/aa.pkl')
grs = kgg[0]
ss,ee = kgg[1:]

time_thresh = 33738
discard = ee>time_thresh
ndiff = []
pdiff = []
for ndx in range(4):
    cur_gt = np.where(gtt==(ndx+1))[0]
    cur_pred = np.where(ptt==(ndx+1))[0]
    sf = [len(np.setdiff1d(cur_gt,gg)) for gg in grs]
    match_ndx = np.argmin(sf)

    mgg = grs[match_ndx]
    diff_ndx = np.setdiff1d(np.union1d(cur_gt,mgg),np.intersect1d(cur_gt,mgg))
    diff_ndx = np.setdiff1d(diff_ndx,np.where(discard)[0])
    curd = 0
    for dd in diff_ndx:
        curd += ee[dd] - ss[dd] +1
    ndiff.append(curd)

    diff_ndx = np.setdiff1d(np.union1d(cur_gt,cur_pred),np.intersect1d(cur_gt,cur_pred))
    diff_ndx = np.setdiff1d(diff_ndx,np.where(discard)[0])
    curd = 0
    for dd in diff_ndx:
        curd += ee[dd] - ss[dd] +1
    pdiff.append(curd)



##

# Old stuff
import PoseTools as pt
import numpy as np
import TrkFile

# id_file = '/groups/branson/home/kabram/temp/iddat.pkl'
# mov_file = '/groups/branson/home/kabram/Downloads/idstuff/10_zebrafish/group_3/TU20171214_N10_Group6_first_01-18-18_17-35-02.avi'
# mov_file = '/home/kabram/temp/TU20171214_N10_Group6_first_01-18-18_17-35-02.avi'
# mov_file = '/groups/branson/home/kabram/Downloads/idstuff/10_zebrafish/group_3/out_dir/out_00000001.png'

id_file = '/groups/branson/home/kabram/temp/iddat_flies.pkl'
mov_file = '/groups/branson/home/kabram/Downloads/idstuff/60_flies/Canton_N59_12-15-17_16-32-02/Canton_N59_12-15-17_16-32-02.avi'
#mov_file = '/home/kabram/temp/Canton_N59_12-15-17_16-32-02.avi'
dat_file = '/groups/branson/home/kabram/temp/id_flies_dat.pkl'

id_dat = pt.pickle_load(id_file)
bbox = id_dat['bbox']
gt = id_dat['gt_id']
theta = id_dat['theta']
ctrs = id_dat['centers']
blen = id_dat['blen']

#
from tqdm import tqdm
n_fr = bbox.shape[0]
n_id = bbox.shape[1]
msz = np.round(np.nanmedian(blen))
# locs = np.zeros([2,2,n_fr,n_id])

# locs = np.transpose(bbox,[2,3,0,1])
locs1 = ctrs.copy()
locs2 = ctrs.copy()

#theta = theta + np.pi/4
locs1[...,0] += msz/2*np.cos(theta)
locs1[...,1] += msz/2*np.sin(theta)
locs2[...,0] -= msz/2*np.cos(theta)
locs2[...,1] -= msz/2*np.sin(theta)
locs = np.stack([locs1,locs2],axis=2)
locs = np.transpose(locs,[2,3,0,1])

ts = np.ones_like(locs[:,0])
tag = np.zeros_like(ts).astype('bool')

trk = TrkFile.Trk(p=locs,pTrkTS=ts,pTrkTag=tag)

ids = TrkFile.Tracklet(defaultval=-1, size=(1, trk.ntargets, n_fr))
[sf, ef] = trk.get_startendframes()
ids.allocate((1,), sf, ef)

maxid = 0
not_used = 0
for aid in tqdm(range(n_id)):
    frs = np.where(np.isnan(bbox[:,aid, 0, 0]))[0]
    if frs.size == 0:
        ids.settargetframe(np.ones([n_fr])*maxid,aid,range(n_fr))
        maxid += 1
    else:
        if frs[0] > 0:
            ids.settargetframe(np.ones([frs[0] ]) * maxid, aid, range(frs[0]))
            maxid +=1
        for br_id in range(len(frs)):
            if br_id<(len(frs)-1) and ((frs[br_id+1]-frs[br_id]) == 1):
                not_used += 1
                continue

            if frs[br_id] == frs[-1]:
                if frs[br_id] == (n_fr-1):
                    not_used +=1
                    continue
                ids.settargetframe(np.ones([n_fr-frs[br_id]-1])*maxid,aid,range(frs[br_id]+1,n_fr))
                maxid+=1
            else:
                ids.settargetframe(np.ones([frs[br_id+1]-frs[br_id]-1])*maxid,aid,range(frs[br_id]+1,frs[br_id+1]))
                maxid+=1

_,ids = ids.unique()
trk.apply_ids(ids)

import link_trajectories as lnk
from poseConfig import conf
conf.imsz = [int(msz),int(msz)] # [128,128]
conf.has_trx_file = False
conf.use_bbox_trx = False
conf.use_ht_trx = True
conf.img_dim = 3
conf.trx_align_theta = True
trk_in = trk
n_ex = 20000
num_workers = 16
batch_size = 16

import tempfile

ss, ee = trk_in.get_startendframes()
tmp_trx = tempfile.mkstemp()[1]
trk_in.save(tmp_trx,saveformat='tracklet')
# Save the current trk to be used as trx. Could be avoided but the whole image patch extracting pipeline exists with saved trx file, so not rewriting it.

to_do_list = []
num_done = 0
min_trx_len = 100
if np.count_nonzero((ee-ss)>min_trx_len)<conf.max_n_animals:
	min_trx_len = np.percentile((ee-ss),20)-1
for count in range(n_ex):
    # Choose 2 random patches for any tracklet and one other random patch from another tracklet that overlaps with the earlier selected tracklet. This gives us the triplet to train the id embedding.
    ndx = np.random.choice(np.where((ee - ss) >= min_trx_len)[0])
    overlaps = np.where((ee > ss[ndx]) & (ss < ee[ndx]))[0]
    overlaps = overlaps[overlaps != ndx]
    if overlaps.size == 0: continue
    rand_tgt = np.random.choice(overlaps)
    rand_fr = np.random.choice(range(ss[rand_tgt], ee[rand_tgt] + 1))
    to_do_list.append([np.random.choice(np.arange(ss[ndx], ee[ndx])), ndx])
    to_do_list.append([np.random.choice(np.arange(ss[ndx], ee[ndx])), ndx])
    to_do_list.append([rand_fr, rand_tgt])


import movies
import APT_interface as apt
import torch

cap = movies.Movie(mov_file)
trx_dict = apt.get_trx_info(tmp_trx, conf, cap.get_n_frames())
trx = trx_dict['trx']
cap.close()

id_dat = lnk.id_dset_seq(mov_file,trx,conf,to_do_list,nworkers=num_workers)
id_loader = torch.utils.data.DataLoader(id_dat,batch_size=batch_size,num_workers=num_workers,shuffle=False)
dd = []
train_iter = iter(id_loader)
from tqdm import tqdm
for aa in tqdm(train_iter):
    aa = [a.numpy() for a in aa]
    dd.append(aa)

ims = np.array([d[0] for d in dd])
info = np.array([d[1] for d in dd])
ims = np.reshape(ims,(-1,) + ims.shape[2:])
info = np.reshape(info, (-1,))

import pickle
with open(dat_file,'wb') as f:
    pickle.dump({'ims':ims,'info':info,'to_do_list':to_do_list},f)
    
 

