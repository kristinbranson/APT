## misc code for APT experiments





################ OCCLUSION PREDICITON FOR GRONE vs OTHERS ##################
##########################


from reuse import *
import h5py
ims,kpts = pt.read_coco('/groups/branson/bransonlab/mayank/apt_cache_2/four_points_180806/multi_mdn_joint_torch/view_0/gt_db/train_TF.json')

K = h5py.File( '/groups/branson/bransonlab/mayank/apt_results/roian_ma_res_20250327.mat', 'r')

occ_dist = []
a1 = 'res_dekr_crop_nomask_first'
a2 = 'res_grone_crop_nomask_first'
a3 = 'res_cid_crop_nomask_first'
a4 = 'res_grone_hrnet_crop_nomask_first'
a5 = 'res_2stageBBox_hrformer_nocrop_nomask_first'
all_as = [a1,a2,a3,a4,a5]

both_dist = []
for cura in all_as:

    p1 = K[K[K['results'][cura][0,0]][0,0]]['pred_locs'][()].T

    valid_l = ~np.any(kpts[:, :, :, 2]==0, axis=-1)

    dd = np.linalg.norm(kpts[:, :, None,...,:2] - p1[:, None], axis=-1)
    dd1 = dd[valid_l]
    max_val = np.nanmax(dd1)
    occ = kpts[...,2]

    dd1_m = np.nanmean(dd1, axis=-1)
    no_preds = np.where(np.all(np.isnan(dd1_m), axis=-1))[0]
    dd1_m[no_preds] = max_val
    ax = np.nanargmin(dd1_m, axis=1)
    cur_dist = dd1[np.arange(dd1.shape[0]), ax, :]
    # cur_dist[np.isnan(cur_dist)] = max_val

    valid_occ = occ[valid_l]

    err_occ = []
    for ix in range(4):
        err_occ.append(cur_dist[:,ix][valid_occ[:,ix] == 1])
    occ_dist.append(err_occ)
    both_dist.append([cur_dist.flatten(),valid_occ.flatten()])

all_dist = [np.array([jj[ix] for jj in occ_dist ]) for ix in range(4)]

landmarks = ['nose','tail','left_ear','right_ear']

ff,ax = plt.subplots(1,4)
ff.set_size_inches(12,4)
for ndx, a in enumerate(all_dist):
    for xx in a:
        ax[ndx].plot(np.sort(xx))
    ax[ndx].set_ylim([0,100])
    ax[ndx].set_title(landmarks[ndx])
    if ndx == len(all_dist)-1:
        ax[ndx].legend(['DekR','GRONe','CiD','GRONe-HRNet','DeTR+HRFormer (top down)'])

import itertools
ff,ax = plt.subplots(1,1)
for xx in range(len(all_dist[0])):
    zz = [aa[xx] for aa in all_dist]
    ax.plot(np.sort(list(itertools.chain.from_iterable(zz))))
ax.set_ylim([0,100])
ax.legend(['DekR','GRONe','CiD','GRONe-HRNet','DeTR+HRFormer (top down)'])
ax.set_xlabel('Ordered occluded examples')
ax.set_ylabel('Error')
ax.set_title('Error distribution on occluded landmarks on mice -- all landmarks')
ff.savefig('/groups/branson/home/kabram/temp/roian_occ_error_distribution.png')


ff,ax = plt.subplots(1,len(all_as))
ff.set_size_inches([20,6])
nets = ['DekR','GRONe','CiD','GRONe-HRNet','DeTR+HRFormer (top down)']
for ndx in range(len(all_as)):
    cur_d,cur_o = both_dist[ndx]
    hh = np.argsort(cur_d)
    sort_d = cur_d[hh]
    sort_o = cur_o[hh]
    ord = np.arange(len(sort_d))
    ax[ndx].plot(ord[sort_o==2],sort_d[sort_o==2],color='b',alpha=0.5)
    ax[ndx].scatter(ord[sort_o==1],sort_d[sort_o==1],color='r',marker='x',alpha=0.1,s=15)
    ax[ndx].set_ylim([0,100])
    ax[ndx].set_title(nets[ndx])
    if ndx == 0:
        ax[ndx].set_ylabel('Pixel Error')
        ax[ndx].set_xlabel('Ordered Examples (Red are occluded, Blue non occluded)')
ff.suptitle('Mice data error distribution')
ff.savefig('/groups/branson/home/kabram/temp/roian_occ_error_distribution_relative.png')

##
from reuse import *
import h5py
ims,kpts = pt.read_coco('/groups/branson/bransonlab/mayank/apt_cache_2/alice_ma/multi_mdn_joint_torch/view_0/gt_db/train_TF.json')

K = h5py.File( '/groups/branson/bransonlab/mayank/apt_results/alice_ma_res_20250409.mat', 'r')

occ_dist = []
both_dist = []
a1 = 'res_dekr_crop_mask_first'
a2 = 'res_grone_crop_mask_first'
a4 = 'res_grone_hrnet_crop_mask_first'
a5 = 'res_2stageBBox_hrformer_nocrop_mask_first'
all_as = [a1,a2,a4,a5]

for cura in all_as:

    p1 = K[K[K['results'][cura][0,0]][0,0]]['pred_locs'][()].T

    valid_l = np.any(~np.isnan(kpts[:, :, :, 2]), axis=-1)

    dd = np.linalg.norm(kpts[:, :, None,...,:2] - p1[:, None], axis=-1)
    dd1 = dd[valid_l]
    max_val = np.nanmax(dd1)
    occ = kpts[...,2]

    dd1_m = np.nanmean(dd1, axis=-1)
    no_preds = np.where(np.all(np.isnan(dd1_m), axis=-1))[0]
    dd1_m[no_preds] = max_val
    ax = np.nanargmin(dd1_m, axis=1)
    cur_dist = dd1[np.arange(dd1.shape[0]), ax, :]
    # cur_dist[np.isnan(cur_dist)] = max_val

    valid_occ = occ[valid_l]

    err_occ = []
    for ix in range(17):
        err_occ.append(cur_dist[:,ix][valid_occ[:,ix] == 1])
    occ_dist.append(err_occ)

    both_dist.append([cur_dist.flatten(),valid_occ.flatten()])

all_dist = [np.array([jj[ix] for jj in occ_dist ]) for ix in range(17)]

# landmarks = ['nose','tail','left_ear','right_ear']

ff,ax = plt.subplots(4,5)
ax = ax.flatten()
ff.set_size_inches(17,5)
for ndx, a in enumerate(all_dist):
    for xx in a:
        ax[ndx].plot(np.sort(xx))
    # ax[ndx].set_ylim([0,100])
    # ax[ndx].set_title(landmarks[ndx])
    if ndx == len(all_dist)-1:
        ax[ndx].legend(['DekR','GRONe','GRONe-HRNet','DeTR+HRFormer (top down)'])

import itertools
ff,ax = plt.subplots(1,1)
for xx in range(len(all_dist[0])):
    zz = [aa[xx] for aa in all_dist]
    ax.plot(np.sort(list(itertools.chain.from_iterable(zz))))
ax.legend(['DekR', 'GRONe', 'GRONe-HRNet','DeTR+HRFormer (top down)'])
ax.set_xlabel('Ordered occluded examples')
ax.set_ylabel('Error')
ax.set_title('Error distribution on occluded landmarks on flies -- all landmarks')
ff.savefig('/groups/branson/home/kabram/temp/alice_occ_error_distribution.png')


ff,ax = plt.subplots(1,len(all_as))
ff.set_size_inches([20,6])
nets = ['DekR', 'GRONe', 'GRONe-HRNet','DeTR+HRFormer (top down)']
for ndx in range(len(all_as)):
    cur_d,cur_o = both_dist[ndx]
    hh = np.argsort(cur_d)
    sort_d = cur_d[hh]
    sort_o = cur_o[hh]
    ord = np.arange(len(sort_d))
    ax[ndx].plot(ord[sort_o==2],sort_d[sort_o==2],color='b',alpha=0.5)
    ax[ndx].scatter(ord[sort_o==1],sort_d[sort_o==1],color='r',marker='x',alpha=0.1,s=15)
    ax[ndx].set_ylim([0,15])
    ax[ndx].set_title(nets[ndx])
    if ndx == 0:
        ax[ndx].set_ylabel('Pixel Error')
        ax[ndx].set_xlabel('Ordered Examples (Red are occluded, Blue non occluded)')
ff.suptitle('Fly data error distribution')
ff.savefig('/groups/branson/home/kabram/temp/alice_occ_error_distribution_relative.png')

## Number of predictions for grone and hrformer for roian's mice on a close vid

mov = '/nrs/branson/pb_assay/set_7/mjpg/200928_m170234silpb_no_odor_m170232_f0180388.mjpg'
trk_gr = '/groups/branson/home/kabram/temp/ma_expts/roian/trks/200928_m170234silpb_no_odor_m170232_f0180388_grone_hrnet_crop_nomask_tracklet.trk'
trk_hr = '/groups/branson/home/kabram/temp/ma_expts/roian/trks/200928_m170234silpb_no_odor_m170232_f0180388_2stageBBox_hrformer_nomask_tracklet.trk'
# trk_hr = '/groups/branson/home/kabram/temp/ma_expts/roian/trks/200928_m170234silpb_no_odor_m170232_f0180388_dekr_nomask_tracklet.trk'

import TrkFile
t_gr = TrkFile.Trk(trk_gr)
t_hr = TrkFile.Trk(trk_hr)

all_t = [t_gr,t_hr]
n_preds = []

for curt in all_t:
    tt = curt.getframe(range(108000))
    n_pred = (~np.all(np.isnan(tt[:,0]),axis=0)).sum(axis=-1)
    n_preds.append(n_pred)

d_fr = np.ones([2,4,108000])*np.nan
tt1 = t_gr.getframe(range(108000))
tt2 = t_hr.getframe(range(108000))

for ndx in range(108000):
    vv1 = np.all(np.isnan(tt1[:,0,ndx]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx]),axis=0)
    kk1 = tt1[:,:,ndx][...,~vv1]
    kk2 = tt2[:,:,ndx][...,~vv2]
    if np.count_nonzero(~vv1)!=2 or np.count_nonzero(~vv2)!=2:
        continue
    dd = np.linalg.norm(kk1[:,:,None]-kk2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    d_fr[:,:,ndx] = dd1[0]

v_fr = np.ones([2,4,108000,2])*np.nan
tt1 = t_gr.getframe(range(108000))
tt2 = t_hr.getframe(range(108000))

for ndx in range(108000-1):
    vv1 = np.all(np.isnan(tt1[:,0,ndx:ndx+2]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx:ndx+2]),axis=0)
    kk1_1 = tt1[:,:,ndx][...,~vv1[0]]
    kk1_2 = tt1[:,:,ndx+1][...,~vv1[1]]
    kk2_1 = tt2[:,:,ndx][...,~vv2[0]]
    kk2_2 = tt2[:,:,ndx+1][...,~vv2[1]]
    if np.count_nonzero(~vv1[0])!=2 or np.count_nonzero(~vv2[0])!=2:
        continue
    dd = np.linalg.norm(kk1_1[:,:,None]-kk1_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr[:,:,ndx,0] = dd1[0]

    dd = np.linalg.norm(kk2_1[:,:,None]-kk2_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr[:,:,ndx,1] = dd1[0]

v_fr_occ = np.ones([2,4,108000,2])*np.nan
tt1,tt1_d = t_gr.getframe(np.arange(108000),extra=True)
tt2 = t_hr.getframe(range(108000))
occ = tt1_d['pTrkTag']
n_occ = occ.sum(axis=0)
sel_frs = np.where(n_occ>1)[0]

for ndx in sel_frs+1:
    vv1 = np.all(np.isnan(tt1[:,0,ndx:ndx+2]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx:ndx+2]),axis=0)
    kk1_1 = tt1[:,:,ndx][...,~vv1[0]]
    kk1_2 = tt1[:,:,ndx+1][...,~vv1[1]]
    kk2_1 = tt2[:,:,ndx][...,~vv2[0]]
    kk2_2 = tt2[:,:,ndx+1][...,~vv2[1]]
    if np.count_nonzero(~vv1[0])!=2 or np.count_nonzero(~vv2[0])!=2:
        continue
    dd = np.linalg.norm(kk1_1[:,:,None]-kk1_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr_occ[:,:,ndx,0] = dd1[0]

    dd = np.linalg.norm(kk2_1[:,:,None]-kk2_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr_occ[:,:,ndx,1] = dd1[0]

## on alice's data

trk_gr = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_grone_hrnet_scale2_tracklet.trk'
trk_hr = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_hrformer_scale2_tracklet.trk'
# trk_hr = '/groups/branson/home/kabram/temp/ma_expts/roian/trks/200928_m170234silpb_no_odor_m170232_f0180388_dekr_nomask_tracklet.trk'

import TrkFile
t_gr = TrkFile.Trk(trk_gr)
t_hr = TrkFile.Trk(trk_hr)

all_t = [t_gr,t_hr]
n_preds = []

n_fr = 45000
n_fly =10
n_pt = 17
for curt in all_t:
    tt = curt.getframe(range(n_fr))
    n_pred = (~np.all(np.isnan(tt[:,0]),axis=0)).sum(axis=-1)
    n_preds.append(n_pred)

tt1 = t_gr.getframe(range(n_fr))
tt2 = t_hr.getframe(range(n_fr))

d_fr = np.ones([n_fly,n_pt,n_fr])*np.nan
for ndx in range(n_fr):
    vv1 = np.all(np.isnan(tt1[:,0,ndx]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx]),axis=0)
    kk1 = tt1[:,:,ndx][...,~vv1]
    kk2 = tt2[:,:,ndx][...,~vv2]
    if np.count_nonzero(~vv1)!=10 or np.count_nonzero(~vv2)!=10:
        continue
    dd = np.linalg.norm(kk1[:,:,None]-kk2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    d_fr[:,:,ndx] = dd1[0]

tt1 = t_gr.getframe(range(n_fr))
tt2 = t_hr.getframe(range(n_fr))
v_fr = np.ones([n_fly,n_pt,n_fr,2])*np.nan

for ndx in range(n_fr-1):
    vv1 = np.all(np.isnan(tt1[:,0,ndx:ndx+2]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx:ndx+2]),axis=0)
    kk1_1 = tt1[:,:,ndx][...,~vv1[0]]
    kk1_2 = tt1[:,:,ndx+1][...,~vv1[1]]
    kk2_1 = tt2[:,:,ndx][...,~vv2[0]]
    kk2_2 = tt2[:,:,ndx+1][...,~vv2[1]]
    if np.count_nonzero(~vv1[0])!=10 or np.count_nonzero(~vv2[0])!=10:
        continue
    dd = np.linalg.norm(kk1_1[:,:,None]-kk1_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr[:,:,ndx,0] = dd1[0]

    dd = np.linalg.norm(kk2_1[:,:,None]-kk2_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr[:,:,ndx,1] = dd1[0]

v_fr_occ = np.ones([n_fly,n_pt,n_fr,2])*np.nan
tt1,tt1_d = t_gr.getframe(np.arange(n_fr),extra=True)
tt2 = t_hr.getframe(range(n_fr))
occ = tt1_d['pTrkTag']
n_occ = occ.sum(axis=0)
sel_frs = np.where(n_occ>1)[0]

for ndx in sel_frs+1:
    vv1 = np.all(np.isnan(tt1[:,0,ndx:ndx+2]),axis=0)
    vv2 = np.all(np.isnan(tt2[:,0,ndx:ndx+2]),axis=0)
    kk1_1 = tt1[:,:,ndx][...,~vv1[0]]
    kk1_2 = tt1[:,:,ndx+1][...,~vv1[1]]
    kk2_1 = tt2[:,:,ndx][...,~vv2[0]]
    kk2_2 = tt2[:,:,ndx+1][...,~vv2[1]]
    if np.count_nonzero(~vv1[0])!=2 or np.count_nonzero(~vv2[0])!=2:
        continue
    dd = np.linalg.norm(kk1_1[:,:,None]-kk1_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr_occ[:,:,ndx,0] = dd1[0]

    dd = np.linalg.norm(kk2_1[:,:,None]-kk2_2[...,None],axis=1)
    dd1 = find_dist_match(dd[None].transpose([0,2,3,1]))
    v_fr_occ[:,:,ndx,1] = dd1[0]

##
