#####  INTERACTIVE VS RANDOM LABELS  #####

## from script_inc_exp.py

# Figures generated on 07/01/2024 are saved in /groups/branson/home/kabram/temp/interactive_vs_random*.png
from scipy import io as sio
import TrkFile
from reuse import *
from mmdet.core.bbox.iou_calculators.iou2d_calculator import bbox_overlaps
import torch
import movies
import matplotlib.pyplot as plt
plt.ion()

use_roi = False # whether extra negative ROIs have been added to 2x and 4x random labels. Accuracy results are worse with extra ROIs. However there are fewer extra detections in the trk files on the whole movies with extra ROIs.

# A copy of files should exist in the temp directory where they were originally created

gt_lbls = [['/groups/branson/home/kabram/APT_projects/20210924_four_female_mice_again_comparison_labels.trk','//groups/branson/home/kabram/APT_projects/20210924_four_female_mice_again_labels.trk'],'/groups/branson/home/kabram/APT_projects/20210924_four_female_mice_again_comparison_labels_2x.trk','/groups/branson/home/kabram/APT_projects/20210924_four_female_mice_again_comparison_labels_4x.trk']

rand_preds = ['/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_track.trk','/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_more_roi_movie3_track_tracklet.trk','/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_4x_roi_movie3_track_tracklet.trk']

rand_preds_noroi = ['/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_track.trk','/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_more_track_linked_tracklet.trk','/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarked_mice_rand_4x_movie3_track_tracklet.trk']

if not use_roi:
    rand_preds = rand_preds_noroi

Q = TrkFile.Trk('/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/trks/roian_unmarkedmice_interactive_labels.trk')
mov_file = Q.trkData['trkInfo']['mov_file']
mcap = movies.Movie(mov_file)
psz = 350

S_all = [TrkFile.Trk(rand_preds[pndx]) for pndx in range(len(rand_preds))]


##
f,ax = plt.subplots(len(gt_lbls),len(rand_preds)+1,figsize=(12.56,9.52))
f1,ax1 = plt.subplots(1,len(gt_lbls),figsize=(15.77,6),sharey=True)


# get an example animal
fr_sel = 35000
a_sel = 2
im = mcap.get_frame(fr_sel)[0]
ex_pts = Q.getframe(fr_sel)[:,:,0]
vi = ~np.all(np.isnan(ex_pts[:, 0]), axis=0)  # all valid interactive label predictions
ex_pts = ex_pts[:, :, vi][:,:,a_sel]
centeroid = np.nanmean(ex_pts, axis=0)
ex_pts = ex_pts - centeroid[None]
ex_pts = ex_pts + np.array([psz / 2, psz / 2])[None]
ex_loc = ex_pts
ex_im = im[int(centeroid[1] - psz / 2):int(centeroid[1] + psz / 2), int(centeroid[0] - psz / 2):int(centeroid[0] + psz / 2)]

for lndx in range(len(gt_lbls)):
    cur_gt_lbls = gt_lbls[lndx]
    if isinstance(cur_gt_lbls,list):
        G = sio.loadmat(cur_gt_lbls[0])
        Gm = sio.loadmat(cur_gt_lbls[1])
        frs = np.concatenate([G['frm'],Gm['frm']])
        pts = np.concatenate([G['p'],Gm['p']],axis=1)
    else:
        G = sio.loadmat(cur_gt_lbls)
        frs = G['frm']
        pts = G['p']
    frs = frs-1
    pts = pts-1


    for pndx in range(len(rand_preds)):
        S = S_all[pndx]
        gg = []
        dd_ii = []
        dd_rr = []
        ov_i = []
        ov_r = []
        m_frs = []
        for ndx,fr in enumerate(frs):
           ii = Q.getframe(fr)[:,:,0]
           vi = ~np.all(np.isnan(ii[:,0]),axis=0) # all valid interactive label predictions
           ii = ii[:,:,vi]
           rr = S.getframe(fr)[:,:,0]
           vi = ~np.all(np.isnan(rr[:,0]),axis=0) # all valid interactive random predictions
           rr = rr[:,:,vi]
           if rr.size==0:
               continue
           m_frs.append(fr)
           g_cur = pts[:,ndx].reshape([2,4]).T
           dd_i = np.linalg.norm(g_cur[:,:,None]-ii,axis=1)
           mm_i = np.argmin(np.nanmean(dd_i,axis=0))
           dd_ii.append(dd_i[:,mm_i])
           dd_i = np.linalg.norm(g_cur[:,:,None]-rr,axis=1)
           mm_r = np.argmin(np.nanmean(dd_i,axis=0))
           dd_rr.append(dd_i[:,mm_r])
           az = np.array([g_cur.min(axis=0),g_cur.max(axis=0)]).reshape([-1,4])
           bz = np.array([rr.min(axis=0),rr.max(axis=0)]).reshape([4,-1]).T
           orr = tn(bbox_overlaps(torch.tensor(az),torch.tensor(bz)))[0,mm_r]
           ov_r.append(orr)
           cz = np.array([ii.min(axis=0),ii.max(axis=0)]).reshape([4,-1]).T
           oii = tn(bbox_overlaps(torch.tensor(az),torch.tensor(cz)))[0,mm_i]
           ov_i.append(oii)

        dd_ii = np.array(dd_ii)
        dd_rr = np.array(dd_rr)
        ov_i = np.array(ov_i)
        ov_r = np.array(ov_r)

        miss_thresh = 0.2#0.1#0.3
        missed_r = ov_r<miss_thresh
        missed_i = ov_i<miss_thresh

        missed = missed_r | missed_i


        prcs = [50,75,90,95]
        # f,ax = plt.subplots(1,2,figsize=(10,5))
        pp_i = np.percentile(dd_ii[~missed],prcs,axis=0)
        pp_r = np.percentile(dd_rr[~missed],prcs,axis=0)
        if pndx==0:
            pt.show_result_hist(ex_im,ex_loc,pp_i,ax=ax[lndx,0],dropoff=0,cmap='jet',lw=2)
        pt.show_result_hist(ex_im,ex_loc,pp_r,ax=ax[lndx,pndx+1],dropoff=0,cmap='jet',lw=2)
        # ax[lndx,0].set_title(f'Interactive, missed {missed_i.sum()/missed_i.size:.2f}, total {missed_i.size}')
        # ax[lndx,pndx+1].set_title(f'Random, missed {missed_r.sum()/missed_r.size:.2f}, total {missed_r.size}')
        ax[lndx,0].axis('off')
        ax[lndx,pndx+1].axis('off')

        #
        msz = 5
        malpha = 0.5
        oo_ii = np.argsort(dd_ii.mean(axis=1))
        oo_rr = np.argsort(dd_rr.mean(axis=1))
        if pndx==0:
            # ax1[lndx].scatter(np.tile(range(dd_ii.shape[0]),[4,1]).T,dd_ii[oo_ii,:],alpha=malpha,s=msz,c='b')
            ax1[lndx].plot(range(dd_ii.shape[0]),dd_ii[oo_ii].mean(axis=1),marker='o',color='k',lw=2)
        cc = plt.colormaps['tab10'](pndx/2+(2-pndx)/5)
        # ax1[lndx].scatter(np.tile(range(dd_ii.shape[0]),[4,1]).T,dd_rr[oo_rr],alpha=malpha,s=msz,c=cc)
        ax1[lndx].plot(range(dd_ii.shape[0]),dd_rr[oo_rr].mean(axis=1),marker='o',color=cc,lw=2)
        ax1[lndx].set_title(f'GT Set {lndx+1}')
        #ax1[lndx].set_ylim([0,200])

    ax[0,0].set_title('Interactive')
    ax[0,1].set_title('Random 1x')
    ax[0,2].set_title('Random 2x')
    ax[0,3].set_title('Random 4x')
    for ndx in range(3):
        ax[ndx,0].axis('on')
        ax[ndx, 0].tick_params(axis='x', which='both', bottom=False, top=False, labelbottom=False)
        ax[ndx, 0].tick_params(axis='y', which='both', left=False, right=False, labelleft=True)
        ax[ndx, 0].set_yticks([])
    ax[0,0].set_ylabel('Set 1')
    ax[1,0].set_ylabel('Set 2')
    ax[2,0].set_ylabel('Set 3')
    plt.figure(f.number)
    plt.tight_layout()

    ax1[1].tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    ax1[2].tick_params(axis='y', which='both', left=False, right=False, labelleft=False)
    ax1[0].set_ylabel('Mean Error (pixels)')
    ax1[2].legend(['Interactive','1x','2x','4x'],loc='upper right')
    plt.figure(f1.number)
    plt.tight_layout()



######## MULTI ANIMAL RESULTS ########

# FROM Script_atp_expts.py

## ROIAN's DATA

# plot saved to /groups/branson/home/kabram/temp/roian_ma_results_crop_mask.png
import run_apt_ma_expts as rae_ma
robj = rae_ma.ma_expt('roian')
robj.show_results(t_types=(('crop','mask'),('2stageBBox','mask','first'),('cid','crop')))

## ALICE'S DATA
# plot saved to /groups/branson/home/kabram/temp/alice_ma_results_crop.png
import run_apt_ma_expts as rae_ma
robj = rae_ma.ma_expt('alice')
robj.show_results(t_types=(('crop','mask'),('2stageBBox','mask','first')))
