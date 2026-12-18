import TrkFile
import movies
from poseConfig import conf
import scipy.spatial.distance as ssd
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster
import APT_interface as apt
import numpy as np
from torchvision import models
import torch
import link_trajectories as lnk
from tqdm import tqdm
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt
plt.ion()

# Once you run the script, ims will have the images, embed will have their embeddings, actual_frs will have the number of actual frames in that tracklet.

## for kristins talk
trk_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/socialCsChr_JRC_SS56987_CsChrimson_RigB_20190910T163328/movie_multitarget_bubble_20200811_MDN20201112_40K_mdn.trk'
mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/socialCsChr_JRC_SS56987_CsChrimson_RigB_20190910T163328/movie.ufmf'

pure_file = '/groups/branson/home/kabram/temp/alice_fly_pure_1.trk'
out_file =   '/groups/branson/home/kabram/temp/alice_fly_id_out_1.trk'

id_wts = '/groups/branson/home/kabram/temp/alice_fly_id_out_1_idwts.p'

trk_file_use = out_file
## one of the gt movies
trk_file = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_grone.trk'
mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf'

pure_file = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_grone_pure.trk'
out_file =   ''

id_wts = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_grone_idwts.p'
trk_file_use = trk_file

##

n_ex = 50
msz = 108
min_len_select = 5

# Load the pure trk
trk = TrkFile.Trk(trk_file_use)

for k in trk.trkData['trkInfo']['params']:
    conf.__dict__[k] = trk.trkData['trkInfo']['params'][k]

conf.multi_animal_crop_sz = int(msz)  # [128,128]
conf.has_trx_file = False
conf.use_bbox_trx = False
conf.use_ht_trx = True
conf.img_dim = 3
conf.trx_align_theta = True
conf.link_id = True
conf.ht_pts = (0,6)
ww = conf.multi_animal_crop_sz
conf.imsz = [ww, ww]
conf.use_ht_trx = True
conf.trx_align_theta = True

cap = movies.Movie(mov_file)
trx_dict = apt.get_trx_info(trk_file_use, conf, cap.get_n_frames(),use_ht_pts=True)
trx = trx_dict['trx']
cap.close()


#load the trained id model wts
net = models.resnet.resnet18(pretrained=True)
net.fc = torch.nn.Linear(in_features=512, out_features=32, bias=True)

cpt = torch.load(id_wts)
net.load_state_dict(cpt['model_state_params'])
net = net.cuda()
net = net.eval()


fr_count = []
for t in range(trk.ntargets):
    hh = trk.gettarget(t)
    fr_count.append(np.count_nonzero(~np.isnan(hh[0,0,:,0])))


ss, ee = trk.get_startendframes()

# Do linking on tracklets that are longer than min_len_select
sel_tgt = np.where((ee - ss + 1) >= min_len_select)[0]
sel_ss = ss[sel_tgt]
sel_ee = ee[sel_tgt]
trk_info = list(zip(sel_tgt, sel_ss, sel_ee))

# The results in data may not be in the same order as trk_info
data = lnk.read_ims_par(trx, trk_info, mov_file, conf, n_ex=n_ex)

tgt_id = np.array([r[1] for r in data])

ims = []
for tgt_ndx, ix in enumerate(sel_tgt):
    curndx = np.where(tgt_id == ix)[0][0]
    curims = data[curndx][0]
    ims.append(curims)
    # Find the embeddings for the images

embed = lnk.tracklet_pred(ims, net, conf, 1.)
assert embed.shape[0] == len(sel_tgt), 'Tracklet prediction is not correct'



n_tr = embed.shape[0]
n_ex = embed.shape[1]
ddr = np.ones([n_tr, n_tr, n_ex, n_ex]) * np.nan

for xx in tqdm(range(n_tr)):
    ddr[xx, :] = np.linalg.norm(embed[xx, None, :, None] - embed[:, None, :], axis=-1)
ddm = np.median(ddr, axis=(2, 3))
ddm[range(n_tr), range(n_tr)] = 0.

distArray = ssd.squareform( ddm)
Z = linkage(distArray, 'average')
embed_all = embed.reshape([-1,embed.shape[-1]])
dd_all = np.linalg.norm(embed_all[None]-embed_all[:,None],axis=-1)

distarr = ssd.squareform(dd_all)
Z_all = linkage(distarr,'average')
# plt.figure()
# dn_all = dendrogram(Z_all)

F = fcluster(Z_all,1,criterion='distance')

all_ims = np.array(ims)
all_ims = np.reshape(all_ims,(-1,)+all_ims.shape[2:])

fr_count1 = np.array(fr_count)
sel_wt = np.tile(fr_count1,[n_ex,1]).T.flatten()
sel_wt = sel_wt/sel_wt.sum()
n_sample = all_ims.shape[0]//2
sample = np.random.choice(all_ims.shape[0],replace=False,p=sel_wt,size=n_sample)

## Idea 1

# Image location is based on the images distance to the mean of the tracklet. Color is the id assigned by the tracker.

import PoseTools as pt
f = plt.figure()
f.set_size_inches((16,5))
asp = 15/5
axd = f.add_axes([0.05,0.5,0.9,0.5])
cmap = pt.get_cmap(n_tr,'jet')
# cmap[:,:3] = 0.5*cmap[:,:3]
dn = dendrogram(Z,ax=axd,color_threshold=0.1)

xl, yl, xh, wh = np.array(axd.get_position()).ravel()

wid = (xh-xl)/n_tr
bfr = 0.005

nc = 2
nr = 5
ax_sz = min(wid/nc*asp,0.5/nr)-bfr
#

embed_mean = embed.mean(axis=1)
d_mean = np.linalg.norm(embed_all[:,None]-embed_mean[None],axis=-1)
F = np.argmin(d_mean,axis=1)

all_ims = np.array(ims)
all_ims = np.reshape(all_ims,(-1,)+all_ims.shape[2:])
for ndx in range(n_tr):
    dn_x =np.where(np.array(dn['leaves'])==ndx)[0]
    xx = dn_x*10+5.
    link1 = np.where(Z[:,0]==ndx)[0]
    if link1.size==0:
        link2 = np.where(Z[:,1]==ndx)[0][0]
        yy = Z[link2,2]
        axd.plot([xx,xx],[0,yy],c=cmap[ndx])
    else:
        yy = Z[link1[0],2]
        axd.plot([xx,xx],[0,yy],c=cmap[ndx])

    cur_sel = np.random.permutation(np.where(F==ndx)[0])
    for iy in range(nr):
        for ix in range(nc):
            x_start = wid*dn_x[0] +0*bfr + (wid/nc)*ix + xl

            y_start = (0.5 / nr) * (nr-iy-1) +bfr
            if len(cur_sel)<=iy*nc+ix: continue
            cur_ix = cur_sel[iy*nc+ix]
            curax = f.add_axes([x_start,y_start,ax_sz/asp,ax_sz])
            curax.imshow(all_ims[cur_ix,...,0],'gray')
            # curax.axis('off')
            curax.set_xticks([-100])
            curax.set_yticks([-100])
            curc = cmap[cur_ix//n_ex]
            curax.spines['bottom'].set_color(curc)
            curax.spines['right'].set_color(curc)
            curax.spines['top'].set_color(curc)
            curax.spines['left'].set_color(curc)
kk = axd.set_xticklabels([])

# f.savefig('/groups/branson/home/kabram/temp/fly_id_dendrogram.svg')

## cluster individual images but color according to assigned id

ncluster = 11

import PoseTools as pt
f = plt.figure()
f.set_size_inches((14,5))
asp = 15/5
axd = f.add_axes([0.05,0.5,0.9,0.5])
cmap = pt.get_cmap(n_tr,'jet')

xl, yl, xh, wh = np.array(axd.get_position()).ravel()

wid = (xh-xl)/ncluster
bfr = 0.005

nc = 2
nr = 5
ax_sz = min(wid/nc*asp,0.5/nr)-bfr

embed_all = embed.reshape([-1,embed.shape[-1]])
embed_all = embed_all[sample]
dd_all = np.linalg.norm(embed_all[None]-embed_all[:,None],axis=-1)

distarr = ssd.squareform(dd_all)
Z_all = linkage(distarr,'average')
# plt.figure()
# dn_all = dendrogram(Z_all)
# F = fcluster(Z_all,1,criterion='distance')

all_ims = np.array(ims)
all_ims = np.reshape(all_ims,(-1,)+all_ims.shape[2:])
all_ims = all_ims[sample]

dn_all = dendrogram(Z_all,p=ncluster,truncate_mode='lastp',ax=axd,color_threshold=0.01)
F = fcluster(Z_all,ncluster,'maxclust') - 1

x_arr = np.array(dn_all['icoord']).reshape([-1,2])
y_arr = np.array(dn_all['dcoord'])
for ndx in range(max(F)+1):
    jj = np.where(F==ndx)[0]
    jj = [sample[j]//n_ex for j in jj]
    a,b = np.unique(jj,return_counts=True)
    if a.size==0:
        continue
    cndx = a[np.argmax(b)]
    print(f'ndx:{ndx} orig ndx:{cndx}')
    dn_x = ndx
    xx = dn_x*10+5.
    dn_ndx1 = np.where(x_arr[:,0]==xx)[0][0]
    dn_ndx = dn_ndx1//2
    dn_off = dn_ndx%2
    yy = dn_all['dcoord'][dn_ndx][1+dn_off]
    axd.plot([xx,xx],[0,yy],c=cmap[cndx])

    cur_sel = np.random.permutation(np.where(F==ndx)[0])
    for iy in range(nr):
        for ix in range(nc):
            x_start = wid*ndx +0*bfr + (wid/nc)*ix + xl

            y_start = (0.5 / nr) * (nr-iy-1) +bfr
            if len(cur_sel)<=iy*nc+ix: continue
            cur_ix = cur_sel[iy*nc+ix]
            curax = f.add_axes([x_start,y_start,ax_sz/asp,ax_sz])
            curax.imshow(all_ims[cur_ix,...,0],'gray',vmin=0,vmax=255)
            # curax.axis('off')
            curax.set_xticks([-100])
            curax.set_yticks([-100])
            curc = cmap[sample[cur_ix]//n_ex]
            curax.spines['bottom'].set_color(curc)
            curax.spines['right'].set_color(curc)
            curax.spines['top'].set_color(curc)
            curax.spines['left'].set_color(curc)
kk = axd.set_xticklabels([])
#f.savefig('/groups/branson/home/kabram/temp/fly_id_dendrogram_ind_cluster.svg',dpi=1000)

## TSNE based

from sklearn.manifold import TSNE

all_ims = np.array(ims)
all_ims = np.reshape(all_ims,(-1,)+all_ims.shape[2:])
all_ims = all_ims[sample]


embed_all = embed.reshape([-1,embed.shape[-1]])
embed_all = embed_all[sample]

tembed = TSNE().fit_transform(embed_all)
sel_pts = np.random.permutation(tembed.shape[0])

##
import PoseTools as pt
cmap = pt.get_cmap(n_tr,'jet')



f = plt.figure()
f.set_size_inches([10,10])
ax = f.add_axes([0.05,0.05,0.9,0.9])
ax.scatter(tembed[:,0],tembed[:,1],c=cmap[sample//n_ex])

ax.axis('equal')
xla, yla, xha, yha = np.array(ax.get_position()).ravel()
xlen_a = xha-xla; ylen_a = yha-yla
xl,xr = ax.get_xlim()
x_len = xr-xl
yb,yt = ax.get_ylim()
y_len = yt-yb

ax_sz = 15

n_gr = 200
x_grid, y_grid = np.meshgrid(np.linspace(xl,xr,n_gr),np.linspace(yb,yt,n_gr))
occupied = np.zeros( (n_gr,n_gr))


#
for ndx in range(tembed.shape[0]):
    x_gr = np.round((tembed[ndx,0] - xl)/x_len*n_gr).astype('int')
    y_gr = np.round((tembed[ndx,1] - yb)/y_len*n_gr).astype('int')
    x_n = np.clip(x_gr-ax_sz-2,0,n_gr)
    y_n = np.clip(y_gr-ax_sz-2,0,n_gr)
    x_x = np.clip(x_gr+2,0,n_gr)
    y_x = np.clip(y_gr+2,0,n_gr)
    occupied[y_n:y_x,x_n:x_x] = 1

occupied[-ax_sz:,:] = 1
occupied[:,-ax_sz:] = 1
n_done = 0
sel_ndx = 0
#
# while np.any(occupied.flat==0):
for ndx in range(50):
    free_y, free_x = np.where(occupied==0)
    cur = sel_pts[n_done]
    x_gr = np.round((tembed[cur,0] - xl)/x_len*n_gr).astype('int')
    y_gr = np.round((tembed[cur,1] - yb)/y_len*n_gr).astype('int')
    curc = cmap[sample[cur] // n_ex]

    fndx = np.argmin(np.sqrt( (free_x-x_gr)**2 + (free_y-y_gr)**2))

    fr_x = (free_x[fndx]+1)/n_gr*xlen_a+xla
    fr_y = (free_y[fndx]+1)/n_gr*ylen_a + yla

    fr_x =free_x[fndx]/n_gr*x_len+xl; fr_y = free_y[fndx]/n_gr*y_len+yb
    ax.text(fr_x, fr_y,f'{sample[cur]//n_ex}')
    ax.plot([tembed[cur,0], fr_x],[tembed[cur,1],fr_y],c=curc)
    #
    # ax_i = f.add_axes([fr_x,fr_y,(ax_sz-3)/n_gr*xlen_a,(ax_sz-3)/n_gr*ylen_a])
    # ax_i.imshow(all_ims[cur,...,0],'gray')
    # ax_i.set_xticks([-100])
    # ax_i.set_yticks([-100])
    # ax_i.spines['bottom'].set_color(curc)
    # ax_i.spines['right'].set_color(curc)
    # ax_i.spines['top'].set_color(curc)
    # ax_i.spines['left'].set_color(curc)
    # ax.plot([tembed[cur,0], (free_x[fndx]/n_gr+ax_sz/2/n_gr)*x_len+xl],[tembed[cur,1],(free_y[fndx]/n_gr+ax_sz/2/n_gr)*y_len+yb],c=curc)

    x_x = np.clip(free_x[fndx]+ax_sz+1,0,n_gr)
    y_x = np.clip(free_y[fndx]+ax_sz+1,0,n_gr)
    x_n = np.clip(free_x[fndx]-ax_sz-1,0,n_gr)
    y_n = np.clip(free_y[fndx]-ax_sz-1,0,n_gr)

    occupied[y_n:y_x,x_n:x_x] = 1
    n_done += 1

ax.axis('off')
# f.savefig('/groups/branson/home/kabram/temp/fly_id_tsne.svg')

## Not used
import PoseTools as pt
f = plt.figure()
f.set_size_inches((15,5))
asp = 15/5
axd = f.add_axes([0.05,0.5,0.9,0.5])
cmap = pt.get_cmap(n_tr,'jet')
# cmap[:,:3] = 0.5*cmap[:,:3]
dn = dendrogram(Z,ax=axd,color_threshold=0.1)

xl, yl, xh, wh = np.array(axd.get_position()).ravel()

wid = (xh-xl)/n_tr
bfr = 0.001

nc = 2
nr = 5
ax_sz = min(wid/nc*asp,0.5/nr)-2*bfr
#
for ndx in range(n_tr):
    a, b = np.unique(F[ndx*n_ex:(ndx+1)*n_ex], return_counts=True)
    cndx = a[np.argmax(b)]-1
    print(f'ndx:{ndx} - cluster:{cndx}')
    dn_x =np.where(np.array(dn['leaves'])==ndx)[0]
    xx = dn_x*10+5.
    link1 = np.where(Z[:,0]==ndx)[0]
    if link1.size==0:
        link2 = np.where(Z[:,1]==ndx)[0][0]
        yy = Z[link2,2]
        axd.plot([xx,xx],[0,yy],c=cmap[cndx])
    else:
        yy = Z[link1[0],2]
        axd.plot([xx,xx],[0,yy],c=cmap[cndx])

    for ix in range(nc):
        x_start = wid*dn_x[0] +2*bfr + (wid/nc)*ix + xl

        for iy in range(nr):
            y_start = (0.5 / nr + bfr) * iy - bfr
            curax = f.add_axes([x_start,y_start,ax_sz/asp,ax_sz])
            curax.imshow(ims[ndx][ix*nr+iy,...,0],'gray')
            # curax.axis('off')
            curax.set_xticks([-100])
            curax.set_yticks([-100])
            curc = cmap[F[ndx*n_ex+ix*nr+iy]-1]
            curax.spines['bottom'].set_color(curc)
            curax.spines['right'].set_color(curc)
            curax.spines['top'].set_color(curc)
            curax.spines['left'].set_color(curc)
# kk = axd.set_xticklabels([])


##




