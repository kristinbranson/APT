import torch
import torch.nn.functional as F
import link_trajectories as lnk
from reuse import *
import movies
import TrkFile
import copy
import torch.nn as nn
from torch import optim
import PoseTools
import tqdm

##

trn_json = '/nrs/branson/mayank/apt_cache_2/four_points_180806/loc_split_neg_tight.json'
trn_j = pt.json_load(trn_json)
mov_files = trn_j['movies']

extra_mov = ['/nearline/branson/roian/pb_assay/sil_voc_pb/set_2/mjpgs/190625_m165836silpb_no_odor_m165837_f0164992.mjpg',
'/nearline/branson/roian/pb_assay/sil_voc_pb/set_2/mjpgs/190625_m165837silpb_no_odor_m165836_f0163284.mjpg',
'/nearline/branson/roian/pb_assay/sil_voc_pb/set_7/mjpgs/200825_m170232silpb_no_odor_m170234_ft180073.mjpg',
'/nearline/branson/roian/pb_assay/sil_voc_pb/set_7/mjpgs/200825_m170234vocpb_m170234_odor_m170232_ft180073.mjpg',
'/nearline/branson/roian/pb_assay/sil_voc_pb/set_7/mjpgs/200917_m170232vocpb_m170232_odor_m170234_f0181322.mjpg',
'/nearline/branson/roian/pb_assay/sil_voc_pb/set_7/mjpgs/200917_m170234vocpb_m170234_odor_m170232_f0180388.mjpg',
]
mov_files = mov_files + extra_mov
# mov_files = ['/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/190530_vocpbm164564_m164564_odor_m164301_f0_164992.mjpg']
A = pt.pickle_load('/nrs/branson/mayank/apt_cache_2/four_points_180806/multi_mdn_joint_torch/view_0/roian_split_ht_grone_full_maskless_multi/traindata')
model_type = 'multi_mdn_joint_torch'
out_file = '/groups/branson/home/kabram/temp/del.trk'


conf = A[1]
mndx = 0
clip_len = 150
n_per_mov = 30

conf.imsz = (2048,2048)
conf.stage = None

conf1 = copy.deepcopy(conf)
conf1.use_ht_trx = True
ht_pts = [0,1]
all_pred_locs = []
starts = []
mids = []

##
pred_fn, close_fn,model_file = apt.get_pred_fn(model_type,conf)

##

for mndx in range(len(mov_files)):
    cap = movies.Movie(mov_files[mndx])
    max_n = cap.get_n_frames() - clip_len - 10
    for cur_id in range(n_per_mov):
        start = np.random.choice(max_n)
        pred_locs_cur = apt.classify_movie(conf,pred_fn,model_type,out_file=out_file,mov_file=mov_files[mndx],start_frame=start,end_frame=start+clip_len,model_file=model_file)
        all_pred_locs.append(pred_locs_cur)
        starts.append(start)
        mids.append(mndx)
    cap.close()

##
K = pt.pickle_load('/groups/branson/home/kabram/temp/pred_locs.pkl')
all_pred_locs = K['all_pred_locs']
mids = K['mids']
starts = K['starts']
mov_files = K['mov_files']

##
pred_locs = np.concatenate(all_pred_locs,axis=0)
locs_lnk = np.transpose(pred_locs, [2, 3, 0, 1])
ts = np.ones_like(locs_lnk[:, 0, ...]) * apt.datetime2matlabdn()
tag = np.zeros(ts.shape).astype('bool')
trk = TrkFile.Trk(p=locs_lnk, pTrkTS=ts, pTrkTag=tag)
T = np.minimum(np.inf, trk.T)
nframes_test = T

params = {'maxcost_prctile':90,'maxcost_heuristic':'secondorder','maxcost_mult':1.25,'maxcost_framesfit':3,'nms_prctile':50}
params['maxcost_missed'] = lnk.estimate_maxcost_missed(trk, params['maxcost_framesfit'], prctile=params['maxcost_prctile'],mult=params['maxcost_mult'], heuristic=params['maxcost_heuristic'])
params['nms_max'] = lnk.estimate_maxcost(trk, prctile=params['nms_prctile'], mult=1, heuristic='prctile')

##
class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """

    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim = True)
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) + (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))

        return loss_contrastive

##
vsplit_perm = np.random.permutation(len(mov_files))
edge = int(len(mov_files)*0.7)
vsplit_train = vsplit_perm[:edge]
params['maxcost'] = lnk.estimate_maxcost(trk, prctile=params['maxcost_prctile'], mult=params['maxcost_mult'],heuristic=params['maxcost_heuristic'])
vsplit_test = vsplit_perm[edge:]
vsplit_train = [2,3,4,5,6,8] + list(range(9,15))
vsplit_test = [0,1,7]

dat = []; val_dat = []

mid_prev = None
cap = None
for cur_id in range(len(all_pred_locs)):
    print(cur_id)
    trk_ht = lnk.link(all_pred_locs[cur_id][..., ht_pts, :], params_in=params)
    trk_ht.T0 = starts[cur_id]
    trk_ht.save(out_file,saveformat='tracklet')

    ss,ee = trk_ht.get_startendframes()
    to_do_list = []
    for ndx in range(trk_ht.ntargets):
        if (ee[ndx] - ss[ndx])<20:
            continue
        overlaps = np.where((ee > ss[ndx]) & (ss < ee[ndx]))[0]
        overlaps= overlaps[overlaps!=ndx]
        if overlaps.size == 0: continue
        rand_tgt = np.random.choice(overlaps)
        rand_fr = np.random.choice(range(ss[rand_tgt],ee[rand_tgt]))
        to_do_list.append([ss[ndx],ndx])
        to_do_list.append([ee[ndx],ndx])
        to_do_list.append([rand_fr,rand_tgt])

    if mids[cur_id] != mid_prev:
        if cap != None: cap.close()
        mid_prev = mids[cur_id]
        cap = movies.Movie(mov_files[mid_prev])
    trx_dict = apt.get_trx_info(out_file,conf1,cap.get_n_frames())
    trx = trx_dict['trx']
    conf1.batch_size = len(to_do_list)
    conf1.imsz = (256,256)
    conf1.trx_align_theta = True
    ims = apt.create_batch_ims(to_do_list,conf1,cap,False,trx,None)

    if mids[cur_id] in vsplit_train:
        cur_dat = dat
    else:
        cur_dat = val_dat

    for ix in range(0,len(to_do_list),3):
        cur_dat.append(ims[ix:(ix+3)])

##

import torchvision.models.resnet as resnet
import tqdm
from torchvision.models.utils import load_state_dict_from_url
# net = SiameseNetwork(ims.shape[1:3],conf.img_dim).cuda()

# net = resnet.resnet18(pretrained=False,num_classes=5).cuda()
# st_dict = load_state_dict_from_url(resnet.model_urls['resnet18'])
# net.load_state_dict(st_dict,strict=False)
net = resnet.resnet18(pretrained=True)
net.fc = torch.nn.Linear(in_features=512, out_features=5, bias=True)
net = net.cuda()
criterion = ContrastiveLoss()
optimizer = optim.Adam(net.parameters(),lr = 0.00005 )


starts = np.array(starts)
mids = np.array(mids)
n_iters = 30000
bsize = 3
conf1.trange = 10
conf1.rrange = 15
dummy_locs = np.ones([3,2,2])*ims.shape[1]/2
loss_history = []
all_ddk = []
all_ddt = []
for epoch in tqdm.tqdm(range(n_iters)):
    cur_d = []
    for bndx in range(bsize):
        curx = np.random.choice(len(dat))
        cur_d.append((dat[curx]))
    curims = np.concatenate(cur_d,0)
    if curims.shape[3] ==1:
        curims = np.tile(curims,[1,1,1,3])
    zz,_ = PoseTools.preprocess_ims(curims,dummy_locs,conf1,True,1)
    zz = np.reshape(zz,(-1,3,)+zz.shape[1:])
    zz = zz.transpose([1,0,4,2,3])
    zz = torch.tensor(zz,dtype=torch.float)
    img0, img1 , img2 = zz

    img0, img1 , img2 = img0.cuda(), img1.cuda() , img2.cuda()
    optimizer.zero_grad()
    output1,output2,output3 = map(net,[img0,img1,img2])
    l1 = criterion(output1,output2,0)
    l2 = criterion(output1,output3,1)
    l3 = criterion(output2,output3,1)
    loss_contrastive = l1+(l2+l3)/2
    loss_contrastive.backward()
    optimizer.step()

    loss_history.append(loss_contrastive.item())

    if epoch%1000==999:
        all_o = []
        for d in val_dat:
            dk = np.transpose(d,[0,3,1,2])
            dk = np.tile(dk,[1,3,1,1])
            img0,img1,img2 = torch.tensor(dk[:,None],dtype=torch.float).cuda()
            oo = map(net,(img0,img1,img2))
            all_o.append([tn(o.detach()) for o in oo])

        oo = np.array(all_o)

        dd = np.linalg.norm(oo-oo[:,None,:,0],axis=-1)
        ddk = dd[:,[0,0,1],[1,2,2]]

        all_o = []
        for d in dat:
            dk = np.transpose(d,[0,3,1,2])
            dk = np.tile(dk,[1,3,1,1])
            img0,img1,img2 = torch.tensor(dk[:,None],dtype=torch.float).cuda()
            oo = map(net,(img0,img1,img2))
            all_o.append([tn(o.detach()) for o in oo])

        oo = np.array(all_o)

        dd = np.linalg.norm(oo-oo[:,None,:,0],axis=-1)
        ddt = dd[:,[0,0,1],[1,2,2]]

        all_ddt.append(ddt)
        all_ddk.append(ddk)

#
f,ax = plt.subplots(1,2)
ax = ax.flatten()
ax[0].plot(ddk)
ax[1].plot(ddt)

## over individual movies

n_iters = 10000
bsize = 3
conf1.trange = 10
conf1.rrange = 15
conf1.imsz = (256, 256)
dummy_locs = np.ones([3,2,2])*conf.imsz[0]/2
all_loss_history = []
all_ddk =[]
all_ddt = []
mids = np.array(mids)
starts = np.array(starts)
import torchvision.models.resnet as resnet
from tqdm import tqdm

for curmid in range(0,len(mov_files),3):

    cur_train_dat = []
    cur_val_dat = []
    cur_starts = starts[mids==curmid]
    mid_start = np.median(cur_starts)

    mid_prev = None
    cap = None
    for cur_id in np.where(mids==curmid)[0]:
        print(cur_id)
        trk_ht = lnk.link(all_pred_locs[cur_id][..., ht_pts, :], params_in=params)
        trk_ht.T0 = starts[cur_id]
        trk_ht.save(out_file, saveformat='tracklet')

        ss, ee = trk_ht.get_startendframes()
        to_do_list = []
        for ndx in range(trk_ht.ntargets):
            if (ee[ndx] - ss[ndx]) < 20:
                continue
            overlaps = np.where((ee > ss[ndx]) & (ss < ee[ndx]))[0]
            overlaps = overlaps[overlaps != ndx]
            if overlaps.size == 0: continue
            rand_tgt = np.random.choice(overlaps)
            rand_fr = np.random.choice(range(ss[rand_tgt], ee[rand_tgt]))
            to_do_list.append([ss[ndx], ndx])
            to_do_list.append([ee[ndx], ndx])
            to_do_list.append([rand_fr, rand_tgt])

        if mids[cur_id] != mid_prev:
            if cap != None: cap.close()
            mid_prev = mids[cur_id]
            cap = movies.Movie(mov_files[mid_prev])
        trx_dict = apt.get_trx_info(out_file, conf1, cap.get_n_frames())
        trx = trx_dict['trx']
        conf1.batch_size = len(to_do_list)
        conf1.imsz = (256, 256)
        conf1.trx_align_theta = True
        ims = apt.create_batch_ims(to_do_list, conf1, cap, False, trx, None)

        if starts[cur_id]<mid_start:
            cur_dat = cur_train_dat
        else:
            cur_dat = cur_val_dat

        for ix in range(0, len(to_do_list), 3):
            cur_dat.append(ims[ix:(ix + 3)])
    cap.close()

    loss_history = []
    net = resnet.resnet18(pretrained=True)
    net.fc = torch.nn.Linear(in_features=512,out_features=5,bias=True)
    net = net.cuda()
    criterion = ContrastiveLoss()
    optimizer = optim.Adam(net.parameters(),lr = 0.00005 )

    all_val = []
    all_train = []
    for epoch in tqdm(range(n_iters)):
        cur_d = []
        for bndx in range(bsize):
            curx = np.random.choice(len(cur_train_dat))
            cur_d.append((cur_train_dat[curx]))
        curims = np.concatenate(cur_d,0)
        if curims.shape[3] ==1:
            curims = np.tile(curims,[1,1,1,3])
        zz,_ = PoseTools.preprocess_ims(curims,dummy_locs,conf1,True,1)
        zz = np.reshape(zz,(-1,3,)+zz.shape[1:])
        zz = zz.transpose([1,0,4,2,3])
        zz = torch.tensor(zz,dtype=torch.float)
        img0, img1 , img2 = zz

        img0, img1 , img2 = img0.cuda(), img1.cuda() , img2.cuda()
        optimizer.zero_grad()
        output1,output2,output3 = map(net,[img0,img1,img2])
        l1 = criterion(output1,output2,0)
        l2 = criterion(output1,output3,1)
        l3 = criterion(output2,output3,1)
        loss_contrastive = l1+(l2+l3)/2
        loss_contrastive.backward()
        optimizer.step()

        loss_history.append(loss_contrastive.item())

        if epoch%1000==999:
            all_o = []
            for d in cur_val_dat:
                dk = np.transpose(d,[0,3,1,2])
                dk = np.tile(dk,[1,3,1,1])
                img0,img1,img2 = torch.tensor(dk[:,None],dtype=torch.float).cuda()
                oo = map(net,(img0,img1,img2))
                all_o.append([tn(o.detach()) for o in oo])

            oo = np.array(all_o)

            dd = np.linalg.norm(oo-oo[:,None,:,0],axis=-1)
            ddk = dd[:,[0,0,1],[1,2,2]]
            all_val.append(ddk)
            all_o = []
            for d in cur_train_dat:
                dk = np.transpose(d,[0,3,1,2])
                dk = np.tile(dk,[1,3,1,1])
                img0,img1,img2 = torch.tensor(dk[:,None],dtype=torch.float).cuda()
                oo = map(net,(img0,img1,img2))
                all_o.append([tn(o.detach()) for o in oo])

            oo = np.array(all_o)

            dd = np.linalg.norm(oo-oo[:,None,:,0],axis=-1)
            ddt = dd[:,[0,0,1],[1,2,2]]
            all_train.append(ddt)

    all_ddk.append(np.array(all_val))
    all_ddt.append(np.array(all_train))


##

import link_trajectories as lnk
import TrkFile
import movies
import copy
import PoseTools as pt
mov_file = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/example_videos/close_movies/190705_m165837silpb_no_odor_m165836_ft164992.mjpg'
trk_file = '/groups/branson/home/kabram/temp/roian_ft164992_ds2_grone_raw.trk'
out_file = '/groups/branson/home/kabram/temp/del.trk'

A = pt.pickle_load('/nrs/branson/mayank/apt_cache_2/four_points_180806/multi_mdn_joint_torch/view_0/roian_split_ht_grone_full_maskless_multi/traindata')

conf = A[1]
conf.imsz = (2048,2048)
conf.stage = None

conf1 = copy.deepcopy(conf)
conf1.use_ht_trx = True
ht_pts = [0,1]

trk = TrkFile.Trk(trk_file)
pred_locs,T0 = trk.getfull()
pred_locs = np.transpose(pred_locs,[2,3,0,1])

params = {'maxcost_prctile':90,'maxcost_heuristic':'secondorder','maxcost_mult':1.25,'maxcost_framesfit':3,'nms_prctile':50}
params['maxcost_missed'] = lnk.estimate_maxcost_missed(trk, params['maxcost_framesfit'], prctile=params['maxcost_prctile'],mult=params['maxcost_mult'], heuristic=params['maxcost_heuristic'])
params['maxcost'] = lnk.estimate_maxcost(trk, prctile=params['maxcost_prctile'], mult=params['maxcost_mult'],heuristic=params['maxcost_heuristic'])

params['nms_max'] = lnk.estimate_maxcost(trk, prctile=params['nms_prctile'], mult=1, heuristic='prctile')
params['maxframes_delete'] = 3

trk_ht = lnk.link(pred_locs, conf1, params_in=params,do_merge_close=False,do_stitch=False,do_delete_short=True)
trk_ht.T0 = T0
trk_ht.save(out_file, saveformat='tracklet')

##
import APT_interface as apt
n_ex = 1000
ss, ee = trk_ht.get_startendframes()
to_do_list = []
num_done = 0
for count in range(n_ex):
    ndx = np.random.choice( np.where((ee-ss)>100)[0])
    overlaps = np.where((ee > ss[ndx]) & (ss < ee[ndx]))[0]
    overlaps = overlaps[overlaps != ndx]
    if overlaps.size == 0: continue
    rand_tgt = np.random.choice(overlaps)
    rand_fr = np.random.choice(range(ss[rand_tgt], ee[rand_tgt]+1))
    to_do_list.append([np.random.choice(np.arange(ss[ndx],ee[ndx])), ndx])
    to_do_list.append([np.random.choice(np.arange(ss[ndx],ee[ndx])), ndx])
    to_do_list.append([rand_fr, rand_tgt])

cap = movies.Movie(mov_file)
trx_dict = apt.get_trx_info(out_file, conf1, cap.get_n_frames())
trx = trx_dict['trx']
conf1.batch_size = len(to_do_list)
conf1.imsz = (256, 256)
conf1.trx_align_theta = True
ims = apt.create_batch_ims(to_do_list, conf1, cap, False, trx, None)

dat = []
for ix in range(0, len(to_do_list), 3):
    dat.append(ims[ix:(ix + 3)])
cap.close()

# pt.show_stack(np.concatenate([dat[x] for x in np.random.choice(len(dat),10)],0),10,3,'gray')
##
import torch
import torchvision.models.resnet as resnet
from torch import optim
import tqdm
import torch.nn.functional as F
import PoseTools

class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """

    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim = True)
        loss_contrastive = torch.mean((1-label) * torch.pow(euclidean_distance, 2) + (label) * torch.pow(torch.clamp(self.margin - euclidean_distance, min=0.0), 2))

        return loss_contrastive


loss_history = []
net = resnet.resnet18(pretrained=True)
net.fc = torch.nn.Linear(in_features=512,out_features=5,bias=True)
net = net.cuda()
criterion = ContrastiveLoss()
optimizer = optim.Adam(net.parameters(),lr = 0.00005 )
n_iters = 5000
bsize = 4
dummy_locs = np.ones([bsize,2,2])*ims.shape[1]/2


all_val = []
all_train = []
for epoch in tqdm.tqdm(range(n_iters)):
    cur_d = []
    for bndx in range(bsize):
        curx = np.random.choice(len(dat))
        cur_d.append((dat[curx]))
    curims = np.concatenate(cur_d,0)
    if curims.shape[3] ==1:
        curims = np.tile(curims,[1,1,1,3])
    zz,_ = PoseTools.preprocess_ims(curims,dummy_locs,conf1,True,1)
    zz = np.reshape(zz,(-1,3,)+zz.shape[1:])
    zz = zz.transpose([1,0,4,2,3])
    zz = torch.tensor(zz,dtype=torch.float)
    img0, img1 , img2 = zz

    img0, img1 , img2 = img0.cuda(), img1.cuda() , img2.cuda()
    optimizer.zero_grad()
    output1,output2,output3 = map(net,[img0,img1,img2])
    l1 = criterion(output1,output2,0)
    l2 = criterion(output1,output3,1)
    l3 = criterion(output2,output3,1)
    loss_contrastive = l1+(l2+l3)/2
    loss_contrastive.backward()
    optimizer.step()

    loss_history.append(loss_contrastive.item())

##

# trk1 = lnk.link(pred_locs, do_merge_close=False)
# trk1.save(out_file,'tracklet')
trk1 = TrkFile.Trk(out_file)
n_per_trk = 15

cap = movies.Movie(mov_file)
ss, ee = trk1.get_startendframes()
trx_dict = apt.get_trx_info(out_file, conf1, cap.get_n_frames())
trx = trx_dict['trx']
conf1.batch_size = n_per_trk
conf1.imsz = (224, 224)
conf1.trx_align_theta = True
dummy_locs = np.ones([n_per_trk,2,2])*ims.shape[1]/2
preds = []
all_ims = []
for ix in range(trk1.ntargets):
    to_do_list = []
    for cc in range(n_per_trk):
        ndx = np.random.choice( np.arange(ss[ix],ee[ix]+1))
        to_do_list.append([ndx,ix],)

    curims = apt.create_batch_ims(to_do_list, conf1, cap, False, trx, None)
    all_ims.append(curims)
    if curims.shape[3] ==1:
        curims = np.tile(curims,[1,1,1,3])
    zz,_ = PoseTools.preprocess_ims(curims,dummy_locs,conf1,False,1)
    zz = zz.transpose([0,3,1,2])
    zz = torch.tensor(zz,dtype=torch.float).cuda()
    with torch.no_grad():
        oo = net(zz).cpu().numpy()
    preds.append(oo)

##
trk = trk1.copy()
trk.convert2dense()

rr = np.array(preds)
thres = 1.
assigned_ids = np.ones(rr.shape[0])*-1
to_remove = []

for xx in range(rr.shape[0]):
    if xx in to_remove:
        continue
    dd = np.linalg.norm(rr[xx,None,...]-rr[:,:,None],axis=-1)
    dd = dd.reshape([dd.shape[0],-1])
    dd = np.percentile(dd,70,axis=-1)
    # dd = np.linalg.norm(rr[xx:xx+1,...]-rr,axis=-1)/np.sqrt(n_per_trk)
    close_ids = np.where(dd<thres)[0]
    for cid in close_ids:
        if cid<=xx:
            continue
        if cid in to_remove:
            print(f'Not joining trajectory {cid} to {xx} (dist={dd[cid]}) because it was joined to {assigned_ids[cid]}')
        elif  (ss[xx]<=ss[cid]<=ee[xx]) or (ss[xx]<=ee[cid]<=ee[xx]):
            print(f'Range doesnt match for {xx} and {cid} (dist={dd[cid]}). Not joining')
        else:
            trk.pTrk[...,ss[cid]:ee[cid],xx] = trk.pTrk[...,ss[cid]:ee[cid],cid]
            to_remove.append(cid)
            assigned_ids[cid] = xx

trk.pTrk = np.delete(trk.pTrk,to_remove,-1)
for k in trk.trkFields:
    if trk.__dict__[k] is not None:
        trk.__dict__[k] = np.delete(trk.__dict__[k], to_remove, -1)
trk.ntargets = trk.ntargets-len(to_remove)




## New linking code

import tqdm
import scipy.optimize as opt

def show_fr(fr,n):
    plt.figure(33)
    plt.cla()
    cc = pt.get_cmap(n)
    for ndx in range(n):
        mdskl(pred_locs[fr+ndx,:,:2,:],((0,1),),cc=cc[ndx])

def show_frs(zz,n,mm1):
    f,ax = plt.subplots(8,8)
    ax = ax.flatten()
    cc = pt.get_cmap(n)
    for a in ax:
        fr = np.random.choice(zz)
        for ndx in range(n):
            mdskl(pred_locs[fr+ndx,:,:2,:],((0,1),),cc=cc[ndx],ax=a)
        a.set_title(f'{fr},{mm1[fr,0]:.0f},{mm1[fr,1]:.0f}')


def get_min2(dd):
    ddc = dd.copy()
    ddc[np.isnan(ddc)] = np.inf
    ii1 = np.nanmin(ddc,axis=-2)
    idx = np.nanargmin(ddc,axis=-2)
    idx1 = np.arange(idx.shape[0])
    idx2 = np.arange(idx.shape[1])
    ddc[idx1[:,None],idx,idx2[None,:]] = np.inf
    ii2 = np.nanmin(ddc,axis=-1)
    return ii1,ii2, idx


def do_join(curd,x,tr,f):
    curd = curd.copy()
    join = False
    id1, m1, n1 = [None,None,None]
    if ~np.all(np.isnan(curd[:, x])):
        id1 = np.nanargmin(curd[:, x])
        m1 = curd[id1, x]
        curd[id1, x] = np.nan
        if np.all(np.isnan(curd[:, x])):
            # if only one detection was valid in previous frame, then connect only if the previous frames detection is far from current frame's other detection.
            if np.all(np.isnan(curd[id, :])):
                # but there is also only one detection in current frame. In that case join the two under a slightly stricter condition.
                if m1 < tr * 0.8:
                    n1 = np.inf
                else:
                    n1 = 0
            else:
                n1 = np.nanmin(curd[id, :])
        else:
            n1 = np.nanmin(curd[:, x])

        join = (m1 <= tr) & ( (n1 / m1) >= f)

    return join,id1,m1,n1


trk = TrkFile.Trk(trk_file)
pred_locs,T0 = trk.getfull()
pred_locs = np.transpose(pred_locs,[2,3,0,1])

dd = np.nanmean(np.sum(np.abs(pred_locs[1:,None,...]-pred_locs[:-1,:,None,...]),axis=-1),axis=-1)
# dd[t,i,j] has distance from detection i in frame t to detection j in frame t+1
mm1,mx1, ix1 = get_min2(dd)

dd1 = np.linalg.norm(pred_locs[2:,None,...]-pred_locs[:-2,:,None,...],axis=-1).sum(-1)
# dd1[t,i,j] has distance from detection i in frame t to detection j in frame t+2
mm2,mx2,ix2 = get_min2(dd1)

dd2 = np.linalg.norm(pred_locs[3:,None,...]-pred_locs[:-3,:,None,...],axis=-1).sum(-1)
# dd2[t,i,j] has distance from detection i in frame t to detection j in frame t+3
mm3,mx3,ix3 = get_min2(dd2)

tr1 = np.nanpercentile(mm1,95)
breaks1 = ((mx1/mm1)<2) | (mm1>3*tr1)
breaks1 = breaks1
fixed2 = ((mx2/mm2)>2) & (mm2<4.5*tr1)
fixed2 = fixed2
fixed3 = ((mx3/mm3)>2) & (mm3<6*tr1)
mint=10

ids = np.ones(pred_locs.shape[:2])*np.nan
valid = np.any(~np.isnan(pred_locs),axis=(2,3))
ids[0,valid[0]] = np.arange(valid[0].sum())
maxid = valid[0].sum()
info = np.ones([dd.shape[0],dd.shape[1],4])*np.nan
for t in tqdm.tqdm(range(dd.shape[0])):
    vprev = np.where(valid[t])[0]
    vcur = np.where(valid[t+1])[0]
    C = dd[t,vprev,vcur]
    if len(vprev) ==1: C = C[None,...]
    if len(vcur) ==1: C= C[None,...]


    for x in range(dd.shape[1]):
        if ~valid[t,x]: continue
        join,curid,m1,n1 =  do_join(dd[t],x,3*tr1,2)
        if join:
            ids[t+1,x] = ids[t,curid]
            info[t,x] = [0,curid,m1,n1]
        elif t>0:
            join, curid1,m2,n2 = do_join(dd1[t-1],x,4.5*tr1,2)
            if join:
                ids[t+1,x] = ids[t-1,curid1]
                info[t, x] = [1, curid2, m2, n2]
            elif t>1:
                join,curid2,m3,n3 = do_join(dd2[t-2],x,6*tr1,2)
                if join:
                    ids[t+1,x] = ids[t-2,curid2]
                    info[t, x] = [2, curid2, m3, n3]
        if not join:
            ids[t+1,x] = maxid
            maxid+=1
            info[t,x,0] = 3

nts = maxid
maxid = 0
sf = []
ef = []
for ii in range(nts):
    curix = np.where(ids==ii)[0]
    if len(curix)<mint:
        ids[ids==ii] = np.nan
    else:
        ids[ids==ii] = maxid
        maxid+=1
        sf.append(np.min(curix))
        ef.append(np.max(curix)+1)

ef = np.array(ef)
tt1 = TrkFile.Trk(trk_file)
ss1,ee1 = tt1.get_startendframes()
ids_t = TrkFile.Tracklet(defaultval=-1,size=(1,pred_locs.shape[1],pred_locs.shape[0]))
ids_t.allocate((1,), ss1 , ee1)
for ndx in range(tt1.ntargets):
    for itgt in range(maxid):
        ww = np.where(ids[:,ndx]==itgt)[0]
        assert np.min(ww)>=ss1[ndx]-tt1.T0,'This should not happend'
        ids_t.data[ndx][0,ww-ss1[ndx]-tt1.T0] = itgt
tt1.apply_ids(ids_t)
tt1.save(out_file,'tracklet')


## ID tracker data.

import h5py
import torch
from torchvision import models
from torch import optim
import copy
import logging
from tqdm import tqdm
import PoseTools
import torch.nn.functional as F
import cv2
from tqdm import tqdm

datfile = '/groups/branson/bransonlab/mayank/data/idtracker/CARP184_18819_52.h5'
ims = h5py.File(datfile,'r')['images']

n_ex = 10000
n_iters = 12000

dat = []
n_ind = ims.shape[1]
n_fr = ims.shape[0]
# r_sz = 52*3
# pad_amt = int(np.round( (r_sz+r_sz/4)/32)*16-r_sz//2)
r_sz = 52
pad_amt = 0

info = []
rsz_fn = lambda x: cv2.resize(x,(r_sz,r_sz),interpolation=cv2.INTER_CUBIC)[...,None]
for ix in tqdm(range(n_ex*2)):
    ex_id = np.random.randint(ims.shape[1])
    fr1 = np.random.randint(n_fr)
    im1 = ims[fr1,ex_id]
    im1 = rsz_fn(im1)
    # if np.random.rand()<0.5:
    #     im1 = np.rot90(im1,2)
    fr2 = np.random.randint(n_fr)
    im2 = ims[fr2,ex_id]
    im2 = rsz_fn(im2)
    l1 = list(range(n_ind))
    l1.pop(ex_id)
    ex_id2 = np.random.choice(l1)
    fr_ex = np.random.randint(n_fr)
    im3 = ims[fr_ex,ex_id2]
    im3 = rsz_fn(im3)
    im_a = np.array([im1,im2,im3])
    im_a = np.pad(im_a, [(0, 0), (pad_amt, pad_amt), (pad_amt, pad_amt), (0, 0)])
    dat.append(im_a)
    info.append([ex_id,fr1,fr2,ex_id2,fr_ex])

all_dat = dat
val_dat = dat[n_ex:]
dat = dat[:n_ex]

from poseConfig import conf
conf.trx_align_theta = False
##

class ContrastiveLoss(torch.nn.Module):
    """
    Contrastive loss function.
    Based on: http://yann.lecun.com/exdb/publis/pdf/hadsell-chopra-lecun-06.pdf
    """

    def __init__(self, margin=2.0):
        super(ContrastiveLoss, self).__init__()
        self.margin = margin

    def forward(self, output1, output2, label):
        euclidean_distance = F.pairwise_distance(output1, output2, keepdim=True)
        loss_contrastive = torch.sum((1 - label) * torch.pow(euclidean_distance, 2) + (label) * torch.pow(
            torch.clamp(self.margin - euclidean_distance, min=0.0), 2))

        return loss_contrastive

i_sz = dat[0].shape[1]
loss_history = []


from torchvision.models import resnet

# o_sz = i_sz // 32
# assert i_sz % 32 == 0, 'Images for ID tracking should be multiple of 32'
net = models.resnet.resnet18(pretrained=False)
# net = ResNet_mine(resnet.BasicBlock,[2,2,2,2])
# net.avgpool = torch.nn.Identity()
net.fc = torch.nn.Linear(in_features=512, out_features=32, bias=True)


#
# o_sz = i_sz//4
# net = torch.nn.Sequential(
# torch.nn.Conv2d(3,32,5,padding=2),
# #torch.nn.BatchNorm2d(32),
# torch.nn.ReLU(),
# torch.nn.MaxPool2d((2,2),stride=2),
# torch.nn.Conv2d(32,64,(5,5),padding=2),
# #torch.nn.BatchNorm2d(64),
# torch.nn.ReLU(),
# torch.nn.MaxPool2d((2,2),stride=2),
# torch.nn.Conv2d(64,100,(5,5),padding=2),
# #torch.nn.BatchNorm2d(100),
# torch.nn.ReLU(),
# torch.nn.Flatten(start_dim=1),
# torch.nn.Linear(in_features=100*o_sz*o_sz,out_features=100,bias=True),
# torch.nn.ReLU(),
# torch.nn.Linear(in_features=100,out_features=32,bias=True)
# )


net = net.cuda()
# optimizer = optim.Adam([{'params':p_list1},{'params':p_list2,'lr':0.0001}], lr=0.0005) #, lr=0.00005) #
optimizer = optim.Adam(net.parameters(),lr=0.0001) #, lr=0.00005) #
# optimizer = optim.SGD(net.parameters(), lr=0.005) #, lr=0.00005) #

criterion = ContrastiveLoss()

bsize = 64
dummy_locs = np.ones([bsize, 2, 2]) * ims.shape[1] / 2
confd = copy.deepcopy(conf)
if confd.trx_align_theta:
    confd.rrange = 15.
else:
    confd.rrange = 180.
confd.trange = min(dat[0].shape[1:3])/10
confd.horzFlip = False
confd.vertFlip = False
confd.scale_factor_range = 1.
confd.brange = [-0.05,0.05]
confd.crange = [0.95,1.05]
#  confd.rrange = 0.
#  confd.trange = 0

logging.info('Training ID network ...')

is_hard = np.ones(len(dat))>0.5

#
ag = []
store_grads = False
for epoch in tqdm(range(n_iters)):

    # if (epoch%1000 == 0) and (epoch>0):
        # plt.plot(loss_history)
    #   is_hard = np.ones(len(dat)) > 0.5
    #   net = net.eval()
    #   for curx in range(len(dat)):
    #     dd = dat[curx]
    #     curims = dd
    #     if curims.shape[3] == 1:
    #       curims = np.tile(curims, [1, 1, 1, 3])
    #     #zz, _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, False, 1,interp_method=cv2.INTER_CUBIC)
    #     zz = np.array(curims)
    #     zz = zz.astype('float32')
    #     zz = zz.transpose([ 0, 3, 1, 2])
    #     zz = torch.tensor(zz, dtype=torch.float).cuda()
    #     zz = zz/255.-0.5
    #     oo = net(zz)
    #     d_all = F.pdist(oo).detach().cpu().numpy()
    #     if d_all[0]<(d_all[1:].min()-0.5):
    #       is_hard[curx] = False
    #   tqdm.write(f'Selecting {np.count_nonzero(is_hard)} hard samples for training')

    cur_d = []
    for bndx in range(bsize):
      curx = np.random.choice(np.where(is_hard)[0])
      if np.random.rand()<0.5:
        dd = dat[curx]
      else:
        dd =np.rot90(dat[curx],k=2)
      cur_d.append(dd)

    curims = np.concatenate(cur_d, 0)
    if curims.shape[3] == 1:
      curims = np.tile(curims, [1, 1, 1, 3])
    # zz, _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, False, 1, interp_method=cv2.INTER_CUBIC)
    zz = np.array(curims)
    zz = zz.astype('float32')
    zz = np.reshape(zz, (-1, 3,) + zz.shape[1:])
    zz = zz.transpose([1, 0, 4, 2, 3])
    zz = torch.tensor(zz, dtype=torch.float).cuda()
    zz = zz / 255. - 0.5


    img0, img1, img2 = zz
    net.train()
    optimizer.zero_grad()
    wts = []
    for k in net.parameters():
        wts.append(k.data.cpu().numpy())

    output1, output2, output3 = map(net, [img0, img1, img2])
    l1 = criterion(output1, output2, 0)
    l2 = criterion(output1, output3, 1)
    l3 = criterion(output2, output3, 1)
    loss_contrastive = l1 + l2 + l3
    loss_contrastive.backward()
    #torch.nn.utils.clip_grad_value_(net.parameters(),0.5)
    optimizer.step()
    cg = []
    for w1,k in zip(wts,net.parameters()):
        dw = w1 - k.data.cpu().numpy()
        l1 = np.linalg.norm(w1)
        dl = np.linalg.norm(dw)
        cg.append([l1,dl])
    ag.append(cg)

    loss_history.append(loss_contrastive.item())

net.eval()
# Test the trained nework on train + validation
sc = []
for d in all_dat[::10]:
    ii, _ = PoseTools.preprocess_ims(d,dummy_locs,confd,False,1)
    ii = ii.transpose([0, 3, 1, 2])
    ii = np.tile(ii,[1,3,1,1])
    ii = ii/255-0.5
    ii = torch.tensor(ii, dtype=torch.float)
    with torch.no_grad():
        oo = net(ii.cuda())
    sc.append(oo.cpu().numpy())

vv = np.array(sc)
dd = np.linalg.norm(vv[:,None]-vv[:,:,None],axis=-1)
dd = dd.reshape([-1,9])
dd = dd[:,[1,2,5]]

zz_min = dd[:,1:].min(axis=1)-dd[:,0]
zz_mean = dd[:,1:].mean(axis=1)-dd[:,0]
#plt.hist(zz_min)
print([np.count_nonzero(zz_min[1000:]<0),np.count_nonzero(zz_min[:1000]<0)])

## Try out original idtracker network.

import h5py
import torch
from torchvision.models import resnet
from torch import optim
import copy
import logging
from tqdm import tqdm
import PoseTools
import torch.nn.functional as F
import cv2

datfile = '/groups/branson/bransonlab/mayank/data/idtracker/CARP184_18819_52.h5'
ims = h5py.File(datfile,'r')['images']
n_ind = ims.shape[1]

n_ex = 3000*n_ind
n_iters = 150000

dat = []
n_fr = ims.shape[0]
# r_sz = 52*3
# pad_amt = int(np.round( (r_sz+r_sz/4)/32)*16-r_sz//2)
r_sz = 52
pad_amt = 0

info = []
rsz_fn = lambda x: cv2.resize(x,(r_sz,r_sz),interpolation=cv2.INTER_CUBIC)[...,None]
for ix in range(n_ex*2):
    fr_ex = np.random.randint(n_fr)
    ex_id = np.random.randint(n_ind)
    im_a = ims[fr_ex,ex_id]
    dat.append(im_a)
    info.append([fr_ex,ex_id])

all_dat = dat
val_dat = dat[n_ex:]
dat = dat[:n_ex]
all_lbls = np.array(info)[:,1]
train_lbl = all_lbls[:n_ex]
val_lbl = all_lbls[n_ex:]


from poseConfig import conf
conf.trx_align_theta = False

##
i_sz = dat[0].shape[1]
loss_history = []

o_sz = i_sz//4
net = torch.nn.Sequential(
torch.nn.Conv2d(3,16,5,padding=2),
torch.nn.ReLU(),
torch.nn.MaxPool2d((3,3),stride=2,padding=1),
torch.nn.Conv2d(16,64,(5,5),padding=2),
torch.nn.ReLU(),
torch.nn.MaxPool2d((3,3),stride=2,padding=1),
torch.nn.Conv2d(64,100,(3,3),padding=1),
torch.nn.ReLU(),
torch.nn.Flatten(start_dim=1),
torch.nn.Linear(in_features=100*o_sz*o_sz,out_features=512,bias=True),
torch.nn.ReLU(),
torch.nn.Linear(in_features=512,out_features=n_ind,bias=True)
)

# from torchvision import models
# net = models.resnet.resnet18(pretrained=True)
# net.fc = torch.nn.Linear(in_features=512, out_features=n_ind, bias=True)

net = net.cuda()
criterion = torch.nn.CrossEntropyLoss(reduction='mean')
optimizer = optim.SGD(net.parameters(), lr=0.005) #, lr=0.00005) #
# optimizer = optim.Adam(net.parameters(), lr=0.0001) #, lr=0.00005) #

bsize = 50
dummy_locs = np.ones([bsize, 2, 2]) * ims.shape[1] / 2
confd = copy.deepcopy(conf)
if confd.trx_align_theta:
    confd.rrange = 15.
else:
    confd.rrange = 180.
confd.trange = min(dat[0].shape[1:3])/10
confd.horzFlip = False
confd.vertFlip = False
confd.scale_factor_range = 1.
confd.brange = [-0.05,0.05]
confd.crange = [0.95,1.05]
#  confd.rrange = 0.
#  confd.trange = 0

logging.info('Training ID network ...')
net.train()
for epoch in tqdm(range(n_iters)):
    cur_d = []
    cur_l = []
    for bndx in range(bsize):
      curx = np.random.choice(len(dat))
      if np.random.rand()<0.5:
          ii = dat[curx]
      else:
          ii = np.rot90(dat[curx],2)
      cur_d.append(ii)
      cur_l.append(train_lbl[curx])
    curims = np.array(cur_d)
    curl = torch.tensor(np.array(cur_l),dtype=torch.long).cuda()
    if curims.shape[3] == 1:
      curims = np.tile(curims, [1, 1, 1, 3])
#    zz, _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, True, 1,interp_method=cv2.INTER_CUBIC)
    zz = curims.transpose([0, 3, 1, 2])
    zz = torch.tensor(zz, dtype=torch.float)
    zz = zz/255.-0.5
    zz = zz.cuda()

    optimizer.zero_grad()
    output= net(zz)

    loss = criterion(output,curl)
    loss.backward()
    optimizer.step()

    loss_history.append(loss.item())

net.eval()
val_out = []
for cur_d in val_dat:
    curims = np.array(cur_d)[None,...]
    if curims.shape[3] == 1:
      curims = np.tile(curims, [1, 1, 1, 3])
    #    zz,  _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, True, 1,interp_method=cv2.INTER_CUBIC)
    zz = curims.transpose([0, 3, 1, 2])
    zz = torch.tensor(zz, dtype=torch.float)
    zz = zz/255.-0.5
    zz = zz.cuda()

    with torch.no_grad():
        output= net(zz)
    val_out.append(output.detach().cpu().numpy())

val_out = np.array(val_out)[:,0]
gg = np.argmax(val_out,axis=1)
np.count_nonzero(gg==val_lbl)


## Stitching id tracker tracklets

import h5py
import torch
from torchvision import models
from torch import optim
import copy
import logging
from tqdm import tqdm
import PoseTools
import torch.nn.functional as F
import cv2
from tqdm import tqdm
import TrkFile

decay = 100

datfile = '/groups/branson/bransonlab/mayank/data/idtracker/CARP184_18819_52.h5'
ims = h5py.File(datfile,'r')['images']
ims = ims[:5000]

n_fr = ims.shape[0]
n_id = ims.shape[1]
locs = np.zeros([2,2,n_fr,n_id])
ts = np.ones_like(locs[:,0])
tag = np.zeros_like(ts).astype('bool')

trk = TrkFile.Trk(p=locs,pTrkTS=ts,pTrkTag=tag)

ids = TrkFile.Tracklet(defaultval=-1, size=(1, trk.ntargets, n_fr))
[sf, ef] = trk.get_startendframes()
ids.allocate((1,), sf, ef)

cur_starts = sf
max_id = 0
idx_map = []

while np.any(cur_starts<ef):
    int_size = np.round(np.random.exponential(decay)).astype('int')
    if int_size < 5:
        continue
    idx = np.random.choice(np.where(cur_starts<ef)[0])
    st = cur_starts[idx]
    en = min(ef[idx]+1,st+int_size)
    ids.settargetframe(np.ones([en-st,])*max_id,idx,range(st,en))
    idx_map.append(idx)
    max_id += 1
    cur_starts[idx] += int_size

_,ids = ids.unique()
trk.apply_ids(ids)

##

imsp = np.pad(ims,[[0,0],[0,0],[20,20],[20,20],[0,0]])
si, ei = trk.get_startendframes()

n_trn = 10000
dat = []
for i in range(n_trn):

    idx = np.random.choice(trk.ntargets)
    idx_orig = idx_map[idx]
    f1 = np.random.choice(range(si[idx],ei[idx]))
    f2 = np.random.choice(range(si[idx],ei[idx]))
    f_other = np.random.choice(range(si[idx],ei[idx]))
    idx_other = np.random.choice(list(set(range(n_id)) - set([idx_orig, ])))
    im_cur = np.array([imsp[f1,idx_orig],imsp[f2,idx_orig],imsp[f_other,idx_other]])
    dat.append(im_cur)

##
import link_trajectories as lnk
from poseConfig import conf
conf.trx_align_theta = False
net = lnk.train_id_classifier(dat,conf)
net.eval()

##
for ix in tqdm(range(trk.ntargets)):
    to_do_list = []
    for cc in range(n_per_trk):
        ndx = np.random.choice(np.arange(ss[ix], ee[ix] + 1))
        to_do_list.append([ndx, ix], )

    curims = apt.create_batch_ims(to_do_list, conf, cap, False, trx, None, use_bsize=False)
    all_ims.append(curims)
    if curims.shape[3] == 1:
        curims = np.tile(curims, [1, 1, 1, 3])
    zz, _ = PoseTools.preprocess_ims(curims, dummy_locs, conf, False, 1)
    zz = zz.transpose([0, 3, 1, 2])
    zz = torch.tensor(zz, dtype=torch.float).cuda()
    zz = zz / 255. - 0.5
    with torch.no_grad():
        oo = net(zz).cpu().numpy()
    preds.append(oo)

cap.close()

# Now stitch the tracklets based on their identity
trk.convert2dense()

rr = np.array(preds)
thres = 1.
assigned_ids = np.ones(rr.shape[0]) * -1
to_remove = []

logging.info('Stitching tracklets based on identity ...')
for xx in range(rr.shape[0]):
    if xx in to_remove:
        continue
    dd = np.linalg.norm(rr[xx, None, ...] - rr[:, :, None], axis=-1)
    dd = dd.reshape([dd.shape[0], -1])
    dd = np.percentile(dd, 70, axis=-1)
    # Find distance between all the patches of current tracklet to other tracklets. Match the tracklets if at least 70% of distances are less than the threshold

    close_ids = np.where(dd < thres)[0]
    for cid in close_ids:
        if cid <= xx:
            continue
        if cid in to_remove:
            print(f'Not joining trajectory {cid} to {xx} (dist={dd[cid]}) because it was joined to {assigned_ids[cid]}')
        elif (ss[xx] <= ss[cid] <= ee[xx]) or (ss[xx] <= ee[cid] <= ee[xx]):
            # Don't join if there is an overlap. If Id classifier is good, this shouldn't happen, but can happen in cases when the two animals overlap heavily and the ID classifier doesn't know what to do
            print(f'Range doesnt match for {xx} and {cid} (dist={dd[cid]}). Not joining')
        else:
            trk.pTrk[..., ss[cid]:ee[cid], xx] = trk.pTrk[..., ss[cid]:ee[cid], cid]
            to_remove.append(cid)
            assigned_ids[cid] = xx
