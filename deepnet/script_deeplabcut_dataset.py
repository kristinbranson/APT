import ap36_train as a36
import glob
import re
from reuse import *
import cv2

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data'

animal = 'horse10'

nets = [
        ['mdn_joint_fpn','mdn',{}],
#        ['mdn_joint_fpn','mdn_hrnet',{'mdn_use_hrnet':True}],
        ['mmpose','hrnet',{'mmpose_net':'hrnet'}],
#        ['mmpose','hrnet_aptaug',{'mmpose_net':'hrnet','mmpose_use_apt_augmentation':True}],
         ['mmpose','mspn',{'mmpose_net':'mspn'}],
        ['mmpose','hrformer',{'mmpose_net':'hrformer'}],
        ['deeplabcut','deeplabcut',{}],
        ]


## create datasets for each animal
from copy import deepcopy
import json
from poseConfig import conf as in_conf

cura = animal
for split in range(1,4):
    # json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations_train.json'
    # test_json = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations_test.json'
    # from https://mmpose.readthedocs.io/en/latest/dataset_zoo/2d_animal_keypoint.html#horse-10
    json_file = f'/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data/horse10/annotations/horse10-train-split{split}.json'
    test_json = f'/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data/horse10/annotations/horse10-test-split{split}.json'
    im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'


    for ttype,jfile in [['train',json_file],['test',test_json]]:
        V = pt.json_load(jfile)
        for idx,vv in enumerate(V['annotations']):
            im = cv2.imread(f'{im_dir}/{V["images"][idx]["file_name"]}')
            vv['keypoints'][2::3] = (np.array(vv['keypoints'][2::3]) * 2).tolist()
            vv['bbox'] = [0,0,im.shape[1],im.shape[0]]

        n_train = len(V['annotations'])
        npts = len(V['annotations'][0]['keypoints'])//3
        n_steps = 180000
        exp_dir = f'{bdir}/{cura}/split{split}'
        os.makedirs(exp_dir,exist_ok=True)
        ct = json_file.split('_')[-1].split('.')[0]
        bbox_json  = f'{exp_dir}/{ttype}_bbox.json'
        with open(bbox_json,'w') as fid:
            json.dump(V,fid)

        conf = deepcopy(in_conf)
        imsz = [324, 576]
        conf.imsz = imsz
        conf.save_step = 5000
        conf.maxckpt = 2
        conf.expname = f'dlc_{cura}'
        conf.coco_im_dir = im_dir
        conf.db_format = 'coco'
        conf.cachedir = exp_dir
        conf.dl_steps = n_steps
        conf.n_classes = npts
        conf.ht_pts = [2, 4]
        conf.is_multi = False
        conf.horz_flip = False
        conf.predict_occluded = True
        conf.scale_factor_range = 1.5
        conf.rrange = 45
        conf.trange = 50
        conf.flipLandmarkMatches = {}
        conf.multi_scale_by_bbox = True
        conf.trx_align_theta = False
        conf.multi_loss_mask = False
        conf.check_bounds_distort = False
        conf.op_affinity_graph = []
        conf.multi_pad = 1.

        a36.create_dataset_sa(conf,im_dir,bbox_json,ttype,force=False,pad=0)

        if False:
            vv = os.path.join(conf.cachedir,'test_TF.json')
            vv = pt.json_load(vv)
            ex = np.random.choice(len(vv['images']))
            im = cv2.imread(vv['images'][ex]['file_name'])
            pts = np.array(vv['annotations'][ex]['keypoints']).reshape(-1,3)
            plt.figure()
            plt.imshow(im)
            plt.scatter(pts[:,0],pts[:,1],c='r')

## create dlc dataset
import imageio

def deepcut_outfn(data, outdir, count, fis, save_data):
    # pass count as array to pass it by reference.
    if conf.img_dim == 1:
        im = data['im'][:, :, 0]
    else:
        im = data['im']
    img_name = os.path.join(outdir, 'img_{:06d}.png'.format(count[0]))
    imageio.imwrite(img_name, im)
    locs = data['locs']
    bp = conf.n_classes
    for b in range(bp):
        fis[b].write('{}\t{}\t{}\n'.format(count[0], locs[b, 0], locs[b, 1]))
    mod_locs = np.insert(np.array(locs), 0, range(bp), axis=1)
    save_data.append([[img_name], [(3,) + im.shape], [[mod_locs]]])
    count[0] += 1

def deepcut_new_outfn(data, outdir, count, fis, save_data):
    # pass count as array to pass it by reference.
    if conf.img_dim == 1:
        im = data['im'][:, :, 0]
    else:
        im = data['im']
    img_name = os.path.join(outdir, 'img_{:06d}.png'.format(count[0]))
    # imageio.imwrite(img_name, im)
    locs = data['locs']
    bp = conf.n_classes
    for b in range(bp):
        fis[b].write('{}\t{}\t{}\n'.format(count[0], locs[b, 0], locs[b, 1]))
    mod_locs = np.insert(np.array(locs), 0, range(bp), axis=1)
    save_data.append({'image': img_name, 'joints': mod_locs,'size':np.array((1,)+im.shape)})
    count[0] += 1

bparts = ['part_{}'.format(i) for i in range(22)]
train_count = [0]
train_dir = os.path.join(conf.cachedir, 'train_dlc')
if not os.path.exists(train_dir):
    os.mkdir(train_dir)
train_fis = [open(os.path.join(train_dir, b + '.csv'), 'w') for b in bparts]
train_data = []
train_new_data = []
for ndx in range(conf.n_classes):
    train_fis[ndx].write('\tX\tY\n')

if not os.path.exists(train_dir):
    os.mkdir(train_dir)

def train_out_fn(data):
    # deepcut_outfn(data, train_dir, train_count, train_fis, train_data)
    deepcut_new_outfn(data, train_dir, train_count, train_fis, train_new_data)


V = pt.json_load(os.path.join(conf.cachedir,'train_TF.json'))
for idx,vv in enumerate(V['annotations']):
    cur_frame = cv2.imread(V["images"][idx]["file_name"], cv2.COLOR_BGR2RGB)
    locs = np.array(vv['keypoints']).reshape(-1,3)[:,:2]
    cur_occ = np.array(vv['keypoints']).reshape(-1,3)[:,2]
    data_out = {'im': cur_frame, 'locs': locs, 'info': [0,0,idx], 'occ': cur_occ}
    train_out_fn(data_out)

import pickle
with open(os.path.join(conf.cachedir, 'train_data.p'), 'wb') as f:
    qq = np.empty([1, len(train_data)], object)
    for i in range(len(train_data)):
        qq[0, i] = train_data[i]
    pickle.dump(qq, f, protocol=2)

with open(os.path.join(conf.cachedir, 'train_data.pickle'), 'wb') as f:
    pickle.dump(train_new_data, f, protocol=2)

[f.close() for f in train_fis]


##

n_steps = 30000
from poseConfig import conf as in_conf
from copy import deepcopy


for net in nets:

    for split in range(1,4):
        exp_dir = f'{bdir}/{animal}/split{split}/'

        conf = deepcopy(in_conf)
        imsz = [324, 576]
        conf.imsz = imsz
        conf.save_step = 5000
        conf.maxckpt = 2
        conf.expname = f'dlc_{animal}'
        conf.coco_im_dir = ''
        conf.db_format = 'coco'
        conf.cachedir = exp_dir
        conf.dl_steps = n_steps
        conf.n_classes = 22
        conf.ht_pts = [2, 4]
        conf.is_multi = False
        conf.horz_flip = False
        conf.predict_occluded = True
        conf.scale_factor_range = 1.5
        conf.rrange = 45
        conf.trange = 50
        conf.flipLandmarkMatches = {}
        conf.multi_scale_by_bbox = True
        conf.trx_align_theta = False
        conf.multi_loss_mask = False
        conf.check_bounds_distort = False
        conf.batch_size = 16
        conf.op_affinity_graph = []

        for kk,vv in net[2].items():
            setattr(conf,kk,vv)

        a36.train_bsub(conf,net[0],net[1],net[1]+animal+str(split))


## train deepcut

import APT_interface as apt
import PoseTools as pt
import tensorflow as tf
tf.compat.v1.disable_eager_execution()
conf = pt.pickle_load('/groups/branson/home/kabram/del/tmp1k7hy5lv.pkl')['conf']
conf.dlc_override_dlsteps = True
import logging
logging.getLogger('tensorflow').disabled = True
logging.getLogger().setLevel('INFO')
cfg_dict = apt.create_dlc_cfg_dict(conf, 'deeplabcut')
dlc_steps = cfg_dict['dlc_train_steps'] if conf.dlc_override_dlsteps else None
cfg_dict['global_scale'] = 0.5
apt.deepcut_train(cfg_dict,
              displayiters=conf.display_step,
              saveiters=conf.save_step,
              maxiters=dlc_steps,
              max_to_keep=conf.maxckpt)


## get status of all animals


iters = []
exp_dir = f'{bdir}/{animal}'

for net in nets:
    exp_str = exp_dir+f'/{net[1]}'
    st = a36.get_status(net[1]+animal,exp_str)
    if (not st[0]) and st[2]<0:
        print(st)
    iters.append([st[2],net[1]])


## get results for all animals
sres = []
scale_d = {}
# read text file
with open('/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data/horse10/horse_scale.txt', 'r') as file:
    data = file.readlines()
    for line in data:
        scale_d[line.split()[0]] = float(line.split()[1])

# nose_pt = -4
# eye_pt = -9
nose_pt = 0
eye_pt = 1

d_nose_eye_all = []
p_nose_eye = []
for split in range(1,4):
    W = pt.json_load(f'/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data/horse10/annotations/horse10-test-split{split}.json')
    d_nose_eye = []
    for idx, vv in enumerate(W['images']):
        cura = vv['file_name'].split('/')[1]
        d_nose_eye.append(scale_d[cura])
        pts = W['annotations'][idx]['keypoints']
        pts = np.array(pts).reshape(-1, 3)
        p_nose_eye.append(np.linalg.norm(pts[nose_pt, :2] - pts[eye_pt, :2]))

    d_nose_eye_all.append(np.array(d_nose_eye))
    # p_nose_eye.append(np.array(p_nose_eye))

for net in nets:
    resa = []
    for split in range(1,4):
        exp_dir = f'{bdir}/{animal}/split{split}/'
        sigmas = [0.06,]*22
        tdata_str = exp_dir + f'/dlc_{animal}_mdn_traindata'
        V1 = pt.pickle_load(tdata_str)[1]
        if net[0] == 'deeplabcut':
            V1.batch_size = 1
            conf = V1
        else:
            tdata_str = exp_dir + f'/dlc_{animal}_{net[1]}_traindata'
            conf = pt.pickle_load(tdata_str)[1]
        perf = a36.compute_perf_sa(conf,net[0],exp_dir+'/test_TF.json',net[1],exp_dir,n_classes=22,sigmas=sigmas)
        resa.append([net[1],perf])

    jx = []
    for ndx,res in enumerate(resa):
        pck = np.nanmean(res[1][1]<d_nose_eye_all[ndx][:,None]*0.3,axis=0)
        res.append(pck)
        jx.append(res[1][1] / d_nose_eye_all[ndx][:, None])
    jx = np.concatenate(jx,axis=0)
    resa.append(np.nanmean(jx))
    sres.append(resa)


########################
### DLC MULTIANIMAL
########################

## Multi-animal

animals = ['fish-dlc-2021-05-07','marmoset-dlc-2021-05-07','pups-dlc-2021-03-24_pups','pups-dlc-2021-03-24_mouse','trimice-dlc-2021-06-22']
bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/dlc_data'

from poseConfig import conf as in_conf
from copy import deepcopy
from reuse import *

def create_conf(cura,exp_dir,npts,imsz,min_n,max_n):
    conf = deepcopy(in_conf)
    conf.imsz = imsz
    conf.save_step = 20000
    conf.maxckpt = 5
    conf.expname = f'dlc_{cura}'
    conf.coco_im_dir = ''
    conf.db_format = 'coco'
    conf.cachedir = exp_dir
    conf.n_classes = npts
    conf.ht_pts = [2, 4]
    conf.is_multi = True
    conf.horz_flip = False
    conf.predict_occluded = True
    conf.scale_factor_range = 1.5
    conf.rrange = 180
    conf.trange = min(conf.imsz)/10
    mm = [[0, 1], [5, 8], [6, 9], [7, 10], [11, 14], [12, 15], [13, 16]]
    fm = {}
    for m in mm:
        fm[f'{m[0]}'] = m[1]
        fm[f'{m[1]}'] = m[0]
    conf.flipLandmarkMatches = {}

    skel = [[1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [4, 6], [6, 7], [7, 8], [4, 9], [9, 10], [10, 11], [5, 12],
            [12, 13], [13, 14], [5, 15], [15, 16], [16, 17]]
    skel = apt.to_py(skel)
    conf.op_affinity_graph = []
    conf.multi_scale_by_bbox = True
    conf.trx_align_theta = False
    conf.multi_loss_mask = False
    conf.check_bounds_distort = True
    conf.batch_size = 16
    conf.dl_steps = 100000
    conf.mmpose_pad = 1.
    conf.multi_crop_ims = False
    conf.multi_loss_mask = False
    conf.multi_frame_sz = conf.imsz
    conf.min_n_animals = min_n
    conf.max_n_animals = max_n
    if cura == 'fish':
        conf.ht_pts = [0,3] # tip, peduncle
    elif cura == 'marmoset':
        conf.ht_pts = [0, 11] # Middle, Body3
    elif cura == 'mouse':
        conf.ht_pts = [9,4] # snout, tailbase
    elif cura == 'pup':
        conf.ht_pts = [1,2] # end1, end2
    elif cura == 'trimice':
        conf.ht_pts = [9,4] # snout, tailbase

    return conf


def get_counts(json_file):
    jfile = json_file
    V = pt.json_load(jfile)
    n_ims = len(V['images'])
    im_idx = [vv['id'] for vv in V['images']]

    counts = np.zeros(n_ims).astype(int)
    for vv in V['annotations']:
        counts[im_idx.index(vv['image_id'])] += 1
    min_n = np.min(counts)
    max_n = np.max(counts)
    return min_n,max_n

nets = [
        ['multi_mdn_joint_torch','grone',{},''],
        ['multi_mmpose','cid',{'mmpose_net':'cid'}],
        ['multi_mmpose_new','dekr',{'mmpose_net':'dekr'}],
        ['multi_mdn_joint_torch', 'grone_hrnet', {'mdn_use_hrnet': True}],
]

td_nets = [
    [['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'}],['mdn_joint_fpn','mdn_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False}]],
[['detect_mmdetect','frcnn',{'stage':'first','mmdetect_net':'frcnn'}],['mmpose','hrformer_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mmpose_net':'hrformer'}]],
# [['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'}],['mmpose','vitpose_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mmpose_net':'vitpose'}]],
      ]

aconf = {}
aconf['fish'] = {'horz_flip':True,'check_bounds_distort':False,'n_classes':5,'dl_steps':40000,'coco_classes':['fish','neg_box']}
aconf['marmoset'] = {'dl_steps':200000,'coco_classes':['marmoset','neg_box'],'multi_scale_by_bbox':True}
aconf['pup'] = {'dl_steps':40000*2,'batch_size':8,'coco_classes':['pup','neg_box']}
aconf['mouse'] = {'dl_steps':40000*2,'batch_size':8,'coco_classes':['mouse','neg_box']}
aconf['trimice'] = {'dl_steps':200000,'coco_classes':['mouse','neg_box']}


##################### END MA SETUP
###############################
###############################
## create bottom up datasets

import json
for animal in animals:

    if animal.startswith('pups'):
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
        if animal.endswith('mouse'):
            cura = 'mouse'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
        else:
            cura = 'pup'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
    else:
        cura = animal.split('-')[0]
        json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'

    jfile = json_file
    V = pt.json_load(jfile)
    n_ims = len(V['images'])
    n_train = len(V['annotations'])

    do_pad = False
    exp_dir = f'{bdir}/{cura}'
    os.makedirs(exp_dir,exist_ok=True)


    if cura == 'fish':
        selpts = [1, 3, 6, 8, 9]
        for aa in V['annotations']:
            px = np.array(aa['keypoints'][0::3])[selpts]
            py = np.array(aa['keypoints'][1::3])[selpts]
            po = np.array(aa['keypoints'][2::3])[selpts]
            aa['keypoints'] = np.concatenate([px[:, None], py[:, None], po[:, None]], axis=1).flatten().tolist()
        im = cv2.imread(f"{im_dir}/{V['images'][0]['file_name']}")
        final_sz = im.shape[:2]

    elif cura == 'marmoset':
        do_pad = True
        final_sz = [608,640]
        out_dir = os.path.join(exp_dir,cura,'train')
        os.makedirs(out_dir,exist_ok=True)
    elif cura in ['mouse','pup']:
        do_pad = True
        final_sz = [736,1280]
        out_dir = os.path.join(exp_dir,cura,'train')
        os.makedirs(out_dir,exist_ok=True)
    else:
        im = cv2.imread(f"{im_dir}/{V['images'][0]['file_name']}")
        final_sz = im.shape[:2]


    npts = len(V['annotations'][0]['keypoints'])//3
    im_idx = [vv['id'] for vv in V['images']]

    locs = np.array([vv['keypoints'] for vv in V['annotations']]).reshape(-1,npts,3)
    occ = locs[:,:,2] < 0.5 # occluded is 0 and visible is 1
    locs = locs[:,:,:2]
    sel_ex = np.sum(occ,axis=1) < max(npts/2-1,2)
    locs = locs[sel_ex]
    bbsz = np.max(locs,axis=1) - np.min(locs,axis=1)
    isz = max(np.percentile(bbsz,95,axis=0))

    for idx,vv in enumerate(V['images']):
        if do_pad:
            im = cv2.imread(os.path.join(im_dir,vv['file_name']))
            im = np.pad(im,((0,final_sz[0]-im.shape[0]),(0,final_sz[1]-im.shape[1]),(0,0)))
            out_im_name = os.path.join(out_dir,f'{idx:06d}.png')
            cv2.imwrite(out_im_name,im)
            vv['file_name'] = out_im_name
            vv['height'] = final_sz[0]
            vv['width'] = final_sz[1]
        else:
            vv['file_name'] = os.path.join(im_dir,vv['file_name'])
            vv['height'] = final_sz[0]
            vv['width'] = final_sz[1]


    out_ann = []
    for vv in V['annotations']:
        pts = np.array(vv['keypoints']).reshape(-1,3)
        vv['num_keypoints'] = np.count_nonzero(pts[:,2]>0)
        out_pts = (pts[:, 0] < 0) | (pts[:, 1] < 0) | (pts[:, 0] >= final_sz[1]) | (pts[:, 1] >= final_sz[0])
        pts[out_pts, :] = 0
        occ = pts[:,2]>0.5
        if np.sum(occ)==0:
            vv['area'] = 0
            vv['bbox'] = [0,0,0,0]
            continue
        elif np.sum(occ)==1:
            vv['area'] = isz**2
            ps = pts[occ,:2][0]-isz/2
            vv['bbox'] = [ps[0],ps[1],isz,isz]
        else:
            vv['area'] = np.prod(np.max(pts[occ, 0:2], axis=0) - np.min(pts[occ, 0:2], axis=0))
            h = np.max(pts[occ, 1])-np.min(pts[occ, 1])
            w = np.max(pts[occ, 0])-np.min(pts[occ, 0])
            h = max(h,5)
            w = max(w,5)
            vv['bbox'] = [np.min(pts[occ, 0]), np.min(pts[occ, 1]), w, h]
        vv['iscrowd'] = 0
        vv['segmentation'] = []
        vv['keypoints'][2::3] = (np.array(vv['keypoints'][2::3]) * 2).tolist()
        out_ann.append(vv)

    V['annotations'] = out_ann

    np.random.seed(50)
    ss = np.random.permutation(n_ims)
    len_train = int(0.7*n_ims)
    len_val = n_ims-len_train
    train_idx = [im_idx[sq] for sq in ss[:len_train]]
    val_idx = [im_idx[sq] for sq in ss[len_train:]]
    V_train_ann = [vv for vv in V['annotations'] if vv['image_id'] in train_idx]
    V_val_ann = [vv for vv in V['annotations'] if vv['image_id'] in val_idx]
    V_train = {'images':[vv for vv in V['images'] if vv['id'] in train_idx],'annotations':V_train_ann,'categories':V['categories']}
    V_val = {'images':[vv for vv in V['images'] if vv['id'] in val_idx],'annotations':V_val_ann,'categories':V['categories']}

    with open(f'{exp_dir}/train.json','w') as fid:
        json.dump(V,fid)
    with open(f'{exp_dir}/train_split.json','w') as fid:
        json.dump(V_train,fid)
    with open(f'{exp_dir}/val_split.json','w') as fid:
        json.dump(V_val,fid)

    if True:
        vv = os.path.join(exp_dir,'val_split.json')
        vv = pt.json_load(vv)
        ex = np.random.choice(len(vv['images']))
        im = cv2.imread(f"{vv['images'][ex]['file_name']}")
        plt.figure()
        plt.imshow(im)
        for a in vv['annotations']:
            if a['image_id']==vv['images'][ex]['id']:
                pts = np.array(a['keypoints']).reshape(-1,3)
                plt.scatter(pts[:,0],pts[:,1],c='r')
                bbox = a['bbox']
                plt.plot([bbox[0],bbox[2]+bbox[0],bbox[2]+bbox[0],bbox[0],bbox[0]],[bbox[1],bbox[1],bbox[3]+bbox[1],bbox[3]+bbox[1],bbox[1]],c='g')

## create 2nd stage dataset for 2 stage training

import json
import multiResData
full = True
ht_align = False
force = False

def fix_bbox(J_train,final_sz,isz):
    for vv in J_train['images']:
        vv['width'] = final_sz[1]
        vv['height'] = final_sz[0]
    for vv in J_train['annotations']:
        pts = np.array(vv['keypoints']).reshape(-1, 3)
        out_pts = (pts[:,0]<0)|(pts[:,1]<0)|(pts[:,0]>=final_sz[1])|(pts[:,1]>=final_sz[0])
        pts[out_pts,:] = 0
        vv['num_keypoints'] = np.count_nonzero(pts[:, 2] > 0)
        occ = pts[:, 2] > 0.5
        if np.all(~occ):
            vv['area'] = 0
            vv['bbox'] = [0, 0, 0, 0]
            continue
        elif np.sum(occ) == 1:
            vv['area'] = isz ** 2
            vv['bbox'] = [pts[occ,0]-isz/2,pts[occ,1]-isz/2,pts[occ,0]+isz/2,pts[occ,1]+isz/2]
        else:
            vv['area'] = np.prod(np.max(pts[occ, 0:2], axis=0) - np.min(pts[occ, 0:2], axis=0))
            bb_min = np.min(pts[occ, 0:2], axis=0)
            bb_max = np.max(pts[occ, 0:2], axis=0)
            bb_sz = bb_max-bb_min
            vv['bbox'] = [bb_min[0],bb_min[1], bb_min[0]+bb_sz[0], bb_min[1]+bb_sz[1]]
    J_train['annotations'] = [vv for vv in J_train['annotations'] if vv['num_keypoints']>0]


for animal in animals:

    if animal.startswith('pups'):
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
        if animal.endswith('mouse'):
            cura = 'mouse'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
        else:
            cura = 'pup'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
    else:
        cura = animal.split('-')[0]
        json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'

    jfile = json_file
    V = pt.json_load(jfile)
    n_ims = len(V['images'])
    n_train = len(V['annotations'])
    exp_dir = f'{bdir}/{cura}'
    min_n, max_n = get_counts(json_file)

    if cura == 'marmoset':
        final_sz = [608,640]
    elif cura in ['mouse','pup']:
        final_sz = [736,1280]
    else:
        im = cv2.imread(f"{im_dir}/{V['images'][0]['file_name']}")
        final_sz = im.shape[:2]


    conf = create_conf(cura, exp_dir, 10, [100,100], min_n, max_n)
    conf.trx_align_theta = ht_align
    if cura == 'marmoset':
        conf.multi_scale_by_bbox = True
    else:
        conf.multi_scale_by_bbox = False
    conf.multi_pad = 1.25

    skeleton = [[i, i + 1] for i in range(conf.n_classes - 1)]
    names = ['pt_{}'.format(i) for i in range(conf.n_classes)]
    categories = [{'id': 1, 'skeleton': skeleton, 'keypoints': names, 'super_category': 'fly', 'name': 'fly'}, {'id': 2, 'super_category': 'neg_box', 'name': 'neg_box'}]

    im_dir = os.path.join(conf.cachedir, 'train_single')
    if full:
        im_dir = os.path.join(conf.cachedir, 'train_full_single')
    if ht_align:
        im_dir += '_ht'
    else:
        im_dir += '_bbox'

    os.makedirs(im_dir, exist_ok=True)

    # if not os.path.exists(f'{exp_dir}/train_split_bad_bbox.json') or force:
    #     J_train = pt.json_load(f'{exp_dir}/train_split.json')
    #     fix_bbox(J_train, final_sz,isz)
    #     with open(f'{exp_dir}/train_split_bbox.json', 'w') as fid:
    #         json.dump(J_train, fid)
    #     # move train_split_bbox.json to train_bbox.json
    #     os.system(f'cp {exp_dir}/train_split.json {exp_dir}/train_split_bad_bbox.json')
    #     os.system(f'cp {exp_dir}/train_split_bbox.json {exp_dir}/train_split.json')
    #
    #
    # if not os.path.exists(f'{exp_dir}/train_bad_bbox.json') or force:
    #     J_train = pt.json_load(f'{exp_dir}/train.json')
    #     fix_bbox(J_train, final_sz,isz)
    #     with open(f'{exp_dir}/train_bbox.json', 'w') as fid:
    #         json.dump(J_train, fid)
    #     # move train_split_bbox.json to train_bbox.json
    #     os.system(f'cp {exp_dir}/train.json {exp_dir}/train_bad_bbox.json')
    #     os.system(f'cp {exp_dir}/train_bbox.json {exp_dir}/train.json')
    #
    # if not os.path.exists(f'{exp_dir}/val_split_bad_bbox.json') or force:
    #     os.system(f'mv {exp_dir}/val_split.json {exp_dir}/val_split_bad_bbox.json')
    #     J_train = pt.json_load(f'{exp_dir}/val_split_bad_bbox.json')
    #     fix_bbox(J_train, final_sz,isz)
    #     with open(f'{exp_dir}/val_split.json', 'w') as fid:
    #         json.dump(J_train, fid)
    #
    # if not os.path.exists(f'{exp_dir}/test_TF_bad_bbox.json') or force:
    #     os.system(f'mv {exp_dir}/test_TF.json {exp_dir}/test_TF_bad_bbox.json')
    #     J_train = pt.json_load(f'{exp_dir}/test_TF_bad_bbox.json')
    #     fix_bbox(J_train, final_sz,isz)
    #     with open(f'{exp_dir}/test_TF.json', 'w') as fid:
    #         json.dump(J_train, fid)


    J_train = pt.json_load(f'{exp_dir}/train.json')
    all_bb = np.array([vv['bbox'] for vv in J_train['annotations']])
    bb_sz = all_bb[:,2:]
    if cura == 'pup':
        imult = 1.5
    else:
        imult = 1.
    isz = int(np.ceil(max(np.percentile(bb_sz,95,axis=0)/32))*32*imult)
    conf.imsz = [isz,isz]

    if full:
        J_train = pt.json_load(f'{exp_dir}/train.json')
    else:
        J_train = pt.json_load(f'{exp_dir}/train_split.json')

    npts = len(J_train['annotations'][0]['keypoints'])//3
    conf.n_classes = npts

    train_ann = {'images': [], 'info': [], 'annotations': [], 'categories': categories}
    train_info = {'ndx': 0, 'ann_ndx': 0, 'imdir': im_dir}

    out_fn = lambda data: apt.convert_to_coco(train_info, train_ann, data, conf)

    for selndx, cur_t in enumerate(J_train['annotations']):
        if cur_t['area'] <0.1:
            continue
        cur_im_id = cur_t['image_id']
        cur_im = [vv for vv in J_train['images'] if vv['id'] == cur_im_id][0]['file_name']

        cur_frame = cv2.imread(cur_im, cv2.IMREAD_UNCHANGED)
        if cur_frame.ndim == 2:
            cur_frame = cur_frame[..., np.newaxis]
        else:
            cur_frame = cv2.cvtColor(cur_frame, cv2.COLOR_BGR2RGB)

        cur_locs = np.array(cur_t['keypoints']).reshape([-1, 3])

        cur_occ = 2-cur_locs[:,2]
        cur_locs = cur_locs[:, :2]
        cur_locs[cur_occ>1.5,:] = np.nan

        cur_bbox = np.array(cur_t['bbox'])
        cur_bbox[2:] += cur_bbox[:2]
        cur_roi = np.array(cur_bbox).reshape([-1, 2])

        cur_out = out_fn

        info = [selndx,selndx,selndx]
        if ht_align:
            ht_locs = cur_locs[conf.ht_pts, :].copy()
            ctr = ht_locs.mean(axis=0)
            if np.any(np.isnan(ctr)):
                ctr = np.nanmean(cur_locs, axis=0)
                theta = 0.
            else:
                theta = np.arctan2(ht_locs[0, 1] - ht_locs[1, 1], ht_locs[0, 0] - ht_locs[1, 0])
        else:
            ctr = cur_roi.mean(axis=0)
            theta = 0

        curl = cur_locs.copy()
        cur_patch, curl, scale = multiResData.crop_patch_trx(conf, cur_frame, ctr[0], ctr[1], theta, curl,bbox=cur_bbox)

        data_out = {'im': cur_patch, 'locs': curl, 'info': info, 'occ': cur_occ}
        cur_out(data_out)

    with open(im_dir + '.json', 'w') as f:
        json.dump(train_ann, f)

    if True:
        vv = pt.json_load(im_dir+'.json')
        ex = np.random.choice(len(vv['images']))
        im = cv2.imread(f"{vv['images'][ex]['file_name']}")
        plt.figure()
        plt.imshow(im)
        for a in vv['annotations']:
            if a['image_id']==vv['images'][ex]['id']:
                pts = np.array(a['keypoints']).reshape(-1,3)
                plt.scatter(pts[:,0],pts[:,1],c='r')
                bbox = a['bbox']
                plt.plot([bbox[0],bbox[2]+bbox[0],bbox[2]+bbox[0],bbox[0],bbox[0]],[bbox[1],bbox[1],bbox[3]+bbox[1],bbox[3]+bbox[1],bbox[1]],c='g')



## Add bufffer in bbox for cid ..not doing this second time around #MK March 2025
import json
import os
for animal in animals:

    if animal.startswith('pups'):
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
        if animal.endswith('mouse'):
            cura = 'mouse'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
        else:
            cura = 'pup'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
    else:
        cura = animal.split('-')[0]
        json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'
    exp_dir = f'{bdir}/{cura}'

    jfiles = [f'{exp_dir}/train.json',f'{exp_dir}/train_split.json']
    for jf in jfiles:
        J = pt.json_load(jf)
        for vv in J['annotations']:
            vv['bbox'] = [vv['bbox'][0]-10,vv['bbox'][1]-10,vv['bbox'][2]+20,vv['bbox'][3]+20]
        jout = jf.replace('.json','_cid.json')
        with open(jout,'w') as fid:
            json.dump(J,fid)



## train bottom up

do_val = True
# do_val True will train on train_split, False will train on full dataset

import ap36_train as a36
on_missing = True

for animal in animals:
    for net in nets:
        if on_missing:
            if not [animal,net] in missing:
                continue
        if animal.startswith('pups'):
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
            if animal.endswith('mouse'):
                cura = 'mouse'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
            else:
                cura = 'pup'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
        else:
            cura = animal.split('-')[0]
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'

        exp_dir = f'{bdir}/{cura}'
        min_n,max_n = get_counts(json_file)
        jfile = json_file
        V = pt.json_load(jfile)
        n_ims = len(V['images'])
        n_train = len(V['annotations'])
        npts = len(V['annotations'][0]['keypoints']) // 3
        J = pt.json_load(f'{exp_dir}/train.json')
        ex_im = cv2.imread(J['images'][0]['file_name'])
        imsz = ex_im.shape[0:2]

        conf = create_conf(cura,exp_dir,npts,imsz,min_n,max_n)
        conf.n_classes = npts
        for kk,vv in net[2].items():
            setattr(conf,kk,vv)
        if cura in aconf:
            for kk, vv in aconf[cura].items():
                setattr(conf, kk, vv)

        if do_val:
            conf.trainfilename = 'train_split'
            conf.valfilename = 'val_split'
            tstr = ''
        else:
            tstr = '_full'
            conf.trainfilename = 'train'
        # if net[0] == 'multi_mmpose':
        #     conf.trainfilename = conf.trainfilename + '_cid'

        if net[0] == 'multi_mmpose_new':
            sing_img = '/groups/branson/home/kabram/bransonlab/singularity/mmpose_1x.sif'
        else:
            sing_img = '/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif'
        # print(f'{net[0]} {net[1]+tstr} {net[1]+cura+tstr}')
        a36.train_bsub(conf,net[0],net[1]+tstr,'dlc_' + net[1]+cura+tstr,sing_img=sing_img)

## Train top down


do_val = False
# do_val True will train on train_split, False will train on full dataset

import ap36_train as a36

for animal in animals:
    for all_net in td_nets:
        if animal.startswith('pups'):
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
            if animal.endswith('mouse'):
                cura = 'mouse'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
            else:
                cura = 'pup'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
        else:
            cura = animal.split('-')[0]
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'
        exp_dir = f'{bdir}/{cura}'
        min_n,max_n = get_counts(json_file)
        jfile = json_file
        V = pt.json_load(jfile)
        n_ims = len(V['images'])
        n_train = len(V['annotations'])
        npts = len(V['annotations'][0]['keypoints']) // 3

        for stage,net in enumerate(all_net): #[[1,all_net[1]],]: #
            if stage==0:
                J = pt.json_load(f'{exp_dir}/train.json')
            else:
                J = pt.json_load(f'{exp_dir}/train_single_bbox.json')

            ex_im = cv2.imread(J['images'][0]['file_name'])
            imsz = ex_im.shape[0:2]

            conf = create_conf(cura,exp_dir,npts,imsz,min_n,max_n)

            conf.n_classes = npts
            conf.trange = imsz[0]/10
            if cura == 'marmoset':
                conf.multi_scale_by_bbox = True
            else:
                conf.multi_scale_by_bbox = False

            for kk,vv in net[2].items():
                setattr(conf,kk,vv)
            if cura in aconf:
                for kk, vv in aconf[cura].items():
                    setattr(conf, kk, vv)

            if stage==0:
                if do_val:
                    conf.trainfilename = 'train_split'
                    conf.valfilename = 'val_split'
                    tstr = ''
                else:
                    tstr = '_full'
                    conf.trainfilename = 'train'

            else:
                if do_val:
                    conf.trainfilename = 'train_single_bbox'
                    conf.valfilename = 'val_single_bbox'
                    tstr = ''
                else:
                    tstr = '_full'
                    conf.trainfilename = 'train_full_single_bbox'


            if net[0] == 'multi_mmpose_new':
                sing_img = '/groups/branson/home/kabram/bransonlab/singularity/mmpose_1x.sif'
            else:
                sing_img = '/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif'
            a36.train_bsub(conf,net[0],net[1]+tstr,'dlc_'+net[1]+'_'+cura+tstr,sing_img=sing_img)




################### EVALUATION
###################

## check status

do_val = True

# find the model files and check the status and iteration
import glob
import os
import datetime
missing = []
all_nets = nets + [tt[0] for tt in td_nets] + [tt[1] for tt in td_nets]
for animal in animals:
    for net in all_nets:
        if animal.startswith('pups'):
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
            if animal.endswith('mouse'):
                cura = 'mouse'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
            else:
                cura = 'pup'
                json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
        else:
            cura = animal.split('-')[0]
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
            im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'
        exp_dir = f'{bdir}/{cura}'

        if do_val:
            tstr = ''
        else:
            tstr = '_full'

        model_str = f'{exp_dir}/{net[1]+tstr}'
        # find all files that match the model_str and end with numbers
        models = glob.glob(f'{model_str}-*')

        if len(models)==0:
            print(f'{cura} {net[1]:10s} No models found')
            missing.append([animal, net])
            continue

        # select the model file with latest timestamp
        model = sorted(models,key=os.path.getmtime)[-1]

        # find the models number
        model_iter = int(model.split('-')[-1])

        model_ts = os.path.getmtime(model)

        # find date for march 8th 2025
        march_8 = datetime.datetime(2025,3,19).timestamp()
        # find if model_ts is older than March 8th
        if model_ts < march_8:
            print(f'{cura:12s} {net[1]:20s} {model_iter} {model_ts} older than March 19th')
            missing.append([animal, net])
            continue

        # print model_ts in human readable format
        model_ts = datetime.datetime.fromtimestamp(model_ts).strftime('%Y-%m-%d %H:%M:%S')

        print(f'{cura:12s} {net[1]:20s} {model_iter} {model_ts}')


## eval on val/test. For test output the predictions json file

from itertools import chain
td_nets_p = [[ [n1[0],n2[1]] for n2 in td_nets] for n1 in td_nets]
td_nets_p = list(chain(*td_nets_p))

all_nets = nets + td_nets_p # w/o cid which requires new singularity image
# all_nets = nets[1:] # cid only
# all_nets = td_nets[1:]

test = False  # which db to classify
use_val = True  # which model to use
import pickle
out_dir = '/groups/branson/bransonlab/mayank/code/dlc_benchmark_fork/benchmark/submissions/apt/data'
test_root = '/groups/branson/bransonlab/mayank/deeplabcut_test'

split = 'val' if not test else 'test'
import json
import glob
mean_errs = []
out_dict = {}
missing = []

for animal in animals:

    dd_all = []
    if animal.startswith('pups'):
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
        if animal.endswith('mouse'):
            cura = 'mouse'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
        else:
            cura = 'pup'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
    else:
        cura = animal.split('-')[0]
        json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'
    exp_dir = f'{bdir}/{cura}'
    min_n, max_n = get_counts(json_file)
    if test:
        valfile = f'{exp_dir}/test_TF.json'
    else:
        valfile = f'{exp_dir}/val_split.json'

    cur_dict = {}
    for net in all_nets:
        if len(net) == 2:
            n1 = net[0]
            n2 = net[1]
            tdata_str = exp_dir + f'/dlc_{cura}_{n1[1]}_traindata'
            conf = pt.pickle_load(tdata_str)[1]
            tname = n1[1] if use_val else n1[1] + '_full'
            tdata_str = exp_dir + f'/dlc_{cura}_{n2[1]}_traindata'
            conf2 = pt.pickle_load(tdata_str)[1]
            tname2 = n2[1] if use_val else n2[1] + '_full'

            # find timestamp of the model files
            mfile = glob.glob(f'{exp_dir}/{tname}-*')
            mfile.sort(key=os.path.getmtime)
            if len(mfile)==0:
                continue
            mfile = mfile[-1]
            res_file = f'{exp_dir}/{tname}_{tname2}_{split}_res.mat'
            if os.path.exists(res_file) and os.path.getmtime(res_file) > os.path.getmtime(mfile):
                res = pt.pickle_load(res_file)
            else:
                try:
                    res = apt.classify_db_all(model_type=n1[0],db_file=valfile,conf=conf,name=tname,conf2=conf2,model_type2=n2[0],name2=tname2)
                    pickle.dump(res,open(res_file,'wb'))
                except:
                    continue

        else:
            tdata_str = exp_dir + f'/dlc_{cura}_{net[1]}_traindata'
            conf = pt.pickle_load(tdata_str)[1]
            tname = net[1] if use_val else net[1] + '_full'
            mfile = glob.glob(f'{exp_dir}/{tname}-*')
            # Find the latest model file
            mfile.sort(key=os.path.getmtime)
            mfile = mfile[-1]
            res_file = f'{exp_dir}/{tname}_{split}_res.mat'
            if os.path.exists(res_file) and os.path.getmtime(res_file) > os.path.getmtime(mfile):
                res = pt.pickle_load(res_file)
            else:
                try:
                    res = apt.classify_db_all(model_type=net[0],db_file=valfile,conf=conf,name=tname)
                    pickle.dump(res,open(res_file,'wb'))
                except:
                    continue


        preds,locs,info = res[:3]
        pp = preds['locs']
        cc = preds['conf']
        dd = np.linalg.norm(pp[:,None]-locs[:,:,None],axis=-1)
        dd_m = find_dist_match(dd)

        out_nets = {}
        if len(net) == 2:
            out_type = 'TopDown'
            if net[0][0] == 'multi_mdn_joint_torch':
                out_name = '2stageHT'
                out_nets['first_stage']= 'GRONe'
                out_nets['second_stage'] = 'GRONe'
            else:
                out_name = '2stageBBox'
                if net[0][1] == 'frcnn':
                    out_nets['first_stage'] = 'FRCNN'
                    out_name += '_frcnn'
                else:
                    out_nets['first_stage'] = 'DeTR'
                if net[1][1] == 'hrformer_bbox':
                    out_nets['second_stage']='HRFormer'
                    out_name += '_hrformer'
                else:
                    out_nets['second_stage']='GRONe'

        else:
            out_type = 'BottomUp'
            out_name = net[1]
            if out_name == 'grone':
                out_nets['first_stage'] = 'GRONe'
            elif out_name == 'cid':
                out_nets['first_stage'] = 'CiD'
            elif out_name == 'dekr':
                out_nets['first_stage'] = 'DeKR'

        out_nets['type'] = out_type
        out_nets['preds'] = preds['locs']
        out_nets['conf'] = preds['conf']
        out_nets['labels'] = locs
        cur_dict['res_'+out_name]=out_nets


        if test and not use_val:
            J = pt.json_load(valfile)
            out_detections = []
            pt_names = J['categories'][0]['keypoints']
            if cura == 'fish':
                selpts = [1, 3, 6, 8, 9]
                pt_names = [pt_names[i] for i in selpts]
            preds = {}
            for ndx,im in enumerate(J['images']):
                aa = animal.split('_')[0]
                assert im['orig_file'].startswith(test_root+'/'+aa)
                im_path = im['orig_file'].replace(test_root+'/'+aa+'/','')
                cur_p = pp[ndx].tolist()
                out_x = []
                for ixx,cur_x in enumerate(cur_p):
                    pose = {pt_names[i]:cur_x[i] for i in range(len(cur_x))}
                    score = cc[ndx,ixx].mean()
                    out_x.append({'pose':pose,'score':score})
                preds[im_path] = out_x
            nname = net[1] if len(net)>2 else net[0][1]+'_'+net[1][1]
            with open(f'{out_dir}/{nname}_{cura}_test.json', 'w') as fp:
                json.dump(preds,fp)

        dd_all.append(dd_m)
        if False:

            J = pt.json_load(valfile)
            ixx = np.random.choice(len(J['images']))
            im = cv2.imread(f"{J['images'][ixx]['file_name']}")
            imid = J['images'][ixx]['id']
            k = []
            for a in J['annotations']:
                if a['image_id']==imid:
                    k.append(a['keypoints'])
            plt.figure()
            plt.imshow(im)
            try:
                k = np.array(k)
                k = k.reshape(len(k),-1,3)
                plt.scatter(k[:,:,0],k[:,:,1],c='r')
                if cura == 'pup':
                    plt.scatter(k[:,1,0],k[:,1,1],c='g')
                    plt.scatter(k[:,2,0],k[:,2,1],c='c')
            except:
                pass
            plt.scatter(pp[ixx,:,:,0],pp[ixx,:,:,1],c='b')

    mean_errs.append([cura,[np.nanmean(ddx) for ddx in dd_all]])
    out_dict['dlc_'+cura] = {'view_1':cur_dict,'type':'multi_animal'}


import hdf5storage as h5s
h5s.savemat('/groups/branson/bransonlab/mayank/apt_results/dlc_results.mat',out_dict,truncate_existing=True)

## combine mice and pup out files
import json
for net in all_nets:
    nname = net[1] if len(net) > 2 else net[1][1]

    out1 = pt.json_load(out_dir+f'/{nname}_mouse_test.json')
    out2 = pt.json_load(out_dir+f'/{nname}_pup_test.json')

    oo = list(out1.keys())[0]
    kk1 = list(out1[oo][0]['pose'].keys())
    kk2 = list(out2[oo][0]['pose'].keys())
    all_k = list(set(kk1+kk2))
    for oo in out1.keys():
        pp = []
        for i in range(len(out1[oo])):
            out_p = {}
            cur_p = out1[oo][i]
            for k in all_k:
                if k not in cur_p:
                    out_p[k] = []
                else:
                    out_p[k] = cur_p[k]['pose']
            pp.append({'pose':out_p,'score':out1[oo][i]['score']})
        for i in range(len(out2[oo])):
            out_p = {}
            cur_p = out2[oo][i]
            for k in all_k:
                if k not in cur_p:
                    out_p[k] = []
                else:
                    out_p[k] = cur_p[k]['pose']
            pp.append({'pose':out_p,'score':out2[oo][i]['score']})

        out1[oo] = pp
    with open(f'{out_dir}/{nname}_parenting_test.json', 'w') as fp:
        json.dump(out1,fp)

## create test data

import json
rootdir = '/groups/branson/bransonlab/mayank/deeplabcut_test'

basedirs = {
    'mouse': os.path.join(rootdir, 'trimice-dlc-2021-06-22'),
    'pups': os.path.join(rootdir, 'pups-dlc-2021-03-24'),
    'fish': os.path.join(rootdir, 'fish-dlc-2021-05-07'),
    'marmoset': os.path.join(rootdir, 'marmoset-dlc-2021-05-07')
}

for animal in animals:

    if animal.startswith('pups'):
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24'
        if animal.endswith('mouse'):
            cura = 'mouse'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-mouse.json'
        else:
            cura = 'pup'
            json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/pups-dlc-2021-03-24/annotations-pup.json'
    else:
        cura = animal.split('-')[0]
        json_file = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}/annotations.json'
        im_dir = f'/groups/branson/bransonlab/datasets/deeplabcut/{animal}'



    jfile = json_file
    V = pt.json_load(jfile)

    do_pad = False
    exp_dir = f'{bdir}/{cura}'


    if cura == 'fish':
        selpts = [1, 3, 6, 8, 9]
        for aa in V['annotations']:
            px = np.array(aa['keypoints'][0::3])[selpts]
            py = np.array(aa['keypoints'][1::3])[selpts]
            po = np.array(aa['keypoints'][2::3])[selpts]
            aa['keypoints'] = np.concatenate([px[:, None], py[:, None], po[:, None]], axis=1).flatten().tolist()

    elif cura == 'marmoset':
        do_pad = True
        final_sz = [608,640]
        out_dir = os.path.join(exp_dir,'test')
        os.makedirs(out_dir,exist_ok=True)
    elif cura in ['mouse','pup']:
        do_pad = True
        final_sz = [736,1280]
        out_dir = os.path.join(exp_dir,'test')
        os.makedirs(out_dir,exist_ok=True)

    in_dir = os.path.join(rootdir,animal.split('_')[0])
    all_ims = [os.path.join(dp,f) for dp, dn, fn in os.walk(in_dir) for f in fn if f.endswith('.png')]

    if do_pad:
        out_ims = []
        for idx,imf in enumerate(all_ims):
            im = cv2.imread(imf)
            im = np.pad(im, ((0, final_sz[0] - im.shape[0]), (0, final_sz[1] - im.shape[1]), (0, 0)))
            out_im_name = os.path.join(out_dir, f'{idx:06d}.png')
            cv2.imwrite(out_im_name, im)
            out_ims.append(out_im_name)
    else:
        out_ims = all_ims


    V['images'] = V['images'][:len(all_ims)]
    V['annotations'] = V['annotations'][:len(all_ims)]
    for idx in range(len(V['images'])):

        V['images'][idx]['file_name'] = out_ims[idx]
        V['images'][idx]['id'] = idx
        V['images'][idx]['orig_file'] = all_ims[idx]
        V['annotations'][idx]['image_id'] = idx
        V['annotations'][idx]['id'] = idx
        V['annotations'][idx]['num_keypoints'] =  len(V['annotations'][0]['keypoints'])//3
        V['annotations'][idx]['area'] = 100

    with open(f'{exp_dir}/test_TF.json','w') as fid:
        json.dump(V,fid)


################################################
################################################
################################################
# CROWDPOSE

## crowdpose dataset setup

import json
import os
import ap36_train as a36
from reuse import *
bdir = '/groups/branson/bransonlab/mayank/data/crowdpose'
idir = f'{bdir}/images'

val = False
force = False

if val:
    train_file = f'crowdpose_train.json'
    val_file = f'crowdpose_val.json'
else:
    train_file = f'crowdpose_trainval.json'
    val_file = f'crowdpose_test.json'


from poseConfig import conf
# conf.imsz = [800,800]
conf.imsz = [512,512]
# conf.imsz = [800,800]
J = pt.json_load(f'{bdir}/{train_file}')
ii = np.array([jj['image_id'] for jj in J['annotations']])
uvs, counts = np.unique(ii,return_counts=True)
max_n = np.max(counts)
min_n = np.min(counts)
conf.max_n_animals = 30
conf.min_n_animals = min_n
conf.is_multi = True
conf.expname = 'crowdpose'
conf.db_format = 'coco'
conf.n_classes = 14
conf.scale_factor_range = 2
conf.rrange = 90
conf.trange = conf.imsz[0]/5
conf.horz_flip = True
conf.flipLandmarkMatches = {'0':1,'1':0,'2':3,'3':2,'4':5,'5':4,'6':7,'7':6,'8':9,'9':8,'10':11,'11':10}
conf.multi_scale_by_bbox = False
conf.check_bounds_distort = False
conf.batch_size = 16
conf.dl_steps = int(np.ceil(len(J['images'])/conf.batch_size*420/10000)*10000)
conf.predict_occluded = True
conf.mdn_use_hrnet = True
conf.mdn_backbone = 'hrnet'
conf.mmpose_net = 'multi_hrnet'
conf.max_ckpt = 2

conf.cachedir = f'{bdir}/{"val" if val else "train"}'
os.makedirs(conf.cachedir,exist_ok=True)
J = pt.json_load(f'{conf.cachedir}/train_TF.json')

conf.op_affinity_graph = np.array(J['categories'][0]['skeleton'])
conf.mdn_joint_thres = -3.
conf.mdn_joint_max_assign = 5. #2.5
conf.mdn_joint_top_k = 30
conf.mdn_use_base_loss = False #True
conf.mdn_joint_wt_offset = 0.
conf.multi_loss_mask = True
conf.coco_ignore_mask = True
conf.mmpose_mask_valid = False
conf.mdn_pred_dist = True
conf.imresize_expand = True
conf.nan_as_occluded = True

skel = np.array(conf.op_affinity_graph)
kpts = ['left_shoulder',
 'right_shoulder',
 'left_elbow',
 'right_elbow',
 'left_wrist',
 'right_wrist',
 'left_hip',
 'right_hip',
 'left_knee',
 'right_knee',
 'left_ankle',
 'right_ankle',
 'head',
 'neck']


## create the train/val files
import os
if ~os.path.exists(f'{conf.cachedir}/train_TF.json') or force:
    J = pt.json_load(f'{bdir}/{train_file}')
    for vv in J['images']:
        vv['file_name'] = os.path.join(idir,vv['file_name'])

    for vv in J['annotations']:
        vv['area'] = 100
        if vv['num_keypoints'] == 0:
            vv['ignore'] = 1
        else:
            vv['ignore'] = 0
        bb = vv['bbox']
        vv['segmentation'] = [[bb[0],bb[1],bb[0],bb[1]+bb[3],bb[0]+bb[2],bb[1]+bb[3],bb[0]+bb[2],bb[1]]]


    with open(f'{conf.cachedir}/train_TF.json','w') as fid:
        json.dump(J,fid)

    # do the same for val
    J = pt.json_load(f'{bdir}/{val_file}')
    for vv in J['images']:
        vv['file_name'] = os.path.join(idir,vv['file_name'])

    for vv in J['annotations']:
        vv['area'] = 100

    with open(f'{conf.cachedir}/val_TF.json','w') as fid:
        json.dump(J,fid)

## Train bottom up on crowdpose
# a36.train(conf,'multi_mdn_joint_torch','grone')
# tstr = 'grone_hrnet_0offset_base_loss'

# tstr = 'grone_hrnet_base_loss_assign10'
# tstr = 'grone_hrnet_base_loss_fixed'
tstr = 'grone_assign_detach_sq'
tstr = 'grone_assign_detach_sq_nobaselosshalf_jointmean'

# tstr = 'grone_100target'
# conf.mdn_target_weight = 100.

tstr = 'grone_hrformer'
conf.mdn_backbone = 'hrformer'
conf.batch_size = 8
conf.dl_steps = int(np.ceil(len(J['images'])/conf.batch_size*420/10000)*10000)

tstr = 'grone_hrformer_2x'
conf.mdn_backbone = 'hrformer'
conf.batch_size = 8
conf.dl_steps = int(np.ceil(len(J['images'])/conf.batch_size*420/10000)*10000*2)

a36.train_bsub(conf,'multi_mdn_joint_torch',tstr,f'crowdpose_{"val" if val else "full"}_{tstr}',numcores=12,sing_img='/groups/branson/bransonlab/mayank/singularity/hopper_pycharm.sif',queue='gpu_h100')


# conf.mdn_backbone = 'vit'
# tstr = 'grone_vit'

# a36.train_bsub(conf,'multi_mdn_joint_torch',tstr,f'crowdpose_{"val" if val else "full"}_{tstr}',numcores=12,sing_img='/groups/branson/bransonlab/mayank/singularity/mmpose_1x_pycharm.sif')

## train dekr

conf.mmpose_net = 'dekr'
conf.imsz = [512,512]
a36.train_bsub(conf,'multi_mmpose','dekr',f'crowdpose_{"val" if val else "full"}_{conf.mmpose_net}',numcores=12,sing_img='/groups/branson/home/kabram/bransonlab/singularity/mmpose_1x.sif')

## eval


# tstr = 'grone_hrnet_base_loss_fixed_dpred'
# tstr = 'grone_hrnet_0offset_hmap'
# tstr = 'grone_hrnet_base_loss_more_wt'
# tstr = 'v3'
# tstr = 'grone_vit'
# conf.mdn_backbone = 'vit'

# tstr = 'grone_convnext'
# conf.mdn_backbone = 'convnext'
# tstr = 'grone_assign_detach'
# db_file = f'{conf.cachedir}/val_TF.json'

# tstr = 'grone_assign_detach_sq_nobaselosshalf_jointmean'
conf.mdn_joint_thres = -3.
conf.flip_test = True
if '800' in tstr:
    conf.imsz = [800,800]
elif 'hsz' in tstr:
    conf.imsz = [256,256]
else:
    conf.imsz = [512,512]

if 'hmap' in  tstr:
    conf.mdn_hmap_loss = True
else:
    conf.mdn_hmap_loss = False

conf.batch_size = 1

db_file = f'{bdir}/val/test_2k.json'
res = apt.classify_db_all(model_type='multi_mdn_joint_torch',db_file=db_file,conf=conf,name=tstr)

pp = res[0]['locs']
comb_sc = np.mean(res[0]['conf'],axis=-1)


## dekr results
conf.mmpose_net = 'dekr'
# db_file = f'{conf.cachedir}/val_TF.json'
db_file = f'{bdir}/val/test_2k.json'

conf.flip_test = True
res_d = apt.classify_db_all(model_type='multi_mmpose',db_file=db_file,conf=conf,name='dekr',model_file='/groups/branson/home/kabram/del/dekr_hrnet-w32_8xb10-300e_crowdpose-512x512_147bae97-20221228.pth')

pp = res_d[0]['locs']
comb_sc = np.mean(res_d[0]['conf'],axis=-1)


## MAP evaluation

import multiResData as mrd

J = pt.json_load(db_file)
ex_ann = J['annotations'][0]
pred_anns = []
count = 0
for ndx,vv in enumerate(J['images']):
    in_h = vv['height']
    in_w = vv['width']
    scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz,imresize_expand=conf.imresize_expand)
    for ix in range(pp[ndx].shape[0]):
        if np.all(np.isnan(pp[ndx,ix])):
            continue
        cur_ann = ex_ann.copy()
        cur_ann['image_id'] = vv['id']
        cur_ann['score'] = comb_sc[ndx,ix]
        curp = np.ones([conf.n_classes,3])*2
        curp[:,:2] = pp[ndx,ix]/scale
        cur_ann['keypoints'] = curp.flatten().tolist()
        cur_ann['num_keypoints'] = 14
        cur_ann['id'] = count
        cur_ann['area'] = np.prod(np.max(curp[:,:2],axis=0)-np.min(curp[:,:2],axis=0))* 0.53
        count += 1
        pred_anns.append(cur_ann)

J['annotations'] = pred_anns
pred_file = f'{conf.cachedir}/pred_{"val" if val else "full"}.json'
with open(pred_file,'w') as fid:
    json.dump(J,fid)

from crowdposetools.coco import COCO
from crowdposetools.cocoeval import COCOeval

cocoGt = COCO(db_file)
cocoGt.loadAnns()
cocoDt = COCO(pred_file)
cocoDt.loadAnns()
cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
# cocoEval.params.maxDets = [30]
cocoEval.evaluate()
cocoEval.accumulate()
cocoEval.summarize()



## do per image mAP accuracy

import multiResData as mrd
from crowdposetools.coco import COCO
from crowdposetools.cocoeval import COCOeval

mrrs = []
J1 = pt.json_load(db_file)
for ndx,vv in enumerate(J1['images']):
    J = pt.json_load(db_file)

    ex_ann = J['annotations'][0]
    pred_anns = []
    count = 0
    in_h = vv['height']
    in_w = vv['width']
    scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz,imresize_expand=conf.imresize_expand)

    J['images'] = J['images'][ndx:ndx+1]
    saa = [jj for jj in J['annotations'] if jj['image_id'] == vv['id']]
    J['annotations'] = saa
    curf = f'{conf.cachedir}/sing_img.json'
    with open(curf,'w') as fid:
        json.dump(J,fid)
    # res_s = apt.classify_db_all(model_type='multi_mdn_joint_torch', db_file=curf, conf=conf, name=tstr)

    for ix in range(pp[ndx].shape[0]):
        if np.all(np.isnan(pp[ndx,ix])):
            continue
        cur_ann = ex_ann.copy()
        cur_ann['image_id'] = vv['id']
        cur_ann['score'] = comb_sc[ndx,ix]
        curp = np.ones([conf.n_classes,3])*2
        curp[:,:2] = pp[ndx,ix]/scale
        cur_ann['keypoints'] = curp.flatten().tolist()
        cur_ann['num_keypoints'] = 14
        cur_ann['id'] = count
        cur_ann['area'] = np.prod(np.max(curp[:,:2],axis=0)-np.min(curp[:,:2],axis=0))* 0.53
        count += 1
        pred_anns.append(cur_ann)

    J['annotations'] = pred_anns
    pred_file = f'{conf.cachedir}/pred_{"val" if val else "full"}.json'
    with open(pred_file,'w') as fid:
        json.dump(J,fid)


    cocoGt = COCO(curf)
    cocoGt.loadAnns()
    cocoDt = COCO(pred_file)
    cocoDt.loadAnns()
    cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
    # cocoEval.params.maxDets = [30]
    cocoEval.evaluate()
    cocoEval.accumulate()
    # cocoEval.summarize()
    ap = cocoEval.eval['precision'][:,:,0,0,0].mean()
    mrrs.append(ap)



mrrs =np.array(mrrs)
sor = np.argsort(mrrs)

## show results on low score image
sel = np.where(mrrs<0.3)[0]
ndx = np.random.choice(sel)
ll = res[1]
vv = J1['images'][ndx]
im = cv2.imread(J1['images'][ndx]['file_name'])
im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
in_h = vv['height']
in_w = vv['width']
scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz,imresize_expand=conf.imresize_expand)

ff(); imshow(im)
mdskl(pp[ndx]/scale,skel,cc='r')
mdskl(ll[ndx]/scale,skel,cc='g')

## predict again where confidence is low
import multiResData as mrd

from myutils import padgrab
J = pt.json_load(db_file)
up_size = 192
pred_fn,close_fn,model_file = apt.get_pred_fn('multi_mdn_joint_torch',conf,name=tstr)
for ndx,vv in tqdm.tqdm(enumerate(J['images'])):
    im = cv2.imread(J['images'][ndx]['file_name'])
    im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    in_h = vv['height']
    in_w = vv['width']
    scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz,imresize_expand=conf.imresize_expand)
    extra = []
    for ix in range(pp[ndx].shape[0]):
        if comb_sc[ndx,ix] > 0.9:
            continue
        if np.all(np.isnan(pp[ndx,ix])):
            continue
        bcenter = (np.mean(pp[ndx,ix],axis=0)/scale).astype('int')
        bsz = (np.max(pp[ndx,ix],axis=0)-np.min(pp[ndx,ix],axis=0))/scale
        bsz = (np.max(bsz)*1.5).astype('int')
        curp1 = padgrab(im,0,bcenter[1]-bsz//2,bcenter[1]+bsz//2,bcenter[0]-bsz//2,bcenter[0]+bsz//2,0,3)
        scale1 = 128/up_size
        curp = cv2.resize(curp1,(up_size,up_size))
        pqq = pred_fn(curp[None])
        poo = (pqq['locs'][0]*scale1+np.array([bcenter[0]-bsz//2,bcenter[1]-bsz//2]))*scale
        for iy in range(poo.shape[0]):
            if np.all(np.isnan(poo[iy])):
                continue
            dd = np.linalg.norm(poo[iy,None]-pp[ndx],axis=-1)
            sz = np.sqrt(np.prod(np.max(poo[iy],axis=0)-np.min(poo[iy],axis=0),axis=-1))
            dd = np.nanmean(dd,axis=-1)/sz
            if np.any(dd<0.2):
                jx = np.nanargmin(dd)
                if comb_sc[ndx,jx] < pqq['conf'][0,iy].mean():
                    pp[ndx,jx] = poo[iy]
                    comb_sc[ndx,jx] = pqq['conf'][0,iy].mean()
            elif pqq['conf'][0,iy].mean() > 0.9:
                extra.append([poo[iy],pqq['conf'][0,iy].mean()])

    todel = np.where(comb_sc[ndx]<0.9)[0]
    pp[ndx,todel] = np.nan
    comb_sc[ndx,todel] = np.nan

    if len(extra)>0:
        missing = np.where(np.isnan(comb_sc[ndx]))[0]
        for endx, ex in enumerate(extra):
            if endx >= len(missing):
                break
            curm = missing[endx]
            pp[ndx,curm] = ex[0]
            comb_sc[ndx,curm] = ex[1]

##

tr = 2
for ndx in range(len(J['images'])):
    dvv = np.linalg.norm(pp[ndx, :, None] - pp[ndx, None, :], axis=-1).mean(axis=-1)
    xvv = np.partition(dvv, 1, axis=0)[1]
    fvv = xvv / dp[ndx].mean(axis=-1)
    todel = []
    for ix in range(pp[ndx].shape[0]):
        if np.isnan(pp[ndx, ix]).all():
            continue
        if fvv[ix] < tr:
            if ix in todel:
                continue
            mm = np.where(dvv[ix]/dp[ndx,ix].mean() < tr)[0]
            if len(mm)>1:
                if mm[np.argmax(fvv[mm])] == ix:
                    mm = mm.tolist()
                    mm.remove(ix)
                    todel.extend(mm)
            else:
                todel.append(ix)
    pp[ndx, todel] = np.nan
    comb_sc[ndx, todel] = np.nan


## distance prediction accuracy

ss = np.max(pp,axis=-2)-np.min(pp,axis=-2)
ss = np.sqrt(np.prod(ss,axis=-1))
dp = (1-res[0]['conf'])*ss[...,None]*2
dd = np.linalg.norm(res[0]['locs'][:,None]-res[1][:,:,None],axis=-1)
dd1 = find_dist_match(dd)
ff(); plt.hist2d(dd1.flatten(),dp.flatten(),range=[[0,30],[0,30]],bins=30)
plt.xlabel('Distance between prediction and label')
plt.ylabel('Predicted distance between prediction and label')

ig = np.isnan(dd1.flatten())| np.isnan(dp.flatten())
np.corrcoef(dd1.flatten()[~ig],dp.flatten()[~ig])


## mAP as x offset
from crowdposetools.coco import COCO
from crowdposetools.cocoeval import COCOeval

J = pt.json_load(db_file)
ii = [xx['id'] for xx in J['images']]
vv = np.array([jj['image_id'] in ii for jj in J['annotations']])
kk = np.array([jj['keypoints'] for jj in J['annotations']]).reshape([-1, 14, 3])
aa = np.array([jj['bbox'][2]*jj['bbox'][3]*0.53 for jj in J['annotations']])
nn = np.array([jj['num_keypoints'] for jj in J['annotations']])
np.where( (np.all(kk[:, :, 2] > 0, axis=1))&vv)
J['annotations'] = J['annotations'][212:213]
J['images'] = J['images'][13:14]
vv = J['annotations'][0]
vv['area'] = vv['bbox'][2] * vv['bbox'][3] * 0.53

import json

out_file_l = '/groups/branson/home/kabram/temp/crowdpose_test.json'
with open(out_file_l, 'w') as f:
    json.dump(J, f)

Jo = J
kk_i = np.array(Jo['annotations'][0]['keypoints']).reshape([14, 3])
out_file_p = '/groups/branson/home/kabram/temp/crowdpose_test_pred.json'
aps = []
sigmas = np.array(
    [.79, .79, .72, .72, .62, .62, 1.07, 1.07, .87, .87, .89, .89, .79, .79]) / 10.0
aa = Jo['annotations'][0]['area']
mm = np.sqrt( (np.array(sigmas)*2)**2*(aa*2))/10

for x in np.arange(0, 10,0.25):
    Jx = pt.json_load(out_file_l)
    kk = np.array(J['annotations'][0]['keypoints']).reshape([14, 3]).astype('float64')
    kk[:,0] += x*mm
    Jx['annotations'][0]['keypoints'] = kk.flatten().tolist()
    Jx['annotations'][0]['score'] = 1.
    with open(out_file_p, 'w') as f:
        json.dump(Jx, f)


    coco_gt = COCO(out_file_l)
    coco_gt.loadAnns()

    coco_dt = COCO(out_file_p)
    coco_dt.loadAnns()


    coco_eval = COCOeval(coco_gt, coco_dt, 'keypoints')
    coco_eval.evaluate()
    coco_eval.accumulate()

    ap = coco_eval.eval['precision'][:,:,0,0,0].mean()
    aps.append(ap)

##
plt.figure(34)
plt.clf()
J = pt.json_load(out_file_l)
img = cv2.imread(J['images'][0]['file_name'])
img = cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
plt.imshow(img)
skel = np.array( conf.op_affinity_graph)
dskl(kk_i[:,:2],skel,cc='r')
kk = kk_i[:,:2].copy().astype('float64')
kk[:,0] += 2.25*mm
dskl(kk,skel,cc='b')
kk = kk_i[:,:2].copy().astype('float64')
kk[:,0] += 5.75*mm
dskl(kk,skel,cc='g')
kk = kk_i[:,:2].copy().astype('float64')
kk[:,0] += 8.5*mm
dskl(kk,skel,cc='y')
# plt.axis('off')

## iou vs number of occluded points
all_ious = []
all_noccs = []
all_area = []
all_ndx = []
all_scale = []
all_ig = []
all_gt = []
all_dt = []
cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
cocoEval.evaluate()
ee_g = cocoEval
dummy = np.ones([conf.n_classes,3])*np.nan
n_gt = []
n_dt = []
all_scores = []
all_scores1 = []
for ndx in range(len(J['images'])):
    cur_iou = ee_g.ious[(J['images'][ndx]['id'],1)]
    cur_ann = ee_g._gts[J['images'][ndx]['id'],1]
    cur_pred = ee_g._dts[J['images'][ndx]['id'],1]
    cur_ig = np.array([cc['ignore'] for cc in cur_ann])<0.5
    cur_ann = np.array([cc for cc in cur_ann if cc['ignore']<0.5])
    cur_b = np.array([cc['bbox'] for cc in cur_ann])
    if len(cur_iou)==0:
        n_gts = sum(cur_ig)
        cur_iou = [0,]*n_gts
    else:
        cur_iou = np.max(cur_iou,axis=0)
        cur_iou = cur_iou[cur_ig]
    curl = np.array([cc['keypoints'] for cc in cur_ann]).reshape(-1,14,3)
    assert len(cur_iou)==cur_b.shape[0]
    all_ious.extend(cur_iou)
    cur_area = cur_b[:,2]*cur_b[:,3]
    all_area.extend(cur_area)
    curn = np.sum(curl[:,:,2]==0,axis=1)
    all_noccs.extend(curn)
    all_ndx.extend([ndx,]*cur_area.shape[0])
    all_ig.extend(cur_ig)
    in_h = J['images'][ndx]['height']
    in_w = J['images'][ndx]['width']
    scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz,imresize_expand=conf.imresize_expand)
    all_scale.extend([scale,]*cur_area.shape[0])

    gt_id = J['images'][ndx]['id']
    pndx = ee_g.params.imgIds.index(gt_id)

    cur_e = ee_g.evalImgs[pndx]
    cur_pred_ids = [cc['id'] for cc in cur_pred]
    # assert(cur_pred_ids == cur_e['dtIds'])
    cur_preds = np.array([cur_pred[cur_pred_ids.index(cc)]['keypoints'] for cc in cur_e['dtIds']]).reshape(-1,14,3)
    cur_gt_ids = [cc['id'] for cc in cur_ann]
    dt_matches = cur_e['dtMatches'][0,:].astype(int).tolist()
    dts = []
    for cc in cur_gt_ids:
        if dt_matches.count(cc)==1:
            dts.append(cur_preds[dt_matches.index(cc)])
        else:
            dts.append(dummy)
    gts = [cc for cc in curl]
    all_dt.extend(dts)
    all_gt.extend(gts)
    n_gt.append(len(gts))
    n_dt.append(len(cur_pred_ids))

all_ious = np.array(all_ious)
all_noccs = np.array(all_noccs)
all_area = np.array(all_area)
all_ndx = np.array(all_ndx)
all_scale = np.array(all_scale)
all_area = np.sqrt(all_area)*all_scale
all_ig = np.array(all_ig)<0.5
all_dt = np.array(all_dt)
all_gt = np.array(all_gt)
##
plt.figure()#37)
plt.clf()
# xx = pt.get_cmap(20,'coolwarm')
# xx[:,3] = 0.5
plt.scatter(all_noccs+np.random.rand(len(all_ious)),all_area,c=all_ious,marker='.',edgecolor='none',cmap='coolwarm')
ff()
plt.scatter(all_area,all_ious,c=(1-all_noccs/14),marker='.',edgecolor='none',cmap='coolwarm')

# for tr in np.arange(1,0,-0.05):
#     ss = (all_ious<=tr)&(all_ious>(tr-0.05))
#     nss = np.sum(ss)
#     plt.scatter(all_noccs[ss]+np.random.rand(np.sum(ss)),all_area[ss],c=np.tile(xx[int(tr*20+0.001)-1,None],[nss,1]),marker='.',edgecolor='none')

##
# load dekr results
# K = pt.pickle_load('/groups/branson/home/kabram/temp/tt.pkl')
no_gt = all_gt[:,:,2]!=0
d_gr = np.linalg.norm( (all_dt-all_gt)[:,:,:2]*scale,axis=-1)
dd_gr = [d[g] for d,g in zip(d_gr,no_gt)]
d_de = np.linalg.norm((K['all_dt']-all_gt)[:,:,:2]*scale,axis=-1)
dd_de = [d[g] for d,g in zip(d_de,no_gt)]
dx_gr = np.concatenate(dd_gr,axis=0)
dx_de = np.concatenate(dd_de,axis=0)

ds_gr = []
for d1 in dd_gr:
    if ~np.all(np.isnan(d1)):
        ds_gr.append(np.nanmean(d1))
    else:
        ds_gr.append(np.nan)
ds_de = []
for d1 in dd_de:
    if ~np.all(np.isnan(d1)):
        ds_de.append(np.nanmean(d1))
    else:
        ds_de.append(np.nan)
ds_gr = np.array(ds_gr)
ds_de = np.array(ds_de)

ds_de[np.isnan(ds_de)] = all_area[np.isnan(ds_de)]
ds_gr[np.isnan(ds_gr)] = all_area[np.isnan(ds_gr)]


## show example
J = pt.json_load(db_file)
# ndx = np.random.randint(len(J['images']))
im = cv2.imread(J['images'][ndx]['file_name'])
im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
vv = J['images'][ndx]
in_h = vv['height']
in_w = vv['width']
bb = np.array([aa['bbox'] for aa in J['annotations'] if (aa['image_id']==vv['id']) and ((aa['num_keypoints']>0) or (aa['iscrowd']==1))])
bb[:,2:] += bb[:,:2]
scale = mrd.get_scale_bbox([0, 0, in_h, in_w], conf.imsz)
plt.figure()#33)
plt.clf()
plt.imshow(im)
skel = np.array(J['categories'][0]['skeleton'])
# mdskl(res_grone[0]['locs_joint'][ndx]/scale,skel,cc='r')
mdskl(pp[ndx]/scale,skel,cc='r')
pp_h_c = pp_h[ndx].copy()/scale
# cc = res_hrnet[0]['conf'][ndx]
# pp_h_c[cc<0.2,:] = np.nan
mdskl(pp_h_c,skel,cc='b')
mdskl(ll[ndx]/scale,skel,cc='g')
plt.plot(bb[:,[0,2,2,0,0]].T,bb[:,[1,1,3,3,1]].T,'y')
ii = J['images'][ndx]['id']
mm_h = np.max(ee_h.ious[(ii,1)],axis=0)
mm_g = np.max(ee_g.ious[(ii,1)],axis=0)
xx = ee_g._gts[(ii,1)]
igg = np.array([xg['ignore'] for xg in xx])
print(np.sort(mm_g[igg<0.5])[::-1])
print(np.sort(mm_h[igg<0.5])[::-1])

#################
## edge effect

## setup the predictor
tstr = 'grone_hrnet_base_loss'

pred_fn, close_fn, model_file = apt.get_pred_fn('multi_mdn_joint_torch', conf, model_file=None, name=tstr)

## scores vs location
J = pt.json_load(db_file)
hmap = np.zeros([128,128])
all_hmap = []
for ndx in range(len(J['images'])):
    im = cv2.imread(J['images'][ndx]['file_name'])
    im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)

    height, width = conf.imsz
    # Get the original image dimensions
    original_height, original_width = im.shape[:2]

    # Calculate the aspect ratios
    aspect_ratio = original_width / original_height
    target_aspect_ratio = width / height

    # Determine the scaling factor
    if aspect_ratio > target_aspect_ratio:
        scale_factor = width / original_width
    else:
        scale_factor = height / original_height

    # Resize the image
    resized_image = cv2.resize(im, None, fx=scale_factor, fy=scale_factor)

    # Calculate the padding sizes
    pad_width = width - resized_image.shape[1]
    pad_height = height - resized_image.shape[0]

    # Calculate the padding amounts
    bottom = pad_height
    right = pad_width

    padded_image = cv2.copyMakeBorder(resized_image, 0, bottom, 0, right, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    p1 = pred_fn(padded_image[None],retrawpred=True)
    m_loc = np.unravel_index(np.argmax(p1['preds'][0][1].cpu().detach().numpy(),axis=None),p1['preds'][0][1].shape)[2:]
    hmap[m_loc] = max(hmap[m_loc],p1['conf_joint'][0,0])
    all_hmap.append(p1['preds'][0][1].cpu().detach().numpy())


## read and resize the image
J = pt.json_load(db_file)
ndx = 50;1710;30
im = cv2.imread(J['images'][ndx]['file_name'])
im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)

height, width = conf.imsz
# Get the original image dimensions
original_height, original_width = im.shape[:2]

# Calculate the aspect ratios
aspect_ratio = original_width / original_height
target_aspect_ratio = width / height

# Determine the scaling factor
if aspect_ratio > target_aspect_ratio:
    scale_factor = width / original_width
else:
    scale_factor = height / original_height

# Resize the image
resized_image = cv2.resize(im, None, fx=scale_factor, fy=scale_factor)

# Calculate the padding sizes
pad_width = width - resized_image.shape[1]
pad_height = height - resized_image.shape[0]

# Calculate the padding amounts
bottom = pad_height
right = pad_width


## pad and predict
shift_preds = []
shift_conf = []
shift_hmap = []
for px in range(500):
    if px>right:
        dx = px-right
        padded_image = cv2.copyMakeBorder(resized_image[:,:-dx], 0, bottom, 0+px, 0, cv2.BORDER_CONSTANT, value=[0, 0, 0])
    else:
        padded_image = cv2.copyMakeBorder(resized_image, 0, bottom, 0+px, right-px, cv2.BORDER_CONSTANT, value=[0, 0, 0])

    p1 = pred_fn(padded_image[None],retrawpred=True)
    shift_preds.append(p1['locs'])
    shift_conf.append(p1['conf_joint'])
    shift_hmap.append(p1['preds'][1][1].cpu().detach().numpy())

shift_preds = np.array(shift_preds)
shift_conf = np.array(shift_conf)
shift_hmap = np.array(shift_hmap)[:,0,0]

## cobmine predictions of different scales
csz = list(all_pp[0].shape)
csz[1] = csz[1]*nsc
comb_pp = np.ones(csz)*np.nan
comb_sc = np.ones(csz[:2])*np.nan
comb_ndx = np.ones(csz[:2],dtype=int)*-1
sz_1 = 230 #120
sz_2 = sz_1/2
sz_tr = [[100000,sz_1],[sz_1,0],[sz_2,0]]
for ndx in range(len(all_pp[0])):
    ps = np.array([aa[ndx] for aa in all_pp])
    dd = np.linalg.norm(ps[:,None,:,None]-ps[None,:,None],axis=-1).mean(axis=-1)

    n_done = 0
    for ix in range(2):
        cur_p = all_pp[ix][ndx]
        cur_sz = np.sqrt(np.prod(np.max(cur_p,axis=1)-np.min(cur_p,axis=1),axis=-1))
        for iy in range(ps.shape[1]):
            if np.all(np.isnan(cur_p[iy])):
                continue
            if (cur_sz[iy]<sz_tr[ix][1]) or (cur_sz[iy]>sz_tr[ix][0]):
                continue
            d_prev = np.linalg.norm(comb_pp[ndx,:n_done]-cur_p[iy,None],axis=-1).mean(axis=-1)
            d_sz = np.sqrt(np.prod(np.max(comb_pp[ndx,:n_done],axis=1)-np.min(comb_pp[ndx,:n_done],axis=1),axis=-1))
            if any(d_prev/d_sz<0.1):
                continue
            if all_res[ix][0]['conf_joint'][ndx,iy]<0:
                dd = np.linalg.norm(all_res[0][0]['locs'][ndx] - cur_p[None], axis=-1).mean(-1)/cur_sz[iy]
                if not np.any(dd<0.1):
                    continue
            comb_pp[ndx,n_done,:] = cur_p[iy]
            comb_sc[ndx,n_done] = all_res[ix][0]['conf_joint'][ndx,iy]
            comb_ndx[ndx,n_done] = ix
            n_done += 1


pp = comb_pp




## rescale and predict
import multiResData as mrd
from mmdet.core.bbox.iou_calculators.iou2d_calculator import bbox_overlaps
import torch
import tqdm
J = pt.json_load(db_file)
new_pp = pp.copy()
new_conf = comb_sc.copy()
obsz = conf.batch_size
oisz = conf.imsz
conf.batch_size = 1
conf.muti_pad = 1.25
conf.imsz = [int(np.round(200*conf.multi_pad/32))*32,int(np.round(200*conf.multi_pad/32))*32]
conf.multi_scale_by_bbox = True
conf.trx_align_theta = False
psz = np.sqrt(np.prod(np.max(pp,axis=-2)-np.min(pp,axis=-2),axis=-1))
pfn,cfn,mf = apt.get_pred_fn('multi_mdn_joint_torch',conf,name=tstr)
show = False
for ndx in tqdm.tqdm(range(pp.shape[0])):
    im = cv2.imread(J['images'][ndx]['file_name'])
    im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)
    vv = J['images'][ndx]
    in_h = vv['height']
    in_w = vv['width']
    scale = mrd.get_scale_bbox([0, 0, in_h, in_w], oisz)

    sp = np.where((psz[ndx]/scale)<200)[0]
    low_sc = np.where( (comb_sc[ndx]<-5)&(psz[ndx]/scale>200))[0]
    new_pp[ndx,low_sc] = np.nan
    new_conf[ndx,low_sc] = -1
    for si in sp:
        curp = pp[ndx,si]/scale
        bbox = np.min(curp,axis=-2).tolist() + np.max(curp,axis=-2).tolist()
        pctr = (np.max(curp,axis=-2)+np.min(curp,axis=-2))/2
        curi,newp,sc = mrd.crop_patch_trx(conf,im,pctr[0],pctr[1],0,curp,bbox)
        cur_res = pfn(curi[None])
        curl = cur_res['locs'][0][cur_res['conf_joint'][0]>-2]

        dold = np.linalg.norm(curl-newp[None],axis=-1)
        newp_bbox = np.min(newp,axis=0).tolist() + np.max(newp,axis=0).tolist()
        curl_bbox = np.concatenate([np.min(curl,axis=1), np.max(curl,axis=1)],axis=-1)
        if curl_bbox.size==0:
            continue
        bov = bbox_overlaps(torch.Tensor([newp_bbox]),torch.Tensor(curl_bbox)).detach().numpy()
        sel_id = np.argmax(bov[0])

        if bov[0,sel_id]>0.5:
            new_l = ((curl[sel_id]-conf.imsz[0]/2)/sc+pctr)*scale
            new_sz = np.sqrt(np.prod(np.max(new_l,axis=0)-np.min(new_l,axis=0)))*scale
            d1 = np.linalg.norm(new_pp[ndx, :si] - new_l[None], axis=-1).mean(axis=-1)/new_sz
            if np.any(d1<0.2):
                new_pp[ndx, si] = np.nan
                new_conf[ndx, si] = -1
            else:
                new_pp[ndx,si] = new_l
                new_conf[ndx,si] = cur_res['conf_joint'][0][cur_res['conf_joint'][0]>-2][sel_id]
        else:
            new_pp[ndx,si] = np.nan
            new_conf[ndx,si] = -1

        if show:
            ff();
            imshow(curi)
            cc = cur_res['locs'][0][cur_res['conf_joint'][0]>-2]
            mdskl(cc, skel, cc='r');
            dskl(newp, skel, cc='g')


conf.imsz = oisz


## examples with false positive


cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
cocoEval.evaluate()
ee_g = cocoEval
fp_ndx = []
for ndx in range(len(J['images'])):
    cur_iou = ee_g.ious[(J['images'][ndx]['id'],1)]
    if len(cur_iou)==0: continue
    if cur_iou.shape[0]>cur_iou.shape[1]:
        fp_ndx.append(ndx)

## find area thresh for multi scale
all_eeg = []
all_aa = []
all_ii = []
for sc in range(nsc):
    pp = all_res[sc][0]['locs']/2**sc
    import multiResData as mrd
    J = pt.json_load(db_file)
    ex_ann = J['annotations'][0]
    pred_anns = []
    count = 0
    for ndx,vv in enumerate(J['images']):
        in_h = vv['height']
        in_w = vv['width']
        scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz)
        for ix in range(pp[ndx].shape[0]):
            if np.all(np.isnan(pp[ndx,ix])):
                continue
            cur_ann = ex_ann.copy()
            cur_ann['image_id'] = vv['id']
            cur_ann['score'] = (all_res[sc][0]['conf_joint'][ndx,ix]+20)/40#np.mean(res[0]['conf'][ndx,ix])
            curp = np.ones([conf.n_classes,3])*2
            curp[:,:2] = pp[ndx,ix]/scale
            cur_ann['keypoints'] = curp.flatten().tolist()
            cur_ann['num_keypoints'] = 14
            cur_ann['id'] = count
            count += 1
            pred_anns.append(cur_ann)

    J['annotations'] = pred_anns
    pred_file = f'{conf.cachedir}/pred_{"val" if val else "full"}.json'
    with open(pred_file,'w') as fid:
        json.dump(J,fid)

    from crowdposetools.coco import COCO
    from crowdposetools.cocoeval import COCOeval

    cocoGt = COCO(db_file)
    cocoGt.loadAnns()
    cocoDt = COCO(pred_file)
    cocoDt.loadAnns()
    cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
    cocoEval.evaluate()
    ee_g = cocoEval
    all_ious = []
    all_noccs = []
    all_area = []
    all_ndx = []
    all_scale = []
    # cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
    # cocoEval.evaluate()
    # ee_g = cocoEval
    for ndx in range(len(J['images'])):
        cur_iou = ee_g.ious[(J['images'][ndx]['id'], 1)]
        if len(cur_iou) == 0:
            continue
        cur_iou = np.max(cur_iou, axis=0)
        cur_ann = ee_g._gts[J['images'][ndx]['id'], 1]
        cur_ig = np.array([cc['ignore'] for cc in cur_ann]) < 0.5
        cur_iou = cur_iou[cur_ig]
        cur_ann = np.array([cc for cc in cur_ann if cc['ignore'] < 0.5])
        all_ious.extend(cur_iou)
        curl = np.array([cc['keypoints'] for cc in cur_ann]).reshape(-1, 14, 3)
        cur_b = np.array([cc['bbox'] for cc in cur_ann])
        cur_area = cur_b[:, 2] * cur_b[:, 3]
        all_area.extend(cur_area)
        curn = np.sum(curl[:, :, 2] == 0, axis=1)
        all_noccs.extend(curn)
        all_ndx.extend([ndx, ] * cur_area.shape[0])
        in_h = J['images'][ndx]['height']
        in_w = J['images'][ndx]['width']
        scale = mrd.get_scale_bbox([0, 0, in_h, in_w], conf.imsz)
        all_scale.extend([scale, ] * cur_area.shape[0])

    all_ious = np.array(all_ious)
    all_noccs = np.array(all_noccs)
    all_area = np.array(all_area)
    all_ndx = np.array(all_ndx)
    all_scale = np.array(all_scale)
    all_area = np.sqrt(all_area) * all_scale
    all_ii.append(all_ious)
    all_aa.append(all_area)

    all_eeg.append(cocoEval)

ff(); plt.hist([(all_aa[0])[all_ii[0]<all_ii[1]],(all_aa[0])[all_ii[0]>all_ii[1]]],np.arange(0,400,20),width=10)
# ff(); plt.hist([(all_aa[0])[all_ii[1]<all_ii[2]],(all_aa[0])[all_ii[1]>all_ii[2]]],np.arange(0,400,20),width=10)
# ff(); plt.hist([(all_aa[0])[all_ii[0]<all_ii[2]],(all_aa[0])[all_ii[0]>all_ii[2]]],np.arange(0,400,20),width=10)

## combine hrnet from multi_hrnet and grone
conf.op_affinity_graph = np.array(J['categories'][0]['skeleton'])
res_grone = res
res_hrnet = apt.classify_db_all(model_type='multi_mmpose',db_file=db_file,conf=conf,name='hrnet')
pp_h = res_hrnet[0]['locs']

import multiResData as mrd
J = pt.json_load(db_file)
ex_ann = J['annotations'][0]
pred_anns = []
count = 0
for ndx,vv in enumerate(J['images']):
    in_h = vv['height']
    in_w = vv['width']
    scale = mrd.get_scale_bbox([0,0,in_h,in_w],conf.imsz)
    for ix in range(pp_h[ndx].shape[0]):
        if np.all(np.isnan(pp_h[ndx,ix])):
            continue
        cur_ann = ex_ann.copy()
        cur_ann['image_id'] = vv['id']
        cur_ann['score'] = np.mean(res[0]['conf'][ndx,ix])
        curp = np.ones([conf.n_classes,3])*2
        curp[:,:2] = pp_h[ndx,ix]/scale
        cur_ann['keypoints'] = curp.flatten().tolist()
        cur_ann['num_keypoints'] = 14
        cur_ann['id'] = count
        count += 1
        pred_anns.append(cur_ann)

J['annotations'] = pred_anns
pred_file = f'{conf.cachedir}/pred_{"val" if val else "full"}.json'
with open(pred_file,'w') as fid:
    json.dump(J,fid)

from crowdposetools.coco import COCO
from crowdposetools.cocoeval import COCOeval

cocoGt = COCO(db_file)
cocoGt.loadAnns()
cocoDt = COCO(pred_file)
cocoDt.loadAnns()
cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
cocoEval.evaluate()
ee_h = cocoEval

##
from scipy.optimize import linear_sum_assignment
from reuse import *
pp_grone = res_grone[0]['locs_joint']
pp_hrnet = res[0]['locs']
pp_match = pp_grone.copy()
mm_grone = np.ones([len(pp_grone),pp_grone.shape[1],14])*np.nan
mm_hrnet = np.ones([len(pp_grone),pp_grone.shape[1],14])*np.nan
for ndx in range(len(pp_grone)):
    ng = ~np.isnan(pp_grone[ndx][:,0,0])
    nh = np.all(~np.isnan(pp_hrnet[ndx][:,:,0]),axis=1)
    dd_g1 = np.linalg.norm(pp_grone[ndx,:,None]-ll[ndx,None],axis=-1)
    dd_g = find_dist_match(dd_g1[None])
    mm_grone[ndx] = dd_g[0]
    dd_h1 = np.linalg.norm(pp_hrnet[ndx,:,None]-ll[ndx,None],axis=-1)
    dd_h = find_dist_match(dd_h1[None])
    mm_hrnet[ndx] = dd_h[0]
    for ix in range(pp_grone[ndx].shape[1]):
        dd = np.linalg.norm(pp_grone[ndx][ng,None,ix]-pp_hrnet[ndx][None,nh,ix],axis=-1)
        gids,hids = linear_sum_assignment(dd)
        for g,h in zip(gids,hids):
            if dd[g,h]<20:
                pp_match[ndx,g,ix] = pp_hrnet[ndx,h,ix]



## do iterative training?

import json
import os
import ap36_train as a36
from reuse import *
import pickle
bdir = '/groups/branson/bransonlab/mayank/data/crowdpose'
idir = f'{bdir}/images'

val = True
force = False
round = 0
n_train = 500

np.random.seed(50)
if val:
    train_file = f'crowdpose_train.json'
    val_file = f'crowdpose_val.json'
else:
    train_file = f'crowdpose_trainval.json'
    val_file = f'crowdpose_test.json'


from poseConfig import conf
# conf.imsz = [800,800]
conf.imsz = [512,640]
J = pt.json_load(f'{bdir}/{train_file}')
ii = np.array([jj['image_id'] for jj in J['annotations']])
uvs, counts = np.unique(ii,return_counts=True)
max_n = np.max(counts)
min_n = np.min(counts)
conf.max_n_animals = max_n
conf.min_n_animals = min_n
conf.is_multi = True
conf.expname = 'crowdpose'
conf.db_format = 'coco'
conf.n_classes = 14
conf.scale_factor_range = 1.5
conf.rrange = 90
conf.trange = conf.imsz[0]/10
conf.horz_flip = True
conf.flipLandmarkMatches = {'0':1,'1':0,'2':3,'3':2,'4':5,'5':4,'6':7,'7':6,'8':9,'9':8,'10':11,'11':10}
conf.multi_scale_by_bbox = False
conf.multi_loss_mask = False
conf.check_bounds_distort = True
conf.batch_size = 32
conf.dl_steps = 20000

conf.cachedir = f'{bdir}/round_{round}'
os.makedirs(conf.cachedir,exist_ok=True)

ims = np.random.permutation(len(J['images']))
ii = np.array([jj['id'] for jj in J['images']])
sel_ims = ii[ims[:n_train]]

with open(f'{conf.cachedir}/sel_ims.pkl','wb') as fid:
    pickle.dump(sel_ims,fid)

if ~os.path.exists(f'{conf.cachedir}/train_TF.json') or force:
    J = pt.json_load(f'{bdir}/{train_file}')
    for vv in J['images']:
        vv['file_name'] = os.path.join(idir,vv['file_name'])

    sel_vv = []
    for vv in J['annotations']:
        vv['area'] = 100
        if vv['image_id'] in sel_ims:
            sel_vv.append(vv)

    J['annotations'] = sel_vv
    with open(f'{conf.cachedir}/train_TF.json','w') as fid:
        json.dump(J,fid)

    # do the same for val
    J = pt.json_load(f'{bdir}/{val_file}')
    for vv in J['images']:
        vv['file_name'] = os.path.join(idir,vv['file_name'])

    for vv in J['annotations']:
        vv['area'] = 100

    with open(f'{conf.cachedir}/val_TF.json','w') as fid:
        json.dump(J,fid)

a36.train_bsub(conf,'multi_mdn_joint_torch','grone',f'crowpose_round_{round}',numcores=8)

#######
### predictions for interactive training

## resize images to [512,512]

import json
import os
import TrkFile
from reuse import *
import multiResData as mrd

out_im_dir = '/groups/branson/bransonlab/mayank/data/crowdpose/images_resize'
in_im_dir = '/groups/branson/bransonlab/mayank/data/crowdpose/images'
os.makedirs(out_im_dir,exist_ok=True)

imresize_expand = conf.imresize_expand
conf.imresize_expand = False

ann_file = conf.cachedir+'/train_TF.json'
ddl_dummy = mrd.coco_loader(conf,ann_file,False)

for imf in os.listdir(in_im_dir):
    im = cv2.imread(f'{in_im_dir}/{imf}')
    # im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    im,scale = ddl_dummy.pad_resize(im)
    cv2.imwrite(f'{out_im_dir}/{imf}',im)

conf.imresize_expand = imresize_expand

## create trk file with labels

import json
import os
import TrkFile
from reuse import *
import multiResData as mrd

out_im_dir = '/groups/branson/bransonlab/mayank/data/crowdpose/images_resize'
os.makedirs(out_im_dir,exist_ok=True)
out_sz = [512,512]
ann_file = conf.cachedir+'/train_TF.json'
A = pt.json_load(ann_file)
imf = np.array([int(aa['id']) for aa in A['images']])
ann2im = np.array([aa['image_id'] for aa in A['annotations']])
kpts = np.array([aa['keypoints'] for aa in A['annotations']]).reshape([-1,14,3])
max_n = max(imf)-100000+1
n_animal = 30
npts = 14

p = [np.ones([npts,2,max_n]).astype('float')*np.nan for _ in range(n_animal)]
pTrkTS = [np.ones([npts,max_n]).astype('float')*-np.inf for _ in range(n_animal)]
pTrkTag = [np.zeros([npts,max_n]).astype('bool') for _ in range(n_animal)]
pTrkConf = [np.ones([npts,max_n]).astype('float') for _ in range(n_animal)]

ignore = []
imresize_expand = conf.imresize_expand
conf.imresize_expand = False

ddl_dummy = mrd.coco_loader(conf,ann_file,False)
conf.imresze_expand = False
for ndx in range(len(imf)):
    im = cv2.imread(A['images'][ndx]['file_name'])
    im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
    im,scale = ddl_dummy.pad_resize(im)
    selann = np.where(ann2im==imf[ndx])[0]
    im_id = imf[ndx]-100000
    for ix in range(len(selann)):
        if A['annotations'][selann[ix]]['ignore']==1:
            ignore.append([im_id,A['annotations'][selann[ix]]['bbox']])
        else:
            if np.all(kpts[selann[ix]][:,2]==0):
                print(f'skipping {ndx}:{ix},{selann[ix]}')
            curann = kpts[selann[ix]]*scale
            p[ix][:,:,im_id] = curann[:,:2]
            p[ix][:,:,im_id][curann[:,2]==0] = np.inf
            pTrkTag[ix][:,im_id] = curann[:,2]<1

p1 = TrkFile.Tracklet(ntargets=n_animal,size_rest=(npts,2),defaultval=np.nan,dtype=float)
p1.setdata(data=p,startframes=np.zeros(n_animal).astype('int'),endframes=np.ones(n_animal).astype('int')*max_n)
pTrkTS1 = TrkFile.Tracklet(size_rest=(npts,),defaultval=-np.inf,dtype=float)
pTrkTS1.setdata(data=pTrkTS,startframes=np.zeros(n_animal).astype('int'),endframes=np.ones(n_animal).astype('int')*max_n)
pTrkTag1 = TrkFile.Tracklet(size_rest=(npts,),defaultval=False,dtype=bool)
pTrkTag1.setdata(data=pTrkTag,startframes=np.zeros(n_animal).astype('int'),endframes=np.ones(n_animal).astype('int')*max_n)
pTrkConf1 = TrkFile.Tracklet(size_rest=(npts,),defaultval=1,dtype=float)
pTrkConf1.setdata(data=pTrkConf,startframes=np.zeros(n_animal).astype('int'),endframes=np.ones(n_animal).astype('int')*max_n)

pred_trk = TrkFile.Trk(p=p1,pTrkTS=pTrkTS1,pTrkTag=pTrkTag1,pTrkConf=pTrkConf1)
pred_trk.save('/groups/branson/home/kabram/temp/crowdpose_train.trk',saveformat='tracklet')

aa = apt.to_mat(ignore)
mat_out = {'frm':np.array([bb[0] for bb in aa]),'bbox':np.array([bb[1] for bb in aa])}
from scipy import io
io.savemat('/groups/branson/home/kabram/temp/crowdpose_ignore.mat',dict(mat_out=mat_out))
# ex_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigB_20201212T163629_joint_grone_scale2.trk'
# cp_trk = TrkFile.Trk(ex_trk)

conf.imresize_expand = imresize_expand



####################################################################################################
####################################################################################################

## LEAP DATASETS

####################################################################################################
####################################################################################################

# installing sleap
# install mamba and miniforge3
# clone sleap (~/bransonlab/code/sleap)
# activate miniforge3 -- micromamba activate ~/miniforge3
# install sleap -- mamba env create -f environment_no_cuda.yml -n sleap
# if that cribs: conda config --set channel_priority disabled
# activate sleap -- conda activate /home/kabram@hhmi.org/miniforge3/envs/sleap
# code to generate the dataset: /groups/branson/bransonlab/mayank/code/sleap/sleap/sleap_dataset.py


from poseConfig import conf as in_conf
from copy import deepcopy
from reuse import *
import ap36_train as a36
import os
import json

def create_conf_sleap(cura,exp_dir,npts,imsz,min_n,max_n,flips):
    conf = deepcopy(in_conf)
    conf.imsz = imsz
    conf.save_step = 20000
    conf.maxckpt = 5
    conf.expname = f'sleap_{cura}'
    conf.coco_im_dir = ''
    conf.db_format = 'coco'
    conf.cachedir = exp_dir
    conf.n_classes = npts
    conf.ht_pts = [2, 4]
    conf.is_multi = True
    conf.horz_flip = False
    conf.predict_occluded = True
    conf.scale_factor_range = 1.5
    conf.rrange = 180
    conf.trange = min(conf.imsz)/10
    fm = {}
    for m in flips:
        fm[f'{m[0]}'] = m[1]
        fm[f'{m[1]}'] = m[0]
    conf.flipLandmarkMatches = fm

    skel = [[1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [4, 6], [6, 7], [7, 8], [4, 9], [9, 10], [10, 11], [5, 12],
            [12, 13], [13, 14], [5, 15], [15, 16], [16, 17]]
    skel = apt.to_py(skel)
    conf.op_affinity_graph = []
    conf.multi_scale_by_bbox = True
    conf.trx_align_theta = False
    conf.multi_loss_mask = False
    conf.check_bounds_distort = True
    conf.batch_size = 16
    conf.dl_steps = 100000
    conf.mmpose_pad = 1.
    conf.multi_crop_ims = False
    conf.multi_loss_mask = False
    conf.multi_frame_sz = conf.imsz
    conf.min_n_animals = min_n
    conf.max_n_animals = max_n

    return conf

ht_pts = {'mice_of': [0, 6], 'mice_hc': [0, 3], 'bees': [1, 2], 'gerbils': [0, 9], 'fly13': [0, 2]}


nets = [
        ['multi_mdn_joint_torch','grone',{}],
        ['multi_mmpose','cid',{'mmpose_net':'cid'}],
        ['multi_mmpose_new','dekr',{'mmpose_net':'dekr'}],
        ['multi_mmpose_new','dekr_hrformer',{'mmpose_net':'dekr','mmpose_dekr_backbone':'hrformer'}],
        ['multi_mdn_joint_torch','grone_hrnet',{'mdn_backbone':'hrnet'}],
        ['multi_mdn_joint_torch','grone_hrformer',{'mdn_backbone':'hrformer'}],
        ['multi_openpose','openpose',{'op_hires_ndeconv':0}],
        ['multi_openpose','openpose_4x',{'op_hires_ndeconv':2}],
]

td_nets = [
    [['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'},'detr+grone'],['mdn_joint_fpn','mdn_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False}]],
    [['detect_mmdetect','frcnn',{'stage':'first','mmdetect_net':'frcnn'},'frcnn+hrformer'],['mmpose','hrformer_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mmpose_net':'hrformer'}]],
    [['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'},'detr+grone_hrnet'],['mdn_joint_fpn','mdn_bbox_hrnet',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mdn_backbone':'hrnet'}]],
# [['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'}],['mmpose','vitpose_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mmpose_net':'vitpose'}]],
       ]

ht_first_hrnet = ['multi_mdn_joint_torch','td_grone_hrnet',{'stage':'first','flipLandmarkMatches':{},'mdn_backbone':'hrnet'},'grone_hrnet+grone_hrnet']
td_nets_ht = [
    [['multi_mdn_joint_torch','td_grone',{'stage':'first','flipLandmarkMatches':{}},'grone+grone'],['mdn_joint_fpn','mdn_ht',{'use_ht_trx':True,'stage':'second','is_multi':False,'rrange':15,'trx_align_theta':True}]],
    [ht_first_hrnet,['mdn_joint_fpn','mdn_ht_hrnet',{'use_ht_trx':True,'stage':'second','is_multi':False,'rrange':15,'trx_align_theta':True,'mdn_backbone':'hrnet'}]],
    [ht_first_hrnet,['mmpose','hrformer_ht',{'use_ht_trx':True,'stage':'second','is_multi':False,'rrange':15,'trx_align_theta':True,'mmpose_net':'hrformer'}]],
]


def unique_nets(net_list):
    # unique networks, by name, preserving order
    return list({net[1]: net for net in net_list}.values())


aconf = {}
flips = {}
aconf['fly13'] = {'horz_flip':True,'max_n_animals':2,'min_n_animals':2}
flips['fly13'] = [[3,4],[5,6],[7,8],[9,10],[11,12]]
aconf['gerbils'] = {'horz_flip':True,'max_n_animals':4,'min_n_animals':4}
flips['gerbils'] = [[1,2],[3,4]]
aconf['mice_of'] = {'horz_flip':True,'max_n_animals':5,'min_n_animals':1}
flips['mice_of'] = [[2,3],[4,5],[7,8],[9,10]]
aconf['mice_hc'] = {'horz_flip':True,'max_n_animals':2,'min_n_animals':2}
flips['mice_hc'] = [[1,2]]
aconf['bees'] = {'horz_flip':True,'max_n_animals':2,'min_n_animals':2}
flips['bees'] = [[3,5],[4,6],[7,9],[8,10],[11,13],[12,14],[15,17],[16,18],[19,20]]

names = ['mice_of','mice_hc','bees','gerbils','fly13']

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'


def net_settings(conf,net,name):
    # Batch size, number of steps and downsampling for each network and dataset. Every network gets a fresh conf, so
    # nothing carries over between networks. For grone, cid, dekr, grone_hrnet, td and bbox networks these are the
    # values that the models trained in March 2025 used.
    def use(batch_size=None,dl_steps=None,rescale=None):
        if batch_size is not None:
            conf.batch_size = batch_size
        if dl_steps is not None:
            conf.dl_steps = dl_steps
        if rescale is not None:
            conf.rescale = rescale

    bottom_up = [n[1] for n in nets]
    hrformer_bu = ['dekr_hrformer','grone_hrformer']
    openpose = ['openpose','openpose_4x']
    big_crop = ['hrformer_bbox','hrformer_ht','mdn_bbox_hrnet','mdn_ht_hrnet']

    if net in ['td_grone','td_grone_hrnet']:
        use(rescale=4)
    elif net in big_crop:
        if name in ['mice_hc','bees']:
            use(batch_size=8,dl_steps=200000)
    elif net in bottom_up:
        # input resolution
        if name == 'bees' or (name == 'mice_of' and net not in ['grone','cid']):
            use(rescale=2)
        # batch size and steps
        if net in hrformer_bu or name == 'bees':
            use(batch_size=4,dl_steps=400000)
        elif net in openpose:
            use(batch_size=8,dl_steps=200000)
        elif name == 'mice_of' and net in ['dekr','grone_hrnet']:
            use(batch_size=8,dl_steps=200000)
        elif name in ['mice_hc','gerbils'] and net in ['cid','dekr','grone_hrnet']:
            use(batch_size=8,dl_steps=200000)


def sleap_conf(name,net,split):
    # conf and train name for a bottom up network. split 'val' trains on train, 'full' trains on train+val
    cdir = f'{bdir}/{name}'
    L = pt.json_load(f'{cdir}/train_TF.json')
    npts = len(L['annotations'][0]['keypoints']) // 3
    im = cv2.imread(L['images'][0]['file_name'])
    conf = create_conf_sleap(name,cdir,npts,im.shape[:2],aconf[name]['max_n_animals'],aconf[name]['min_n_animals'],flips[name])
    conf.op_affinity_graph = L['categories'][0]['skeleton']
    conf.ht_pts = ht_pts[name]
    for kk,vv in aconf[name].items():
        setattr(conf,kk,vv)

    if split=='val':
        conf.trainfilename = 'train_TF'
        conf.valfilename = 'val_TF'
        tstr = '_val'
    else:
        conf.trainfilename = 'train_full_TF'
        conf.valfilename = 'test_TF'
        tstr = '_full'

    for kk, vv in net[2].items():
        setattr(conf, kk, vv)
    net_settings(conf,net[1],name)
    return conf, net[1]+tstr


def ht_stage1_file(name,fname):
    # The head-tail first stage files have 2 keypoints per animal but list all the keypoint names, which the current
    # code does not accept. Returns the name of a copy with matching categories, creating it if needed
    cdir = f'{bdir}/{name}'
    out_name = fname.replace('_stage1_ht_TF','_stage1_ht2_TF')
    if not os.path.exists(f'{cdir}/{out_name}.json'):
        J = pt.json_load(f'{cdir}/{fname}.json')
        cat = J['categories'][0]
        cat['keypoints'] = [cat['keypoints'][i] for i in ht_pts[name]]
        cat['skeleton'] = [[0,1]]
        with open(f'{cdir}/{out_name}.json','w') as fid:
            json.dump(J,fid)
    return out_name


def sleap_td_conf(name,net,split):
    # conf and train name for one stage of a two stage network
    cdir = f'{bdir}/{name}'
    stage = 0 if net[2]['stage'] == 'first' else 1
    ht_align = net[1] in [n[1] for pair in td_nets_ht for n in pair]
    estr = '_ht' if ht_align else ''
    tfile = 'train' if split=='val' else 'train_full'
    vfile = 'val' if split=='val' else 'test'

    V = pt.json_load(f'{cdir}/train_TF.json')
    npts = len(V['annotations'][0]['keypoints']) // 3
    J = pt.json_load(f'{cdir}/{tfile}_stage{stage+1}{estr}_TF.json')
    imsz = cv2.imread(J['images'][0]['file_name']).shape[0:2]

    conf = create_conf_sleap(name,cdir,npts,imsz,aconf[name]['max_n_animals'],aconf[name]['min_n_animals'],flips[name])
    conf.n_classes = 2 if (stage==0 and ht_align) else npts
    conf.trange = imsz[0]/10
    conf.multi_scale_by_bbox = False
    conf.ht_pts = ht_pts[name]
    for kk,vv in net[2].items():
        setattr(conf,kk,vv)
    for kk, vv in aconf[name].items():
        setattr(conf, kk, vv)
    conf.trainfilename = f'{tfile}_stage{stage+1}{estr}_TF'
    conf.valfilename = f'{vfile}_stage{stage+1}{estr}_TF'
    if ht_align and stage == 0:
        conf.trainfilename = ht_stage1_file(name,conf.trainfilename)
        conf.valfilename = ht_stage1_file(name,conf.valfilename)
    net_settings(conf, net[1], name)
    return conf, net[1] + ('' if split=='val' else '_full')


def all_sleap_nets():
    # every network that has to be trained, each stage of the two stage networks listed once
    return unique_nets(nets + [n for pair in td_nets + td_nets_ht for n in pair])


def train_sleap(name,net_name,split):
    # submit the training job for one network on one dataset
    net = {n[1]: n for n in all_sleap_nets()}[net_name]
    bottom_up = net_name in [n[1] for n in nets]
    conf, train_name = (sleap_conf if bottom_up else sleap_td_conf)(name,net,split)
    if net[0] == 'multi_mmpose_new' or 'vit' in net_name:
        sing_img = '/groups/branson/home/kabram/bransonlab/singularity/mmpose_1x.sif'
    elif net_name == 'grone_hrformer':
        # the ampere image's mmpose can't build GRONe's HRFormer backbone
        sing_img = '/groups/branson/home/kabram/bransonlab/singularity/hopper_pycharm.sif'
    else:
        sing_img = '/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif'
    job_name = net_name + name + train_name[len(net_name):] if bottom_up else net_name + '_' + name + train_name[len(net_name):]
    apt.gen_train_samples(conf,net[0],9,train_name,out_file=f'{bdir}/{name}/{train_name}_samples.mat')
    a36.train_bsub(conf,net[0],train_name,job_name,sing_img=sing_img,numcores=17 if bottom_up else 9,n_omp_threads=8 if bottom_up else 4)


## Train bottom up
split = 'val'  # 'val' trains on train, 'full' trains on train+val

for name in names:
    for net in nets:
        train_sleap(name,net[1],split)


## train top down

split = 'full'  # 'val' trains on train, 'full' trains on train+val
ht_align = False

for name in names:
    for net in unique_nets([n for pair in (td_nets_ht if ht_align else td_nets) for n in pair]):
        train_sleap(name,net[1],split)


## create 2nd stage training data for 2 stage. First stage dataset creation is in in sleap codebase

import os
import numpy as np
import cv2
from itertools import chain

bdir = '/groups/branson/bransonlab/mayank/data/sleap'
odir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'

names = ['mice_of', 'mice_hc', 'bees', 'gerbils', 'fly13']
ht_pts = {'mice_of': [0, 6], 'mice_hc': [0, 3], 'bees': [1, 2], 'gerbils': [0, 9], 'fly13': [0, 2]}

ht_align = True
from poseConfig import conf
import multiResData
import json

conf.multi_scale_by_bbox = False
if ht_align:
    estr = '_ht'
    conf.trx_align_theta = True
else:
    estr = ''
    conf.trx_align_theta = False


ttypes = ['train_full', 'train', 'val', 'test']

for name in names:

    for tt in ttypes:

        out_dir = f'{odir}/{name}'

        J_train = pt.json_load(f'{out_dir}/train_full_TF.json')
        all_bb = np.array([vv['bbox'] for vv in J_train['annotations']])
        bb_sz = all_bb[:, 2:]
        imult = 0.8
        isz = int(np.ceil(max(np.percentile(bb_sz, 95, axis=0)) * imult/32) * 32)
        conf.imsz = [isz, isz]

        J_train = pt.json_load(f'{out_dir}/{tt}_stage1{estr}_TF.json')

        npts = len(J_train['annotations'][0]['keypoints']) // 3
        conf.n_classes = npts
        im_dir = f'{out_dir}/{tt}_stage2{estr}_ims'
        os.makedirs(im_dir, exist_ok=True)

        train_ann = {'images': [], 'info': [], 'annotations': [], 'categories': J_train['categories']}
        train_info = {'ndx': 0, 'ann_ndx': 0, 'imdir': im_dir}

        out_fn = lambda data: apt.convert_to_coco(train_info, train_ann, data, conf)

        for selndx, cur_t in enumerate(J_train['annotations']):
            if cur_t['area'] < 0.1:
                continue
            cur_im_id = cur_t['image_id']
            cur_im = [vv for vv in J_train['images'] if vv['id'] == cur_im_id][0]['file_name']

            cur_frame = cv2.imread(cur_im, cv2.IMREAD_UNCHANGED)
            if cur_frame.ndim == 2:
                cur_frame = cur_frame[..., np.newaxis]
            else:
                cur_frame = cv2.cvtColor(cur_frame, cv2.COLOR_BGR2RGB)

            cur_locs = np.array(cur_t['keypoints']).reshape([-1, 3])

            cur_occ = 2 - cur_locs[:, 2]
            cur_locs = cur_locs[:, :2]
            cur_locs[cur_occ > 1.5, :] = np.nan

            cur_bbox = np.array(cur_t['bbox'])
            cur_bbox[2:] += cur_bbox[:2]
            cur_roi = np.array(cur_bbox).reshape([-1, 2])

            cur_out = out_fn

            info = [selndx, selndx, selndx]
            if ht_align:
                ht_locs = cur_locs[ht_pts[name], :].copy()
                ctr = ht_locs.mean(axis=0)
                if np.any(np.isnan(ctr)):
                    ctr = np.nanmean(cur_locs, axis=0)
                    theta = 0.
                else:
                    theta = np.arctan2(ht_locs[0, 1] - ht_locs[1, 1], ht_locs[0, 0] - ht_locs[1, 0])
            else:
                ctr = cur_roi.mean(axis=0)
                theta = 0

            curl = cur_locs.copy()
            cur_patch, curl, scale = multiResData.crop_patch_trx(conf, cur_frame, ctr[0], ctr[1], theta, curl,
                                                                 bbox=cur_bbox)

            data_out = {'im': cur_patch, 'locs': curl, 'info': info, 'occ': cur_occ}
            cur_out(data_out)

        with open(f'{out_dir}/{tt}_stage2{estr}_TF.json', 'w') as f:
            json.dump(train_ann, f)


## check status

split = 'full'
odir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'

# find the model files and check the status and iteration
import glob
import os
import datetime
missing = []
all_nets = all_sleap_nets()
for name in names:
    for net in all_nets:
        out_dir = f'{odir}/{name}'

        if split == 'val':
            if net in nets:
                tstr = '_val'
            else:
                tstr = ''
        else:
            tstr = '_full'

        model_str = f'{out_dir}/{net[1]+tstr}'
        # find all files that match the model_str and end with numbers
        models = glob.glob(f'{model_str}-*')

        if len(models)==0:
            print(f'{name} {net[1]:10s} No models found')
            missing.append([name, net])
            continue

        # select the model file with latest timestamp
        model = sorted(models,key=os.path.getmtime)[-1]

        # find the models number
        model_iter = int(model.split('-')[-1])

        model_ts = os.path.getmtime(model)

        # find date for march 8th 2025
        march_8 = datetime.datetime(2025,3,8).timestamp()
        # find if model_ts is older than March 8th
        if model_ts < march_8:
            print(f'{name:12s} {net[1]:20s} {model_iter} {model_ts} older than March 8th')
            missing.append([name, net])
            continue

        # print model_ts in human readable format
        model_ts = datetime.datetime.fromtimestamp(model_ts).strftime('%Y-%m-%d %H:%M:%S')

        print(f'{name:12s} {net[1]:20s} {model_iter} {model_ts}')




## do predictions


split = 'test'  # images to evaluate on: 'val' or 'test'
train_only = True  # for split 'test', evaluate the models trained on train only instead of on train+val
is_full_model = (split == 'test') and not train_only
res_tag = '_trainonly' if (split == 'test') and train_only else ''
import multiResData as mrd
import glob
import pickle
from itertools import chain


bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'

# every detector with every second stage network
td_nets_p = [[n1,n2] for n1 in unique_nets([t[0] for t in td_nets]) for n2 in unique_nets([t[1] for t in td_nets])]

net_labels = {'grone':'GRONe','grone_hrnet':'GRONe (HRNet)','grone_hrformer':'GRONe (HRFormer)','cid':'CiD','dekr':'DeKR',
              'dekr_hrformer':'DeKR (HRFormer)','openpose':'OpenPose','openpose_4x':'OpenPose 4x',
              'detr':'DeTR','frcnn':'FRCNN','td_grone':'GRONe','td_grone_hrnet':'GRONe (HRNet)',
              'mdn_bbox':'GRONe','mdn_bbox_hrnet':'GRONe (HRNet)','hrformer_bbox':'HRFormer',
              'mdn_ht':'GRONe','mdn_ht_hrnet':'GRONe (HRNet)','hrformer_ht':'HRFormer'}
ht_out_names = {'mdn_ht':'2stageHT','mdn_ht_hrnet':'2stageHT_hrnet_grone_hrnet','hrformer_ht':'2stageHT_hrnet_hrformer'}
second_suffix = {'mdn_bbox':'','hrformer_bbox':'_hrformer','mdn_bbox_hrnet':'_grone_hrnet'}


def load_trained_conf(cdir,name,train_name,net):
    # conf saved at training time. None if the network has not been trained
    tdata_str = f'{cdir}/sleap_{name}_{train_name}_traindata'
    if not os.path.exists(tdata_str) or not glob.glob(f'{cdir}/{train_name}-*'):
        return None
    conf = pt.pickle_load(tdata_str)[1]
    # grone_hrnet models trained in March 2025 saved only mdn_use_hrnet, which the current code ignores
    for kk in ['mdn_backbone','mmpose_dekr_backbone']:
        if kk in net[2]:
            setattr(conf,kk,net[2][kk])
    for kk in ['trainfilename','valfilename']:
        if getattr(conf,kk).endswith('_stage1_ht_TF'):
            setattr(conf,kk,ht_stage1_file(name,getattr(conf,kk)))
    return conf


all_nets_p = nets+td_nets_p+td_nets_ht
import json
mean_errs = []
ee_all =[]
sigma = 0.025
mAPs = []

out_dict = {}
missing = []
for name in names:
    dd_all = []
    cdir = f'{bdir}/{name}'

    L = pt.json_load(f'{cdir}/train_TF.json')
    npts = len(L['annotations'][0]['keypoints']) // 3

    im = cv2.imread(L['images'][0]['file_name'])
    conf = create_conf_sleap(name,cdir,npts,im.shape[:2],aconf[name]['max_n_animals'],aconf[name]['min_n_animals'],flips[name])
    conf.op_affinity_graph = L['categories'][0]['skeleton']
    for kk,vv in aconf[name].items():
        setattr(conf,kk,vv)

    conf.trainfilename = 'train_full_TF' if is_full_model else 'train_TF'
    conf.valfilename = f'{split}_TF'
    tstr = '_full' if is_full_model else '_val'

    valfile = f'{cdir}/{conf.valfilename}.json'
    aps = []
    J = pt.json_load(valfile)
    for aa in J['annotations']:
        kk = np.array(aa['keypoints']).reshape(-1, 3)
        vv = kk[:,2] > 0
        minx = np.min(kk[vv, 0])
        maxx = np.max(kk[vv, 0])
        miny = np.min(kk[vv, 1])
        maxy = np.max(kk[vv, 1])
        aa['bbox'] = [minx, miny, maxx - minx, maxy - miny]
        aa['area'] = aa['bbox'][2] * aa['bbox'][3]
    with open(valfile + '.orig_bbox', 'w') as fid:
        json.dump(J, fid)

    cur_dict = {}

    for net in all_nets_p:
        if len(net) == 2: # to be updated
            n1 = net[0]
            n2 = net[1]
            tname = n1[1] + ('_full' if is_full_model else '')
            tname2 = n2[1] + ('_full' if is_full_model else '')
            conf = load_trained_conf(cdir,name,tname,n1)
            conf2 = load_trained_conf(cdir,name,tname2,n2)
            if conf is None or conf2 is None:
                missing.append([name,net])
                continue
            if conf2.use_ht_trx:
                conf2.trx_align_theta = True

            # find timestamp of the model files
            mfile = glob.glob(f'{cdir}/{tname2}-*')
            mfile.sort(key=os.path.getmtime)
            if len(mfile)==0:
                continue
            mfile = mfile[-1]
            res_file = f'{cdir}/{tname}_{tname2}_{split}_res.mat'
            if os.path.exists(res_file) and os.path.getmtime(res_file) > os.path.getmtime(mfile):
                res = pt.pickle_load(res_file)

            else:
                try:
                    res = apt.classify_db_all(model_type=n1[0],db_file=valfile,conf=conf,name=tname,conf2=conf2,model_type2=n2[0],name2=tname2,fullret=True)
                    pickle.dump(res, open(res_file, 'wb'))
                except:
                    continue

        else:
            tname = f'{net[1]}{tstr}'
            conf = load_trained_conf(cdir,name,tname,net)
            if conf is None:
                missing.append([name,net])
                continue
            mfile = glob.glob(f'{cdir}/{tname}-*')
            # Find the latest model file
            mfile.sort(key=os.path.getmtime)
            mfile = mfile[-1]
            res_file = f'{cdir}/{tname}_{split}_res.mat'
            if os.path.exists(res_file) and os.path.getmtime(res_file) > os.path.getmtime(mfile):
                res = pt.pickle_load(res_file)
            else:
                try:
                    res = apt.classify_db_all(model_type=net[0],db_file=valfile,conf=conf,name=tname,fullret=True)
                    pickle.dump(res,open(res_file,'wb'))
                except:
                    continue


        preds,locs,info = res[:3]

        if 'locs' not in preds:
            missing.append([name,net])
            continue
        pp = preds['locs']
        dd = np.linalg.norm(pp[:,None]-locs[:,:,None],axis=-1)
        dd_m = find_dist_match(dd)
        dd_all.append(dd_m)

        out_nets = {}
        if len(net) == 2:
            out_type = 'TopDown'
            first, second = net[0][1], net[1][1]
            if second in ht_out_names:
                out_name = ht_out_names[second]
            else:
                out_name = '2stageBBox' + ('_frcnn' if first == 'frcnn' else '') + second_suffix[second]
            out_nets['first_stage'] = net_labels[first]
            out_nets['second_stage'] = net_labels[second]
        else:
            out_type = 'BottomUp'
            out_name = net[1]
            out_nets['first_stage'] = net_labels[net[1]]

        out_nets['type'] = out_type
        out_nets['preds'] = preds['locs']
        out_nets['conf'] = preds['conf']
        out_nets['labels'] = locs
        cur_dict['res_'+out_name] = out_nets

        # compute mAP
        ex_ann = J['annotations'][0]
        pred_anns = []
        comb_sc = np.mean(preds['conf'],axis=-1)
        count = 0
        for ndx, vv in enumerate(J['images']):
            scale = 1.
            for ix in range(pp[ndx].shape[0]):
                if np.all(np.isnan(pp[ndx, ix])):
                    continue
                cur_ann = ex_ann.copy()
                cur_ann['image_id'] = vv['id']
                cur_ann['score'] = comb_sc[ndx, ix]
                curp = np.ones([npts, 3]) * 2
                curp[:, :2] = pp[ndx, ix] / scale
                cur_ann['keypoints'] = curp.flatten().tolist()
                cur_ann['num_keypoints'] = npts
                cur_ann['id'] = count
                cur_ann['area'] = np.prod(np.max(curp[:, :2], axis=0) - np.min(curp[:, :2], axis=0)) * 0.53
                count += 1
                pred_anns.append(cur_ann)

        J['annotations'] = pred_anns
        if len(net) == 2:
            pred_file = f'{conf.cachedir}/pred_{split}{res_tag}_{n1[1]}_{n2[1]}.json'
        else:
            pred_file = f'{conf.cachedir}/pred_{split}{res_tag}_{net[1]}.json'
        with open(pred_file, 'w') as fid:
            json.dump(J, fid)

        from xtcocotools.coco import COCO
        from xtcocotools.cocoeval import COCOeval

        cocoGt = COCO(valfile + '.orig_bbox')
        cocoGt.loadAnns()
        cocoDt = COCO(pred_file)
        cocoDt.loadAnns()
        cocoEval = COCOeval(cocoGt, cocoDt, 'keypoints')
        cocoEval.sigmas = np.array([sigma,]*npts)
        cocoEval.evaluate()
        cocoEval.accumulate()
        cocoEval.summarize()

        ap = cocoEval.eval['precision'][:, :, 0, 0, 0].mean()
        aps.append(ap)

    ee_all.append(dd_all)
    mean_errs.append([name,[np.nanmean(ddx) for ddx in dd_all]])
    mAPs.append(aps)
    out_dict['sleap_'+name] = {'view_1':cur_dict,'type':'multi_animal'}

import hdf5storage as h5s
# the plain name is kept for the train+val models on test; other combinations get their own file
out_mat = 'sleap_results' if is_full_model else f'sleap_results_{split}{res_tag}'
h5s.savemat(f'/groups/branson/bransonlab/mayank/apt_results/{out_mat}.mat',out_dict,truncate_existing=True)

## Plot the results

split = 'test'
import multiResData as mrd
import glob
import pickle
from reuse import *

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'

all_n = nets+td_nets#+td_nets_ht
cc = pt.get_cmap(len(all_n)+1,'hsv')
sel_im = {}
for name in names:
    sel_im[name] = None

sel_im['mice_of'] = [17,0]
sel_im['gerbils'] = [10,2]
for name in names:
    n_names = []
    f = plt.figure(figsize=(8,8)); plt.title(name)
    cdir = f'{bdir}/{name}'
    valfile = f'{cdir}/test_TF.json'
    J = pt.json_load(valfile)

    all_jj = []
    for nndx,net in enumerate(all_n):
        if len(net) == 2: # to be updated
            n1 = net[0]
            n2 = net[1]
            tname = n1[1] + ('' if split=='val' else '_full')
            tname2 = n2[1] + ('' if split=='val' else '_full')
            res_file = f'{cdir}/{tname}_{tname2}_{split}_res.mat'
            label = n1[-1]
        else:
            tname = net[1] + ('_val' if split=='val' else '_full')
            res_file = f'{cdir}/{tname}_{split}_res.mat'
            label = net[1]

        if not os.path.exists(res_file):
            continue
        res = pt.pickle_load(res_file)
        n_names.append(label)


        preds,locs,info = res[:3]
        pp = preds['locs']
        # dd = np.linalg.norm(pp[:,None]-locs[:,:,None],axis=-1) # sorted by pp
        dd = np.linalg.norm(pp[:,:,None]-locs[:,None],axis=-1) # sorted by locs

        dd_m = find_dist_match(dd)
        vv = ~np.all(np.isnan(locs[...,0]),axis=-1)
        jj = np.sort(dd_m[vv],axis=0)

        if sel_im[name] is None:
            ajj = np.where(np.all(~np.isnan(locs[...,0]),axis=-1))
            ex_im = ajj[0][0]; ex_an = ajj[1][0]
            im = cv2.imread(J['images'][ex_im]['file_name'])
            im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
            ll = locs[ex_im,ex_an]
        else:
            ex_im,ex_an = sel_im[name]
            im = cv2.imread(J['images'][ex_im]['file_name'])
            im = cv2.cvtColor(im,cv2.COLOR_BGR2RGB)
            ll = locs[ex_im,ex_an]

        all_jj.append(jj)

    plt.imshow(im)
    for nndx1, n in enumerate(n_names):
        plt.plot([0, 0], [1, 1], c=cc[nndx1])
    plt.legend(n_names)
    plt.scatter(ll[:, 0], ll[:, 1], c='r', s=10, marker='+')

    for nndx,jj in enumerate(all_jj):
        for ix in range(jj.shape[1]):
            n_ex = np.count_nonzero(~np.isnan(locs[vv][...,ix,0]))
            st = n_ex*8//10
            n_t = n_ex-st
            th = np.arange(n_t) / n_t * np.pi * 2
            xj = jj[st:n_ex,ix] * np.sin(th)
            yj = jj[st:n_ex,ix] * np.cos(th)
            plt.scatter(xj + ll[ix,0], yj + ll[ix,1], c=cc[nndx], marker='.', alpha=0.5,s=2)
            min_jj = min([all_jj[nndx1][st,ix] for nndx1 in range(len(all_jj))])
            aa = np.maximum(0.5*min_jj/jj[st:n_ex,ix],0.05)
            aa[np.isnan(aa)] = 0
            for qx,idx in enumerate(range(st,n_ex-1)):
                plt.plot(xj[qx:qx+2] + ll[ix,0], yj[qx:qx+2] + ll[ix,1], color=cc[nndx], lw=2, alpha=aa[qx+1])
        # plt.scatter(xj + ll[None,:,0], yj + ll[None,:, 1], c=cc[nndx], marker='.',alpha=0.3)
        # plt.plot(xj + ll[None,:,0], yj + ll[None,:,1], color=cc[nndx], lw=1,alpha=0.3)
        sz = max(ll.max(axis=0)-ll.min(axis=0))+100
        llm = (ll.max(axis=0)+ll.min(axis=0))/2
        plt.xlim([llm[0]-sz/2,llm[0]+sz/2])
        plt.ylim([llm[1]-sz/2,llm[1]+sz/2])


    plt.axis('off')
    plt.tight_layout()
    plt.savefig(f'/groups/branson/home/kabram/temp/sleap_results_{name}.png',dpi=1200)
    plt.savefig(f'/groups/branson/home/kabram/temp/sleap_results_{name}.svg')


## Measure occlusion prediction accuracy
import glob
split = 'test'
ims,kpts = pt.read_coco('/groups/branson/bransonlab/mayank/apt_cache_2/sleap/mice_of/test_TF.json')
pr = pt.pickle_load('/groups/branson/home/kabram/temp/mice_of_sleap_res.p') # these are created in sleap code
pr = pr['res']
sleap_occ = np.isnan(pr[...,0])

tstr = '_full'
name = 'mice_of'
net = ['multi_mdn_joint_torch', 'grone', {}]
net1 = ['detect_mmdetect','detr',{'stage':'first','mmdetect_net':'detr'},'detr+hrformer'],['mmpose','hrformer_bbox',{'use_bbox_trx':True,'stage':'second','is_multi':False,'mmpose_net':'hrformer'}]
bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap'

cdir = f'{bdir}/{name}'

tdata_str = cdir + f'/sleap_{name}_{net[1]}{tstr}_traindata'
conf = pt.pickle_load(tdata_str)[1]
tname = f'{net[1]}{tstr}'
mfile = glob.glob(f'{cdir}/{tname}-*')
# Find the latest model file
mfile.sort(key=os.path.getmtime)
mfile = mfile[-1]
res_file = f'{cdir}/{tname}_{split}_res.mat'
res_file1 = '/groups/branson/bransonlab/mayank/apt_cache_2/sleap/mice_of/detr_hrformer_bbox_val_res.mat'

assert(os.path.exists(res_file) and os.path.getmtime(res_file) > os.path.getmtime(mfile))
res = pt.pickle_load(res_file)
res1 = pt.pickle_load(res_file1)

grone_occ = res[0]['occ']>0.5
hr_occ = res1[0]['conf']

nv = np.all(np.isnan(kpts[...,0]),axis=-1)

label_occ = kpts[...,2] < 0.5
kpts = kpts[...,:2]
kpts[label_occ] = np.nan

dd_gr = np.linalg.norm(kpts[:,None,...,:2]-res[0]['locs'][:,:,None],axis=-1)
dd_sl = np.linalg.norm(kpts[:,None,...,:2]-pr[:,:,None],axis=-1)
dd_hr = np.linalg.norm(kpts[:,None,...,:2]-res1[0]['locs'][:,:,None],axis=-1)

matched_occ_gr = np.ones([dd_gr.shape[0],dd_gr.shape[1],dd_gr.shape[3]])* np.nan
matched_occ_sl = np.ones([dd_gr.shape[0],dd_gr.shape[1],dd_gr.shape[3]])* np.nan
matched_occ_hr = np.ones([dd_gr.shape[0],dd_gr.shape[1],dd_gr.shape[3]])* np.nan

# find the closest match for each label in each image and the fill up the corresponding occlusion prediction

for ndx in range(dd_gr.shape[0]):
    yy = np.nanmean(dd_gr[ndx],axis=-1)
    sel2 = np.where(np.any(~np.isnan(yy), axis=0))[0]
    sel1 = np.where(np.any(~np.isnan(yy), axis=1))[0]
    cmat = yy[sel1][:,sel2]
    if cmat.size == 0:
        continue
    idx1, idx2 = opt.linear_sum_assignment(cmat)
    for ix, jx in zip(sel1[idx1], sel2[idx2]):
        matched_occ_gr[ndx, jx] = grone_occ[ndx, ix]

    yy = np.nanmean(dd_sl[ndx],axis=-1)
    sel2 = np.where(np.any(~np.isnan(yy), axis=0))[0]
    sel1 = np.where(np.any(~np.isnan(yy), axis=1))[0]
    cmat = yy[sel1][:,sel2]
    if cmat.size == 0:
        continue
    idx1, idx2 = opt.linear_sum_assignment(cmat)
    for ix, jx in zip(sel1[idx1], sel2[idx2]):
        matched_occ_sl[ndx, jx] = sleap_occ[ndx, ix]

    yy = np.nanmean(dd_hr[ndx],axis=-1)
    sel2 = np.where(np.any(~np.isnan(yy), axis=0))[0]
    sel1 = np.where(np.any(~np.isnan(yy), axis=1))[0]
    cmat = yy[sel1][:,sel2]
    if cmat.size == 0:
        continue
    idx1, idx2 = opt.linear_sum_assignment(cmat)
    for ix, jx in zip(sel1[idx1], sel2[idx2]):
        matched_occ_hr[ndx, jx] = hr_occ[ndx, ix]


import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score

f1_gr = f1_score(label_occ[~nv].flatten(), matched_occ_gr[~nv].flatten())
f1_sl = f1_score(label_occ[~nv].flatten(), matched_occ_sl[~nv].flatten())
nv_hr = nv | np.all(np.isnan(matched_occ_hr),axis=-1)
f1_hr = f1_score(label_occ[~nv_hr].flatten(), matched_occ_hr[~nv_hr].flatten()<0.2)


## list the SLEAP models that are missing
# Needs the definition cells of the LEAP DATASETS section (nets, aconf, net_settings, train_sleap ...)
import os
import glob
import datetime
import torch

check_nan = True  # also load the final checkpoints and list those with NaN weights. Takes a few minutes


def has_nan(obj):
    # True if any floating point tensor in a (nested) checkpoint contains NaN
    if torch.is_tensor(obj):
        return obj.is_floating_point() and bool(torch.isnan(obj).any())
    if isinstance(obj,dict):
        return any(has_nan(v) for v in obj.values())
    if isinstance(obj,(list,tuple)):
        return any(has_nan(v) for v in obj)
    return False


def sleap_model_status(name,net,split):
    # None if the model is fine, else the reason it needs to be trained
    bottom_up = net[1] in [n[1] for n in nets]
    conf, train_name = (sleap_conf if bottom_up else sleap_td_conf)(name,net,split)
    cdir = f'{bdir}/{name}'
    models = [m for m in glob.glob(f'{cdir}/{train_name}-*') if m.split('-')[-1].isdigit()]
    models = [m for m in models if os.path.getmtime(m) > datetime.datetime(2025,3,8).timestamp()]
    if not models:
        return 'not trained'
    last = max(models,key=lambda m: int(m.split('-')[-1]))
    last_iter = int(last.split('-')[-1])
    if last_iter < conf.dl_steps:
        return f'incomplete ({last_iter} of {conf.dl_steps})'
    if check_nan and net[0] != 'multi_openpose' and has_nan(torch.load(last,map_location='cpu',weights_only=False)):
        return 'NaN weights'
    return None


missing_models = []  # (dataset, network, split, reason)
for split in ['val','full']:
    for name in names:
        for net in all_sleap_nets():
            reason = sleap_model_status(name,net,split)
            if reason is not None:
                missing_models.append((name,net[1],split,reason))

for ndx,m in enumerate(missing_models):
    print(f'{ndx:3d} {m[0]:8s} {m[1]:16s} {m[2]:5s} {m[3]}')


## train selected missing models
sel_names = names                                # e.g. ['gerbils']
sel_nets = [n[1] for n in all_sleap_nets()]      # e.g. ['grone_hrformer','dekr_hrformer']
sel_splits = ['val','full']                      # 'val' trains on train, 'full' on train+val
dry_run = True                                   # only print what would be submitted

for name,net_name,split,reason in missing_models:
    if name in sel_names and net_name in sel_nets and split in sel_splits:
        print(f'{name} {net_name} {split}')
        if not dry_run:
            train_sleap(name,net_name,split)
