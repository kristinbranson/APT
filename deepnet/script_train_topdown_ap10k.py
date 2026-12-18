# json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1.json'
# test_json = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-val-split1.json'

# im_dir = '/groups/branson/bransonlab/datasets/ap-10k/data'
# exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap10k_topdown_full'

# ap36 = False

## AP 36K


json_file = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_train.json'
test_json = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_val.json'
im_dir = '/groups/branson/bransonlab/datasets/APT-36K/data'
exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown'

ap36 = True

## APTv2 cow

json_file = '/groups/branson/bransonlab/mayank/data/APTv2/annotations/train_annotations_cow.json'
test_json = '/groups/branson/bransonlab/mayank/data/APTv2/annotations/val_annotations_cow.json'
im_dir = '/groups/branson/bransonlab/mayank/data/APTv2/data'
exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/aptv2_topdown_cow'
##


##
# create conf

from reuse import *
import multiResData as mrd
from poseConfig import conf

os.makedirs(exp_dir,exist_ok=True)

imsz = [256,256]
conf.imsz = imsz
conf.save_step = 5000
conf.maxckpt = 2
if ap36:
    conf.expname = 'ap_36'
else:
    conf.expname = 'ap_10k'
conf.coco_im_dir = im_dir
conf.db_format = 'coco'
conf.cachedir = exp_dir
conf.n_classes = 17
conf.ht_pts = [2,4]
conf.is_multi=False
conf.horz_flip = True
conf.predict_occluded = True
conf.scale_factor_range = 1.5
conf.rrange = 70
conf.trange = 30; #50
mm = [[0,1],[5,8],[6,9],[7,10],[11,14],[12,15],[13,16]]
fm = {}
for m in mm:
    fm[f'{m[0]}'] = m[1]
    fm[f'{m[1]}'] = m[0]
conf.flipLandmarkMatches = fm

skel = [[1, 2], [1, 3], [2, 3], [3, 4], [4, 5], [4, 6], [6, 7], [7, 8], [4, 9], [9, 10], [10, 11], [5, 12],
 [12, 13], [13, 14], [5, 15], [15, 16], [16, 17]]
skel = apt.to_py(skel)
conf.op_affinity_graph = skel
conf.multi_scale_by_bbox = True
conf.trx_align_theta = False
conf.multi_loss_mask = False
conf.check_bounds_distort = False
conf.batch_size = 64
conf.dl_steps = int(600000*8/conf.batch_size)

net_type = 'mdn_joint_fpn'
train_name = 'ap_full_redo'

# conf.rescale = 0.5
# train_name += '_2x'

# conf.mdn_backbone = 'resnext101_32x8d'
# train_name = 'ap_full_next101'

# conf.mdn_backbone = 'resnext101_64x4d'
# train_name = 'ap_full_next101_64_dpred_0trange'

# conf.mdn_backbone = 'resnet101'
# train_name = 'ap_full_101_dpred'

# conf.mdn_backbone = 'resnet152'
# train_name = 'ap_full_152'

# conf.mdn_backbone = 'wide_resnet50_2'
# train_name = 'ap_full_wide'

# conf.mdn_backbone='wide_resnet101_2'
# train_name = 'ap_full_wide101'

conf.trange = 0
conf.mdn_use_hrnet = False
# train_name = 'ap_full_bsz64_lr'
# conf.learning_rate_multiplier = 8./conf.batch_size
# conf.learning_rate_multiplier = 0.05

#
# conf.learning_rate_multiplier = 0.05
# train_name +='_lr20'
#
#
# conf.mdn_dropout = 0.3
# train_name += '_do'

# net_type = 'mmpose'
# conf.mmpose_net = 'hrnet'
# train_name = 'hrnet_redo'

# conf.mmpose_net = 'hrnet_ap10k'
# train_name = 'hrnet_noshift'

conf.multi_scale_by_bbox = False


# train_filename = os.path.join(conf.cachedir, conf.trainfilename)
# train_sample = os.path.join(exp_dir,train_name+'_samples.mat')
# apt.gen_train_samples(conf, model_type=net_type, nsamples=90, train_name=train_name, out_file=train_sample,
                  # debug=True)
# print('Done generating training samples...')

module_name = 'Pose_{}'.format(net_type)
pose_module = __import__(module_name)
foo = getattr(pose_module, module_name)
self = foo(conf, name=train_name)

logging.info('Starting training...')
self.train_wrapper()


## train incremental random samples

from reuse import *
from copy import deepcopy
import json

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36_cow_inc'
full_json = os.path.join(bdir,'train_TF.json')
J = pt.json_load(full_json)
jq = np.array([jj['keypoints'] for jj in J['annotations']]).reshape([-1,17,3])
invalid = np.all(jq[:,:,2]==0,axis=1)
n_train = np.count_nonzero(~invalid)
jj = np.random.permutation(n_train)
inc_size = 40
n_grs = int(n_train/inc_size)
sel_ann = [jj for ndx,jj in enumerate(J['annotations']) if not invalid[ndx]]
J['annotations'] = sel_ann

## create the dirs and training json files
for ndx in range(n_grs):
    cur_sz = range((ndx+1)*inc_size)
    cur_sel = jj[cur_sz].tolist()
    J1 = deepcopy(J)
    J1['annotations'] = [J1['annotations'][ix] for ix in cur_sel]
    uid = np.unique([a['image_id'] for a in J1['annotations']])
    ims = J1['images']
    sel_ims = [ims[ndx] for ndx, i in enumerate(ims) if i['id'] in uid]
    J1['images'] = sel_ims
    cdir = bdir + f'/train_{ndx}'
    os.makedirs(cdir,exist_ok=True)
    with open(cdir + f'/train_TF.json','w') as f:
        json.dump(J1,f)

## submit training jobs
conf_json = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36_cow_inc/cow_config.json'
for ndx in range(n_grs):
    cmd = f'APT_interface.py {conf_json} -name cow_{ndx} -json_trn_file {bdir}/train_{ndx}/train_TF.json -conf_params cachedir \\"{bdir}/train_{ndx}\\" batch_size 16 -type mdn_joint_fpn -ignore_local 1 -cache {bdir} train -use_cache -skip_db'
    pt.submit_job(f'cow_inc_{ndx}',cmd,f'{bdir}/run_info','gpu_a100',sing_image='/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif')

## check accuracy
from reuse import *
from copy import deepcopy
import json

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36_cow_inc'

import ap36_train as a36
val_file = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown_cow/val_TF.json'
ppd = []
sigmas = np.array([0.2166795 , 0.25131507, 0.17772494, 0.10491352, 0.21059713,
       0.06632495, 0.06720452, 0.1181574 , 0.04116724, 0.05614614,
       0.09165499, 0.12134577, 0.12483779, 0.15246011, 0.06792352,
       0.08547075, 0.15197637])
# np.nanpercentile(ap[1],90,axis=0)/np.sqrt(41943)/2
dds = []
for ndx in range(n_grs):
    cdir = bdir + f'/train_{ndx}'
    C = pt.pickle_load(cdir + '/traindata')
    conf = C[1]
    conf.coco_im_dir = im_dir

    # imdir= '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown_cow/val'
    # ename = f'train_{ndx}'
    # conf = a36.create_conf_sa({},cdir,imdir,ename)
    ap = a36.compute_perf_sa(conf,'mdn_joint_fpn',val_file,'deepnet','',sigmas=sigmas)
    ppd.append(ap[0])
    dds.append(ap[1])

ppd = np.array(ppd)
dds = np.array(dds)

## do incremental training

# start with 120 labels which is ndx=2
import time
import json
from reuse import *
import ap36_train as a36

net_type = 'mdn_joint_fpn'
gap = 2
nadd = 40

bdir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36_cow_inc'
full_json = os.path.join(bdir,'train_TF.json')

rand_sample = True
# if rand_sample:
#     os.environ['CUDA_VISIBLE_DEVICES'] = ''

if rand_sample:
    r_start = 14
else:
    r_start = 1
val_file = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown_cow/val_TF.json'

for round in range(r_start,20):
    if round==1:
        prev_dir = bdir + '/train_4'
    else:
        prev_dir = bdir + f'/round_{round-1}'
        if rand_sample:
            prev_dir += '_rand'

    while True and round>r_start:
        time.sleep(300)
        prev_status = a36.get_status(f'cow_feedback_{round-1}{"_rand" if rand_sample else ""}',prev_dir + '/deepnet')
        if prev_status[0]:
            curt = time.strftime('%m%d%H%M')
            print(f'{curt}: {prev_status[2]} - {prev_status[1]}')
        else:
            break



    C = pt.pickle_load(prev_dir + '/traindata')
    conf = C[1]
    conf.coco_im_dir = im_dir

    preds,labels,_,_ = apt.classify_db_all(net_type,conf,full_json,name='deepnet',fullret=True)

    #
    ll = labels
    pp = preds['locs']
    ll[ll < -1000] = np.nan
    dd = np.linalg.norm(ll - pp, axis=-1)
    dd = np.nansum(dd,axis=-1)

    ord = np.argsort(dd)[::-1]

    j_prev = pt.json_load(prev_dir+ '/train_TF.json')
    j_full = pt.json_load(full_json)
    prev_ids = [jx['image_id'] for jx in j_prev['annotations']]
    to_add = []
    curndx = 0
    while len(to_add)<nadd*3 and (curndx<len(ord)):
        if ord[curndx] in prev_ids: curndx+=1; continue
        if len(to_add)==0: to_add.append(ord[curndx]); curndx+=1; continue
        if np.min(np.abs(np.array(to_add)-ord[curndx]))>gap:
            to_add.append(ord[curndx])
        curndx+=1

    if rand_sample:
        to_add = np.array(to_add)[np.random.permutation(nadd*3)]
    to_add = to_add[:nadd]
    print(list(zip(to_add,dd[to_add])))
    print(f'Distances percentile: {np.nanpercentile(dd,10)}:{np.nanpercentile(dd,90)}')

    j_full_ndx = np.array([jx['image_id'] for jx in j_full['annotations']])
    for ix in to_add:
        full_ix = np.where(j_full_ndx==ix)[0][0]
        j_prev['annotations'].append(j_full['annotations'][full_ix])

    uid = np.unique([a['image_id'] for a in j_prev['annotations']])
    ims = j_full['images']
    sel_ims = [ims[ndx] for ndx, i in enumerate(ims) if i['id'] in uid]
    j_prev['images'] = sel_ims
    print('Selected images..')
    print([s['id'] for s in sel_ims])

    cdir = bdir + f'/round_{round}{"_rand" if rand_sample else ""}'
    os.makedirs(cdir,exist_ok=True)
    with open(cdir + '/train_TF.json','w') as f:
        json.dump(j_prev,f)
    if not os.path.exists(cdir + '/val_TF.json'):
        os.symlink(val_file,cdir+'/val_TF.json')

    #
    conf_json = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36_cow_inc/cow_config.json'
    cmd = f'APT_interface.py {conf_json} -name cow_inc_{round} -json_trn_file {cdir}/train_TF.json -conf_params cachedir \\"{cdir}\\" batch_size 16 -type mdn_joint_fpn -ignore_local 1 -cache {bdir} train -use_cache -skip_db'
    pt.submit_job(f'cow_feedback_{round}{"_rand" if rand_sample else ""}',cmd,f'{bdir}/run_info','gpu_a100',sing_image='/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif')


##

from reuse import *
import ap36_train as a36
val_file = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown_cow/val_TF.json'
pp_fb = []
round = 1
rand_sample = True
sigmas = np.array([0.2166795 , 0.25131507, 0.17772494, 0.10491352, 0.21059713,
       0.06632495, 0.06720452, 0.1181574 , 0.04116724, 0.05614614,
       0.09165499, 0.12134577, 0.12483779, 0.15246011, 0.06792352,
       0.08547075, 0.15197637])
# np.nanpercentile(ap[1],90,axis=0)/np.sqrt(41943)/2
dds_fb = []

while True:

    cdir = bdir + f'/round_{round}{"_rand" if rand_sample else ""}'
    if not os.path.exists(cdir+'/traindata'):
        break
    C = pt.pickle_load(cdir + '/traindata')
    conf = C[1]
    conf.coco_im_dir = im_dir
    ap = a36.compute_perf_sa(conf,'mdn_joint_fpn',val_file,'deepnet','',sigmas=sigmas)
    pp_fb.append(ap[0])
    dds_fb.append(ap[1])
    round +=1

dds_fb = np.array(dds_fb)
#
plt.figure()
plt.plot(ppd)
plt.plot(np.concatenate([ppd[:5],pp_fb],axis=0))

##
dds1 = np.concatenate([dds[:5],dds_fb],axis=0)
f,ax_all = plt.subplots(5,6,figsize=(10,5))
ax_all = ax_all.flatten()
for ndx in range(dds1.shape[0]):
    ax = ax_all[ndx]
    ax.axis('off')
    so = np.argsort(np.nanmean(dds[ndx],axis=1))
    do = np.nanmean(dds[ndx,so],axis=1)
    ax.plot(do)
    so1 = np.argsort(np.nanmean(dds1[ndx],axis=1))
    do1 = np.nanmean(dds1[ndx,so1],axis=1)
    ax.plot(do1)

##
plt.figure()

line_colors = np.random.rand(30,3)

for ndx in range(dds1.shape[0]):
    so = np.argsort(np.nanmean(dds[ndx],axis=1))
    do = np.nanmean(dds[ndx,so],axis=1)
    so1 = np.argsort(np.nanmean(dds1[ndx],axis=1))
    do1 = np.nanmean(dds1[ndx,so1],axis=1)
    plt.plot(do,color=line_colors[ndx],linestyle='-')
    # plt.plot(do1,color=line_colors[ndx],linestyle='--')


##

from xtcocotools.coco import COCO
from xtcocotools.cocoeval import COCOeval

valfile = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown_cow/val_TF.json'

sigmas = [0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079, 0.072, 0.062, 0.107, 0.087, 0.089, 0.107,
          0.087, 0.089]

sigmas = np.array(sigmas)
vars = (sigmas * 2)**2
de = np.sqrt(vars*41943*2)

n_classes = 17
n_max_occ = 20

gt_json = valfile
J = pt.json_load(gt_json)
vx = np.sqrt(-np.log(0.75))
for ndx, i in enumerate(J['annotations']):
    cura = J['annotations'][ndx]
    lpts = np.array(cura['keypoints']).reshape([n_classes, 3]).astype('float64')
    dx = 1/np.sqrt(2)*de*vx
    newpts = lpts[:, :2] + dx[:, None]
    lpts[:, :2] = newpts
    cura['keypoints'] = lpts.flatten().tolist()
    cura['score'] = 1.

Jo = pt.json_load(gt_json)

out_file_p = os.path.join(conf.cachedir, 'pred_coco.json')
with open(out_file_p, 'w') as f:
    json.dump(J, f)

out_file_l = os.path.join(conf.cachedir, 'label_coco.json')
with open(out_file_l, 'w') as f:
    json.dump(Jo, f)

# coco evaluations

coco_gt = COCO(out_file_l)
coco_gt.loadAnns()

coco_dt = COCO(out_file_p)
coco_dt.loadAnns()

coco_eval = COCOeval(coco_gt, coco_dt, 'keypoints')
coco_eval.params.useSegm = None
# coco_eval.params.kpt_oks_sigmas = np.array(sigmas)
coco_eval.sigmas = np.array(sigmas)
coco_eval.evaluate()
# coco_eval.accumulate()
# coco_eval.summarize()
print(coco_eval.ious[(3,1)])

##

from reuse import *
J = pt.json_load(valfile)
sigmas = [0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079, 0.072, 0.062, 0.107, 0.087, 0.089, 0.107,
          0.087, 0.089]

sigmas = np.array(sigmas)
vars = (sigmas * 2)**2
de = np.sqrt(vars*41943*2)


for ndx,jj in enumerate(J['annotations']):
    cura = J['annotations'][ndx]
    lpts = np.array(cura['keypoints']).reshape([n_classes, 3]).astype('float64')
    if all(lpts[:,2] == 2):
        if ndx != 26:
            sndx = ndx
            indx = cura['image_id']
            break

ex_im = cv2.imread(J['images'][indx]['file_name'],cv2.IMREAD_COLOR)
ex_loc  = lpts[:,:2].copy()

f = plt.figure(figsize=(10,10))
ax = f.add_subplot(111)

if ex_im.ndim == 2:
    ax.imshow(ex_im, 'gray')
elif ex_im.shape[2] == 1:
    ax.imshow(ex_im[:, :, 0], 'gray')
else:
    ax.imshow(ex_im)

to_show = [0.25,0.5,0.75,0.9]
cmap = pt.get_cmap(len(to_show), 'cool')

for pts in range(ex_loc.shape[0]):
    for pp in range(len(to_show)):
        vx = np.sqrt(-np.log(to_show[pp]))
        mm = 1/np.sqrt(2)*de[pts]*vx
        c = plt.Circle(ex_loc[pts, :], mm, color=cmap[pp, :], fill=False)
        ax.add_patch(c)
ax.axis('off')

ax.set_xlim([0, ex_im.shape[1]])
ax.set_ylim([ex_im.shape[0], 0])

