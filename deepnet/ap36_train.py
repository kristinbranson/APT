import json
import multiResData as mrd
import os
import APT_interface as apt
import numpy as np
from reuse import *
from xtcocotools.coco import COCO
from xtcocotools.cocoeval import COCOeval
from poseConfig import conf as in_conf
from copy import deepcopy
import sys
import pickle
import tempfile
import subprocess
import glob
import re

tdir = '/groups/branson/home/kabram/del'


def create_conf_sa(in_dict,exp_dir,im_dir,expname):

    conf = deepcopy(in_conf)
    os.makedirs(exp_dir, exist_ok=True)

    imsz = [256, 256]
    conf.imsz = imsz
    conf.save_step = 5000
    conf.maxckpt = 2
    conf.expname = expname
    conf.coco_im_dir = im_dir
    conf.db_format = 'coco'
    conf.cachedir = exp_dir
    conf.dl_steps = 600000
    conf.n_classes = 17
    conf.ht_pts = [2, 4]
    conf.is_multi = False
    conf.horz_flip = True
    conf.predict_occluded = True
    conf.scale_factor_range = 1.5
    conf.rrange = 70
    conf.trange = 30
    mm = [[0, 1], [5, 8], [6, 9], [7, 10], [11, 14], [12, 15], [13, 16]]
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
    conf.dl_steps = int(600000*8/conf.batch_size)
    conf.mmpose_pad = 1.25
    for k,v in in_dict.items():
        conf.__dict__[k] = v

    return conf


def convert_to_orig(conf,pts, bbox):
    pts = pts.copy()
    bbox = bbox.copy()
    bbox[2:] += bbox[:2]
    psz_y, psz_x = conf.imsz
    scale = mrd.get_scale_bbox(bbox, [psz_y, psz_x])
    pts[..., 0] -= psz_x / 2 - 0.5
    pts[..., 1] -= psz_y / 2 - 0.5
    pts = pts / scale
    x = (bbox[0] + bbox[2]) / 2
    y = (bbox[1] + bbox[3]) / 2
    pts[..., 0] += x
    pts[..., 1] += y
    return pts


def compute_perf_sa(conf,net_type,valfile,train_name,exp_dir,ap36=True,model_file=None,sigmas=None,n_classes=17):
    conf.multi_scale_by_bbox = False
    preds, labels, info, model_file = apt.classify_db_all(net_type, conf, valfile, name=train_name, fullret=True,model_file=model_file)

    ll = labels
    pp = preds['locs']
    ll[ll < -1000] = np.nan
    dd = np.linalg.norm(ll - pp, axis=-1)

    if 'occ' in preds:
        occ_pred = preds['occ']
    else:
        occ_pred = preds['conf']

    cur_dist = dd

    prcs = [50, 75, 90, 95]
    vv = cur_dist.copy()
    mm = np.nanpercentile(vv, prcs, axis=0, interpolation='nearest')

    use_orig = False

    # convert the detections to coco format for evaluation
    #

    n_max_occ = 20

    n_occ = np.zeros(len(info))
    if use_orig:
        gt_json = test_json
        J = pt.json_load(test_json)
        for ndx, i in enumerate(info):
            cura = J['annotations'][i[1]]
            bbox = np.array(cura['bbox']).astype('float64')
            newpts = convert_to_orig(pp[ndx], bbox)
            lpts = np.array(cura['keypoints']).reshape([17, 3]).astype('float64')
            lpts[:, :2] = newpts
            cura['keypoints'] = lpts.flatten().tolist()
            assert (False, 'Update scores')
            cura['score'] = 1.
    else:
        gt_json = valfile
        J = pt.json_load(gt_json)
        for ndx, i in enumerate(info):
            cura = J['annotations'][ndx]
            n_occ[ndx] = np.count_nonzero(np.array(cura['keypoints'][2::3]) == 0)
            newpts = pp[ndx]
            lpts = np.array(cura['keypoints']).reshape([n_classes, 3]).astype('float64')
            lpts[:, :2] = newpts
            cura['keypoints'] = lpts.flatten().tolist()
            if 'occ' not in preds:
                cc = preds['conf'][ndx]
                k_scores = cc[cc > 0.2]
                if len(k_scores) > 0:
                    cur_s = np.mean(k_scores)
                else:
                    cur_s = 0.
                cura['score'] = cur_s
            else:
                # cc = np.clip(1-preds['occ'][ndx],0,1)
                # cc = np.ones_like(preds['occ'][ndx])
                cc = preds['conf'][ndx]
                occ = preds['occ'][ndx]
                cc = cc.mean()
                # cc = np.exp(-np.clip(cc,0,25).mean()/100)
                # cc = (1/np.clip(cc,1,25)).mean()

                # cc_min = np.percentile(preds['conf'].mean(axis=1),2)
                # cc_max = np.percentile(preds['conf'].mean(axis=1),90)
                # cc =  (cc.mean()-cc_min)/(cc_max-cc_min)
                cc1 = preds['conf_joint'][ndx]
                cc_min = np.percentile(preds['conf_joint'], 2)
                cc_max = np.percentile(preds['conf_joint'], 90)
                cc1 = (cc1 - cc_min) / (cc_max - cc_min)
                cura['score'] = np.clip(cc, 0, 1)

    Jo = pt.json_load(gt_json)
    to_keep = np.where(n_occ <= n_max_occ)[0]
    Jo['annotations'] = [a for ndx, a in enumerate(Jo['annotations']) if ndx in to_keep]
    J['annotations'] = [a for ndx, a in enumerate(J['annotations']) if ndx in to_keep]

    out_file_p = os.path.join(conf.cachedir, 'pred_coco.json')
    with open(out_file_p, 'w') as f:
        json.dump(J, f)

    out_file_l = os.path.join(conf.cachedir, 'label_coco.json')
    with open(out_file_l, 'w') as f:
        json.dump(Jo, f)

    # coco evaluations

    if sigmas is None:
        sigmas = [0.025, 0.025, 0.026, 0.035, 0.035, 0.079, 0.072, 0.062, 0.079, 0.072, 0.062, 0.107, 0.087, 0.089, 0.107,
              0.087, 0.089]

    coco_gt = COCO(out_file_l)
    coco_gt.loadAnns()

    coco_dt = COCO(out_file_p)
    coco_dt.loadAnns()

    coco_eval = COCOeval(coco_gt, coco_dt, 'keypoints')
    coco_eval.params.useSegm = None
    # coco_eval.params.kpt_oks_sigmas = np.array(sigmas)
    coco_eval.sigmas = np.array(sigmas)
    coco_eval.evaluate()
    coco_eval.accumulate()
    coco_eval.summarize()

    ap = coco_eval.eval['precision'][:,:,0,0,0].mean()
    ap50 = coco_eval.eval['precision'][0,:,0,0,0].mean()
    ap75 = coco_eval.eval['precision'][5,:,0,0,0].mean()
    return [ap,ap50,ap75],dd,mm, occ_pred, ll,pp


def write_coco_single_animal(conf,im_dir,ann_file,out_file,out_im_dir,pad,force=False):

    skeleton = [[i, i + 1] for i in range(conf.n_classes - 1)]
    names = ['pt_{}'.format(i) for i in range(conf.n_classes)]
    categories = [{'id': 1, 'skeleton': skeleton, 'keypoints': names, 'super_category': 'fly', 'name': 'fly'},
                  {'id': 2, 'super_category': 'neg_box', 'name': 'neg_box'}]

    tann = {'images': [], 'info': [], 'annotations': [], 'categories': categories}
    tinfo = {'ndx': 0, 'ann_ndx': 0,    'imdir': os.path.join(conf.cachedir, out_im_dir)}
    os.makedirs(tinfo['imdir'], exist_ok=True)


    ann = pt.json_load(ann_file)
    count = 0
    pad_mult = 1-1/(1+pad)
    for ima in ann['images']:
        id = ima['id']
        im = cv2.imread(os.path.join(im_dir,ima['file_name']), cv2.IMREAD_UNCHANGED)
        if im.ndim > 2:
            im = cv2.cvtColor(im, cv2.COLOR_BGR2RGB)

        for andx,a in enumerate(ann['annotations']):
            if a['image_id'] != id: continue
            pts = np.array(a['keypoints']).reshape([conf.n_classes,3]).astype('float')
            locs = pts[:,:2]
            occ = pts[:,2]
            locs[occ==0,:] = np.nan
            occ = occ<1.5
            bbox = np.array(a['bbox'])
            bbox[2:] += bbox[:2]
            x,y = (bbox[:2]+bbox[2:])/2
            w,h = bbox[2:]-bbox[:2]
            bbox[0] -= pad_mult/2*w
            bbox[2] += pad_mult/2*w
            bbox[1] -= pad_mult/2*h
            bbox[3] += pad_mult/2*h

            if conf.trx_align_theta:
                hx,hy = pts[conf.ht_pts[0],:2]
                tx,ty = pts[conf.ht_pts[1],:2]
                theta = np.arctan2(hy-ty,hx-tx)
            else:
                theta = 0

            cur_patch,newl,scale = mrd.crop_patch_trx(conf,im,x,y,theta,locs,bbox)

            pw = pad_mult*conf.imsz[1]/2
            ph = pad_mult*conf.imsz[0]/2
            roi = np.array([[[pw,ph],[conf.imsz[1]-pw,conf.imsz[0]-ph] ]])

            data_out = {'im': cur_patch, 'locs': newl, 'info': [id,andx,count], 'occ': occ,'roi':roi}
            count+=1
            apt.convert_to_coco(tinfo,tann,data_out,conf,force=force)

    with open(out_file + '.json', 'w') as f:
        json.dump(tann, f)


def create_dataset_sa(conf,im_dir,in_json,out_name,force=True,pad=0.25):
    out_file_name = os.path.join(conf.cachedir,out_name + '_TF')
    write_coco_single_animal(conf,im_dir,in_json,out_file_name,out_name,pad,force=True)


def train_bsub(conf,net_type,train_name,name=None,sing_img='/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif',numcores=5,n_omp_threads=2,queue='gpu_h100'):
    tname = os.path.split(tempfile.mktemp())[1]
    tfile = os.path.join(tdir,tname) + '.pkl'
    with open(tfile,'wb') as f:
        pickle.dump({'conf':conf,'net_type':net_type,'train_name':train_name,'is_track':False},f)
    if name == None:
        name = tname
    cmd = f'ap36_train.py {tfile}'
    pt.submit_job(name,cmd,tdir,queue=queue,sing_image=sing_img,numcores=numcores,timeout=100*60*2,n_omp_threads=n_omp_threads)


def train(conf,net_type,train_name,**kwargs):
    module_name = 'Pose_{}'.format(net_type)
    pose_module = __import__(module_name)
    foo = getattr(pose_module, module_name)
    self = foo(conf, name=train_name)
    self.train_wrapper(**kwargs)

def track_bsub(conf,net_type,train_name,mov_file,out_file,name=None,sing_img='/groups/branson/home/kabram/bransonlab/singularity/ampere_pycharm_vscode.sif',numcores=5,n_omp_threads=2,**kwargs):
    tname = os.path.split(tempfile.mktemp())[1]
    tfile = os.path.join(tdir,tname) + '.pkl'
    out_dir = {'conf':conf,'net_type':net_type,'train_name':train_name,'mov_file':mov_file,'out_file':out_file,'is_track':True}
    for k,v in kwargs.items():
        out_dir[k] = v
    with open(tfile,'wb') as f:
        pickle.dump(out_dir,f)
    if name == None:
        name = tname
    cmd = f'ap36_train.py {tfile}'
    pt.submit_job(name,cmd,tdir,queue='gpu_a100',sing_image=sing_img,numcores=numcores,timeout=84*60*2,n_omp_threads=n_omp_threads)

def track(conf,net_type,train_name,mov_file,out_file,**kwargs):
    import APT_interface as apt
    apt.classify_movie_all(net_type,conf=conf,model_file=None,train_name=train_name,mov_file=mov_file,out_file=out_file,no_except=True,**kwargs)



def get_status(job_name,exp_str=None):
    cmd = f"ssh login1.int.janelia.org 'bjobs -w -J {job_name}'"
    ss = str(subprocess.check_output(cmd,shell=True),'UTF-8')

    if len(ss)>1:
        ss = ss.split('\n')[1]
    if exp_str is not None:
        jj = glob.glob(exp_str+'-*')
        jj.sort(key=os.path.getmtime)
        if len(jj)>0:
            iter = int(re.match(exp_str + '-(\d*)',jj[-1])[1])
        else:
            iter = -1
    else:
        iter = -1
    return job_name in ss,ss,iter

def main():
    conf_file = sys.argv[1]
    tdict = pt.pickle_load(conf_file)
    conf = tdict['conf']
    net_type = tdict['net_type']
    train_name = tdict['train_name']
    if 'is_track' in tdict:
        is_track = tdict['is_track']
    else:
        is_track = False
    if is_track:
        mov_file = tdict['mov_file']
        out_file = tdict['out_file']
        track(conf,net_type,train_name,mov_file,out_file)
    else:
        train(conf,net_type,train_name)


if __name__ == '__main__':
    main()