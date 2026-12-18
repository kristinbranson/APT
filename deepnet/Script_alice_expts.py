## different MDN for alice


# create the DBs

import PoseTools
import re
import APT_interface as apt
reload(apt)

sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

lbl_file = '/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_expandedbehavior_20180425_FxdErrs_OptoParams20181126_dlstripped.lbl'

conf = apt.create_conf(lbl_file,0,'alice_compare_2',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn')

##
assert False, "Sure?"
apt.create_tfrecord(conf,True,use_cache=True)



##
# different groups
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

cmd = 'APT_interface.py {} -name alice_compare_2 -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'separate_groups'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
gr = '\(' + ','.join(['\({},\)'.format(i) for i in range(17)]) + '\)'
cur_cmd = cur_cmd.format('mdn_groups {} -train_name {}'.format(gr,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

n = 'joint_groups'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
gr = '\(\(' + ','.join(['{}'.format(i) for i in range(17)]) + '\),\)'
cur_cmd = cur_cmd.format('mdn_groups {} -train_name {}'.format(gr,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)


## explicit vs implicit coords

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

cmd = 'APT_interface.py {} -name alice_compare_2 -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'explicit_offsets'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('mdn_explicit_offset {} -train_name {}'.format(True,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

n = 'implicit_offsets'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('mdn_explicit_offset {} -train_name {}'.format(False,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)


## pretrained vs not

import PoseTools
import re

cmd = 'APT_interface.py {} -name alice_compare_2 -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'pretrained'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('use_pretrained_weights {} -train_name {}'.format(True,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

n = 'no_pretrained'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('use_pretrained_weights {} -train_name {}'.format(False,n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

## lower vs normal lr
import PoseTools
import re

cmd = 'APT_interface.py {} -name alice_compare_2 -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'normal_lr'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

n = 'lower_lr'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('mdn_learning_rate 0.0001 -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)


## Full vs normal regression
import PoseTools
import re

cmd = 'APT_interface.py {} -name alice_compare_2 -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'normal_reg'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)

n = 'full_reg'
cur_cmd = cmd.replace('batch_size 4','batch_size 8')
cur_cmd = cur_cmd.format('mdn_use_full_regression True -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('alice_mdn_{}'.format(n),cur_cmd,sdir)


##
import PoseTools
import os
import glob
import APT_interface as apt
import apt_expts
import re
import run_apt_expts as rae
import multiResData

reload(apt_expts)
import PoseUNet_resnet

reload(PoseUNet_resnet)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# mdn_names = ['separate_groups', 'joint_groups' ]
# mdn_names = ['explicit_offsets', 'implicit_offsets' ]
# mdn_names = ['lower_lr', 'normal_lr' ]
# mdn_names = ['full_reg', 'normal_reg' ]
mdn_names = ['pretrained', 'no_pretrained' ]
# mdn_names = ['mixed_precision','pretrained']
out_dir = '/groups/branson/home/kabram/temp'

out = {}
db_file = '/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn/view_0/alice_compare_2/val_TF.tfrecords'
for n in mdn_names:
    cdir = os.path.dirname(db_file)
    if n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, 'multitarget_bubble_{}_traindata'.format(n))

    if not os.path.exists(tfile):
        continue
    A = PoseTools.pickle_load(tfile)
    conf = A[1]

    files = glob.glob(os.path.join(conf.cachedir, "{}-[0-9]*.index").format(n))
    files.sort(key=os.path.getmtime)
    aa = [int(re.search('-(\d*).index', f).groups(0)[0]) for f in files]
    aa = [b - a for a, b in zip(aa[:-1], aa[1:])]
    if any([a < 0 for a in aa]):
        bb = int(np.where(np.array(aa) < 0)[0]) + 1
        files = files[bb:]
    files = [f.replace('.index', '') for f in files]
    # files = files[-1:]
    if len(files) > 8:
        gg = len(files)
        sel = np.linspace(0, len(files) - 1, 8).astype('int')
        files = [files[s] for s in sel]

    mdn_out = apt_expts.classify_db_all(conf, db_file, files, 'mdn', name=n)
    out[n] = mdn_out

H = multiResData.read_and_decode_without_session(db_file, conf)
ex_ims = np.array(H[0][0])
ex_locs = np.array(H[1][0])
f = rae.plot_hist([out,ex_ims,ex_locs],[50,75,90,95,97])
out_file = os.path.join(out_dir,'alice_comparison_{}'.format(mdn_names[0]))
f.savefig(out_file + '.svg',bbox_inches='tight')


##
## ------- WITH TOUCH LABELS
##

# create the DBs

import PoseTools
import re
from importlib import reload
import APT_interface as apt
reload(apt)

sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
lbl_file = '/groups/branson/home/kabram/APT_projects/alice_touch_stripped.lbl'

conf = apt.create_conf(lbl_file,0,'alice_compare_touch',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn_joint')

##
assert False, "Sure?"
apt.create_tfrecord(conf,True,use_cache=True)
conf = apt.create_conf(lbl_file,0,'alice_compare_touch',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn')
conf.splitType = 'predefined'
apt.create_tfrecord(conf,True,use_cache=True,split_file='/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn_joint/view_0/alice_compare_touch/splitdata.json')
conf = apt.create_conf(lbl_file,0,'alice_compare_touch',cache_dir='/nrs/branson/mayank/apt_cache',net_type='openpose')
conf.splitType = 'predefined'
apt.create_tfrecord(conf,True,use_cache=True,split_file='/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn_joint/view_0/alice_compare_touch/splitdata.json')

## train join
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

op_af = '\(0,1\),\(0,5\),\(1,2\),\(3,4\),\(3,5\),\(5,6\),\(5,7\),\(5,9\),\(3,16\),\(9,10\),\(10,15\),\(9,14\),\(4,11\),\(7,8\),\(8,12\),\(7,13\)'
cmd = 'APT_interface.py {} -name alice_compare_touch -cache /nrs/branson/mayank/apt_cache -conf_params mdn_use_unet_loss False rrange 10 trange 5 img_dim 1 dl_steps 50000 step_lr True op_affinity_graph \\(0,1\\),\\(0,5\\),\\(1,2\\),\\(3,4\\),\\(3,5\\),\\(5,6\\),\\(5,7\\),\\(5,9\\),\\(3,16\\),\\(9,10\\),\\(10,15\\),\\(9,14\\),\\(4,11\\),\\(7,8\\),\\(8,12\\),\\(7,13\\) {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)

n = 'joint_base'
cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
cur_cmd = cur_cmd.format(' -train_name {} '.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)

n = 'mdn_base'
cur_cmd = cmd
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)

n = 'joint_fpn'
cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
cur_cmd = cur_cmd.format(' mdn_joint_use_fpn True -train_name {} '.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)

n = 'joint_wasp'
cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
cur_cmd = cur_cmd.format(' mdn_joint_use_wasp True -train_name {} '.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)

n = 'joint_wasp_fpn'
cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
cur_cmd = cur_cmd.format(' mdn_joint_use_fpn True mdn_joint_use_wasp True -train_name {} '.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)


n = 'openpose_test'
cur_cmd = cmd.replace('-type mdn','-type openpose')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('alice_{}'.format(n),cur_cmd,sdir)

##

import PoseTools
import os
import glob
import APT_interface as apt
import apt_expts
import re
import run_apt_expts as rae
import multiResData
import matplotlib
matplotlib.use('TkAgg')

# reload(apt_expts)
import PoseUNet_resnet

# reload(PoseUNet_resnet)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
mdn_names = [ 'joint_base','mdn_base','joint_wasp','joint_fpn','joint_wasp_fpn' ,'openpose_test']
mdn_names = ['mdn_base']
out_dir = '/groups/branson/home/kabram/temp'

out = {}
db_file = '/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn/view_0/alice_compare_touch/val_TF.tfrecords'
for n in mdn_names:
    cdir = os.path.dirname(db_file)
    ntype = 'mdn'
    if n.startswith('joint'):
        cdir = cdir.replace('mdn','mdn_joint')
        ntype = 'mdn_joint'
    elif 'openpose' in n:
        cdir = cdir.replace('mdn','openpose')
        ntype = 'openpose'
    if n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, 'multitarget_bubble_{}_traindata'.format(n))

    if not os.path.exists(tfile):
        continue
    A = PoseTools.pickle_load(tfile)
    conf = A[1]

    files = glob.glob(os.path.join(conf.cachedir, "{}-[0-9]*").format(n))
    files.sort(key=os.path.getmtime)
    aa = [int(re.search('-(\d*)', f).groups(0)[0]) for f in files]
    aa = [b - a for a, b in zip(aa[:-1], aa[1:])]
    if any([a < 0 for a in aa]):
        bb = int(np.where(np.array(aa) < 0)[0]) + 1
        files = files[bb:]
    files = [f.replace('.index', '') for f in files]
    files = files[-1:]
    # if len(files) > 8:
    #     gg = len(files)
    #     sel = np.linspace(0, len(files) - 1, 8).astype('int')
    #     files = [files[s] for s in sel]

    mdn_out = apt_expts.classify_db_all(conf, db_file, files, ntype, name=n)
    out[n] = mdn_out

H = multiResData.read_and_decode_without_session(db_file, conf)
ex_ims = np.array(H[0][0])
ex_locs = np.array(H[1][0])
f = rae.plot_hist([out,ex_ims,ex_locs],[50,75,90,95,97])
plt.show()
out_file = os.path.join(out_dir,'alice_comparison_{}'.format(mdn_names[0]))
# f.savefig(out_file + '.svg',bbox_inches='tight')


## touch vs not

info_f = '/groups/branson/home/kabram/temp/alice_touch_info.mat'
import h5py
ff = h5py.File(info_f,'r')
is_touch = ff['touch'].value
info = np.array([ff['mov'].value,ff['fr'].value,ff['tgt'].value])
info = np.transpose(info,[2,1,0])
out_info = out[mdn_names[0]][0][2]
n_val = out_info.shape[0]
val_is_touch = np.zeros(n_val)
for ndx in range(out_info.shape[0]):
    cur_i = out_info[ndx,:,:]
    zz = info == cur_i
    cur_idx = np.where(zz[:,0,:].all(axis=1))[0][0]
    val_is_touch[ndx] = is_touch[cur_idx]

val_touch = val_is_touch>0.5
touch_out = {}
for k in out.keys():
    t_0 = out[k][0][0][val_touch,:,:]
    t_1 = out[k][0][1][val_touch,:,:]
    t_2 = out[k][0][2][val_touch,:,:]
    touch_out[k] = [[t_0,t_1,t_2]]
f = rae.plot_hist([touch_out,ex_ims,ex_locs],[50,75,90,95,97])

val_touch = val_is_touch<0.5
touch_out = {}
for k in out.keys():
    t_0 = out[k][0][0][val_touch,:,:]
    t_1 = out[k][0][1][val_touch,:,:]
    t_2 = out[k][0][2][val_touch,:,:]
    touch_out[k] = [[t_0,t_1,t_2]]

f = rae.plot_hist([touch_out,ex_ims,ex_locs],[50,75,90,95,97])

##
import PoseTools as pt
H = multiResData.read_and_decode_without_session(db_file, conf,())
##
is_occ = np.array(H[3])
cl ='mdn_base' # 'joint_fpn'#
pp = out[cl][0][0]
ll = out[cl][0][1]
dd = np.linalg.norm(pp-ll,axis=-1)
dd[is_occ<0.5] = 0
sel_touch = np.where((dd.max(axis=1)>10) & (val_is_touch>0.5))[0]

nc=4; nr=4
cur_s = np.random.choice(sel_touch,nc*nr,replace=False)
f,ax = plt.subplots(nc,nr)
ax = ax.flatten()
cm = pt.get_cmap(17)
for ndx in range(nc*nr):
    jj = cur_s[ndx]
    ax[ndx].imshow(H[0][jj][:,:,0],'gray')
    ax[ndx].scatter(pp[jj,:,0],pp[jj,:,1],c=cm,marker='.')
    ax[ndx].scatter(ll[jj,:,0],ll[jj,:,1],c=cm,marker='+')
plt.title('+: labels, o: predictions')
##

rr = dd[val_is_touch>0.5,:]
rrn = dd[val_is_touch<0.5,:]
oo = is_occ[val_is_touch>0.5,:]
oon = is_occ[val_is_touch<0.5,:]
plt.figure(); plt.hist([rr[oo>0.5],rr[oo<0.5],rrn[oon>0.5],rrn[oon<0.5]],bins=range(0,40,2),density=True,label=['touching occluded','touching not occ','non-touch occluded','non-touch non-occluded']) ; plt.legend()
##

## touch vs not

import PoseTools
val_occ = is_occ>0.5
touch_out = {}
n_types = len(out)
ps = [50, 75, 90, 95]
cmap = PoseTools.get_cmap(len(ps), 'cool')
npts = 17
nc = n_types  # int(np.ceil(np.sqrt(n_types)))
nr = 1  # int(np.ceil(n_types/float(nc)))
nc = int(np.ceil(np.sqrt(n_types)))
nr = int(np.ceil(n_types / float(nc)))
f, axx = plt.subplots(nr, nc, figsize=(12, 8), squeeze=False)
axx = axx.flat
for idx,k in enumerate(out.keys()):
    t_0 = out[k][0][0]
    t_1 = out[k][0][1]
    t_2 = out[k][0][2]

    dd = np.sqrt(np.sum((t_0-t_1) ** 2, axis=-1))
    mm = np.zeros([len(ps),npts])
    for xx in range(npts):
        if np.count_nonzero(val_occ[:,xx]) < 10:
            continue
        mm[:,xx] = np.percentile(dd[val_occ[:,xx],xx], ps, axis=0)

    ax = axx[idx]
    if ex_ims.ndim == 2:
        ax.imshow(ex_ims,'gray')
    elif ex_ims.shape[2] == 1:
        ax.imshow(ex_ims[:,:,0],'gray')
    else:
        ax.imshow(ex_ims)

    for pt in range(ex_locs.shape[0]):
        for pp in range(mm.shape[0]):
            c = plt.Circle(ex_locs[pt,:],mm[pp,pt],color=cmap[pp,:],fill=False)
            ax.add_patch(c)
    ax.set_title(k)
    ax.axis('off')

f.tight_layout()


##

