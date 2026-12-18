## different MDN for larva


# create the DBs

import PoseTools
import re
import APT_interface as apt
reload(apt)

lbl_file = '/groups/branson/bransonlab/apt/experiments/data/larva_dlstripped_20190420.lbl'
common_conf = {}
common_conf['trange'] = 20
common_conf['rrange'] = 180

sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

name = 'larva_compare'
conf = apt.create_conf(lbl_file,0,name,cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn')

##
assert False, "Sure?"
conf.valratio = 0.5
apt.create_tfrecord(conf,True,use_cache=True)


##
# more channels
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

cmd = 'APT_interface.py {} -name {} -cache /nrs/branson/mayank/apt_cache -conf_params rrange 180 trange 15 mdn_use_unet_loss True img_dim 1 dl_steps 20000 n_steps 4 batch_size 4 save_step 5000 rescale 2 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file,name)
n = 'normal'
cur_cmd = cmd
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)

n = 'more_channels_logits'
cur_cmd = cmd
cur_cmd = cur_cmd.format('mdn_logits_more_channels {} -train_name {}'.format(True,n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)

## No Une
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/larva_dlstripped_20190420.lbl'
name = 'larva_compare'

cmd = 'APT_interface.py {} -name {} -cache /nrs/branson/mayank/apt_cache -conf_params rrange 180 trange 15 mdn_use_unet_loss True img_dim 1 dl_steps 40000 n_steps 4 batch_size 4 save_step 10000 rescale 2 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file,name)
n = 'normal'
cur_cmd = cmd
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)

n = 'no_unet'
cur_cmd = cmd
cur_cmd = cur_cmd.replace('mdn_use_unet_loss True','mdn_use_unet_loss False')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)


## Lower learning rate, no unet loss
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/larva_dlstripped_20190420.lbl'
name = 'larva_compare'

cmd = 'APT_interface.py {} -name {} -cache /nrs/branson/mayank/apt_cache -conf_params rrange 180 trange 15 mdn_use_unet_loss True img_dim 1 dl_steps 40000 n_steps 4 batch_size 4 save_step 10000 rescale 2 {{}} -type mdn train -skip_db -use_cache'.format(lbl_file,name)
n = 'normal_lr'
cur_cmd = cmd
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)

n = 'lower_lr'
cur_cmd = cmd
cur_cmd = cur_cmd.format('mdn_learning_rate 0.0001 -train_name {}'.format(n))
print cur_cmd
print
PoseTools.submit_job('larva_mdn_{}'.format(n),cur_cmd,sdir)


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
mdn_names = ['explicit_offsets', 'implicit_offsets' ]
# mdn_names = ['normal', 'True' ]
mdn_names = ['normal_lr','lower_lr','normal']
out_dir = '/groups/branson/home/kabram/temp'

out = {}
db_file = '/nrs/branson/mayank/apt_cache/Test/mdn/view_0/larva_compare/val_TF.tfrecords'
# db_file = '/nrs/branson/mayank/apt_cache/Test/mdn/view_0/larva_compare/train_TF.tfrecords'
for n in mdn_names:
    cdir = os.path.dirname(db_file)
    if n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, 'Test_{}_traindata'.format(n))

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
    files = files[-1:]
    # if len(files) > 8:
    #     gg = len(files)
    #     sel = np.linspace(0, len(files) - 1, 8).astype('int')
    #     files = [files[s] for s in sel]
    #
    # conf.mdn_use_unet_loss = False
    mdn_out = apt_expts.classify_db_all(conf, db_file, files, 'mdn', name=n,distort=False)
    out[n] = mdn_out

H = multiResData.read_and_decode_without_session(db_file, conf)
ex_ims = np.array(H[0][0])
ex_locs = np.array(H[1][0])
f = rae.plot_hist([out,ex_ims,ex_locs],[50,75,90,95,97])
# out_file = os.path.join(out_dir,'alice_comparison_{}'.format(mdn_names[0]))
# f.savefig(out_file + '.svg',bbox_inches='tight')
##

