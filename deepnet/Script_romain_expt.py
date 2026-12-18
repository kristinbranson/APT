import APT_interface as apt


sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'

lbl_file = '/groups/branson/bransonlab/apt/experiments/data/romain_dlstripped.trn606.lbl'
view = 0
conf = apt.create_conf(lbl_file,view,'romain_compare',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn')

##
assert False, "Sure?"
apt.create_tfrecord(conf,True,use_cache=True)
conf = apt.create_conf(lbl_file,view,'romain_compare',cache_dir='/nrs/branson/mayank/apt_cache',net_type='deeplabcut')
conf.splitType = 'predefined'
apt.create_deepcut_db(conf,use_cache=True,split=True,split_file='/nrs/branson/mayank/apt_cache/romainTrackNov18/mdn/view_0/romain_compare/splitdata.json')
conf = apt.create_conf(lbl_file,view,'romain_compare',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn_joint')
conf.splitType = 'predefined'
apt.create_tfrecord(conf,use_cache=True,split=True,split_file='/nrs/branson/mayank/apt_cache/romainTrackNov18/mdn/view_0/romain_compare/splitdata.json')


conf = apt.create_conf(lbl_file,view,'romain_compare',cache_dir='/nrs/branson/mayank/apt_cache',net_type='mdn_unet')
conf.splitType = 'predefined'
apt.create_tfrecord(conf,use_cache=True,split=True,split_file='/nrs/branson/mayank/apt_cache/romainTrackNov18/mdn/view_0/romain_compare/splitdata.json')

conf = apt.create_conf(lbl_file,view,'romain_compare',cache_dir='/nrs/branson/mayank/apt_cache',net_type='resnet_unet')
conf.splitType = 'predefined'
apt.create_tfrecord(conf,use_cache=True,split=True,split_file='/nrs/branson/mayank/apt_cache/romainTrackNov18/mdn/view_0/romain_compare/splitdata.json')


## Different decay rates vs batch sizes
import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla' #'gpu_rtx'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 100000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 25000 maxckpt 100 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'bsz2_normal_decay'
cur_cmd = cmd.replace('decay_steps 25000','decay_steps 25000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz2_slow_decay'
cur_cmd = cmd.replace('decay_steps 25000','decay_steps 100000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz4'
cur_cmd = cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 0.5')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz4_slow_decay'
cur_cmd = cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 0.5')
cur_cmd = cur_cmd.replace('decay_steps 25000','decay_steps 50000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)


## Batch size vs rescaling.

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla' #'gpu_rtx'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 100000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 25000 maxckpt 100 rescale 1 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)


n = 'rescale_2'
cur_cmd = cmd.replace('rescale 1','rescale 2')
cur_cmd = cur_cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 0.5')
cur_cmd = cur_cmd.replace('decay_steps 25000','decay_steps 50000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'rescale_4'
cur_cmd = cmd.replace('rescale 1','rescale 4')
cur_cmd = cur_cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 0.5')
cur_cmd = cur_cmd.replace('decay_steps 25000','decay_steps 50000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)


## freezing batch norm or not

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 100000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 25000 maxckpt 100 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)
n = 'bsz2_bn'
cur_cmd = cmd.replace('decay_steps 25000','decay_steps 25000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz2_nobn'
cur_cmd = cmd.replace('decay_steps 25000','decay_steps 25000 mdn_slim_is_training False')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

## normalizing loss vs not vs learning rate multiplier

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 200000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 step_lr True maxckpt 100 normalize_loss_batch True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)

n = 'bsz2_loss_norm'
cur_cmd = cmd.replace('decay_steps 25000','decay_steps 25000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz2_loss_nonorm'
cur_cmd = cmd.replace('normalize_loss_batch True','normalize_loss_batch False')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 1')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz4_loss_norm'
cur_cmd = cmd.replace('dl_steps 200000','dl_steps 100000')
cur_cmd = cur_cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 0.5')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz4_loss_nonorm'
cur_cmd = cmd.replace('normalize_loss_batch True','normalize_loss_batch False')
cur_cmd = cur_cmd.replace('dl_steps 200000','dl_steps 100000')
cur_cmd = cur_cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 1')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'bsz4_loss_nonorm_lr_10'
cur_cmd = cmd.replace('normalize_loss_batch True','normalize_loss_batch False')
cur_cmd = cur_cmd.replace('dl_steps 200000','dl_steps 100000')
cur_cmd = cur_cmd.replace('batch_size 2','batch_size 4')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 10')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

##

import PoseTools as pt
import os
import matplotlib
matplotlib.use('TkAgg')
def moving_av(a,n=50):
    rr = np.cumsum(a)
    rr[n:] = rr[n:] - rr[:-n]
    return rr[n-1:]/n

proj_name = 'romainTrackNov18'

mdn_names = ['bsz4_loss_nonorm','bsz4_loss_norm','bsz2_loss_nonorm','bsz2_loss_norm','bsz4_loss_nonorm_lr_10']
plt.figure()

for n in mdn_names:
    if 'dlc' in n:
        ntype = 'deeplabcut'
    elif 'resunet' in n:
        ntype = 'resnet_unet'
    elif 'mdn_unet' in n:
        ntype = 'mdn_unet'
    elif 'mdn_joint' in n:
        ntype = 'mdn_joint'
    else:
        ntype = 'mdn'

    cdir = '/nrs/branson/mayank/apt_cache/romainTrackNov18/{}/view_0/romain_compare/'.format(ntype)

    if ntype == 'deeplabcut':
        tfile = os.path.join(cdir, '{}_traindata'.format(n))
    elif n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, '{}_{}_traindata'.format(proj_name, n))

    A = pt.pickle_load(tfile)
    plt.plot(moving_av(A[0]['step'][100:]),moving_av(A[0]['val_dist'][100:]))

plt.legend(mdn_names)

## SGD vs Adam

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 100000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 50000 maxckpt 100 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)

n = 'adam'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 50000')
cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'sgd'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 50000 opt_method \\"sgd\\"')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 2.5')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'sgd_lr20'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 50000 opt_method \\"sgd\\"')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 20')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'sgd_lr200'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 50000 opt_method \\"sgd\\"')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 200')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'sgd_lr20_slow'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 100000 opt_method \\"sgd\\"')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 20')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'sgd_lr200_slow'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 100000 opt_method \\"sgd\\"')
cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 200')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)


n = 'dlc'
cur_cmd = cmd.replace('type mdn','type deeplabcut')
cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 1000000  dlc_locref_stdev 7.2801  dlc_locref_loss_weight 0.05  dlc_location_refinement True  dlc_intermediate_supervision_layer 12 maxckpt 200  dlc_intermediate_supervision False   dlc_locref_huber_loss True  dlc_use_apt_preprocess True use_scale_factor_range True scale_factor_range 1.3')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'dlc_noapt'
cur_cmd = cmd.replace('type mdn','type deeplabcut')
cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 1000000  dlc_locref_stdev 7.2801  dlc_locref_loss_weight 0.05  dlc_location_refinement True  dlc_intermediate_supervision_layer 12 maxckpt 200  dlc_intermediate_supervision False   dlc_locref_huber_loss True  dlc_use_apt_preprocess False use_scale_factor_range True scale_factor_range 1.3')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

## slim vs resnet official

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_rtx'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 200000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 100000 maxckpt 100 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)

n = 'mdn_slim'
cur_cmd = cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'mdn_official'
cur_cmd = cmd.replace('dl_steps 200000','dl_steps 200000 mdn_resnet_source \\"official_tf\\"')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'mdn_unet_slim'
cur_cmd = cmd.format(' -train_name {}'.format(n))
cur_cmd = cur_cmd.replace(' -type mdn',' -type mdn_unet')
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'mdn_unet_official'
cur_cmd = cmd.replace('dl_steps 200000','dl_steps 200000 mdn_resnet_source \\"official_tf\\"')
cur_cmd = cur_cmd.replace(' -type mdn',' -type mdn_unet')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)


n = 'resunet_slim'
cur_cmd = cmd.format(' -train_name {}'.format(n))
cur_cmd = cur_cmd.replace(' -type mdn',' -type resnet_unet')
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'resunet_official'
cur_cmd = cmd.replace('dl_steps 200000','dl_steps 200000 mdn_resnet_source \\"official_tf\\"')
cur_cmd = cur_cmd.replace(' -type mdn',' -type resnet_unet')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)



## redo after moving to official tf

import PoseTools
import re
sdir = '/groups/branson/home/kabram/bransonlab/APT/deepnet/singularity_stuff'
gpu_q = 'gpu_tesla'

cmd = 'APT_interface.py {} -name romain_compare -cache /nrs/branson/mayank/apt_cache -conf_params rrange 10 trange 5 scale_factor_range 1.2 mdn_use_unet_loss False img_dim 1 dl_steps 100000 batch_size 2 save_step 5000 learning_rate_multiplier 0.25 decay_steps 50000 maxckpt 100 adjustContrast True {{}} -type mdn train -skip_db -use_cache'.format(lbl_file)

n = 'adam'
cur_cmd = cmd.replace('decay_steps 50000','decay_steps 50000')
cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)


# n = 'adam_slow'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 100000')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
#
# n = 'adam_slow2'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 200000')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_slow3'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 1000000')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_slow3_lr10'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 1000000')
# cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 2.5')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_slow3_lr40'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 1000000')
# cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 10')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_slow4'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 100000000')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_slow4_lr10'
# cur_cmd = cmd.replace('decay_steps 50000','decay_steps 100000000')
# cur_cmd = cur_cmd.replace('learning_rate_multiplier 0.25','learning_rate_multiplier 2.5')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#

n = 'adam_step_100'
cur_cmd = cmd.replace('dl_steps 100000','dl_steps 100000 step_lr True')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'adam_step_100_1'
# cur_cmd = cmd.replace('dl_steps 100000','dl_steps 100000 step_lr True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'adam_step_200'
# cur_cmd = cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'mdn_joint_test'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 100000 step_lr True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_noise'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 100000 step_lr True mdn_joint_ref_noise 2.1')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_noise_less'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 100000 step_lr True mdn_joint_ref_noise 1.2')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'mdn_joint_step_more_noise'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 2.1')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'mdn_joint_step_more_noise_less'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'mdn_joint_step_more_noise_less_lr_10'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 learning_rate_multiplier 10')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)
#
# n = 'mdn_joint_step_more_noise_less_wasp'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_more_noise_less_wasp_dil_2'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp True mdn_joint_wasp_dilation 2')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_more_noise_less_wasp_dil_2_skip'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp True mdn_joint_wasp_dilation 2 mdn_joint_wasp_skip True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_more_noise_less_fpn'
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp False mdn_joint_use_fpn True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

n = 'mdn_joint_step_fpn'
cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp False mdn_joint_use_fpn True')
cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
print(cur_cmd)
print()
PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_more_noise_less_wasp_skip_fpn' # dil 2 by default
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp True mdn_joint_wasp_skip True mdn_joint_use_fpn True')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)

# n = 'mdn_joint_step_more_noise_less_wasp_skip_fpn_nonorm' # dil 2 by default
# cur_cmd = cmd.replace('-type mdn','-type mdn_joint')
# cur_cmd = cur_cmd.replace('dl_steps 100000','dl_steps 200000 step_lr True mdn_joint_ref_noise 1.2 mdn_joint_use_wasp True mdn_joint_wasp_skip True mdn_joint_use_fpn True normalize_loss_batch False')
# cur_cmd = cur_cmd.format(' -train_name {}'.format(n))
# print(cur_cmd)
# print()
# PoseTools.submit_job('romain_mdn_{}'.format(n),cur_cmd,sdir,queue=gpu_q)



##
import PoseTools
import os
import glob
import APT_interface as apt
import apt_expts
import re
import run_apt_expts as rae
import multiResData
from importlib import reload


reload(apt_expts)
import PoseUNet_resnet
reload(PoseUNet_resnet)
os.environ['CUDA_VISIBLE_DEVICES'] = '0'
# mdn_names = ['bsz2_normal_decay', 'bsz2_slow_decay' ,'bsz4','bsz4_slow_decay']
# mdn_names = ['rescale_2', 'rescale_4' ,'bsz2_slow_decay','bsz4_slow_decay']
# mdn_names =['mdn_joint_step_more_noise_less','mdn_joint_step_more_noise_less_wasp_dil_2_skip','mdn_joint_step_more_noise_less_fpn','mdn_joint_step_more_noise_less_wasp_skip_fpn','mdn_joint_step_more_noise_less_wasp_skip_fpn_nonorm'
# ,'dlc_noapt']
mdn_names = ['adam_slow4',
             # 'mdn_joint_step_noise_less',
             'mdn_joint_step_more_noise_less',
             # 'mdn_joint_step_more_noise_less_wasp',
             # 'mdn_joint_step_more_noise_less_wasp_dil_2',
             'mdn_joint_step_more_noise_less_wasp_dil_2_skip',
             'mdn_joint_step_more_noise_less_fpn',
             # 'mdn_joint_step_more_noise_less_wasp_skip_fpn',
             'mdn_joint_step_more_noise_less_wasp_skip_fpn_nonorm',
             'dlc_noapt']

mdn_names = ['adam_slow4','mdn_joint_step_more_noise_less_wasp_skip_fpn','dlc_noapt']
# mdn_names =['adam_step_100_1','mdn_joint_step_noise_less','mdn_joint_step_noise']
# mdn_names = ['resunet_slim','resunet_official','mdn_unet_slim','mdn_unet_official','mdn_slim','mdn_official']
out_dir = '/groups/branson/home/kabram/temp'

out = {}
db_file = '/nrs/branson/mayank/apt_cache/romainTrackNov18/mdn/view_0/romain_compare/val_TF.tfrecords'
proj_name = 'romainTrackNov18'
for n in mdn_names:
    if 'dlc' in n:
        ntype = 'deeplabcut'
    elif 'resunet' in n:
        ntype = 'resnet_unet'
    elif 'mdn_unet' in n:
        ntype = 'mdn_unet'
    elif 'mdn_joint' in n:
        ntype = 'mdn_joint'
    else:
        ntype = 'mdn'

    if ntype == 'mdn':
        cdir = os.path.dirname(db_file)
    else:
        cdir = '/nrs/branson/mayank/apt_cache/romainTrackNov18/{}/view_0/romain_compare/'.format(ntype)

    if ntype == 'deeplabcut':
        tfile = os.path.join(cdir, '{}_traindata'.format(n))
    elif n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, '{}_{}_traindata'.format(proj_name,n))

    if not os.path.exists(tfile):
        continue
    A = PoseTools.pickle_load(tfile)
    if ntype == 'deeplabcut':
        conf = apt.create_conf(lbl_file, view, 'romain_compare', cache_dir='/nrs/branson/mayank/apt_cache',
                               net_type='deeplabcut')

        conf.dlc_locref_stdev =        7.2801
        conf.dlc_locref_loss_weight =        0.05
        conf.dlc_location_refinement =        True
        conf.dlc_intermediate_supervision_layer =         12
        conf.maxckpt =        20
        conf.dlc_intermediate_supervision =        False
        conf.dlc_locref_huber_loss =         True
        conf.dlc_use_apt_preprocess =        True
        conf.use_scale_factor_range =        True
        conf.scale_factor_range =        1.3
        conf.batch_size = 1
    else:
        conf = A[1]

    files = glob.glob(os.path.join(cdir, "{}-[0-9]*.index").format(n))
    files.sort(key=os.path.getmtime)
    aa = [int(re.search('-(\d*).index', f).groups(0)[0]) for f in files]
    aa = [b - a for a, b in zip(aa[:-1], aa[1:])]
    if any([a < 0 for a in aa]):
        bb = int(np.where(np.array(aa) < 0)[0]) + 1
        files = files[bb:]
    files = [f.replace('.index', '') for f in files]
    files = files[-1:]
    # if len(files) > 12:
    #     gg = len(files)
    #     sel = np.linspace(0, len(files) - 1, 12).astype('int')
    #     files = [files[s] for s in sel]

    mdn_out = apt_expts.classify_db_all(conf, db_file, files, ntype, name=n)
    out[n] = mdn_out

H = multiResData.read_and_decode_without_session(db_file, conf)
ex_ims = np.array(H[0][0])
ex_locs = np.array(H[1][0])
import matplotlib
matplotlib.use('TkAgg')
f = rae.plot_hist([out,ex_ims,ex_locs],[50,75,90,95,97])
f2 = rae.plot_results(out)

##
import PoseTools as pt
from matplotlib import pyplot as plt
import numpy as np
import  os
import matplotlib
matplotlib.use('TkAgg')

def moving_av(a,n=150):
    rr = np.cumsum(a)
    rr[n:] = rr[n:] - rr[:-n]
    return rr[n-1:]/n

proj_name = 'romainTrackNov18'

mdn_names =['adam','adam_slow2','adam_slow','adam_slow3','adam_slow4','adam_step_200','adam_step_100','adam_step_100_1']
# mdn_names = ['resunet_slim','resunet_official','mdn_unet_slim','mdn_unet_official','mdn_slim','mdn_official']


f,ax = plt.subplots(1,2)

for n in mdn_names:

    if 'dlc' in n:
        ntype = 'deeplabcut'
    elif 'resunet' in n:
        ntype = 'resnet_unet'
    elif 'mdn_unet' in n:
        ntype = 'mdn_unet'
    else:
        ntype = 'mdn'

    cdir = '/nrs/branson/mayank/apt_cache/romainTrackNov18/{}/view_0/romain_compare/'.format(ntype)

    if ntype == 'deeplabcut':
        tfile = os.path.join(cdir, '{}_traindata'.format(n))
    elif n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, '{}_{}_traindata'.format(proj_name, n))

    A = pt.pickle_load(tfile)
    ax[0].plot(moving_av(A[0]['val_loss'][100:]))
    ax[1].plot(A[0]['l_rate'])

ax[0].legend(mdn_names)

##
import PoseTools as pt
import os
import matplotlib
matplotlib.use('TkAgg')
def moving_av(a,n=50):
    rr = np.cumsum(a)
    rr[n:] = rr[n:] - rr[:-n]
    return rr[n-1:]/n

proj_name = 'romainTrackNov18'

mdn_names = ['adam_slow4',
             # 'mdn_joint_step_noise_less',
             'mdn_joint_step_more_noise_less',
             # 'mdn_joint_step_more_noise_less_wasp',
             # 'mdn_joint_step_more_noise_less_wasp_dil_2',
             'mdn_joint_step_more_noise_less_wasp_dil_2_skip',
             'mdn_joint_step_more_noise_less_fpn',
             # 'mdn_joint_step_more_noise_less_wasp_skip_fpn',
             'mdn_joint_step_more_noise_less_wasp_skip_fpn_nonorm','mdn_joint_step_more_noise_less_lr_10']
f,ax = plt.subplots(1,1)

for n in mdn_names:
    if 'dlc' in n:
        ntype = 'deeplabcut'
    elif 'resunet' in n:
        ntype = 'resnet_unet'
    elif 'mdn_unet' in n:
        ntype = 'mdn_unet'
    elif 'mdn_joint' in n:
        ntype = 'mdn_joint'
    else:
        ntype = 'mdn'

    cdir = '/nrs/branson/mayank/apt_cache/romainTrackNov18/{}/view_0/romain_compare/'.format(ntype)

    if ntype == 'deeplabcut':
        tfile = os.path.join(cdir, '{}_traindata'.format(n))
    elif n == 'deepnet':
        tfile = os.path.join(cdir, 'traindata')
    else:
        tfile = os.path.join(cdir, '{}_{}_traindata'.format(proj_name, n))

    A = pt.pickle_load(tfile)
    ax.plot(moving_av(A[0]['step'][100:]),moving_av(A[0]['val_dist'][100:]))
    # ax[1].plot(moving_av(A[0]['step'][100:]),moving_av(A[0]['val_loss'][100:]))

plt.legend(mdn_names)

##

import cv2
import copy
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt

orig_img = xs.copy()
img = orig_img.copy()
rows, cols = img.shape[1:3]
rows = float(rows)
cols = float(cols)

out_ii = np.zeros(orig_img.shape)
all_o = []
for dx in np.arange(-10,10,0.5):
    dy = 0
    rot_mat = cv2.getRotationMatrix2D((cols / 2, rows / 2), 0, 1)
    rot_mat[0, 2] += dx
    rot_mat[1, 2] += dy
    for g in range(orig_img.shape[0]):
        ii = copy.deepcopy(orig_img[g, ...])
        ii = cv2.warpAffine(ii, rot_mat, (int(cols), int(rows)), flags=cv2.INTER_CUBIC)
        if ii.ndim == 2:
            ii = ii[..., np.newaxis]
        out_ii[g, ...] = ii
    self.fd[self.inputs[0]] = out_ii
    curo = sess.run(self.resnet_out,self.fd)
    all_o.append(curo)

all_o = np.array(all_o)
gg = np.reshape(all_o[:,0,...],[40,-1])
sx = np.where(gg.max(axis=0)>0)[0]
kk = gg[:,sx]
qq = (kk-kk.mean(axis=0))/kk.std(axis=0)
##

rx = np.random.randint(len(sx)-500)
plt.figure()
plt.plot(qq[:,::2000])
plt.show()

## Averaging predictions.


import cv2
import copy
import matplotlib
matplotlib.use('TkAgg')
from matplotlib import pyplot as plt

xs = all_f.copy()
orig_img = xs.copy()
img = orig_img.copy()
rows, cols = img.shape[1:3]
rows = float(rows)
cols = float(cols)

out_ii = np.zeros(orig_img.shape)
all_o = []
for dx in np.arange(-10,10,0.5):
    dy = 0
    rot_mat = cv2.getRotationMatrix2D((cols / 2, rows / 2), 0, 1)
    rot_mat[0, 2] += dx
    rot_mat[1, 2] += dy
    for g in range(orig_img.shape[0]):
        ii = copy.deepcopy(orig_img[g, ...])
        ii = cv2.warpAffine(ii, rot_mat, (int(cols), int(rows)), flags=cv2.INTER_CUBIC)
        if ii.ndim == 2:
            ii = ii[..., np.newaxis]
        out_ii[g, ...] = ii
    self.fd[self.inputs[0]] = out_ii
    out = sess.run(out_list,self.fd)
    pred = out[0]
    cur_input = out[1]

    pred_locs = self.get_joint_pred(pred)
    all_o.append(pred_locs)

all_o = np.array(all_o)



##

