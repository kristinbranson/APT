json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1.json'
test_json = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-val-split1.json'

im_dir = '/groups/branson/bransonlab/datasets/ap-10k/data'
exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap10k_topdown_full'

ap36 = False

## AP 36K


# json_file = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_train.json'
# test_json = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_val.json'
# im_dir = '/groups/branson/bransonlab/datasets/APT-36K/data'
# exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown'
#
# ap36 = True
##
# create single animal top-down data set

from reuse import *
import multiResData as mrd
from poseConfig import conf

os.makedirs(exp_dir,exist_ok=True)

imsz = [256,256]
conf.imsz = imsz
conf.save_step = 5000
conf.maxckpt = 2
conf.expname = 'ap_36' if ap36 else 'ap_10k'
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
conf.trange = 0
conf.batch_size = 64
conf.dl_steps = 600000
J = pt.json_load(json_file)
n_train = len(J['annotations'])
conf.dl_steps = int(np.ceil(n_train/conf.batch_size*210./1000)*1000)

# conf.trange = 50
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
conf.mmpose_pad = 1.25

# net_type = 'mdn_joint_fpn'
# train_name = 'ap_full'

# conf.mdn_backbone = 'wide_resnet50_2'
# train_name = 'ap_full_wide'

##
# net_type = 'multi_mdn_joint_torch_split'
# train_name = 'ap_full_split'
##
# train_name = 'ap_full_mdn_hrnet_dpred_0trange_lr20'
# net_type = 'mdn_joint_fpn'
# conf.mdn_use_hrnet = True
#
##
net_type = 'mmpose'
conf.mmpose_net = 'hrnet'
train_name = 'hrnet_padfix_noshift'

conf.multi_scale_by_bbox = False

train_filename = os.path.join(conf.cachedir, conf.trainfilename)
train_sample = os.path.join(exp_dir,train_name+'_samples.mat')
# apt.gen_train_samples(conf, model_type=net_type, nsamples=90, train_name=train_name, out_file=train_sample,
                  # debug=True)
# print('Done generating training samples...')

module_name = 'Pose_{}'.format(net_type)
pose_module = __import__(module_name)
foo = getattr(pose_module, module_name)
self = foo(conf, name=train_name)

logging.info('Starting training...')
self.train_wrapper()
