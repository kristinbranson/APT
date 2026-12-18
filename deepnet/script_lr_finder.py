# json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1-dog.json'
test_json = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-val-split1-dog.json'

json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1.json'
# test_json = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-val-split1.json'

im_dir = '/groups/branson/bransonlab/datasets/ap-10k/data'
exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap10k_topdown_full'

ap36 = False

## AP 36K


# json_file = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_train.json'
# test_json = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_val-dog.json'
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
conf.expname = 'ap_10k'
conf.coco_im_dir = im_dir
conf.db_format = 'coco'
conf.cachedir = exp_dir
conf.dl_steps = 600000
conf.n_classes = 17
conf.ht_pts = [2,4]
conf.is_multi=False
conf.horz_flip = True
conf.predict_occluded = True
conf.scale_factor_range = 1.5
conf.rrange = 70
conf.trange = 50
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

net_type = 'mdn_joint_fpn'
train_name = 'ap_full'

# conf.mdn_use_hrnet = True
# train_name = 'ap_full_mdn_hrnet'


module_name = 'Pose_{}'.format(net_type)
pose_module = __import__(module_name)
foo = getattr(pose_module, module_name)
self = foo(conf, name=train_name)

model = self.create_model()
training_iters = self.conf.dl_steps
learning_rate = self.conf.get('learning_rate_multiplier', 1.) * self.conf.get('mdn_base_lr', 0.0001)
lr_drop_step_frac = self.conf.get('lr_drop_step', 0.15)
step_lr = self.conf.get('step_lr', True)
opt = self.create_optimizer(model, learning_rate)


# lr finder stuff
import torch
model.to(self.device)
from torch_lr_finder import LRFinder
from torch_lr_finder.lr_finder import TrainDataLoaderIter, ValDataLoaderIter

def process_batch(inputs):
    target_dict = {'locs': inputs['locs'][:, None, ...]}
    if 'mask' in inputs.keys():
        target_dict['mask'] = inputs['mask']
    target_dict['occ'] = inputs['occ'][:, None, ...]
    return inputs, target_dict


class trainDLI(TrainDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        return process_batch(batch_data)

class valDLI(ValDataLoaderIter):
    def inputs_labels_from_batch(self, batch_data):
        return process_batch(batch_data)

#conf.valfilename = 'test'
self.create_data_gen()
self.step = [1,100000]

lr_train_dl = trainDLI(self.train_dl)
lr_val_dl = valDLI(self.val_dl)

def my_loss(outputs,labels):
    val = self.loss(outputs,labels)
    return val.sum()

conf.batch_size = 8
lr_finder = LRFinder(model,opt,my_loss,device=torch.device('cuda'))
lr_finder.range_test(lr_train_dl,start_lr=1e-7,end_lr=0.01,num_iter=50,accumulation_steps=5,val_loader=lr_val_dl)

##
lrs = np.array(lr_finder.history['lr'])
losses = np.array(lr_finder.history["loss"])
fig,ax = plt.subplots(2,1,sharex=True)
ax[0].cla()
lr_finder.plot(ax=ax[0]) # to inspect the loss-learning rate graphQ
ax[0].lines[0].set_marker('o')
ax[1].cla()
dloss = losses[1:]-losses[:-1]
ax[1].plot(lrs[:-1],dloss,'o-')
ax[1].set_xscale('log')
ax[1].set_yscale('symlog')
ax[1].set_ylabel('Change in loss')
min_grad_idx = (np.gradient(losses)).argmin()
learning_rate = lrs[min_grad_idx]
ax[1].plot(lrs[min_grad_idx],dloss[min_grad_idx],'ro')
##

