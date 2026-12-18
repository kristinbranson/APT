# AP 10K
# json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1-dog.json'
json_file = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-train-split1.json'
test_json = '/groups/branson/bransonlab/datasets/ap-10k/annotations/ap10k-val-split1.json'
im_dir = '/groups/branson/bransonlab/datasets/ap-10k/data'
exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap10k_2stage'
ap36 = False

## AP 36K

# json_file = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_train.json'
# test_json = '/groups/branson/bransonlab/datasets/APT-36K/annotations/apt36k_annotations_fixed_val-dog.json'
# im_dir = '/groups/branson/bransonlab/datasets/APT-36K/data'
# exp_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_2stage'
# ap36 = True

##
from reuse import *

im_sz = [1024,1024]

os.makedirs(exp_dir,exist_ok=True)

ann = pt.json_load(json_file)
im_sz_in = np.array([[a['width'],a['height']] for a in ann['images']])
#plt.scatter(im_sz_in[:,0],im_sz_in[:,1])
im_num = np.array([a['image_id'] for a in ann['annotations']])
x,y = np.unique(im_num,return_counts=True)
max_n_animals = max(y)
n_classes = 17



from poseConfig import conf
import json

tfilename = os.path.join(exp_dir,conf.trainfilename+'.json')
if not os.path.exists(tfilename):
    J = pt.json_load(json_file)
    J['categories'] = J['categories'][:1]
    J['categories'][0]['name'] = 'fly'
    for j in J['annotations']:
        j['category_id'] = 1
    for j in J['images']:
        j['file_name'] = os.path.join(im_dir,j['file_name'])
    with open(tfilename,'w') as f:
        json.dump(J,f)


ann = pt.json_load(json_file)
im_num = np.array([a['image_id'] for a in ann['annotations']])
x,y = np.unique(im_num,return_counts=True)

conf.expname = 'ap_10k'
conf.imsz = im_sz
conf.coco_im_dir = im_dir
conf.db_format = 'coco'
conf.cachedir = exp_dir
conf.dl_steps = 600000
conf.multi_crop_ims = False
conf.multi_frame_sz = conf.imsz
conf.multi_loss_mask = False
conf.max_n_animals = max(y)
conf.n_classes = 17
conf.ht_pts = [2,4]
conf.is_multi=True
conf.horz_flip = True
conf.rescale = 1.6
conf.predict_occluded = True
conf.scale_factor_range = 2
conf.mdn_joint_layer_num = 1
conf.rrange = 70
conf.trange = 50
conf.check_bounds_distort = False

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

net_type = 'detect_mmdetect'
train_name = 'ap36'



## Train

# train_sample = os.path.join(exp_dir,train_name+'_samples.mat')
# apt.gen_train_samples(conf, model_type=net_type, nsamples=90, train_name=train_name, out_file=train_sample,
#                   debug=True)
# print('Done generating training samples...')

module_name = 'Pose_{}'.format(net_type)
pose_module = __import__(module_name)
foo = getattr(pose_module, module_name)
self = foo(conf, name=train_name)

logging.info('Starting training...')
self.train_wrapper()

