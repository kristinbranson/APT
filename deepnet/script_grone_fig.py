mdir = '/groups/branson/bransonlab/mayank/apt_cache_2/alice_ma/multi_mdn_joint_torch/view_0/grone_nocrop_mask_12072023'
sel_m = 0
sel_f = 13054

from reuse import *
train_f = pt.json_load(mdir + '/train_TF.json')

t_info = np.array([[xx['movid'],xx['frm']] for xx in train_f['images']])
sel_i = np.where(np.all(t_info == np.array([sel_m,sel_f]),axis=1))[0][0]

sel_ann = [xx for xx in train_f['annotations'] if xx['image_id'] == sel_i]
ii = cv2.imread(train_f['images'][sel_i]['file_name'])

conf = pt.pickle_load(mdir + '/traindata')[1]
labels = np.array([xx['keypoints'] for xx in sel_ann if xx['area']>1]).reshape([-1,conf.n_classes,3])
occ = labels[...,2]
labels = labels[...,:2]
nlabels = labels.shape[0]
#
from Pose_multi_mdn_joint_torch import Pose_multi_mdn_joint_torch
import torch
self = Pose_multi_mdn_joint_torch(conf,name='deepnet')

latest_model_file = self.get_latest_model_file()
model = self.create_model()
model = torch.nn.DataParallel(model)

model, _ = self.restore(latest_model_file, model)
model.to(self.device)
model.eval()

self.model = model
self.device = torch.device('cuda:0')
conf = self.conf

#

locs_sz = (conf.batch_size, conf.n_classes, 2)
locs_dummy = np.zeros(locs_sz)

xs = 600
xe = xs+224
ys = 200
ye = ys+224
ims_in, _ = pt.preprocess_ims(ii[None,ys:ye,xs:xe], locs_dummy, conf, False, conf.rescale)

ims = torch.tensor(ims_in).to(self.device).permute([0, 3, 1, 2]) / 255.
# oims = torch.nn.functional.pad(ims, [0, hsz,0, hsz])[:,:, hsz:, hsz:]
with torch.no_grad():
    preds = self.run_model(ims)
    preds = self.convert_output(preds)
    locs = self.get_joint_pred(preds)

labels = labels - np.array([xs,ys])[None]
#

labels = torch.tensor(labels[None]).to(self.device)
locs_joint, wts_joint, locs_ref, wts_ref, occ_pred, dist_pred = preds

# ll_joint has the weight logits
ll_joint = torch.sigmoid(wts_joint) + 1e-5

n_classes = locs_joint.shape[1]
ls = locs_joint.shape
locs_joint_flat = locs_joint.reshape(
    [locs_joint.shape[0], 1, n_classes, 2, self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2, 3])
ll_joint_flat = ll_joint.reshape([ll_joint.shape[0], self.k_j * ls[-1] * ls[-2]])
dist_pred_flat = dist_pred.reshape([dist_pred.shape[0], n_classes, ls[-1] * ls[-2]]).permute([0, 2, 1])
offset = self.offset

valid = torch.any(torch.all(labels > -1000, dim=3), dim=2)
valid_lbl = labels[..., 0] > -1000
missing = torch.all(~valid, 1)

dd = torch.norm(locs_joint_flat * offset - labels.unsqueeze(2), dim=-1)
# dd has the distance between all the predictions and all the labels

qq = torch.unsqueeze(labels[..., 0], 2)
qq = qq.repeat([1, 1, ls[-1] * ls[-2] * self.k_j, 1])
dd1 = torch.where(qq > -1000, dd, torch.zeros_like(dd))
# Set the distances to 0 where labels are invalid

dd_all = dd1.sum(-1)
p_assign = torch.softmax(-dd_all.detach(), axis=1)

p_assign_np = p_assign.cpu().numpy().reshape([-1, nlabels,ls[-2], ls[-1]])

assign = p_assign * torch.unsqueeze(ll_joint_flat, 1)
assign[assign < 1e-10] = 0

assign_np = assign.cpu().numpy().reshape([-1, nlabels,ls[-2], ls[-1]])

assign_sum = torch.where(valid, assign.sum(axis=-1), torch.ones_like(assign[:, :, 0]))
assign_norm = assign / torch.unsqueeze(assign_sum + 1e-10, dim=-1)
dloss = (assign_norm * dd_all).sum(axis=-1)
cur_pred_loss = torch.where(valid, dloss, torch.zeros_like(dloss))

d_pred_valid = torch.abs(dd - dist_pred_flat[:, None])

dd_valid = torch.where(valid_lbl[:, :, None], d_pred_valid, torch.zeros_like(d_pred_valid))
dist_pred_loss = (assign_norm * dd_valid.sum(axis=-1)).sum(axis=(-1, -2)) / 50

## joint prediction loss plots
# first show all the joint predictions

from pycolormap_2d import ColorMap2DBremm
cm = ColorMap2DBremm()
skel = np.array(conf.op_affinity_graph)
jj = locs_joint_flat.cpu().numpy().reshape([ls[-2],ls[-1],n_classes,2])
f = plt.figure(figsize=(5,5))
imshow(ims_in[0].astype('uint8'))
for xx in range(jj.shape[0]):
    for yy in range(jj.shape[1]):
        curcc = cm(xx/ls[-2],yy/ls[-1]).astype('float')/255
        dskl(jj[xx,yy]*offset,skel,cc=curcc)

# mdskl(jj[0,0]*offset,skel,cc='c')
# plt.axis('image')
plt.axis('off')
plt.xlim([0,ims_in.shape[2]])
plt.ylim([ims_in.shape[1],0])

plt.title('Predictions')
f.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_all.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_all.svg'.format(sel_f))


## then show their assignments

plt.figure(figsize=(5,5))
imshow(ims_in[0].astype('uint8'))
cc = np.array([[1,0,0],[0,1,0],[0,0,1]])
p_assign_np = p_assign.cpu().numpy()
for ndx in range(jj.shape[2]):
    curw = p_assign_np[0,:,ndx]
    curc = np.matmul(curw,cc)
    dskl(jj[0,0,ndx]*offset,skel,cc=curc)

plt.axis('off')
plt.xlim([0,ims_in.shape[2]])
plt.ylim([ims_in.shape[1],0])

plt.title('Predictions assigned to labels')
f.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_assign.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_assign.svg'.format(sel_f))

## show weighted assignments

f=plt.figure(figsize=(5,5))
imshow(ims_in[0].astype('uint8'))
cc = np.array([[1,0,0],[0,1,0],[0,0,1]])
p_assign_np = p_assign.cpu().numpy()
assign_np = assign.cpu().numpy()

for ndx in range(jj.shape[2]):
    curw = p_assign_np[0,:,ndx]
    curc = np.matmul(curw,cc)
    dskl(jj[0,0,ndx]*offset,skel,cc=curc,alpha=np.power(assign_np[0,:,ndx].sum(),0.25))

plt.axis('off')
plt.xlim([0,ims_in.shape[2]])
plt.ylim([ims_in.shape[1],0])
f.tight_layout()
plt.title('Weighted predictions')
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_assign_weighted.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/grone_preds_{}_assign_weighted.svg'.format(sel_f))


f=plt.figure(figsize=(5,5))
imshow(tn(wts_joint[0,0]))
plt.axis('off')
plt.axis('image')
f.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/grone__wts_{}.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/grone_wts_{}.svg'.format(sel_f))

## location refinement

# grid_size = (wts_ref.shape[3], wts_ref.shape[4])
grid_size = ims_in.shape[1:3]

grid = np.ones(grid_size)
f = plt.figure(figsize=(5, 5))
a_sz = 0.9
offset = 0.05
st = 0.05
ax = f.add_axes([st, st, a_sz, a_sz],zorder=10)
ax.imshow(grid, cmap='gray', vmin=0,alpha=0.3)
ax.grid(True, which='both', color='gray', linewidth=0.5, alpha=0.5)
ax.imshow(grid, cmap='gray', vmin=0, alpha=0.3)
ax.patch.set_alpha(0.3)
ax.tick_params(axis='both', length=0)
ax.imshow(ims_in[0].astype('uint8'))
plt.xticks(np.arange(-2, grid_size[1], 4), [])
plt.yticks(np.arange(-2, grid_size[0], 4), [])

# ax1 = f.add_axes([offset+st, offset+st, a_sz, a_sz], alpha=0.3,zorder=9)
# ax1.grid(True, which='both', color='gray', linewidth=0.5, alpha=0.5)
# ax1.imshow(grid, cmap='gray', vmin=0, alpha=0.3)
# plt.xticks(np.arange(-0.5, grid_size[1], 1), [])
# plt.yticks(np.arange(-0.5, grid_size[0], 1), [])
#
# ax1.patch.set_alpha(0.3)
# ax1.tick_params(axis='both', length=0)
#
# ax2 = f.add_axes([3*offset+st, 3*offset+st, a_sz, a_sz], alpha=0.3,zorder=0)
# ax2.grid(True, which='both', color='gray', linewidth=0.5, alpha=0.5)
# ax2.imshow(grid, cmap='gray', vmin=0, alpha=0.3)
# plt.xticks(np.arange(-0.5, grid_size[1], 1), [])
# plt.yticks(np.arange(-0.5, grid_size[0], 1), [])
#
# ax2.patch.set_alpha(0.3)
# ax2.tick_params(axis='both', length=0)
#
# Set the linewidth and transparency of the axes spines
linewidth = 1
alpha = 1
for spine in list(ax.spines.values()):#+list(ax1.spines.values())+list(ax2.spines.values()):
    spine.set_linewidth(linewidth)
    spine.set_alpha(alpha)
    spine.set_color('gray')

# On ax add a patch at location x and y of size wt_ref.shape[3]//10, wt_ref.shape[4]//10
# with transparency 0.3

#
from matplotlib import patches
ww = wts_joint.cpu().numpy()[0,0]
max_w = np.unravel_index(np.argmax(ww),ww.shape)
max_w = np.array([3,2])
joint_p = locs_joint.cpu().numpy()[0,:,:,0,max_w[0],max_w[1]]
joint_p1 = joint_p*self.offset
dskl(joint_p1,skel,cc=cc[0],alpha=0.3)
joint_p = np.round((joint_p*self.offset/4)).astype('int')


for ndx in range(joint_p.shape[0]):
    patch = patches.Rectangle(( (joint_p[ndx,0]-0.5)*4, (joint_p[ndx,1]-0.5)*4), 4, 4, edgecolor='red', facecolor=cc[0],alpha=0.3)
    ax.add_patch(patch)

# patch = patches.Rectangle((joint_p[1,0]-0.5, joint_p[1,1]-0.5), 1, 1, edgecolor='red', facecolor='red')
# ax1.add_patch(patch)
#
# patch = patches.Rectangle((joint_p[-1,0]-0.5, joint_p[-1,1]-0.5), 1, 1, edgecolor='red', facecolor='red')
# ax1.add_patch(patch)
#

ref_p = np.ones(joint_p.shape)*np.nan
rr_f = locs_ref.cpu().numpy()[0]
for ndx in range(joint_p.shape[0]):
    ref_p[ndx] = rr_f[ndx,:,0,joint_p[ndx,1],joint_p[ndx,0]]

dskl(ref_p*4,skel,cc=cc[0])
for ndx in range(joint_p.shape[0]):
    ax.annotate('', xy=(ref_p[ndx,0]*4,ref_p[ndx,1]*4), xytext=(joint_p1[ndx,0], joint_p1[ndx,1]),
            arrowprops=dict(facecolor='black', shrink=0,width=0.2,headlength=2,headwidth=2))

sctr(tn(labels[0,0]),ax=ax,c=cc[0])
plt.ylim([150,62])
plt.xlim([46,134])
plt.title('Prediction refinement')
f.tight_layout()
plt.savefig('/groups/branson/home/kabram/temp/grone_locs_refine.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/grone_locs_refine.svg'.format(sel_f))

##

f = plt.figure(figsize=(5,5))
imshow(ims_in[0].astype('uint8'))
for ndx in range(labels.shape[1]):
    dskl(tn(labels[0,ndx]),skel,cc=cc[ndx,:])

plt.axis('off')
f.tight_layout()
plt.title('Labels')
plt.savefig('/groups/branson/home/kabram/temp/labels_{}.png'.format(sel_f))
plt.savefig('/groups/branson/home/kabram/temp/labels_{}.svg'.format(sel_f))