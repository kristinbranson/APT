


fdir = '/groups/branson/bransonlab/mayank/apt_results/apt_figures'

## notes on label mode videos using kazam. Raw with avi doesn't work, so use mp4 with h.264 codec

# Sequential mode:
# Sam's mice: frame 132420, movie: /groups/branson/bransonlab/DataforAPT/JumpingMice/2021_11_adultCtxOpto/day1_avg1_2021_11_15_16_03_24_2.avi
# Video size to cover the whole axis when zoomed in
# output video: /home/kabram@hhmi.org/bransonlab/apt_results/apt_figures/sam_mice_label.mp4
# h.264 mp4, 30 fps
# lbl file: /groups/branson/home/kabram/APT_projects/samMiceExampleSequentialLabel.lbl
# Change label marker size to 15, font size to 20, and offset to 10

# Template mode:
# Larva: movie: /groups/branson/bransonlab/larvalmuscle_2018/94A04_C/Stack.avi. Frame 52, Use template from frame 45.
#lbl file: /groups/branson/bransonlab/apt/experiments/data/Larva94A04_CM_fixedmovies_20200331.lbl
# Video size 900x800
# output video: /home/kabram@hhmi.org/bransonlab/apt_results/apt_figures/larva_template_label.mp4
# h.264 mp4, 30 fps

# MA seq mode:
# Roian mice: /groups/branson/home/kabram/temp/ma_expts/roian/roian_all_gt_23022022.lbl
# movie 11: /groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/20210910_m186741vocpb_m186741_odor_m186370_f0181918.mjpg, frame 37899
# Video size 900x800
# output video: /home/kabram@hhmi.org/bransonlab/apt_results/apt_figures/mice_ma_seq_label.mp4
# h.264 mp4, 30 fps
# change the location of the new target button and review segment buttons using set(lobj.lblCore.pbNewTgt,'position',[0.65,0.4, 0.08   ,0.03]); set(lobj.controller_.pbPlaySegRev,'Position',[0.482,0.281,0.0196, 0.0351]);  set(lobj.controller_.pbPlaySeg,'Position',[0.46,0.281,0.0196, 0.0351])
# increase the label marker size to 15, font size to 18, and offset to 5
# chnage the video playback speed to 10fps

# Two click mode:
# Alice's fly. movie: '/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/withGenotypeData/cx_GMR_SS00030_CsChr_RigD_20150826T145307/movie.ufmf, frame 6460, 8 points -- head tail and 6 leg tips
# Video size: 932x932 to cover the whole frame with APT maximized
# output video: /home/kabram@hhmi.org/bransonlab/apt_results/apt_figures/fly_ma_2click_label.mp4
# h.264 mp4, 30 fps
# chnage the location of the new target button using set(lobj.lblCore.pbNewTgt,'position',[0.735,0.24, 0.08   ,0.03]); set(lobj.controller_.pbPlaySeg,'Position',[0.775,0.084,0.0196, 0.0351]); set(lobj.controller_.pbPlaySegRev,'Position',[0.80,0.084,0.0196, 0.0351]); set(lobj.currImHud.hTxtTgt,'Visible','off')
# to turn off the target text


# prediction correction mode:
# Ling qi mice:
# lbl file: /groups/dennis/dennislab/data/APT_Label/Tracking0131_670k.lbl
# movie 90: frame 84, /groups/dennis/dennislab/data/APT_Label/20241211_training/20240319_150113_hs_8.mp4
# movie 38: /groups/dennis/dennislab/data/APT_Label/20241211_training/20240313_104327_hs_2.mp4, frame 590
# set ctrl+l shortcut to accept labels
# Video size: 900x700
# Change the brightness. Max to around 150


############### Labeling modes figure

import run_apt_expts_2 as rae
import run_apt_ma_expts as rae_ma

from reuse import *
fdir = '/groups/branson/bransonlab/mayank/apt_results/apt_figures'

from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import ConnectionStyle


# Function to interpolate along the curved path
def interpolate_curve(start, end, rad):
    # Define the connection style for the curve
    connection_style = ConnectionStyle.Arc3(rad=rad,shrinkA=0.1, shrinkB=0.1)
    path = connection_style.connect(start, end)

    return path

## sequential mode using stephen's data


rae.setup('stephen')
train_name = 'deepnet_20231207'

conf = rae.create_conf_help('mdn_joint_fpn', 1, 'apt_expt', quiet=True, queue='gpu_100')

ims,kpts = pt.read_coco(conf.cachedir+'/train_TF.json')

sel = 1042
im = cv2.imread(ims[sel])

margin = 400
kp = kpts[sel,0,:,:]
x_center = int((kp[:,0].max() + kp[:,0].min()) / 2)
y_center = int((kp[:,1].max() + kp[:,1].min()) / 2)

x_min = int(max(0.,x_center-margin))
x_max = int(min(im.shape[1],x_center+margin))
y_min = int(max(0.,y_center-margin))
y_max = int(min(im.shape[0],y_center+margin))
im = im[y_min:y_max, x_min:x_max, :]

kp[:,0] -= x_min
kp[:,1] -= y_min

f,ax = plt.subplots(figsize=(5,5))
ax.imshow(im)
skel = np.array(conf.op_affinity_graph)
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2],'winter')

order = [0, 2, 3, 1, 4]
order = range(len(order))
kp = kp[order,:]
for i in range(kpts.shape[2]):

    ax.scatter(kp[i,0], kp[i,1], s=50, c=cmap[i],marker='+')
    ax.text(kp[i,0]+2, kp[i,1]+1, str(i+1), fontsize=18, color=cmap[i], ha='left', va='center')

    if i< kpts.shape[2]-1:
        # Create a curved arrow

        # Calculate adjusted start and end points (5% and 95% along the curve)
        radar = -rad if i==0 else rad  # Alternate curvature direction for each arrow
        arrow = FancyArrowPatch(
            kp[i,0:2],  # Start point
            kp[i+1,0:2],  # End point
            connectionstyle=f"arc3,rad={radar}",  # Adjust `rad` for curvature
            arrowstyle="->,head_length=4,head_width=2",  # Arrow style
            color=cmap[i],  # Arrow color
            alpha=0.7,  # Transparency
            shrinkA=15,  # Shrink start by 5% of the arrow length
            shrinkB=15,  # Shrink end by 5% of the arrow length
            linewidth=3  # Arrow thickness
        )
        ax.add_patch(arrow)

ax.axis('off')
f.tight_layout()
f.savefig(fdir + '/stephen_sequential_mode.svg')
f.savefig(fdir + '/stephen_sequential_mode.png')


## template mode using larva


rae.setup('larva')
train_name = 'deepnet_20231207'

conf = rae.create_conf_help('mdn_joint_fpn', 0, 'cv_split_0', quiet=True, queue='gpu_100')

ims,kpts = pt.read_coco(conf.cachedir+'/train_TF.json')

sel = 45
sel2 = 44
im = cv2.imread(ims[sel])

margin = 400
kp = kpts[sel,0,:,:]
x_center = int((kp[:,0].max() + kp[:,0].min()) / 2)
y_center = int((kp[:,1].max() + kp[:,1].min()) / 2)

x_min = max(0.,x_center-margin)
x_max = min(im.shape[1],x_center+margin)
y_min = max(0.,y_center-margin)
y_max = int(min(im.shape[0],y_center+margin))
im = im[y_min:y_max, x_min:x_max, :]

kp[:,0] -= x_min
kp[:,1] -= y_min

kpts2 = kpts[sel2,0,:,:]
kpts2[:,0] -= x_min
kpts2[:,1] -= y_min

f,ax = plt.subplots(figsize=(5,5))
ax.imshow(im)
skel = np.array(list(zip(np.arange(kpts.shape[2]-1), np.arange(1,kpts.shape[2]))))
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2],'autumn')
other_color = [0.,1.,1.]  # Color for the other skeleton
# cmap = np.repeat(np.array([1.,1.,0])[None,:], kpts.shape[2], 0)  # Yellow color for all skeletons
for i in range(kpts.shape[2]):

    ax.scatter(kp[i,0], kp[i,1], s=50, c=cmap[i],marker='+')
    ax.scatter(kpts2[i,0], kpts2[i,1], s=30, c=cmap[i],marker='+',alpha=0.5)
    # ax.text(kpts[sel,0,i,0]+4, kpts[sel,0,i,1]+4, str(i+1), fontsize=6, color=cmap[i], ha='left', va='center')

    arrow = FancyArrowPatch(
        kpts2[ i, 0:2],  # Start point
        kp[ i, 0:2],  # End point
        arrowstyle="->,head_length=2,head_width=1",  # Arrow style
        color=other_color,  # Arrow color
        alpha=0.7,  # Transparency
        shrinkA=5,  # Shrink start by 5% of the arrow length
        shrinkB=5,  # Shrink end by 5% of the arrow length
        linewidth=1  # Arrow thickness
    )
    ax.add_patch(arrow)

for ee in skel:
    plt.plot(kp[ee,0],kp[ee,1], c=cmap[ee[0]], alpha=0.85, linewidth=2)
    plt.plot(kpts2[ee,0],kpts2[ee,1], c=cmap[ee[0]], alpha=0.5, linewidth=1)



ax.axis('off')
f.tight_layout()
f.savefig(fdir + '/larva_template_mode.svg')
f.savefig(fdir + '/larva_template_mode.png')


## two click mode using alice's data

from importlib import reload
import run_apt_ma_expts as rae_ma
reload(rae_ma)

robj = rae_ma.ma_expt('alice')

curt = robj.get_types([['grone','nocrop']])[0]

settings = robj.get_settings(curt)
net_type = settings['net_type']
proj_name = settings['proj_name']
alg = curt[0]
run_name = 'deepnet'
all_res_views = []
curt_str = '_'.join(curt)
train_cache_dir = settings['train_cache_dir'].format(0)
tfile = rae.get_traindata_file_flexible(train_cache_dir, run_name, proj_name)
conf = pt.pickle_load(tfile)[1]
conf.imsz = (robj.imsz, robj.imsz)
conf.img_dim = 3
conf.batch_size = 1
conf.db_format = 'coco'

ims,kpts = pt.read_coco(conf.cachedir+'/train_TF.json')

sel = 3892
sela = 1
im = cv2.imread(ims[sel])

margin = 60
kp = kpts[sel,sela,:,:]
x_center = int((kp[:,0].max() + kp[:,0].min()) / 2)
y_center = int((kp[:,1].max() + kp[:,1].min()) / 2)

x_min = int(max(0.,x_center-margin))
x_max = int(min(im.shape[1],x_center+margin))
y_min = int(max(0.,y_center-margin))
y_max = int(min(im.shape[0],y_center+margin))
# im = im[y_min:y_max, x_min:x_max, :]
#
# kp[:,0] -= x_min
# kp[:,1] -= y_min
#
f,ax = plt.subplots(1,2,figsize=(10,5))
ax[0].imshow(im)
skel = np.array(conf.op_affinity_graph)
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2],'hsv')

h_pt = 0
t_pt = 6

kp_ht = kp[[h_pt, t_pt],:2]
d_ht = kp_ht[1,:] - kp_ht[0,:]

kp_ht[0,:] = kp_ht[0,:] - 0.25 * d_ht
kp_ht[1,:] = kp_ht[1,:] + 0.25 * d_ht

ax[0].scatter(kp_ht[:,0], kp_ht[:,1], s=50, c='r',marker='.')
ax[0].text(kp_ht[0,0]+10, kp_ht[0,1]+1, 'Head', fontsize=14, color='r', ha='left', va='center')
ax[0].text(kp_ht[1,0]-10, kp_ht[1,1]+1, 'Tail', fontsize=14, color='r', ha='right', va='center')
ax[0].axis('off')

# Find the angle of the line from the head to the tail point
angle = np.arctan2(d_ht[1], d_ht[0])  # Angle in radians
# Create a rotation matrix to rotate the image and center on x_center, y_center
rotation_matrix = cv2.getRotationMatrix2D((x_center, y_center), np.degrees(angle)-90, 1.0)
# move the image so that the x_center,y_center is at the center
translation_matrix = np.array([[1, 0, -x_center + im.shape[1] // 2],
                                 [0, 1, -y_center + im.shape[0] // 2]]).astype(np.float32)

# Add the scale row to the rotation matrix
rotation_matrix = np.vstack([rotation_matrix, [0, 0, 1]])
# Add the scale row to the translation matrix
translation_matrix = np.vstack([translation_matrix, [0, 0, 1]])

# Combine the rotation and translation matrices
rotation_matrix = np.dot(translation_matrix,rotation_matrix)

# Apply the rotation and translation to the image

rot_im = cv2.warpAffine(im, rotation_matrix[:2], (im.shape[1], im.shape[0]))
rot_im = rot_im[im.shape[0] // 2 - margin:im.shape[0] // 2 + margin,
                im.shape[1] // 2 - margin:im.shape[1] // 2 + margin, :]

# Apply the same transformation to the keypoints
kp_rot = np.ones_like(kp)
kp_rot[:,0] = kp[:,0]
kp_rot[:,1] = kp[:,1]
kp_rot[:,0:2] = np.dot(rotation_matrix[:2,:2], kp_rot[:,0:2].T).T + rotation_matrix[:2,2]
kp_rot[:,0] -= im.shape[1] // 2 -margin
kp_rot[:,1] -= im.shape[0] // 2 - margin


ax[1].imshow(rot_im)

kp = kp_rot
for i in range(kpts.shape[2]):

    ax[1].scatter(kp[i,0], kp[i,1], s=65, c=cmap[i],marker='+',linewidth=2)
    ax[1].text(kp[i,0]+2, kp[i,1]+1, str(i+1), fontsize=12, color=cmap[i], ha='left', va='center')

    # if i< kpts.shape[2]-1:
    #     # Create a curved arrow
    #
    #     # Calculate adjusted start and end points (5% and 95% along the curve)
    #     radar = -rad if i==0 else rad  # Alternate curvature direction for each arrow
    #     arrow = FancyArrowPatch(
    #         kp[i,0:2],  # Start point
    #         kp[i+1,0:2],  # End point
    #         connectionstyle=f"arc3,rad={radar}",  # Adjust `rad` for curvature
    #         arrowstyle="->,head_length=4,head_width=2",  # Arrow style
    #         color=cmap[i],  # Arrow color
    #         alpha=0.8,  # Transparency
    #         shrinkA=15,  # Shrink start by 5% of the arrow length
    #         shrinkB=15,  # Shrink end by 5% of the arrow length
    #         linewidth=2  # Arrow thickness
    #     )
    #     ax.add_patch(arrow)

ax[1].axis('off')
f.tight_layout()
f.savefig(fdir + '/fly_2click_mode.svg')
f.savefig(fdir + '/fly_2click_mode.png')


## Multi Animal mode using roian's data


from importlib import reload
import run_apt_ma_expts as rae_ma
import run_apt_expts_2 as rae
reload(rae_ma)

from reuse import *

robj = rae_ma.ma_expt('roian')

curt = robj.get_types([['grone','nocrop']])[0]

settings = robj.get_settings(curt)
net_type = settings['net_type']
proj_name = settings['proj_name']
alg = curt[0]
run_name = 'deepnet'
all_res_views = []
curt_str = '_'.join(curt)
train_cache_dir = settings['train_cache_dir'].format(0)
tfile = rae.get_traindata_file_flexible(train_cache_dir, run_name, proj_name)
conf = pt.pickle_load(tfile)[1]
conf.imsz = (robj.imsz, robj.imsz)
conf.img_dim = 3
conf.batch_size = 1
conf.db_format = 'coco'

ims,kpts = pt.read_coco(conf.cachedir+'/train_TF.json')

sel = 1200
sela = 0
im = cv2.imread(ims[sel])

margin = 60
kp = kpts[sel,:,:,:]

x_min = 75
x_max = 575
y_min = 750
y_max = 1250
im = im[y_min:y_max, x_min:x_max, :]

kp[:,:,0] -= x_min
kp[:,:,1] -= y_min

f,ax = plt.subplots(1,1,figsize=(5,5))
ax.imshow(im)
skel = [[0,2],[0,3],[2,3],[1,2],[1,3]]
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2]*2+2,'spring')

count = 0
for a in range(kp.shape[0]):

    if a == 0:
        new_offset_x = 30
        new_offset_y = 50
        ha = 'left'
    else:
        new_offset_x = -50
        new_offset_y = -30
        ha = 'right'

    ax.text(kp[a,0,0]+new_offset_x, kp[a,0,1]+new_offset_y, f'New Target', fontsize=12, ha=ha, va='center',c=cmap[count]) # c = 'cyan'
    ax.text(5, count*18+3, f'New Target Button → Tgt:{a+1} ', fontsize=12, ha='left', va='top',c=cmap[count]) # c = 'cyan'

    ax.axis('off')
    f.tight_layout()
    f.savefig(fdir + f'/roian_multianimal_mode_{count}.svg')
    f.savefig(fdir + f'/roian_multianimal_mode_{count}.png')

    arrow = FancyArrowPatch(
        [kp[a,0,0]+new_offset_x,kp[a,0,1]+new_offset_y],  # Start point
        kp[a,0,0:2],  # End point
        arrowstyle="->,head_length=4,head_width=2",  # Arrow style
        color=cmap[count], #'cyan',  # Arrow color
        alpha=0.8,  # Transparency
        shrinkA=10,  # Shrink start by 5% of the arrow length
        shrinkB=10,  # Shrink end by 5% of the arrow length
        linewidth=3  # Arrow thickness
    )
    ax.add_patch(arrow)

    count += 1

    for i in range(kpts.shape[2]):

        text_x = 0
        text_y = 10
        if i==3 and a==0:
            text_x= -12
            text_y = -10
        elif i==1 and a==1:
            text_x = 14
            text_y = -8
        elif i==2 and a==1:
            text_x = -14
            text_y = -8
        elif i==3 and a==1:
            text_x = 0
            text_y = 10

        if kp[a,i,2] > 1.5:
            ax.scatter(kp[a, i, 0], kp[a, i, 1], s=80, c=cmap[count], marker='+', linewidth=2)
            occ_text = ''
            occ_text1 = ''
        else:
            ax.scatter(kp[a, i, 0], kp[a, i, 1], s=80, edgecolor=cmap[count], marker='o', linewidth=1,facecolors='none')
            occ_text = 'Shift + '
            occ_text1 = ' (Occluded)'
        ax.text(kp[a,i,0]+text_x, kp[a,i,1]+text_y, str(i+1), fontsize=14, color=cmap[count], ha='center', va='top')

        ax.text(15, count * 18 + 3, f'{occ_text}Click {i+a*4+1} → Kpt {i+1}{occ_text1}', fontsize=12, ha='left', va='top',
                c=cmap[count])  # c = 'cyan'

        # for ee in skel:
        #     ax.plot(kp[a,ee,0], kp[a,ee,1], c='y', alpha=0.1, linewidth=1)

        if i> 0:
            # Create a curved arrow

            # Calculate adjusted start and end points (5% and 95% along the curve)
            radar = -rad if ((i in [1,2] and a==0) or (i==2 and a==1))  else rad  # Alternate curvature direction for each arrow
            # radar = rad
            shrinkB = 2 if (a==1 and i==3) else 8
            shrinkA = 4 if (a==1 and i==3) else 8

            arrow = FancyArrowPatch(
                kp[a,i-1,0:2],  # Start point
                kp[a,i,0:2],  # End point
                connectionstyle=f"arc3,rad={radar}",  # Adjust `rad` for curvature
                arrowstyle="->,head_length=4,head_width=2",  # Arrow style
                color=cmap[count],  # Arrow color
                alpha=0.8,  # Transparency
                shrinkA=shrinkA,  # Shrink start by 5% of the arrow length
                shrinkB=shrinkB,  # Shrink end by 5% of the arrow length
                linewidth=2  # Arrow thickness
            )
            ax.add_patch(arrow)

        ax.axis('off')
        f.tight_layout()
        f.savefig(fdir + f'/roian_multianimal_mode_{count}.svg')
        f.savefig(fdir + f'/roian_multianimal_mode_{count}.png')

        count += 1




## prediction correction using alice's data

from importlib import reload
import run_apt_ma_expts as rae_ma
reload(rae_ma)

robj = rae_ma.ma_expt('alice')

curt = robj.get_types([['grone','nocrop']])[0]

settings = robj.get_settings(curt)
net_type = settings['net_type']
proj_name = settings['proj_name']
alg = curt[0]
run_name = 'deepnet'
all_res_views = []
curt_str = '_'.join(curt)
train_cache_dir = settings['train_cache_dir'].format(0)
tfile = rae.get_traindata_file_flexible(train_cache_dir, run_name, proj_name)
conf = pt.pickle_load(tfile)[1]
conf.imsz = (robj.imsz, robj.imsz)
conf.img_dim = 3
conf.batch_size = 1
conf.db_format = 'coco'

#

cur_res_file = os.path.join(rae_ma.out_dir, f'{robj.name}_ma_res_20250409_{curt_str}.pkl')
res = pt.pickle_load(cur_res_file)[0][0]
dd = np.linalg.norm(res['pred_locs'][:,None] - res['labeled_locs'][:,:,None], axis=-1)
dd_m = find_dist_match(dd)

ord = np.argsort(np.nanmax(dd_m,axis=(-1,-2)))
sel = ord[-205]
gt_db = os.path.join(rae_ma.cache_dir, proj_name, 'multi_mdn_joint_torch', 'view_{}', 'gt_db', 'train_TF.json').format(0)

ims,kpts = pt.read_coco(gt_db)

im = cv2.imread(ims[sel])

margin = 60

pred_ndx = np.nanargmax(np.nanmax(dd_m[sel,:],axis=-1))
sela = np.nanargmin(dd[sel,:,pred_ndx].sum(axis=-1))

kp = kpts[sel,sela,:,:].copy()
x_center = int((kp[:,0].max() + kp[:,0].min()) / 2)
y_center = int((kp[:,1].max() + kp[:,1].min()) / 2)

x_min = int(max(0.,x_center-margin))
x_max = int(min(im.shape[1],x_center+margin))
y_min = int(max(0.,y_center-margin))
y_max = int(min(im.shape[0],y_center+margin))

pp = res['pred_locs'][sel,pred_ndx,:].copy()-1

im = im[y_min:y_max, x_min:x_max, :]
kp[:,0] -= x_min
kp[:,1] -= y_min
pp[:,0] -= x_min
pp[:,1] -= y_min

f,ax = plt.subplots(1,1,figsize=(5,5))
ax.imshow(im)
skel = np.array(conf.op_affinity_graph)
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2],'hsv')

for i in range(kpts.shape[2]):

    # ax.text(pp[i,0]+2, pp[i,1]+1, str(i+1), fontsize=8, color=cmap[i], ha='left', va='center')
    if dd[sel,sela,pred_ndx,i]>4:
        ax.scatter(pp[i, 0], pp[i, 1], s=90, c='red', marker='x')
        ax.scatter(kp[i, 0], kp[i, 1], s=90, c='red', marker='+', linewidth=2)
        arrow = FancyArrowPatch(
            pp[i] ,  # Start point
            kp[i],  # End point
            arrowstyle="->,head_length=4,head_width=2",  # Arrow style
            color='magenta',  # Arrow color
            alpha=0.8,  # Transparency
            shrinkA=5,  # Shrink start by 5% of the arrow length
            shrinkB=5,  # Shrink end by 5% of the arrow length
            linewidth=3  # Arrow thickness
        )
        ax.add_patch(arrow)


    else:
        ax.scatter(pp[i, 0], pp[i, 1], s=75, c='yellow', marker='+',alpha=0.8)

    # if i< kpts.shape[2]-1:
    #     # Create a curved arrow
    #
    #     # Calculate adjusted start and end points (5% and 95% along the curve)
    #     radar = -rad if i==0 else rad  # Alternate curvature direction for each arrow
    #     arrow = FancyArrowPatch(
    #         kp[i,0:2],  # Start point
    #         kp[i+1,0:2],  # End point
    #         connectionstyle=f"arc3,rad={radar}",  # Adjust `rad` for curvature
    #         arrowstyle="->,head_length=4,head_width=2",  # Arrow style
    #         color=cmap[i],  # Arrow color
    #         alpha=0.8,  # Transparency
    #         shrinkA=15,  # Shrink start by 5% of the arrow length
    #         shrinkB=15,  # Shrink end by 5% of the arrow length
    #         linewidth=2  # Arrow thickness
    #     )
    #     ax.add_patch(arrow)

ax.axis('off')
f.tight_layout()
f.savefig(fdir + '/fly_pred_correction_mode.svg')
f.savefig(fdir + '/fly_pred_correction_mode.png')

## 3D Labeling using Anikets Data

# change branch to raytracing-calib

# add ../raytracing_calib/programs to PYTHONPATH
import sys
sys.path.append('/groups/branson/bransonlab/mayank/APT/raytracing_calib/programs')

import matplotlib.pyplot as plt
import numpy as np
import torch
import scipy.io as sio
import os
from matplotlib.widgets import Cursor
import sys
import math

checkpoint_path = '/groups/branson/bransonlab/PTR_fly_annotations_3D/exp32/best_model_weights_only.pth' # Path to the checkpoint file
APT_path = '/groups/branson/bransonlab/aniket/APT/' # Path to the APT repository
calibration_file_path = '/groups/branson/bransonlab/PTR_fly_annotations_3D/exp32/exp_32_calibration_data.mat' # Path to the calibration file
device = 'cpu'

cams = ['primary_virtual', 'primary_real', 'secondary_virtual', 'secondary_real']

from prism_arenas import Arena_reprojection_loss_two_cameras_prism_grid_distances
from ray_tracing_simulator_nnModules_grad import get_rot_mat
import return_epipolar_lines_for_mayank
from importlib import reload
reload(return_epipolar_lines_for_mayank)
from return_epipolar_lines_for_mayank import get_epipolar_line

rotmat = 1
#if torch.cuda.is_available():
#    device = 'cuda'
#else:
#    device = 'cpu'

checkpoint = torch.load(checkpoint_path, weights_only=True, map_location=torch.device('cpu'))
arena = Arena_reprojection_loss_two_cameras_prism_grid_distances(
            principal_point_pixel_cam_0=torch.tensor([0.,0.]).to(torch.float64),
            principal_point_pixel_cam_1=torch.tensor([0.,0.]).to(torch.float64),
            focal_length_cam_0=torch.tensor(0.).to(torch.float64),
            focal_length_cam_1=torch.tensor(0.).to(torch.float64),
            R_stereo_cam=torch.eye(3).to(torch.float64),
            T_stereo_cam=torch.zeros(3,1).to(torch.float64),
            prism_angles=torch.zeros(3,).to(torch.float64),
            prism_center=torch.zeros(3,1).to(torch.float64),
            )
arena.load_state_dict(checkpoint)

cal_mat_data = sio.loadmat(calibration_file_path)
dividing_col = cal_mat_data['dividing_col'][0]
image_width = cal_mat_data['image_width'][0]

dividing_col_dict = {}
dividing_col_dict['primary_real'] = dividing_col[0]
dividing_col_dict['primary_virtual'] = dividing_col[0]
dividing_col_dict['secondary_real'] = dividing_col[1]
dividing_col_dict['secondary_virtual'] = dividing_col[1]

image_width_dict = {}
image_width_dict['primary_real'] = image_width[0]
image_width_dict['primary_virtual'] = image_width[0]
image_width_dict['secondary_real'] = image_width[1]
image_width_dict['secondary_virtual'] = image_width[1]


def get_line(user_annotation,cam_labelling,cam_projecting):

    cam_label = cam_labelling

    if not(type(user_annotation) == torch.Tensor):
        user_annotation = torch.tensor(user_annotation).to(torch.float64)[:, None]

    if not(user_annotation.dtype == torch.float64):
        user_annotation = user_annotation.to(torch.float64)

    if len(user_annotation.shape) == 1:
        user_annotation = user_annotation.unsqueeze(-1)

    if rotmat:
        theta = torch.tensor(torch.pi / 2)
        R_theta_inv = torch.tensor([[torch.cos(-theta), -torch.sin(-theta)], [torch.sin(-theta), torch.cos(-theta)]]).to(torch.float64)
        R_theta = torch.tensor([[torch.cos(theta), -torch.sin(theta)], [torch.sin(theta), torch.cos(theta)]]).to(torch.float64)
        user_annotation = R_theta_inv @ user_annotation
        if "virtual" in cam_label:
            user_annotation[0, :] = -user_annotation[0, :] + dividing_col_dict[cam_label] - 1  # 1-based indexing for dividing_col
            user_annotation[1, :] = -user_annotation[1, :]
        if "real" in cam_label:
            user_annotation[0, :] = -user_annotation[0, :] + image_width_dict[cam_label] - 1
            user_annotation[1, :] = -user_annotation[1, :]


    epipolar_line_projecting_cam = get_epipolar_line(arena, user_annotation, cam_label, cam_projecting)
    if "virtual" in cam_projecting:
        if rotmat:
            epipolar_line_projecting_cam = R_theta @ epipolar_line_projecting_cam
            epipolar_line_projecting_cam[1, :] = -epipolar_line_projecting_cam[1, :] + dividing_col_dict[cam_projecting] - 1
            epipolar_line_projecting_cam[0, :] *= -1

    elif "real" in cam_projecting:
        if rotmat:
            epipolar_line_projecting_cam = R_theta @ epipolar_line_projecting_cam
            epipolar_line_projecting_cam[1, :] = -epipolar_line_projecting_cam[1, :] + image_width_dict[cam_projecting] - 1
            epipolar_line_projecting_cam[0, :] *= -1

    epipolar_line_projecting_cam = epipolar_line_projecting_cam.numpy()
    return epipolar_line_projecting_cam


user_annotation = np.array([688.55168207, 368.61018184]) # User annotation (tensor)
cam_labelling = 'primary_virtual'
cam_projecting = 'secondary_virtual'

epipolar_line_projecting_cam = get_line(user_annotation, cam_labelling, cam_projecting)
print(f'End points of epipolar line in {cam_projecting} camera: {epipolar_line_projecting_cam[:,0]} and {epipolar_line_projecting_cam[:,1]}')


ann_file = '/groups/branson/home/kabram/temp/aniket_labels_for_mayank.npy'
ann = np.load(ann_file)-1

frms =  np.array([118, 153, 156, 130, 140, 147])-1

mov_dir = '/groups/branson/bransonlab/PTR_fly_annotations_3D/exp32/movies'
mov_files = ['image_cam_0_date_2025_04_08_time_18_35_18_v001_crop_col0to1310_rot90.ufmf',
'image_cam_0_date_2025_04_08_time_18_35_18_v001_crop_col1311to1919_rot90.ufmf',
'image_cam_1_date_2025_04_08_time_18_35_20_v001_crop_col0to1250_rot90.ufmf',
'image_cam_1_date_2025_04_08_time_18_35_20_v001_crop_col1251to1919_rot90.ufmf']


import movies
mov_files = [movies.Movie(os.path.join(mov_dir, xx)) for xx in mov_files]
sel_ndx = 0
sel_fr = frms[sel_ndx]
frs = [xx.get_frame( sel_fr)[0] for xx in mov_files]

from reuse import *

e_lines = {}
for c1,cur_c in enumerate(cams):
    for c2,cur_p in enumerate(cams):
        if c1==c2:
            continue
        curl = []
        for ix in range(ann.shape[2]):
            curl.append(get_line(ann[c1,:,ix,sel_ndx], cur_c, cur_p))
        e_lines[(cur_c, cur_p)] = curl

#

sel_pt = 0
sel_cam = 0

# crop each 300x300 image from view 0 and 2 around the annotation in ann and 150x300 from view 1 and 3
x_sz = 400
y_sz1 = 400
y_sz2 = 200

crop_frs = []
crop_locs = []
for c1,cur_c in enumerate(cams):
    x_off = 0
    y_off = 0
    if c1 % 2 == 0:  # even index (0, 2)
        y_off = y_sz1
    else:  # odd index (1, 3)
        y_off = y_sz2

    x_off = x_sz

    sel_pt_x = int((ann[c1,0,:,sel_ndx].max()+ann[c1,0,:,sel_ndx].min())/2)
    sel_pt_y = int((ann[c1,1,:,sel_ndx].max()+ann[c1,1,:,sel_ndx].min())/2)
    sel_pt_x = max(min(sel_pt_x, frs[c1].shape[1]-x_off//2-1),x_off//2+1)
    sel_pt_y = max(min(sel_pt_y, frs[c1].shape[0]-y_off//2-1),y_off//2+1)

    crop_locs.append((sel_pt_x-x_off//2, sel_pt_y-y_off//2))

    crop_frs.append(frs[c1][sel_pt_y-y_off//2:sel_pt_y+y_off//2, sel_pt_x-x_off//2:sel_pt_x+x_off//2])

x_size = 2*x_sz
y_size = y_sz1+y_sz2

# join the 4 frames into a single image
joint_frs = np.concatenate([np.concatenate([crop_frs[0], crop_frs[1]], axis=0), np.concatenate([crop_frs[2], crop_frs[3]], axis=0)],axis=1)

y_sz = [crop_ff.shape[0] for crop_ff in crop_frs]

f,ax = plt.subplots(1,1,figsize=(10,10*y_size/x_size))
ax.imshow(joint_frs,'gray')
cmap = pt.get_cmap(ann.shape[2], 'hsv')
cmap = np.vstack([cmap[ann.shape[2]//2:], cmap[:ann.shape[2]//2]])

for c1,cur_c in enumerate(cams):
    col = c1 // 2
    row = c1 % 2

    x_off = col * x_sz - crop_locs[c1][0]
    y_off = (y_size-y_sz[c1]) * row -crop_locs[c1][1]

    if c1!=sel_cam:
        # truncate the epipolar lines to fit in the image
        p1 = e_lines[(cams[sel_cam], cur_c)][sel_pt][:, 0]
        p2 = e_lines[(cams[sel_cam], cur_c)][sel_pt][:, 1]
        slope = (p2[1] - p1[1]) / (p2[0] - p1[0]) if (p2[0] - p1[0]) != 0 else np.inf
        x_start = crop_locs[c1][0]
        x_end = crop_locs[c1][0] + x_sz
        y_start = crop_locs[c1][1]
        y_end = crop_locs[c1][1] + y_sz[c1]
        pnew_1_y = slope * (x_start- p1[0]) + p1[1]
        if (pnew_1_y < y_start) or (pnew_1_y > y_end):
            pnew_1_y = y_start if pnew_1_y < y_start else y_end
            pnew_1_x = (pnew_1_y - p1[1]) / slope + p1[0] if slope != 0 else p1[0]

        else:
            pnew_1_x = x_start

        pnew_2_y = slope * (x_end-p1[0]) + p1[1]
        if (pnew_2_y < y_start) or (pnew_2_y > y_end):
            pnew_2_y = y_start if pnew_2_y < 0 else y_end
            pnew_2_x = (pnew_2_y - p1[1]) / slope + p1[0] if slope != 0 else p1[0]
        else:
            pnew_2_x = x_end

        points_x = np.array([pnew_1_x, pnew_2_x]) + x_off
        points_y = np.array([pnew_1_y, pnew_2_y]) + y_off

        ax.plot(points_x, points_y, c='r', linewidth=1)

    ax.scatter(ann[c1,0,sel_pt,sel_ndx]+x_off, ann[c1,1,sel_pt,sel_ndx]+y_off, s=50, c=cmap[sel_pt], marker='+')

    for pndx in range(ann.shape[2]):
        if pndx == sel_pt:
            continue
        ax.scatter(ann[c1,0,pndx,sel_ndx]+x_off, ann[c1,1,pndx,sel_ndx]+y_off, s=20, c=cmap[pndx], marker='+', alpha=0.5)

plt.vlines(x_sz, 0, y_size, color='gray', linewidth=5)
plt.hlines(y_sz[0],0,x_sz, color='gray', linewidth=5)
plt.hlines(y_sz[2],x_sz,2*x_sz, color='gray', linewidth=5)

ax.axis('off')
ax.set_xlim(0, x_size)
ax.set_ylim(y_size, 0)  # Invert y-axis to match image coordinates


f.tight_layout()
f.savefig(fdir + '/fly_multi_view_mode.svg')
f.savefig(fdir + '/fly_multi_view_mode.png')

## Sequential mode using Sams data

import tempfile
from tarfile import TarFile
import h5py
from scipy import io as sio
import os
import movies
from matplotlib.patches import FancyArrowPatch
from matplotlib.patches import ConnectionStyle


lbl_file = '/groups/branson/bransonlab/apt/unittest/2011_mouse_cam13_updated_movie_paths_20241111_modded.lbl'

tdir = tempfile.mkdtemp()

tobj = TarFile.open(lbl_file)
tobj.extractall(path=tdir)
del_tfile = True

npts = 7
view = 1
x = sio.loadmat(os.path.join(tdir,'label_file.lbl'))

mov = x['movieFilesAll'][0][view][0]
kpts = x['labels'][0,0][0,0][1][()]-1
frs = x['labels'][0,0][0,0][4][()]-1

sel_fr = 48
fr_num = frs[sel_fr,0]

mcap = movies.Movie(mov)

im = mcap.get_frame(fr_num)[0]

kpts = kpts.reshape(( 2,2,npts,kpts.shape[1] ))

kp = kpts[:,view,:,sel_fr].T

margin = 250
x_center = int((kp[:,0].max() + kp[:,0].min()) / 2)
y_center = int((kp[:,1].max() + kp[:,1].min()) / 2)

x_min = int(max(0.,x_center-margin))
x_max = int(min(im.shape[1],x_center+margin))
y_min = int(max(0.,y_center-margin))
y_max = int(min(im.shape[0],y_center+margin))
im = im[y_min:y_max, x_min:x_max, :]

kp[:,0] -= x_min
kp[:,1] -= y_min

f,ax = plt.subplots(figsize=(5,5))
ax.imshow(im)
rad = 0.3  # Adjust this value for curvature
cmap = pt.get_cmap( kpts.shape[2],'autumn')

order = [0, 2, 3, 1, 4]
order = range(5)
kp = kp[order,:]
for i in range(kp.shape[0]):

    ax.scatter(kp[i,0], kp[i,1], s=50, c=cmap[i],marker='+')
    ax.text(kp[i,0]-5, kp[i,1]+1, str(i+1), fontsize=18, color=cmap[i], ha='right', va='center')

    if i>0:
        # Create a curved arrow

        # Calculate adjusted start and end points (5% and 95% along the curve)
        radar = -rad if i in [3] else rad  # Alternate curvature direction for each arrow
        arrow = FancyArrowPatch(
            kp[i-1,0:2],  # Start point
            kp[i,0:2],  # End point
            connectionstyle=f"arc3,rad={radar}",  # Adjust `rad` for curvature
            arrowstyle="->,head_length=4,head_width=2",  # Arrow style
            color=cmap[i],  # Arrow color
            alpha=0.7,  # Transparency
            shrinkA=15,  # Shrink start by 5% of the arrow length
            shrinkB=15,  # Shrink end by 5% of the arrow length
            linewidth=3  # Arrow thickness
        )
        ax.add_patch(arrow)

    ax.text(10, (i+1)*20, f'Click {i+1}', fontsize=18, color=cmap[i], ha='left', va='center')


    ax.axis('off')
    f.tight_layout()
    f.savefig(fdir + f'/same_sequential_mode_{i}.svg')
    f.savefig(fdir + f'/sam_sequential_mode_{i}.png')


##
import run_apt_ma_expts as rae_ma

robj = rae_ma.ma_expt('roian')
f = plt.figure(figsize=(10,10))
robj.show_results(f=f)

f.savefig(fdir + '/roian_ma_all.svg')

##

