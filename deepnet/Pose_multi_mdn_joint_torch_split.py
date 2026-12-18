from Pose_multi_mdn_joint_torch import Pose_multi_mdn_joint_torch, my_resnet_fpn_backbone, pred_layers,unravel_index
from torch import nn
import torch
from torchvision.ops import misc as misc_nn_ops
import torch.nn.functional as F
import PoseTools
import numpy as np

class mdn_joint_split(nn.Module):

    def __init__(self, npts, device, pretrain_freeze_bnorm=True, k_j=4, k_r=3, wt_offset=-5,fpn_joint_layer=3,fpn_ref_layer=0,pred_occluded=False):
        super(mdn_joint_split,self).__init__()

        bn_layer = misc_nn_ops.FrozenBatchNorm2d if pretrain_freeze_bnorm else None
        # Use already available fpn. woohoo.
        backbone = my_resnet_fpn_backbone('resnet50',pretrained=True,trainable_layers=5,norm_layer=bn_layer)
        n_ftrs = backbone.fpn.layer_blocks[0].out_channels

        # else:
        #     backbone = models.resnet50(pretrained=True)
        #     n_ftrs = backbone.layer4[2].conv3.weight.shape[0]
        #
        #     backbone = nn.Sequential(*list(backbone.children())[:-2])
        #     if pretrain_freeze_bnorm:
        #         backbone.apply(freeze_bn)
        #     # self.bn_backone = nn.BatchNorm2d(n_ftrs)
        #     # self.bn_backone_fpn = None

        self.backbone = backbone

        self.locs_joint = pred_layers(n_ftrs, 2*npts*k_j)
        self.wts_joint = pred_layers(n_ftrs, k_j*npts)
        self.locs_ref = pred_layers(n_ftrs,npts*2*k_r)
        self.wts_ref = pred_layers(n_ftrs,npts*k_r)
        self.pred_occluded = pred_occluded
        if pred_occluded:
            self.p_occ = pred_layers(n_ftrs,npts*k_j)
        self.npts= npts
        self.device = device
        self.k_r = k_r
        self.k_j = k_j
        self.im_mean = torch.tensor([[[0.485]], [[0.456]], [[0.406]]]).to(self.device)
        self.im_std = torch.tensor([[[0.229]], [[0.224]], [[0.225]]]).to(self.device)
        self.wt_offset = wt_offset
        self.fpn_joint_layer = fpn_joint_layer
        self.fpn_ref_layer = fpn_ref_layer

    def forward(self, input):
        x = input['images']
        x = x.float()
        if not (x.device.type == 'cuda'):
            x = x.to(self.device)
        # Normalize according torchvision models
        im_mean = self.im_mean.to(x.device)
        im_std = self.im_std.to(x.device)
        x = x - im_mean
        x = x / im_std

        x = self.backbone(x)
        x_j = x[f'{self.fpn_joint_layer}']
        x_r = x[f'{self.fpn_ref_layer}']

        locs_j = self.locs_joint(x_j)
        wts_j = self.wts_joint(x_j) + self.wt_offset
        locs_r = self.locs_ref(x_r)
        wts_r = self.wts_ref(x_r)


        js = locs_j.shape
        locs_j = locs_j.reshape(js[0:1] + (self.npts,2,self.k_j) + js[2:])
        y_off_j, x_off_j = torch.meshgrid([torch.arange(js[-2],device=self.device),torch.arange(js[-1],device=self.device)])
        # Add the offsets. NOTE: Torch meshgrid behaves differently than numpy meshgrid!!
        locs_j_x = locs_j[...,0,:,:,:] + x_off_j
        locs_j_y = locs_j[...,1,:,:,:] + y_off_j
        locs_j_off = torch.stack([locs_j_x,locs_j_y],2)

        wts_j = wts_j.reshape(js[:1]+(self.npts,self.k_j)+js[2:])

        rs = locs_r.shape
        locs_r = locs_r.reshape(rs[0:1] + (self.npts,2,self.k_r) + rs[2:])
        y_off_r, x_off_r = torch.meshgrid([torch.arange(rs[-2],device=self.device),torch.arange(rs[-1],device=self.device)])
        locs_r_x = locs_r[...,0,:,:,:] + x_off_r
        locs_r_y = locs_r[...,1,:,:,:] + y_off_r
        locs_r_off = torch.stack([locs_r_x,locs_r_y],2)

        wr = wts_r.shape
        wts_r = torch.reshape(wts_r,wr[0:1] + (self.npts,self.k_r) + wr[2:])

        if self.pred_occluded:
            pred_occ = self.p_occ(x_j)
            pred_occ = pred_occ.reshape(js[0:1]+(self.npts,self.k_j)+js[2:])
        else:
            pred_occ = None

        return locs_j_off, wts_j, locs_r_off, wts_r, pred_occ

class Pose_multi_mdn_joint_torch_split(Pose_multi_mdn_joint_torch):

    def create_model(self):
        return mdn_joint_split(self.conf.n_classes, self.device,pretrain_freeze_bnorm=self.conf.pretrain_freeze_bnorm, k_j=self.k_j, k_r=self.k_r, wt_offset=self.wt_offset,fpn_joint_layer=self.fpn_joint_layer,fpn_ref_layer=self.fpn_ref_layer,pred_occluded=self.conf.predict_occluded)

    def loss(self, preds, labels_dict):
        assert(not self.conf.is_multi,'This is only for single animal')
        labels = labels_dict['locs'].float()
        occ = labels_dict['occ'].float()
        labels = labels.to(self.device)
        occ = occ.to(self.device)
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, occ_pred = preds

        valid_lbl = labels[...,0] > -1000

        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape(
            [locs_joint.shape[0], n_classes, 2, self.k_j * ls[-2] * ls[-1]]).permute([0, 3, 1, 2])
        ll_joint_flat = wts_joint.reshape([wts_joint.shape[0], n_classes, self.k_j * ls[-1] * ls[-2]]).permute([0,2,1])
        ll_joint_flat = torch.sigmoid(ll_joint_flat)

        dist = torch.norm(labels[:,None]-locs_joint_flat*offset,dim=-1)
        wt_dist = torch.sum(ll_joint_flat*dist,dim=1)
        wt_dist = torch.where(valid_lbl,wt_dist,torch.zeros_like(wt_dist))

        miss_cost = (valid_lbl.float()-torch.sum(ll_joint_flat,dim=1))**2

        dist_loss = torch.sum(wt_dist)+torch.sum(miss_cost)

        # Predict occluded loss
        if self.conf.predict_occluded:
            occ_flat = occ_pred.reshape([occ_pred.shape[0], n_classes, self.k_j * ls[-2] * ls[-1]]).permute([0,2,1])
            dd_occ = (occ_flat - occ[:,None,:]) ** 2
            occ_loss = torch.sum(dd_occ*ll_joint_flat)
            dist_loss = dist_loss + occ_loss*10
            # occ loss is roughly equal to missing a pose by 10px


        assign_ndx = torch.argmax(ll_joint_flat, axis=-2)
        bsz = labels.shape[0]
        npts = labels.shape[1]
        i1, i2 = torch.meshgrid(torch.arange(0, bsz, device=self.device), torch.arange(0, npts, device=self.device))
        idx = torch.round(locs_joint_flat[i1, assign_ndx,i2, :]*self.offset/self.ref_scale).long()
        idx_y = torch.clamp(idx[..., 1], 0, locs_ref.shape[-2] - 1)
        idx_x = torch.clamp(idx[..., 0], 0, locs_ref.shape[-1] - 1)


        locs_ref_dim =  locs_ref
        wts_ref_dim = wts_ref
        i1, i2 = torch.meshgrid(torch.arange(bsz, device=self.device), torch.arange(npts, device=self.device))
        ref_pred = locs_ref_dim[i1, i2, :,:, idx_y, idx_x]
        ref_pred = ref_pred * self.ref_scale
        ref_wts = wts_ref_dim[i1, i2, :, idx_y, idx_x]
        ref_wts = torch.softmax(ref_wts, 2)
        ref_dist = torch.norm(ref_pred - torch.unsqueeze(labels, -1), dim=-2)
        ref_loss_all = torch.sum(ref_wts * ref_dist, dim=-1)
        ref_loss_all = ref_loss_all * torch.clamp(1-miss_cost,0.05,1)
        ref_loss_all = torch.where(valid_lbl,ref_loss_all,torch.zeros_like(valid_lbl))

        ref_loss = ref_loss_all.sum(axis=(-1,-2))

        tot_loss = dist_loss  + ref_loss
        return tot_loss / n_classes

    def compute_dist(self, output, labels):
        locs = labels['locs'].numpy().copy()
        locs[locs<-1000] = np.nan
        is_valid_nan = np.any(np.invert(np.isnan(locs)),(-1,-2))
        is_valid_low = np.any(locs>-10000,(-1,-2))
        is_valid = is_valid_low & is_valid_nan
        pp = self.get_joint_pred(output)['ref']
        dd_all = np.linalg.norm(locs-pp,axis=-1)
        dd = np.nanmean(dd_all)
        mean_d = dd

        return mean_d

    def set_version(self,model_file):
        pass


    def get_joint_pred(self,preds):
        locs_joint, logits_joint, locs_ref, logits_ref, occ_out = preds
        locs_joint = locs_joint
        bsz = locs_joint.shape[0]
        n_classes = locs_joint.shape[1]
        n_x_j = locs_joint.shape[-1]; n_y_j = locs_joint.shape[-2]
        n_x_r = locs_ref.shape[-1]; n_y_r = locs_ref.shape[-2]
        locs_offset = self.offset
        k_ref = locs_ref.shape[-3]
        k_joint = locs_joint.shape[-3]
        ll_joint_flat = logits_joint.reshape([-1,n_classes,k_joint*n_x_j*n_y_j])
        locs_ref = locs_ref * self.ref_scale

        preds_ref = torch.ones([bsz,n_classes,2],device=self.device) * np.nan
        conf_ref = torch.ones([bsz,n_classes],device=self.device)*-100
        preds_joint = torch.ones([bsz, n_classes,2],device=self.device) * np.nan
        pred_occ = torch.ones([bsz, n_classes],device=self.device) * np.nan
        conf_joint = torch.zeros([bsz],device=self.device)

        for ndx in range(bsz):
            ids = torch.argmax(ll_joint_flat[ndx,:],axis=-1)
            for ix in range(n_classes):
                sel_ex = ids[ix]
                idx = unravel_index(sel_ex, [k_joint,n_y_j, n_x_j])
                preds_joint[ndx,ix,...] = locs_joint[ndx,ix,:,idx[0],idx[1],idx[2]] * locs_offset
                if self.conf.predict_occluded:
                    pred_occ[ndx,ix,...] = occ_out[ndx,ix,idx[0],idx[1],idx[2]]
                conf_joint[ndx] += logits_joint[ndx,ix,idx[0],idx[1],idx[2]]/n_classes
                rpred = locs_joint[ndx, ix, :, idx[0], idx[1], idx[2]] * self.offset/self.ref_scale
                mm = torch.round(rpred).int()
                mm_y = torch.clamp(mm[1],0,n_y_r-1)
                mm_x = torch.clamp(mm[0],0,n_x_r-1)
                pt_selex = logits_ref[ndx,ix,:,mm_y,mm_x].argmax()
                cur_pred = locs_ref[ndx,ix,:,pt_selex,mm_y,mm_x]
                preds_ref[ndx,ix,:] = cur_pred
                conf_ref[ndx,ix] = logits_ref[ndx,ix,pt_selex,mm_y,mm_x]

        preds_ref = preds_ref.detach().cpu().numpy().copy()
        preds_joint = preds_joint.detach().cpu().numpy().copy()
        conf_ref = conf_ref.detach().cpu().numpy().copy()
        conf_joint = conf_joint.detach().cpu().numpy().copy()
        pred_occ = pred_occ.detach().cpu().numpy().copy()


        return {'ref':preds_ref,'joint':preds_joint,'conf_joint':conf_joint,'conf_ref':conf_ref,'pred_occ':pred_occ}
