from Pose_multi_mdn_joint_torch import Pose_multi_mdn_joint_torch, my_vit, my_convnext, my_hrnet_fpn_backbone, my_resnet_fpn_backbone, pred_layers
import torch
import numpy as np
import PoseTools
import torch.nn as nn
import torch
import torch.nn.functional as F
from torchvision import models
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone, BackboneWithFPN
import numpy as np
import PoseTools
from torchvision.ops import misc as misc_nn_ops

import scipy.spatial.distance as ssd
from scipy.cluster.hierarchy import linkage, dendrogram, fcluster


class mdn_joint_hmap(nn.Module):

    def __init__(self, npts, device, pretrain_freeze_bnorm=True, k_j=4, k_r=3, wt_offset=-5,fpn_joint_layer=3,fpn_ref_layer=0,pred_occluded=False,backbone_type='resnet50',use_hrnet=False,dropout=0.0,do_dist_pred=True,hmap_loss=False,im_sz=None):
        super(mdn_joint_hmap,self).__init__()

        bn_layer = misc_nn_ops.FrozenBatchNorm2d if pretrain_freeze_bnorm else None
        # Use already available fpn. woohoo.
        if use_hrnet:
            if backbone_type == 'vit':
                backbone = my_vit(im_sz)
                n_ftrs = 768
            elif backbone_type == 'convnext':
                backbone = my_convnext()
                n_ftrs = 1024
            else:
                backbone = my_hrnet_fpn_backbone()
                n_ftrs = 32
        else:
            backbone = my_resnet_fpn_backbone(backbone_type,pretrained=True,trainable_layers=5,norm_layer=bn_layer)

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

        self.locs_joint = pred_layers(n_ftrs, npts*8*k_j,dropout)
        self.wts_joint = pred_layers(n_ftrs, npts)
        if hmap_loss:
            self.locs_ref = pred_layers(n_ftrs,npts,dropout)
        else:
            self.locs_ref = pred_layers(n_ftrs,npts*2*k_r,dropout)
        self.wts_ref = pred_layers(n_ftrs,npts*k_r)
        if do_dist_pred:
            self.dist_pred = pred_layers(n_ftrs,npts)
        else:
            self.dist_pred = None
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
        self.hmap_loss = hmap_loss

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
        if self.dist_pred is None:
            dist_pred = None
        else:
            dist_pred = self.dist_pred(x_j)

        js = locs_j.shape
        locs_j = locs_j.reshape(js[0:1] + (self.npts,8) + js[2:])


        js = locs_j.shape
        # locs_j = locs_j.reshape(js[0:1] + (self.npts,8) + js[2:])
        y_off_j, x_off_j = torch.meshgrid([torch.arange(js[-2],device=self.device),torch.arange(js[-1],device=self.device)])
        # Add the offsets. NOTE: Torch meshgrid behaves differently than numpy meshgrid!!
        locs_j_off = torch.stack([
                        locs_j[...,0,:,:] + x_off_j/32.,
                        locs_j[...,1,:,:] + x_off_j/16.,
                        locs_j[...,2,:,:] + x_off_j/8.,
                        locs_j[...,3,:,:] + x_off_j/4.,
                        locs_j[...,4,:,:] + y_off_j/32.,
                        locs_j[...,5,:,:] + y_off_j/16.,
                        locs_j[...,6,:,:] + y_off_j/8.,
                        locs_j[...,7,:,:] + y_off_j/4.,
                                ],-3)
        # locs_j_x = locs_j[...,:4,:,:] + x_off_j/16.
        # locs_j_y = locs_j[...,4:,:,:] + y_off_j/16.
        # locs_j_off = torch.concat([locs_j_x,locs_j_y],-3)

        if self.hmap_loss:
            locs_r_off = locs_r
        else:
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
            pred_occ = pred_occ.reshape(js[0:1]+(self.npts,)+js[3:])
        else:
            pred_occ = None

        return locs_j_off, wts_j, locs_r_off, wts_r, pred_occ, dist_pred


class Pose_multi_mdn_joint_torch_2(Pose_multi_mdn_joint_torch):

    def create_model(self):
        backbone_type = self.conf.get('mdn_backbone','resnet50')
        use_hrnet = self.conf.get('mdn_use_hrnet',False)
        dropout = self.conf.get('mdn_dropout',0.0)
        return mdn_joint_hmap(self.conf.n_classes, self.device,pretrain_freeze_bnorm=self.conf.pretrain_freeze_bnorm, k_j=self.k_j, k_r=self.k_r, wt_offset=self.wt_offset,fpn_joint_layer=self.fpn_joint_layer,fpn_ref_layer=self.fpn_ref_layer,pred_occluded=self.conf.predict_occluded,backbone_type=backbone_type,use_hrnet=use_hrnet,dropout=dropout,do_dist_pred=self.do_dist_pred,hmap_loss=self.hmap_loss,im_sz=self.conf.imsz)

    def set_version(self,model_file):
        self.version = 1

    def loss(self, preds, labels_dict):
        labels = labels_dict['locs'].float()

        ll_np = labels.numpy()
        ll_hm = (PoseTools.create_label_images(ll_np,self.conf.imsz, self.offset, 2)+1)/2
        # move this to precprocessing
        ll_hm = np.clip(ll_hm,0,1).transpose([0,3,1,2])
        ll_hm = torch.tensor(ll_hm).to(self.device)

        hm_sum = 25 # sum of weight of single heatmap gaussian

        occ = labels_dict['occ'].float()
        labels = labels.to(self.device)
        occ = occ.to(self.device)
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, occ_pred,dist_pred = preds

        # ll_joint has the weight logits
        # ll_joint = torch.sigmoid(wts_joint) + 1e-5
        ll_joint = wts_joint

        # Mask the predictions
        if self.conf.multi_loss_mask:
            mask_down = labels_dict['mask'][:,::offset,::offset].to(self.device)
            ll_joint = torch.where(mask_down[:,None,:,:]>0,ll_joint,torch.zeros_like(ll_joint))

        loss_hm = ((ll_joint-ll_hm)**2).sum(axis=(-1,-2,-3))/hm_sum

        n_pts = ((labels[..., 0]>-1000).sum(-1)+1)

        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape(
            [locs_joint.shape[0], 1, n_classes, 8,self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2, 3])
        dist_pred_flat = dist_pred.reshape([dist_pred.shape[0],n_classes,ls[-1]*ls[-2]]).permute([0,2,1])
        # last npts is for the heatmap, first npts is the pose prediction

        valid = torch.any(torch.all(labels > -1000, dim=3), dim=2)
        valid_lbl = labels[...,0] > -1000
        missing = torch.all(~valid,1)

        y,x = torch.meshgrid([torch.arange(ls[-2],device=self.device),torch.arange(ls[-1],device=self.device)])
        y = y[None,None,:,:].repeat([ls[0],labels.shape[2],1,1])*self.offset
        x = x[None,None,:,:].repeat([ls[0],labels.shape[2],1,1])*self.offset

        dlabels = torch.stack([x,y],2).float().to(self.device)
        dlabels = torch.norm(dlabels[:,None] - labels[...,None,None], dim=3)

        p_assign = torch.softmax(-dlabels, axis=1)

        assign = p_assign * torch.unsqueeze(ll_hm, 1)
        assign = assign.permute([0,1,3,4,2])
        assign = assign.reshape(assign.shape[:2] + (ls[-1] * ls[-2],assign.shape[-1]))

        locs_assign = locs_joint_flat * assign[:,:,:,:,None]
        locs_mean = locs_assign.sum(axis=(2,3))/(assign.sum(axis=(2,3))+0.0001)[...,None]

        pull_loss = (torch.norm( locs_mean[:,:,None,None] - locs_joint_flat,dim=-1)*assign).sum(axis=(-1,-2))
        pull_loss = torch.where(valid,pull_loss,torch.zeros_like(pull_loss)).sum(axis=-1)

        push_loss = torch.norm(locs_mean[:,None] - locs_mean[:,:,None],dim=-1)
        push_loss = push_loss+torch.eye(push_loss.shape[-1]).to(self.device)*2
        push_loss = torch.maximum(1-push_loss,torch.Tensor([0]).to(self.device))
        push_loss = torch.where(valid[:, None] * valid[..., None], push_loss, torch.zeros_like(push_loss))

        joint_loss = pull_loss/hm_sum + push_loss.sum(axis=(-1,-2))*n_classes


        # dd = torch.norm(locs_joint_flat  - labels[:,:,None,:,:,None], dim=-2)
        # # dd has the distance between all the predictions and all the labels
        #
        # qq = labels[:,:,None,:,0,None]
        # dd1 = torch.where(qq > -1000, dd, torch.zeros_like(dd))
        # # Set the distances to 0 where labels are invalid
        #
        #
        # dd_all1 = dd1.sum(-2)  # all is all the landmarks
        # # Set distances to invalid instances to a very high value.
        # dd_all = torch.where(valid[:,:,None,None],dd_all1,10000*torch.ones_like(dd_all1)*self.conf.n_classes)
        # dd_all = dd_all/n_pts[:,:,None,None]
        #
        # # ll_joint_flat = ll_joint.reshape(ll_joint.shape[:2] + ( self.k_j * ls[-1] * ls[-2],))
        #
        # dloss = (assign*dd_all).sum(axis=(-1,-2))
        # cur_pred_loss = torch.where(valid,dloss,torch.zeros_like(dloss))

        # d_pred_valid = torch.abs(dd-dist_pred_flat[:,None])
        # dd_valid = torch.where(valid_lbl[:,:,None,:,None],d_pred_valid,torch.zeros_like(d_pred_valid))
        # dist_pred_loss = (assign * dd_valid.sum(axis=-2)).sum(axis=(-1,-2,-3))/50
        dist_pred_loss = 0

        # Predict occluded loss
        # if self.conf.predict_occluded:
        #     occ_flat = occ_pred.reshape([occ_pred.shape[0], 1, n_classes, n_classes,self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2,3])
        #     dd_occ = (occ_flat - occ[:,:,None,:,None]) ** 2
        #     dd_occ = torch.where(valid[:, :, None, None,None], dd_occ, torch.zeros_like(dd_occ))
        #     # Set the loss 0 where labels are missing
        #     dd_occ = dd_occ.sum(-2)
        #     docc_loss = (assign * dd_occ).sum(axis=(-1,-2))
        #     cur_occ_loss = torch.where(valid, docc_loss, torch.zeros_like(docc_loss))
        #     cur_pred_loss = cur_pred_loss + cur_occ_loss*10
        #     # occ loss is roughly equal to missing a pose by 10px
        #
        #
        # joint_loss = cur_pred_loss.sum(axis=-1)
        # loss_wt = 1.
        #
        # if self.hmap_loss:
        #     ref_loss = self.ref_hmap_loss(locs_ref,labels_dict['hmap'],mask_down)
        # else:
        #     ref_loss = self.ref_loss(locs_ref,wts_ref,labels,locs_joint_flat,assign,valid_lbl,loss_wt)
        #
        #
        # tot_loss = loss_hm  + joint_loss + ref_loss + dist_pred_loss
        tot_loss = loss_hm  + joint_loss + dist_pred_loss
        return tot_loss / n_classes

    def get_joint_pred(self,preds):
        n_max = self.conf.max_n_animals
        n_min = self.conf.min_n_animals
        locs_joint, logits_joint, locs_ref, logits_ref, occ_out,dist_pred = preds
        bsz = locs_joint.shape[0]
        n_classes = self.conf.n_classes
        n_x_j = locs_joint.shape[-1]; n_y_j = locs_joint.shape[-2]
        n_x_r = locs_ref.shape[-1]; n_y_r = locs_ref.shape[-2]
        locs_offset = self.offset
        k_ref = locs_ref.shape[-3]
        k_joint = locs_joint.shape[-3]
        ll_joint_flat = logits_joint.reshape([-1,n_classes*n_x_j*n_y_j])

        if hasattr(self.conf,'mdn_joint_thres'):
            joint_thres = self.conf.mdn_joint_thres
        else:
            joint_thres = .2

        preds_ref = torch.ones([bsz,n_max, n_classes,2],device=self.device) * np.nan
        conf_ref = torch.ones([bsz,n_max,n_classes],device=self.device)*-100
        preds_joint = np.ones([bsz,n_max, n_classes,2]) * np.nan
        pred_occ = np.ones([bsz,n_max, n_classes]) * np.nan
        conf_joint = np.ones([bsz,n_max,n_classes])*-100
        if dist_pred is not None:
            dist_joint = torch.ones([bsz,n_max,n_classes],device=self.device)*np.nan
            dist_pred = dist_pred.reshape([bsz,n_classes,n_y_j,n_x_j])
        else:
            dist_joint = None
        match_dist_factor = 0.2 #self.conf.multi_match_dist_factor
        assert ll_joint_flat.shape[1] >= n_min, f'The max number of animals with image size {self.conf.imsz} is {ll_joint_flat.shape[1]} while the minimum animals set is {n_min}'
        top_k_factor = self.top_k_factor
        for ndx in range(bsz):

            k_sz = 9 if self.conf.mdn_use_hrnet else 3
            p_sz = (k_sz-1)//2
            # logits_hm = torch.sigmoid(logits_joint[ndx,...])
            logits_hm = logits_joint[ndx]
            max_pool = F.max_pool2d(logits_hm,kernel_size=k_sz,stride=1,padding=p_sz)
            cur_wt = torch.where(max_pool==logits_hm,logits_hm,0.)

            jj = torch.where(cur_wt>0.2)
            if len(jj[0]) == 0:
                continue
            curi = locs_joint[ndx, jj[0], :, jj[1], jj[2] ] * self.offset
            qq = np.array([j.cpu().numpy() for j in jj])

            if False:
                skel = np.array(self.conf.op_affinity_graph)
                mdskl(tn(curi).transpose([2, 0, 1]), skel)
                plt.scatter(tn(jj[2]) * 4, tn(jj[1]) * 4)
                plt.show()

                # color coded by landmark
                skel = np.array(self.conf.op_affinity_graph)
                cc = pt.get_cmap(14)
                for ixx in range(len(jj[0])):
                    dskl(tn(curi[:, :, ixx]), skel, cc=cc[tn(jj[0][ixx])])
                plt.scatter(tn(jj[2]) * 4, tn(jj[1]) * 4,c=cc[tn(jj[0])])
                plt.show()

                pt.show_stack(np.clip(tn(dd_all.detach().reshape([16, 30, 128, 128]))[ix, :9], 0, 500), 3, 3, 'jet')
                pt.show_stack(np.clip(tn(ll_joint.detach().reshape([16, 14, 128, 128]))[ix, :], 0, 500), 4, 4, 'jet')
                pt.show_stack(np.clip(tn(ll_hm.detach().reshape([16, 14, 128, 128]))[ix, :], 0, 500), 4, 4, 'jet')

            dx = torch.norm(curi[None,] - curi[:,None], dim=-1)
            # sz = torch.sqrt(torch.mean(torch.max(curi, axis=0)[0] - torch.min(curi, axis=0)[0], axis=0))

            # dist_mat = (dx/sz[None])/sz[:,None]
            dist_mat = dx
            dist_mat = dist_mat.cpu().numpy()
            dist_mat = (dist_mat + dist_mat.T)/2
            distArray = ssd.squareform(dist_mat)
            if dist_mat.shape[0] > 1:
                Z = linkage(distArray, 'average')
                Ff = fcluster(Z, 0.5, criterion='distance')
            else:
                Ff = np.array([1])

            if False:
                plt.figure()
                dn = dendrogram(Z)

            # qq = np.array([j.cpu().numpy() for j in jj])
            # ss = np.clip(dist_pred[0].cpu().numpy()[:, qq[0],qq[1], qq[2]],1,1000000)
            # ww = torch.norm(curi[..., None] - curi[..., None, :], dim=1)
            # ww = ww.cpu().numpy() / ((ss[..., None]+ss[:, None])/2)
            # dmat = (ww.mean(axis=0) + ww.mean(axis=0).T) / 2
            # da = ssd.squareform(dmat)
            # if dmat.shape[0] > 1:
            #     Y = linkage(da, 'average')
            #     Gf = fcluster(Y, 1, criterion='distance')
            # else:
            #     Gf = np.array([1])
            # if False:
            #     plt.figure()
            #     dn1 = dendrogram(Y)
            #
            # oo = occ_out[0, :, jj[0], jj[1], jj[2]].cpu().numpy()
            # oof = (oo[:, None] + oo[:, :, None]) / 2
            # gg = ww * (1 - np.clip(oof,0,1))
            # g_mean = gg.sum(axis=0) / (1 - np.clip(oof,0,1)+0.0001).sum(axis=0)
            # dmato = (g_mean + g_mean.T) / 2
            # dao = ssd.squareform(dmato)
            # if dmato.shape[0] > 1:
            #     X = linkage(dao, 'average')
            #     Hf = fcluster(X, 1, criterion='distance')
            # else:
            #     Hf = np.array([1])
            #
            # if False:
            #     plt.figure()
            #     dn2 = dendrogram(X)

            n_det = Ff.max()
            for n in range(min(n_det,n_max)):
                curj = np.array([jk[Ff==n+1].cpu().numpy() for jk in jj])
                for cls in range(self.conf.n_classes):
                    cur_p = np.where(curj[0]==cls)[0]
                    if len(cur_p) == 0:
                        preds_joint[ndx,n,cls] = np.nan
                        conf_joint[ndx,n,cls] = 0.1
                        pred_occ[ndx,n,cls] = 1
                    else:
                        max_p = torch.argmax(cur_wt[cls,curj[1][cur_p],curj[2][cur_p]])
                        preds_joint[ndx,n,cls] = np.array([curj[2][cur_p[max_p]],curj[1][cur_p[max_p]]])*self.offset
                        conf_joint[ndx,n,cls] = cur_wt[cls,curj[1][cur_p[max_p]],curj[2][cur_p[max_p]]]
                        if self.conf.predict_occluded:
                            pred_occ[ndx,n,cls] = occ_out[ndx,cls,curj[1][cur_p[max_p]],curj[2][cur_p[max_p]]]


        # preds_joint = preds_joint.detach().cpu().numpy().copy()
        # conf_joint = conf_joint.detach().cpu().numpy().copy()
        # pred_occ = pred_occ.detach().cpu().numpy().copy()

        preds_ref = preds_joint
        conf_ref = conf_joint

        if dist_pred is not None:
            dist_joint = dist_joint.detach().cpu().numpy().copy()
        dist_joint = None


        return {'ref':preds_ref,'joint':preds_joint,'conf_joint':conf_joint,'conf_ref':conf_ref,'pred_occ':pred_occ,'conf_dist':dist_joint}


    def merge_flip(self,locs,flip_locs,x_sz,conf_flip,dpred,dpred_flip):
        conf = self.conf
        match_dist_factor = 0.25 #self.conf.multi_match_dist_factor

        flip_matches = conf.flipLandmarkMatches
        out_locs = locs.copy()
        fl = flip_locs.copy()
        if dpred is not None:
            dpred_fl = dpred_flip.copy()
        for ndx in range(conf.n_classes):
            if str(ndx) in flip_matches:
                jj = flip_matches[str(ndx)]
                fl[:,ndx] = flip_locs[:,jj]
                if dpred is not None:
                    dpred_fl[:,ndx] = dpred_flip[:,jj]
        fl[...,0] = x_sz-fl[...,0]
        v1 = ~np.all(np.isnan(locs[...,0]),axis=-1)
        nv1 = np.sum(v1)
        v2 = ~np.all(np.isnan(fl[...,0]),axis=-1)
        done_count = nv1
        matched = np.zeros(locs.shape[0])
        if dpred is not None:
            dpred_out = dpred.copy()
        else:
            dpred_out = None
        for ndx in np.where(v2)[0]:
            curp = fl[ndx]
            dprev = np.nanmean(np.linalg.norm(locs[v1, ...] - curp[None, ...], axis=-1),axis=-1)
            # Find the animal size as the mean length of the bounding box
            cur_sz = np.mean(np.nanmax(curp,axis=-2) - np.nanmin(curp,axis=-2))
            nms_dist = cur_sz * match_dist_factor
            if np.nanmin(dprev) < nms_dist:
                lndx = np.argmin(dprev)
                out_locs[lndx] = np.nanmean([locs[lndx], curp],axis=0)
                matched[lndx] = 1
                if dpred is not None:
                    dpred_out[lndx] = np.nanmean([dpred[lndx], dpred_fl[ndx]],axis=0)
            elif done_count < conf.max_n_animals:
                out_locs[done_count] = curp
                if dpred is not None:
                    dpred_out[done_count] = dpred_fl[ndx]
                done_count += 1
        # to_del = np.where( (matched < 0.5)&v1)[0]
        # out_locs[to_del] = np.nan

        return out_locs,dpred_out
