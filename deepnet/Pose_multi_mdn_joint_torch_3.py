from Pose_multi_mdn_joint_torch import Pose_multi_mdn_joint_torch
import torch

class Pose_multi_mdn_joint_torch_3(Pose_multi_mdn_joint_torch):

    def loss(self, preds, labels_dict):
        labels = labels_dict['locs'].float()
        occ = labels_dict['occ'].float()
        labels = labels.to(self.device)
        occ = occ.to(self.device)
        n_classes = self.conf.n_classes
        offset = self.offset
        locs_joint, wts_joint, locs_ref, wts_ref, occ_pred,dist_pred = preds
        j_wt_factor = max(0,(self.step[1]*0.5-self.step[0])/(self.step[1]*0.5))
        wts_joint = wts_joint - self.wt_offset*j_wt_factor

        # ll_joint has the weight logits
        ll_joint = torch.sigmoid(wts_joint) + 1e-5

        # Mask the predictions
        if self.conf.multi_loss_mask:
            mask_down = labels_dict['mask'][:,::offset,::offset].to(self.device)
            ll_joint = torch.where(mask_down[:,None,:,:]>0.5,ll_joint,torch.zeros_like(ll_joint))

        ls = locs_joint.shape
        locs_joint_flat = locs_joint.reshape(
            [locs_joint.shape[0], 1, n_classes, 2, self.k_j * ls[-2] * ls[-1]]).permute([0, 1, 4, 2, 3])
        ll_joint_flat = ll_joint.reshape([ll_joint.shape[0], self.k_j * ls[-1] * ls[-2]])
        dist_pred_flat = dist_pred.reshape([dist_pred.shape[0],n_classes,ls[-1]*ls[-2]]).permute([0,2,1])

        valid = torch.any(torch.all(labels > -1000, dim=3), dim=2)
        valid_lbl = labels[...,0] > -1000
        missing = torch.all(~valid,1)

        dd = torch.norm(locs_joint_flat * offset - labels.unsqueeze(2), dim=-1)
        # dd has the distance between all the predictions and all the labels

        qq = torch.unsqueeze(labels[..., 0], 2)
        qq = qq.repeat([1, 1, ls[-1] * ls[-2] * self.k_j, 1])
        dd1 = torch.where(qq > -1000, dd, torch.zeros_like(dd))
        # Set the distances to 0 where labels are invalid

        n_pts = ((labels[..., 0]>-1000).sum(-1)+1)

        dd_all1 = dd1.sum(-1)  # all is all the landmarks
        qq_all = torch.unsqueeze(valid,2)
        qq_all = qq_all.repeat([1,1,ls[-1]*ls[-2]*self.k_j])
        # Set distances to invalid instances to a very high value.
        dd_all = torch.where(qq_all,dd_all1,10000*torch.ones_like(dd_all1)*self.conf.n_classes)
        dd_all = dd_all/n_pts[:,:,None]

        p_assign = torch.softmax(-dd_all.detach(), axis=1)

        # assign each prediction to the label based on its distance. Then compute the weighted loss between the prediction and that label
        assign = p_assign * torch.unsqueeze(ll_joint_flat, 1)
        assign[assign<1e-10] = 0
        assign_sum = torch.where(valid,assign.sum(axis=-1),torch.ones_like(assign[:,:,0]))
        assign_norm = assign/ torch.unsqueeze(assign_sum+1e-10,dim=-1)
        assign_norm_det = assign_norm.detach()

        dloss = (assign_norm*dd_all).sum(axis=-1)
        cur_pred_loss = torch.where(valid,dloss,torch.zeros_like(dloss))


        # loss for predicting the accuracy of our prediction
        d_pred_valid = torch.abs(dd-dist_pred_flat[:,None])
        dd_valid = torch.where(valid_lbl[:,:,None],d_pred_valid,torch.zeros_like(d_pred_valid))
        dist_pred_loss = (assign_norm_det * dd_valid.sum(axis=-1)).sum(axis=(-1,-2))/50
        # dist_pred_loss = 0

        # Predict occluded loss
        if self.conf.predict_occluded:
            occ_flat = occ_pred.reshape([occ_pred.shape[0], 1, n_classes, self.k_j * ls[-2] * ls[-1]]).permute(
                [0, 1, 3, 2])
            dd_occ = (occ_flat - occ[:,:,None]) ** 2
            dd_occ = torch.where(valid[:, :, None, None], dd_occ, torch.zeros_like(dd_occ))
            # Set the loss 0 where labels are missing
            dd_occ = dd_occ.sum(-1)
            docc_loss = (assign_norm_det * dd_occ).sum(axis=-1)
            cur_occ_loss = torch.where(valid, docc_loss, torch.zeros_like(docc_loss))
            cur_pred_loss = cur_pred_loss + cur_occ_loss*10
            # occ loss is roughly equal to missing a pose by 10px


        # We want only one prediction for each label. We penalize multiple predictions by taking the total weight that gets assigned to a label. This should sum to 1. However this leads to corner case where three close by pixels can have values < 0, but the sum of their sigmoids is 1. To avoid this have that they total weight for each label is 2. With this even for corner cases we will have that one pixels value is greater than 0. Also, this will force close by pixels too to predict the pose.
        dd_all_min = (dd_all+1)/(dd_all+1).max(axis=-1,keepdim=True).values
        dd_all_min = dd_all_min.detach()

        assign_sum = (assign/dd_all_min).sum(axis=-1)
        assign_sum_sq = (assign**2).sum(axis=-1)
        assign_sum1 = torch.clamp(assign_sum,0,self.mdn_joint_max_assign*2)

        if self.use_base_loss:
            wt_loss_sum_target = 5.
        else:
            wt_loss_sum_target = 2.

        if 'mdn_scale_baseloss' in self.conf.__dict__:
            wt_loss_sum_target = n_pts
        else:
            wt_loss_sum_target = min(wt_loss_sum_target,self.mdn_joint_max_assign)

        wt_loss_all = (wt_loss_sum_target-assign_sum1)**2 + (wt_loss_sum_target/2-assign_sum_sq)**2 #+ (assign.max(axis=-1).values-1)**2*wt_loss_sum_target
        cur_wt_loss = torch.where(valid,wt_loss_all,torch.zeros_like(wt_loss_all))

        # when an example has no animal, use a different path.

        logit_sum = ll_joint_flat.sum(-1)
        logit_err = logit_sum**2
        cur_wt_loss_sum = torch.where(missing,logit_err,cur_wt_loss.sum(axis=-1))


        if 'mdn_down_weight' in self.conf.__dict__:
            down_wt = 1/self.conf.mdn_down_weight
        else:
            down_wt = 1.

        # Add base loss i.e., sum of all ll_joint. This is mainly so that all other weight locations have large negative value
        wt_loss = (cur_wt_loss_sum  * 10) #* n_classes
        # 10 is so that, 10 pixel mean error in distance loss is equivalent to missing the whole animal

        # if self.use_base_loss:
        #     cur_wt_loss_clamp = torch.zeros_like(wt_loss_all)
        # else:
        #     # underweight joint loss when animal detection weights are not working well
        #     assign_sum = torch.clamp(assign_sum,0,2) # missing is worse than more prediction
        #     cur_wt_loss_clamp = torch.where(valid,(2.-assign_sum)**2,torch.zeros_like(wt_loss_all))
        #
        # loss_wt = 1. - cur_wt_loss_clamp
        # loss_wt = torch.clamp(loss_wt,0.1,1.).detach()
        #
        # joint_loss = (cur_pred_loss*loss_wt).sum(axis=-1) #/ self.offset
        joint_loss = cur_pred_loss.sum(axis=-1)
        loss_wt = 1.

        if self.hmap_loss:
            ref_loss = self.ref_hmap_loss(locs_ref,labels_dict['hmap'],mask_down)
        else:
            ref_loss = self.ref_loss(locs_ref,wts_ref,labels,locs_joint_flat,assign,valid_lbl,loss_wt)


        tot_loss = wt_loss  + (joint_loss + ref_loss + dist_pred_loss)*down_wt
        return tot_loss / n_classes


