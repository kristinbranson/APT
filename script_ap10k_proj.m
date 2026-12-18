
%% create single animal movie from training data set
im_dir = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown/train';

dd = dir(fullfile(im_dir,'*.png'));

n = numel(dd);
%rord = randperm(n);
rord = 1:n;
vidobj = VideoWriter('~/temp/ap36k_train','Uncompressed AVI');
open(vidobj);
for ndx = 1:n
  im = imread(fullfile(im_dir,dd(rord(ndx)).name));
  writeVideo(vidobj,im);
end
close(vidobj)

%%
lbl_file = '/groups/branson/bransonlab/mayank/apt_cache_2/ap36k_topdown/train_TF.json';
jj = fileread(lbl_file);
J = jsondecode(jj);
lbls = ones(17,3,n)*nan;
for ndx = 1:numel(J.annotations)
  aa = J.annotations(ndx).keypoints;
  aa = reshape(aa,[3,17])';
  aa(aa(:,3)==0,1)=nan;
  aa(aa(:,3)==0,2)=nan;
  lndx = J.annotations(ndx).image_id+1;
  lbls(:,:,lndx) = aa;
end

lbl_pts = lbls(:,1:2,:);
T = TrkFile(17,1,1,n,{},'pTrkTag',{squeeze(lbls(:,3,:))<1},'pTrk',{lbl_pts},'pTrkFrm',1:n);
T.save('~/temp/ap36k_label.trk')


%%
count = 0;
fg = randperm(1465);
ndx = 1;
while count<121
  fr = fg(ndx);
  ss = lobj.labels2{1}.pTrk{1}(:,:,fr);
  valid = ~all(isnan(ss(:,1)));
  if ~valid, ndx = ndx+1; continue; end
  lobj.setFrame(fr);

  lobj.labelPosSet(ss);

  lobj.lblCore.newFrame(fr,fr,1);
  count = count+1;
  ndx = ndx+1;

end

%%
L = TrkFile.load('~/temp/ap36k_cow_label.trk');
P = TrkFile.load('/groups/branson/home/kabram/temp/ap36k_cow_cow36_120_random_mdn_joint_fpn.trk');

zz = squeeze( nansum(sum( (L.pTrk{1}-P.pTrk{1}).^2,2),1));
[aa,bb] = sort(zz,'descend','MissingPlacement','last');

%% create coco APT lbl file
lbl_file = '/groups/branson/bransonlab/mayank/coco/annotations/person_keypoints_train2017.json';
out_size = [512,512];
jj = fileread(lbl_file);
J = jsondecode(jj);
iid = [J.images(:).id];
aid = unique([J.annotations(:).image_id]);
im_dir = '/groups/branson/bransonlab/mayank/coco/train2017';
n = numel(aid);

vidobj = VideoWriter('~/bransonlab/coco/coco_vid_train','Uncompressed AVI');
open(vidobj);
for ndx = 1:n
  cur_id = aid(ndx);
  indx = find(iid==cur_id);
  originalImage = imread(fullfile(im_dir,J.images(indx).file_name));

  % Calculate the scaling factors
  scaleFactors = out_size./ size(originalImage,[1,2]);
  
  % Find the minimum scaling factor to maintain the aspect ratio
  minScale = min(scaleFactors);
  
  % Calculate the new dimensions after resizing
  newSize = round(size(originalImage,[1,2]) * minScale);
  
  % Resize the image using imresize
  resizedImage = imresize(originalImage, newSize);
  
  % Calculate the amount of padding needed
  padding = out_size - newSize;
  
  % Calculate padding for each side
  bottomPadding = padding(1);
  rightPadding = padding(2);
  
  % Add padding to the resized image
%  paddedImage = padarray(resizedImage, [topPadding, leftPadding], 'pre');
  paddedImage = padarray(resizedImage, [bottomPadding, rightPadding], 'post');

  writeVideo(vidobj,paddedImage);
end
close(vidobj)

%%
lbl_file = '/groups/branson/bransonlab/mayank/coco/annotations/person_keypoints_train2017.json';
jj = fileread(lbl_file);
J = jsondecode(jj);
aid = unique([J.annotations(:).image_id]);
n = numel(aid);
all_aid = [J.annotations(:).image_id];
maxn = 20;
all_lbls = nan(17,3,maxn,n);
for ndx = 1:n
  cur_id = aid(ndx);
  indx = find(iid==cur_id);
  originalImage = imread(fullfile(im_dir,J.images(indx).file_name));
  scaleFactors = out_size./ size(originalImage,[1,2]);
  minScale = min(scaleFactors);

  ss = find(all_aid==cur_id);
  count = 1;
  for sid = 1:numel(ss)
    aa = J.annotations(ss(sid)).keypoints;
    aa = reshape(aa,[3,17])';
    aa(:,1:2) = aa(:,1:2)*minScale;
    aa(aa(:,3)==0,1)=nan;
    aa(aa(:,3)==0,2)=nan;
    all_lbls(:,:,count,ndx) = aa;
    count = count+1;
  end
end

lbl_pts = all_lbls(:,1:2,:,:);
pTrk = {};
pTrkTag = {};
for ndx = 1:maxn
  pTrk{ndx} = squeeze(all_lbls(:,1:2,ndx,:));
  pTrkTag{ndx} = squeeze(all_lbls(:,3,ndx,:)<1);
end
T = TrkFile(17,1:maxn,ones(1,maxn),n*ones(1,maxn),{},'pTrkTag',pTrkTag,'pTrk',pTrk,'pTrkFrm',1:n);
T.save('~/bransonlab/coco/coco_train_label.trk')


