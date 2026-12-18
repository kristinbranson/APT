%% For stephen
A = cell(1,2);
for view = 1:2
  matfile=sprintf('/nrs/branson/mayank/apt_cache/stephen_view%d_time.mat',view-1);
  A{view} = load(matfile);
end

clbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_olderprojects/sh_trn4523_gtcomplete_cacheddata.lbl';
C = load(clbl_file,'-mat');
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updatedAndPpdbManuallyCopied20190402.lbl';
L =load(lbl_file,'-mat');
name =  'stephen';

%% Romain

A = cell(1,2);
for view = 1:2
  matfile=sprintf('~/nrs/apt_cache/romain_view%d_cv.mat',view-1);
  A{view} = load(matfile);
end

lbl_file = '/groups/branson/bransonlab/apt/experiments/data/romainTrackNov18_updateDec06_al_portable_mdn60k_openposewking.lbl';
L =loadLbl(lbl_file);
C = L;

name = 'romain';

%%

pfs1 = {'pred','labels','mdn_pred','unet_pred'};
pfs2 = {'pTrk','pTrkLabels','pTrklocs_mdn','pTrklocs_unet'};
cfs1 = {'mdn_conf','unet_conf'};
cfs2 = {'pTrkconf','pTrkconf_unet'};

npts = size(A{1}.mdn{end}.labels,2);
nex =  size(A{1}.mdn{end}.labels,1);
res_3d_1 = zeros(size(A{1}.mdn{end}.labels));
res_3d_2 = zeros(size(A{1}.mdn{end}.labels));
res_3d = zeros(nex,npts,3);

res_3d_exp_1 = zeros(size(A{1}.mdn{end}.labels));
res_3d_exp_2 = zeros(size(A{1}.mdn{end}.labels));
res_3d_exp = zeros(nex,npts,3);

labels1 = zeros(size(A{1}.mdn{end}.labels));
labels2 = zeros(size(A{1}.mdn{end}.labels));
labels1_re = zeros(size(A{1}.mdn{end}.labels));
labels2_re = zeros(size(A{1}.mdn{end}.labels));
labels_3dd = zeros(nex,npts,3);
preds1 =  zeros(size(A{1}.mdn{end}.labels));
preds2 =  zeros(size(A{1}.mdn{end}.labels));
iscal = zeros(nex,1);

preds_3d_view1_re=struct;
preds_3d_view2_re=struct;
preds_3d=struct;
preds_view1=struct;
preds_view2=struct;
labels_view1=struct;
labels_view2=struct;
labels_view1_re=struct;
labels_view2_re=struct;
labels_3d=struct;
preds_3d_view1_re_exp=struct;
preds_3d_view2_re_exp=struct;
preds_3d_exp=struct;


methods = fieldnames(A{1});
for zndx = 1:numel(methods)
  
for ndx = 1:size(A{1}.mdn{end}.labels,1)

  cur_m = methods{zndx};
  info = A{1}.mdn{end}.info;
  mndx = info(ndx,1,1)+1;
  fndx = info(ndx,1,2)+1;

  dd1 = zeros(npts,2,1);
  dd2 = zeros(npts,1);
  dd3 = cell(npts,1);
  dummytrk = struct('pTrk',{dd1},...
                    'pTrkLabels',{dd1},...
                    'pTrkFrm',1,...
                    'pTrkTS',{dd2},...
                    'pTrkTag',{dd3},...
                    'pTrkconf',{dd2},...
                    'pTrkconf_unet',{dd2},...
                    'pTrklocs_mdn',{dd1},...
                    'pTrkiTgt',1,...
                    'pTrklocs_unet',{dd1}...
                    );

  if isempty(L.movieFilesAllGTCropInfo) ,
    x1 = 0; y1=0; x2=0; y2=0;
    pfs1 = {'pred','labels'};
    pfs2 = {'pTrk','pTrkLabels'};
    cfs1 = {};
    cfs2 = {};

  else
    x1 = L.movieFilesAllGTCropInfo{mndx}(1).roi(1);
    y1 = L.movieFilesAllGTCropInfo{mndx}(1).roi(3);
    x2 = L.movieFilesAllGTCropInfo{mndx}(2).roi(1);
    y2 = L.movieFilesAllGTCropInfo{mndx}(2).roi(3);
    if strcmp(cur_m,'mdn'),
      pfs1 = {'pred','labels','mdn_pred','unet_pred'};
      pfs2 = {'pTrk','pTrkLabels','pTrklocs_mdn','pTrklocs_unet'};
      cfs1 = {'mdn_conf','unet_conf'};
      cfs2 = {'pTrkconf','pTrkconf_unet'};
    else
      pfs1 = {'pred','labels'};
      pfs2 = {'pTrk','pTrkLabels'};
      cfs1 = {};
      cfs2 = {};
    end

  end
  
  trk1 = dummytrk;
  trk2 = dummytrk;

  for nn = 1:numel(pfs1)
    tt1 = squeeze(A{1}.(cur_m){end}.(pfs1{nn})(ndx,:,:));
    tt2 = squeeze(A{2}.(cur_m){end}.(pfs1{nn})(ndx,:,:));
    tt1(:,1) = tt1(:,1) + x1;
    tt1(:,2) = tt1(:,2) + y1;
    tt2(:,1) = tt2(:,1) + x2;
    tt2(:,2) = tt2(:,2) + y2;

    trk1.(pfs2{nn}) = tt1;
    trk2.(pfs2{nn}) = tt2;
  end
  labels1(ndx,:,:) = trk1.pTrkLabels;
  labels2(ndx,:,:) = trk2.pTrkLabels;
  preds1(ndx,:,:) = trk1.pTrk;
  preds2(ndx,:,:) = trk2.pTrk;

  for nn = 1:numel(cfs1)
    tt1 = squeeze(A{1}.(cur_m){end}.(cfs1{nn})(ndx,:,:));
    tt2 = squeeze(A{2}.(cur_m){end}.(cfs1{nn})(ndx,:,:));

    trk1.(cfs2{nn}) = tt1';
    trk2.(cfs2{nn}) = tt2';
  end

  if isempty(L.movieFilesAllGT)
    nr = L.movieInfoAll{mndx,1}.info.nr;
    nc = L.movieInfoAll{mndx,1}.info.nc;
    roi = [1 nc 1 nr; 1 nc 1 nr];
    crig = C.viewCalibrationData{mndx};

  else
    nr = L.movieInfoAllGT{mndx,1}.info.nr;
    nc = L.movieInfoAllGT{mndx,1}.info.nc;
    roi = [1 nc 1 nr; 1 nc 1 nr];
    crig = C.viewCalibrationDataGT{mndx};
  end
  [trk3d_1, trk3d_2] = PostProcess.triangulate(trk1,trk2,roi,crig,'triangulate');
  res_3d_1(ndx,:,:) = trk3d_1.pTrk;
  res_3d_2(ndx,:,:) = trk3d_2.pTrk;
  res_3d(ndx,:,:) = trk3d_1.pTrk3d;

  [trk3d_1, trk3d_2] = PostProcess.triangulate(trk1,trk2,roi,crig,'experimental');
  res_3d_exp_1(ndx,:,:) = trk3d_1.pTrk;
  res_3d_exp_2(ndx,:,:) = trk3d_2.pTrk;
  res_3d_exp(ndx,:,:) = trk3d_1.pTrk3d;
   
  trk1.pTrk = trk1.pTrkLabels;
  trk2.pTrk = trk2.pTrkLabels;
  [trk3d_1, trk3d_2] = PostProcess.triangulate(trk1,trk2,roi,crig,'triangulate');
  labels1_re(ndx,:,:) = trk3d_1.pTrk;
  labels2_re(ndx,:,:) = trk3d_2.pTrk;
  labels_3dd(ndx,:,:) = trk3d_1.pTrk3d;
  
  if strcmp(class(crig),'CalRigSH')
    iscal(ndx) =1;    
  end
  
  preds_3d_view1_re.(cur_m) = res_3d_1;
  preds_3d_view2_re.(cur_m) = res_3d_2;
  preds_3d.(cur_m) = res_3d;
  preds_view1.(cur_m) = preds1;
  preds_view2.(cur_m) = preds2;
  labels_view1.(cur_m) = labels1;
  labels_view2.(cur_m) = labels2;
  labels_view1_re.(cur_m) = labels1_re;
  labels_view2_re.(cur_m) = labels2_re;
  labels_3d.(cur_m) = labels_3dd;
  if strcmp(cur_m,'mdn')
    preds_3d_view1_re_exp.(cur_m) = res_3d_exp_1;
    preds_3d_view2_re_exp.(cur_m) = res_3d_exp_1;
    preds_3d_exp.(cur_m) = res_3d_exp;
  end
  
end
end
out_file = sprintf('/nrs/branson/mayank/apt_cache/%s_3d_results.mat',name);
save(out_file,'preds_3d_view1_re','preds_3d_view2_re','preds_3d',...
      'preds_3d_view1_re_exp','preds_3d_view2_re_exp','preds_3d_exp',...
      'labels_view1_re','labels_view2_re','labels_3d','info',...
      'preds_view1','preds_view2','labels_view1','labels_view2')

%%
fprintf('Distance between labels\n');
rr1 = sqrt(sum((labels1_re-labels1).^2,3));
prctile(rr1,[50,75,90,95],1)

fprintf('--- View 1 Improvements ---- \n');
dd1 = sqrt(sum((preds1-labels1).^2,3));
ss1 = prctile(dd1,[50,75,90,95],1);
qq1 = sqrt(sum((res_3d_1-labels1).^2,3));
tt1 = prctile(qq1,[50,75,90,95],1);
ss1-tt1


fprintf('--- View 2 Improvment ---- \n');
dd2 = sqrt(sum((preds2-labels2).^2,3));
ss2 = prctile(dd2,[50,75,90,95],1);
qq2 = sqrt(sum((res_3d_2-labels2).^2,3));
tt2 = prctile(qq2,[50,75,90,95],1);
ss2 - tt2
