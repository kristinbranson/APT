%% Sam's mouse. new workflow mayank 20250617

in = {'MouseJump 1 /groups/branson/bransonlab/kwaki/ForceData/outputs/apt_review/20231110_avgc5052/20231019allmice_imported.lbl'};
out_dir = '/groups/branson/bransonlab/apt/experiments/data';
dstr = datestr(now,'YYYYmmDD');
for ndx = 1:numel(in)
  cur_in = in{ndx};
  ss = strsplit(cur_in);
  name = ss{1};
  lbl_file = ss{end};
  delete(findall(0,'type','figure'));
  lctrl = LabelerController('projfile',lbl_file);
  lobj = lctrl.labeler_;
  nalgs = numel(lobj.trackersAll);
  tndx = 0;
  for ix = 1:nalgs
    if strcmp(lobj.trackersAll{ix}.algorithmName,'mdn_joint_fpn')
      tndx = ix;
    end
  end

  lobj.trackSetCurrentTracker(tndx);
  %wb = WaitBarWithCancelCmdline('stripped');
  s = lobj.tracker.trnCreateStrippedLbl();%'wbObj',wb);
  [~,n,~] = fileparts(lbl_file);
  n = 'mice_jump';
  str_file = fullfile(out_dir,[n '_stripped' dstr '.lbl']);
  save(str_file,'-struct','s','-v7.3');
  
end

%% create the cv mat file for mice jump
fold1 = [22
18
11
20
14
4
12
];
fold2 = [6
2
19
10
3
16
5];
fold3 = [7
8
9
23
1
15
13
21
17];

mm = [];
ff = [];
cc = [];
for ndx = 1:numel(lobj.labels)
  curl = lobj.labels{ndx};
  nlbl = size(curl.p,2);
  mm(end+1:end+nlbl) = ndx;
  ff(end+1:end+nlbl) = curl.frm;
  if find(fold1==ndx)
    cc(end+1:end+nlbl) = 1;
  elseif find(fold2==ndx)
    cc(end+1:end+nlbl) = 2;
  else
    cc(end+1:end+nlbl) = 3;
  end
end

A = struct;
A.cvi = cc;
A.frame = ff;
A.movieidx = mm;
A.movies = lobj.movieFilesAll;

save('/groups/branson/bransonlab/apt/experiments/data/MouseJumpCVInfo20250617.mat','-struct','A','-v7.3');

%% Copy the entries from the google sheets
in = {'Alice	Fly	/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_expandedbehavior_20180425_FxdErrs_OptoParams20200317.lbl'};
in = {'Britton 1	Mouse	/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam0_20200318_compress20200327.lbl'
'Britton 2		/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam1_20209327_compress20200330.lbl'
'Britton 3		/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam2_20200330_compress20200330.lbl'
};
in = {'Larva larva /groups/branson/bransonlab/apt/experiments/data/Larva94A04_CM_fixedmovies_20200331.lbl'};
out_dir = '/groups/branson/bransonlab/apt/experiments/data';
dstr = datestr(now,'YYYYmmDD');
for ndx = 1:numel(in)
  cur_in = in{ndx};
  ss = strsplit(cur_in);
  name = ss{1};
  lbl_file = ss{end};
  delete(findall(0,'type','figure'));
  lobj = Labeler;
  lobj.projLoad(lbl_file);
  nalgs = numel(lobj.trackersAll);
  tndx = 0;
  for ix = 1:nalgs
    if strcmp(lobj.trackersAll{ix}.algorithmName,'mdn')
      tndx = ix;
    end
  end

  lobj.trackSetCurrentTracker(tndx);
  wb = WaitBarWithCancelCmdline('stripped');
  s = lobj.tracker.trnCreateStrippedLbl('wbObj',wb);
  [~,n,~] = fileparts(lbl_file);
  str_file = fullfile(out_dir,[n '_stripped' dstr '.lbl']);
  save(str_file,'-struct','s','-v7.3');
  
end

%% Special for Stephen
lbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updated20200317_compress20200325.lbl';
old_stripped = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updatedAndPpdbManuallyCopied20190402_dlstripped.lbl';
out_dir = '/groups/branson/bransonlab/apt/experiments/data';
dstr = datestr(now,'YYYYmmDD');
V = loadLbl(lbl_file);
S = load(old_stripped,'-mat');
S.trackerData{2}.sPrmAll = V.trackParams;
[~,n,~] = fileparts(old_stripped);
str_file = fullfile(out_dir,[n '_newparams_' dstr '.lbl']);
save(str_file,'-struct','s','-v7.3');

%% debugging stephens

lbl_file = '/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updated20200317.lbl';
delete(findall(0,'type','figure'));
lobj = Labeler;
lobj.projLoad(lbl_file);
s = lobj.tracker.trnCreateStrippedLbl('wbObj',wb);
r = load('/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updated20200317_compress20200325_stripped20200403.lbl','-mat');
t = load('/groups/branson/bransonlab/apt/experiments/data/sh_trn4992_gtcomplete_cacheddata_updatedAndPpdbManuallyCopied20190402_dlstripped.lbl','-mat');
%%
vw=1;
aa = r.preProcData_I(:,vw);
aa = cell2array(aa);
qq = aa(:,:,end-48);
bb = s.preProcData_I(:,vw);
bb = cell2array(bb);;
pp = bb(:,:,end-48);
cc = t.preProcData_I(:,vw);
cc = cell2array(cc);;
rr = cc(:,:,end-48);
figure;imagesc(double(qq)-double(pp))
figure;imagesc(double(pp)-double(rr))

locs = r.preProcData_P(end-48,:);
locs = reshape(locs,[5,2,2]);
figure;
subplot(1,2,1);
imshow(qq); 
hold on;
scatter(locs(:,vw,1),locs(:,vw,2),'.');
title('Compressed')
subplot(1,2,2);
imshow(rr); 
hold on;
scatter(locs(:,vw,1),locs(:,vw,2),'.');
title('unCompressed')
