%% Multianimal lbl file generation for APT experiments

%% Common setup
APT.setpathsmart;

tdir = '/groups/branson/home/kabram/temp/ma_expts';

%% Roian


%% Setup

dstr_lbl = '23022022';
%dstr = dstr_lbl;
dstr = '07122023';
name = 'roian';

lbl_file = '/groups/branson/bransonlab/roian/apt_testing/multianimal/four_points_220104_no_cropping.lbl';

gt_files = {%'/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/between_mouse_close_GT.lbl',...
  '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/between_mice_close_GT_added_touching_240322.lbl',...
  '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/between_mice_far_GT.lbl',...
  '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/within_movie_close_GT_corrected_211202_with_labels.lbl',...
  '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/within_movie_far_GT_corrected_211202_with_labels.lbl'};

temp_dir = fullfile(tdir,name);

%out_lbl = fullfile(temp_dir,sprintf('roian_all_gt_%s.lbl',dstr_lbl));
out_lbl = fullfile(temp_dir,sprintf('roian_all_gt_%s_close.lbl',dstr_lbl));

trn_names = {'2stageHT','2stageBBox','grone','openpose','cid','dekr'};
trn_idx = [5,6,1,2,3,4];
crops = {'crop','nocrop'};

trn_pack_dir = fullfile(temp_dir, sprintf('trn_packdir_%s',dstr));
if ~exist(trn_pack_dir,'dir')
  mkdir(trn_pack_dir);
end

gt_trn_pack_dir = fullfile(temp_dir, sprintf('gt_packdir_%s',dstr));
if ~exist(gt_trn_pack_dir,'dir')
  mkdir(gt_trn_pack_dir);
end

correct_ears = true;

%% Combine the GT and training labels into 1 file for Roian

%% Find frames that have only animal labeled
single_labeled = {};
for ndx = 1:numel(gt_files)
  curf = gt_files{ndx}; 
 
  delete(findall(0,'type','figure'))
  lobj = StartAPT('projfile',curf);
  
  for mndx = 1:numel(lobj.labelsGT)
    frs = lobj.labelsGT{mndx}.frm;
    for fndx = 1:numel(frs)
      if numel(find(frs==frs(fndx)))<2
        single_labeled{end+1} = {ndx,gt_files{ndx},mndx,lobj.movieFilesAllGT{mndx},frs(fndx)};
      end
    end
  end
  
end

ff = fopen('~/temp/roian_gt_single_label_list.txt','w');

for ndx = 1:numel(single_labeled)
  fprintf(ff,'%d %d %d: %s %s\n',single_labeled{ndx}{1},single_labeled{ndx}{3},...
    single_labeled{ndx}{5},single_labeled{ndx}{2},single_labeled{ndx}{4})
  
end

fclose(ff)

%% Export GT labels 

for ndx = 1:numel(gt_files)
  curf = gt_files{ndx}; 
 
  delete(findall(0,'type','figure'))
  lobj = StartAPT('projfile',curf);
  
  assert(lobj.gtIsGTMode)
  
  [a,b,c] = fileparts(curf);
  fname = fullfile(temp_dir,[b '_tbl.mat']);
  VARNAME = 'tblLbls';
  s = struct();
  s.(VARNAME) = lobj.labelGetMFTableLabeled('useMovNames',true); 
  if correct_ears
    fprintf('Correcting ears...\n')
    p = s.tblLbls.p;
    p4x = p(:,3);
    p3x = p(:,4);
    p(:,4) = p4x;
    p(:,3) = p3x;
    p4y = p(:,7);
    p3y = p(:,8);
    p(:,7) = p3y;
    p(:,8) = p4y;
    s.tblLbls.p = p;
  end
  save(fname,'-mat','-struct','s');
  fprintf('Saved table ''%s'' to file ''%s''.\n',VARNAME,fname);


end



%% Find all the unique GT movies

delete(findall(0,'type','figure'))

all_movs = {};
tot_labels = 0;
for ndx = 1:numel(gt_files)

  curf = gt_files{ndx};
  
  [a,b,c] = fileparts(curf);
  fname = fullfile(temp_dir,[b '_tbl.mat']);

  H = load(fname);

  all_movs = [all_movs; H.tblLbls.mov];
  tot_labels = tot_labels + size(H.tblLbls,1);
end

all_movs = unique(all_movs);

% Add all the unique movies

lObj = StartAPT('projfile',lbl_file);
lObj.gtSetGTMode(true);
lObj.movieAdd(all_movs,[],'gt',true);

% Add all the labels

tbl = [];
for ndx = 1:numel(gt_files)
  curf = gt_files{ndx};
  
  [a,b,c] = fileparts(curf);
  fname = fullfile(temp_dir,[b '_tbl.mat']);
  t = loadSingleVariableMatfile(fname);
  tbl = [tbl;t];
  
end
lObj.labelPosBulkImportTbl(tbl);

% check
tot = 0;
for ndx = 1:numel(lObj.labelsGT)
  tot = tot + size(lObj.labelsGT{ndx}.p,2);
end

assert(tot==2400)

%% save

lObj.projSaveRaw(out_lbl); % probably use lObj.projSave(out_lbl) ; MK 20261201

%% load from previously saved

lObj = StartAPT('projfile',out_lbl);


%% Ratcity

%% Setup

dstr = '01122026' ;
name = 'ratcity' ;
temp_dir = fullfile(tdir, name) ;
if ~exist(temp_dir, 'dir')
  mkdir(temp_dir) ;
end

lbl_file = '/groups/branson/bransonlab/mayank/data/ratcity/ratCity_round13_mjpegqv5_bounded_trained.lbl' ;
out_lbl = fullfile(temp_dir, sprintf('%s_ma_gt_%s.lbl', name, dstr)) ;

gt_table_files = {'/groups/branson/bransonlab/mayank/data/ratcity/gt_tolabel/gtlabels_cohort1vs2.mat', ...
                  '/groups/branson/bransonlab/mayank/data/ratcity/gt_tolabel/gtlabels_cohort5.mat', ...
                  '/groups/branson/bransonlab/mayank/data/ratcity/gt_tolabel/gtlabels_cohort7.mat', ...
                  '/groups/branson/bransonlab/mayank/data/ratcity/gt_tolabel/gtlabels_cohort3.mat'} ;

trn_names = {'2stageHT','2stageBBox','grone','openpose','cid','dekr'} ;
trn_idx = [5,6,1,2,3,4] ;
crops = {'crop','nocrop'} ;

trn_pack_dir = fullfile(temp_dir, sprintf('trn_packdir_%s', dstr)) ;
if ~exist(trn_pack_dir, 'dir')
  mkdir(trn_pack_dir) ;
end

gt_trn_pack_dir = fullfile(temp_dir, sprintf('gt_packdir_%s', dstr)) ;
if ~exist(gt_trn_pack_dir, 'dir')
  mkdir(gt_trn_pack_dir) ;
end

%% Combine the GT tables into one
% Do not trust the GT labels already in the project; they are replaced below.

tbl = [] ;
for ndx = 1 : numel(gt_table_files)
  t = loadSingleVariableMatfile(gt_table_files{ndx}) ;
  % cohort1vs2 has Windows-style paths (\\nrs\branson\...)
  t.mov = regexprep(strrep(t.mov, '\', '/'), '^//', '/') ;
  tbl = [tbl ; t] ;  %#ok<AGROW>
end
assert(height(tbl) == 200) ;

VARNAME = 'tblLbls' ;
s = struct() ;
s.(VARNAME) = tbl ;
fname = fullfile(temp_dir, 'ratcity_gt_tbl.mat') ;
save(fname, '-mat', '-struct', 's') ;
fprintf('Saved table ''%s'' to file ''%s''.\n', VARNAME, fname) ;

%% Replace the project's GT with the combined table
% Same as File > Import > Labels from Table in MAT File (All Movies)

delete(findall(0,'type','figure'))
lObj = StartAPT('projfile', lbl_file) ;
lObj.gtSetGTMode(true) ;
lObj.movieRmAll() ;  % in GT mode, this removes only the GT movies
lObj.movieAdd(unique(tbl.mov), [], 'gt', true) ;
lObj.labelPosBulkImportTbl(tbl) ;

% check
expectedFrameCount = height(unique(tbl(:, {'mov', 'frm'}))) ;
assert(numel(lObj.movieFilesAllGT) == 20) ;
assert(sum(cellfun(@(x) numel(unique(x.frm)), lObj.labelsGT)) == expectedFrameCount) ;

%% save

lObj.projSave(out_lbl) ;

%% load from previously saved

lObj = StartAPT('projfile', out_lbl) ;


%% Chimpact

%% Setup

dstr = '01122026' ;
name = 'chimpact' ;
temp_dir = fullfile(tdir, name) ;
if ~exist(temp_dir, 'dir')
  mkdir(temp_dir) ;
end

lbl_file = '/groups/branson/bransonlab/mayank/data/ChimpAct/chimpAct_noTestlabels_hrformer_fullsize.lbl' ;
out_lbl = fullfile(temp_dir, sprintf('%s_ma_gt_%s.lbl', name, dstr)) ;

coco_dir = '/groups/branson/bransonlab/mayank/data/ChimpAct' ;
coco_files = {fullfile(coco_dir, 'ChimpACT_val_coco.json'), ...
              fullfile(coco_dir, 'ChimpACT_test_coco.json')} ;
condition_names = {'val', 'test'} ;

trn_names = {'2stageHT','2stageBBox','grone','openpose','cid','dekr'} ;
trn_idx = [5,6,1,2,3,4] ;
crops = {'nocrop'} ;

trn_pack_dir = fullfile(temp_dir, sprintf('trn_packdir_%s', dstr)) ;
if ~exist(trn_pack_dir, 'dir')
  mkdir(trn_pack_dir) ;
end

gt_trn_pack_dir = fullfile(temp_dir, sprintf('gt_packdir_%s', dstr)) ;
if ~exist(gt_trn_pack_dir, 'dir')
  mkdir(gt_trn_pack_dir) ;
end

%% Import the val and test COCO labels as GT
% The project's training labels contain no val or test movies (checked), so
% val and test are held out.  Do not trust the GT labels already in the
% project; they are replaced below.

delete(findall(0,'type','figure'))
lObj = StartAPT('projfile', lbl_file) ;
lObj.gtSetGTMode(true) ;
lObj.movieRmAll() ;  % in GT mode, this removes only the GT movies
movies_per_split = cell(1, numel(coco_files)) ;
for ndx = 1 : numel(coco_files)
  cocos = TrnPack.hlpLoadJson(coco_files{ndx}) ;
  movies_per_split{ndx} = cocos.info.movies ;
  lObj.labelPosBulkImportCOCOJson(cocos) ;
end

% check: 17 val + 19 test movies, no overlap
assert(numel(lObj.movieFilesAllGT) == 36) ;

%% save

lObj.projSave(out_lbl) ;

%% Chimpact condition file (val vs test)
% Frame and movie indices are 1-based, as in the Roian condition file.  The
% python side converts back and forth (to_py/to_mat), so no offset is needed.

movs = lObj.movieFilesAllGT ;
mov_id = zeros(0, 1) ;
fr = zeros(0, 1) ;
cond = zeros(0, 1) ;
for imov = 1 : numel(movs)
  frames = unique(lObj.labelsGT{imov}.frm(:)) ;
  isVal = ismember(movs{imov}, movies_per_split{1}) ;
  isTest = ismember(movs{imov}, movies_per_split{2}) ;
  assert(isVal ~= isTest) ;
  mov_id = [mov_id ; imov * ones(numel(frames), 1)] ;  %#ok<AGROW>
  fr = [fr ; frames] ;  %#ok<AGROW>
  cond = [cond ; (1 + isTest) * ones(numel(frames), 1)] ;  %#ok<AGROW>
end

out_struct = struct() ;
out_struct.movs = movs ;
out_struct.mov_id = mov_id ;
out_struct.fr = fr ;
out_struct.condition_names = condition_names' ;
out_struct.condition = cond ;
out_struct.subcondition_names = {'normal'}' ;
out_struct.subcondition = ones(1, numel(fr)) ;

save(fullfile(temp_dir, 'chimpact_conditions.mat'), '-mat', '-struct', 'out_struct') ;

%% load from previously saved

lObj = StartAPT('projfile', out_lbl) ;


%% Alice

%%


%% Setup

dstr_lbl = '23022022';%'14022022';
%dstr = dstr_lbl;
dstr = '07122023';

name = 'alice';
temp_dir = fullfile(tdir,name);

lbl_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/20210921_fixed/multitarget_bubble_training_20210523_allGT_AR_params20210920_fix20210921_mult20220204.lbl';
out_lbl = fullfile(temp_dir,sprintf('%s_ma_gt_%s.lbl',name,dstr_lbl));


trn_names = {'2stageHT','2stageBBox','grone','openpose','cid','dekr'};
trn_idx = [5,6,1,2,3,4];

crops = {'crop','nocrop'};


trn_pack_dir = fullfile(temp_dir, sprintf('trn_packdir_%s',dstr));
if ~exist(trn_pack_dir,'dir')
  mkdir(trn_pack_dir);
end

gt_trn_pack_dir = fullfile(temp_dir, sprintf('gt_packdir_%s',dstr));
if ~exist(gt_trn_pack_dir,'dir')
  mkdir(gt_trn_pack_dir);
end

%% convert the trx based project into MA project

lobj = Labeler('projfile',lbl_file);

lobj.gtSetGTMode(false);
fname = fullfile(temp_dir,'alice_labels_tbl.mat');
VARNAME = 'tblLbls';
s = struct();
s.(VARNAME) = lobj.labelGetMFTableLabeled('useMovNames',true); 
save(fname,'-mat','-struct','s');
fprintf('Saved table ''%s'' to file ''%s''.\n',VARNAME,fname);

lobj.gtSetGTMode(true);
fname_gt = fullfile(temp_dir,'alice_gt_labels_tbl.mat');
VARNAME = 'tblLbls';
s = struct();
s.(VARNAME) = lobj.labelGetMFTableLabeled('useMovNames',true); 
save(fname_gt,'-mat','-struct','s');
fprintf('Saved table ''%s'' to file ''%s''.\n',VARNAME,fname_gt);

%%
delete(findall(0,'type','figure'))

fname = fullfile(temp_dir,'alice_labels_tbl.mat');
H = load(fname);
all_movs = unique(H.tblLbls.mov);
tot_labels = size(H.tblLbls,1);

fprintf('Number of training movies %d, Number of training labels: %d\n',numel(all_movs),tot_labels);

fname = fullfile(temp_dir,'alice_gt_labels_tbl.mat');
H = load(fname);
all_movs_gt = unique(H.tblLbls.mov);
tot_labels_gt = size(H.tblLbls,1);
fprintf('Number of GT movies %d, Number of GT labels: %d\n',numel(all_movs_gt),tot_labels_gt);


%% Add all the unique movies

delete(findall(0,'type','figure'))

cfg = ReadYaml(Labeler.DEFAULT_CFG_FILENAME);
cfg.NumViews = 1;
cfg.NumLabelPoints = 17;
cfg.Trx.HasTrx = false;
cfg.MultiAnimal = 1;
cfg.ViewNames = {};
cfg.LabelPointNames = {};
cfg.Track.Enable = true;
cfg.ProjectName = 'alice_ma';
cfg.LabelMode = LabelMode.MULTIANIMAL;
FIELDS2DOUBLIFY = {'Gamma' 'FigurePos' 'AxisLim' 'InvertMovie' 'AxFontSize' 'ShowAxTicks' 'ShowGrid'};
cfg.View = repmat(cfg.View,cfg.NumViews,1); 
for i=1:numel(cfg.View)
  cfg.View(i) = ProjectSetup('structLeavesStr2Double',cfg.View(i),FIELDS2DOUBLIFY);
end

lObj = StartAPT; %Labeler
lObj.initFromConfig(cfg);
lObj.projNew(cfg.ProjectName);
lObj.notify('projLoaded');


fname = fullfile(temp_dir,'alice_labels_tbl.mat');
tbl = loadSingleVariableMatfile(fname);
ufrs = unique(tbl.frm);
for ndx = 1:numel(ufrs)
  curl = find(tbl.frm==ufrs(ndx));
  ntgt = numel(curl);
  tbl.iTgt(curl) = 1:ntgt;
end
  
all_movs = unique(tbl.mov);
%lObj.gtSetGTMode(false);

lObj.movieAdd(all_movs,[]);
lObj.movieSet(1,'isFirstMovie',true);
lfr = find(strcmp(tbl.mov,all_movs{1}));
lObj.labelPosBulkImportTbl(tbl);
lObj.setFrame(tbl.frm(lfr(1)));
lObj.setPrevAxesMode(PrevAxesMode.FROZEN);

% Add gt labels
fname = fullfile(temp_dir,'alice_gt_labels_tbl.mat');
tbl = loadSingleVariableMatfile(fname);
ufrs = unique(tbl.frm);
for ndx = 1:numel(ufrs)
  curl = find(tbl.frm==ufrs(ndx));
  ntgt = numel(curl);
  tbl.iTgt(curl) = 1:ntgt;
end
all_movs = unique(tbl.mov);
lObj.gtSetGTMode(true);

lObj.movieAdd(all_movs,[],'gt',true);
lObj.labelPosBulkImportTbl(tbl);

lObj.gtSetGTMode(false);

% Set all the other params from trx lbl file -- skeleton etc
L = loadLbl(lbl_file);
keys = {'skelHead', 'skelTail','skeletonEdges','showSkeleton',...
  'flipLandmarkMatches','skelNames'};
for kndx = 1:numel(keys)
  lObj.(keys{kndx}) = L.(keys{kndx});
end

lObj.trackParams.ROOT.DeepTrack.DataAugmentation  = L.trackParams.ROOT.DeepTrack.DataAugmentation;
lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.DataAugmentation.horz_flip = true;
lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.DataAugmentation.vert_flip = false;
%% save

lObj.projSaveRaw(out_lbl);

%% load from previously saved -- common for all
delete(findall(0,'type','figure'))
lObj = StartAPT('projfile',out_lbl);

%% Create trn packs - Common for all

% for alice, it is necessary to train a bottom up grone tracker for this to
% work. The project is saved at /groups/branson/home/kabram/temp/ma_expts/alice/alice_ma_gt_23022022_trained.lbl

% this  doesn't work anymore 3 oct 2023
% lObj.gtSetGTMode(true);
% [~,~,~,ntgtstot_gt] = TrnPack.genWriteTrnPack(lObj,gt_trn_pack_dir,...
%   'strippedlblname','gt_stripped.lbl','view',nan);
% assert(ntgtstot_gt==2400);

% below is from TrnPack.genWriteTrnPack
lObj.gtSetGTMode(true);

tdata2 = lObj.tracker;  
netmode2 = tdata2.trnNetMode;
% For top-down nets, whether trnNetMode from .trackerData{2} or 
% .trackerData{1} is used should be irrelevant to isObjDet.
isObjDet = netmode2.isObjDet;
% Again, getting sPrmBBox and sPrmLossMask from trackerData{2} should
% be fine for top-down nets. trackerData{1} should match for these
% params.
sPrmMA = tdata2.sPrmAll.ROOT.MultiAnimal;
sPrmBBox = sPrmMA.LossMask; %sPrmMA.Detect.BBox; 
sPrmLossMask = sPrmMA.LossMask;
tp = TrnPack.aggregateLabelsAddRoi(lObj,isObjDet,sPrmBBox,sPrmLossMask);
nmov = numel(tp);

for imov=1:nmov
  tp(imov).split = ones(size(tp(imov).frm),Labels.CLS_SPLIT);
end

movinfo = lObj.movieInfoAllGT;
isma = lObj.maIsMA;
locg = TrnPack.genLocs(tp,movinfo);
writeimsidx = 1:numel(locg);
TrnPack.writeims(locg(writeimsidx),gt_trn_pack_dir);

s = struct();
s.movies = lObj.movieFilesAllGT;
s.splitnames = {'trn'};
s.locdata = locg;
TrnPack.hlpSaveJson(s,fullfile(gt_trn_pack_dir,'loc.json'));


lObj.gtSetGTMode(false);

% This is common trnpack. Only images will be used from this trnpack. The
% configuration json and annotation json are created separately for each
% alg and condition because annotations differ (ROI specifically) between
% Bbox based methods and others.

dmc = tdata2.trnLastDMC;
[aa,bb] = fileparts(trn_pack_dir);
dmc.rootDir = aa ;
dmc.projID = bb;

[~,~,~,ntgtstot] = TrnPack.genWriteTrnPack(lObj,dmc,...
  'strippedlblname','trn_stripped.lbl','view',nan);

% Generate train json files for each type of algo because the roi is
% different for each. ROI for bbox is tighter while ROI for others is
% looser. Also different for crop type because trange computed by 
% auto-parameters stuff  differs when using cropping or not for the first
% stage.

% DLNetTypes for each algorithm, in the same order as trn_names.  Two-stage
% trackers list the detection stage first.
net_types = {[DLNetType.multi_mdn_joint_torch, DLNetType.mdn_joint_fpn], ...  % 2stageHT: magrone head-tail, then grone
             [DLNetType.detect_mmdetect, DLNetType.mdn_joint_fpn], ...        % 2stageBBox: DeTR, then grone
             DLNetType.multi_mdn_joint_torch, ...                              % grone (bottom-up)
             DLNetType.multi_openpose, ...                                     % openpose
             DLNetType.multi_cid, ...                                          % cid
             DLNetType.multi_dekr} ;                                           % dekr
assert(numel(net_types) == numel(trn_names)) ;

% Training parameters to set for all algorithms: {path, value}
common_params = { ...
  'ROOT.MultiAnimalDetect.DeepTrack.GradientDescent.dl_steps', 100000 ; ...
  'ROOT.DeepTrack.GradientDescent.dl_steps', 100000 ; ...
  'ROOT.DeepTrack.ImageProcessing.scale', 1 ; ...
  'ROOT.DeepTrack.GradientDescent.batch_size', 8 ; ...
  'ROOT.MultiAnimalDetect.DeepTrack.GradientDescent.batch_size', 8 ; ...
  'ROOT.MultiAnimalDetect.DeepTrack.ImageProcessing.scale', 1 ; ...
  'ROOT.DeepTrackShared.DataAugmentation.vert_flip', false ; ...
  'ROOT.DeepTrackShared.DataAugmentation.horz_flip', true ; ...
  'ROOT.MultiAnimalDetect.DeepTrack.DataAugmentation.horz_flip', true ; ...
  'ROOT.MultiAnimalDetect.DeepTrack.DataAugmentation.vert_flip', false} ;

for ndx = 1:numel(trn_names)
  for cndx = 1:numel(crops)
    curc = crops{cndx};
    lObj.trackMakeNewTrackerGivenNetTypes(net_types{ndx}) ;

    % Set the common params, the crop param, and head-tail alignment.
    % AlignUsingTrxTheta must be set *before* compute_auto_params() runs, because
    % that function reads the current value to decide how to compute the rotation
    % range (rrange).  The params are shared across trackers, so otherwise the
    % value left over from the previous algorithm would be used.
    sPrm = lObj.trackGetTrainingParams() ;
    params_to_set = [common_params ; ...
                     {'ROOT.MultiAnimal.multi_crop_ims', strcmp(curc, 'crop') ; ...
                      char(APTParameters.alignTrxThetaPath), strcmp(trn_names{ndx}, '2stageHT')}] ;
    for pndx = 1:size(params_to_set, 1)
      paramPath = params_to_set{pndx, 1} ;
      if APTParameters.hasParam(sPrm, paramPath)
        sPrm = APTParameters.setParam(sPrm, paramPath, params_to_set{pndx, 2}) ;
      else
        warning('Parameter %s not found; not setting it.', paramPath) ;
      end
    end
    lObj.trackSetTrainingParams(sPrm) ;

    % Set the automatically-computed params.  These depend on the tracker and
    % on the crop setting, so they are computed after both are set.
    autoparams = apt.compute_auto_params(lObj) ;
    sPrm = lObj.trackGetTrainingParams() ;
    autoKeys = autoparams.keys() ;
    for kndx = 1:numel(autoKeys)
      sPrm = APTParameters.setParam(sPrm, autoKeys{kndx}, autoparams(autoKeys{kndx})) ;
    end
    lObj.trackSetTrainingParams(sPrm) ;

    if ~exist(fullfile(trn_pack_dir,trn_names{ndx}),'dir')
      mkdir(fullfile(trn_pack_dir,trn_names{ndx}))
    end
    lblfilename = sprintf('conf_%s',curc);

    dmc.rootDir = trn_pack_dir ;
    dmc.projID = trn_names{ndx};
    dmc.trainConfigNameOverride = {lblfilename};

    TrnPack.genWriteTrnPack(lObj,dmc,...
  'strippedlblname',lblfilename,'view',nan,'writeims',false);
    sys_cmd = sprintf('ln -s %s %s',fullfile(trn_pack_dir,'im'), ...
      fullfile(trn_pack_dir,trn_names{ndx},'im'));
    system(sys_cmd);
  end
end


%% alice condition data

%% Find all touching labels.. 

% load the data
J = load('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/GT_20210614/conditionnamesforALLGT.mat');

%% find the frames that both touching and not touching examples
cc = strcmp(J.GTmetadatatable.condition,'touching');
mm = J.GTmetadatatable.mov;
[~,mid] = ismember(mm,unique(mm,'first'));
fr = J.GTmetadatatable.frm;
uid = 1000000*mid + double(fr);

cid = unique(uid(cc));
ncid = uid(~cc);
ax = ismember(ncid,cid);
nnz(ax) 
% These many examples are not touching but share the same frame and movie as touching example
% there are no such examples

%% 
umov = unique(J.GTmetadatatable.mov,'first');
[~,mid] = ismember(J.GTmetadatatable.mov,umov);
ucond = unique(J.GTmetadatatable.condition);
[~,cc] = ismember(J.GTmetadatatable.condition,ucond);

ucond_sub = unique(J.GTmetadatatable.subcondition);
[~,cc_sub] = ismember(J.GTmetadatatable.subcondition,ucond);

out_struct = struct;
out_struct.movs = umov;
out_struct.mov_id = mid;
out_struct.fr = J.GTmetadatatable.frm;
out_struct.condition_names = ucond;
out_struct.condition = cc;
out_struct.subcondition_names = ucond_sub;
out_struct.subcondition = cc_sub;

save('/groups/branson/home/kabram/temp/alice_conditions.mat','-struct','out_struct');



%% roian condition data

%% Find all new touching labels.. 
gt_old = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/between_mice_close_GT.lbl';
gt_new = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/between_mice_close_GT_added_touching_340322.lbl';

J1 = loadLbl(gt_old);
J2 = loadLbl(gt_new);
J = loadLbl(out_lbl);


assert(isequal(J2.movieFilesAllGT,J1.movieFilesAllGT))

%%
movs = J2.movieFilesAllGT;
mov_id = [];
fr = zeros(0,1);
cond = zeros(0,1);
for ndx = 1:numel(J1.movieFilesAllGT)
  f1_lbl = SparseLabelArray.full(J1.labeledposGT{ndx});
  f1_lbl_frm = find(~isnan(f1_lbl(1,1,:,1)));
  f2_lbl_frm = unique(J2.labelsGT{ndx}.frm);
  new_frm = setdiff(f2_lbl_frm,f1_lbl_frm);
  f2_idx = ismember(f2_lbl_frm,new_frm);

  cur_id = find(strcmp(J.movieFilesAllGT,J2.movieFilesAllGT{ndx}));
  n_fr = numel(f2_lbl_frm);
  mov_id(end+1:end+n_fr) = cur_id;
  fr(end+1:end+n_fr,1) = f2_lbl_frm;
  new_cc = ones(n_fr,1);
  new_cc(f2_idx) = 2;
  cond(end+1:end+n_fr) = new_cc;
end

out_struct = struct;
out_struct.movs = movs;
out_struct.mov_id = mov_id';
out_struct.fr = fr;
out_struct.condition_names = {'normal','close'}';
out_struct.condition = cond;
out_struct.subcondition_names = {'normal'};
out_struct.subcondition = ones(1,numel(fr));

save('/groups/branson/home/kabram/temp/ma_expts/roian/roian_conditions.mat','-struct','out_struct');
