
lbl_files = {'/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam0_20200318.lbl',
'/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam1_20209327.lbl',
'/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam2_20200330.lbl'};

compressed_lbl_file = {'/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam0_20200318_compress20200327.lbl',
  '/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam1_20209327_compress20200330.lbl',
  '/groups/branson/bransonlab/apt/experiments/data/wheel_rig_tracker_DEEP_cam2_20200330_compress20200330.lbl'};

info_files = {'/groups/branson/bransonlab/apt/experiments/data/SourceInfo_wheel_rig_tracker_DEEP_cam0_20200318.mat',
  '/groups/branson/bransonlab/apt/experiments/data/SourceInfo_wheel_rig_tracker_DEEP_cam1_20209327.mat',
  '/groups/branson/bransonlab/apt/experiments/data/SourceInfo_wheel_rig_tracker_DEEP_cam2_20200330.mat'};
old_splits = load('/groups/branson/home/bransonk/tracking/code/APT/BSTrainCVInfo20190416.mat');

n_splits = 3;
cache_dir = '~/nrs/apt_cache_2';
data_dir = '/groups/branson/bransonlab/apt/experiments/data';
%% create the cv mat file

counts = {};
new_info = old_splits;

for view = 1:3
  L = loadLbl(lbl_files{view});
  I = load(info_files{view});
  N = loadLbl(compressed_lbl_file{view});
  cvi = [];
  cc = []; cv_count = zeros(1,n_splits); 
  splits = old_splits.cvidx{view};
  cvinfo = struct;
  if view == 1
    splits(42) = 2; % add the labels from 1 new movie to split 2.
  end
  for ndx = 1:size(L.movieFilesAll,1)
    aa = SparseLabelArray.full(L.labeledpos{ndx,1});
    ix = find(all(all(~isnan(aa),2),1));
    cc(ndx) = numel(ix);
    sndx = splits(ndx);
    for lndx = 1:numel(ix)
      new_frame = find((I.sourceTblMF.mov==ndx) & I.sourceTblMF.frm==ix(lndx));
      cvi(new_frame) = sndx;
      cv_count(sndx) = cv_count(sndx) + 1;
    end
  end
  
  cvinfo.cvi = cvi;
  cvinfo.movieidx = ones(1,numel(cvi));
  cvinfo.frame = 1:numel(cvi);
  cvinfo.movies = N.movieFilesAll;
  cv_count
  
  dstr = datestr(now,'YYYYmmdd');
  out_file = fullfile(out_dir, sprintf('brit_%d_cv_info_%s.mat',view,dstr));
  save(out_file,'-struct','cvinfo','-v7.3');
  
end


%% creates the json file
assert(false,'dont use')
counts = {};
new_info = old_splits;

for view = 1:3
  L = loadLbl(lbl_files{view});
  I = load(info_files{view});
  all_train = {};
  vals = cell(1,3); 
  trains = cell(1,3);
  odir = fullfile(cache_dir,L.projname);
  if ~exist(odir,'dir')
    mkdir(odir);
  end
  cc = []; cv_count = zeros(1,n_splits); 
  splits = old_splits.cvidx{view};
  if view == 1
    splits(42) = 2; % add the labels from 1 new movie to split 2.
  end
  for ndx = 1:size(L.movieFilesAll,1)
    aa = SparseLabelArray.full(L.labeledpos{ndx,1});
    ix = find(all(all(~isnan(aa),2),1));
    cc(ndx) = numel(ix);
    sndx = splits(ndx);
    for lndx = 1:numel(ix)
      new_frame = find((I.sourceTblMF.mov==ndx) & I.sourceTblMF.frm==ix(lndx));
      cur = [0,new_frame-1,0];
      all_train{end+1} = cur;
      for qndx = 1:n_splits
        if qndx == sndx
          vals{qndx}{end+1} = cur;
        else
          trains{qndx}{end+1} = cur;
        end
      end            
      cv_count(sndx) = cv_count(sndx)+1;
    end
    
  end
  cv_count
  for qndx = 1:n_splits
    cur_split = {trains{qndx},vals{qndx}};
    aa = jsonencode(cur_split);
    ofile = fullfile(odir,sprintf('cv_split_%d.json',qndx-1));
    f = fopen(ofile,'w');
    fprintf(f,aa);
    fclose(f);
  end
end

