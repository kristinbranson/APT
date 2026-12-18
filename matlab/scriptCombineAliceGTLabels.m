lbl_files = {
 '/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinFly_MovingNotClose_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinGenotype_MovingNotClose_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinAssay_MovingNotClose_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinFly_NotMovingNotClose_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinGenotype_NotMovingNotClose_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinAssay_NotMovingNotClose_NotTracking_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinFly_Close_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinGenotype_Close_OptParams20181010_fe20181126.lbl',
'/groups/branson/home/robiea/Projects_data/Labeler_APT/Austin_labelerprojects_expandedbehaviors/GT/multitarget_bubble_expandedbehavior_20180425_GT_WithinAssay_Close_OptParams20181010_fe20181126.lbl'};

out_lbl = '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_allGT.lbl';
out_info = '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_allGTinfo.mat';
tf_info =  '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_tfinfo.mat';
cond_info = '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_condinfo.mat';
%%
all_lbl = load(lbl_files{1},'-mat');

for ndx = 2:numel(lbl_files)
  cur = load(lbl_files{ndx},'-mat');
  for mndx = 1:size(cur.movieFilesAllGT,1)
    curm = cur.movieFilesAllGT{mndx,1};
    ff = find(strcmp(all_lbl.movieFilesAllGT,curm));
    
    fnames = fieldnames(all_lbl);
    for fndx = 1:numel(fnames)
      curf = fnames{fndx};
      if ~endsWith(fnames{fndx},'GT')
        continue;
      end      
      if isempty(all_lbl.(fnames{fndx})),continue;end

      if isempty(ff)          
          all_lbl.(fnames{fndx}){end+1,1} = cur.(fnames{fndx}){mndx,1};                
      else
          if ~strcmp(curf,'movieInfoAllGT') && isstruct(all_lbl.(curf){1})
            a = all_lbl.(curf){ff}.idx;
            b = all_lbl.(curf){ff}.val;
            c = cur.(curf){mndx}.idx;
            d = cur.(curf){mndx}.val;
            a = [a;c]; b = [b;d];
            all_lbl.(curf){ff}.idx = a;
            if ~strcmp(curf,'labeledpostagGT')
              all_lbl.(curf){ff}.val = b;            
            end
          end
        
      end    
      
    end
  end
  fprintf('.')
end
fprintf('\n');

all_lbl.gtIsGTMode = false;
save(out_lbl,'-struct','all_lbl');


%% save the conditions info
blbl = load(out_lbl,'-mat');
info = {};
for ndx = 1:numel(lbl_files)
  curinfo = zeros(3,0);
  all_lbl = load(lbl_files{ndx},'-mat');
  for mndx = 1:size(all_lbl.movieFilesAllGT,1)
    curm = all_lbl.movieFilesAllGT{mndx,1};
    ff = find(strcmp(blbl.movieFilesAllGT,curm));
    assert(~isempty(ff));
    rr = SparseLabelArray.full(all_lbl.labeledposGT{mndx});
    for tndx = 1:size(rr,4)
      lfr = find(~isnan(rr(1,1,:,tndx)));
      for fndx = 1:numel(lfr)
        curinfo(:,end+1) = [ff,lfr(fndx),tndx];
      end
      
    end
    
  end
  info{ndx} = curinfo;  
end

save(out_info,'info');


%% reconcile the conditions info with tf records ndx.

A = load(out_info);
B = load(tf_info);
 
not_found = [];
cond = nan(size(B.tfids,1),1);
for ndx = 1:size(B.tfids,1)
  found = false;
  for andx = 1:size(A.info,2)
    zz = double(B.tfids(ndx,:))' - A.info{andx};
    if any( all(zz==0, 1))
      cond(ndx) = andx;
      found = true;
      continue;
    end
  end
  if ~found
    fprintf('not found for %d\n',ndx)
    not_found(end+1) = ndx;
  end
  
end

label_cond = ceil(cond/3);
data_cond = modrange(cond,1,4);
save(cond_info,'data_cond','label_cond');


%%

A = load(cond_info);
B = load(tf_info);

tr = 20;

[flyid,~,flyndx] = unique(B.tfids(:,[1,3]),'rows');
counts = hist(flyndx,unique(flyndx));
selids = find(counts>tr);

cond_tot = [];
for sndx = 1:numel(selids)
  cond_tot(end+1,:) = hist(A.label_cond(flyndx==selids(sndx)),(1:3));
end


% sel_fly = [1,4] and [3,9] with 26 labels each




%% Single animal vs multile animal.

A = load('/nrs/branson/mayank/apt_cache/alice_view0_single_vs_multiple.mat');
A.single_vs_many_fly1{1}



%% all the labels of one condition

p = zeros(17,2,0);
for ndx = 1:9
  H = load(lbl_files{ndx},'-mat');
  for mndx = 1:numel(H.labeledposGT)
    ll = SparseLabelArray.full(H.labeledposGT{mndx});
    xx = reshape(ll,17,2,[]);
    pfr = ~all(isnan(xx(:,1,:)),1);
    jj = xx(:,:,pfr);
    p = cat(3,p,jj);
  end

end

save('~/temp/alice_all.mat','p')

