% A = loadLbl('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/multitarget_bubble_20200811.lbl');
A = loadLbl('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/multitarget_bubble_courtship_20200811_20210203.lbl');
A = loadLbl('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/multitarget_bubble_courtship_20200811_20210122_updatedtracking_20210304.lbl');
tr = 5;

missing = {};
for ndx = 1:numel(A.labeledpos)
  lpos = SparseLabelArray.full(A.labeledpos{ndx});
  fr = find(any(any(~isnan(squeeze(lpos(:,1,:,:))),3),1));  
  mdir = strrep(A.movieFilesAll{ndx},'$dataroot',A.projMacros.dataroot);
  mdir = fileparts(mdir);
  trx = load(fullfile(mdir,'registered_trx.mat'));
  trx = trx.trx;
  p_id = load(fullfile(mdir,'perframe','closestfly_ell2ell.mat'));
  d_id = load(fullfile(mdir,'perframe','dell2ell.mat'));  
  for f = fr(:)'
    tid = find(any(~isnan(lpos(:,1,f,:)),1));
    for curt = tid(:)'
      trx_fr = f + trx(curt).off;
      if d_id.data{curt}(trx_fr)<tr
        closest_fly = p_id.data{curt}(trx_fr);
        if any(tid==closest_fly)
          continue
        end
        missing{end+1} = [ndx,f,closest_fly];
      end
    end
  end
end