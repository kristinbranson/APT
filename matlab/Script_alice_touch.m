%% alice touch labels find timestamp

A = load('/groups/branson/home/kabram/APT_projects/alice_touch_stripped.lbl','-mat');

max_ts = zeros(1,numel(A.preProcData_I));
min_ts = zeros(1,numel(A.preProcData_I));
for ndx = 1:numel(A.labeledposTS)
  cur_ts = SparseLabelArray.full(A.labeledposTS{ndx});
  cur_idx = find(A.preProcData_MD_mov == ndx);
  cur_fr = A.preProcData_MD_frm(cur_idx);
  cur_t = A.preProcData_MD_iTgt(cur_idx);
  for idx = 1:numel(cur_idx)
    max_ts(cur_idx(idx)) = max(cur_ts(:,cur_fr(idx),cur_t(idx)));
    min_ts(cur_idx(idx)) = min(cur_ts(:,cur_fr(idx),cur_t(idx)));  
  end
end

nan_ts = datenum(2019,07,01);
ss = struct;
ss.touch = max_ts>nan_ts;
ss.tgt = A.preProcData_MD_iTgt-1;
ss.fr = A.preProcData_MD_frm-1;
ss.mov = A.preProcData_MD_mov-1;
save('~/temp/alice_touch_info.mat','-struct','ss','-v7.3')
