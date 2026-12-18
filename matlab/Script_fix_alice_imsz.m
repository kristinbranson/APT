X = load('/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_training_20210523_allGT_AR_mdnGTres_stripped20210629.lbl','-mat');

for ndx = 1:numel(X.preProcData_I)
  X.preProcData_I{ndx} = X.preProcData_I{ndx}(1:180,1:180);
end

save('/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_training_20210523_allGT_AR_mdnGTres_stripped20210629_fiximsz.lbl','-struct','X','-v7.3');


X = load('/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_training_20210523_allGT_AR_mdnGTres_stripped20210629_gt.lbl','-mat');

for ndx = 1:numel(X.preProcData_I)
  X.preProcData_I{ndx} = X.preProcData_I{ndx}(1:180,1:180);
end

save('/groups/branson/bransonlab/apt/experiments/data/multitarget_bubble_training_20210523_allGT_AR_mdnGTres_stripped20210629_fiximsz_gt.lbl','-struct','X','-v7.3');

