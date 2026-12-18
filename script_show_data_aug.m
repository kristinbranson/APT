in_file = '/groups/branson/bransonlab/mayank/apt_cache_2/unmarked_mice_inc/confidence/unmarkedMice/multi_mdn_joint_torch/view_0/round_4/train_samples.mat';
nr = 5; nc = 5;
dam = DataAugMontage();
X = load(in_file);
dam.init(X)
npts = size(X.locs,3);
colors = jet(npts);
margs = {'nr',nr,'nc',nc,'maskalpha',0.3,'framelblscolor',[1 1 0],'colors',colors};
dam.show(margs)
