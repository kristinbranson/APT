
lbl_dir = '/groups/branson/bransonlab/datasets/Rat7M/';
lbl_files = {
'Rat7M_Camera1_cluster_20230526.lbl',
'Rat7M_Camera2_cluster_20230526.lbl',
'Rat7M_Camera3_cluster_20230526.lbl',
'Rat7M_Camera4_cluster_20230526.lbl',
'Rat7M_Camera5_cluster_20230526.lbl',
'Rat7M_Camera6_cluster_20230526.lbl'
};
nl = {};
for lndx = 1:numel(lbl_files)
  lnew = fullfile(lbl_dir,lbl_files{lndx});
  nl{end+1} = lnew;
end
lbl_files = nl;


%%
for lndx = 5:numel(lbl_files)
  lObj = StartAPT('projfile',lbl_files{lndx});
  trn_pack_dir = sprintf('/groups/branson/bransonlab/mayank/apt_cache_2/Rat7M/view_%d',lndx);
  
  lObj.trackSetCurrentTracker(1);
  lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.GradientDescent.dl_steps = 100000;
  lObj.trackParams.ROOT.DeepTrack.GradientDescent.dl_steps = 100000;
  lObj.trackParams.ROOT.DeepTrack.ImageProcessing.scale = 1;
  lObj.trackParams.ROOT.DeepTrack.GradientDescent.batch_size = 8;
  lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.GradientDescent.batch_size = 8;
  lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.ImageProcessing.scale = 1;
  lObj.trackParams.ROOT.DeepTrack.DataAugmentation.vert_flip = false;
  lObj.trackParams.ROOT.DeepTrack.DataAugmentation.horz_flip = false;
  lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.DataAugmentation.horz_flip = false;
  lObj.trackParams.ROOT.MultiAnimal.Detect.DeepTrack.DataAugmentation.vert_flip = false;
  
  
  lObj.trackSetAutoParams('silent',true);
  
  dmc = struct();
  dmc.trainConfigLnx = fullfile(trn_pack_dir,'conf.json');
  dmc.dirProjLnx = trn_pack_dir;
  dmc.trainLocLnx = fullfile(trn_pack_dir,'loc.json');
  
  [~,~,~,ntgtstot] = TrnPack.genWriteTrnPack(lObj,dmc);
end

