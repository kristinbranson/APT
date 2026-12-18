function test_get_network_size()
% Test that get_network_size() returns the measured GPU memory when asked about
% a batch size and image size at which it was measured, and that it respects the
% backbone.

data = load(fullfile(APT.Root, 'deepnet', 'data', 'network_size.mat')) ;
measured = double(data.mem_use.mdn_joint_fpn) ;
batchSize = double(data.batch_size(2)) ;
sideLength = double(data.im_sz) / data.scales(1) ;
imsz = [sideLength ; sideLength] ;

profiledFileName = fullfile(APT.Root, 'deepnet', 'data', 'network_memory.csv') ;
if ~exist(profiledFileName, 'file')
  expected = measured(1, 2, 1) / 1024 / 1024 ;
  actual = get_network_size('mdn_joint_fpn', imsz, batchSize) ;
  assert(abs(actual - expected) < 1e-6 * expected, ...
         'Expected %.1f MB, got %.1f MB', expected, actual) ;
  % No measurements exist for other backbones
  assert(get_network_size('mdn_joint_fpn', imsz, batchSize, 'hrnet') == -1) ;
else
  profiled = readtable(profiledFileName, 'Delimiter', ',', 'TextType', 'char', 'Format', '%s%s%f%f%f') ;
  profiled = profiled(~isnan(profiled.peak_bytes), :) ;
  for i = 1:height(profiled)
    sideLength = profiled.image_size(i) ;
    actual = get_network_size(profiled.network{i}, [sideLength ; sideLength], profiled.batch_size(i), profiled.backbone{i}) ;
    expected = profiled.peak_bytes(i) / 1024 / 1024 ;
    assert(abs(actual - expected) < 1e-6 * expected, ...
           'Expected %.1f MB, got %.1f MB', expected, actual) ;
  end
end

% The output is image-size-count x batch-size-count
actual = get_network_size('mdn_joint_fpn', [80 160 320 ; 80 160 320], [2 4]) ;
assert(isequal(size(actual), [3 2])) ;

% Backbone comes from the parameters of the right stage
sPrm = struct() ;
sPrm.ROOT.DeepTrack.GRONe.mdn_backbone = 'hrnet' ;
sPrm.ROOT.MultiAnimalDetect.DeepTrack.MultiAnimalGRONe.mdn_backbone = 'vit' ;
assert(strcmp(get_network_backbone(sPrm, 'mdn_joint_fpn'), 'hrnet')) ;
assert(strcmp(get_network_backbone(sPrm, 'multi_mdn_joint_torch', 'detect'), 'vit')) ;
assert(strcmp(get_network_backbone(sPrm, 'multi_mdn_joint_torch', 'pose'), 'resnet50')) ;
assert(strcmp(get_network_backbone(sPrm, 'multi_dekr'), 'hrnet')) ;
assert(isempty(get_network_backbone(sPrm, 'vitpose'))) ;

end  % function
