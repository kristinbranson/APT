function nsz = get_network_size(netType, imsz, batchSize, backbone)
% Estimate the GPU memory required for training.
%  netType is the network type, e.g. 'mdn_joint_fpn', 'deeplabcut'.
%  imsz is the network input size in pixels, 2 x sizeCount, e.g. [1024 ; 1024].
%  batchSize is the batch size, or a vector of them.
%  backbone is the backbone of the network, e.g. 'hrnet', for the networks
%  that have a choice of backbone (see get_network_backbone()).  Optional,
%  defaults to the default backbone of netType.
% Returns the memory size in MB, sizeCount x numel(batchSize), or -1 if there
% is no data for the network.  The measurements are made by
% deepnet/profile_network_size_kb.py.

netType = char(netType) ;
defaultBackbone = get_network_backbone([], netType) ;
if ~exist('backbone', 'var') || isempty(backbone)
  backbone = defaultBackbone ;
end

pixelCount = imsz(1,:) .* imsz(2,:) ;

[measuredBatchSize, measuredPixelCount, measuredByteCount] = loadProfiledMemory(netType, backbone) ;
if isempty(measuredByteCount) && strcmp(backbone, defaultBackbone)
  % Older measurements, which were only made with the default backbones
  [measuredBatchSize, measuredPixelCount, measuredByteCount] = loadLegacyMemory(netType) ;
end

if isempty(measuredByteCount)
  warningNoTrace('No data on GPU memory requirements for network type %s %s\n', netType, backbone) ;
  nsz = -1 ;
  return
end

% Add zero memory at zero batch size and at zero image size, to keep the
% extrapolation from going negative
batchSizes = unique(measuredBatchSize) ;
pixelCounts = unique(measuredPixelCount) ;
zeroBatchSize = [0 ; zeros(size(pixelCounts)) ; batchSizes] ;
zeroPixelCount = [0 ; pixelCounts ; zeros(size(batchSizes))] ;
interpolant = ...
  scatteredInterpolant([zeroBatchSize ; measuredBatchSize], ...
                       [zeroPixelCount ; measuredPixelCount], ...
                       [zeros(size(zeroBatchSize)) ; measuredByteCount], ...
                       'linear', 'linear') ;
[pixelCountGrid, batchSizeGrid] = ndgrid(pixelCount, batchSize) ;
byteCount = interpolant(batchSizeGrid(:), pixelCountGrid(:)) ;
nsz = reshape(byteCount, size(pixelCountGrid)) / 1024 / 1024 ;

end  % function


function [batchSize, pixelCount, byteCount] = loadProfiledMemory(netType, backbone)
% Load the measurements of netType with backbone from network_memory.csv.
% All outputs are empty if there are none.
batchSize = [] ;
pixelCount = [] ;
byteCount = [] ;
fileName = fullfile(APT.Root, 'deepnet', 'data', 'network_memory.csv') ;
if ~exist(fileName, 'file')
  return
end
data = readtable(fileName, 'Delimiter', ',', 'TextType', 'char', 'Format', '%s%s%f%f%f') ;
isMatch = strcmp(data.network, netType) & strcmp(data.backbone, backbone) & ~isnan(data.peak_bytes) ;
batchSize = data.batch_size(isMatch) ;
pixelCount = data.image_size(isMatch) .^ 2 ;
byteCount = data.peak_bytes(isMatch) ;
end  % function


function [batchSize, pixelCount, byteCount] = loadLegacyMemory(netType)
% Load the measurements of netType from the network_size*.mat files.  All
% outputs are empty if there are none.
batchSize = [] ;
pixelCount = [] ;
byteCount = [] ;
leafNames = {'network_size.mat', 'network_size_ma.mat'} ;
for i = 1:numel(leafNames)
  data = load(fullfile(APT.Root, 'deepnet', 'data', leafNames{i})) ;
  if ~isfield(data.mem_use, netType)
    continue
  end
  measured = data.mem_use.(netType) ;  % scale x batch size x {byte count, success}
  isValid = measured(:,:,2) > 0.5 ;
  sidePixelCount = double(data.im_sz) ./ data.scales ;
  [batchSizeGrid, pixelCountGrid] = meshgrid(double(data.batch_size), sidePixelCount.^2) ;
  byteCountGrid = double(measured(:,:,1)) ;
  batchSize = batchSizeGrid(isValid) ;
  pixelCount = pixelCountGrid(isValid) ;
  byteCount = byteCountGrid(isValid) ;
  return
end
end  % function
