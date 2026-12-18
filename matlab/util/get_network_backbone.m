function backbone = get_network_backbone(sPrm, netType, stageName)
% Get the backbone that the network netType is set to use.
%  sPrm is the parameter struct, or [] to get the default backbone.
%  stageName is 'detect' for the first stage of top-down tracking, otherwise
%  'pose' (the default).
% Returns '' for networks without a choice of backbone.

if ~exist('stageName', 'var') || isempty(stageName)
  stageName = 'pose' ;
end

switch char(netType)
  case 'mdn_joint_fpn'
    leafPath = 'GRONe.mdn_backbone' ;
    defaultBackbone = 'resnet50' ;
  case 'multi_mdn_joint_torch'
    leafPath = 'MultiAnimalGRONe.mdn_backbone' ;
    defaultBackbone = 'resnet50' ;
  case 'multi_dekr'
    leafPath = 'DeKR.mmpose_dekr_backbone' ;
    defaultBackbone = 'hrnet' ;
  otherwise
    backbone = '' ;
    return
end

if strcmp(stageName, 'detect')
  networkPath = APTParameters.maDetectNetworkPath ;
else
  networkPath = APTParameters.posePath ;
end
path = [networkPath '.' leafPath] ;

if ~isempty(sPrm) && APTParameters.hasParam(sPrm, path)
  backbone = char(APTParameters.getParam(sPrm, path)) ;
else
  backbone = defaultBackbone ;
end

end  % function
