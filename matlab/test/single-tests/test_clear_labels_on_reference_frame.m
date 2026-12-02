function test_clear_labels_on_reference_frame()
% Test that clearing the labels of the frame the reference ("sidekick")
% axes are frozen on leaves the reference axes working.
%
% Regression test: with the labels gone the frame's label positions are
% all NaN, so neither branch of the aspect-ratio adjustment in
% Labeler.computePrevAxesTargetSpec() assigned the adjusted limits, and
% every later update of the reference panel errored with "Unrecognized
% function or variable 'xlim_AR_adjusted'".  The error was raised inside
% a listener callback, so the user saw nothing and the panel went stale.

linuxProjectFilePath = ...
  '/groups/branson/bransonlab/apt/unittest/sh_test_lbl_20200310_modded_resaved_tweaked_20240122.lbl' ;
[projectFilePath, replacePath] = localize_test_project_path(linuxProjectFilePath) ;
[labeler, controller] = StartAPT('projfile', projectFilePath, ...
                                 'replace_path', replacePath) ;
cleanupObj = onCleanup(@()(delete(controller))) ;
drawnow() ;

% The project loads with the reference axes frozen on the current frame,
% which is labeled
assert(labeler.prevAxesMode == PrevAxesMode.FROZEN, ...
       'Expected the reference axes to be frozen at load, got %s', ...
       char(labeler.prevAxesMode)) ;
coreSpec = labeler.corePrevAxesTargetSpec ;
assert(~isempty(coreSpec), 'Expected a reference target at load') ;
assert(coreSpec.iMov == labeler.currMovie && coreSpec.frm == labeler.currFrame, ...
       'Expected the reference target to be the current frame at load') ;
isLabeledBefore = labeler.labelPosIsLabeled(labeler.currFrame, labeler.currTarget) ;
assert(isLabeledBefore, 'Expected the current frame to be labeled at load') ;

% Clear the frame's labels, as the Clear button does
controller.controlActuated('pbClear') ;
drawnow() ;
isLabeledAfter = labeler.labelPosIsLabeled(labeler.currFrame, labeler.currTarget) ;
assert(~isLabeledAfter, 'Expected the current frame to be unlabeled after Clear') ;

% Updating the reference panel should not error (called directly, since
% an error inside the listener that normally calls it is only a warning)
controller.updatePrevPanel() ;

% The reference axes should have been left with usable limits
xLim = get(controller.axes_prev, 'XLim') ;
yLim = get(controller.axes_prev, 'YLim') ;
assert(~any(isnan(xLim)) && xLim(1) < xLim(2), ...
       'The reference axes have unusable x limits: %s', mat2str(xLim)) ;
assert(~any(isnan(yLim)) && yLim(1) < yLim(2), ...
       'The reference axes have unusable y limits: %s', mat2str(yLim)) ;

end  % function
