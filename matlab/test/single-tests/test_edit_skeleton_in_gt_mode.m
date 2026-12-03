function test_edit_skeleton_in_gt_mode()
% Test that Track > Edit Skeleton opens in GT mode.
%
% The dialog draws the landmarks of the frozen reference frame.  That frame
% belongs to a regular movie, but the dialog used to look its labels up in
% whichever movie list was current, so in GT mode it read the GT list:
% "Index exceeds array bounds" when that list is shorter (here, empty), and
% another movie's labels otherwise.

linuxProjectFilePath = ...
  '/groups/branson/bransonlab/apt/unittest/sh_test_lbl_20200310_modded_resaved_tweaked_20240122.lbl' ;
[projectFilePath, replacePath] = localize_test_project_path(linuxProjectFilePath) ;
[labeler, controller] = StartAPT('projfile', projectFilePath, ...
                                 'replace_path', replacePath) ;
cleanupObj = onCleanup(@()(delete(controller))) ;
drawnow() ;

% The project loads with the reference axes frozen on a labeled frame of a
% regular movie
coreSpec = labeler.corePrevAxesTargetSpec ;
assert(~isempty(coreSpec), 'Expected a frozen reference frame at load') ;
assert(~coreSpec.gtmode, 'Expected the reference frame to be from a regular movie') ;
[isLabeled, expectedPositions] = ...
  labeler.labelPosIsLabeled(coreSpec.frm, ...
                            coreSpec.iTgt, ...
                            'iMov', coreSpec.iMov, ...
                            'gtmode', false) ;
assert(isLabeled, 'Expected the reference frame to be labeled') ;

% Enter GT mode
labeler.gtSetGTMode(true) ;
drawnow() ;
assert(labeler.gtIsGTMode, 'Expected to be in GT mode') ;

% Open the skeleton editor
landmarkSpecs = LandmarkSpecs('parent', controller, 'lObj', labeler) ;
figureCleanupObj = onCleanup(@()(delete(landmarkSpecs))) ;
drawnow() ;

% It shows the reference frame's own landmarks (an unlabeled landmark is
% drawn at a random position, so only the labeled ones are compared)
landmarkState = landmarkSpecs.parseLabelerState() ;
isLandmarkLabeled = ~isnan(expectedPositions(:, 1)) ;
assert(any(isLandmarkLabeled), 'Expected the reference frame to have labeled landmarks') ;
assert(isequal(landmarkState.pts(isLandmarkLabeled, :), expectedPositions(isLandmarkLabeled, :)), ...
       'Expected the skeleton editor to show the landmarks of the reference frame') ;

end  % function
