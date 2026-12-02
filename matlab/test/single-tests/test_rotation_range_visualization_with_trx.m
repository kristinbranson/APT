function test_rotation_range_visualization_with_trx()
% Test that toggling the visualization button next to the "rotation
% range" parameter in the training-parameters dialog works in a project
% whose targets are aligned using trx.
%
% Regression test: in such a project the rotation range is a constant,
% so apt.compute_auto_params() collects no rotation data to plot, and
% ParameterVisualizationAutoParams.getData() indexed the first element
% of an empty list of data fields ("Index exceeds the number of array
% elements").  The visualization pane should instead say why there is
% nothing to show.

linuxProjectFilePath = '/groups/branson/bransonlab/apt/unittest/with-trx-project.lbl' ;
[projectFilePath, replacePath] = localize_test_project_path(linuxProjectFilePath) ;
[labeler, controller] = StartAPT('projfile', projectFilePath, ...
                                 'replace_path', replacePath) ;
cleanupObj = onCleanup(@()(delete(controller))) ;
labeler.isInBatchMode = true ;

% The precondition: this project collects no rotation data
[~, vizdata] = apt.compute_auto_params(labeler) ;
rotationDataFieldNames = setdiff(fieldnames(vizdata.rrange), {'offset'}) ;
assert(isempty(rotationDataFieldNames), ...
       'Expected no rotation data for this project, so the test does not test what it means to') ;

% The dialog is modal, but the menu actuation returns once it is up, so
% the test can drive it directly.
controller.menu_track_setparametersfile_actuated_([], []) ;
hFig = findall(0, 'Type', 'figure', 'Name', 'Training Parameters') ;
assert(isscalar(hFig), 'The training-parameters dialog never appeared') ;
dialogCleanupObj = onCleanup(@()(deleteIfValid(hFig))) ;

% Find the rotation-range Viz toggle button and toggle it on, as a mouse
% click would.  This should not error.
rotationRangeFqn = 'ROOT.DeepTrack.DataAugmentation.rrange' ;
suffix = strrep(strrep(rotationRangeFqn, 'ROOT.', ''), '.', '_') ;
pattern = ['^tb_viz_.*', regexptranslate('escape', suffix), '$'] ;
vizButton = findall(hFig, '-regexp', 'Tag', pattern) ;
assert(~isempty(vizButton), 'No Viz button for %s', rotationRangeFqn) ;
vizButton = vizButton(1) ;
vizButton.Value = 1 ;
feval(vizButton.ValueChangedFcn, vizButton, []) ;
drawnow() ;

% With nothing to plot, the visualization pane should hold one axes
% whose title says so, and no histogram
vizPanel = findall(hFig, 'Tag', 'panel_right') ;
assert(isscalar(vizPanel), 'No visualization panel in the dialog') ;
vizAxes = findall(vizPanel, 'Type', 'axes') ;
assert(isscalar(vizAxes), ...
       'Expected one axes in the visualization pane, found %d', numel(vizAxes)) ;
titleString = get(get(vizAxes, 'Title'), 'String') ;
assert(~isempty(titleString), ...
       'The visualization pane does not say why there is nothing to show') ;
histogramCount = numel(findall(vizPanel, 'Type', 'histogram')) ;
assert(histogramCount == 0, ...
       'The visualization pane contains a histogram with no data behind it') ;

% Toggling the button off again should clear the pane without error
vizButton.Value = 0 ;
feval(vizButton.ValueChangedFcn, vizButton, []) ;
drawnow() ;

% Dismiss the dialog
cancelButton = findall(hFig, 'Tag', 'pb_cancel') ;
assert(isscalar(cancelButton), 'No Cancel button in the dialog') ;
feval(cancelButton.ButtonPushedFcn, cancelButton, []) ;
drawnow() ;

end  % function


function deleteIfValid(hFig)
% Delete a figure, tolerating an already-deleted one.
if isvalid(hFig)
  delete(hFig) ;
end
end  % function
