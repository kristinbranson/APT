function test_show_grid_in_multiview_project()
% Test that View > Show Grid and View > Show Tick Labels work on a multiview
% project.
%
% Both used to stack the row of view axes on top of the reference axes,
% which only works when there is one view: "Dimensions of arrays being
% concatenated are not consistent".

linuxProjectFilePath = ...
  '/groups/branson/bransonlab/apt/unittest/sh_test_lbl_20200310_modded_resaved_tweaked_20240122.lbl' ;
[projectFilePath, replacePath] = localize_test_project_path(linuxProjectFilePath) ;
[labeler, controller] = StartAPT('projfile', projectFilePath, ...
                                 'replace_path', replacePath) ;
cleanupObj = onCleanup(@()(delete(controller))) ;
drawnow() ;

assert(labeler.nview > 1, 'Expected a multiview project') ;
allAxes = [controller.axes_all(:) ; controller.axes_prev] ;
axesCount = numel(allAxes) ;

% Show the grid
assert(strcmp(controller.menu_view_show_grid.Checked, 'off'), ...
       'Expected Show Grid to be unchecked at load') ;
controller.menu_view_show_grid_actuated_(controller.menu_view_show_grid, []) ;
drawnow() ;
for i = 1 : axesCount
  assert(strcmp(allAxes(i).XGrid, 'on') && strcmp(allAxes(i).YGrid, 'on'), ...
         'Expected the grid to be on in axes %d of %d', i, axesCount) ;
end

% Show the tick labels
assert(strcmp(controller.menu_view_show_tick_labels.Checked, 'off'), ...
       'Expected Show Tick Labels to be unchecked at load') ;
controller.menu_view_show_tick_labels_actuated_(controller.menu_view_show_tick_labels, []) ;
drawnow() ;
for i = 1 : axesCount
  assert(strcmp(allAxes(i).XTickLabelMode, 'auto') && strcmp(allAxes(i).YTickLabelMode, 'auto'), ...
         'Expected the tick labels to be on in axes %d of %d', i, axesCount) ;
end

% Hide the grid again
controller.menu_view_show_grid_actuated_(controller.menu_view_show_grid, []) ;
drawnow() ;
for i = 1 : axesCount
  assert(strcmp(allAxes(i).XGrid, 'off') && strcmp(allAxes(i).YGrid, 'off'), ...
         'Expected the grid to be off in axes %d of %d', i, axesCount) ;
end

end  % function
