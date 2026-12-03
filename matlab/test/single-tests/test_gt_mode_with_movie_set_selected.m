function test_gt_mode_with_movie_set_selected()
% Test that Evaluate > Groundtruthing Mode, and then Go > Movies Summary, work
% on a multiview project when a movie set is selected in the Movie Manager.
%
% The selection is an index into the list of regular movies.  Entering GT
% mode swaps that list for the GT one, which in this project is empty, and
% the Movie Manager's per-view detail pane used to index the new list with
% the stale selection: "Index in position 1 exceeds array bounds", shown as
% an error dialog when the Movie Manager is created in that state.

linuxProjectFilePath = ...
  '/groups/branson/bransonlab/apt/unittest/sh_test_lbl_20200310_modded_resaved_tweaked_20240122.lbl' ;
[projectFilePath, replacePath] = localize_test_project_path(linuxProjectFilePath) ;
[labeler, controller] = StartAPT('projfile', projectFilePath, ...
                                 'replace_path', replacePath) ;
cleanupObj = onCleanup(@()(delete(controller))) ;
drawnow() ;

assert(labeler.nview > 1, 'Expected a multiview project') ;
assert(labeler.nmoviesGT == 0, 'Expected a project with no GT movies') ;

% Select the first movie set, as a click on its row in the Movie Manager does
labeler.movieManagerModel.moviesSelected = 1 ;

% Enter GT mode.  With no GT movies there is no current movie, so this brings
% up the Movie Manager.
controller.menu_evaluate_gtmode_actuated_([], []) ;
drawnow() ;
assert(labeler.gtIsGTMode, 'Expected to be in GT mode after actuation') ;

% Go > Movies Summary shows the Movie Manager too
controller.menu_go_movies_summary_actuated_([], []) ;
drawnow() ;

% The per-view detail pane has no movie set to show
movieManagerController = controller.movieManagerController_ ;
assert(~isempty(movieManagerController) && movieManagerController.isValid(), ...
       'Expected the Movie Manager to exist') ;
assert(isempty(movieManagerController.tblView.Data), ...
       'Expected the per-view table to be empty in GT mode with no GT movies') ;
assert(isempty(movieManagerController.labelSet.Text), ...
       'Expected no "Selected movieset" label in GT mode with no GT movies, got "%s"', ...
       movieManagerController.labelSet.Text) ;

end  % function
