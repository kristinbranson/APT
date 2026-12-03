function test_raytracing_triangulate()
  % The ray-tracing calibration rig (CalRigNPairwiseCalibratedRayTracing)
  % triangulates by running raytracing_calib/programs/triangulate_for_APT.py
  % in the APT_raytracing conda env through pyrunfile().  This is what 3d
  % reconciliation after tracking (triangulateTracks()) calls on a flyprism
  % project.  Checks the shapes of what triangulate() returns for one
  % flyprism calibration, and that the reprojection error it reports is the
  % distance between the points given and the points reprojected.  Needs the
  % APT_raytracing conda env, as the rig itself does.

  linux_model_path = '/groups/branson/bransonlab/PTR_fly_annotations_3D/exp55/best_model_weights_only.pth' ;
  model_path = localize_test_project_path(linux_model_path) ;

  calibration = struct() ;
  calibration.nviews = 4 ;
  calibration.calibrations = {} ;
  calibration.model_path = model_path ;
  calibration.dividing_col = [1255 1255] ;
  calibration.image_width = [1920 1920] ;
  calibration.view_labels = {'primary_virtual', 'primary_real', 'secondary_virtual', 'secondary_real'} ;
  rig = CalRigNPairwiseCalibratedRayTracing(calibration) ;

  % One point, seen in all four views: 2 x pointCount x viewCount.
  xp = reshape([500 600 ; 700 400 ; 520 610 ; 690 410]', [2 1 4]) ;
  [X, xprp, rpe] = rig.triangulate(xp) ;
  assert(isequal(size(X), [3 1]), 'X is %s, not 3x1', mat2str(size(X))) ;
  assert(isequal(size(xprp), [2 1 4]), 'The reprojected points are %s, not 2x1x4', mat2str(size(xprp))) ;
  assert(numel(rpe) == 4, 'The reprojection error has %d elements, not 4', numel(rpe)) ;
  assert(all(isfinite(X(:))) && all(isfinite(xprp(:))), ...
         'Triangulation gave non-finite values: X = %s, xprp = %s', mat2str(X, 6), mat2str(reshape(xprp, 2, []), 6)) ;
  distance = reshape(sqrt(sum((xprp - xp).^2, 1)), 1, []) ;
  assert(all(abs(distance - reshape(rpe, 1, [])) < 1e-6), ...
         'The reprojection error %s is not the distance %s between the given and reprojected points', ...
         mat2str(reshape(rpe, 1, []), 6), mat2str(distance, 6)) ;
end  % function
