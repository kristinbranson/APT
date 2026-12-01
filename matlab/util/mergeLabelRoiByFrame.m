function roi = mergeLabelRoiByFrame(roiOld, roiNew)
  % Merge the label ROIs in roiNew into roiOld, for one movie.  ROIs in roiOld on
  % frames that have no ROIs in roiNew are kept.  ROIs in roiOld on frames that
  % also have ROIs in roiNew are dropped, so roiNew wins on those frames.
  %
  % roiOld: LabelROI struct (see LabelROI.new()), or [].
  % roiNew: LabelROI struct, or [] (in which case roiOld is returned unchanged).
  if isempty(roiNew)
    roi = roiOld ;
    return
  end
  if isempty(roiOld)
    roi = roiNew ;
    return
  end
  isKept = ~ismember(roiOld.f, roiNew.f) ;
  roi = roiOld ;
  roi.verts = cat(3, roiOld.verts(:, :, isKept), roiNew.verts) ;
  roi.f = [roiOld.f(isKept) ; roiNew.f] ;
end  % function
