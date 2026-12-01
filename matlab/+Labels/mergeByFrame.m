function s = mergeByFrame(sOld, sNew)
  % Merge the labels in sNew into the labels in sOld, for one movie.  Labels in
  % sOld on frames that have no labels in sNew are kept.  Labels in sOld on frames
  % that also have labels in sNew (a "clash") are dropped, so sNew wins on those
  % frames.  Use Labels.clashFrames() to find out beforehand which frames clash.
  %
  % sOld: Labels struct, or [].
  % sNew: Labels struct, or [] (in which case sOld is returned unchanged).
  if isempty(sNew)
    s = sOld ;
    return
  end
  if isempty(sOld) || ~Labels.hasLbls(sOld)
    s = sNew ;
    return
  end
  assert(sOld.npts == sNew.npts, ...
         'Cannot merge labels with different numbers of points (%d vs %d)', ...
         sOld.npts, ...
         sNew.npts) ;
  isKept = ~ismember(sOld.frm, sNew.frm) ;
  s = sOld ;
  s.p = [sOld.p(:, isKept) , sNew.p] ;
  s.ts = [sOld.ts(:, isKept) , sNew.ts] ;
  s.occ = [sOld.occ(:, isKept) , cast(sNew.occ, 'like', sOld.occ)] ;
  s.frm = [sOld.frm(isKept) ; cast(sNew.frm, 'like', sOld.frm)] ;
  s.tgt = [sOld.tgt(isKept) ; cast(sNew.tgt, 'like', sOld.tgt)] ;
end  % function
