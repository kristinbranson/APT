function frames = clashFrames(sOld, sNew)
  % Return the (sorted, unique) frame indices that have labels in both sOld and
  % sNew.  Either argument can be empty ([]) or a Labels struct with no labels, in
  % which case there are no clashes.
  if isempty(sOld) || isempty(sNew)
    frames = zeros(0, 1) ;
    return
  end
  frames = intersect(unique(sOld.frm), unique(sNew.frm)) ;
  frames = double(frames(:)) ;
end  % function
