function message = formatLabelImportClashMessage(clashDescriptions)
  % Format a human-readable message describing frames that already have labels
  % in the project and also in the labels being imported.
  %
  % clashDescriptions: 1 x n cell array of structs, each with fields .movie (char)
  %   and .frames (column vector of frame indices), as returned by
  %   Labeler.labelDescribeImportClashes_().
  maxMovieCountShown = 3 ;
  maxFrameCountShown = 5 ;
  movieCount = numel(clashDescriptions) ;
  frameCount = sum(cellfun(@(description)(numel(description.frames)), clashDescriptions)) ;
  messageLines = cell(1, 0) ;
  messageLines{end+1} = sprintf('%d frame(s) in %d movie(s) already have labels in the project:', frameCount, movieCount) ;
  shownMovieCount = min(movieCount, maxMovieCountShown) ;
  for movieIndex = 1 : shownMovieCount
    description = clashDescriptions{movieIndex} ;
    frames = description.frames ;
    shownFrames = frames(1 : min(numel(frames), maxFrameCountShown)) ;
    frameString = strjoin(arrayfun(@num2str, shownFrames(:)', 'UniformOutput', false), ', ') ;
    if numel(frames) > numel(shownFrames)
      frameString = [frameString, ', ...'] ;  %#ok<AGROW>
    end
    messageLines{end+1} = sprintf('  %s (frame(s) %s)', description.movie, frameString) ;  %#ok<AGROW>
  end
  if movieCount > shownMovieCount
    messageLines{end+1} = sprintf('  ... and %d more movie(s)', movieCount - shownMovieCount) ;
  end
  message = strjoin(messageLines, newline()) ;
end  % function
