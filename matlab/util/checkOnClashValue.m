function checkOnClashValue(onClash)
  % Check that onClash, the option saying what to do when imported labels clash with
  % existing labels, is a valid value.  Throws an error if not.
  validValues = {'error', 'overwrite'} ;
  if ~ischar(onClash)
    error('onClash must be a char array, one of: %s', strjoin(validValues, ', ')) ;
  end
  switch onClash
    case validValues
      % these are fine
    otherwise
      error('Invalid value ''%s'' for onClash.  Must be one of: %s', onClash, strjoin(validValues, ', ')) ;
  end
end  % function
