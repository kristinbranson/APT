function answer = multiButtonQuestionDialog(message, title, buttonLabels, defaultLabel, parentFigure)
% Ask the user a question, offering one button per element of buttonLabels.
%
% Like questdlg(), but without its limit of three buttons.  Returns the label
% of the button the user pressed, or '' if the dialog was dismissed without a
% choice (closed, or Escape pressed).
%
% message: char array (one row per line) or cellstr, the question
% title: char array, the dialog's title
% buttonLabels: cellstr, one label per button, laid out left to right
% defaultLabel: optional, which label has keyboard focus, so that Enter picks
%   it.  Defaults to the first label.
% parentFigure: optional, a figure to center the dialog on

if ~exist('defaultLabel', 'var') || isempty(defaultLabel) ,
  defaultLabel = buttonLabels{1} ;
end

MARGIN = 15 ;
BUTTON_HEIGHT = 28 ;
BUTTON_GAP = 10 ;
LINE_HEIGHT = 18 ;
CHARACTER_WIDTH = 7 ;  % rough, just to size things from the label/message lengths

messageLines = cellstr(message) ;
buttonCount = numel(buttonLabels) ;

buttonWidth = max(80, max(cellfun(@numel, buttonLabels))*CHARACTER_WIDTH + 24) ;
buttonRowWidth = buttonCount*buttonWidth + (buttonCount-1)*BUTTON_GAP ;
messageWidth = max(cellfun(@numel, messageLines))*CHARACTER_WIDTH + 2*MARGIN ;
messageHeight = numel(messageLines)*LINE_HEIGHT ;

dialogWidth = max(buttonRowWidth + 2*MARGIN, messageWidth) ;
dialogHeight = 3*MARGIN + BUTTON_HEIGHT + messageHeight ;

answer = '' ;  % what a dismissed dialog returns

hDialog = ...
  dialog('Name', title, ...
         'Units', 'pixels', ...
         'Position', [300 300 dialogWidth dialogHeight], ...
         'KeyPressFcn', @(s,e)(didPressKey(e))) ;

uicontrol('Parent', hDialog, ...
          'Style', 'text', ...
          'Units', 'pixels', ...
          'Position', [MARGIN (2*MARGIN + BUTTON_HEIGHT) (dialogWidth - 2*MARGIN) messageHeight], ...
          'HorizontalAlignment', 'center', ...
          'String', messageLines) ;

buttonRowLeft = (dialogWidth - buttonRowWidth)/2 ;
hButtonFromIndex = gobjects(buttonCount, 1) ;
for buttonIndex = 1 : buttonCount ,
  buttonLabel = buttonLabels{buttonIndex} ;
  buttonLeft = buttonRowLeft + (buttonIndex-1)*(buttonWidth + BUTTON_GAP) ;
  hButtonFromIndex(buttonIndex) = ...
    uicontrol('Parent', hDialog, ...
              'Style', 'pushbutton', ...
              'Units', 'pixels', ...
              'Position', [buttonLeft MARGIN buttonWidth BUTTON_HEIGHT], ...
              'String', buttonLabel, ...
              'KeyPressFcn', @(s,e)(didPressKey(e)), ...
              'Callback', @(s,e)(didPressButton(buttonLabel))) ;
end

if exist('parentFigure', 'var') && ~isempty(parentFigure) && isgraphics(parentFigure) ,
  centerOnParentFigure(hDialog, parentFigure) ;
end

% Give the default button focus, so that Enter picks it
isDefault = strcmp(buttonLabels, defaultLabel) ;
if any(isDefault) ,
  uicontrol(hButtonFromIndex(find(isDefault, 1))) ;
end

if isvalid(hDialog) ,
  % Still waiting on a choice.  (A choice can already have been made, and the
  % dialog deleted, if a callback ran while the dialog was being built.)
  uiwait(hDialog) ;
end

  function didPressButton(buttonLabel)
    % Record the pressed button's label and dismiss the dialog.
    answer = buttonLabel ;
    if isvalid(hDialog) ,
      delete(hDialog) ;
    end
  end  % function

  function didPressKey(event)
    % Dismiss the dialog without a choice when Escape is pressed.
    if strcmp(event.Key, 'escape') ,
      answer = '' ;
      if isvalid(hDialog) ,
        delete(hDialog) ;
      end
    end
  end  % function

end  % function
