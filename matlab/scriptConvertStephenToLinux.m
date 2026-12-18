str1 = 'Z:';
str2 = '/groups/huston/hustonlab';

% flynum = 'fly533';
% fname = [flynum '.lbl'];
% lbl_file = fullfile(str2,'flp-chrimson_experiments/APT_projectFiles', fname);
lbl_file = '/groups/branson/home/kabram/Downloads/fly1645.lbl';
[~,fname,ext] = fileparts(lbl_file);
fname = [fname ext];
Q = load(lbl_file,'-mat');

for view = 1:2,
  for idx = 1:size(Q.movieFilesAll,1)
    curmov = Q.movieFilesAll{idx,view};
    curmov = strrep(curmov,'\','/');
    curmov = strrep(curmov,str1,str2);
    Q.movieFilesAll{idx,view} = curmov;
  end
  
end

save(fullfile('~/temp',fname),'-struct','Q');

