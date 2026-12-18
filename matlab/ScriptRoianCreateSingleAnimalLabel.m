A = loadLbl('/groups/branson/bransonlab/apt/experiments/data/roian_apt.lbl');
A.projname = 'single_animal';

A.projectHasTrx = false;
A.cfg.Trx.HasTrx = false;
A.cfg.NumLabelPoints = 8;
A.cfg.LabelPointNames = repmat(A.cfg.LabelPointNames,2,1);

fnames = {'labeledpos','labeledpostag','labeledposTS'};
for ndx = 1:numel(A.labeledpos)
  for fndx = 1:numel(fnames)
    curf = fnames{fndx};
    cc = A.(curf){ndx};
    zz = SparseLabelArray.full(cc);
    if ndims(zz)==4
      yy = permute(zz,[1,4,2,3]);
      yy = reshape(yy,[8,2,size(yy,4),1]);
    else
      yy = permute(zz,[1,3,2]);
      yy = reshape(yy,[8,size(yy,3),1]);      
    end
    A.(curf){ndx} = SparseLabelArray.create(yy,cc.type);
  end
end

for ndx = 1:numel(A.movieFilesAll)
  inn = A.movieFilesAll{ndx};
  inn= strrep(inn,'/nrs/branson/longterm/files_for_working_with_apt/',...
    '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/');
  A.movieFilesAll{ndx} = inn;
  A.trxFilesAll{ndx} = '';
end

save('/groups/branson/bransonlab/mayank/data/roian/single_animal.lbl','-struct','A');
