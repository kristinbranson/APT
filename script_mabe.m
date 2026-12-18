B = load('~/temp/mabe/data.mat','-mat');
names = fieldnames(B.Z);
for ndx = 1:numel(names)
  pts = B.Z.(names{ndx}).keypoints;
  ctr = mean(pts,4);
  dd = pts(:,:,:,1)-pts(:,:,:,7);
  ww = pts(:,:,:,5)-pts(:,:,:,6);
  theta = atan2(dd(:,:,2),dd(:,:,1));
  dd = sqrt(dd(:,:,1).^2+dd(:,:,2).^2);
  ww = sqrt(ww(:,:,1).^2+ww(:,:,2).^2);
  trx = [];
  nfr = size(ctr,1);
  trx = struct('x',{},'y',{},'off',{},...
      'a',{},'b',{},'id',{},'nframes',{},...
      'x_mm',{},'y_mm',{},'a_mm',{},'b_mm',{},...
      'theta',{},'theta_mm',{},...
      'pxpermm',{},'timestamps',{},'dt',{},'fps',{},...
      'sex',{},'firstframe',{},'endframe',{});
  for a = 1:2
    xx = cell(1,nfr);
    if a == 1
      xx(:) = {'M'};
    else
      xx(:) = {'F'};
    end
    trx(end+1,1).off= 0;
    trx(end).x= ctr(:,a,1)';
    trx(end).y=ctr(:,a,2)';
     trx(end).a=dd(:,a)'/4;
     trx(end).b=ww(:,a)'/4;
     trx(end).id=a;
     trx(end).nframes=size(ctr,1);
      trx(end).x_mm=ctr(:,a,1);
    trx(end).y_mm=ctr(:,a,2)';
    trx(end).a_mm=dd(:,a)'/4;
    trx(end).b_mm=ww(:,a)'/4;
    trx(end).theta = theta(:,a)';
    trx(end).theta_mm = theta(:,a)';
      trx(end).pxpermm=1;
    trx(end).timestamps=(1:nfr)/30;
    trx(end).dt=ones(1,nfr-1)/30;
    trx(end).fps=30;
      trx(end).sex=xx;
    trx(end).firstframe = 1;
    trx(end).endframe=nfr;
    
  end
  save(['~/temp/mabe/' names{ndx}(2:end) '/trx.mat'],'trx');
end

%%
if ~exist('get_interval_ends')
  addpath('/groups/branson/bransonlab/mayank/JAABA/perframe');
end
A = load('/groups/branson/home/kabram/temp/mabe/mabe_jab.jab','-mat');
B = load('~/temp/mabe/data.mat','-mat');
nbeh = 4;
names = fieldnames(B.Z);
enames = {};
for ndx = 1:numel(A.x.expDirNames)
  [~,b] = fileparts(A.x.expDirNames{ndx});
  enames{ndx} =b;
end
bnames = {'att','inv','mount','oth'};
buffer = 5;
se = strel('line',2*buffer,0);
A.x.labels = rmfield(A.x.labels,'timelinetimestamp');
o_pc = 5;
o_bsz = 10;
for ndx = 1:numel(names)
  endx = find(strcmp(enames,names{ndx}(2:end)));
  assert(~isempty(endx))
  labels = B.Z.(names{ndx}).annotations;
  if isempty(A.x.labels(endx).t0s)
    A.x.labels(endx).t0s = {[]};
    A.x.labels(endx).t1s = {[]};
    A.x.labels(endx).imp_t0s = {[]};
    A.x.labels(endx).imp_t1s = {[]};
    A.x.labels(endx).flies = 1;
    A.x.labels(endx).timestamp = {[]};
    A.x.labels(endx).names = {{}};
    
  end
  for i = 1:nbeh-1
    
    [id1,id2] = get_interval_ends(labels==(i-1));
    nb = numel(id1);
    fprintf('Number of bouts %d for exp %d for beh %d\n',nb,endx,i);
    A.x.labels(endx).t0s{1}(end+1:end+nb) = id1;
    A.x.labels(endx).t1s{1}(end+1:end+nb) = id2;
%     A.x.labels(endx).imp_t0s{1}(end+1:end+nb) = id1;
%     A.x.labels(endx).imp_t1s{1}(end+1:end+nb) = id2;
    A.x.labels(endx).flies = 1;
    A.x.labels(endx).timestamp{1}(end+1:end+nb) = ones(1,numel(id1))*now;
    nn = cell(1,numel(id1));
    nn(:) = {bnames{i}};
    A.x.labels(endx).names{1}(end+1:end+nb) = nn;
%     notb = imdilate(labels==(i-1),se);
%     [id1,id2] = get_interval_ends(notb);
    nb = numel(id1);
    % Add this behaviors as negative for other beh.
    for j = 1:nbeh-1
      if i==j, continue; end
      A.x.labels(endx).t0s{1}(end+1:end+nb) = id1;
      A.x.labels(endx).t1s{1}(end+1:end+nb) = id2;
  %     A.x.labels(endx).imp_t0s{1}(end+1:end+nb) = id1;
  %     A.x.labels(endx).imp_t1s{1}(end+1:end+nb) = id2;
      A.x.labels(endx).timestamp{1}(end+1:end+nb) = ones(1,numel(id1))*now;
      nn = cell(1,numel(id1));
      nn(:) = {['No_' bnames{j}]};
      A.x.labels(endx).names{1}(end+1:end+nb) = nn;
    end
  end
  
  % Add o_pc% of others as negs.
  o_labels = labels==3;
  o_labels = ~imdilate(~o_labels,se);
  n_o = nnz(o_labels);
  use_o = zeros(size(o_labels));
  while nnz(use_o)< (n_o*o_pc/100)
    rndx = randi(numel(o_labels)-o_bsz-1);
    if ~all(o_labels(rndx:rndx+o_bsz)),
      continue;
    end

    for j =1:nbeh-1      
      A.x.labels(endx).t0s{1}(end+1) = rndx;
      A.x.labels(endx).t1s{1}(end+1) = rndx+o_bsz+1;
  %     A.x.labels(endx).imp_t0s{1}(end+1:end+nb) = id1;
  %     A.x.labels(endx).imp_t1s{1}(end+1:end+nb) = id2;
      A.x.labels(endx).timestamp{1}(end+1) = now;
      A.x.labels(endx).names{1}{end+1} = ['No_' bnames{j}];
    end
    use_o(rndx:rndx+o_bsz)=1;
    o_labels(rndx:rndx+o_bsz)=0;
    
  end
  
end

save('~/temp/mabe/mabe_lbls.jab','-struct','A');
