%% read the data
X = {};
X{1} = load('/groups/branson/bransonlab/apt/experiments/res/crop2exp_crop3__xv__IFR_crop3__vw1__xvFRsplit3.mat');
X{2} = load('/groups/branson/bransonlab/apt/experiments/res/crop2exp_crop3__xv__IFR_crop3__vw2__xvFRsplit3.mat');
D = load('/groups/branson/bransonlab/apt/experiments/data/trnDataSH_20180501recrop.mat');
S = load('/groups/branson/bransonlab/apt/experiments/data/trnSplits_20180418T173507.mat');
[N,P] = textread('/groups/huston/hustonlab/flp-chrimson_experiments/fly2DLT_lookupTableStephen.csv','%d,%s');

splits = S.xvFRsplit3;
flyid = D.tFinalReconciled(:,'flyID');
flyid = table2array(flyid);

err = nan(numel(flyid),10);
for ndx = 1:3
  err(splits(:,ndx),1:5) = X{1}.errs{ndx};
  err(splits(:,ndx),6:10) = X{2}.errs{ndx};
end

[uid, ~, u_dlt_ndx] = unique(P,'stable');

dlt_names = {};
for dndx = 1:numel(uid),
  [x,y,z,w] = regexp(uid{dndx},'fly_(\d*)_to_(\d*)');
  if numel(w) == 0,
    dlt_names{dndx} = '??';
  else
    dlt_names{dndx} = w{1};
  end
  dlt_names{dndx} = strrep(dlt_names{dndx},'_','-');
  dlt_names{dndx} = strrep(dlt_names{dndx},'fly-','');
  dlt_names{dndx} = strrep(dlt_names{dndx},'to-','');
end

err_fly = struct;
for ndx = 1:numel(uid),
  cur_idx = ismember(flyid, N(u_dlt_ndx==ndx));
  cur_err = err(cur_idx,:);
  err_fly(ndx).err = cur_err;
  err_fly(ndx).pp1 = prctile(cur_err(:),[10,50,90]);
  ff = cur_err(:,1:5);
  err_fly(ndx).pp2 = prctile(ff(:),[10,50,90]);
  ff = cur_err(:,6:10);
  err_fly(ndx).pp3 = prctile(ff(:),[10,50,90]);
  err_fly(ndx).count = size(cur_err,1);
end


%% create the error vs DLT plot

clp = 15;
K1 = reshape([err_fly(:).pp1],[3,numel(err_fly)]);
K2 = reshape([err_fly(:).pp2],[3,numel(err_fly)]);
K3 = reshape([err_fly(:).pp3],[3,numel(err_fly)]);
K1(K1>clp) =clp;
K2(K2>clp) =clp;
K3(K3>clp) =clp;

[keep_err, fly2dndx] = ismember(flyid,N);

ff = [0;u_dlt_ndx];
undx = ff(fly2dndx+1);
ckeep_err = repmat(keep_err,[1,10]);
ckeep_err = ckeep_err(:);
cundx = repmat(undx(keep_err),[1,10]);
cundx = cundx(:);
cundx = cundx + randn(size(cundx))*0.1;
f = figure();
set(f,'Position',[90,900,450,700]);
kk = err(:);
kk(kk>clp)=clp;

keep = 1:numel(uid);
ax = subplot(3,1,1);
scatter(cundx,kk(ckeep_err),'c.');
hold on;
scatter(1:numel(uid),K1(1,(keep))',20,'ro','filled');
scatter(1:numel(uid),K1(2,(keep))',20,'ko','filled');
scatter(1:numel(uid),K1(3,(keep))',20,'mo','filled');
hold off;
ylabel('error');
xlabel('movie id');
ax.XTick = 1:numel(uid); %round(linspace(1,numel(uid),30));
ax.XTickLabel = dlt_names;
ax.XTickLabelRotation = 90;
title('Mean Error of both views for each frame');

ckeep_err = repmat(keep_err,[1,5]);
ckeep_err = ckeep_err(:);
cundx = repmat(undx(keep_err),[1,5]);
cundx = cundx(:);
cundx = cundx + randn(size(cundx))*0.1;
kk = err(:,1:5);
kk = kk(:);
kk(kk>clp)=clp;
ax = subplot(3,1,2);
scatter(cundx,kk(ckeep_err),'c.');
hold on;
scatter(1:numel(uid),K2(1,(keep))',20,'ro','filled');
scatter(1:numel(uid),K2(2,(keep))',20,'ko','filled');
scatter(1:numel(uid),K2(3,(keep))',20,'mo','filled');
hold off;
ylabel('error');
xlabel('movie id');
ax.XTick = 1:numel(uid); %round(linspace(1,numel(uid),30));
ax.XTickLabel = dlt_names;
ax.XTickLabelRotation = 90;
title('Mean Error of side view for each frame');

ckeep_err = repmat(keep_err,[1,5]);
ckeep_err = ckeep_err(:);
cundx = repmat(undx(keep_err),[1,5]);
cundx = cundx(:);
cundx = cundx + randn(size(cundx))*0.1;
kk = err(:,6:10);
kk = kk(:);
kk(kk>clp)=clp;
ax = subplot(3,1,3);
scatter(cundx,kk(ckeep_err),'c.');
hold on;
scatter(1:numel(uid),K3(1,(keep))',20,'ro','filled');
scatter(1:numel(uid),K3(2,(keep))',20,'ko','filled');
scatter(1:numel(uid),K3(3,(keep))',20,'mo','filled');
hold off;
ylabel('error');
xlabel('movie id');
ax.XTick = 1:numel(uid); %round(linspace(1,numel(uid),30));
ax.XTickLabel = dlt_names;
ax.XTickLabelRotation = 90;
title('Mean Error of front view for each frame');

fr = getframe(f);
imwrite(fr.cdata, '/groups/branson/home/kabram/temp/stephen_cv_calibration.png');

%% convert the data from allen to be without tables

D = load('/groups/branson/bransonlab/apt/experiments/data/trnDataSH_20180503.mat');
frm = table2array(D.tMain(:,'frm'));
K = table2cell(D.tMain(:,'movID'));
[a,b,movid] = unique(K,'stable');
D.frm = frm;
D.mov_id = movid;
save('/groups/branson/bransonlab/mayank/PoseTF/headTracking/trnDataSH_20180503_notable.mat','-struct','D','-v7.3');


%% show one image per fly with labels and predictions.

splits = S.xvFRsplit3;
flyid = D.tFinalReconciled(:,'flyID');
flyid = table2array(flyid);

err = nan(numel(flyid),10);
for ndx = 1:3
  err(splits(:,ndx),1:5) = X{1}.errs{ndx};
  err(splits(:,ndx),6:10) = X{2}.errs{ndx};
end

[uid, ~ , undx] = unique(flyid,'stable');
err_fly = struct;
for ndx = 1:numel(uid),
  cur_idx = find(flyid==uid(ndx));
  cur_err = err(cur_idx,:);
  zz = sum(cur_err,2);
  aa = prctile(zz,[5,10]);
  indx = cur_idx(find( (zz>=aa(1))& (zz<=aa(2)),1));
  if isempty(indx),
    indx = cur_idx(randi(numel(zz)));
  end
  err_fly(ndx).err = cur_err;
  err_fly(ndx).im1 = D.IFR_crop2(indx,:);
  err_fly(ndx).labels = squeeze(D.xyLbl_FR_crop2(indx,:,:,:));
  err_fly(ndx).preds = err(indx,:);
  err_fly(ndx).count = size(cur_err,1);
end

%% create a labeled vs prediction image per fly.
f = figure;
set(f,'Position',[100,400,1600,1200]);
clf(f);
for count = 1:25,
  for ndx = 1:4,
    sel = 4*(count-1) + ndx;
    if sel > numel(err_fly),
      continue;
    end
    for view = 1:2,
      subplot(2,4,(view-1)*4+ndx);
      imshow(err_fly(sel).im1{1,view});
      preds = err_fly(sel).labels(:,:,view);
      cerr = err_fly(sel).preds( (1:5) + (view-1)*5);
      x_off = (rand(5,1).*cerr').*sign(0.5-rand(5,1));
      y_off = sqrt(cerr'.^2 - x_off.^2).*sign(0.5-rand(5,1));
      preds(:,1) = preds(:,1)+x_off;
      preds(:,2) = preds(:,2)+y_off;
      hold on;
      scatter(err_fly(sel).labels(:,1,view),err_fly(sel).labels(:,2,view),250,jet(5),'.');
      scatter(preds(:,1),preds(:,2),50,jet(5),'+');
      hold off;
      title(sprintf('Fly:%d, dots:labels, +:predictions',uid(sel)));
    end
  end
  fr = getframe(f);
  imwrite(fr.cdata,['/groups/branson/home/kabram/temp/stephenExampleImagesCalibrations/' sprintf('ims_%d.png',count)]);
end

%% compare the 2d predictions and 3d predictions.

sfid = fopen('~/temp/stephen_side_list.txt','r');
tline = fgetl(sfid);
slist = {};
while ischar(tline),
  slist{end+1} = tline;
  tline = fgetl(sfid);
end
fclose(sfid);

flyid = nan(numel(slist),1);
remove = [];
for ndx = 1:numel(slist)
  splits = strsplit(slist{ndx},'/');
  [~,~,~,~,flystr] = regexpi(splits{end-2},'fly( *)(\d+)');
  if isempty(flystr),
%     fprintf('%s %s\n',splits{end-2},slist{ndx});
    continue;
  end
  flyid(ndx) = str2double(flystr{1}{2});
end

[u_flyid,~,u_fly_ndx] = unique(flyid(~isnan(flyid)),'stable');
[N,P] = textread('/groups/huston/hustonlab/flp-chrimson_experiments/fly2DLT_lookupTableStephen.csv','%d,%s');
[u_dltid, ~, u_dlt_ndx] = unique(P,'stable');

dlt_names = {};
for dndx = 1:numel(u_dltid),
  [x,y,z,w] = regexp(u_dltid{dndx},'fly_(\d*)_to_(\d*)');
  if numel(w) == 0,
    [a,b] = fileparts(u_dltid{dndx});
    dlt_names{dndx} = [b(1:5) b(end-4:end)];
  else
    dlt_names{dndx} = w{1};
  end
  dlt_names{dndx} = strrep(dlt_names{dndx},'_','-');
  dlt_names{dndx} = strrep(dlt_names{dndx},'fly-','');
  dlt_names{dndx} = strrep(dlt_names{dndx},'to-','');
end

dltid = nan(numel(flyid),1);
missing = [];
for ndx = 1:numel(flyid)
  if isnan(flyid(ndx)),
    continue;
  end
  
  Nidx = find(N==flyid(ndx),1);
  if isempty(Nidx),
    if isempty(find(missing==flyid(ndx))),
      %fprintf('%d\n',flyid(ndx));
      missing(end+1) = flyid(ndx);
    end
    continue;
  end
  dltid(ndx) = u_dlt_ndx(Nidx);
end

missing = sort(missing);

%%

nmov = numel(slist);
nflies = numel(u_flyid);
ndlt = numel(u_dltid);
dlt_data = cell(1,ndlt);
for ndx = 1:ndlt,
  dlt_data{ndx}.diffs = zeros(0,10);
  dlt_data{ndx}.mov = zeros(0,1);
  dlt_data{ndx}.fr = zeros(0,1);
  dlt_data{ndx}.front = zeros(2,5,0);
  dlt_data{ndx}.front_re = zeros(2,5,0);
  dlt_data{ndx}.side = zeros(2,5,0);
  dlt_data{ndx}.side_re = zeros(2,5,0);
end
fly_data = cell(1,nflies);
for ndx = 1:nflies,
  fly_data{ndx}.diffs = zeros(0,10);
  fly_data{ndx}.mov = zeros(0,1);
  fly_data{ndx}.fr = zeros(0,1);
  fly_data{ndx}.front = zeros(2,5,0);
  fly_data{ndx}.front_re = zeros(2,5,0);
  fly_data{ndx}.side = zeros(2,5,0);
  fly_data{ndx}.side_re = zeros(2,5,0);
end
movie_data = cell(1,nmov);
for ndx = 1:numel(slist),
  movie_data{ndx}.diffs = zeros(0,10);
  movie_data{ndx}.mov = zeros(0,1);
  movie_data{ndx}.fr = zeros(0,1);
  movie_data{ndx}.front = zeros(2,5,0);
  movie_data{ndx}.front_re = zeros(2,5,0);
  movie_data{ndx}.side = zeros(2,5,0);
  movie_data{ndx}.side_re = zeros(2,5,0);
  
  if isnan(dltid(ndx)), continue; end
  info_file = [slist{ndx}(1:end-4) '_3Dres.mat'];
  if ~exist(info_file,'file'), continue; end
  J = load(info_file);
  smov = slist{ndx};
  fmov = strrep(smov,'C001','C002');
  xx = squeeze(sqrt(sum( (J.pfrontbest-J.pfrontbest_re).^2,1)));
  yy = squeeze(sqrt(sum( (J.psidebest-J.psidebest_re).^2,1)));
  frs = 1:50:size(xx,2);
  mov = ndx*ones(1,numel(frs));
  cur_data = [xx(:,frs)' yy(:,frs)'];
  movie_data{ndx}.diffs = cur_data;
  movie_data{ndx}.mov = mov;
  movie_data{ndx}.fr = frs;
  movie_data{ndx}.front = J.pfrontbest(:,:,frs);
  movie_data{ndx}.side = J.psidebest(:,:,frs);
  movie_data{ndx}.front_re = J.pfrontbest_re(:,:,frs);
  movie_data{ndx}.side_re = J.psidebest_re(:,:,frs);
  
  cur_flyndx = find(u_flyid==flyid(ndx));
  fly_data{cur_flyndx}.diffs = [fly_data{cur_flyndx}.diffs; cur_data];
  fly_data{cur_flyndx}.mov = [fly_data{cur_flyndx}.mov  mov];
  fly_data{cur_flyndx}.fr = [fly_data{cur_flyndx}.fr frs];
  fly_data{cur_flyndx}.front = cat(3,fly_data{cur_flyndx}.front,J.pfrontbest(:,:,frs));
  fly_data{cur_flyndx}.front_re = cat(3,fly_data{cur_flyndx}.front_re,J.pfrontbest_re(:,:,frs));
  fly_data{cur_flyndx}.side = cat(3,fly_data{cur_flyndx}.side,J.psidebest(:,:,frs));
  fly_data{cur_flyndx}.side_re = cat(3,fly_data{cur_flyndx}.side_re,J.psidebest_re(:,:,frs));

  
  cur_dltndx = dltid(ndx);
  dlt_data{cur_dltndx }.diffs = [dlt_data{cur_dltndx }.diffs; cur_data];
  dlt_data{cur_dltndx }.mov = [dlt_data{cur_dltndx }.mov mov];
  dlt_data{cur_dltndx }.fr = [dlt_data{cur_dltndx }.fr frs];
  dlt_data{cur_dltndx}.front = cat(3,dlt_data{cur_dltndx}.front,J.pfrontbest(:,:,frs));
  dlt_data{cur_dltndx}.front_re = cat(3,dlt_data{cur_dltndx}.front_re,J.pfrontbest_re(:,:,frs));
  dlt_data{cur_dltndx}.side = cat(3,dlt_data{cur_dltndx}.side,J.psidebest(:,:,frs));
  dlt_data{cur_dltndx}.side_re = cat(3,dlt_data{cur_dltndx}.side_re,J.psidebest_re(:,:,frs));
  
  if mod(ndx,20)==0, fprintf('.'); end
  if mod(ndx,500)==0, fprintf('\n'); end
end


%%
  f = figure();
  subplot(2,2,1);
  hist(xx');
  subplot(2,2,2);
  hist(yy');
  subplot(2,2,3);

  sel = randi(n);
  mm = yy(3,:)';
  rr = prctile(mm,[90,95]);
  sel_frames = find(mm>rr(1) & mm<rr(2));
  sel = randsample(sel_frames,1);

  im_s = fr_s(sel);
  im_f = fr_f(sel);

  imshow(im_s);
  hold on;
  scatter(J.psidebest(1,:,sel),J.psidebest(2,:,sel),'.');
  scatter(J.psidebest_re(1,:,sel),J.psidebest_re(2,:,sel),'.');
  hold off;

  subplot(2,2,4);
  imshow(im_f);
  hold on;
  scatter(J.pfrontbest(1,:,sel),J.pfrontbest(2,:,sel),'.');
  scatter(J.pfrontbest_re(1,:,sel),J.pfrontbest_re(2,:,sel),'.');
  hold off;

  
%%

valid_dlts = [];
all_data = zeros(0,10);
ids = [];
for ndx = 1:numel(dlt_data)
  if size(dlt_data{ndx},1)>1,
    valid_dlts(end+1) = ndx;
    all_data = [all_data; dlt_data{ndx}];
    ids = [ids; ndx*ones(size(dlt_data{ndx},1),1)];
  end
end

%%
f=figure('Position',[100 900 2000 1600]); 
for ndx = 1:10,
  if ndx < 6,
    subplot(5,2,2*ndx-1);
  else
    subplot(5,2,2*(ndx-5));
  end
  names = dlt_names(valid_dlts);
%   if mod(ndx,5)==0,
%     names = dlt_names(valid_dlts);
%   else
%     names = cell(1,numel(valid_dlts));
%     for idx = 1:numel(valid_dlts),
%       names{idx} = '';
%     end
%   end
  boxplot(all_data(:,ndx),ids,'labels',names)
  set(gca,'ylim',[0,10]);
%   if mod(ndx,5)==0,  
    set(gca,'XTickLabelRotation',45);
%   end
end

%%
% 
% sideconf.cropLoc = {(1024,1024):[300,50],(512,768):[0,0]}
%   cropLoc = {(1024,1024):[256,256],(512,768):[0,128]} # for front view crop the central part of the image

n_c = 4;
n_r = 4;
isz = 512;
count = n_c*n_r;
f = figure('Position',[156         376        1024 512]);
for ndx = 1:numel(dlt_data)
  
  n_ex = numel(dlt_data{ndx}.mov);
  ss = randsample(n_ex, count);
  ims = [];
  cur_data = dlt_data{ndx};
  for xx = 1:count
    clf(f);
    idx = ss( xx);
    cur_mov_ndx = cur_data.mov(idx);
    cur_fr = cur_data.fr(idx);
    cur_mov_s = slist{cur_mov_ndx};
    cur_mov_f = strrep(cur_mov_s,'C001','C002');      
    fns = get_readframe_fcn(cur_mov_s);
    fnf = get_readframe_fcn(cur_mov_f);
    cur_s = fns(cur_fr);
    cur_f = fnf(cur_fr);
    idx = ss( xx);
    cur_front = cur_data.front(:,:,idx);
    cur_side = cur_data.side(:,:,idx);
    cur_front_re = cur_data.front_re(:,:,idx);
    cur_side_re = cur_data.side_re(:,:,idx);
    if size(cur_s,1) == 1024,
      cur_s = cur_s(301:(300+isz),51:(50+isz));
      cur_f = cur_f(257:(256+isz),257:(256+isz));
      cur_side(1,:) = cur_side(1,:) - 50;
      cur_side(2,:) = cur_side(2,:) - 300;
      cur_side_re(1,:) = cur_side_re(1,:) - 50;
      cur_side_re(2,:) = cur_side_re(2,:) - 300;
      cur_front = cur_front - 256;
      cur_front_re = cur_front_re - 256;
    else
      cur_s = cur_s(1:isz,1:isz);
      cur_f = cur_f(1:(isz),129:(128+isz));
      cur_front(1,:) = cur_front(1,:) - 128;
      cur_front_re(1,:) = cur_front_re(1,:) - 128;
    end

    x_off_side = isz;
    x_off_front = 0;
    y_off = 0;
    cur_im = cat(2,cur_f,cur_s);
    subplot('position',[0,0,1,1]);
    imshow(cur_im);
    hold on;
    scatter(cur_front(1,:)+x_off_front, cur_front(2,:)+y_off,50,jet(5),'.');
    scatter(cur_front_re(1,:)+x_off_front, cur_front_re(2,:)+y_off,50,jet(5),'+');
    scatter(cur_side(1,:)+x_off_side, cur_side(2,:)+y_off,50,jet(5),'.');
    scatter(cur_side_re(1,:)+x_off_side, cur_side_re(2,:)+y_off,50,jet(5),'+');
    hold off;
    text(30,30,sprintf('%d, %s',cur_fr,cur_mov_s(51:end)),'color',[1,1,1],'Interpreter','None');
    text(30,50,'dots: 2D predictions, plus: 3D reprojection','color',[1 1 1],'Interpreter','None')
    cur_fr = getframe(f);
    ims = cat(1,ims,cur_fr.cdata);
  end
  
  out_file = sprintf('~/temp/stephenExampleImagesCalibrations/DLT_examples_prediction_reprojection_%s.png',dlt_names{ndx});
  imwrite(ims,out_file);
end

