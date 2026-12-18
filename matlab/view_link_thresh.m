trk_file = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox_tracklet.trk';
movie = '~/temp/movie.ufmf';
thres = 7.2;
eps = 0.1;
n2show = 10;
nc = 2; nr = 5;
psz = 120;

%%
J = TrkFile.load(trk_file);

%%
sf = min(J.startframes);
ef = max(J.endframes);

nfr = ef-sf+1;
dat = [];
for ix = 1:10:nfr-1
  ndx = randi([sf,ef]);
  [x1,s1,~] = J.getPTrkFrame(sf+ndx-1);
  [x2,s2,~] = J.getPTrkFrame(sf+ndx);
  f1 = find(x1);
  f2 = find(x2);
  s1 = repmat(s1(:,:,1,f1),[1,1,numel(f2),1]);
  s2 = reshape(s2(:,:,1,f2),[size(s2,1),size(s2,2),numel(f2)]);
  s2 = repmat(s2,[1,1,1,numel(f1)]);
  d_mat = mean(abs(s1-s2),[1,2])*2;
  d_mat = shiftdim(d_mat,2);
  close = (d_mat > (thres-eps)) & (d_mat<(thres+eps));
  idx = find(close);
  [i2,i1] = ind2sub(size(d_mat),idx);
  for ixx = 1:numel(idx)
    dat(end+1,:) = [sf+ndx-1,f1(i1(ixx)),f2(i2(ixx)),d_mat(i2(ixx),i1(ixx))];
  end
  
end

%%


rfn = get_readframe_fcn(movie);

l_sel = find(dat(:,4)<thres);
[~,l_sort] = sort(thres-dat(l_sel,4),'ascend');
if numel(l_sort)>n2show
  l_sort = l_sort(1:n2show);
end
l_sel = l_sel(l_sort);

r_sel = find(dat(:,4)>thres);
[~,r_sort] = sort(thres-dat(l_sel,4),'descend');
if numel(r_sort)>n2show
  r_sort = r_sort(1:n2show);
end
r_sel = r_sel(r_sort);

int_dat = cell(0,3);
for ndx = 1:numel(l_sel)
  curr = floor( (ndx-1)/nc);
  curc = nc+1-ndx+curr*nc;
  axndx= curr*2*nc+curc;
  int_dat(end+1,:) = {l_sel,ndx,axndx};
end
for ndx = 1:numel(r_sel)
  curr = floor( (ndx-1)/nc);
  curc = ndx-curr*nc+nc;
  axndx= curr*2*nc+curc;
  int_dat(end+1,:) = {r_sel,ndx,axndx};
end

disp_dat = cell(0,7);
for ndx = 1:size(int_dat,1)
  axndx= int_dat{ndx,3};
  cur_sel = int_dat{ndx,1};
  idx = int_dat{ndx,2};
  
  curd = dat(cur_sel(idx),:);
  fr1 = curd(1);
  [~,p1] = J.getPTrkFrame(fr1);
  p1 = p1(:,:,1,curd(2));
  [~,p2] = J.getPTrkFrame(fr1+1);
  p2 = p2(:,:,1,curd(3));

  c1 = round(mean(p1,1));
  im1 = rfn(fr1);
  im1 = padgrab(im1(:,:,1),0,c1(2)-psz/2+1,c1(2)+psz/2,...
    c1(1)-psz/2+1,c1(1)+psz/2);
  im2 = rfn(fr1+1);
  im2 = padgrab(im2(:,:,1),0,c1(2)-psz/2+1,c1(2)+psz/2,...
    c1(1)-psz/2+1,c1(1)+psz/2);
  disp_dat(end+1,:) = {ndx,axndx,im1,im2,p1,p2,c1};
  
end

%
f = figure(5);
sel = 1;
while true
  if ~ishandle(f)
    break;
  end
  
  for ndx = 1:size(disp_dat,1)
    axndx = disp_dat{ndx,2};
    im = disp_dat{ndx,2+sel};
    c = disp_dat{ndx,7};
    p = disp_dat{ndx,4+sel};
    p(:,1) = p(:,1)-c(1)+psz/2;
    p(:,2) = p(:,2)-c(2)+psz/2;
    ax = subplot(nr,2*nc,axndx);
    imshow(im,'Parent',ax);
    hold on
    scatter(p(:,1),p(:,2),'.','Parent',ax);
    hold off;
  end
  sel = 3-sel;
  pause(0.3);
end