mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf';
ctrax = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat';
%id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox.trk';
id_trk = '/groups/branson/home/kabram/temp/ar_id.trk';

fix_error_trx = '/groups/branson/home/kabram/temp/fixed_id_trx_break.mat';
ht_pts = [1,7];

tracklet = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox_tracklet.trk';

t1 = 7701;
t2 = 8000;
ANTIDX = 1;
ABDIDX = 7;
sel_t = round((t1+t2)/2);
out_name = 'matlab/user/tracklet_plot';
%% get the background image
[rfn,nfr,fid,hinfo] = get_readframe_fcn(mov_file);
isz = [hinfo.nr,hinfo.nc];
tt = zeros([isz(1), isz(2), 100]);
for i = 1:200
  tt(:,:,i) = rfn(randi(nfr));
end

bg_img = uint8(median(tt,3));

%%

f = figure(1);
clf;
set(f,'Position',[100,100,800,800]);
T = TrkFile.load(tracklet);
[tfhaspred,xy,tfocc] = T.getPTrkFrame(t1:t2);
idxall = find(all(tfhaspred,1));

idxmain = idxall(1);
ctr = sum(xy([ANTIDX,ABDIDX],:,:,:).*[.5,.5]',1);
ctr = permute(ctr,[2,3,4,1]);
tmid = round((t1+t2)/2);
tmidrel = tmid-t1+1;
idxmid = find(tfhaspred(tmidrel,:));

colormult = rand(size(ctr,3),1)*.5+.4;

clf;
imagesc(rfn(tmid),[0,255]);
hold on;
set(gca,'Position',[0,0,1,1]);
axis off;
colormap gray;

for i = 1:size(ctr,3),
  if ~(tfhaspred(tmidrel,i)),
    continue;
  end
  if i == idxmain,
    color = [.8,0,0];
  else
    color = [0,1,1]*colormult(i);
  end
  %plot(ctr(1,:,i),ctr(2,:,i),'-','color',color,'linewidth',3);
  plot(ctr(1,tmidrel,i),ctr(2,tmidrel,i),'wo','MarkerFaceColor',color);
end

%SaveFigLotsOfWays(1,'tracklet_mining_centroids',{'png','pdf'});

i = idxmain;
color = [.8,0,0];
ctrmain = ctr(:,:,idxmain);
plot(ctr(1,:,i),ctr(2,:,i),'-','color',color,'linewidth',3);


%SaveFigLotsOfWays(1,'tracklet_mining_same',{'png','pdf'});


for i = 1:size(ctr,3),
  if ~(tfhaspred(tmidrel,i)),
    continue;
  end
  if i == idxmain,
    color = [.8,0,0];
  else
    color = [0,1,1]*colormult(i);
  end
  plot(ctr(1,:,i),ctr(2,:,i),'-','color',color,'linewidth',3);
  %plot(ctr(1,tmidrel,i),ctr(2,tmidrel,i),'wo','MarkerFaceColor',color);
end
%SaveFigLotsOfWays(1,'tracklet_mining_different',{'png','pdf'});

%% find tracklet where we don't know

islater = T.startframes > T.endframes(idxmain);
idxlater = find(islater);
[~,order] = sort(T.startframes(idxlater));
nplot = 100;
idxother = idxlater(order(1:nplot));
tlater = T.startframes(idxother(end));

f = figure(2);
clf;
set(f,'Position',[100,100,800,800]);
image(repmat(rfn(tlater),[1,1,3]));
hold on;
set(gca,'Position',[0,0,1,1]);
axis off;
colormap jet;

t3 = tlater + 50;
timecolors = jet(t3-t1+1);

i = idxmain;
color = [.8,0,0];
%plot(ctrmain(1,:),ctrmain(2,:),'-','color',color,'linewidth',3);
scatter(ctrmain(1,:),ctrmain(2,:),[],(t1:t2)-t1,'.');
%h = PlotInterpColorLine(ctrmain(1,:),ctrmain(2,:),timecolors(1:t2-t1+1,:),[],'linewidth',3)


[tfhaspred,xy,tfocc] = T.getPTrkFrame(t2+1:t3);
ctr = sum(xy([ANTIDX,ABDIDX],:,:,:).*[.5,.5]',1);
ctr = permute(ctr,[2,3,4,1]);
tlaterrel = tlater - t2 + 2;


for i = 1:size(ctr,3),
  if ~(tfhaspred(tlaterrel,i)) || ~islater(i),
    continue;
  end
  if i == idxmain,
    color = [.8,0,0];
  else
    color = [1,0,1]*colormult(i);
  end
  scatter(ctr(1,:,i),ctr(2,:,i),[],(t2+1:t3)-t1,'.');
  %plot(ctr(1,:,i),ctr(2,:,i),'-','color',color,'linewidth',3);
  %plot(ctr(1,tlaterrel,i),ctr(2,tlaterrel,i),'wo','MarkerFaceColor',color);
  %plot(ctr(1,:,i),ctr(2,:,i),'-','color',color,'linewidth',3);
end

%% show long tracklets with assigned identity


t3 = t1 + 1000;

I = TrkFile.load(id_trk);
[tfhaspredtracklet,xytracklet,~] = T.getPTrkFrame(t1:t3);
ctrtracklet = sum(xytracklet([ANTIDX,ABDIDX],:,:,:).*[.5,.5]',1);
ctrtracklet = permute(ctrtracklet,[2,3,4,1]);
[tfhaspredid,xyid,~] = I.getPTrkFrame(t1:t3);
ctrid= sum(xyid([ANTIDX,ABDIDX],:,:,:).*[.5,.5]',1);
ctrid= permute(ctrid,[2,3,4,1]);

ntracklet = sum(tfhaspredtracklet,1);
idxlong = ntracklet >= 50;

dmatch = nan(size(tfhaspredtracklet));
match = nan(size(tfhaspredtracklet));
for t = t1:t3,
  trel = t - t1 + 1;
  idxtrackletcurr = find(tfhaspredtracklet(trel,:));
  idxidcurr = find(tfhaspredid(trel,:));
  ismatched = false(1,numel(idxtrackletcurr));
  for i = idxidcurr,
    idxfree = find(~ismatched);
    d = sqrt(sum(sum((xyid(:,:,trel,i)-xytracklet(:,:,trel,idxtrackletcurr(idxfree))).^2,1),2));
    [mind,j] = min(d);
%     if mind > 0,
%       continue;
%     end
    j = idxfree(j);
    match(trel,idxtrackletcurr(j)) = idxidcurr(i);
    dmatch(trel,idxtrackletcurr(j)) = mind;
    ismatched(j) = true;
  end
end

tmid = round((t1+t2)/2);
f = figure(3);
clf;
set(f,'Position',[100,100,800,800]);
imagesc(bg_img,[0,255]);
hold on;
set(gca,'Position',[0,0,1,1]);
axis off;
colormap gray;

colors = lines(size(tfhaspredid,2)-1);
colors = colors(randperm(size(colors,1)),:);
idmain = unique(match(~isnan(match(:,idxmain)),idxmain));
colors = [colors(1:idmain-1,:);[1,0,0];colors(idmain+1:end,:)];

% find a tracklet that is split
idxmatchmain = find(any(match==idmain,1));
% colormult1 = linspace(1,.5,numel(idxmatchmain));
% colormult1 = colormult1(randperm(numel(idxmatchmain)));
%for ii = 1:numel(idxmatchmain),
for i = 1:size(tfhaspredtracklet,1),
  %i = idxmatchmain(ii);
  trelcurr = find(tfhaspredtracklet(:,i));
  if isempty(trelcurr),
    continue;
  end
  id = unique(match(trelcurr,i));
  id = id(~isnan(id));
  if isempty(id),
    continue;
  end
  assert(numel(id)==1);
  color = colors(id,:)*colormult(i);
  if idxlong(i),
    plot(ctrtracklet(1,trelcurr,i),ctrtracklet(2,trelcurr,i),'-','color',color,'linewidth',2);
    plot(ctrtracklet(1,trelcurr([1,end]),i),ctrtracklet(2,trelcurr([1,end]),i),'wo','MarkerFaceColor',color);
    drawnow;
  else
  plot(ctrtracklet(1,trelcurr,i),ctrtracklet(2,trelcurr,i),'k-','linewidth',2);
  plot(ctrtracklet(1,trelcurr([1,end]),i),ctrtracklet(2,trelcurr([1,end]),i),'wo','MarkerFaceColor','k');

  end
end

%% Show all tracklets for a single animal based on GT. For this match the centers.

I = load(id_trk,'-mat');
F = load(fix_error_trx);

% select an animal and find it track
sel_f = 4; % 2 also seems to be ok. 1 and 3 are not great
sel_f_trx = F.trx(sel_f);
sel_f_ctr = ones(nfr,2)*nan;
st = sel_f_trx.firstframe;
en = sel_f_trx.endframe;
sel_f_ctr(st:en,1) = sel_f_trx.x;
sel_f_ctr(st:en,2) = sel_f_trx.y;

set(pts,'Visible','off');

for n = 1:numel(sel_trk)
  set(hl(n),'linewidth',1);
  sel_id = sel_trk(n);
  ctr = mean(T.pTrk{sel_id}(ht_pts,:,:),1);
  ctr = permute(ctr,[3,2,1]);
  sf = T.startframes(sel_id);
  en = T.endframes(sel_id);
  d = sqrt(sum( (sel_f_ctr(sf:en,:)-ctr).^2,2));
  md = nanmean(d);
  if md<0.2
    %fprintf('seeting')
    set(hl(n),'linewidth',5);
  end
  

end

saveas(f,[out_name '_single_tracklet.png'],'png');


