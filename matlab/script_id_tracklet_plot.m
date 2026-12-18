mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf';
ctrax = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat';
%id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox.trk';
id_trk = '/groups/branson/home/kabram/temp/ar_id.trk';

fix_error_trx = '/groups/branson/home/kabram/temp/fixed_id_trx_break.mat';
ht_pts = [1,7];

tracklet = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox_tracklet.trk';

t1 = 7701;
t2 = 8000;
sel_t = round((t1+t2)/2);
out_name = '/groups/branson/home/kabram/temp/tracklet_plot';
%% get the background image
[rfn,nfr,fid,hinfo] = get_readframe_fcn(mov_file);
isz = [hinfo.nr,hinfo.nc];
tt = zeros([isz(1), isz(2), 100]);
for i = 1:200
  tt(:,:,i) = rfn(randi(nfr));
end

bg_img = uint8(median(tt,3));

%%

f = figure;
set(f,'Position',[100,100,800,800]);
imshow(bg_img);
hold on;
T = load(tracklet,'-mat');
sel_trk = find((T.startframes<=t2)&(T.endframes>=t1));

hl = [];
cc = lines(numel(sel_trk));
for n = 1:numel(sel_trk)
  ctr = mean(T.pTrk{sel_trk(n)}(ht_pts,:,:),1);
  ctr = permute(ctr,[3,2,1]);
  hl(end+1) = plot(ctr(:,1),ctr(:,2),'color',cc(n,:));
  scatter(ctr(1,1),ctr(1,2),20,cc(n,:),'filled','o')
  scatter(ctr(end,1),ctr(end,2),60,cc(n,:),'x')
end
saveas(f,[out_name '_base.png'],'png');
%%

overlap_trk = find((T.startframes<=sel_t)&(T.endframes>=sel_t));
pts = [];
for no = 1:numel(overlap_trk)  
  n = find(sel_trk==overlap_trk(no));
  set(hl(n),'linewidth',4)
  onn = overlap_trk(no);
  curfr_pts = T.pTrk{onn}(:,:,sel_t-T.startframes(onn)+1);
  curfr_pts = mean(curfr_pts(ht_pts,:));
  pts(end+1) = scatter(curfr_pts(1),curfr_pts(2),150,'k','filled','p');

end

saveas(f,[out_name '_overlap.png'],'png');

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


