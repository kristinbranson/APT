%% convert ctrax to trk

% id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone.trk';
% mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531//movie.ufmf';
% fix_error_trx = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/fixedtrx_20230117T174500.mat';
% ht_pts = [1,7];
% ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/registered_trx.mat';

mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf';
ctrax = '/groups/branson/home/bransonk/tracking/code/APT/data/FlyBubble/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie/movie_JAABA/trx.mat';
id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_grone.trk';

fix_error_trx = '/groups/branson/home/kabram/temp/fixed_id_trx_break.mat';
ht_pts = [0,6]+1;

npts = 17;
C = load(ctrax);
I = load(id_trk,'-mat');

nC = numel(C.trx);
nI = numel(I.pTrk);

assert(nC<nI);
%%
for n = 1:nC
  nlen = C.trx(n).nframes;
  x = C.trx(n).x;
  y = C.trx(n).y;
  a = C.trx(n).a;
  theta = C.trx(n).theta;

  head_y = 2*a.*sin(theta)+y;
  head_x = 2*a.*cos(theta)+x;
  tail_y = y-2*a.*sin(theta);
  tail_x = x-2*a.*cos(theta);

  curP = ones(npts,2,nlen);
  curP(:,1,:) = repmat(head_x(:)',[npts,1,1]);
  curP(:,2,:) = repmat(head_y(:)',[npts,1,1]);
  curP(ht_pts(2),1,:) = tail_x;
  curP(ht_pts(2),2,:) = tail_y;
  
  I.pTrk{n} = curP;
  I.pTrkTS{n} = ones(npts,nlen);
  I.pTrkTag{n} = false(npts,nlen);
  I.pTrkConf{n} = ones(npts,nlen);
  I.startframes(n) = int64(C.trx(n).firstframe);
  I.endframes(n) = int64(C.trx(n).endframe);


end

I.pTrk(nC+1:end) = [];
I.pTrkTS(nC+1:end) = [];
I.pTrkTag(nC+1:end) = [];
I.pTrkConf(nC+1:end) = [];
I.startframes(nC+1:end) = [];
I.endframes(nC+1:end) = [];
I.pTrkiTgt(nC+1:end) = [];

