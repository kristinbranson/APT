% script to compare id tracking to fix errored tracks
% use create_fixerror_trx.m to create trx file 
% to be used as input for fixerror. Note use fixerror from flytracker. My
% code has further speed ups.
% (/groups/branson/bransonlab/mayank/code/FlyTracker/tracking/CtraxJAABA/fixerrors)

%% Alice data -- mayank's GT

mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf';
%ctrax = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat';
ctrax = '/groups/branson/home/bransonk/tracking/code/APT/data/FlyBubble/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie/movie_JAABA/trx.mat';
%id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox.trk';
% id_trk = '/groups/branson/home/kabram/temp/ar_id.trk';
id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_grone.trk';

fix_error_trx = '/groups/branson/home/kabram/temp/fixed_id_trx_break.mat';
ht_pts = [1,7];

%% Alice data -- social flies kb's gt

% id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone.trk';
% id_trk = '/groups/branson/home/kabram/temp/ar_social_id_grone_70imsz.trk';
id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone.trk';
mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531//movie.ufmf';
fix_error_trx = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/fixedtrx_20230117T174500.mat';
ht_pts = [1,7];
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/registered_trx.mat';

%% Alice data -- social flies kb's gt --1 

%id_trk = '/groups/branson/home/kabram/temp/ar_flytracker2_idlinked.trk';
id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigB_20201212T163629_grone.trk';
mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629//movie.ufmf';
fix_error_trx = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629/fixed_trx.mat';
ht_pts = [1,7];
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629/registered_trx.mat';

%% roian mice
mov_file = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/four_and_five_mice_recordings_210924/20210924_four_female_mice/20210924_four_female_mice_0.mjpg';
id_trk = '/groups/branson/home/kabram/temp/20210924_four_female_mice_0_unlabeled_mice_grone_occluded_MA_Bottom_Up_motion_link.trk';

fix_error_trx = '/groups/branson/home/kabram/temp/fixed_roian_id_trx_break.mat';
ht_pts = [1,2];

%%

I = load(id_trk,'-mat');
F = load(fix_error_trx);

missed_cost = 50; 
thres = 15; % treat detections that are more than this in pixels apart as missed

% Find the centers for id track and gt tracks

efr = double(max(I.endframes));
nI = numel(I.endframes);
nF = numel(F.trx);

ctrs_I = ones(nI,efr,2)*nan;
for n = 1:nI
  if ndims(I.pTrk{n})<3, continue; end;
  c = mean(I.pTrk{n}(ht_pts,:,:),1);
  c = permute(c,[3,2,1]);
  sf = I.startframes(n);
  ef = I.endframes(n);
  ctrs_I(n,sf:ef,:) = c;
end

ctrs_F = ones(nF,efr,2)*nan;
for n = 1:nF
  sf = F.trx(n).firstframe;
  ef = F.trx(n).endframe;
  ctrs_F(n,sf:ef,1) = F.trx(n).x;
  ctrs_F(n,sf:ef,2) = F.trx(n).y;  
end


%% Find id trk closest for each GT trx and compute how many are missing

d = ones(nI,nF)*nan;
counts = ones(nI,nF)*nan;
for ff = 1:nF
  all_i = ones(nI,efr)*nan; 
  for ii = 1:nI

    cf = ctrs_F(ff,:,:);
    ci = ctrs_I(ii,:,:);
    dd = sqrt(sum( (ci-cf).^2,3));
    missed = isnan(ci(:,:,1)) & (~isnan(cf(:,:,1)));
    dd(missed) = missed_cost;
    curd = nansum(dd);
    d(ii,ff) = curd;
    all_i(ii,:) = dd;
    all_i(ii,missed) = inf;
  end
  [mval,ix] = min(all_i,[],1);
  for ii = 1:nI
    sel = all_i(ii,ix==ii);
    match = nnz(sel<thres);
    counts(ii,ff) = match;
  end
end

match_i = ones(nF,1)*nan;
count_i = ones(nF,1)*nan;
for ff =1:nF
  [cc,mm] = max(counts(:,ff));
  match_i(ff) = mm;
  count_i(ff) = cc;
end

missed = (sum(counts(:))-sum(count_i))/efr/nF;
fprintf('Accuracy: %.4f Missed: %.4f\n',mean(count_i)/efr,missed)
%% For alice's data compare flytracker to gt
% To use this run this instead of cell 3

C = load(ctrax);
efr = double(max([C.trx(:).endframe]));
nI = numel(C.trx);
nF = numel(F.trx);

ctrs_I = ones(nI,efr,2)*nan;
for n = 1:nI
  sf = C.trx(n).firstframe;
  ef = C.trx(n).endframe;
  ctrs_I(n,sf:ef,1) = C.trx(n).x;
  ctrs_I(n,sf:ef,2) = C.trx(n).y;  
end

ctrs_F = ones(nF,efr,2)*nan;
for n = 1:nF
  sf = F.trx(n).firstframe;
  ef = F.trx(n).endframe;
  ctrs_F(n,sf:ef,1) = F.trx(n).x;
  ctrs_F(n,sf:ef,2) = F.trx(n).y;  
end


%% Accuracy numbers

% Alice social GT 1
% ID Tracker
% Accuracy: 0.9969 Missed: 0.0015
% 
% FlyTracker
% Accuracy: 0.9789 Missed: 0.0203

% Alice Mayank GT
% ID Tracker
% Accuracy: 0.9986 Missed: 0.0003
%
% FLyTracker
% Accuracy: 0.9996 Missed: 0.0002

% Roian's Mice
% IDtracker
% Accuracy: 0.9942 Missed: 0.0024