%%
tt = testAPT();%'name','stephen');
tt.test_setup();
% params = {{'ROOT','DeepTrack','LEAP','leap_base_lr'},3e-5,...
%   {'ROOT','DeepTrack','MDN','mdn_base_lr'},3e-5,...
%   {'ROOT','DeepTrack','Unet','unet_base_lr'},3e-5,...
%   {'ROOT','DeepTrack','OpenPose','op_base_lr'},3e-5,...
%   {'ROOT','DeepTrack','GradientDescent','learning_rate_multiplier'},2,...
%   };
params = {};

nets = {'mdn','deeplabcut','openpose','unet','leap'};
for ndx = 1:numel(nets)
  tt.test_train('net_type',nets{ndx},'params',params);
end

%%

lObj = tt.lObj;
f = figure;
for ndx = 1:numel(lObj.movieFilesAll),
  [a,b,c,d] =get_readframe_fcn(lObj.movieFilesAll{ndx});
  kk = a(b-10);
  figure(f);
  imshow(kk);
  pause(0.2);
  if c>0, fclose(fid); end
end


%%
ff = fieldnames(A);
ff = {'deeplabcut','mdn','mdn_unet'};
res = {};
for ndx = 1:numel(ff)
  cc = A.(ff{ndx}){end};
  dd = sqrt(sum((cc.pred-cc.labels).^2,3));
  pp = prctile(dd,[90,95,97],1);
  res{ndx}= pp;
  ff{ndx}
  pp
  
end

%%
A = load('/groups/branson/home/kabram/flyMovies/hoghof/socialCsChr_JRC_SS36551_CsChrimson_RigB_20190910T160839/registered_trx.mat');
A.trx = A.trx(1:2);
for ndx = 1:numel(A.trx)
ff = fieldnames(A.trx(ndx));
for fndx = 1:numel(ff)
  if ndims(A.trx(ndx).(ff{fndx}))>1 && size(A.trx(ndx).(ff{fndx}),2)>400,
    A.trx(ndx).(ff{fndx}) = A.trx(ndx).(ff{fndx})(:,1:1000);
  end
end
  A.trx(ndx).nframes = 1000;
  A.trx(ndx).endframe= 1000;
  A.trx(ndx).dt = A.trx(ndx).dt(:,1:end-1);

end
A.timestamps = A.timestamps(1:1000);

%%


for ndx = 1:8,
  A = load(sprintf('/groups/branson/home/kabram/flyMovies/hoghof/short_social/perframe/st_ff_07_03_%d_ny8_nx4_ns12.mat',ndx))
  B = load(sprintf('/groups/branson/home/kabram/flyMovies/hoghof/short_social/perframe/st_ff_07_07_%d_ny8_nx8_ns12.mat',ndx))
figure; scatter(A.data{1},B.data{1})
end