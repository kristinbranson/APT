function trx = trk2trx(in_trk,out_trx,pts,varargin)


%in_trk = '/groups/branson/home/kabram/temp/a.trk';
%out_trx = '/groups/branson/home/kabram/temp/a_trx.mat';

%pts = [1 7];
[pxpermm] = myparse(varargin,'pxpermm',1);

trk = load(in_trk,'-mat');
x = {};
y = {};
theta = {};
a = {};
b = {};
x_mm = {};
y_mm = {};
a_mm = {};
b_mm = {};

ntrks = numel(trk.pTrk);
for ndx = 1:ntrks
  tt = trk.pTrk{ndx}(pts,:,:);
  tt_m = shiftdim(mean(tt,1),1);
  tt1 = shiftdim(tt(1,:,:),1);
  x{ndx} = tt_m(1,:);
  y{ndx} = tt_m(2,:);
  theta{ndx} = atan2(tt1(2,:)-tt_m(2,:),tt1(1,:)-tt_m(1,:));  
  dd = sqrt(sum( (tt(1,:,:)-tt(2,:,:)).^2,2));
  a{ndx} = dd(:)'/4;
  b{ndx}= dd(:)'/8;
  x_mm{ndx} = x{ndx}/pxpermm;
  y_mm{ndx} = y{ndx}/pxpermm;
  a_mm{ndx} = a{ndx}/pxpermm;
  b_mm{ndx} = b{ndx}/pxpermm;
end

trx = struct('x',x,'y',y,'theta',theta,...
      'x_mm',x_mm,'y_mm',y_mm,'theta_mm',theta,...
      'a',a,'b',b,'a_mm',a_mm,'b_mm',b_mm,...
      'firstframe',num2cell(double(trk.startframes)),...
      'endframe',num2cell(double(trk.endframes)),...
      'id',num2cell(double(trk.pTrkiTgt)),...
      'off',num2cell(double(1-trk.startframes)),...
      'pxpermm',pxpermm,...
      'nframes',num2cell(double(trk.endframes-trk.startframes+1)) ...
);
A = struct('trx',trx);
save(out_trx,'-struct','A');
