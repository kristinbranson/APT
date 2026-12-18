% fix error

%% alice data
mov_file = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf';
ctrax = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat';
%id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox.trk';
id_trk = '/groups/branson/home/kabram/temp/ar_id.trk';
trk = id_trk;
out_trx = '~/temp/id_trx.mat';
C = load(ctrax);
pxpermm = C.trx(1).pxpermm;
dt = C.trx(1).dt(1);
trk2trx(id_trk,out_trx,[1,7],'pxpermm',pxpermm);
add_dt = false;

out_trx_final = '~/temp/id_trx_break.mat';
out_trx_link = '~/temp/id_trx_linked.mat';
fix_error_out = '~/temp/fixed_id_trx_linked.mat';

%% roian mice
mov_file = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/four_and_five_mice_recordings_210924/20210924_four_female_mice/20210924_four_female_mice_0.mjpg';
%ctrax = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat';
%id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/cx_GMR_SS00030_CsChr_RigC_20150826T144616_bbox.trk';
id_trk = '/groups/branson/home/kabram/temp/20210924_four_female_mice_0_unlabeled_mice_grone_occluded_MA_Bottom_Up.trk';
trk = id_trk;
out_trx = '~/temp/roian_id_trx.mat';
pxpermm = 1;
dt = 1/30;
trk2trx(id_trk,out_trx,[1,2],'pxpermm',pxpermm);
add_dt = false;

out_trx_final = '~/temp/roian_id_trx_break.mat';
fix_error_out = '~/temp/fixed_roian_id_trx_break.mat';


%%
J = load(out_trx);

K = {};
arr_flds = {'x','y','theta','x_mm','y_mm','theta_mm',...
  'a','b','a_mm','b_mm'};
count = 1;
for ndx = 1:numel(J.trx)
  [aa,bb] = get_interval_ends(~isnan(J.trx(ndx).x));
  for ix = 1:numel(aa)
    ss = aa(ix);
    ee = bb(ix)-1;
    curt = struct;
    inn = J.trx(ndx);
    
    for fndx = 1:numel(arr_flds)
      ff = arr_flds{fndx};
      curt.(ff) = inn.(ff)(ss:ee);
    end
    curt.firstframe = ss -J.trx(ndx).off;
    curt.endframe = ee -J.trx(ndx).off;
    curt.off = 1-curt.firstframe;
    curt.id = count;
    count  = count+1;
    curt.nframes = ee-ss+1;
    curt.pxpermm = pxpermm;
    K{end+1}  = curt;
  end
  
end

trx = cell2mat(K);
J_out = struct;
J_out.trx = trx;

save(out_trx_final,'-struct','J_out');


%% quickly link tracks

temp_file = '~/temp/match_out_temp.mat';
start_ndx = 1;
matches = [];

if exist(temp_file,'file')
  res = questdlg('restart?');
  if strcmpi(res,'Yes')
    S = load(temp_file);
    start_ndx = S.done_ndx+1;
    matches = S.matches;
  end
end

max_int = 10;
box_mult = 2;
nextra = 2;
[~,bb] =fileparts(fileparts(mov_file));
save_file = sprintf('~/temp/match_out_%s.mat',bb);

f = figure(8);
set(f,'Units','Normalized');
set(f,'Position',[0.1,0.4,0.8,0.5]);
trx = J_out.trx;
rfn = get_readframe_fcn(mov_file);

all_a = zeros(1,0);
for ndx = 1:numel(J_out.trx)
 all_a(1,end+1:end+J_out.trx(ndx).nframes) = J_out.trx(ndx).a;
end

animal_sz = median(all_a)*4;

sf = [J_out.trx(:).firstframe];
ef = [J_out.trx(:).endframe];
n_matches = 0;
for ndx = 1:numel(J_out.trx)
  if sf(ndx)==1; continue; end
  close_deaths = find( ((ef-sf(ndx))<0) & ((ef-sf(ndx))>-10));
  if isempty(close_deaths); continue; end
  
  valid_deaths = [];
  xb = trx(ndx).x(1);
  yb = trx(ndx).y(1);
  for cndx=1:numel(close_deaths)
    dndx = close_deaths(cndx);
    xd = trx(dndx).x(end);
    yd = trx(dndx).y(end);
    dd = sqrt(sum( (xb-xd)^2 + (yb-yd)^2));
    if dd < box_mult*animal_sz
      valid_deaths(end+1)=dndx;
    end
  end
  if isempty(valid_deaths), continue; end
  if numel(valid_deaths)>1
    dndx = argmax(sf(valid_deaths));
    valid_deaths = valid_deaths(dndx);
  end
  n_matches = n_matches + 1;
end

fprintf('Total possible connects %d\n',n_matches);

for ndx = start_ndx:numel(J_out.trx)
  if sf(ndx)==1; continue; end
  close_deaths = find( ((ef-sf(ndx))<0) & ((ef-sf(ndx))>-10));
  if isempty(close_deaths); continue; end
  
  valid_deaths = [];
  xb = trx(ndx).x(1);
  yb = trx(ndx).y(1);
  for cndx=1:numel(close_deaths)
    dndx = close_deaths(cndx);
    xd = trx(dndx).x(end);
    yd = trx(dndx).y(end);
    dd = sqrt(sum( (xb-xd)^2 + (yb-yd)^2));
    if dd < box_mult*animal_sz
      valid_deaths(end+1)=dndx;
    end
  end
  if isempty(valid_deaths), continue; end
  if numel(valid_deaths)>1
    dndx = argmax(sf(valid_deaths));
    valid_deaths = valid_deaths(dndx);
  end
 % matches(end+1) = ndx;

%
  figure(f);
  dframe = ef(valid_deaths);
  sframe = sf(ndx);
  nfr = sframe-dframe+1;
  hsz = box_mult*animal_sz;
  for ix = 1:(nfr+2*nextra)
    ax = subplot(1,nfr+2*nextra,ix);
    frm = ix+dframe-nextra-1;
    jj = rfn(frm);
    crop_im = padgrab2d(jj(:,:,1),0,...
      round(yb-box_mult*animal_sz),...
      round(yb+box_mult*animal_sz),...
      round(xb-box_mult*animal_sz),...
      round(xb+box_mult*animal_sz));
    imshow(crop_im,'Parent',ax);
    hold on;
    if ix<=(nextra+1)
      fr = trx(valid_deaths).nframes - nextra + ix -1;
      if fr>0
        h = plot([NaN,NaN],[NaN,NaN],'b');
        set(h,'linewidth',2);
        theta = trx(valid_deaths).theta(fr);
        a = trx(valid_deaths).a(fr)*2;
        b = trx(valid_deaths).b(fr)*2;
        x = trx(valid_deaths).x(fr)-xb+hsz;
        y = trx(valid_deaths).y(fr)-yb+hsz;
        updateellipse(h,x,y,theta,a,b);
      end
    elseif ix>=(nfr+nextra)
      fr = ix-nfr-nextra+1;
      if fr<=trx(ndx).nframes
        h = plot([NaN,NaN],[NaN,NaN],'r');
        set(h,'linewidth',2);
        theta = trx(ndx).theta(fr);
        a = trx(ndx).a(fr)*2;
        b = trx(ndx).b(fr)*2;
        x = trx(ndx).x(fr)-xb+hsz;
        y = trx(ndx).y(fr)-yb+hsz;
        updateellipse(h,x,y,theta,a,b);
      end
    end
    hold off
    title(sprintf('%d',frm));
  end
  pos = get(f,'Position');
  if size(matches,1)>0
    res_str = sprintf('Prev match %d %d.\n Connect %d',matches(end,1),matches(end,2),ndx);
  else
    res_str = sprintf('Connect %d',ndx);
  end
  res = mvdlg(res_str,'Connect',[0.45,0.3,0.1,0.1]);
  if strcmp(res,'Yes')
    if nnz(matches(:,2) ==valid_deaths)>0
      warndlg('The tracklet has been previously connected. Deleting older one and not adding current one');
      jdx = find(matches(:,2)==valid_deaths);
      matches(jdx,:)=[];
    else
      matches(end+1,:) = [ndx,valid_deaths];
    end
  end
  S = struct;
  S.matches = matches;
  S.done_ndx = ndx;
  save(temp_file,'-struct','S');
end

save(save_file,'matches','mov_file','id_trk','out_trx','J_out');

%% Join using interpolation

J_out_l = J_out;
trx = J_out_l.trx;
sf = [J_out.trx(:).firstframe];
ef = [J_out.trx(:).endframe];
[sf_sort, ndx_sort] = sort(sf,'descend');
done = false(1,size(matches,1));

arr_flds = {'x','y','theta','x_mm','y_mm','theta_mm',...
  'a','b','a_mm','b_mm'};

gaps = [];
for ndx = 1:numel(sf_sort)
  curn = ndx_sort(ndx);
  if nnz(curn==matches(:,1))==0, continue; end
  mndx = find(curn==matches(:,1));
  
  death_ndx = matches(mndx,2);
  dframe = J_out_l.trx(death_ndx).endframe;
  sframe = J_out_l.trx(curn).firstframe;
  npad = sframe-dframe-1;
  gaps(end+1,:) = [curn,npad,mndx,death_ndx,dframe,sframe];
  nnew = J_out_l.trx(curn).nframes;
  
  if npad>0
    for fndx = 1:numel(arr_flds)
      f = arr_flds{fndx};
      vals = linspace(J_out_l.trx(death_ndx).(f)(end),...
        J_out_l.trx(curn).(f)(1),npad+2);
      J_out_l.trx(death_ndx).(f)(end+1:end+npad) = ...
        vals(2:end-1);
    end
  end  
  for fndx = 1:numel(arr_flds)
    f = arr_flds{fndx};
    J_out_l.trx(death_ndx).(f)(end+1:end+nnew) = ...
      J_out_l.trx(curn).(f);
  end
  J_out_l.trx(death_ndx).nframes = numel(J_out_l.trx(death_ndx).x);
  J_out_l.trx(death_ndx).endframe = J_out_l.trx(curn).endframe;
end


%%
J_out_l.trx(matches(:,1)) = [];
for ndx = 1:numel(J_out_l.trx)
  J_out_l.trx(ndx).id = ndx;
  if add_dt
    J_out_l.trx(ndx).dt = dt*ones(1,J_out_l.trx(ndx).nframes-1);
  end

end
save(out_trx_link,'-struct','J_out_l');

%% add dt to J_out


for ndx = 1:numel(J_out.trx)
  J_out.trx(ndx).dt = dt*ones(1,J_out.trx(ndx).nframes-1);

end
save('~/temp/t2/id_trx_break.mat','-struct','J_out');