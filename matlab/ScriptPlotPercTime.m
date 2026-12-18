%%

%gtfile = '/nrs/branson/mayank/apt_cache/alice_view0_time.mat';

exptype = 'FlyBubble';

%% parameters

nets = {'openpose','leap','deeplabcut','unet','mdn'};%,'cpropt','cprqck'};
nnets = numel(nets);
colors = [
  0         0.4470    0.7410
  0.4660    0.6740    0.1880
  0.8500    0.3250    0.0980
  0.9290    0.6940    0.1250
  0.4940    0.1840    0.5560
  0.3010    0.7450    0.9330
  0.6350    0.0780    0.1840
  ];

idxnet = [1 2 3 4 5];
nets = nets(idxnet);
colors = colors(idxnet,:);

switch exptype,
  case {'SHView0','SHView1'}
    if strcmp(exptype,'SHView0'),
      gtfile_trainsize = '/nrs/branson/mayank/apt_cache/stephen_view0_trainsize.mat';
      %gtfile_trainsize = '/groups/branson/bransonlab/apt/experiments/res/cprgt20190407/outputFINAL/stephen_view0_trainsize_withcpr.mat';
      gtfile_traintime = '/nrs/branson/mayank/apt_cache/stephen_view0_time.mat';
    else
      gtfile_trainsize = '/nrs/branson/mayank/apt_cache/stephen_view1_trainsize.mat';
      %gtfile_trainsize = '/groups/branson/bransonlab/apt/experiments/res/cprgt20190407/outputFINAL/stephen_view1_trainsize_withcpr.mat';
      gtfile_traintime = '/nrs/branson/mayank/apt_cache/stephen_view1_time.mat';
    end      
    gtdata = load(gtfile_trainsize);
    nlabels = size(gtdata.(nets{end}){end}.labels,1);
    conddata = struct;
    conddata.data_cond = ones(nlabels,1);
    conddata.label_cond = ones(nlabels,1);
    pttypes = {'1',1
      '2',2
      '3',3
      '4',4
      '5',5};
    labeltypes = {'all',1};
    datatypes = {'all',1};
    maxerr = 30;
    lblfile = '/groups/branson/home/bransonk/tracking/code/APT/sh_trn4523_gtcomplete_cacheddata_bestPrms20180920_retrain20180920T123534_withGTres_mdn20190214_skeledges.lbl';
    freezeInfo = struct;
    freezeInfo.iMov = 502;
    freezeInfo.iTgt = 1;
    freezeInfo.frm = 746;
    
    
  case 'FlyBubble'
    gtfile_trainsize = '/nrs/branson/mayank/apt_cache/alice_view0_trainsize.mat';
    %gtfile_trainsize = '/groups/branson/bransonlab/apt/experiments/res/cprgt20190407/outputFINAL/alice_view0_trainsize_withcpr.mat';
    gtfile_traintime = '/nrs/branson/mayank/apt_cache/alice_view0_time.mat';
    %gtfile_traintime = '/groups/branson/bransonlab/apt/experiments/res/cprgt20190407/outputFINAL/alice_view0_time_withcpr.mat';
    condinfofile = '/nrs/branson/mayank/apt_cache/multitarget_bubble/multitarget_bubble_expandedbehavior_20180425_condinfo.mat';
    conddata = load(condinfofile);

    pttypes = {'head',[1,2,3]
      'body',[4,5,6,7]
      'middle leg joint 1',[8,10]
      'middle leg joint 2',[9,11]
      'front leg tarsi',[12,17]
      'middle leg tarsi',[13,16]
      'back leg tarsi',[14,15]};
    labeltypes = {'moving',1
      'grooming',2
      'close',3
      'all',[1,2,3]};
%     datatypes = {'same fly',1
%       'same genotype',2
%       'different genotype',3
%       'all',[1,2,3]};
    datatypes = {
      'all',[1,2,3]};
    lblfile = '/groups/branson/home/bransonk/tracking/code/APT/multitarget_bubble_expandedbehavior_20180425_FxdErrs_OptoParams20181126_mdn20190214_skeledges.lbl';
    maxerr = 15;

end


% nets = {'openpose','deeplabcut','unet','mdn'};
% nnets = numel(nets);
% colors = [
%   0    0.4470    0.7410
%   0.8500    0.3250    0.0980
%   0.9290    0.6940    0.1250
%   0.4940    0.1840    0.5560
%   ];

minerr = 0;
maxerrplus = maxerr*1.05;

nbins = 60;
binedges = linspace(minerr,maxerr,nbins+1);
bincenters = (binedges(1:end-1)+binedges(2:end))/2;
prcs = [50,75,90,95,97];%,99];
markers = {'o','s','<','^','v','>'};
nprcs = numel(prcs);

colorfracprcs = linspace(1,.25,nprcs);
%binedges(end) = inf;

npttypes = size(pttypes,1);
nlabeltypes = size(labeltypes,1);
ndatatypes = size(datatypes,1);

plotstyle = 'prctiles';

%% compute stats for error as a function of training set size

gtdata = load(gtfile_trainsize);

%nets = fieldnames(gtdata);
npts = size(gtdata.mdn{1}.labels,2);

n_models = numel(gtdata.(nets{1}));
n_train = cellfun(@(x) x.model_timestamp,gtdata.mdn(2:end));

errfrac = nan([nbins,nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);
errprctiles = nan([nprcs,nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);
ndatapts = nan([nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);

for ndx = 1:nnets,
  for mndx = 2:n_models
    if numel(gtdata.(nets{ndx})) < mndx,
      break;
    end
    cur_data = gtdata.(nets{ndx}){mndx};
    preds = cur_data.pred;
    labels = cur_data.labels;
    assert(size(preds,3)==2);
    assert(size(labels,3)==2);
    
    for datai = 1:ndatatypes,
      dtis = datatypes{datai,2};
      for labeli = 1:nlabeltypes,
        ltis = labeltypes{labeli,2};
        idx = ismember(conddata.data_cond,dtis) & ismember(conddata.label_cond,ltis);
        for typei = 1:npttypes,
          ptis = pttypes{typei,2};
          if all(idx)
            % special case for SH/cpr whose computed GT output only has
            % 1149 rows instead of 1150 cause dumb
            dist = sqrt(sum( (preds(:,ptis,:)-labels(:,ptis,:)).^2,3)); 
          else
            dist = sqrt(sum( (preds(idx,ptis,:)-labels(idx,ptis,:)).^2,3));
          end
          counts = hist(dist(:),bincenters);
          ndatapts(ndx,mndx-1,typei,labeli,datai) = sum(counts);
          errfrac(:,ndx,mndx-1,typei,labeli,datai) = counts;
          errprctiles(:,ndx,mndx-1,typei,labeli,datai) = prctile(dist(:),prcs);
        end
      end
    end

  end
end

%% plot stats as a function of training set size - hist


offs = linspace(-.3,.3,nnets);
doff = offs(2)-offs(1);
dx = [-1,1,1,-1,-1]*doff/2;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  set(hfigs(datai),'Position',[10,10,2526,150+1004/4*nlabeltypes]);
  hax = createsubplots(nlabeltypes,npttypes,[[.025,.005];[.05,.005]]);
  hax = reshape(hax,[nlabeltypes,npttypes]);
  
  for labeli = 1:nlabeltypes,
  
    for pti = 1:npttypes,
  
      axes(hax(labeli,pti));
  
      hold on;

      maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
      
      h = gobjects(1,nnets);
      hprcs = gobjects(1,nprcs);
      for ndx = 1:nnets,
        for mndx = 2:n_models
          offx = mndx-1 + offs(ndx);
          if numel(gtdata.(nets{ndx})) < mndx,
            patch(offx+dx,minerr+maxerr*dy,[.7,.7,.7],'LineStyle','none');
            break;
          end
      
          for bini = 1:nbins,
            colorfrac = min(1,errfrac(bini,ndx,mndx-1,pti,labeli,datai)/maxfrac);
            if colorfrac == 0,
              continue;
            end
            patch(offx+dx,binedges(bini+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'LineStyle','none');
          end
          for prci = 1:nprcs,
            hprcs(prci) = plot(offx,min(maxerrplus,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)),'w','MarkerFaceColor',colors(ndx,:),'Marker',markers{prci});
          end
        end
        h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
      end
  
      set(gca,'XTick',1:n_models-1,'XTickLabels',num2str(n_train(:)));
  
      if pti == 1 && labeli == 1,
        legend([h,hprcs],[nets,arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
      end
      if labeli == nlabeltypes,
        xlabel('N. training examples');
      end
      if pti == 1,
        ylabel(labeltypes{labeli,1});
      end
      if labeli == 1,
        title(pttypes{pti,1},'FontWeight','normal');
      end
      set(gca,'XLim',[0,n_models],'YLim',[0,maxerrplus]);
      drawnow;
    end
    set(hax(:,2:end),'YTickLabel',{});
    set(hax(1:end-1,:),'XTickLabel',{});
    
  end
  set(hfigs(datai),'Name',datatypes{datai,1});
  set(hfigs(datai),'Renderer','painters');
  break
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.fig',datatypes{datai,1}),'compact');
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_TrainingSetSize_%s.svg',exptype,datatypes{datai,1}),'svg');

end

%% 
% for datai = 1:ndatatypes,
%   set(hfigs(datai),'Renderer','painters');
%   %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.fig',datatypes{datai,1}),'compact');
%   saveas(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.svg',datatypes{datai,1}),'svg');
% end
close all;

%% plot stats as a function of training set size - prctiles


offs = linspace(-.3,.3,nnets);
doff = offs(2)-offs(1);
dx = [-1,1,1,-1,-1]*doff/2;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  set(hfigs(datai),'Position',[10,10,2526/2,(150+1004/4*nlabeltypes)/2]);
  hax = createsubplots(nlabeltypes,npttypes,[[.025,.005];[.1,.005]]);
  hax = reshape(hax,[nlabeltypes,npttypes]);
  
  for labeli = 1:nlabeltypes,
  
    for pti = 1:npttypes,
  
      axes(hax(labeli,pti));
  
      hold on;

      maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
      
      h = gobjects(1,nnets);
      hprcs = gobjects(1,nprcs);
      for ndx = 1:nnets,
        for mndx = 2:n_models
          offx = mndx-1 + offs(ndx);
          if numel(gtdata.(nets{ndx})) < mndx,
            patch(offx+dx,minerr+maxerr*dy,[.7,.7,.7],'LineStyle','none');
            break;
          end
          
          
          for prci = nprcs:-1:1,
            colorfrac = colorfracprcs(prci);
            tmp = [0,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)];
            patch(offx+dx,tmp(1+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'EdgeColor',colors(ndx,:));
          end
      
        end
        if pti == 1 && labeli == 1,
          h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
        end
      end
  
      set(gca,'XTick',1:n_models-1,'XTickLabels',num2str(n_train(:)));
  
      if pti == 1 && labeli == 1,
        hprcs = gobjects(1,nprcs);
        for prci = 1:nprcs,
          hprcs(prci) = patch(nan(size(dx)),nan(size(dx)),[1,1,1]-colorfracprcs(prci),'EdgeColor','k');
        end
        legend([h,hprcs],[nets,arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
      end
      if labeli == nlabeltypes,
        xlabel('N. training examples');
      end
      if pti == 1,
        ylabel(labeltypes{labeli,1});
      end
      if labeli == 1,
        title(pttypes{pti,1},'FontWeight','normal');
      end
      set(gca,'XLim',[0,n_models],'YLim',[0,maxerrplus]);
      drawnow;
    end
    set(hax(:,2:end),'YTickLabel',{});
    set(hax(1:end-1,:),'XTickLabel',{});
    
  end
  set(hfigs(datai),'Name',datatypes{datai,1});
  set(hfigs(datai),'Renderer','painters');
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.fig',datatypes{datai,1}),'compact');
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_TrainingSetSize_Prctile_%s.svg',exptype,datatypes{datai,1}),'svg');
end

%%
gtdata = load(gtfile_traintime);

%nets = fieldnames(gtdata);
npts = size(gtdata.mdn{1}.labels,2);

n_models = 0;
for ndx = 1:nnets,
  n_models = max(n_models,numel(gtdata.(nets{ndx})));
end
train_time = nan(nnets,n_models-1);
for ndx = 1:nnets,
  ts = cellfun(@(x) x.model_timestamp,gtdata.(nets{ndx}));
  train_time(ndx,1:numel(ts)-1) = (ts(2:end)-ts(1))/3600;
end

errfrac = nan([nbins,nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);
errprctiles = nan([nprcs,nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);
ndatapts = nan([nnets,n_models-1,npttypes,nlabeltypes,ndatatypes]);

for ndx = 1:nnets,
  for mndx = 2:n_models
    if numel(gtdata.(nets{ndx})) < mndx,
      break;
    end
    cur_data = gtdata.(nets{ndx}){mndx};
    preds = cur_data.pred;
    labels = cur_data.labels;
    assert(size(preds,3)==2);
    assert(size(labels,3)==2);
   
    for datai = 1:ndatatypes,
      dtis = datatypes{datai,2};
      for labeli = 1:nlabeltypes,
        ltis = labeltypes{labeli,2};
        idx = ismember(conddata.data_cond,dtis) & ismember(conddata.label_cond,ltis);
        for typei = 1:npttypes,
          ptis = pttypes{typei,2};
          dist = sqrt(sum( (preds(idx,ptis,:)-labels(idx,ptis,:)).^2,3));
          counts = hist(dist(:),bincenters);
          ndatapts(ndx,mndx-1,typei,labeli,datai) = sum(counts);
          errfrac(:,ndx,mndx-1,typei,labeli,datai) = counts ;
          errprctiles(:,ndx,mndx-1,typei,labeli,datai) = prctile(dist(:),prcs);
        end
      end
    end

  end
end

%% plot stats as a function of training time


max_train_time = max(train_time(:));
%patchr = min(pdist(train_time(:)));
patchr = max_train_time /100;
dx = [-1,1,1,-1,-1]*patchr;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  
  set(hfigs(datai),'Position',[10,10,2526,150+1004/4*nlabeltypes]);
  %set(hfigs(datai),'Position',[10,10,2526,1154]);
  hax = createsubplots(nlabeltypes,npttypes,[[.025,.005];[.05,.005]]);
  hax = reshape(hax,[nlabeltypes,npttypes]);
  
  for labeli = 1:nlabeltypes,
  
    for pti = 1:npttypes,
  
      axes(hax(labeli,pti));
  
      hold on;

      maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
      
      h = gobjects(1,nnets);
      hprcs = gobjects(1,nprcs);
      for ndx = 1:nnets,
        for mndx = 2:n_models
          offx = train_time(ndx,mndx-1);
          if numel(gtdata.(nets{ndx})) < mndx,
            break;
          end
      
          for bini = 1:nbins,
            colorfrac = min(1,errfrac(bini,ndx,mndx-1,pti,labeli,datai)/maxfrac);
            if colorfrac == 0,
              continue;
            end
            patch(offx+dx,binedges(bini+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'LineStyle','none');
          end

        end
        if labeli == 1 && pti == 1,
          h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
        end
      end
      for ndx = 1:nnets,
        for mndx = 2:n_models
          offx = train_time(ndx,mndx-1);
          if numel(gtdata.(nets{ndx})) < mndx,
            break;
          end
          for prci = 1:nprcs,
            hprcs(prci) = plot(offx,min(maxerrplus,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)),'w','MarkerFaceColor',colors(ndx,:),'Marker',markers{prci});
          end
        end
      end
  
      %set(gca,'XTick',1:n_models-1,'XTickLabels',num2str(n_train(:)));
  
      if pti == 1 && labeli == 1,
        legend([h,hprcs],[nets,arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
      end
      if labeli == nlabeltypes,
        xlabel('Training time (h)');
      end
      if pti == 1,
        ylabel(labeltypes{labeli,1});
      end
      if labeli == 1,
        title(pttypes{pti,1},'FontWeight','normal');
      end
      set(gca,'XLim',[min(train_time(:))-3*patchr,max(train_time(:))+3*patchr],'YLim',[0,maxerrplus]);
      drawnow;
    end
    set(hax(:,2:end),'YTickLabel',{});
    set(hax(1:end-1,:),'XTickLabel',{});
    
  end
  set(hfigs(datai),'Name',datatypes{datai,1});
  
  set(hfigs(datai),'Renderer','painters');
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingTime_%s.fig',datatypes{datai,1}),'compact');
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_TrainingTime_%s.svg',exptype,datatypes{datai,1}),'svg');
end

%% 
% for datai = 1:ndatatypes,
%   set(hfigs(datai),'Renderer','painters');
%   %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingTime_%s.fig',datatypes{datai,1}),'compact');
%   saveas(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingTime_%s.svg',datatypes{datai,1}),'svg');
% end

close all;

%% plot stats as a function of training time -prctiles only


max_train_time = max(train_time(:));
%patchr = min(pdist(train_time(:)));
patchr = max_train_time /100;
dx = [-1,1,1,-1,-1]*patchr;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);
doplotnet = ~ismember(nets,{'cpropt','cprqck'});
doplotnet = ~ismember(nets,{'cprqck'});

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  
  set(hfigs(datai),'Position',[10,10,2526/2,(150+1004/4*nlabeltypes)/2]);
  %set(hfigs(datai),'Position',[10,10,2526,1154]);
  hax = createsubplots(nlabeltypes,npttypes,[[.025,.005];[.05,.005]]);
  hax = reshape(hax,[nlabeltypes,npttypes]);
  
  for labeli = 1:nlabeltypes,
  
    for pti = 1:npttypes,
  
      axes(hax(labeli,pti));
  
      hold on;

      maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
      
      h = gobjects(1,nnets);
      hprcs = gobjects(1,nprcs);
      for ndx = 1:nnets,
        if ~doplotnet(ndx),
          continue;
        end
          
        for mndx = 2:n_models
          offx = train_time(ndx,mndx-1);
          if numel(gtdata.(nets{ndx})) < mndx,
            break;
          end
          
          for prci = nprcs:-1:1,
            colorfrac = colorfracprcs(prci);
            tmp = [0,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)];
            patch(offx+dx,tmp(1+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'EdgeColor',colors(ndx,:));
          end
      
        end
        if labeli == 1 && pti == 1,
          h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
        end
      end
      %set(gca,'XTick',1:n_models-1,'XTickLabels',num2str(n_train(:)));
  
      if pti == 1 && labeli == 1,
        hprcs = gobjects(1,nprcs);
        for prci = 1:nprcs,
          hprcs(prci) = patch(nan(size(dx)),nan(size(dx)),[1,1,1]-colorfracprcs(prci),'EdgeColor','k');
        end
        legend([h(doplotnet),hprcs],[nets(doplotnet),arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
      end
      if labeli == nlabeltypes,
        xlabel('Training time (h)');
      end
      if pti == 1,
        ylabel(labeltypes{labeli,1});
      end
      if labeli == 1,
        title(pttypes{pti,1},'FontWeight','normal');
      end
      set(gca,'XLim',[min(train_time(:))-3*patchr,max(train_time(:))+3*patchr],'YLim',[0,maxerrplus]);
      drawnow;
    end
    set(hax(:,2:end),'YTickLabel',{});
    set(hax(1:end-1,:),'XTickLabel',{});
    
  end
  set(hfigs(datai),'Name',datatypes{datai,1});
  
  set(hfigs(datai),'Renderer','painters');
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingTime_%s.fig',datatypes{datai,1}),'compact');
  break;
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_TrainingTime_Prctiles_%s.svg',exptype,datatypes{datai,1}),'svg');
end


%% compute err again only for last entry

gtdata = load(gtfile_trainsize);

%nets = fieldnames(gtdata);
npts = size(gtdata.mdn{1}.labels,2);
errfrac = nan([nbins,nnets,1,npts,nlabeltypes,ndatatypes]);
errprctiles = nan([nprcs,nnets,1,npttypes,nlabeltypes,ndatatypes]);
errprctilespts = nan([nprcs,nnets,1,npts,nlabeltypes,ndatatypes]);
ndatapts = nan([nnets,1,npttypes,nlabeltypes,ndatatypes]);

plottype = 'prctiles';
prccolors = flipud(jet(100));
prccolors = prccolors(round(linspace(1,100,nprcs)),:);

for ndx = 1:nnets,
  mndx = numel(gtdata.(nets{ndx}));
  cur_data = gtdata.(nets{ndx}){mndx};
  preds = cur_data.pred;
  labels = cur_data.labels;
  assert(size(preds,3)==2);
  assert(size(labels,3)==2);
   
  for datai = 1:ndatatypes,
    dtis = datatypes{datai,2};
    for labeli = 1:nlabeltypes,
      ltis = labeltypes{labeli,2};
      idx = ismember(conddata.data_cond,dtis) & ismember(conddata.label_cond,ltis);
      for typei = 1:npttypes,
        %ptis = typei;
        ptis = pttypes{typei,2};
        if all(idx)
          % special case for SH/cpr whose computed GT output only has
          % 1149 rows instead of 1150 cause dumb
          disp(size(preds,1));
          dist = sqrt(sum( (preds(:,ptis,:)-labels(:,ptis,:)).^2,3));
        else
          dist = sqrt(sum( (preds(idx,ptis,:)-labels(idx,ptis,:)).^2,3));
        end
        counts = hist(dist(:),bincenters);
        ndatapts(ndx,1,typei,labeli,datai) = sum(counts);
        errfrac(:,ndx,1,typei,labeli,datai) = counts;
        errprctiles(:,ndx,1,typei,labeli,datai) = prctile(dist(:),prcs);
      end
      
      for pti=1:npts
        if all(idx)
          % special case for SH/cpr whose computed GT output only has
          % 1149 rows instead of 1150 cause dumb
          disp(size(preds,1));
          dist = sqrt(sum( (preds(:,pti,:)-labels(:,pti,:)).^2,3));
        else
          dist = sqrt(sum( (preds(idx,pti,:)-labels(idx,pti,:)).^2,3));
        end
        errprctilespts(:,ndx,1,pti,labeli,datai) = prctile(dist(:),prcs);        
      end
    end
  end
end

%% overlay percentile errors 

lObj = StartAPT;
lObj.projLoad(lblfile);

% nets = {'openpose','leap','deeplabcut','unet','mdn'};
% nnets = numel(nets);
% minerr = 0;
% maxerr = 50;
% nbins = 100;
% binedges = linspace(minerr,maxerr,nbins+1);
% bincenters = (binedges(1:end-1)+binedges(2:end))/2;
% prcs = [50,75,90,95,97,99];
% markers = {'o','s','d','^'};
%binedges(end) = inf;

switch exptype,
  case 'FlyBubble'
    freezeInfo = lObj.prevAxesModeInfo;
    lpos = lObj.labeledpos{freezeInfo.iMov}(:,:,freezeInfo.frm,freezeInfo.iTgt);
    if freezeInfo.isrotated,
      lpos = [lpos,ones(size(lpos,1),1)]*freezeInfo.A;
      lpos = lpos(:,1:2);
    end
  case {'SHView0','SHView1'},
    lObj.setMFT(freezeInfo.iMov,freezeInfo.frm,freezeInfo.iTgt);
    vwi = str2double(exptype(end))+1;
    freezeInfo.im = get(lObj.gdata.images_all(vwi),'CData');
    freezeInfo.xdata = get(lObj.gdata.images_all(vwi),'XData');
    freezeInfo.ydata = get(lObj.gdata.images_all(vwi),'YData');
    freezeInfo.isrotated = false;
    
    freezeInfo.axes_curr.XDir = get(lObj.gdata.axes_all(vwi),'XDir');
    freezeInfo.axes_curr.YDir = get(lObj.gdata.axes_all(vwi),'YDir');
    freezeInfo.axes_curr.XLim = get(lObj.gdata.axes_all(vwi),'XLim');
    freezeInfo.axes_curr.YLim = get(lObj.gdata.axes_all(vwi),'YLim');
    freezeInfo.axes_curr.CameraViewAngleMode = 'auto';
    lpos = lObj.labeledpos{freezeInfo.iMov}((vwi-1)*npts+(1:npts),:,freezeInfo.frm,freezeInfo.iTgt);
end

ptcolors = lObj.LabelPointColors;

clear hfigs;
for datai = 1:ndatatypes,
hfigs(datai) = figure;
clf;
set(hfigs(datai),'Position',[10,10,1580,150+830/4*nlabeltypes],'Renderer','painters','Name',datatypes{datai});

mndx = 2;
hax = createsubplots(nlabeltypes,nnets,[[.025,.005];[.05,.005]]);
hax = reshape(hax,[nlabeltypes,nnets]);

for labeli = 1:nlabeltypes,
for ndx = 1:nnets,
  axes(hax(labeli,ndx));
  imagesc(freezeInfo.xdata,freezeInfo.ydata,freezeInfo.im);
  axis image;
  colormap gray;
  box off;

  hold on;
  
  axcProps = freezeInfo.axes_curr;
  for prop=fieldnames(axcProps)',prop=prop{1}; %#ok<FXSET>
    set(gca,prop,axcProps.(prop));
  end
  
  if freezeInfo.isrotated,
    set(gca,'CameraUpVectorMode','auto');
  end
  
  clear h;
  circtheta = linspace(-pi,pi,20);
  xcirc = cos(circtheta);
  ycirc = sin(circtheta);
  for pti = 1:npts,
    if strcmpi(plottype,'prctiles'),
      %plot(lpos(pti,1),lpos(pti,2),'+','Color',ptcolors(pti,:));
      for prci = 1:nprcs,
        x = lpos(pti,1)+xcirc*errprctilespts(prci,ndx,mndx-1,pti,labeli,datai);
        y = lpos(pti,2)+ycirc*errprctilespts(prci,ndx,mndx-1,pti,labeli,datai);
        h(prci) = plot(x,y,'-','Color',prccolors(prci,:));
      end
    elseif strcmpi(plottype,'hist'),
      for bini = 1:nbins,
        fprintf(2,'Unchecked codepath. possible weirdness, maxfrac variable is indexed by pti but was outside pti loop, etc etc\n');
        maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
        colorfrac = min(1,errfrac(bini,ndx,mndx-1,pti,labeli,datai)/maxfrac);
        if colorfrac == 0,
          continue;
        end
        x = lpos(pti,1)+[binedges(bini)*xcirc,binedges(bini+1)*xcirc(end:-1:1)];
        y = lpos(pti,2)+[binedges(bini)*ycirc,binedges(bini+1)*ycirc(end:-1:1)];
        h(bini) = patch(x,y,ptcolors(pti,:),'LineStyle','none','FaceAlpha',colorfrac);
      end
    else
      error('not implemented');
    end
  end
  if labeli == 1,
    title(nets{ndx});
  end
  if labeli == 1 && ndx == 1 && strcmpi(plottype,'prctiles'),
    legend(h,num2str(prcs(:)));
  end
end
ylabel(hax(labeli,1),labeltypes{labeli});
end

switch lower(plottype),
  case 'hist',
    savekey = 'HistOnFly';
  case 'prctiles'
    savekey = 'PrctileOnFly';
end

%savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_%sOnFly_%s.fig',savekey,datatypes{datai,1}),'compact');
saveas(hfigs(datai),sprintf('%s_GTTrackingError_%sOnFly_%s.svg',exptype,savekey,datatypes{datai,1}),'svg');

end

%% compare algorithms per part

offs = linspace(-.3,.3,nnets);
doff = offs(2)-offs(1);
dx = [-1,1,1,-1,-1]*doff/2;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);
maxerrplus = maxerr*1.05;

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  set(hfigs(datai),'Position',[10,10,150+(2080-150)/4*nlabeltypes,520]);
  hax = createsubplots(1,nlabeltypes,[[.025,.005];[.05,.005]]);
  hax = reshape(hax,[1,nlabeltypes]);
  
  for labeli = 1:nlabeltypes,
    axes(hax(labeli));
    hold on;
  
    h = gobjects(1,nnets);
    for pti = 1:npttypes,
      maxfrac = max(max(max(errfrac(:,:,:,pti,labeli,datai))));
      
      hprcs = gobjects(1,nprcs);
      for ndx = 1:nnets,
        %mndx = numel(gtdata.(nets{ndx}));
        mndx = 2;
        offx = pti + offs(ndx);
        for bini = 1:nbins,
          colorfrac = min(1,errfrac(bini,ndx,mndx-1,pti,labeli,datai)/maxfrac);
          if colorfrac == 0,
            continue;
          end
          patch(offx+dx,binedges(bini+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'LineStyle','none');
        end
        for prci = 1:nprcs,
          hprcs(prci) = plot(offx,min(maxerrplus,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)),'w','MarkerFaceColor',colors(ndx,:),'Marker',markers{prci});
        end
        if pti == 1,
          h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
        end
      end
    end
    
    set(gca,'XTick',1:npttypes,'XTickLabels',pttypes,'XtickLabelRotation',45);
  
    if labeli == 1,
      legend([h,hprcs],[nets,arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
    end
    if labeli == 1,
      ylabel('Error (px)');
    end
    title(labeltypes{labeli,1},'FontWeight','normal');
    set(gca,'XLim',[0,npttypes+1],'YLim',[0,maxerrplus]);
    drawnow;
  end
  set(hax(2:end),'YTickLabel',{});
  
  set(hfigs(datai),'Name',datatypes{datai,1});
  set(hfigs(datai),'Renderer','painters');
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.fig',datatypes{datai,1}),'compact');
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_FinalHist_%s.svg',exptype,datatypes{datai,1}),'svg');

end

%% compare algorithms per part, only plot percentiles

offs = linspace(-.3,.3,nnets);
doff = offs(2)-offs(1);
dx = [-1,1,1,-1,-1]*doff/2;
dy = [0,0,1,1,0];

hfigs = gobjects(1,ndatatypes);
maxerrplus = maxerr*1.05;

for datai = ndatatypes:-1:1,

  hfigs(datai) = figure;
  clf;
  set(hfigs(datai),'Position',[10,10,150+(2080-150)/4*nlabeltypes/2,520/2]);
  hax = createsubplots(1,nlabeltypes,[[.05,.005];[.1,.005]]);
  hax = reshape(hax,[1,nlabeltypes]);
  
  for labeli = 1:nlabeltypes,
    axes(hax(labeli));
    hold on;
  
    h = gobjects(1,nnets);
    for pti = 1:npttypes,
      
      for ndx = 1:nnets,
        %mndx = numel(gtdata.(nets{ndx}));
        mndx = 2;
        offx = pti + offs(ndx);
        for prci = nprcs:-1:1,
          colorfrac = colorfracprcs(prci);
          tmp = [0,errprctiles(prci,ndx,mndx-1,pti,labeli,datai)];
          patch(offx+dx,tmp(1+dy),colors(ndx,:)*colorfrac + 1-colorfrac,'EdgeColor',colors(ndx,:));
        end
        if pti == 1 && labeli == 1,
          h(ndx) = patch(nan(size(dx)),nan(size(dx)),colors(ndx,:),'LineStyle','none');
        end
      end
    end
    
    set(gca,'XTick',1:npttypes,'XTickLabels',pttypes,'XtickLabelRotation',45);
  
    if labeli == 1,
      hprcs = gobjects(1,nprcs);
      for prci = 1:nprcs,
        hprcs(prci) = patch(nan(size(dx)),nan(size(dx)),[1,1,1]-colorfracprcs(prci),'EdgeColor','k');
      end
      legend([h,hprcs],[nets,arrayfun(@(x) sprintf('%d %%ile',x),prcs,'Uni',0)]);
    end
    if labeli == 1,
      ylabel('Error (px)');
    end
    title(labeltypes{labeli,1},'FontWeight','normal');
    set(gca,'XLim',[0,npttypes+1],'YLim',[0,maxerrplus]);
    drawnow;
  end
  set(hax(2:end),'YTickLabel',{});
  
  set(hfigs(datai),'Name',datatypes{datai,1});
  set(hfigs(datai),'Renderer','painters');
  %savefig(hfigs(datai),sprintf('FlyBubble_GTTrackingError_TrainingSetSize_%s.fig',datatypes{datai,1}),'compact');
  saveas(hfigs(datai),sprintf('%s_GTTrackingError_FinalPrctiles_%s.svg',exptype,datatypes{datai,1}),'svg');
end