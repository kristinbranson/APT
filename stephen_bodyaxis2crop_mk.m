A = load('/groups/branson//bransonlab/apt/experiments/data/sh_trn4523_gtcomplete_cacheddata_bestPrms20180920_retrain20180920T123534_withGTres.lbl','-mat');

%%
ff = fopen('/groups/branson/bransonlab/mayank/stephen_copy/fly2BodyAxis_lookupTable_Ben.csv','r');
z = textscan(ff,'%d,%s',100000);
cc1 = zeros(0,4);
cc2 = zeros(0,4);
body_labels = zeros(0,20,2);
fly_num_all = zeros(0,1);
for mndx = 1:size(A.movieFilesAll,1)
  x = strsplit(A.movieFilesAll{mndx,1},'/');
  [a b c d e] = regexp(x{end - 2},'fly_*(\d+)*');
 fly_str = e{1}{1};
 fly_num = str2double(fly_str);
 fndx = find(z{1}==fly_num);
 if isempty(fndx),
   fprintf('Body axis label file doesnt exist for %d\n',fly_num);
   continue;
 end
 
 lbl_file = z{2}{fndx};
 B = load(lbl_file,'-mat');
  cc1(end+1,:) = A.movieFilesAllCropInfo{mndx,1}(1).roi;
  cc2(end+1,:) = A.movieFilesAllCropInfo{mndx,1}(2).roi;
  if isstruct(B.labeledpos{1})
    g = SparseLabelArray.full(B.labeledpos{1});
  else
    g = B.labeledpos{1};
  end
  body_labels(end+1,:,:) =g(:,:,1);
  fly_num_all(end+1) = fly_num;
 
end

fclose(ff);
%%
reg = {};
for v = 1:2
  for ndx = 1:2
    x = body_labels(:,6 + 10*(v-1),ndx);
    if v == 1
      y = cc1(:, 1 + (ndx-1)*2);
    else
      y = cc2(:, 1 + (ndx-1)*2);      
    end
    
    rem = (y<1.5);
    if ndx ==1 && v == 1
      rem = rem | (abs(x-300)<1.5);
      rem = rem | (abs(x-209)<1) & (abs(y-122)<1);
    end
    
    x = x(~rem);
%     x = [ones(size(x)) x];
    y = y(~rem);
    
    b = fitlm(x,y,'RobustOpts','on');
    reg{v,ndx} = b.Coefficients.Estimate;
  end
end
%%

f = figure('position',[995         690        1136         804]);
h = subplots(2,2,0.1);
g = h(:);
for v = 1:2
  for ndx = 1:2
    if v == 1
      cc = cc1;
    else
      cc = cc2;
    end
    curx = body_labels(:,6 + 10*(v-1),ndx);
    cury = cc(:,1 + (ndx-1)*2);
    r = reg{v,ndx};
    ssx = max(min(curx),-r(1)/r(2));
    eex = max(curx);
    ssy = r(1) + r(2)*ssx;
    eey = r(1) + r(2)*eex;
    axes(h(ndx,v));
    scatter(curx,cury,90,'.','parent',h(ndx,v));
    hold on;
    plot([ssx eex],[ssy eey],'parent',h(ndx,v))
    hold off;
    axis('equal')
  end
end
axes(h(1,1));
xlabel('x location of neck')
ylabel('left location of Allens crop')
title('View 1')
axes(h(2,1));
xlabel('y location of neck')
ylabel('top location of Allens crop')
axes(h(1,2));
xlabel('x location of neck')
title('View 2')
axes(h(2,2));
xlabel('y location of neck')


%% compare with pythons

B = load('/groups/branson/bransonlab/mayank/stephen_copy/auto_crop_locs');
f = figure('position',[995         690        1136         804]);
h = subplots(2,2,0.1);
g = h(:);

for view = 1:2
  for ccndx = 1:2
    p_locs = [];
    a_locs = [];
    if view == 1
      cc = cc1;
    else
      cc = cc2;
    end
    for ndx = 1:size(B.flynum,2)
      flyn = B.flynum{1,ndx};
      mndx = find(fly_num_all == flyn,1);
      if isempty(mndx)
        fprintf('No mat data for %d\n',mndx);
      end
      p_locs(end+1) = B.crop_locs{view,ndx, 2*ccndx-1};
      a_locs(end+1) = cc(mndx, 2*ccndx-1);
      
    end
    scatter(p_locs,a_locs,90,'.','parent',h(ccndx,view));
    axes(h(ccndx,view))
    hold on;
    plot([min(p_locs),max(p_locs)],[min(p_locs),max(p_locs)],'parent',h(ccndx,view));
    hold off;
    axis('equal')
  end
end
