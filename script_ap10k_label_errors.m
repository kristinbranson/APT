lbl_files = {'/groups/branson/home/kabram/APT_projects/ap10k.lbl','/groups/branson/home/kabram/APT_projects/ap36.lbl'};
sel_ndx = 1;
lbl_file = lbl_files{sel_ndx};

if sel_ndx==1
  n_err = 1;
else
  n_err = 2;
%  fig_pos = [200,200,800,500];
end
fig_pos =  [33    ,     300  ,      2357     ,    900];

%%

lobj = StartAPT(lbl_file);
err_table = label_outliers(lobj);


%%
occ = lobj.labels{1}.occ;
if sel_ndx==2
  occ = 1-occ;
  all_vis = find(sum(occ,1)==1);
  ex_sel = 14805; % correct example to show the labels
else
  all_vis = find(sum(occ,1)==0);
  ex_sel = 146;
end

n_sel = 5;
ex_plot = 3;

im_sz = 256;
skel = lobj.skeletonEdges;

movr = get_readframe_fcn(lobj.movieFilesAll{1});
ex_im = movr(ex_sel);
f = figure('Position',fig_pos);
h = subplots(numel(n_err)+1,n_sel);
imshow(ex_im,'Parent',h(1,ex_plot));
hold(h(1,ex_plot),'on');
ex_ndx = find(lobj.labels{1}.frm==ex_sel);
ex_pts = reshape(lobj.labels{1}.p(:,ex_ndx),[],2);
for ee = 1:size(skel,1)
  p = [skel(ee,1) skel(ee,2)]; 
  plot(ex_pts(p,1), ex_pts(p,2),'r','Parent',h(1,ex_plot))
end
for pndx = 1:size(ex_pts,1)
  text(ex_pts(pndx,1)+5,ex_pts(pndx,2)+5,sprintf('%d',pndx),'Parent',h(1,ex_plot),'Color','y','FontSize',16,'FontWeight','bold');
end
title(h(1,ex_plot),'Example Label');
hold(h(1,ex_plot),'off');

for ii = 1:n_sel
  if ii==ex_plot, continue; end
  set(h(1,ii),'Visible','off')
end
%
for ndx = 1:numel(n_err)
[~,ondx] = sort(err_table{n_err(ndx)}.Susp,'descend');
if sel_ndx==1 && ndx==1 
  ondx = [6,29,11,25,9];
end
for ii = 1:n_sel
  if ii > numel(ondx)
    set(h(ndx+1,ii),'Visible','off');
    break
  end
  tndx = ondx(ii);
  fr = err_table{n_err(ndx)}.Frm(tndx);
  im = movr(fr);
  imshow(im,'Parent',h(ndx+1,ii));
  hold(h(ndx+1,ii),'on');
  fndx = find(lobj.labels{1}.frm==fr);
  pts = reshape(lobj.labels{1}.p(:,fndx),[],2);
  pts = min(pts,im_sz-20);
  pts = max(pts,20);
  if n_err(ndx)==1
    tr = err_table{1}.Triad(tndx,:);
    scatter(pts(tr,1),pts(tr,2),25,'r','filled','Parent',h(ndx+1,ii));
  else
    tr = err_table{2}.Segment(tndx,:);
    scatter(pts(tr,1),pts(tr,2),25,'r','filled','Parent',h(ndx+1,ii));
  end
  for tndx = tr(:)'
    text(pts(tndx,1)+5,pts(tndx,2),sprintf('%d',tndx),'Parent',h(ndx+1,ii),'Color','y','FontSize',16,'FontWeight','bold');
  end
  hold(h(ndx+1,ii),'off');

end
if n_err(ndx)==1
  ylabel('Angle Outlier','Parent',h(2,1));
else
  ylabel('Length Outlier','Parent',h(3,1));  
end
end

%
axis(h,'off');
