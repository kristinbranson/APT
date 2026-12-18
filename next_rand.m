function next_rand(lobj)

%%
i = randi(108000);
lobj.setFrame(i);
fprintf('%d\n',i);
tt = find(lobj.tracker.trkP.getPTrkFrame(i));
ti = randi(4);
if numel(tt)==4
  [~,qq] = lobj.tracker.trkP.getPTrkFT(i,tt);
  aq = mean(qq,1);
  aq = permute(aq,[4,2,1,3]);
  [~,oo] = sort(aq(:,2));
  sel = oo(ti);
  jid = lobj.tracker.trkVizer.iTrx2iTrxViz(tt(oo(ti)));
  lobj.tracker.trkVizer.tvtrx.updatePrimaryTrx(jid);
  lobj.tracker.trkVizer.tvtrx.trxSelectCbk(jid);

  pts = qq(:,:,1,sel);
  minx = max(0,min(pts(:,1))-100);
  maxx = min(2048,max(pts(:,1))+100);
  miny = max(0,min(pts(:,2))-100);
  maxy = min(2048,max(pts(:,2))+100);
  lobj.gdata.axes_all.XLim = [minx,maxx];
  lobj.gdata.axes_all.YLim = [miny,maxy];
else
  fprintf('different than 4. label animal %d\n',ti)
  lobj.gdata.axes_all.XLim = [0,2048];
  lobj.gdata.axes_all.YLim = [0,2048];
end
