% A = loadLbl('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/multitarget_bubble_20200811.lbl');
A = loadLbl('/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/multitarget_bubble_courtship_20200811_20210203.lbl');

%%
mov = {};
frm = [];
tgt = [];
p = zeros([0,4]);
pTrx = zeros([0,2]);
thetaTrx = [];
aTrx = [];
bTrx = [];
tfocc = zeros([0,2]);
pts = zeros([0,2]);
nmov = size(A.movieFilesAll,1);

ts = now;
dd = A.projMacros.dataroot;
movs = {};
for ndx = 1:nmov
  ll = SparseLabelArray.full(A.labeledpos{ndx,1});
  mov_file = strrep(A.movieFilesAll{ndx},'$dataroot',dd);
  movs{end+1} = mov_file;
  mov_dir = fileparts(mov_file);
  trx_file = strrep(A.trxFilesAll{ndx},'$movdir',mov_dir);
  trx = load(trx_file);
  trx = trx.trx;
  lframes = find( ~all(all(all(isnan(ll),1),2),4));
  for curfr = lframes(:)'
    for tg = 1:size(trx,2)
      if (trx(tg).firstframe(1)> curfr) || (trx(tg).endframe<curfr),
        continue;
      end
      tndx = curfr + trx(tg).off;
      mov{end+1} = mov_file;
      frm(end+1) = curfr;
      tgt(end+1) = tg;
      thetaTrx(end+1) = trx(tg).theta(tndx);
      aTrx(end+1) = trx(tg).a(tndx);
      bTrx(end+1) = trx(tg).b(tndx);
      pTrx(end+1,:) = [trx(tg).x(tndx),trx(tg).y(tndx)];
      pts(end+1,:) = ones([1,2])*ts;
      tfocc(end+1,:) = zeros([1,2]);
      
      theta = trx(tg).theta(tndx);
      aa = trx(tg).a(tndx);
      bb = trx(tg).b(tndx);
      xx = trx(tg).x(tndx);
      yy =trx(tg).y(tndx);
      
      T = [1,0,0
        0,1,0
        xx,yy,1];

      R = [cos(theta+pi/2),sin(theta+pi/2),0
        -sin(theta+pi/2),cos(theta+pi/2),0
        0,0,1];

      Q = R*T;
      hh = [0 -aa*2 1; 0 aa*2 1];
      cur_pt = hh*Q;
      cur_pt = cur_pt(:,1:2);
      p(end+1,:) = cur_pt(:);
    end
  end
  
  
end

%%
out_file = '/groups/branson/home/kabram/temp/multitarget_bubble_20200811_labels_ht.mat';
C =load('/groups/branson/home/kabram/temp/multitarget_bubble_20200811_labels.mat') ;
tblLbls = table(mov',frm',tgt',p,pts,tfocc>0.5,pTrx,thetaTrx',aTrx',bTrx','VariableNames',C.tblLbls.Properties.VariableNames);
save(out_file,'tblLbls');

%%

out_file = '/groups/branson/home/kabram/temp/alice_ma_mov_list.txt';
ff = fopen(out_file,'w');
for ndx = 1:numel(movs)
  fprintf(ff,'%s\n',movs{ndx});
end
fclose(ff);