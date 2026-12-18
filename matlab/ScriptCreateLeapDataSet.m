imfile = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/dsets_2018-05-03_cluster-sampled.k=10,n=150.h5';
locsfile = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/dsets_2018-05-03_cluster-sampled.k=10,n=150.labels.mat';
gtfile = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/gt_data.mat';

ims = h5read(imfile,'/box');
L = load(locsfile);
locs = L.positions;
G = load(gtfile);
gtims = G.box_test;
gtlocs = G.positions_test;

%% Create the video
outvid = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/leap_vid.avi';
vidobj = VideoWriter(outvid,'Uncompressed AVI');

open(vidobj);

for ndx = 1:size(ims,4)
  writeVideo(vidobj,ims(:,:,1,ndx));
end

close(vidobj);

%% GT Vid
outvid = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/leap_vid_gt.avi';
vidobj = VideoWriter(outvid,'Uncompressed AVI');

open(vidobj);

for ndx = 1:size(gtims,4)
  writeVideo(vidobj,gtims(:,:,1,ndx));
end

close(vidobj);

%% Create an APT project with the above movie.

%% Add the labels.
lbl_file = '/groups/branson/bransonlab/mayank/apt_expts/leap_data/leap_dset_gt.lbl';
Q = loadLbl(lbl_file);
dd = SparseLabelArray.create(locs,'nan');
Q.labeledpos{1} = dd;
dd = SparseLabelArray.create(gtlocs,'nan');
Q.labeledposGT{1} = dd;
save(lbl_file,'-struct','Q');

%% create the stripped label file

% load the above lbl file into APT, select MDN tracker
% open and apply the set the tracking params gui
t = lobj.tracker;
s0 = t.trnCreateStrippedLbl;
save('/groups/branson/bransonlab/mayank/apt_expts/leap_data/leap_dset_gt_stripped.lbl','struct','s0');
