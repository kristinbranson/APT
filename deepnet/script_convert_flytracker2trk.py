import scipy.io as sio
# id_trk = '/groups/branson/home/kabram/temp/ar_id_dummy.trk';

## difficult social (27 flytracker traj) data -- look at fly social behavior google spreadsheet
mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/movie.ufmf';
fix_error_trx = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/fixedtrx_20230117T174500.mat';
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/registered_trx.mat';


## another social movie data (15 traj)
mov_file = '/groups/branson/bransonlab/from_tier2/fly_bubble/bubble_data/nochr_TrpA65F12_Unknown_RigB_20201212T163629/movie.ufmf'

ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629/registered_trx.mat'

## another 65F12 social movie -- flytracker 3

mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigC_20201216T155818/movie.ufmf'
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigC_20201216T155818/registered_trx.mat'


## fixerror fixed trajectory
mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/movie.ufmf';
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigA_20201212T163531/fixedtrx_20230117T174500.mat'

##
mov_file = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629//movie.ufmf'
ctrax = '/groups/branson/home/bransonk/behavioranalysis/code/MABe2022/data/nochr_TrpA65F12_Unknown_RigB_20201212T163629/fixed_trx.mat'

## roian's unmarked mice

mov_file = '/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/four_and_five_mice_recordings_210924/20210924_four_female_mice/20210924_four_female_mice_0.mjpg'
ctrax = '/groups/branson/home/kabram/temp/fixed_roian_id_trx_break_matv7.mat'

## setup for alice

id_trk = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone.trk'
npts = 17
hpts = range(6)
tpts = range(6,npts)


## setup for roian
id_trk = '/groups/branson/home/kabram/temp/20210924_four_female_mice_0_unlabeled_mice_grone_occluded_MA_Bottom_Up.trk'
npts= 4
hpts = [0,2]
tpts = [1,3]

##
import h5py
import TrkFile

C = h5py.File(ctrax,'r')
I = TrkFile.Trk(id_trk)


nC = C['trx']['x'].shape[0]
nI = I.ntargets

assert (nC < nI)

I.convert2dense()
I.pTrk = I.pTrk[...,:nC]
I.pTrkTag = I.pTrkTag[...,:nC]
I.pTrkTS = I.pTrkTS[...,:nC]
I.pTrkConf = I.pTrkConf[...,:nC]
I.pTrk[:] = I.defaultval
I.pTrkTag[:] = I.defaultval_dict['pTrkTag']
I.pTrkTS[:] = I.defaultval_dict['pTrkTS']
I.pTrkConf[:] = I.defaultval_dict['pTrkConf']
for n in range(nC):
    nlen = C[C['trx']['x'][n,0]].shape[0]
    x = C[C['trx']['x'][n,0]][()]
    y = C[C['trx']['y'][n,0]][()]
    a = C[C['trx']['a'][n,0]][()]
    theta = C[C['trx']['theta'][n,0]][()]

    head_y = 2 * a* np.sin(theta) + y;
    head_x = 2 * a* np.cos(theta) + x;
    tail_y = y - 2 * a * np.sin(theta);
    tail_x = x - 2 * a*np.cos(theta);

    curP = np.ones([npts,2,nlen])*np.nan;
    curP[hpts, 0,:] = head_x.T
    curP[hpts, 1,:] = head_y.T
    curP[tpts,0,:] = tail_x.T
    curP[tpts,1,:] = tail_y.T

    sf = int(C[C['trx']['firstframe'][n,0]][()][0,0]-1)
    ef = int(C[C['trx']['endframe'][n,0]][()][0,0])
    I.pTrk[:,:,sf:ef,n] = curP
    I.pTrkTS[:,sf:ef,n] = 1
    I.pTrkTag[:,sf:ef,n] = False
    I.pTrkConf[:,sf:ef,n]  = 1



##
I.save('/groups/branson/home/kabram/temp/ar_flytracker2_gt.trk',saveformat='tracklet')


I.save('/groups/branson/home/kabram/temp/ar_social_fly_65F12_gt.trk',saveformat='tracklet')

I.save('/groups/branson/home/kabram/temp/ar_flytracker3.trk',saveformat='tracklet')

I.save('/groups/branson/home/kabram/temp/20210924_four_female_mice_0_gt.trk',saveformat='tracklet')