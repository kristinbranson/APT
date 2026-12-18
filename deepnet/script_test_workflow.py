td_od_lbl = '/groups/branson/home/leea30/pub/mktrnpack_newparams_20210728/td_od/20210728T224432_20210728T224432.lbl'
td_ht_lbl = '/groups/branson/home/leea30/pub/mktrnpack_newparams_20210728/td_ht/20210728T223632_20210728T223632.lbl'
bu_lbl = '/groups/branson/home/leea30/pub/mktrnpack_newparams_20210727/ma_bu/20210727T142937_20210727T142937.lbl'
sa_lbl = '/groups/branson/home/leea30/pub/mktrnpack_newparams_20210727/sa_trx/20210727T142140_20210727T142140.lbl'
# ttype = 'td_od'
# ttype = 'bu'
ttype = 'td_ht'
# ttype = 'sa'
# Training
from reuse import *
reload(apt)

cache_dir = '/nrs/branson/mayank/testing'
ntype2 = 'mdn_joint_fpn'
ex_params2 = {}
if ttype == 'td_od':
    clbl = td_od_lbl
    ntype = 'detect_mmdetect'
    ex_params = 'db_format \"coco\"'
    stage = 'multi'
elif ttype == 'td_ht':
    clbl = td_ht_lbl
    ntype = 'multi_mdn_joint_torch'
    ex_params = 'db_format \"coco\"'
    ex_params2 = 'trx_align_theta True'
    stage = 'multi'
elif ttype == 'bu':
    clbl = bu_lbl
    ntype = 'multi_mdn_joint_torch'
    ex_params = 'db_format \"coco\"'
    stage = 'None'
elif ttype == 'sa':
    clbl = sa_lbl
    ntype = 'mdn_joint_fpn'
    ex_params = ''
    stage = 'None'

trn_json = pathlib.Path(clbl).parent.joinpath('loc.json')

ctype = 'train'
# ctype = 'track'
if ctype=='train':
    cmd = f'{clbl}  -conf_params dl_steps 20 {ex_params} batch_size 1 -conf_params2 dl_steps 20 batch_size 1 {ex_params2} -json_trn_file {trn_json} -no_except -stage {stage} -type {ntype} -type2 {ntype2} -name test -cache /nrs/branson/mayank/testing train -use_cache'
else:
    if ttype =='sa':
        trx = '/groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/registered_trx.mat'
    else:
        trx = '/groups/branson/home/kabram/temp/a.trx'
    cmd = f'{clbl}  -conf_params dl_steps 20 {ex_params} batch_size 1 -conf_params2 dl_steps 20 batch_size 1 -json_trn_file {trn_json} -no_except -stage {stage} -type {ntype} -type2 {ntype2} -name test -cache /nrs/branson/mayank/testing track -mov /groups/branson/home/robiea/Projects_data/Labeler_APT/cx_GMR_SS00030_CsChr_RigC_20150826T144616/movie.ufmf -trx {trx} -out /groups/branson/home/kabram/temp/a.trk -end_frame 50'
apt.main(cmd.split())





##

