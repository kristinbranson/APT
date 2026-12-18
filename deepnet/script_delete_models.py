# script to delete all but but last training model.

import glob
import os
import sys
import re
alldirs = glob.glob('/nrs/branson/mayank/apt_cache/multitarget_bubble/mdn/view_0/alice_randsplit_round_*')
proj_name = 'multitarget_bubble'
for bdir in alldirs:
    ext = '.index'
    tfiles = glob.glob(os.path.join(bdir,'*traindata'))
    for tf in tfiles:
        cur_n = os.path.split(tf)[1]
        if not cur_n.startswith(proj_name):
            continue
        cur_n = cur_n.replace(proj_name + '_','')
        cur_n = cur_n.replace('_traindata', '')
        models = glob.glob(os.path.join(bdir,cur_n + '-[0-9]*'))
        models.sort(key=os.path.getmtime)
        models = [f for f in models if os.path.splitext(f)[1] in ['.index', '']]
        iters = [int(re.search('-(\d*)', f).groups(0)[0]) for f in models]
        for ii in iters[:-1]:
            mm = glob.glob(os.path.join(bdir,cur_n + '-{}.*'.format(ii)))
            nn = glob.glob(os.path.join(bdir,cur_n + '-{}'.format(ii)))
            mm  = mm+nn
            print(mm)
            [os.unlink(m) for m in mm]

    ##

