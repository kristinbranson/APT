import sys
import APT_interface as apt
import TrkFile
import link_trajectories as lnk
from poseConfig import conf
import argparse
from pathlib import Path
import numpy as np
import tempfile
from TrkFile import to_mat
import hdf5storage
from scipy import io as sio
from numpy.core.records import fromarrays


def parse_args(argv: list):

    parser = argparse.ArgumentParser(description='Apply ID tracking to fly tracker or CTrax tracked data')
    parser.add_argument("-mov", dest="mov",help="movie(s) to track. For multi-view projects, specify movies for all the views or specify the view for the single movie using -view", nargs='+',required=True)
    parser.add_argument("-trk", dest="trk",help='trk file for movie.', nargs='+',required=True)
    parser.add_argument('-out', dest='out_files', help='file to save tracking results to', required=True, nargs='+')
    parser.add_argument('-crop_sz', help='crop sz to use for ID tracking',type=int,default=108)

    args = parser.parse_args(argv)
    return args


def track_id_flybowl_trk(argv: list):
    """
    ID tracks fly trk data
    :param argv:
    :return:
    :rtype:
    """
    args = parse_args(argv)

    for ndx,trk_file in enumerate(args.trk):
        trk_in = TrkFile.Trk(trk_file)

        if ndx == 0:
            for k in trk_in.trkData['trkInfo']['params']:
                conf.__dict__[k] = trk_in.trkData['trkInfo']['params'][k]

            msz = args.crop_sz

            conf.multi_animal_crop_sz = int(msz)  # [128,128]
            conf.has_trx_file = False
            conf.use_bbox_trx = False
            conf.use_ht_trx = True
            conf.img_dim = 3
            conf.trx_align_theta = True
            conf.link_id = True
            conf.ht_pts = (0, 6)

        trk_p = lnk.link_pure(trk_in, conf)
        pure_file = args.out[ndx].replace('.trk','_pure.trk')
        trk_p.save(pure_file, saveformat='tracklet')

        trk_i = lnk.link_trklets([pure_file], conf, args.mov[ndx:ndx+1], args.out[ndx:ndx+1])
        trk_i[0].save(args.out[ndx], saveformat='tracklet')


if __name__ == "__main__":
    track_id_flybowl_trk(sys.argv[1:])