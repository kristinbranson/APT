
##
import os
os.environ['CUDA_VISIBLE_DEVICES'] ='1'
os.environ['PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION']='python'
cmd = ['/groups/branson/home/kabram/.apt/tp739e4558_abb2_4835_9def_bd8c951b6e89/RatCityFullSizeRT/20260114T061431_20260114T070508.json', '-name', '20260114T061431', '-type', 'multi_mdn_joint_torch', '-model_files', '/groups/branson/home/kabram/.apt/tp739e4558_abb2_4835_9def_bd8c951b6e89/RatCityFullSizeRT/multi_mdn_joint_torch/view_0/20260114T061431/deepnet-60000', '-conf_params','link_id_cropsz_width','192','link_id_cropsz_height','326', '-ignore_local', '1', '-cache', '/groups/branson/home/kabram/.apt/tp739e4558_abb2_4835_9def_bd8c951b6e89', 'track', '-config_file', '/groups/branson/home/kabram/.apt/tp739e4558_abb2_4835_9def_bd8c951b6e89/RatCityFullSizeRT/multi_mdn_joint_torch/view_0/20260114T061431/trk/trkconfig_merged_video_all_keyframes_2476c9_trn20260114T061431_view0_iter60000_id_20260115T173455.json', '-track_type', 'link_id', '-id_wts_file', '/groups/branson/home/kabram/scratch/ratcity/cohort7_id_wts_round12_occ_1.p', '-out', '/groups/branson/home/kabram/scratch/ratcity/cohort7_id_wts_round12_occ_1.trk', '-mov', '/groups/branson/bransonlab/mayank/data/ratcity/merged_video_all_keyframes_20251216_105000_to_20251216_110000_fps40.avi', '-predict_trk_files', '/groups/branson/bransonlab/mayank/data/ratcity/cohort7_round12_updated_occ_trained_magrone_detect.trk'] # cohort7


# cmd = '/groups/branson/home/kabram/.apt/tpc06c2116_691c_446e_919d_c108abf7716e/RatCityFullSizeRT/20251220T234056_20251220T234104.json -name 20251220T234056 -type multi_mdn_joint_torch -model_files /groups/branson/home/kabram/.apt/tpc06c2116_691c_446e_919d_c108abf7716e/RatCityFullSizeRT/multi_mdn_joint_torch/view_0/20251220T234056/deepnet-240000 -ignore_local 0 -cache /groups/branson/home/kabram/.apt/tpc06c2116_691c_446e_919d_c108abf7716e track -config_file /groups/branson/bransonlab/mayank/data/ratcity/trkconfig_merged_video_all_keyframes_001_cropped_ratCity_round12_movie_size_magrone_id_test_detect.json -track_type only_predict -out /groups/branson/bransonlab/mayank/data/ratcity/merged_video_all_keyframes_001_cropped_ratCity_round12_movie_size_magrone_id_test_detect.trk -mov /groups/branson/bransonlab/mayank/data/ratcity/merged_video_all_keyframes_001_cropped.avi -start_frame 1 -end_frame 500'

cmd = ['/groups/branson/home/kabram/.apt/tp3d3d5f01_e790_42b6_83e1_6d7e72f5fbd8/chimpAct/20260428T055318_20260428T055324.json', '-name', '20260428T055318','-json_trn_file', '/groups/branson/home/kabram/.apt/tp3d3d5f01_e790_42b6_83e1_6d7e72f5fbd8/chimpAct/loc.json', '-conf_params', '-type', 'multi_mdn_joint_torch', '-ignore_local', '1', '-cache', '/groups/branson/home/kabram/.apt/tp3d3d5f01_e790_42b6_83e1_6d7e72f5fbd8', 'train', '-use_cache']

if type(cmd)!=list:
    cmd = cmd.replace('\\','')
#     cmd = cmd.replace('"','')
#     cmd = cmd.replace("'","")

from reuse import *
# from APT_track import main
# cmd = cmd.replace('"/','/')
# cmd = cmd.replace('" ',' ')
if __name__ == '__main__':
    if type(cmd) == list:
        apt.main(cmd)
    else:
        # cmd = cmd.replace('\\', '')
        apt.main(cmd.split())
