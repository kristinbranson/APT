cmd = '/groups/branson/home/kabram/temp/ma_expts/roian/trn_packdir_23022022/grone/conf_crop.json -name grone_crop_mask_23022022 -json_trn_file /groups/branson/home/kabram/temp/ma_expts/roian/trn_packdir_23022022/grone/loc_neg.json -conf_params use_openvino True multi_loss_mask True link_id True link_id_training_iters 100000 -cache /groups/branson/bransonlab/mayank/apt_cache_2  -type multi_mdn_joint_torch track -mov /groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/20210916_m186741silpb_no_odor_m186370_f0181320.mjpg -out /groups/branson/home/kabram/temp/ma_expts/roian/trks/20210916_m186741silpb_no_odor_m186370_f0181320_grone_crop_mask.trk'


if type(cmd)!=list:
    cmd = cmd.replace('\\','')
    cmd = cmd.replace('"','')
    cmd = cmd.replace("'","")

from reuse import *
# cmd = cmd.replace('"/','/')
# cmd = cmd.replace('" ',' ')
if __name__ == '__main__':
    if type(cmd) == list:
        apt.main(cmd)
    else:
        cmd = cmd.replace('\\', '')
        apt.main(cmd.split())



##
self.device = 'cpu'
model = self.create_model()
model.cpu()
ckpt = torch.load(latest_model_file,map_location=torch.device('cpu'))
model = torch.nn.DataParallel(model)

model.load_state_dict(ckpt['model_state_params'])
model = model.cpu()
model.eval()

conf = self.conf
##
dummy_input = {'images':torch.randn([conf.batch_size,3,conf.imsz[0],conf.imsz[1]])}
torch.onnx.export(model.module,{'input':dummy_input},latest_model_file+'.onnx')

##
mo_cmd = f'/groups/branson/home/kabram/.local/bin/mo --input_model {latest_model_file}.onnx --compress_to_fp16 --output_dir {latest_model_file}_openvino'

mo_result = %sx {mo_cmd}

##
from openvino.runtime import Core

ie = Core()

model_onnx = ie.read_model(model=latest_model_file+'.onnx')
compiled_model = ie.compile_model(model_onnx, device_name='CPU')

##
ie1 = Core()
model_ir = ie1.read_model(model=latest_model_file+'.xml')
compiled_model_ir = ie1.compile_model(model_ir, device_name='CPU')


##
import movies
mov = movies.Movie('/groups/branson/bransonlab/roian/apt_testing/files_for_working_with_apt/GT_files/20210916_m186741silpb_no_odor_m186370_f0181320.mjpg')
import time

conf = self.conf
ff = mov.get_frame(0)[0]
ff = np.tile(ff[None,None,:,:],[conf.batch_size,3,1,1])
ff = torch.tensor(ff).float()/255.

##
ss = time.time()
with torch.no_grad():
    aa = model.module({'images':ff})
locs1 = self.get_joint_pred(aa)['ref']
t1 = time.time() - ss

ss = time.time()
bb = compiled_model(ff)
bb = [torch.tensor(bb[x]) for x in compiled_model.outputs]
bb.extend([None,None])
locs2 = self.get_joint_pred(bb)['ref']
t2 = time.time() - ss

ss = time.time()
cc = compiled_model_ir(ff)
cc = [torch.tensor(cc[x]) for x in compiled_model_ir.outputs]
cc.extend([None,None])
locs3 = self.get_joint_pred(cc)['ref']
t3 = time.time() - ss

ts = (678.3935735225677, 79.04786920547485, 71.60534834861755)