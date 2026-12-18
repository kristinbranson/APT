import APT_interface as apt

lbl_file = '/groups/branson/bransonlab/mayank/data/roian/single_animal_stripped.lbl'

## create the db
conf = apt.create_conf(lbl_file,0,'deepnet','/nrs/branson/mayank/apt_cache','mdn')
apt.create_tfrecord(conf)

## run training
import APT_interface as apt

lbl_file = '/groups/branson/bransonlab/mayank/data/roian/single_animal_stripped.lbl'

cmd = '-conf_params dl_steps 20000 use_pretrained_weights False rescale 2 batch_size 4 -cache /nrs/branson/mayank/apt_cache -type mdn -name deepnet {} train -use_cache -skip_db'.format(lbl_file)

apt.main(cmd.split())
##

