import resnet_official
import os
import tensorflow  as tf


script_dir = os.path.dirname(os.path.realpath(__file__))

wt_dir = os.path.join(script_dir, 'pretrained')

pretrained_weights = os.path.join(wt_dir, 'resnet_v2_fp32_savedmodel_NHWC', '1538687283', 'variables', 'variables')
out_file = pretrained_weights + '_tf115'
n_classes = 1001
mm = resnet_official.Model(resnet_size=50, bottleneck=True, num_classes=n_classes, num_filters=64,
                           kernel_size=7,
                           conv_stride=2, first_pool_size=3, first_pool_stride=2, block_sizes=[3, 4, 6, 3],
                           block_strides=[1, 2, 2, 2], final_size=2048, resnet_version=2,
                           data_format='channels_last', dtype=tf.float32)

im = tf.placeholder(tf.float32,[2,512,512,3])
resnet_out = mm(im, False)

var_list = tf.global_variables()
pre_list = tf.train.list_variables(pretrained_weights)
pre_list_names = [p[0] for p in pre_list]
pre_list_shapes = [p[1] for p in pre_list]
common_vars = []
for i in var_list:
    if not i.name[:-2] in pre_list_names:
        continue
    ndx = pre_list_names.index(i.name[:-2])
    if pre_list_shapes[ndx] == i.shape.as_list():
        common_vars.append(i)

c_names = [c.name for c in common_vars]
r_names = [v.name for v in var_list if v not in common_vars]
r_names = [v for v in r_names if v.find('Adam') < 0]
# common_vars = [i for i in common_vars if i not in rem_locs]
pretrained_saver = tf.train.Saver(var_list=common_vars)

saver = tf.train.Saver(var_list=var_list)

sess = tf.Session()
pretrained_saver.restore(sess, pretrained_weights)
var_list = set(sess.run(tf.report_uninitialized_variables()))
vlist = [v for v in tf.global_variables() if \
         v.name.split(':')[0] in var_list]
sess.run(tf.variables_initializer(vlist))

saver.save(sess,out_file,write_meta_graph=False)
