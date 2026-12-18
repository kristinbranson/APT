import h5py
import torch
from torchvision.models import resnet
from torch import optim
import copy
import logging
from tqdm import tqdm
import PoseTools
import torch.nn.functional as F
import cv2
import numpy as np

datfile = '/groups/branson/bransonlab/mayank/data/idtracker/CARP184_18819_52.h5'
ims = h5py.File(datfile,'r')['images']

train_ex = 300*184
val_ex = 300*184
n_iters = 300000

dat = []
n_ind = ims.shape[1]
n_fr = ims.shape[0]
# r_sz = 52*3
# pad_amt = int(np.round( (r_sz+r_sz/4)/32)*16-r_sz//2)
r_sz = 52
pad_amt = 0

info = []
rsz_fn = lambda x: cv2.resize(x,(r_sz,r_sz),interpolation=cv2.INTER_CUBIC)[...,None]
print('Generating examples..')
for ix in tqdm(range(train_ex+val_ex)):
    fr_ex = np.random.randint(n_fr)
    ex_id = np.random.randint(n_ind)
    im_a = ims[fr_ex,ex_id]
    dat.append(im_a)
    info.append([fr_ex,ex_id])

all_dat = dat
val_dat = dat[train_ex:]
dat = dat[:train_ex]
all_lbls = np.array(info)[:,1]
train_lbl = all_lbls[:train_ex]
val_lbl = all_lbls[train_ex:]


from poseConfig import conf
conf.trx_align_theta = False

##

i_sz = dat[0].shape[1]
loss_history = []
bsize = 50


o_sz = i_sz//8
conv1 = torch.nn.Conv2d(1,16,5,padding=2)
conv2 = torch.nn.Conv2d(16,64,(5,5),padding=2)
conv3 = torch.nn.Conv2d(64,100,(5,5),padding=2)
lin1 = torch.nn.Linear(in_features=100*o_sz*o_sz,out_features=100,bias=True)
lin2 = torch.nn.Linear(in_features=100,out_features=n_ind,bias=True)
#conv1.bias.data.fill_(0.)
#conv2.bias.data.fill_(0.)
#conv3.bias.data.fill_(0.)
#lin1.bias.data.fill_(0.)
#lin2.bias.data.fill_(0.)
#lin1.weight.data.uniform_(-np.sqrt(6/(100*o_sz*o_sz)),np.sqrt(6/(100*o_sz*o_sz)))
#lin2.weight.data.uniform_(-np.sqrt(6/280.),np.sqrt(6/280.))
#torch.nn.init.xavier_uniform_(conv1.weight)
#torch.nn.init.xavier_uniform_(conv2.weight)
#torch.nn.init.xavier_uniform_(conv3.weight)

print('Setting biases to 0')

net = torch.nn.Sequential(
conv1,
torch.nn.ReLU(),
torch.nn.MaxPool2d((2,2),stride=2),
conv2,
torch.nn.ReLU(),
torch.nn.MaxPool2d((2,2),stride=2),
conv3,
torch.nn.ReLU(),
torch.nn.MaxPool2d((2,2),stride=2),
torch.nn.Flatten(start_dim=1),
lin1,
torch.nn.ReLU(),
lin2
)

net = net.cuda()
criterion = torch.nn.CrossEntropyLoss()
optimizer = None

dummy_locs = np.ones([bsize, 2, 2]) * ims.shape[1] / 2
confd = copy.deepcopy(conf)
if confd.trx_align_theta:
    confd.rrange = 15.
else:
    confd.rrange = 180.
confd.trange = min(dat[0].shape[1:3])/10
confd.horzFlip = False
confd.vertFlip = False
confd.scale_factor_range = 1.
confd.brange = [-0.05,0.05]
confd.crange = [0.95,1.05]
#  confd.rrange = 0.
#  confd.trange = 0

logging.info('Training ID network ...')
for epoch in tqdm(range(n_iters)):
    cur_d = []
    cur_l = []
    for bndx in range(bsize):
      curx = np.random.choice(len(dat))
      if np.random.rand()<0.5:
          ii = dat[curx]
      else:
          ii = np.rot90(dat[curx],2)
      cur_d.append(ii)
      cur_l.append(train_lbl[curx])
    curims = np.array(cur_d)
    curl = torch.tensor(np.array(cur_l),dtype=torch.long).cuda()
#    if curims.shape[3] == 1:
#      curims = np.tile(curims, [1, 1, 1, 3])
#    zz, _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, True, 1,interp_method=cv2.INTER_CUBIC)
    zz = curims.transpose([0, 3, 1, 2])
    zz = torch.tensor(zz, dtype=torch.float)
#    zz = zz/255.-0.5
    zz = zz.cuda()

    if optimizer is not None:
      optimizer.zero_grad()
    output= net(zz)

    loss = criterion(output,curl)
    loss.backward()
    
    if optimizer is None:
       pp = list(net.parameters())
       p_dict = []
       for p in pp:
         q = np.linalg.norm(p.data.cpu().numpy())
         r = np.linalg.norm(p.grad.data.cpu().numpy())
         if q==0:
           mult = 1/r
         else:
           multi = q/r
         p_dict.append({'params':p,'lr':0.001*mult})
       optimizer = optim.Adam(p_dict, lr=0.005)#,eps=1.) #, lr=0.00005) #
       optimizer.zero_grad()
       output = net(zz)
       loss = criterion(output,curl)
       loss.backward()


    optimizer.step()

    loss_history.append(loss.item())

val_out = []
loss_val = []
for ndx,cur_d in tqdm(enumerate(all_dat)):
    curims = np.array(cur_d)[None,...]
#    if curims.shape[3] == 1:
#      curims = np.tile(curims, [1, 1, 1, 3])
    #    zz,  _ = PoseTools.preprocess_ims(curims, dummy_locs, confd, True, 1,interp_method=cv2.INTER_CUBIC)
    zz = curims.transpose([0, 3, 1, 2])
    zz = torch.tensor(zz, dtype=torch.float)
#    zz = zz/255.-0.5
    zz = zz.cuda()

    with torch.no_grad():
        output= net(zz)
        loss = criterion(output,torch.tensor(all_lbls[ndx:ndx+1],dtype=torch.long).cuda())
    val_out.append(output.detach().cpu().numpy())
    loss_val.append(loss.item())

val_out = np.array(val_out)[:,0]
gg = np.argmax(val_out,axis=1)
print(np.count_nonzero(gg[:train_ex]==train_lbl)/train_ex,np.count_nonzero(gg[train_ex:]==val_lbl)/val_ex)


