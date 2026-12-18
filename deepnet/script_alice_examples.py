from reuse import *
import os

gt_movie = '/groups/branson/home/robiea/Projects_data/Labeler_APT/Nan_labelprojects_touchinglabels/CourtshipData/nochr_TrpA65F12_Unknown_RigA_20201212T163531/movie.ufmf'
trk_file = '/groups/branson/home/kabram/temp/ma_expts/alice/trks/nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_hrformer_scale2.trk'

tdir = '/groups/branson/home/kabram/temp/ma_expts/alice/trks';

trk_files = [ ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone_scale2_tracklet.trk','grone'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_grone_hrnet_scale2_tracklet.trk','grone_hrnet'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageBBox_scale2_tracklet.trk','2stage'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_grone_hrnet_scale2_tracklet.trk','2stageHT'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_hrformer_scale2_tracklet.trk','2stageHT_hrformer'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_vitpose_scale2_tracklet.trk','2stageHT_vitpose'],
  ['nochr_TrpA65F12_Unknown_RigA_20201212T163531_2stageHT_hrnet_grone_vitpose_scale2_tracklet.trk','2stageHT_grone_vitpose']
]

trk_files = [[os.path.join(tdir,ff[0]),ff[1]] for ff in trk_files]


import TrkFile
import movies
import PoseTools as pt
cap = movies.Movie(gt_movie)

skel =    [#[1   ,  6],
    [2,3],
    [5,6],
    [4,6],
     [6  ,   7],
     [6,    15],
     [6,    14],
     [9,    13],
     [8  ,   9],
     [6,     8],
     [6  ,  10],
    [10,    11],
    [11  ,  16],
     [1,     2],
     [1,     3],
     [3,    17],
     [2,    12],
    [4,5],
     ]
skel = np.array(skel)-1

out_dir = '/groups/branson/home/kabram/temp/ma_expts/alice/clips'
##

cur_info = {
'sel_int': [13020,13120], # for movie 1
'n_fr' : 5,
'x_lim' : [800,1000 ],
'y_lim' : [600,800],
'skel': skel,
}
info = []
info.append(cur_info)


sel_id = 0
sel_int = info[sel_id]['sel_int']
n_fr = info[sel_id]['n_fr']
x_lim = info[sel_id]['x_lim']
y_lim = info[sel_id]['y_lim']
skel = info[sel_id]['skel']

pts_show = list(range(11,17))

frs = np.linspace(sel_int[0],sel_int[1],n_fr).astype(int)
frs = [13040,13042,13044,13026,13064,13103]


for trk_file, trk_name in trk_files:

    n_fr = len(frs)
    tt = TrkFile.Trk(trk_file)
    f,ax = plt.subplots(2,n_fr//2,figsize=((n_fr//2)*3,3*2))
    ax = ax.flatten()

    for i,ff in enumerate(frs):
        curf = cap.get_frame(ff)[0]
        curt,extra = tt.getframe(ff,extra=True)
        curt = curt[:,:,0]
        if extra['pTrkTag'] is not None:
            occ = extra['pTrkTag'][:,0]
        else:
            occ = np.zeros_like(curt[:,0])
        vv = np.where(~np.all(np.isnan(curt[:,0]),axis=0))[0]
        curt = curt[:,:,vv]
        occ = occ[:,vv]

        ax[i].imshow(curf,cmap='gray')
        cmap = plt.get_cmap('tab10', curt.shape[0])
        for j in range(curt.shape[0]):
            for x in range(curt.shape[2]):
                if np.all(np.isnan(curt[j,:,x])):
                    continue
                if occ[j,x]>0:
                    ax[i].scatter(curt[j,0,x],curt[j,1,x],edgecolor=cmap(j),s=8,marker='o',facecolor='none')
                else:
                    ax[i].scatter(curt[j,0,x],curt[j,1,x],color=cmap(j),s=8,marker='x')
        for ee in skel:
            if np.all(np.isnan(curt[ee[0],0])):
                continue
            if type(ee[1])==list:
                xx1 = curt[ee[1],0,:].mean(axis=0)
                yy1 = curt[ee[1],1,:].mean(axis=0)
            else:
                xx1 = curt[ee[1],0,:]
                yy1 = curt[ee[1],1,:]
            if type(ee[0])==list:
                xx2 = curt[ee[0],0,:].mean(axis=0)
                yy2 = curt[ee[0],1,:].mean(axis=0)
            else:
                xx2 = curt[ee[0],0,:]
                yy2 = curt[ee[0],1,:]

            ax[i].plot([xx1,xx2],[yy1,yy2],color='red',linewidth=1,alpha=0.25)

        ax[i].axis('off')
        ax[i].axis('image')
        ax[i].set_xlim(x_lim)
        ax[i].set_ylim(y_lim[::-1])
        ax[i].text((x_lim[0]+x_lim[1])/2,y_lim[0]+10,f'Frame {ff}',ha='center',va='center',fontsize=10,color='black')

    f.tight_layout()

    plt.savefig(f'{out_dir}/65F12_{trk_name}.svg',dpi=300)
    plt.savefig(f'{out_dir}/65F12_{trk_name}.png',dpi=300)
    #
    import cv2
    from reuse import *
    out_file = f'{out_dir}/65F12_{trk_name}.mp4'
    fps = 3
    fourcc = cv2.VideoWriter_fourcc(*'avc1')
    x = x_lim
    y = y_lim

    f = plt.figure(figsize=[4,4*(y[1]-y[0])/(x[1]-x[0])])
    f.set_dpi(400)
    ax = f.add_axes([0, 0, 1, 1])
    trk_fr,extra = tt.getframe(np.arange(sel_int[0],sel_int[1]+1),extra=True)
    occ = extra['pTrkTag']
    if occ is None:
        occ = np.zeros_like(trk_fr[:,0,:])

    offset = np.array([x[0], y[0]])
    cc = cmap

    fr_s = sel_int[0]
    fr_e = sel_int[1]+1
    for fr in range(fr_s, fr_e):
        ax.clear()
        im = cap.get_frame(fr)[0]
        if im.ndim == 2:
            im = cv2.cvtColor(im, cv2.COLOR_GRAY2RGB)
        ax.imshow(im[y[0]:y[1], x[0]:x[1]])
        ax.axis('off')

        for j in range(trk_fr.shape[0]):
            for xn in range(trk_fr.shape[3]):
                if np.all(np.isnan(trk_fr[j,:,fr-fr_s,xn])):
                    continue
                if j not in pts_show:
                    continue
                if occ[j,fr-fr_s,xn]>0:
                    ax.scatter(trk_fr[j,0,fr-fr_s,xn]-x[0],trk_fr[j,1,fr-fr_s,xn]-y[0],edgecolor=cmap(xn),s=15,marker='o',facecolor='none')
                else:
                    ax.scatter(trk_fr[j,0,fr-fr_s,xn]-x[0],trk_fr[j,1,fr-fr_s,xn]-y[0],color=cmap(xn),s=15,marker='.',alpha=0.5)


            # ax.scatter(trk_fr[j,0,fr-fr_s,:]-x[0],trk_fr[j,1,fr-fr_s,:]-y[0],color=cmap(j),s=55,marker='+')

        # for ix in range(trk_fr.shape[3]):
        #     dskl(trk_fr[..., fr - fr_s, ix] - offset[None], skel, cc='red',alpha=0.5, ax=ax)

        curt = trk_fr[:, :, fr - fr_s, :] - offset[None,:,None]
        vv = np.where(~np.all(np.isnan(curt[:,0]),axis=0))[0]
        curt = curt[:,:,vv]

        for ee in skel:
            for xn in range(curt.shape[2]):
                if np.all(np.isnan(curt[ee[0], 0,xn])):
                    continue
                if type(ee[1]) == list:
                    xx1 = curt[ee[1], 0, xn].mean(axis=0)
                    yy1 = curt[ee[1], 1, xn].mean(axis=0)
                else:
                    xx1 = curt[ee[1], 0, xn]
                    yy1 = curt[ee[1], 1, xn]
                if type(ee[0]) == list:
                    xx2 = curt[ee[0], 0, xn].mean(axis=0)
                    yy2 = curt[ee[0], 1, xn].mean(axis=0)
                else:
                    xx2 = curt[ee[0], 0, xn]
                    yy2 = curt[ee[0], 1, xn]

                ax.plot([xx1, xx2], [yy1, yy2], color=cmap(xn), linewidth=1, alpha=0.5)

        ax.set_xlim([0, x[1] - x[0]])
        ax.set_ylim([ y[1] - y[0],0])
        ax.text(10,5,f'Frame {fr}',ha='left',va='top',fontsize=10,color='black')
        f.canvas.draw()
        img = np.frombuffer(f.canvas.tostring_rgb(), dtype=np.uint8)
        img = img.reshape(f.canvas.get_width_height()[::-1] + (3,))
        if fr == fr_s:
            fr_sz = img.shape[:2]
            out = cv2.VideoWriter(out_file, fourcc, fps, (fr_sz[1], fr_sz[0]))

        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        out.write(img)

    out.release()


