"""Submit one cluster job per network variant to profile_network_size_kb.py.

Jobs run inside the hopper singularity image, like the jobs in run_apt_ma_expts.py.
Pass --dryrun to only write the job scripts and print what would be submitted.
"""
import argparse
import os

import PoseTools
import profile_network_size_kb as profiler

parser = argparse.ArgumentParser()
parser.add_argument('--dryrun', action='store_true')
parser.add_argument('--queue', default='gpu_a100')
parser.add_argument('--timeout', type=int, default=24 * 60, help='job time limit in minutes')
parser.add_argument('--networks', default=None, help='comma separated network ids; default all')
parser.add_argument('--sing_img', default='/groups/branson/home/kabram/bransonlab/singularity/hopper_pycharm.sif')
args = parser.parse_args()

cwd = os.path.dirname(os.path.abspath(__file__))
outdir = os.path.join(profiler.default_out_dir, 'bsub')
os.makedirs(outdir, exist_ok=True)
selected = None if args.networks is None else args.networks.split(',')

for net in profiler.networks:
  netid = profiler.network_id(net)
  if selected is not None and netid not in selected:
    continue
  jobname = 'mem_' + netid.replace(':', '_')
  cmd = f'profile_network_size_kb.py profile --networks {netid} --restart'
  if args.dryrun:
    print(f'{jobname}: python {cmd}')
    continue
  PoseTools.submit_job(jobname, cmd, outdir, queue=args.queue, timeout=args.timeout, run_dir=cwd,
                       sing_image=args.sing_img, precmd='', numcores=11, n_omp_threads=5)
