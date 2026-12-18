#!/usr/bin/env python3
"""
List APT training runs for a given project, showing backbone, date, and latest iteration.

Usage:
    python3 list_apt_runs.py [project_name]

Run with singularity:
    singularity exec ~/bransonlab/singularity/ampere_pycharm_vscode.sif python3 list_apt_runs.py [project_name]

If no project name is given, lists all projects and prompts the user to select one.

The APT cache directory is read from the APT_CACHE_DIR environment variable,
defaulting to ~/oh/.apt, then ~/.apt.
"""

import os
import sys
import glob
import re
import pickle
from datetime import datetime


def get_apt_cache_dir():
    if 'APT_CACHE_DIR' in os.environ:
        return os.path.expanduser(os.environ['APT_CACHE_DIR'])
    for candidate in ['~/oh/.apt', '~/.apt']:
        path = os.path.expanduser(candidate)
        if os.path.isdir(path):
            return path
    print('ERROR: Could not find APT cache directory. Set APT_CACHE_DIR env var.')
    sys.exit(1)


def get_project_name(lbl_file):
    # Try scipy for MATLAB v5 mat files (most common)
    try:
        import scipy.io as sio
        mat = sio.loadmat(lbl_file, variable_names=['projname'])
        raw = mat['projname']
        name = str(raw.flat[0]).strip()
        if name:
            return name
    except Exception:
        pass
    # Fall back to h5py for MATLAB v7.3 (HDF5) files
    try:
        import h5py
        with h5py.File(lbl_file, 'r') as h:
            if 'projname' in h:
                raw = h['projname'][()]
                # MATLAB stores strings as uint16 char arrays; join via chr()
                return ''.join(chr(int(c)) for c in raw.flat).strip()
    except Exception:
        pass
    return None


def find_all_projects(cache_dir):
    """Scan cache dir and return {proj_name: [tp_dir, ...]} mapping."""
    projects = {}
    tp_dirs = glob.glob(os.path.join(cache_dir, 'tp*'))
    for tp_dir in sorted(tp_dirs):
        lbl_file = os.path.join(tp_dir, 'label_file.lbl')
        if not os.path.exists(lbl_file):
            continue
        proj_name = get_project_name(lbl_file)
        if proj_name:
            projects.setdefault(proj_name, []).append(tp_dir)
    return projects


def get_mdn_backbone(traindata_file):
    try:
        with open(traindata_file, 'rb') as f:
            data = pickle.load(f)
        conf = data[1]
        return getattr(conf, 'mdn_backbone', 'N/A')
    except Exception:
        return 'N/A'


def get_latest_iter(train_dir):
    iters = []
    for ckpt in glob.glob(os.path.join(train_dir, 'deepnet-*')):
        m = re.search(r'deepnet-(\d+)$', ckpt)
        if m:
            iters.append(int(m.group(1)))
    return max(iters) if iters else None


def parse_run_date(run_name):
    try:
        dt = datetime.strptime(run_name, '%Y%m%dT%H%M%S')
        return dt.strftime('%Y-%m-%d %H:%M:%S')
    except ValueError:
        return run_name


def collect_runs(proj_name, tp_dirs):
    runs = []
    for tp_dir in tp_dirs:
        tp_id = os.path.basename(tp_dir)
        proj_dir = os.path.join(tp_dir, proj_name)
        if not os.path.isdir(proj_dir):
            continue
        for net_type_dir in sorted(glob.glob(os.path.join(proj_dir, '*'))):
            net_type = os.path.basename(net_type_dir)
            for view_dir in sorted(glob.glob(os.path.join(net_type_dir, 'view_*'))):
                view = os.path.basename(view_dir)
                for run_dir in sorted(glob.glob(os.path.join(view_dir, '[0-9]*'))):
                    if not os.path.isdir(run_dir):
                        continue
                    run_name = os.path.basename(run_dir)
                    traindata_file = os.path.join(run_dir, 'traindata')
                    backbone = (get_mdn_backbone(traindata_file)
                                if os.path.exists(traindata_file) else 'N/A')
                    latest_iter = get_latest_iter(run_dir)
                    runs.append({
                        'tp_id': tp_id,
                        'net_type': net_type,
                        'view': view,
                        'run_name': run_name,
                        'run_date': parse_run_date(run_name),
                        'backbone': backbone,
                        'latest_iter': latest_iter,
                    })
    runs.sort(key=lambda r: (r['run_date'], r['tp_id'], r['net_type'], r['view']))
    return runs


def select_project(projects):
    names = sorted(projects.keys())
    print('Available projects:')
    for i, name in enumerate(names, 1):
        n = len(projects[name])
        suffix = 's' if n > 1 else ''
        print('  %d. %s  (%d instance%s)' % (i, name, n, suffix))
    print()
    while True:
        try:
            choice = input('Select project number: ').strip()
            idx = int(choice) - 1
            if 0 <= idx < len(names):
                return names[idx]
            print('Please enter a number between 1 and %d' % len(names))
        except ValueError:
            print('Invalid input, please enter a number.')
        except EOFError:
            sys.exit(1)


def print_runs(proj_name, runs, cache_dir):
    print('\nProject : %s' % proj_name)
    print('Cache   : %s' % cache_dir)
    print('Runs    : %d\n' % len(runs))

    if not runs:
        print('No training runs found.')
        return

    col_tp   = max(len(r['tp_id'])       for r in runs)
    col_net  = max(len(r['net_type'])    for r in runs)
    col_view = max(len(r['view'])        for r in runs)
    col_date = 19  # 'YYYY-MM-DD HH:MM:SS'
    col_bb   = max(max(len(str(r['backbone'])) for r in runs), len('backbone'))

    fmt = '%%-%ds  %%-%ds  %%-%ds  %%-%ds  %%-%ds  %%s' % (
        col_tp, col_net, col_view, col_date, col_bb)

    header = fmt % ('tp_id', 'net_type', 'view', 'date', 'backbone', 'latest_iter')
    print(header)
    print('-' * (len(header) + 4))

    for r in runs:
        iter_str = str(r['latest_iter']) if r['latest_iter'] is not None else 'N/A'
        print(fmt % (r['tp_id'], r['net_type'], r['view'],
                     r['run_date'], str(r['backbone']), iter_str))


def main():
    cache_dir = get_apt_cache_dir()
    proj_name_arg = sys.argv[1] if len(sys.argv) > 1 else None

    all_projects = find_all_projects(cache_dir)
    if not all_projects:
        print('No projects found in %s' % cache_dir)
        sys.exit(1)

    if proj_name_arg:
        # Exact match first, then case-insensitive, then substring
        matches = [p for p in all_projects if p == proj_name_arg]
        if not matches:
            matches = [p for p in all_projects if p.lower() == proj_name_arg.lower()]
        if not matches:
            matches = [p for p in all_projects if proj_name_arg.lower() in p.lower()]
        if not matches:
            print('Project "%s" not found.' % proj_name_arg)
            print('Available: %s' % ', '.join(sorted(all_projects.keys())))
            sys.exit(1)
        if len(matches) > 1:
            print('Multiple matches for "%s": %s' % (proj_name_arg, matches))
            print('Using: %s' % matches[0])
        proj_name = matches[0]
    else:
        proj_name = select_project(all_projects)

    runs = collect_runs(proj_name, all_projects[proj_name])
    print_runs(proj_name, runs, cache_dir)


if __name__ == '__main__':
    main()
