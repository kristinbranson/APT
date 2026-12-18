
# FInd the gpu memory usage of a process
# https://stackoverflow.com/questions/9041691/find-the-gpu-memory-usage-of-a-process-in-linux

import os
import re
import subprocess
import sys

def get_gpu_memory_usage():
    """
    Returns the GPU memory usage of the current process in MB.
    """
    pid = os.getpid()
    try:
        mem = int(subprocess.check_output(
            ['nvidia-smi', '--query-gpu=memory.used', '--format=csv,nounits,noheader', '-i', str(pid)],
            stderr=subprocess.STDOUT).decode('utf-8').strip())
    except subprocess.CalledProcessError:
        mem = 0
    return mem

