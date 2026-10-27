import os
import platform
import shutil
import sys
import time
import threading
from pathlib import Path
import psutil
from .common import ROOT, atomic_json, versions

def inspect_environment():
    cpu = platform.processor()
    drivers = []
    if os.name == 'nt':
        import winreg
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as key:
                cpu = winreg.QueryValueEx(key, 'ProcessorNameString')[0].strip()
        except OSError:
            pass
        try:
            with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r'SYSTEM\CurrentControlSet\Control\Class\{4d36e968-e325-11ce-bfc1-08002be10318}') as key:
                for i in range(winreg.QueryInfoKey(key)[0]):
                    name = winreg.EnumKey(key, i)
                    if name.isdigit():
                        with winreg.OpenKey(key, name) as sub:
                            row = {}
                            for value in ['DriverDesc', 'DriverVersion', 'DriverDate']:
                                try:
                                    row[value] = winreg.QueryValueEx(sub, value)[0]
                                except OSError:
                                    row[value] = 'unknown'
                            drivers.append(row)
        except OSError:
            pass
    m = psutil.virtual_memory()
    disks = {}
    for drive in ['C:\\', 'D:\\', 'E:\\'] if os.name == 'nt' else ['/']:
        try:
            usage = shutil.disk_usage(drive)
            disks[drive] = {'total_GiB': usage.total/2**30, 'free_GiB': usage.free/2**30}
        except OSError:
            pass
    import torch
    result = {'platform': platform.platform(), 'python': sys.version, 'executable': sys.executable, 'prefix': sys.prefix, 'base_prefix': sys.base_prefix, 'isolated_environment': sys.prefix != sys.base_prefix, 'CPU': cpu, 'logical_processors': psutil.cpu_count(), 'physical_cores': psutil.cpu_count(logical=False), 'RAM_total_GiB': m.total/2**30, 'RAM_available_GiB': m.available/2**30, 'disk_space': disks, 'display_drivers': drivers or 'unknown', 'torch': torch.__version__, 'torch_cuda_build': torch.version.cuda, 'execution_device': 'cpu', 'CPU_tensor_test_pass': bool(torch.equal(torch.ones(2,2) @ torch.ones(2,2), torch.full((2,2), 2.))), 'versions': versions(), 'manager_paths': {x: shutil.which(x) for x in ['conda', 'python', 'pip', 'uv', 'mamba']}, 'scope': 'hardware_and_environment_only_no_E_data_scan'}
    atomic_json(ROOT / 'reports' / 'environment.json', result)
    return result

class ResourceMonitor:
    def __init__(self):
        self.stop_event = threading.Event()
        self.peak_bytes = 0
        self.minimum_available = psutil.virtual_memory().available
        self.start = time.monotonic()
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        process = psutil.Process()
        while not self.stop_event.is_set():
            total = 0
            try:
                for p in [process] + process.children(recursive=True):
                    try:
                        total += p.memory_info().rss
                    except psutil.Error:
                        pass
                self.peak_bytes = max(self.peak_bytes, total)
                self.minimum_available = min(self.minimum_available, psutil.virtual_memory().available)
            except psutil.Error:
                pass
            self.stop_event.wait(0.5)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *args):
        self.stop_event.set()
        self.thread.join()

    def result(self):
        return {'wall_seconds': time.monotonic() - self.start, 'sampled_peak_process_tree_RSS_GiB': self.peak_bytes/2**30, 'minimum_system_available_GiB': self.minimum_available/2**30, 'GPU_memory_GiB': 0, 'sampling_interval_seconds': 0.5, 'RSS_caveat': 'shared child memory may be counted more than once'}
