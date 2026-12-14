"""Read a small set of thermal counters at one-second intervals during measurements."""
import sys,time
from pathlib import Path
def val(file):
    return int(Path(file).read_text().strip())
zones=Path('/sys/class/thermal')
sensor=next(p/'temp' for p in zones.glob('thermal_zone*') if (p/'type').read_text().strip()=='x86_pkg_temp')
cpu=Path('/sys/devices/system/cpu/cpu0')
start=time.monotonic()
print('ns temp_mC throttle_count throttle_ms freq_khz')
while time.monotonic()-start<1050:
    print(time.monotonic_ns(),val(sensor),val(cpu/'thermal_throttle/package_throttle_count'),val(cpu/'thermal_throttle/package_throttle_total_time_ms'),val(cpu/'cpufreq/scaling_cur_freq'),flush=True)
    if Path('cool-B2.input').exists() or Path('cool-thermals.done').exists():break
    time.sleep(1)
