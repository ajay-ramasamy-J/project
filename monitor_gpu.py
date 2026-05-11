import subprocess
import time
from datetime import datetime

def get_gpu_stats():
    try:
        result = subprocess.run(
            ['nvidia-smi', '--query-gpu=utilization.gpu,utilization.memory,memory.used,memory.total,temperature.gpu', '--format=csv,noheader,nounits'],
            capture_output=True,
            text=True,
            check=True
        )
        stats = result.stdout.strip().split(', ')
        return {
            'gpu_util': stats[0],
            'mem_util': stats[1],
            'mem_used': stats[2],
            'mem_total': stats[3],
            'temp': stats[4]
        }
    except:
        return None

print("GPU Training Monitor - Press Ctrl+C to stop")
print("="*80)

try:
    while True:
        stats = get_gpu_stats()
        if stats:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            print(f"[{timestamp}] GPU: {stats['gpu_util']}% | Memory: {stats['mem_used']}/{stats['mem_total']}MB ({stats['mem_util']}%) | Temp: {stats['temp']}°C")
        else:
            print("Unable to fetch GPU stats")
        
        time.sleep(5)
        
except KeyboardInterrupt:
    print("\n\nMonitoring stopped.")
