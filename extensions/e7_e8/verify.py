from pathlib import Path
import hashlib
r=Path(__file__).resolve().parent
for line in (r/'SHA256SUMS').read_text().splitlines():
 h,p=line.split('  ',1)
 with (r/p).open('rb') as f: assert hashlib.file_digest(f,'sha256').hexdigest()==h,p
print('Extension integrity PASS')
