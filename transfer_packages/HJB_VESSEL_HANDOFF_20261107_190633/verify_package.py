from pathlib import Path
import hashlib,json
root=Path(__file__).resolve().parent
manifest=json.loads((root/'SHA256_MANIFEST.json').read_text())
failed=[]
for name,want in manifest.items():
 p=root/name
 if not p.is_file() or hashlib.sha256(p.read_bytes()).hexdigest()!=want: failed.append(name)
if failed: raise SystemExit('FAILED: '+str(failed))
print('PASS: verified',len(manifest),'files')
