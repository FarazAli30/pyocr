import re,shutil,subprocess,sys,tempfile
from pathlib import Path
so,plat,out=sys.argv[1],sys.argv[2],Path(sys.argv[3]);r=Path(__file__).parent.parent
v=re.search(r'^version="(.+?)"',(r/"pyproject.toml").read_text(),re.M).group(1)
for m in (12,13,14):
 t=Path(tempfile.mkdtemp());shutil.copytree(r/"python/pyocr",t/"pyocr",ignore=shutil.ignore_patterns("__pycache__"))
 f=t/"pyocr/_core.abi3.so";shutil.copy(so,f);subprocess.check_call(["patchelf","--add-needed",f"libpython3.{m}.so",str(f)])
 d=t/f"pyocr-{v}.dist-info";d.mkdir()
 (d/"METADATA").write_text(f"Metadata-Version: 2.1\nName: pyocr\nVersion: {v}\nRequires-Python: >=3.{m}\nRequires-Dist: pillow>=10.1\nRequires-Dist: numpy\n")
 (d/"WHEEL").write_text(f"Wheel-Version: 1.0\nGenerator: pyocr\nRoot-Is-Purelib: false\nTag: cp3{m}-abi3-{plat}\n")
 (d/"entry_points.txt").write_text("[console_scripts]\npyocr = pyocr.cli:main\n")
 out.mkdir(exist_ok=True);subprocess.check_call([sys.executable,"-m","wheel","pack",str(t),"-d",str(out)])
