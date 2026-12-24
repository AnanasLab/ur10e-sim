"""Publish as the current Sorbonne CLI profile, keeping a byte-identical Atlas entry."""
from pathlib import Path
import hashlib,shutil,os,stat
root=Path.cwd()
here=root/'results/ur10e-6.2'
assert (here/'proof/verified.json').is_file()
assert (here/'scenes/manifest.json').is_file()
assert all((here/'proof'/style/'left.jpg').is_file()for style in ('nvidia','native','optix','new'))
old=root/'bin/sorbonne'
backup=root/'bin/sorbonne-atlas'
current=root/'current'
if current.exists()or current.is_symlink():assert current.resolve()==here
original=(backup if backup.is_file() else old).read_bytes()
assert hashlib.sha256(original).hexdigest()=='f817c710136668c009ea22752ce909fc46a7492c576386a67df761f7dad0ffad'
# -P makes a command invoked from the old working directory use the profile's own package.
launcher=original.decode().replace('export PYTHONPATH=', '''if [[ "${SORBONNE_PROFILE:-nvidia}" == "atlas" ]]; then
    exec "$project/bin/sorbonne-atlas" "$@"
fi
project=$(cd "$project/current" && pwd -P)
export PYTHONPATH=''').replace(' -m sorbonne ', ' -P -m sorbonne ')
if old.read_bytes()!=launcher.encode():
    assert old.read_bytes()==original
    if not backup.exists():shutil.copy2(old,backup)
    assert backup.read_bytes()==original
    if not current.exists():current.symlink_to(here.relative_to(root))
    path=old.with_name('.ur10e-activate-'+str(os.getpid()))
    path.write_text(launcher)
    path.chmod(old.stat().st_mode)
    path.replace(old)
assert current.resolve()==here and backup.read_bytes()==original
standalone=here/'bin/sorbonne'
if standalone.read_bytes()==original:
    staged=here/'bin'/('.activate-'+str(os.getpid()))
    staged.write_text(original.decode().replace(' -m sorbonne ',' -P -m sorbonne '))
    staged.chmod(standalone.stat().st_mode)
    staged.replace(standalone)
assert ' -P -m sorbonne ' in standalone.read_text()
print('Activated',current.resolve())
