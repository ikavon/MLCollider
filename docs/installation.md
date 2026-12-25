# Install MLCollider once

[Quickstart](quickstart.md) · [User Manual](user-manual.md)

By default the installer only copies Skill files. Add `--python PATH_TO_PYTHON`
to check an existing interpreter or `--venv NEW_DIRECTORY` to create an
environment and install core dependencies. Run the synthetic Quickstart
once for each new environment before using research samples.

Install for your own account on this computer. One installation serves
all your studies in the selected client. The commands below set up the
Skill **and** a dedicated analysis environment. They assume you already
have a working agent client and CPython 3.9 with venv and pip. The reference
Windows build used Python 3.9.18. Other platforms and Python versions
need separate checks.

## Install a release

1. Get `MLCollider-vVERSION.zip` and its matching `.sha256` file from the
   same trusted release or the person providing a review build. Use the
   installation ZIP, not a source archive. Compare its digest with the
   trusted record. See [checksum commands](#check-the-download).
2. Extract the ZIP. Open a terminal in the extracted folder containing
   `install.sh`. Keep the folder for offline documentation.
3. Run **one** of the commands below. Replace `pi` with `codex` or `claude`
   if needed. Choose an unused path for `mc-env` outside the extracted folder.

### macOS or Linux

```bash
PYTHON=python3.9 bash install.sh --target pi --venv "$HOME/mc-env"
```

On macOS, if you use zsh, run the same command with `bash` as shown.
The command is provided for testing. Native macOS and Linux installation
have not yet been verified for this build. If you use Delphes ROOT files,
check the [optional dependencies](#alternative-installations) before analysis.

### Windows PowerShell

```powershell
$py = py -3.9 -c "import sys; print(sys.executable)"
& $py skills/ml-collider/scripts/install.py --target pi --venv "$HOME/mc-env"
```

If you do not have the Python launcher, set `$py` to the full path of
your Python 3.9 executable instead of running the first line.

## Start using it

After installation succeeds, save the interpreter path printed by setup.
Open a fresh session in a private working folder and try the
[Quickstart](quickstart.md). You can now work outside the download folder.

**If the agent asks which Python to use**, give it the path you saved.
With the commands above it is `$HOME/mc-env/bin/python` on macOS or Linux,
or `$HOME/mc-env/Scripts/python.exe` on Windows. Expand `$HOME` to your
actual home directory. This build does not persist that choice for future
agent sessions. You do not have to reinstall for a new study.

---

## Setup reference

### Choose your agent

| Client | Installer target | Skill directory under your home folder |
|---|---|---|
| Pi | `pi` | `.pi/agent/skills/ml-collider` |
| Codex | `codex` | `.agents/skills/ml-collider` |
| Claude Code | `claude` | `.claude/skills/ml-collider` |

Use `--target all` to install for all three clients at once. To add another
client later, use its target with `--python` and the existing environment's
Python path. Running `bash install.sh` alone copies Skill files only.

### Check the download

Run from the directory containing both files. Replace VERSION with the
exact version, including any suffix. Stop on a mismatch. A matching
checksum does not identify the publisher.

macOS

```bash
shasum -a 256 -c MLCollider-vVERSION.zip.sha256
```

Linux

```bash
sha256sum -c MLCollider-vVERSION.zip.sha256
```

Windows PowerShell

```powershell
$zip = "MLCollider-vVERSION.zip"
if ((Get-FileHash $zip).Hash -ne ((Get-Content "$zip.sha256" -Raw) -split '\s+')[0]) { throw "Checksum mismatch" }
```

### Alternative installations

The default --target auto checks local commands and client directories and falls back to shared. Use --target shared for the shared .agents/skills directory. These are installation paths only. Verify client discovery independently.

Use --skills-dir PARENT for a private test profile. Repeat the installation
command with the same destination and --check instead of --venv PATH to
compare the installed copy. Without environment options the installer only
copies the Skill. --skill-only makes that explicit. Use --python PATH to
check an existing interpreter without modifying it. --with-demo runs the
installed example in the current workspace. Keep this workspace outside
the distribution. For optional ROOT, SHAP and DNN dependencies read
[the study guide](../skills/ml-collider/references/studies.md).

For offline installation set PIP_NO_INDEX=1 and PIP_FIND_LINKS to an
absolute wheel directory containing all dependencies for your platform.
If dependency resolution fails, inspect the first missing wheel, check
the Python version and architecture, and retry in a fresh location.
Never silently change pins. A failed environment creation can leave a
partial directory. Remove it only after checking its location and contents.

Upgrade with --force after preserving your packages and environment.
An existing recognized Skill is backed up beside the skills parent.
Keep the printed backup path. To restore, move the new Skill aside, copy
the backup back as ml-collider and verify it with verify_skill.py.
To uninstall, close running sessions, inspect the exact installation and
remove only that Skill directory and any dedicated environment you created.
Keep private workspaces, backups and access records.

## Install from source

Obtain the actual repository URL and tag from the release owner.
In Bash set REPOSITORY_URL and RELEASE_TAG to those verified values.

~~~bash
git clone --branch "$RELEASE_TAG" --single-branch "$REPOSITORY_URL" MLCollider
cd MLCollider
PYTHON=python3.9 bash install.sh --target pi --venv "$HOME/mc-source-env"
~~~

On Windows use the same git command with PowerShell variables and run
the Python installer from the Windows PowerShell section with a different environment
path. Use separate test profiles when comparing installations. Use the [manual checks](quickstart.md#manual-checks) with that environment. Developers can run
python tools/bundle.py --check and python -m unittest discover -s tests
from the checkout. The source checkout also includes docs/acceptance.md.

On Windows, the test suite creates nested run directories under the system
temporary folder. If a test reports a projected path length warning or
fails to write a long prediction filename, retry in a new PowerShell window
with a short private temporary folder. Set $python to the analysis interpreter. Replace the example path with a
new directory you can write to. These variables apply to this session.

~~~powershell
$tmp = New-Item -ItemType Directory -Path "C:\mc-qa-tmp"
$env:TEMP = $env:TMP = $env:TMPDIR = $tmp.FullName
& $python -m unittest discover -s tests
~~~

## Privacy and license

Use a separate workspace. Never distribute research inputs, fitted models,
predictions, executed notebooks, private cards or access records. Review
Python extensions and trust the origin of frozen packages before execution.
Keep the freeze digest independently. See LICENSE for software rights.
