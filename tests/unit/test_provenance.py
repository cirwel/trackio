import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import trackio
from trackio import cli, provenance
from trackio.sqlite_storage import SQLiteStorage


@pytest.fixture(autouse=True)
def no_ambient_job(monkeypatch):
    for name in ("HF_JOB_ID", "HF_JOB_OWNER", "HF_JOB_FLAVOR", "HF_JOB_IMAGE"):
        monkeypatch.delenv(name, raising=False)


@pytest.fixture
def script(tmp_path, monkeypatch):
    path = tmp_path / "train.py"
    path.write_text("print('training')\n")
    monkeypatch.setattr(provenance, "entry_script", lambda: path)
    return path


def _logged_config(project, run):
    return SQLiteStorage.get_run_config(project, run)


def _make_run(project, run):
    trackio.init(project=project, name=run, config={"lr": 0.1})
    trackio.log({"loss": 1.0})
    trackio.finish()


def test_init_records_code_and_environment(temp_dir, script, monkeypatch):
    monkeypatch.delenv("HF_JOB_ID", raising=False)
    _make_run("prov", "run-a")

    config = _logged_config("prov", "run-a")
    assert config["_Code"]["path"] == "train.py"
    assert config["_Code"]["sha256"] == provenance.sha256_file(script)
    assert config["_Environment"]["python"]
    assert "trackio" in config["_Environment"]["packages"]
    assert "_Job" not in config


def test_init_records_hf_job(temp_dir, script, monkeypatch):
    monkeypatch.setenv("HF_JOB_ID", "abc123")
    monkeypatch.setenv("HF_JOB_OWNER", "someone")
    monkeypatch.setenv("HF_JOB_FLAVOR", "a10g-small")
    _make_run("prov", "run-job")

    job = _logged_config("prov", "run-job")["_Job"]
    assert job == {
        "id": "abc123",
        "owner": "someone",
        "flavor": "a10g-small",
        "url": "https://huggingface.co/jobs/someone/abc123",
    }


def test_provenance_can_be_disabled(temp_dir, script, monkeypatch):
    monkeypatch.setenv("TRACKIO_RECORD_PROVENANCE", "0")
    _make_run("prov", "run-off")

    config = _logged_config("prov", "run-off")
    assert "_Code" not in config and "_Environment" not in config


def test_verify_against_local_file(temp_dir, script, tmp_path, monkeypatch):
    monkeypatch.delenv("HF_JOB_ID", raising=False)
    _make_run("prov", "run-a")
    configs = {"run-a": _logged_config("prov", "run-a")}

    same = provenance.verify_project_code("prov", configs, files=[script])
    assert same[0]["ok"] and same[0]["matches_local"]

    edited = tmp_path / "edited" / "train.py"
    edited.parent.mkdir()
    edited.write_text("print('training, but different')\n")
    differs = provenance.verify_project_code("prov", configs, files=[edited])
    assert not differs[0]["ok"] and not differs[0]["matches_local"]
    assert differs[0]["problems"] == [
        "train.py: recorded hash differs from the local file"
    ]


@pytest.fixture
def helper_module(tmp_path, monkeypatch):
    helper = tmp_path / "helper_model.py"
    helper.write_text("WIDTH = 4\n")
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "helper_model", raising=False)
    importlib.import_module("helper_model")
    yield helper
    sys.modules.pop("helper_model", None)


def test_init_records_local_modules(temp_dir, script, helper_module, monkeypatch):
    monkeypatch.delenv("HF_JOB_ID", raising=False)
    _make_run("prov", "run-mod")

    code = _logged_config("prov", "run-mod")["_Code"]
    assert code["files"] == {"helper_model.py": provenance.sha256_file(helper_module)}

    configs = {"run-mod": _logged_config("prov", "run-mod")}
    rows = provenance.verify_project_code(
        "prov", configs, files=[script, helper_module]
    )
    assert rows[0]["ok"] and rows[0]["matches_local"]


def test_local_modules_skip_relative_and_missing_files(script, monkeypatch):
    monkeypatch.setitem(sys.modules, "rel_mod", SimpleNamespace(__file__="_ops.py"))
    gone = script.parent / "gone.py"
    monkeypatch.setitem(sys.modules, "gone_mod", SimpleNamespace(__file__=str(gone)))

    assert provenance.local_modules(script) == {}
    assert provenance.code_provenance(script)["sha256"] == provenance.sha256_file(
        script
    )


def _fake_job(monkeypatch, executed: dict[str, str], stage: str = "COMPLETED"):
    volume = SimpleNamespace(
        mount_path="/data", source="someone/jobs-artifacts", path="20260101-abc"
    )
    monkeypatch.setattr(
        provenance.huggingface_hub,
        "inspect_job",
        lambda job_id, namespace=None, token=None: SimpleNamespace(
            status=SimpleNamespace(stage=stage), volumes=[volume]
        ),
    )
    downloads = []

    def download(bucket_id, files, raise_on_missing_files=False, token=None):
        for remote, local in files:
            downloads.append((bucket_id, remote))
            name = remote.rsplit("/", 1)[-1]
            if name in executed:
                Path(local).write_text(executed[name])

    monkeypatch.setattr(provenance.huggingface_hub, "download_bucket_files", download)
    return downloads


def test_verify_against_executed_job_files(
    temp_dir, script, helper_module, monkeypatch
):
    monkeypatch.setenv("HF_JOB_ID", "abc123")
    monkeypatch.setenv("HF_JOB_OWNER", "someone")
    _make_run("prov", "run-job")
    configs = {"run-job": _logged_config("prov", "run-job")}
    sources = {"train.py": script.read_text(), "helper_model.py": "WIDTH = 4\n"}

    downloads = _fake_job(monkeypatch, sources)
    rows = provenance.verify_project_code("prov", configs)
    assert rows[0]["ok"] and rows[0]["matches_executed"]
    assert sorted(downloads) == [
        ("someone/jobs-artifacts", "20260101-abc/helper_model.py"),
        ("someone/jobs-artifacts", "20260101-abc/train.py"),
    ]

    _fake_job(monkeypatch, {**sources, "helper_model.py": "WIDTH = 8\n"})
    rows = provenance.verify_project_code("prov", configs)
    assert not rows[0]["ok"]
    assert rows[0]["problems"] == ["helper_model.py: the job ran different code"]

    _fake_job(monkeypatch, sources, stage="ERROR")
    rows = provenance.verify_project_code("prov", configs)
    assert not rows[0]["ok"] and "job status is ERROR" in rows[0]["problems"]


def test_cli_verify_exit_codes(temp_dir, script, tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("HF_JOB_ID", raising=False)
    _make_run("prov", "run-a")

    monkeypatch.setattr(
        "sys.argv",
        ["trackio", "verify", "--project", "prov", "--file", str(script)],
    )
    cli.main()
    assert "OK" in capsys.readouterr().out

    other = tmp_path / "other.py"
    other.write_text("pass\n")
    monkeypatch.setattr(
        "sys.argv",
        ["trackio", "verify", "--project", "prov", "--file", str(other)],
    )
    with pytest.raises(SystemExit) as exc:
        cli.main()
    assert exc.value.code == 1


def _write_dist_info(
    site_packages: Path,
    dist_name: str,
    script_name: str,
    entry_value: str,
    record_relpath: str,
) -> None:
    dist_info = site_packages / f"{dist_name}-0.1.0.dist-info"
    dist_info.mkdir(parents=True)
    (dist_info / "METADATA").write_text(f"Metadata-Version: 2.1\nName: {dist_name}\n")
    (dist_info / "entry_points.txt").write_text(
        f"[console_scripts]\n{script_name} = {entry_value}\n"
    )
    (dist_info / "RECORD").write_text(f"{record_relpath},,\n")


def test_entry_script_resolves_editable_console_script_via_record(
    tmp_path, monkeypatch
):
    venv = tmp_path / "venv"
    site_packages = venv / "lib" / "site-packages"
    scripts_dir = venv / "bin"
    scripts_dir.mkdir(parents=True)
    launcher = scripts_dir / "my-trainer"
    launcher.write_text("#!/usr/bin/env python\nfrom mypkg.cli import main\nmain()\n")
    _write_dist_info(
        site_packages,
        "mypkg",
        "my-trainer",
        "mypkg.cli:main",
        "../../bin/my-trainer",
    )

    pkg_dir = tmp_path / "src" / "mypkg"
    pkg_dir.mkdir(parents=True)
    cli_file = pkg_dir / "cli.py"
    cli_file.write_text("def main():\n    pass\n")
    helper_file = pkg_dir / "helper.py"
    helper_file.write_text("VALUE = 1\n")

    monkeypatch.syspath_prepend(str(site_packages))
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__=str(launcher))
    )
    monkeypatch.setitem(
        sys.modules, "mypkg.cli", SimpleNamespace(__file__=str(cli_file))
    )
    monkeypatch.setitem(
        sys.modules, "mypkg.helper", SimpleNamespace(__file__=str(helper_file))
    )

    assert provenance.entry_script() == cli_file.resolve()
    code = provenance.code_provenance()
    assert code is not None
    assert code["path"] == "cli.py"
    assert code["sha256"] == provenance.sha256_file(cli_file)
    assert code["files"] == {"helper.py": provenance.sha256_file(helper_file)}


@pytest.mark.parametrize(
    ("launcher_name", "main_file_suffix", "simulate_nt"),
    [
        ("my-trainer.exe", "__main__.py", False),
        ("MY-TRAINER.EXE", "__main__.py", True),
    ],
)
def test_entry_script_resolves_windows_exe_console_script_launchers(
    tmp_path, monkeypatch, launcher_name, main_file_suffix, simulate_nt
):
    venv = tmp_path / "venv"
    site_packages = venv / "Lib" / "site-packages"
    scripts_dir = venv / "Scripts"
    scripts_dir.mkdir(parents=True)
    launcher = scripts_dir / launcher_name
    launcher.write_bytes(b"stub")
    _write_dist_info(
        site_packages,
        "mypkg",
        "my-trainer",
        "mypkg.cli:main",
        f"../../Scripts/{launcher_name}",
    )

    cli_file = tmp_path / "src" / "mypkg" / "cli.py"
    cli_file.parent.mkdir(parents=True)
    cli_file.write_text("def main():\n    pass\n")

    if simulate_nt:
        monkeypatch.setattr(sys, "platform", "win32")
    monkeypatch.syspath_prepend(str(site_packages))
    monkeypatch.setitem(
        sys.modules,
        "__main__",
        SimpleNamespace(__file__=str(launcher / main_file_suffix)),
    )
    monkeypatch.setitem(
        sys.modules, "mypkg.cli", SimpleNamespace(__file__=str(cli_file))
    )
    monkeypatch.setattr(sys, "argv", [str(scripts_dir / "my-trainer")])

    assert provenance.entry_script() == cli_file.resolve()


def test_entry_script_unresolved_exe_zipapp_and_malformed_record(tmp_path, monkeypatch):
    venv = tmp_path / "venv"
    site_packages = venv / "Lib" / "site-packages"
    scripts_dir = venv / "Scripts"
    scripts_dir.mkdir(parents=True)

    # 1. Unresolved Windows .exe (e.g. third-party site-packages tool) returns None,
    #    even when sys.argv[0] still points to the existing .exe file.
    wheel_exe = scripts_dir / "pytest.exe"
    wheel_exe.write_bytes(b"stub")
    wheel_cli = site_packages / "pytest" / "__init__.py"
    wheel_cli.parent.mkdir(parents=True)
    wheel_cli.write_text("pass\n")
    _write_dist_info(
        site_packages,
        "pytest-fake",
        "pytest",
        "pytest:main",
        "../../Scripts/pytest.exe",
    )
    monkeypatch.syspath_prepend(str(site_packages))
    monkeypatch.setitem(
        sys.modules,
        "__main__",
        SimpleNamespace(__file__=str(wheel_exe / "__main__.py")),
    )
    monkeypatch.setitem(sys.modules, "pytest", SimpleNamespace(__file__=str(wheel_cli)))
    for argv0 in (str(scripts_dir / "pytest"), str(wheel_exe)):
        monkeypatch.setattr(sys, "argv", [argv0])
        assert provenance.entry_script() is None

    # 2. Non-.exe archives (e.g. .pyz zipapps) are not unwrapped as Windows .exe stubs.
    zipapp = tmp_path / "tool.pyz"
    zipapp.write_bytes(b"zipapp")
    monkeypatch.setitem(
        sys.modules,
        "__main__",
        SimpleNamespace(__file__=str(zipapp / "__main__.py")),
    )
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "nonexistent")])
    assert provenance.entry_script() is None

    # 3. Malformed RECORD payloads (invalid UTF-8, non-integer size, extra columns)
    #    fall back cleanly instead of raising UnicodeDecodeError / ValueError / TypeError.
    for idx, payload in enumerate(
        (
            b"\xff\xfe\x00invalid-utf8",
            b"../../Scripts/broken-cli-1,,not-an-int\n",
            b"../../Scripts/broken-cli-2,,12,extra-col\n",
        )
    ):
        name = f"broken-cli-{idx}"
        bad_launcher = scripts_dir / name
        bad_launcher.write_text("#!/usr/bin/env python\n")
        dist_info = site_packages / f"brokenpkg_{idx}-0.1.0.dist-info"
        dist_info.mkdir(parents=True)
        (dist_info / "METADATA").write_text(
            f"Metadata-Version: 2.1\nName: brokenpkg-{idx}\n"
        )
        (dist_info / "entry_points.txt").write_text(
            f"[console_scripts]\n{name} = brokenpkg_{idx}.cli:main\n"
        )
        (dist_info / "RECORD").write_bytes(payload)
        monkeypatch.setitem(
            sys.modules, "__main__", SimpleNamespace(__file__=str(bad_launcher))
        )
        monkeypatch.setattr(sys, "argv", [str(bad_launcher)])
        assert provenance.entry_script() == bad_launcher.resolve()


def test_entry_script_guards_non_record_site_packages_and_ambiguous(
    tmp_path, monkeypatch
):
    venv = tmp_path / "venv"
    site_packages = venv / "lib" / "site-packages"
    scripts_dir = venv / "bin"
    scripts_dir.mkdir(parents=True)

    # 1. Unrelated script with the same name outside RECORD is left alone.
    user_script = tmp_path / "my-trainer"
    user_script.write_text("print('local script')\n")
    launcher = scripts_dir / "my-trainer"
    launcher.write_text("#!/usr/bin/env python\n")
    _write_dist_info(
        site_packages,
        "mypkg",
        "my-trainer",
        "mypkg.cli:main",
        "../../bin/my-trainer",
    )
    editable_cli = tmp_path / "src" / "mypkg" / "cli.py"
    editable_cli.parent.mkdir(parents=True)
    editable_cli.write_text("def main():\n    pass\n")

    monkeypatch.syspath_prepend(str(site_packages))
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__=str(user_script))
    )
    monkeypatch.setitem(
        sys.modules, "mypkg.cli", SimpleNamespace(__file__=str(editable_cli))
    )
    assert provenance.entry_script() == user_script.resolve()

    # 2. Third-party tool installed in site-packages (e.g. pytest) is not swapped.
    wheel_launcher = scripts_dir / "thirdparty"
    wheel_launcher.write_text("#!/usr/bin/env python\n")
    wheel_cli = site_packages / "thirdparty" / "cli.py"
    wheel_cli.parent.mkdir(parents=True)
    wheel_cli.write_text("def main():\n    pass\n")
    _write_dist_info(
        site_packages,
        "thirdparty",
        "thirdparty",
        "thirdparty.cli:main",
        "../../bin/thirdparty",
    )
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__=str(wheel_launcher))
    )
    monkeypatch.setitem(
        sys.modules, "thirdparty.cli", SimpleNamespace(__file__=str(wheel_cli))
    )
    assert provenance.entry_script() == wheel_launcher.resolve()

    # 3. Unloaded entry-point module falls back without importing it (proven via importable sentinel).
    sentinel_root = tmp_path / "sentinel_src"
    sentinel_pkg = sentinel_root / "unloaded_boom"
    sentinel_pkg.mkdir(parents=True)
    (sentinel_pkg / "__init__.py").write_text(
        "raise AssertionError('must not import')\n"
    )
    (sentinel_pkg / "cli.py").write_text("raise AssertionError('must not import')\n")
    sentinel_launcher = scripts_dir / "boom-cli"
    sentinel_launcher.write_text("#!/usr/bin/env python\n")
    _write_dist_info(
        site_packages,
        "unloaded-boom",
        "boom-cli",
        "unloaded_boom.cli:main",
        "../../bin/boom-cli",
    )
    monkeypatch.syspath_prepend(str(sentinel_root))
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__=str(sentinel_launcher))
    )
    monkeypatch.delitem(sys.modules, "unloaded_boom", raising=False)
    monkeypatch.delitem(sys.modules, "unloaded_boom.cli", raising=False)
    assert provenance.entry_script() == sentinel_launcher.resolve()

    # 4. Conflicting RECORD ownership across two distributions is rejected before
    #    module/locality filtering (even when the second owner is unloaded or in site-packages).
    _write_dist_info(
        site_packages,
        "otherpkg",
        "my-trainer",
        "otherpkg.cli:main",
        "../../bin/my-trainer",
    )
    monkeypatch.setitem(
        sys.modules, "__main__", SimpleNamespace(__file__=str(launcher))
    )
    monkeypatch.setitem(
        sys.modules, "mypkg.cli", SimpleNamespace(__file__=str(editable_cli))
    )
    monkeypatch.delitem(sys.modules, "otherpkg.cli", raising=False)
    assert provenance.entry_script() == launcher.resolve()
