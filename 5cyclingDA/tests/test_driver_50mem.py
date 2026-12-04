"""Behavior checks for the one-file 50-member driver (no cluster jobs)."""
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import shutil
from unittest import mock

import netCDF4 as nc
import numpy as np


DRIVER = Path(__file__).resolve().parents[1] / "run_driver_50mem_cyclingDA.sh"


def load_driver():
    if not DRIVER.is_file():
        raise AssertionError("the new overall 50-member driver is not implemented")
    body = DRIVER.read_text().split("<<'CYCLE_PYTHON'\n", 1)[1].rsplit("\nCYCLE_PYTHON", 1)[0]
    name = "driver_50mem_under_test"
    spec = importlib.util.spec_from_loader(name, loader=None)
    module = importlib.util.module_from_spec(spec)
    module.__file__ = str(DRIVER)
    sys.modules[name] = module
    exec(compile(body, str(DRIVER), "exec"), module.__dict__)
    return module


class ScheduleTests(unittest.TestCase):
    def test_hourly_windows_and_final_free_forecast(self):
        d = load_driver()
        actual = [(c.tag, c.end_tag, c.hours, c.lags, c.lacc_tags) for c in d.cycles()]
        self.assertEqual(actual, [
            ("10_00_00", "10_01_00", 1, (0, 3, 6), ("10_00_00", "09_21_00", "09_18_00")),
            ("10_01_00", "10_02_00", 1, (0, 4, 7), ("10_01_00", "09_21_00", "09_18_00")),
            ("10_02_00", "10_03_00", 1, (0, 5, 8), ("10_02_00", "09_21_00", "09_18_00")),
            ("10_03_00", "10_09_00", 6, (0, 3, 6), ("10_03_00", "10_00_00", "09_21_00")),
        ])

    def test_switches_select_independent_group_filter_combinations(self):
        d = load_driver()
        cfg = d.Config(project=Path("/project"), scratch=Path("/scratch"))
        self.assertEqual([(e.group, e.filter) for e in d.experiments(cfg)],
                         [(1, "EAKF"), (1, "QCF_RHF"), (2, "EAKF"),
                          (2, "QCF_RHF"), (3, "EAKF"), (3, "QCF_RHF")])
        cfg = d.dataclasses.replace(cfg, groups=(1, 3), filters=("QCF_RHF",))
        self.assertEqual([(e.group, e.filter, e.update_ocean, e.run_ocean)
                          for e in d.experiments(cfg)],
                         [(1, "QCF_RHF", 0, 0), (3, "QCF_RHF", 1, 1)])

    def test_historical_zero_is_preserved_prior_and_not_analysis(self):
        d = load_driver()
        cfg = d.Config(project=Path("/project"), scratch=Path("/scratch"))
        root = Path("/scratch/experiment")
        c = d.cycles()[3]
        self.assertEqual(str(d.input_source(cfg, root, c, c.lacc_times[1], "d02", 15)),
                         "/scratch/experiment/prior/10_00_00/firstguess_d02.mem015")
        self.assertEqual(str(d.input_source(cfg, root, c, c.lacc_times[2], "d02", 15)),
                         "/scratch/2ens_free_fcst/mem015/wrfout_d02_2018-09-09_21:00:00")

    def test_dry_run_needs_no_cluster_and_writes_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "must-not-be-created"
            env = dict(os.environ, PYTHON_EXE=sys.executable, MODE="DRY_RUN", RUN_ROOT=str(root),
                       PROJECT_ROOT="/project",
                       RUN_GROUP_1="0", RUN_GROUP_2="0", RUN_GROUP_3="1",
                       RUN_EAKF="1", RUN_QCF_RHF="0", TZ="Asia/Shanghai")
            result = subprocess.run(["bash", str(DRIVER)], env=env, capture_output=True, text=True)
            self.assertEqual(result.returncode, 0, result.stderr)
            plan = json.loads(result.stdout)
            self.assertEqual(len(plan["experiments"]), 1)
            self.assertEqual(plan["experiments"][0]["cycles"][-1]["end"], "2018-09-10_09:00:00")
            self.assertEqual(plan["experiments"][0]["cycles"][1]["lag_hours"], [0, 4, 7])
            self.assertEqual(plan["boundary_mem001"], "/project/1icbc/mem001/BC/wrfbdy_d01_mem001")
            self.assertEqual(plan["initialization_mem001"], "/project/1icbc/mem001/IC/wrfinput_2018091000_mem001")
            self.assertFalse(root.exists())

    def test_mean_free_forecast_only_changes_the_last_segment(self):
        env = dict(os.environ, PYTHON_EXE=sys.executable, MODE="DRY_RUN", FREE_FORECAST_MODE="mean")
        result = subprocess.run(["bash", str(DRIVER)], env=env, capture_output=True, text=True, check=True)
        plan = json.loads(result.stdout)
        self.assertEqual(plan["members"], 50)
        self.assertEqual([c["forecast_members"] for c in plan["experiments"][0]["cycles"]], [50, 50, 50, 1])


def nc_times(path, moments, variables=()):
    path.parent.mkdir(parents=True, exist_ok=True)
    with nc.Dataset(path, "w") as ds:
        ds.createDimension("Time", len(moments))
        ds.createDimension("DateStrLen", 19)
        ds.createVariable("Times", "S1", ("Time", "DateStrLen"))[:] = np.array(
            [list(s) for s in moments], dtype="S1")
        for name in variables:
            ds.createVariable(name, "f4", ("Time",))[:] = 1


def boundary(path, pairs):
    nc_times(path, [a for a, _ in pairs])
    with nc.Dataset(path, "a") as ds:
        for name, values in [
            ("md___thisbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_", [a for a, _ in pairs]),
            ("md___nextbdytimee_x_t_d_o_m_a_i_n_m_e_t_a_data_", [b for _, b in pairs]),
        ]:
            ds.createVariable(name, "S1", ("Time", "DateStrLen"))[:] = np.array(
                [list(v) for v in values], dtype="S1")


class PreflightProducerTests(unittest.TestCase):
    def test_source_layout_rejects_shared_mutable_outputs_before_work_creation(self):
        d = load_driver()
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "project"
            hx = source / "3create_obs/hx_rttov"
            origin = DRIVER.parents[1] / "3create_obs/hx_rttov"
            for name in ("run_rttov_TrueObs_driver.sh", "run_rttov_ensBT_driver.sh",
                         "run_rttov_TrueObs_LACC_driver.sh", "run_rttov_ensBT_LACC_driver.sh",
                         "profile/2ens_matlab/wrf_rttov_d02_75km_ens_interp.m",
                         "profile/2ens_matlab/d01_run_matlab.sh"):
                target = hx / name
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(origin / name, target)
            # Include the production coordinator, whose own output paths must
            # also be checked before any private workspace is created.
            convert = source / "4assimilation/1convert_obs"
            convert.mkdir(parents=True)
            shutil.copy2(DRIVER.parents[1] / "4assimilation/1convert_obs/run_single_assimilation_test.sh", convert)
            cfg = d.Config(project=source, scratch=Path(tmp))
            d.validate_producer_layout(cfg)
            file = hx / "run_rttov_TrueObs_driver.sh"
            original = file.read_text()
            file.write_text(original.replace("export obs_dir=${work_dir}/3obs_BT", "export obs_dir=/scratch/shared/3obs_BT"))
            with self.assertRaisesRegex(d.DriverError, "obs_dir|mutable|private"):
                d.validate_producer_layout(cfg)
            self.assertFalse(cfg.root.exists())

    def test_converter_work_paths_cannot_be_inherited_from_another_experiment(self):
        d = load_driver()
        cfg = d.Config(project=Path("/project"), scratch=Path("/scratch"))
        root = Path("/scratch/experiment")
        with mock.patch.dict(os.environ, {"CONVERT_TOP_DIR": "/shared", "CONVERT_OUTPUT_DIR": "/shared"}):
            env = d.observation_environment(cfg, root, d.cycles()[0], "LACC")
        expected = "/scratch/experiment/obs/10_00_00/producer/4assimilation/1convert_obs"
        self.assertEqual(env["CONVERT_TOP_DIR"], expected)
        self.assertEqual(env["CONVERT_OUTPUT_DIR"], expected)

    def test_boundary_checks_effective_end_and_continuity(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "validate_boundary"), "effective BC validation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wrfbdy"
            boundary(path, [("2018-09-10_00:00:00", "2018-09-10_06:00:00")])
            with self.assertRaisesRegex(d.DriverError, "06:00:00.*09:00:00"):
                d.validate_boundary(path)
            boundary(path, [("2018-09-10_00:00:00", "2018-09-10_03:00:00"),
                            ("2018-09-10_06:00:00", "2018-09-10_12:00:00")])
            with self.assertRaisesRegex(d.DriverError, "gap"):
                d.validate_boundary(path)
            boundary(path, [("2018-09-10_00:00:00", "2018-09-10_06:00:00"),
                            ("2018-09-10_06:00:00", "2018-09-10_12:00:00")])
            d.validate_boundary(path)

    def test_state_rejects_wrong_time_and_missing_variables(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "validate_state"), "current-state validation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "state"
            nc_times(path, ["2018-09-10_01:00:00"], ["TSK"])
            with self.assertRaisesRegex(d.DriverError, "valid time"):
                d.validate_state(path, d.START, ["TSK"])
            with self.assertRaisesRegex(d.DriverError, "OM_TMP"):
                d.validate_state(path, d.START + d.timedelta(hours=1), ["OM_TMP"])

    def test_observation_settings_bind_irregular_window_and_actual_hx_background(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "observation_environment"), "production configuration is missing")
        cfg = d.Config(project=Path("/project"), scratch=Path("/scratch"))
        root = Path("/scratch/experiment")
        env = d.observation_environment(cfg, root, d.cycles()[1], "LACC")
        self.assertEqual(env["LACC_LAG_HOURS"], "0 4 7")
        self.assertEqual(env["LACC_TIMES"], "10_01_00 09_21_00 09_18_00")
        self.assertEqual(env["NR_SST_BG_DIR"], "/scratch/experiment/prior/10_01_00")
        self.assertEqual(env["NR_SST_BG_MEMBER_PATTERN"], "firstguess_d02.mem{mem:03d}")
        self.assertEqual(env["USE_NR_SST_DIRECTION_FILTER"], "1")
        self.assertEqual((env["RUN_TRUTH"], env["RUN_ENSEMBLE"]), ("1", "1"))
        self.assertEqual(d.observation_environment(cfg, root, d.cycles()[1], "STANDARD")
                         ["USE_NR_SST_DIRECTION_FILTER"], "0")

    def test_private_producer_leaves_sources_unchanged_and_uses_selected_grid(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "prepare_producer"), "private producer preparation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            source = p / "project"
            repo = DRIVER.parents[1]
            for part in ("3create_obs/hx_rttov", "4assimilation/1convert_obs", "plot_scripts"):
                for file in (repo / part).rglob("*"):
                    if file.is_file() and file.suffix in (".sh", ".py", ".m"):
                        target = source / file.relative_to(repo)
                        target.parent.mkdir(parents=True, exist_ok=True)
                        shutil.copy2(file, target)
            run_dir = source / "4assimilation/1convert_obs/run_dir"
            run_dir.mkdir(parents=True, exist_ok=True)
            for name in ("text_to_obs", "rttov_sensor_db.csv", "input.nml"):
                (run_dir / name).write_text("fixture\n")
            original = source / "3create_obs/hx_rttov/run_rttov_TrueObs_driver.sh"
            before = original.read_bytes()
            cfg = d.Config(project=source, scratch=p, hx_domain="d01")
            root = p / "experiment"
            producer = d.prepare_producer(cfg, root)
            self.assertEqual(original.read_bytes(), before)
            legacy = Path("3create_obs/hx_rttov/profile/2ens_matlab/sunAngle.m")
            self.assertEqual((source / legacy).read_bytes(), (producer / legacy).read_bytes())
            private_script = producer / original.relative_to(source)
            self.assertFalse(private_script.is_symlink())
            self.assertIn(str(producer), private_script.read_text())
            matlab = producer / "3create_obs/hx_rttov/profile/2ens_matlab/wrf_rttov_d02_75km_ens_interp.m"
            self.assertIn("wrfout_d01_2018", matlab.read_text())
            self.assertNotIn("wrfout_d02_2018", matlab.read_text())
            self.assertEqual((producer / "NR_wrfout/2domain").resolve(), cfg.nr_dir.resolve())


class SolverTests(unittest.TestCase):
    def test_no_ocean_model_preserves_frozen_ocean_in_prior_without_changing_raw_output(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "publish_next_prior"), "no-ocean WRF output drops required ocean state")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            d.atomic_json(root / "experiment.json", {"signature": "unit", "group": 1, "filter": "EAKF"})
            cycle = d.cycles()[0]
            source = d.prior_file(root, cycle.time, "d02", 1)
            nc_times(source, ["2018-09-10_00:00:00"])
            with nc.Dataset(source, "a") as ds:
                ds.createDimension("south_north", 2)
                ds.createDimension("west_east", 3)
                ds.createDimension("ocean_layer_stag", 30)
                for name in ("XLAT", "XLONG"):
                    ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = 1
                for name in d.OCEAN_VARS.split(","):
                    ds.createVariable(name, "f4", ("Time", "ocean_layer_stag", "south_north", "west_east"))[:] = 290
                    ds[name].units = "fixture_units"
            raw = root / "wrfout/10_00_00/001/wrfout_d02_2018-09-10_01:00:00"
            nc_times(raw, ["2018-09-10_01:00:00"], ["TSK"] + d.ATM_VARS.split(","))
            with nc.Dataset(raw, "a") as ds:
                ds.createDimension("south_north", 2)
                ds.createDimension("west_east", 3)
                for name in ("XLAT", "XLONG"):
                    ds.createVariable(name, "f4", ("Time", "south_north", "west_east"))[:] = 1
            before = raw.read_bytes()
            d.publish_next_prior(root, cycle, "d02", 1, raw)
            target = d.prior_file(root, cycle.end, "d02", 1)
            self.assertFalse(target.is_symlink())
            d.validate_state(target, cycle.end, d.OCEAN_VARS.split(","))
            with nc.Dataset(target) as ds:
                for name in d.OCEAN_VARS.split(","):
                    np.testing.assert_array_equal(ds[name][:], 290)
                    self.assertEqual(ds[name].shape, (1, 30, 2, 3))
                    self.assertEqual(ds[name].units, "fixture_units")
            self.assertEqual(raw.read_bytes(), before)
            d.validate_state(source, cycle.time)

    def test_final_wrf_preparation_uses00_gfs_and_keeps_ocean_analysis(self):
        d = load_driver()
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = d.Config(project=p / "project", scratch=p, dart_work=p / "dart", wrf_static=p / "wrf")
            root = p / "experiment"
            root.mkdir()
            d.atomic_json(root / "experiment.json", {"signature": "unit", "group": 3, "filter": "EAKF"})
            c = d.cycles()[3]
            necessary = cfg.project / "0necessay_files"
            necessary.mkdir(parents=True)
            for dom in d.DOMAINS:
                shutil.copy2(DRIVER.parents[1] / f"0necessay_files/ad_omini_{dom}.py", necessary)
                for member, temp in ((1, 290), (2, 294)):
                    path = root / "analysis" / c.tag / f"analysis_{dom}.mem{member:03d}"
                    nc_times(path, ["2018-09-10_03:00:00"], ("TSK", "XLAT", "XLONG"))
                    with nc.Dataset(path, "a") as ds:
                        ds.createDimension("south_north", 2)
                        ds.createDimension("west_east", 3)
                        ds.createDimension("ocean_layer_stag", 30)
                        ds.createVariable("OM_TMP", "f4", ("Time", "ocean_layer_stag", "south_north", "west_east"))[:] = temp
            nc_times(cfg.ic(1), ["2018-09-10_00:00:00"])
            with nc.Dataset(cfg.ic(1), "a") as ds:
                ds.createDimension("ocean_layer_stag", 30)
                for name, value in (("OM_TINI", 296), ("OM_SINI", 35)):
                    ds.createVariable(name, "f4", ("Time", "ocean_layer_stag"))[:] = value
            boundary(cfg.bc(1), [("2018-09-10_00:00:00", "2018-09-10_06:00:00"),
                                 ("2018-09-10_06:00:00", "2018-09-10_12:00:00")])
            cfg.dart_work.mkdir()
            update = cfg.dart_work / "update_wrf_bc"
            update.write_text("#!/bin/sh\ncmp wrfbdy_d01_orig wrfbdy_d01 && touch boundary_update_called\n")
            update.chmod(0o755)
            cfg.wrf_static.mkdir()
            (cfg.wrf_static / "wrf.exe").write_text("fixture")
            (necessary / "input.nml").write_text("&utilities_nml\n/\n")
            fields = ["run_days", "run_hours", "run_minutes", "run_seconds", "history_interval",
                      "frames_per_outfile", "restart", "input_from_file"]
            fields += [f"{prefix}_{part}" for prefix in ("start", "end")
                       for part in ("year", "month", "day", "hour", "minute", "second")]
            (necessary / "namelist.input.ens").write_text(
                "&time_control\n" + "".join(f" {name}=0,\n" for name in fields) +
                "/\n&domains\n max_dom=1,\n/\n&physics\n sf_ocean_physics=0,\n/\n")
            d.prepare_wrf_member(cfg, root, c, 1)
            work = root / "run_wrf/10_03_00/001"
            text = (work / "namelist.input").read_text()
            self.assertIn("run_hours = 6", text)
            self.assertIn("start_hour = 3, 3", text)
            self.assertIn("end_hour = 9, 9", text)
            self.assertEqual((work / "wrfinput_d01_gfs").resolve(), cfg.ic(1).resolve())
            for dom in d.DOMAINS:
                with nc.Dataset(work / f"wrfinput_{dom}") as ds:
                    np.testing.assert_array_equal(ds["OM_TMP"][:], 290)
                    np.testing.assert_array_equal(ds["OM_TINI"][:], 296)
                    np.testing.assert_array_equal(ds["OM_SINI"][:], 35)

            for member in (1, 2):
                path = cfg.bc(member)
                if member == 2:
                    boundary(path, [("2018-09-10_00:00:00", "2018-09-10_06:00:00"),
                                    ("2018-09-10_06:00:00", "2018-09-10_12:00:00")])
                with nc.Dataset(path, "a") as ds:
                    ds.createVariable("U_BXS", "f4", ("Time",))[:] = [member, 2 * member]
                    ds.createVariable("U_BTXS", "f4", ("Time",))[:] = [3 * member, 4 * member]
            submitted = []

            class InlineWrf:
                def __init__(self, config): pass

                def submit(self, job_dir, script, name, tasks, queue, members=()):
                    submitted.append(tuple(members))
                    mean_work = root / "run_wrf" / c.tag / "mean"
                    if not (mean_work / "boundary_update_called").is_file():
                        raise AssertionError("boundary updater was not called before WRF")
                    with nc.Dataset(mean_work / "wrfbdy_d01_orig") as ds:
                        np.testing.assert_array_equal(ds["U_BXS"][:], [1.5, 3])
                        np.testing.assert_array_equal(ds["U_BTXS"][:], [4.5, 6])
                    for domain in d.DOMAINS:
                        with nc.Dataset(mean_work / f"wrfinput_{domain}") as ds:
                            np.testing.assert_array_equal(ds["OM_TMP"][:], 292)
                            np.testing.assert_array_equal(ds["OM_TINI"][:], 296)
                            np.testing.assert_array_equal(ds["OM_SINI"][:], 35)
                    for output, moment in d.expected_wrf_files(mean_work, c):
                        nc_times(output, [d.stamp(moment)], ("TSK",))
                    (mean_work / "wrf_done").write_text("unit:" + c.tag)
                    return "1"

                def wait(self, *args, **kwargs): return True

            cfg = d.dataclasses.replace(cfg, free_forecast_mode="mean")
            with mock.patch.object(d, "MEMBERS", (1, 2)), mock.patch.object(d, "LSF", InlineWrf):
                d.forecast(cfg, root, c)
            self.assertEqual(submitted, [(1,)])
            self.assertTrue((root / "wrfout/10_03_00/mean/wrfout_d02_2018-09-10_09:00:00").is_file())
            self.assertFalse((root / "prior/10_09_00").exists())

    def test_mean_boundaries_reject_mismatched_record_times(self):
        d = load_driver()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            first, second, destination = (root / name for name in ("first.nc", "second.nc", "mean.nc"))
            for path, end in ((first, "2018-09-10_06:00:00"), (second, "2018-09-10_07:00:00")):
                boundary(path, [("2018-09-10_00:00:00", end)])
                with nc.Dataset(path, "a") as ds:
                    ds.createVariable("U_BXS", "f4", ("Time",))[:] = 1
            with self.assertRaisesRegex(d.DriverError, "incompatible md___nextbdytime"):
                d.write_wrf_mean([first, second], destination, boundary=True)
            self.assertFalse(destination.exists())

    def test_resume_identity_includes_linked_physics_tables_and_rttov_dependencies(self):
        d = load_driver()
        self.assertIn("rttov_root", d.Config.__dataclass_fields__, "RTTOV inputs are not part of configured runtime identity")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = d.Config(project=p / "project", scratch=p, wrf_static=p / "wrf",
                           dart_work=p / "dart", dart_templates=p / "templates", rttov_root=p / "rttov")
            paths = [cfg.bc(1), cfg.ic(1)]
            paths += [cfg.initial_dir / f"firstguess_{dom}.mem001" for dom in d.DOMAINS]
            paths += [cfg.history_dir / "mem001" / f"wrfout_d02_{d.stamp(d.START - d.timedelta(hours=h))}" for h in (3, 6)]
            paths += [cfg.nr_dir / f"wrfout_d02_{d.stamp(t)}" for t in {t for c in d.cycles() for t in c.lacc_times}]
            paths += [cfg.project / f"0necessay_files/{name}" for name in ("input.nml", "namelist.input.ens", "ad_omini_d01.py", "ad_omini_d02.py")]
            paths += [cfg.project / "4assimilation/1convert_obs/run_dir" / name for name in ("input.nml", "rttov_sensor_db.csv", "text_to_obs")]
            paths += [cfg.templates / name for name in ("input.nml.air", "rttov_sensor_db.csv", "rtcoef_noaa_18_amsua.dat")]
            paths += [cfg.dart_work / name for name in ("filter", "update_wrf_bc")]
            paths += [cfg.wrf_static / "wrf.exe", p / "table-target",
                      cfg.rttov_root / "bin/example_fwd.exe",
                      cfg.rttov_root / "rtcoef_rttov12/rttov7pred54L/rtcoef_noaa_18_amsua.dat"]
            for file in paths:
                file.parent.mkdir(parents=True, exist_ok=True)
                file.write_text("fixture")
            table = cfg.wrf_static / "LANDUSE.TBL"
            table.symlink_to(p / "table-target")
            with mock.patch.object(d, "MEMBERS", (1,)), mock.patch.object(d, "producer_sources", return_value=[]):
                signature, _ = d.experiment_signature(cfg, d.Experiment(1, "EAKF"))
                for file in (p / "table-target", cfg.templates / "rtcoef_noaa_18_amsua.dat", cfg.rttov_root / "bin/example_fwd.exe"):
                    before, stat = file.read_bytes(), file.stat()
                    file.write_bytes(b"changed")  # same byte length, restore mtime
                    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))
                    changed, _ = d.experiment_signature(cfg, d.Experiment(1, "EAKF"))
                    self.assertNotEqual(signature, changed, str(file))
                    file.write_bytes(before)
                    os.utime(file, ns=(stat.st_atime_ns, stat.st_mtime_ns))

    def test_overall_run_reaches09_and_resumes_without_reproducing_observations(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "run"), "overall RUN entry point is missing")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = d.Config(project=p / "project", scratch=p, groups=(3,), filters=("EAKF",))
            for domain in d.DOMAINS:
                for member in (1, 2):
                    nc_times(cfg.initial_dir / f"firstguess_{domain}.mem{member:03d}",
                             ["2018-09-10_00:00:00"])
            def producer(config, root, cycle):
                files = {}
                for mode in ("STANDARD", "LACC"):
                    path = root / "obs" / cycle.tag / mode
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text(mode)
                    files[mode] = path
                return files
            def forecast(config, root, cycle):
                for domain in d.DOMAINS:
                    for member in (1, 2):
                        nc_times(d.prior_file(root, cycle.end, domain, member), [d.stamp(cycle.end)])
            # Solvers and the production chain have separate integration tests;
            # here replace those external stages, keeping the top-level state
            # machine, actual files, identity checks and observation checkpoints.
            with mock.patch.object(d, "MEMBERS", (1, 2)), \
                    mock.patch.object(d, "preflight"), \
                    mock.patch.object(d, "experiment_signature", return_value=("unit", {})), \
                    mock.patch.object(d, "produce_observations", side_effect=producer), \
                    mock.patch.object(d, "assimilate"), \
                    mock.patch.object(d, "forecast", side_effect=forecast):
                d.run(cfg)
                root = cfg.root / "oceanAssim1Run1/EAKF"
                d.validate_state(d.prior_file(root, d.cycles()[-1].end, "d02", 2), d.cycles()[-1].end)
                self.assertTrue((root / "complete.json").is_file())
                with mock.patch.object(d, "produce_observations", side_effect=AssertionError("must reuse completed observations")):
                    d.run(d.dataclasses.replace(cfg, resume=True))

    def test_wrf_retries_only_failed_members_and_resumes_from_archived_outputs(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "forecast"), "WRF forecast/resume orchestration is missing")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = d.Config(project=p, scratch=p, resume=False)
            root = p / "experiment"
            root.mkdir()
            d.atomic_json(root / "experiment.json", {"signature": "unit", "group": 2, "filter": "EAKF"})
            c = d.cycles()[0]
            submitted, prepared = [], []
            variables = (d.ATM_VARS + "," + d.OCEAN_VARS + ",TSK").split(",")
            class InlineWrf:
                def __init__(self, config): pass
                def submit(self, work, script, name, tasks, queue, members=()):
                    submitted.append(tuple(members))
                    for member in members:
                        mdir = root / "run_wrf" / c.tag / f"{member:03d}"
                        mdir.mkdir(parents=True, exist_ok=True)
                        for minute in (0, 30, 60):
                            moment = c.time + d.timedelta(minutes=minute)
                            for domain in d.DOMAINS:
                                nc_times(mdir / f"wrfout_{domain}_{d.stamp(moment)}",
                                         [d.stamp(moment)], variables)
                        (mdir / "wrf_done").write_text("unit:" + c.tag)
                    return str(len(submitted))
                # Even complete-looking output must not override a confirmed
                # EXIT for member2. Only its later successful attempt is usable.
                def wait(self, *args, **kwargs): return len(submitted) != 1
                def states(self, job_id, members=()):
                    return ["DONE" if m == 1 or len(submitted) > 1 else "EXIT" for m in members]
            def prepare(config, experiment_root, cycle, member):
                prepared.append(member)
            with mock.patch.object(d, "MEMBERS", (1, 2)), mock.patch.object(d, "LSF", InlineWrf), \
                    mock.patch.object(d, "prepare_wrf_member", side_effect=prepare):
                d.forecast(cfg, root, c)
                self.assertEqual(submitted, [(1, 2), (2,)])
                self.assertEqual(prepared, [1, 2, 2])
                target = root / "prior/10_01_00/firstguess_d02.mem002"
                self.assertTrue(target.is_file())
                self.assertIn("wrfout/10_00_00/002", str(target.resolve()))
                shutil.rmtree(root / "run_wrf")
                d.forecast(d.dataclasses.replace(cfg, resume=True), root, c)
                self.assertEqual(len(submitted), 2)

    def test_two_passes_use_same_prior_and_only_first_pass_ocean_is_transplanted(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "assimilate"), "two-stage assimilation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            cfg = d.Config(project=p / "project", scratch=p, dart_work=p / "dart-bin",
                           dart_templates=p / "templates", dart_mpi="bash")
            root = p / "experiment"
            root.mkdir()
            d.atomic_json(root / "experiment.json", {"signature": "unit", "group": 3, "filter": "EAKF"})
            template = ("&filter_nml\n ens_size=50,\n input_state_file_list='old',\n"
                        " output_state_file_list='old',\n inf_flavor=5,0,\n inf_initial=1.5,1.02,\n"
                        " inf_initial_from_restart=.false.,.false.,\n"
                        " inf_sd_initial_from_restart=.false.,.false.,\n/\n"
                        "&model_nml\n num_domains=2,\n assimilation_period_seconds=21600,\n/\n"
                        "&algorithm_info_nml\n qceff_table_filename='old.csv',\n/\n")
            cfg.templates.mkdir()
            for name in ("input.nml.inflateOcean", "input.nml.all", "input.nml.air"):
                (cfg.templates / name).write_text(template)
            for name in ("rttov_sensor_db.csv", "rtcoef_noaa_18_amsua.dat"):
                (cfg.templates / name).write_text("fixture")
            cfg.dart_work.mkdir()
            (cfg.dart_work / "filter").write_text("exit 0\n")
            variables = (d.ATM_VARS + "," + d.OCEAN_VARS).split(",")
            for cycle in d.cycles():
                for domain in d.DOMAINS:
                    for member in (1, 2):
                        path = d.prior_file(root, cycle.time, domain, member)
                        nc_times(path, [d.stamp(cycle.time)], variables)
            obs = {mode: p / mode for mode in ("LACC", "STANDARD")}
            for mode, file in obs.items():
                file.write_text(mode)

            # The external DART executable is replaced with deterministic state
            # files; the driver still builds lists, namelists, invokes NCO and
            # writes/checks real NetCDF analyses.
            class InlineDart:
                def __init__(self, config): pass
                def submit(self, work, script, name, tasks, queue, members=()):
                    ocean = (work / "obs_seq.out").read_text() == "LACC"
                    for domain in d.DOMAINS:
                        paths = (work / f"input_list_{domain}.txt").read_text().splitlines()
                        for i, source in enumerate(paths, 1):
                            output = work / f"output_{domain}.mem{i:03d}"
                            shutil.copy2(source, output)
                            with nc.Dataset(output, "a") as ds:
                                for var in d.ATM_VARS.split(","):
                                    ds[var][:] += 50 if ocean else 2
                                for var in d.OCEAN_VARS.split(","):
                                    ds[var][:] += 5 if ocean else 99
                        for statistic in ("mean", "sd"):
                            shutil.copy2(paths[0], work / f"output_priorinf_{statistic}_{domain}.nc")
                    (work / "dart_done").touch()
                    return "77"
                def wait(self, *args, **kwargs): return True

            original_checked = d.checked
            def external(command, **kwargs):
                if command[0] == "ncks":
                    with nc.Dataset(command[-2]) as source, nc.Dataset(command[-1], "a") as target:
                        for var in command[3].split(","):
                            target[var][:] = source[var][:]
                    return subprocess.CompletedProcess(command, 0)
                return original_checked(command, **kwargs)
            with mock.patch.object(d, "MEMBERS", (1, 2)), mock.patch.object(d, "LSF", InlineDart), \
                    mock.patch.object(d, "checked", side_effect=external):
                previous = None
                for cycle in d.cycles():
                    d.assimilate(cfg, root, cycle, obs)
                    for stage in ("ocean", "atmosphere"):
                        work = root / "dart" / cycle.tag / stage / "work"
                        expected = r"\.false\.,\s*\.false\." if previous is None else r"\.true\.,\s*\.false\."
                        for option in ("inf_initial_from_restart", "inf_sd_initial_from_restart"):
                            self.assertRegex((work / "input.nml").read_text(), rf"{option}\s*=\s*{expected}")
                        for domain in ("d01", "d02"):
                            for statistic in ("mean", "sd"):
                                target = work / f"input_priorinf_{statistic}_{domain}.nc"
                                if previous is None:
                                    self.assertFalse(target.exists())
                                    continue
                                source = (root / "dart" / previous.tag / stage / "work"
                                          / f"output_priorinf_{statistic}_{domain}.nc")
                                self.assertTrue(target.is_symlink())
                                self.assertEqual(target.resolve(), source.resolve())
                                d.validate_state(target, previous.time, variables)
                    previous = cycle
                missing = root / "dart/10_02_00/ocean/work/output_priorinf_sd_d02.nc"
                held = missing.with_suffix(".saved")
                missing.rename(held)
                try:
                    shutil.rmtree(root / "dart/10_03_00/ocean")
                    with self.assertRaisesRegex(d.DriverError, r"10_02_00/ocean/work/output_priorinf_sd_d02\.nc"):
                        d.run_dart_stage(cfg, root, d.cycles()[3], "ocean", "input.nml.inflateOcean", obs["LACC"])
                    self.assertFalse((root / "dart/10_03_00/ocean/work/dart_done").exists())
                finally:
                    held.rename(missing)
            analysis = root / "analysis/10_00_00/analysis_d02.mem002"
            with nc.Dataset(analysis) as ds:
                self.assertEqual(float(ds["THM"][0]), 3.0)
                self.assertEqual(float(ds["OM_TMP"][0]), 6.0)
            with nc.Dataset(d.prior_file(root, d.START, "d02", 2)) as ds:
                self.assertEqual(float(ds["OM_TMP"][0]), 1.0)
            for stage in ("ocean", "atmosphere"):
                work = root / "dart/10_00_00" / stage / "work"
                self.assertEqual((work / "input_list_d02.txt").read_text().splitlines()[1],
                                 str(d.prior_file(root, d.START, "d02", 2)))
                self.assertIn("qceff_table_filename = ''", (work / "input.nml").read_text())

    def test_namelist_edits_are_scoped_and_preserve_other_template_parameters(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "write_namelist"), "namelist writer is missing")
        with tempfile.TemporaryDirectory() as tmp:
            source, target = Path(tmp) / "source", Path(tmp) / "target"
            source.write_text("&filter_nml\n ens_size=6,\n inf_initial=1.5,1.02,\n/\n"
                              "&closest_member_tool_nml\n ens_size=50,\n/\n"
                              "&algorithm_info_nml\n qceff_table_filename='old.csv',\n/\n")
            d.write_namelist(source, target, {"filter_nml.ens_size": "50",
                                             "algorithm_info_nml.qceff_table_filename": "''"})
            text = target.read_text()
            self.assertIn("ens_size = 50", text)
            self.assertIn("inf_initial=1.5,1.02", text)
            self.assertIn("ens_size=50", text)
            self.assertIn("qceff_table_filename = ''", text)
            with self.assertRaisesRegex(d.DriverError, "missing"):
                d.write_namelist(source, target, {"model_nml.num_domains": "2"})

    def test_failed_solver_scripts_do_not_write_completion_markers(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "wrf_job_script"), "WRF worker generation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            cfg = d.Config(project=root, scratch=root, wrf_mpi="bash", dart_mpi="bash")
            member = root / "001"
            member.mkdir()
            (member / "wrf.exe").write_text("exit 7\n")
            # macOS cannot raise this process's stack hard limit. Only that OS
            # boundary is replaced; execute the real generated worker and solver.
            result = subprocess.run(["bash"], input="ulimit() { return 0; }\n" + d.wrf_job_script(cfg, root, "identity"),
                                    text=True, env=dict(os.environ, LSB_JOBINDEX="1"), capture_output=True)
            self.assertEqual(result.returncode, 7)
            self.assertFalse((member / "wrf_done").exists())
            (root / "filter").write_text("exit 8\n")
            result = subprocess.run(["bash"], input="ulimit() { return 0; }\n" + d.dart_job_script(cfg, root),
                                    text=True, capture_output=True)
            self.assertEqual(result.returncode, 8)
            self.assertFalse((root / "dart_done").exists())

    def test_lsf_exit_and_unknown_states_are_not_success(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "LSF"), "LSF state checking is missing")
        cfg = d.Config(project=Path("/p"), scratch=Path("/s"), poll=0, max_wait=1)
        with mock.patch.object(d.subprocess, "run", return_value=subprocess.CompletedProcess([], 0, "77 EXIT\n")):
            with self.assertRaisesRegex(d.DriverError, "EXIT"):
                d.LSF(cfg).wait("77")
        with mock.patch.object(d.subprocess, "run", return_value=subprocess.CompletedProcess([], 1, "")):
            with self.assertRaisesRegex(d.DriverError, "unknown|determine"):
                d.LSF(cfg).wait("77")

    def test_dart_requires_every_member_in_both_domains(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "validate_dart_outputs"), "complete DART output validation is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for domain in ("d01", "d02"):
                for member in range(1, 51):
                    nc_times(root / f"output_{domain}.mem{member:03d}",
                             ["2018-09-10_00:00:00"], d.ATM_VARS.split(","))
            d.validate_dart_outputs(root, d.cycles()[0], False)
            (root / "output_d02.mem050").unlink()
            with self.assertRaisesRegex(d.DriverError, "output_d02.mem050"):
                d.validate_dart_outputs(root, d.cycles()[0], False)

    def test_checkpoint_refuses_changed_outputs_and_accepts_archived_paths(self):
        d = load_driver()
        self.assertTrue(hasattr(d, "save_checkpoint"), "input-bound resume is missing")
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            file = root / "archived" / "wrfout"
            file.parent.mkdir()
            file.write_text("original")
            record = root / "done.json"
            d.save_checkpoint(record, "signature", [file])
            self.assertTrue(d.checkpoint_ok(record, "signature", True))
            with self.assertRaisesRegex(d.DriverError, "RESUME"):
                d.checkpoint_ok(record, "signature", False)
            file.write_text("corrupt")
            with self.assertRaisesRegex(d.DriverError, "changed|modified"):
                d.checkpoint_ok(record, "signature", True)


if __name__ == "__main__":
    unittest.main()
