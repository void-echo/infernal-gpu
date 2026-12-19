"""Unit tests for zero-dependency AA-Fit / AA-Fit+ calibration and benchmark manifests.

Runs locally without an NVIDIA GPU or Infernal installation:

    python3 -m unittest discover -s tests
"""
import json
import math
import os
import stat
import struct
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from infernal_gpu import __version__
from infernal_gpu.calibrate import (
    MODES,
    _update_tsv_ecmli,
    aa_fit_from_tail,
    ecm_tuple_from_fit,
    extract_cm_records,
    find_atoms_runs,
    fit_exp_tail,
    format_ecm_line,
    parse_calib_tsv,
    read_tail_f32,
    write_ecm,
)

MODELS_CM = ROOT / 'tests' / 'data' / 'models.cm'


def _exp_quantiles_desc(n, lam, mu):
    """Deterministic descending exponential tail of length n with exact lower anchor mu."""
    # Quantiles of Exp(lam) shifted by mu; last element pinned to mu so mu_orig == mu exactly.
    vals = [mu - math.log((i + 0.5) / n) / lam for i in range(n - 1)]
    vals.append(mu)
    return vals


class TestAAFitCore(unittest.TestCase):
    def test_version(self):
        self.assertEqual(__version__, '0.2.0')

    def test_fit_exp_tail_and_evalue_identity(self):
        lam_true, mu_true = 0.55, 4.25
        tail = _exp_quantiles_desc(4000, lam_true, mu_true)
        dbsize = 16_000_000
        nrandhits = 250_000
        fit = fit_exp_tail(tail, dbsize=dbsize, nrandhits=nrandhits)
        self.assertEqual(fit['n_fit'], 4000)
        self.assertAlmostEqual(fit['mu_orig'], mu_true, places=12)
        self.assertAlmostEqual(fit['lam'], lam_true, delta=0.01)
        self.assertAlmostEqual(fit['nrandhits'] * fit['tailp'], fit['n_fit'], places=9)
        # Verify Infernal's mu_extrap formula gives identical E=0.01 threshold at Z=100 Mb
        Z, E = 1e8, 0.01
        x_from_extrap = fit['mu_extrap'] + math.log(nrandhits * (Z / dbsize) / E) / fit['lam']
        x_from_orig = fit['mu_orig'] + math.log(fit['n_fit'] * (Z / dbsize) / E) / fit['lam']
        self.assertAlmostEqual(x_from_extrap, x_from_orig, places=12)

    def test_atom_free_control_untouched(self):
        tail = _exp_quantiles_desc(12000, lam=0.60, mu=2.0)
        p_aa, p_plus = aa_fit_from_tail(
            tail, dbsize_base=16e6, nrandhits_base=500_000,
            scores_ext=_exp_quantiles_desc(48000, lam=0.60, mu=2.0),
            dbsize_ext=64e6, nrandhits_ext=2_000_000,
        )
        self.assertFalse(p_aa['triggered'])
        self.assertFalse(p_aa['hit_floor'])
        self.assertFalse(p_aa['extended_64'])
        self.assertEqual(p_aa['n_fit'], 12000)
        self.assertEqual(p_aa['iters'], 0)
        self.assertEqual(p_plus, p_aa)

    def test_single_atom_excluded_above_kmin(self):
        lam_true = 0.48
        clean = _exp_quantiles_desc(4000, lam=lam_true, mu=4.0)
        atom = [2.26232 + (i % 3) * 1e-5 for i in range(3500)]   # 29.2% share within 1e-4
        below = [2.20 - i * 1e-4 for i in range(4500)]
        tail = sorted(clean + atom + below, reverse=True)
        self.assertEqual(len(tail), 12000)

        naive = fit_exp_tail(tail, dbsize=16e6, nrandhits=400_000)
        p_aa, p_plus = aa_fit_from_tail(
            tail, dbsize_base=16e6, nrandhits_base=400_000,
            scores_ext=tail, dbsize_ext=64e6, nrandhits_ext=1_600_000,
            theta=0.02, eps=1e-4, k_min=2400,
        )
        self.assertTrue(p_aa['triggered'])
        self.assertFalse(p_aa['hit_floor'])
        self.assertFalse(p_plus['extended_64'])
        self.assertEqual(p_aa['iters'], 1)
        self.assertEqual(p_aa['n_fit'], 4000)
        self.assertAlmostEqual(p_aa['mu_orig'], 4.0, places=6)
        self.assertAlmostEqual(p_aa['lam'], lam_true, delta=0.01)
        self.assertGreater(abs(naive['lam'] - lam_true), 0.10)
        self.assertAlmostEqual(p_aa['nrandhits'] * p_aa['tailp'], 4000.0, places=9)

    def test_multi_iteration_cascading_atoms(self):
        # Atom 1 at 1.50 holds 50% of initial 12,000; Atom 2 at 3.10 holds 180 hits (1.5% initially,
        # so hidden on iter 0, then 180/5000 = 3.6% >= 2% on iter 1!).
        clean = _exp_quantiles_desc(3200, lam=0.52, mu=3.6)
        atom2 = [3.10] * 180
        mid = [3.05 - i * 5e-4 for i in range(1620)]
        atom1 = [1.50] * 6000
        low = [1.40 - i * 1e-4 for i in range(1000)]
        tail = sorted(clean + atom2 + mid + atom1 + low, reverse=True)
        self.assertEqual(len(tail), 12000)

        p_aa, _ = aa_fit_from_tail(tail, dbsize_base=16e6, nrandhits_base=300_000)
        self.assertTrue(p_aa['triggered'])
        self.assertFalse(p_aa['hit_floor'])
        self.assertEqual(p_aa['iters'], 2)
        self.assertEqual(p_aa['n_flagged'], 2)
        self.assertEqual(p_aa['n_fit'], 3200)
        self.assertAlmostEqual(p_aa['mu_orig'], 3.6, places=6)

    def test_variance_floor_and_selective_64mb_extension(self):
        lam_true = 0.50
        # Base 16 Mb: only 800 clean hits above a high atom at 3.80 -> hits floor (< 1200)
        clean_16 = _exp_quantiles_desc(800, lam=lam_true, mu=4.5)
        atom_16 = [3.80] * 5000
        low_16 = [3.70 - i * 1e-4 for i in range(6200)]
        tail_16 = sorted(clean_16 + atom_16 + low_16, reverse=True)

        # Extended 64 Mb (4x length): 3,200 clean hits above the same atom at 3.80!
        clean_64 = _exp_quantiles_desc(3200, lam=lam_true, mu=4.5)
        atom_64 = [3.80] * 20000
        low_64 = [3.70 - i * 2.5e-5 for i in range(24800)]
        tail_64 = sorted(clean_64 + atom_64 + low_64, reverse=True)

        p_aa, p_plus = aa_fit_from_tail(
            tail_16, dbsize_base=16e6, nrandhits_base=400_000,
            scores_ext=tail_64, dbsize_ext=64e6, nrandhits_ext=1_600_000,
            theta=0.02, eps=1e-4, k_min=2400,
        )
        # Fixed 16-Mb AA-Fit falls back to top k_min=2400 hits when clean_k < 1200
        self.assertTrue(p_aa['triggered'])
        self.assertTrue(p_aa['hit_floor'])
        self.assertEqual(p_aa['clean_k_raw'], 800)
        self.assertEqual(p_aa['n_fit'], 2400)
        self.assertFalse(p_aa['extended_64'])

        # AA-Fit+ selectively extends to 64 Mb and fits all 3,200 clean hits above the atom
        self.assertTrue(p_plus['triggered'])
        self.assertTrue(p_plus['extended_64'])
        self.assertFalse(p_plus['hit_floor'])
        self.assertEqual(p_plus['dbsize'], 64e6)
        self.assertEqual(p_plus['nrandhits'], 1_600_000)
        self.assertEqual(p_plus['n_fit'], 3200)
        self.assertAlmostEqual(p_plus['lam'], lam_true, delta=0.01)
        self.assertAlmostEqual(p_plus['nrandhits'] * p_plus['tailp'], 3200.0, places=9)

    def test_intermediate_clean_k_between_1200_and_2400(self):
        clean_16 = _exp_quantiles_desc(1600, lam=0.55, mu=4.2)
        tail_16 = sorted(clean_16 + [3.0] * 4000 + [2.9 - i * 1e-4 for i in range(6400)], reverse=True)
        p_aa, _ = aa_fit_from_tail(tail_16, dbsize_base=16e6, nrandhits_base=400_000, k_min=2400)
        self.assertTrue(p_aa['hit_floor'])
        self.assertEqual(p_aa['clean_k_raw'], 1600)
        # Between k_min//2 (1200) and k_min (2400): fixed AA-Fit uses clean_k directly
        self.assertEqual(p_aa['n_fit'], 1600)

    def test_read_tail_f32_and_unsorted_guard(self):
        vals = [9.5, 6.25, 3.0, 2.25]
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / 'm_ECMLI.f32'
            p.write_bytes(struct.pack(f'={len(vals)}f', *vals))
            got = read_tail_f32(p)
            self.assertEqual(got, vals)
            bad = Path(td) / 'bad.f32'
            bad.write_bytes(b'abc')
            with self.assertRaises(ValueError):
                read_tail_f32(bad)
        # Ascending input is auto-sorted descending
        p_asc, _ = aa_fit_from_tail(list(reversed(_exp_quantiles_desc(3000, 0.6, 2.0))), dbsize_base=16e6)
        self.assertAlmostEqual(p_asc['mu_orig'], 2.0, places=9)
        self.assertEqual(len(find_atoms_runs([])), 0)


class TestECMFormattingAndCLI(unittest.TestCase):
    def test_format_ecm_line_matches_infernal(self):
        line = format_ecm_line('ECMLI', (0.73029, -3.71128, 3.57687, 1600000, 245858, 0.004881))
        self.assertEqual(
            line,
            'ECMLI    0.73029    -3.71128     3.57687     1600000      245858  0.004881\n',
        )

    def test_extract_cm_records_and_write_ecm(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            only_5s = td / 'only_5s.cm'
            n = extract_cm_records(MODELS_CM, ['5S_rRNA'], only_5s)
            self.assertEqual(n, 1)
            txt = only_5s.read_text()
            self.assertIn('NAME     5S_rRNA', txt)
            self.assertIn('HMMER3/f', txt)
            self.assertNotIn('tRNA5', txt)

            # Parse existing ECM values from MODELS_CM, modify ECMLI for 5S_rRNA, and verify write_ecm
            calib = {}
            cur = None
            for line in MODELS_CM.read_text().splitlines():
                if line.startswith('INFERNAL1'):
                    cur = None
                elif line.startswith('NAME') and cur is None:
                    cur = line.split()[1]
                elif line.startswith('ECM'):
                    p = line.split()
                    calib.setdefault(cur, {})[p[0]] = (
                        float(p[1]), float(p[2]), float(p[3]), int(p[4]), int(p[5]), float(p[6]),
                    )
            new_ecmli = (0.48123, -11.23456, 6.98123, 64000000, 1234567, 0.001944)
            calib['5S_rRNA']['ECMLI'] = new_ecmli
            out_cm = td / 'updated.cm'
            self.assertEqual(write_ecm(MODELS_CM, out_cm, calib), 2)
            out_lines = out_cm.read_text().splitlines()
            self.assertIn(format_ecm_line('ECMLI', new_ecmli).rstrip('\n'), out_lines)
            # Ensure tRNA5 lines and all non-ECM lines were preserved identically
            orig_non_ecm = [l for l in MODELS_CM.read_text().splitlines() if not l.startswith('ECM')]
            new_non_ecm = [l for l in out_lines if not l.startswith('ECM')]
            self.assertEqual(orig_non_ecm, new_non_ecm)

    def test_cli_adaptive_and_ext64_mock_scanner(self):
        """Exercise calibrate.py end-to-end (AA-Fit and AA-Fit+) using a lightweight mock scanner."""
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            mock_scanner = td / 'mock_scanner.py'
            call_log = td / 'calls.jsonl'
            mock_scanner.write_text(f"""#!{sys.executable}
import json, math, os, struct, sys
from pathlib import Path

cm_in, seqs, _, tsv = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
only_ecmli = os.environ.get('GPU_ONLY_ECMLI') not in (None, '', '0')
tail_dir = os.environ.get('GPU_TAIL_DIR')

names = []
in_hdr, cur = False, None
for line in open(cm_in):
    if line.startswith('INFERNAL1'): in_hdr, cur = True, None
    elif in_hdr and line.startswith('NAME') and cur is None:
        cur = line.split()[1]; names.append(cur)
    elif in_hdr and line.rstrip('\\n') == 'CM': in_hdr = False

with open({str(call_log)!r}, 'a') as lf:
    lf.write(json.dumps(dict(seqs=Path(seqs).name, names=names, only_ecmli=only_ecmli)) + '\\n')

is_ext = 'ext64' in Path(seqs).name
db = 64000000 if is_ext else 16000000
nfit = 48000 if is_ext else 12000
nrand = 1600000 if is_ext else 400000
modes = ['ECMLI'] if only_ecmli else ['ECMGC', 'ECMGI', 'ECMLC', 'ECMLI']

def exp_q(n, lam, mu):
    return [mu - math.log((i + 0.5) / n) / lam for i in range(n - 1)] + [mu]

with open(tsv, 'w') as out:
    out.write('#cm_name\\tcm_acc\\tmode\\tlambda\\tmu_extrap\\tmu_orig\\tdbsize\\tnrandhits\\ttailp\\tn_fit\\n')
    for nm in names:
        for m in modes:
            if m == 'ECMLI' and nm == '5S_rRNA':
                clean_n = 3200 if is_ext else 800
                atom_n = 20000 if is_ext else 5000
                low_n = nfit - clean_n - atom_n
                tail = sorted(exp_q(clean_n, 0.50, 4.5) + [3.80] * atom_n +
                              [3.70 - i * 1e-5 for i in range(low_n)], reverse=True)
            else:
                tail = exp_q(nfit, 0.65, 2.0)
            mu = tail[-1]
            lam = len(tail) / math.fsum(x - mu for x in tail)
            tp = len(tail) / nrand
            mu_ex = mu - math.log(1.0 / tp) / lam
            out.write(f'{{nm}}\\tRF00000\\t{{m}}\\t{{lam:.5f}}\\t{{mu_ex:.5f}}\\t{{mu:.5f}}\\t{{db}}\\t{{nrand}}\\t{{tp:.6f}}\\t{{len(tail)}}\\n')
            if tail_dir:
                (Path(tail_dir) / f'{{nm}}_{{m}}.f32').write_bytes(struct.pack(f'={{len(tail)}}f', *tail))
""")
            mock_scanner.chmod(mock_scanner.stat().st_mode | stat.S_IXUSR)

            seqs16 = td / 'rand16.fa'
            seqs64 = td / 'rand_ext64.fa'
            seqs16.write_text('>s1\nACGU\n')
            seqs64.write_text('>s1\nACGU\n')

            # 1. Fixed AA-Fit without --seqs-ext64: prints helpful floor note
            out_aa = td / 'aa.cm'
            r1 = subprocess.run(
                [sys.executable, '-m', 'infernal_gpu.cli', 'calibrate', str(MODELS_CM), str(out_aa),
                 '--scanner', str(mock_scanner), '--seqs', str(seqs16), '--adaptive'],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertIn('AA-Fit: 1/2 triggered', r1.stderr)
            self.assertIn('5S_rRNA (k_clean=800)', r1.stderr)
            self.assertIn('--seqs-ext64', r1.stderr)

            # 2. AA-Fit+ with --seqs-ext64 and --keep-tsv: selectively extends ONLY 5S_rRNA with GPU_ONLY_ECMLI=1
            call_log.unlink()
            out_plus = td / 'aaplus.cm'
            kept_tsv = td / 'kept.tsv'
            r2 = subprocess.run(
                [sys.executable, '-m', 'infernal_gpu.cli', 'calibrate', str(MODELS_CM), str(out_plus),
                 '--scanner', str(mock_scanner), '--seqs', str(seqs16), '--adaptive',
                 '--seqs-ext64', str(seqs64), '--keep-tsv', str(kept_tsv)],
                cwd=str(ROOT), capture_output=True, text=True, check=True,
            )
            self.assertIn('AA-Fit+: 1/2 triggered, 1 extended', r2.stderr)
            self.assertNotIn('AA-Fit note:', r2.stderr)

            calls = [json.loads(l) for l in call_log.read_text().splitlines()]
            self.assertEqual(len(calls), 2)
            self.assertEqual(calls[0]['names'], ['tRNA5', '5S_rRNA'])
            self.assertFalse(calls[0]['only_ecmli'])
            self.assertEqual(calls[1]['names'], ['5S_rRNA'])
            self.assertTrue(calls[1]['only_ecmli'])

            # Check kept TSV matches OUT.cm: tRNA5 stays at 16 Mb, 5S_rRNA ECMLI upgraded to 64 Mb clean fit (~0.50)
            parsed, _ = parse_calib_tsv(kept_tsv)
            self.assertEqual(parsed['tRNA5']['ECMLI'][3], 16_000_000)
            self.assertEqual(parsed['5S_rRNA']['ECMLI'][3], 64_000_000)
            self.assertAlmostEqual(parsed['5S_rRNA']['ECMLI'][0], 0.50, delta=0.01)
            self.assertIn(format_ecm_line('ECMLI', parsed['5S_rRNA']['ECMLI']), out_plus.read_text())


class TestBenchmarkManifests(unittest.TestCase):
    def test_real_genome_accessions_manifest(self):
        tsv = ROOT / 'benchmarks' / 'real_genome_accessions.tsv'
        self.assertTrue(tsv.exists(), f'missing {tsv}')
        lines = [l.rstrip('\n').split('\t') for l in tsv.read_text().splitlines() if l.strip()]
        header, rows = lines[0], lines[1:]
        self.assertEqual(header[:4], ['cohort', 'accession', 'clade', 'organism'])
        counts = Counter(r[0] for r in rows)
        self.assertEqual(counts['asgard_dpann'], 25)
        self.assertEqual(counts['jumbo_phages'], 135)
        self.assertEqual(len(rows), 160)
        self.assertEqual(len({r[1] for r in rows}), 160)

    def test_aa_fit_118_panel_manifest(self):
        jp = ROOT / 'benchmarks' / 'aa_fit_118_panel.json'
        self.assertTrue(jp.exists(), f'missing {jp}')
        data = json.loads(jp.read_text())
        self.assertEqual(len(data['models']), 118)
        cohorts = Counter(m['cohort'] for m in data['models'])
        self.assertEqual(cohorts['atom_ge5'], 38)
        self.assertEqual(cohorts['atom_2_5'], 20)
        self.assertEqual(cohorts['ctrl_lt1'], 60)


if __name__ == '__main__':
    unittest.main()
