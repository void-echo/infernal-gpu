"""GPU replacement for `cmcalibrate` (default protocol): calibrate CM E-values and write a model file.

    infernal-gpu calibrate IN.cm OUT.cm [--gpu 0]
    infernal-gpu calibrate IN.cm OUT.cm --seqs random16Mb.fa --adaptive [--seqs-ext64 random64Mb.fa]

IN.cm is a model or library from cmbuild (with or without ECM lines). The scanner is the bundled
infernal-gpu-calibrate-scan (built with -DCALIB_RECORDS). Every model is calibrated in cmcalibrate's
four modes on cmcalibrate's own default random sequences (data/cmcalibrate_default_seed181.fa in
this package: 160 x 10 kb from Infernal's genomic HMM, seed 181), and the four ECM lines are written
into OUT.cm in Infernal's format; everything else in the file is copied unchanged. OUT.cm can be used
directly by cmsearch/cmscan. --seqs selects other random sequences (e.g. 16 Mb for a more precise
calibration; dbsize is taken from their total length).

With --adaptive (AA-Fit), local-Inside (ECMLI) tails are checked iteratively for discrete short-word
score atoms holding share >= --adaptive-theta (default 0.02) within --adaptive-eps bits (default
1e-4); scores at or below the highest flagged atom are excluded above a variance floor of
--adaptive-kmin hits (default 2400). Passing --seqs-ext64 enables AA-Fit+, selectively extending
ECMLI onto the longer sequence only for models that trigger atom exclusion and fall below
--adaptive-kmin. Atom-free models are left untouched. Python 3.8+, standard library only.
"""
import argparse, math, os, struct, subprocess, sys, tempfile, time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MODES = ('ECMLC', 'ECMGC', 'ECMLI', 'ECMGI')   # cm_file.c write order


def _safe_cm_name(name):
    return name.replace('/', '_').replace(' ', '_')


def read_tail_f32(path):
    """Read a binary native-endian float32 tail file written by infernal-gpu-calibrate-scan."""
    data = Path(path).read_bytes()
    if len(data) == 0 or len(data) % 4 != 0:
        raise ValueError(f'invalid float32 tail file: {path} ({len(data)} bytes)')
    n = len(data) // 4
    return list(struct.unpack(f'={n}f', data))


def _ensure_descending(scores):
    if len(scores) < 2:
        return list(scores)
    for i in range(len(scores) - 1):
        if scores[i] < scores[i + 1]:
            return sorted((float(x) for x in scores), reverse=True)
    return scores


def _count_strictly_above(scores_desc, hi_len, threshold):
    """Count elements in descending scores_desc[:hi_len] strictly greater than threshold."""
    lo, hi = 0, hi_len
    while lo < hi:
        mid = (lo + hi) // 2
        if scores_desc[mid] > threshold:
            lo = mid + 1
        else:
            hi = mid
    return lo


def find_atoms_runs(scores_desc, eps=1e-4):
    """Return list of (count, frac, anchor_score) for contiguous runs within eps bits."""
    k = len(scores_desc)
    if k == 0:
        return []
    runs = []
    i = 0
    while i < k:
        a = scores_desc[i]
        j = i + 1
        while j < k and (a - scores_desc[j]) <= eps:
            j += 1
        cnt = j - i
        runs.append((cnt, cnt / k, float(a)))
        i = j
    return runs


def fit_exp_tail(scores_desc, dbsize, nrandhits=None):
    """Maximum-likelihood exponential tail fit on descending scores.

    When nrandhits is provided, also computes tailp = n_fit / nrandhits and
    mu_extrap = mu_orig - ln(1 / tailp) / lam (matching Infernal's SetExpInfo).
    """
    k = len(scores_desc)
    if k < 2:
        raise ValueError(f'need at least 2 scores for exponential tail fit, got {k}')
    mu = float(scores_desc[-1])
    total = math.fsum(float(x) - mu for x in scores_desc)
    if total <= 0.0:
        raise ValueError('degenerate tail with zero spread above mu')
    lam = float(k) / total
    res = dict(lam=lam, mu_orig=mu, n_fit=int(k), dbsize=float(dbsize))
    if nrandhits is not None:
        if nrandhits < k:
            raise ValueError(f'nrandhits ({nrandhits}) cannot be smaller than n_fit ({k})')
        tailp = float(k) / float(nrandhits)
        mu_extrap = mu - math.log(1.0 / tailp) / lam
        res.update(nrandhits=int(nrandhits), tailp=tailp, mu_extrap=mu_extrap)
    return res


def aa_fit_from_tail(scores_base, dbsize_base=16e6, nrandhits_base=None,
                     scores_ext=None, dbsize_ext=64e6, nrandhits_ext=None,
                     theta=0.02, eps=1e-4, k_min=2400):
    """Adaptive Atom-Aware Fitting (AA-Fit / AA-Fit+) on local-Inside tail scores.

    Iteratively scans the active prefix for discrete score atoms holding share >= theta
    (contiguous runs within eps bits) and excludes all scores <= a_max + eps until no atom
    exceeds theta or the clean tail falls below the variance floor k_min.

    Returns (p_aa, p_plus):
      - p_aa: fixed-budget AA-Fit on scores_base (fits clean tail if >= k_min // 2, else
              falls back to top min(k_min, len(scores_base)) hits).
      - p_plus: AA-Fit+ selectively extending onto scores_ext only when scores_base
                triggered atom exclusion and fell below k_min (otherwise identical to p_aa).
    """
    arr_base = _ensure_descending(scores_base)
    k_hard_floor = max(2, k_min // 2)   # 1200 when k_min == 2400

    def run_iter(arr):
        k = len(arr)
        iters = 0
        flagged_atoms = []
        hit_floor = False
        while True:
            runs = find_atoms_runs(arr[:k], eps=eps)
            big = [r for r in runs if r[1] >= theta]
            if not big:
                break
            highest = max(big, key=lambda r: r[2])
            flagged_atoms.append(dict(
                iter=iters, active_k=k, score=highest[2], frac=highest[1], count=highest[0],
            ))
            new_k = _count_strictly_above(arr, k, highest[2] + eps)
            iters += 1
            if new_k < k_min:
                hit_floor = True
                k = new_k
                break
            k = new_k
        return k, iters, flagged_atoms, hit_floor

    k_base, it_base, fl_base, floor_base = run_iter(arr_base)
    if not floor_base:
        use_k_base = k_base
    elif k_base >= k_hard_floor:
        use_k_base = k_base
    else:
        use_k_base = min(k_min, len(arr_base))
    p_aa = fit_exp_tail(arr_base[:use_k_base], dbsize_base, nrandhits=nrandhits_base)
    p_aa.update(
        iters=it_base, triggered=bool(fl_base), hit_floor=floor_base,
        clean_k_raw=int(k_base), n_flagged=len(fl_base), flagged_atoms=fl_base,
        extended_64=False,
    )

    if floor_base and scores_ext is not None:
        arr_ext = _ensure_descending(scores_ext)
        k_ext, it_ext, fl_ext, floor_ext = run_iter(arr_ext)
        use_k_ext = k_ext if k_ext >= k_hard_floor else min(k_min, len(arr_ext))
        p_plus = fit_exp_tail(arr_ext[:use_k_ext], dbsize_ext, nrandhits=nrandhits_ext)
        p_plus.update(
            iters=it_ext, triggered=True, hit_floor=floor_ext,
            clean_k_raw=int(k_ext), n_flagged=len(fl_ext), flagged_atoms=fl_ext,
            extended_64=True,
        )
    else:
        p_plus = dict(p_aa)
    return p_aa, p_plus


def ecm_tuple_from_fit(fit):
    """Convert an aa_fit_from_tail/fit_exp_tail dict into the 6-tuple written on an ECM line."""
    return (
        float(fit['lam']), float(fit['mu_extrap']), float(fit['mu_orig']),
        int(float(fit['dbsize']) + 0.5), int(fit['nrandhits']), float(fit['tailp']),
    )


def format_ecm_line(mode, params):
    """Format one ECM header line in Infernal 1.1.5 cm_file.c exact column format."""
    lam, mu_extrap, mu_orig, dbsize, nrandhits, tailp = params
    return f'{mode}    {lam:.5f}  {mu_extrap:10.5f}  {mu_orig:10.5f}  {dbsize:10d}  {nrandhits:10d}  {tailp:.6f}\n'


def write_ecm(cm_in, cm_out, calib):
    """Copy cm_in to cm_out, replacing/inserting the four ECM lines per model."""
    out, in_header, name, n = [], False, None, 0
    with open(cm_in) as fh:
        for line in fh:
            if line.startswith('INFERNAL1'):
                in_header, name = True, None
            if in_header:
                if line.startswith('NAME') and name is None:
                    name = line.split()[1]
                if line.startswith('ECM'):
                    continue
                if line.rstrip('\n') == 'CM':
                    c = calib.get(name, {})
                    if len(c) != 4:
                        raise RuntimeError(f'{name}: calibration incomplete')
                    out.extend(format_ecm_line(m, c[m]) for m in MODES)
                    in_header = False
                    n += 1
            out.append(line)
    Path(cm_out).write_text(''.join(out))
    return n


def extract_cm_records(cm_in, keep_names, cm_out):
    """Extract only the named CM records (preserving keep_names order) into cm_out."""
    want = set(keep_names)
    records = {}
    buf, name, in_header = [], None, False
    with open(cm_in) as fh:
        for line in fh:
            if line.startswith('INFERNAL1'):
                if buf and name in want:
                    records[name] = ''.join(buf)
                buf, name, in_header = [line], None, True
            else:
                buf.append(line)
                if in_header:
                    if line.startswith('NAME') and name is None:
                        name = line.split()[1]
                    elif line.rstrip('\n') == 'CM':
                        in_header = False
    if buf and name in want:
        records[name] = ''.join(buf)
    missing = [nm for nm in keep_names if nm not in records]
    if missing:
        raise RuntimeError(f'missing model(s) in {cm_in}: {", ".join(missing)}')
    Path(cm_out).write_text(''.join(records[nm] for nm in keep_names))
    return len(keep_names)


def parse_calib_tsv(tsv_path):
    """Parse scanner --calibrate TSV into ({name: {mode: 6-tuple}}, ordered_names)."""
    calib, order = {}, []
    with open(tsv_path) as fh:
        for line in fh:
            if line.startswith('#') or not line.strip():
                continue
            f = line.rstrip('\n').split('\t')
            # cm_name cm_acc mode lambda mu_extrap mu_orig dbsize nrandhits tailp ...
            if f[0] not in calib:
                order.append(f[0])
            calib.setdefault(f[0], {})[f[2]] = (
                float(f[3]), float(f[4]), float(f[5]),
                int(float(f[6]) + 0.5), int(f[7]), float(f[8]),
            )
    return calib, order


def _update_tsv_ecmli(tsv_path, updated_fits):
    """Update ECMLI rows in a kept calibration TSV so it agrees with OUT.cm."""
    if not updated_fits:
        return
    lines = []
    with open(tsv_path) as fh:
        for line in fh:
            if not line.startswith('#') and line.strip():
                f = line.rstrip('\n').split('\t')
                if len(f) >= 10 and f[2] == 'ECMLI' and f[0] in updated_fits:
                    fit = updated_fits[f[0]]
                    f[3] = f"{fit['lam']:.5f}"
                    f[4] = f"{fit['mu_extrap']:.5f}"
                    f[5] = f"{fit['mu_orig']:.5f}"
                    f[6] = f"{int(float(fit['dbsize']) + 0.5)}"
                    f[7] = f"{int(fit['nrandhits'])}"
                    f[8] = f"{fit['tailp']:.6f}"
                    f[9] = f"{int(fit['n_fit'])}"
                    line = '\t'.join(f) + '\n'
            lines.append(line)
    Path(tsv_path).write_text(''.join(lines))


def _run_scanner(scanner, cm_path, seqs_path, tsv_path, gtailn, ltailn, env):
    r = subprocess.run([scanner, str(cm_path), str(seqs_path), '--calibrate', str(tsv_path),
                        '--gtailn', str(gtailn), '--ltailn', str(ltailn)], env=env,
                       stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    if r.returncode != 0:
        errs = [l for l in r.stderr.splitlines() if 'FATAL' in l or 'ERR' in l]
        sys.exit('calibration failed:\n' + '\n'.join(errs or r.stderr.splitlines()[-10:]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('cm_in')
    ap.add_argument('cm_out')
    ap.add_argument('--scanner', default=str(HERE / 'bin' / 'infernal-gpu-calibrate-scan'),
                    help='GPU scanner built with -DCALIB_RECORDS (default: the bundled one)')
    ap.add_argument('--gpu', default=os.environ.get('CUDA_VISIBLE_DEVICES', '0'))
    ap.add_argument('--seqs', default=str(HERE / 'data' / 'cmcalibrate_default_seed181.fa'))
    ap.add_argument('--keep-tsv', help='also keep the per-mode calibration table here')
    ap.add_argument('--gtailn', type=int, default=250, help='hits/Mb fitted in glocal modes (cmcalibrate --gtailn)')
    ap.add_argument('--ltailn', type=int, default=750, help='hits/Mb fitted in local modes (cmcalibrate --ltailn)')
    ap.add_argument('--adaptive', action='store_true',
                    help='enable adaptive atom-aware ECMLI tail fitting (AA-Fit; AA-Fit+ with --seqs-ext64)')
    ap.add_argument('--adaptive-theta', type=float, default=0.02,
                    help='minimum discrete score-atom share to exclude (default: 0.02)')
    ap.add_argument('--adaptive-eps', type=float, default=1e-4,
                    help='score-clustering tolerance in bits for atoms (default: 1e-4)')
    ap.add_argument('--adaptive-kmin', type=int, default=2400,
                    help='minimum clean tail size before variance floor / 64-Mb extension (default: 2400)')
    ap.add_argument('--seqs-ext64', default=None,
                    help='optional longer random FASTA (e.g. 64 Mb) for AA-Fit+ selective ECMLI extension')
    a = ap.parse_args()

    if a.seqs_ext64 and not a.adaptive:
        ap.error('--seqs-ext64 requires --adaptive')
    if a.seqs_ext64 and not Path(a.seqs_ext64).exists():
        ap.error(f'--seqs-ext64 file not found: {a.seqs_ext64}')
    if not (0.0 < a.adaptive_theta <= 1.0):
        ap.error('--adaptive-theta must be in (0, 1]')
    if a.adaptive_eps < 0.0:
        ap.error('--adaptive-eps must be >= 0')
    if a.adaptive_kmin < 2:
        ap.error('--adaptive-kmin must be >= 2')

    env = dict(os.environ, CUDA_DEVICE_ORDER='PCI_BUS_ID', CUDA_VISIBLE_DEVICES=str(a.gpu),
               GPU_TILE_POLICY='wave', GPU_PACKED_BEGL='auto', GPU_PACK_ALL='auto')
    env.pop('GPU_ONLY_ECMLI', None)
    env.pop('GPU_TAIL_DIR', None)

    with tempfile.TemporaryDirectory() as td:
        td_path = Path(td)
        tsv = a.keep_tsv or str(td_path / 'calib.tsv')
        tail_base_dir = td_path / 'tails_base'
        if a.adaptive:
            tail_base_dir.mkdir()
            env['GPU_TAIL_DIR'] = str(tail_base_dir)

        t0 = time.time()
        _run_scanner(a.scanner, a.cm_in, a.seqs, tsv, a.gtailn, a.ltailn, env)
        calib, order = parse_calib_tsv(tsv)

        n_triggered = 0
        n_extended = 0
        floor_models = []
        updated_fits = {}

        if a.adaptive:
            base_tails = {}
            base_fits = {}
            need_ext = []
            for name in order:
                if 'ECMLI' not in calib.get(name, {}):
                    sys.exit(f'{name}: ECMLI calibration missing')
                ecmli = calib[name]['ECMLI']
                tail_path = tail_base_dir / f'{_safe_cm_name(name)}_ECMLI.f32'
                if not tail_path.exists():
                    sys.exit(f'{name}: missing ECMLI tail dump ({tail_path.name}); '
                             'rebuild infernal-gpu-calibrate-scan >= 0.2.0')
                scores_base = read_tail_f32(tail_path)
                p_aa, _ = aa_fit_from_tail(
                    scores_base, dbsize_base=ecmli[3], nrandhits_base=ecmli[4],
                    theta=a.adaptive_theta, eps=a.adaptive_eps, k_min=a.adaptive_kmin,
                )
                base_fits[name] = p_aa
                if p_aa['triggered']:
                    n_triggered += 1
                    if p_aa['hit_floor']:
                        base_tails[name] = scores_base
                        need_ext.append(name)
                    else:
                        calib[name]['ECMLI'] = ecm_tuple_from_fit(p_aa)
                        updated_fits[name] = p_aa

            if need_ext and a.seqs_ext64:
                ext_cm = td_path / 'ext_models.cm'
                ext_tsv = td_path / 'ext_calib.tsv'
                tail_ext_dir = td_path / 'tails_ext'
                tail_ext_dir.mkdir()
                extract_cm_records(a.cm_in, need_ext, ext_cm)
                env_ext = dict(env, GPU_ONLY_ECMLI='1', GPU_TAIL_DIR=str(tail_ext_dir))
                _run_scanner(a.scanner, ext_cm, a.seqs_ext64, ext_tsv, a.gtailn, a.ltailn, env_ext)
                ext_calib, _ = parse_calib_tsv(ext_tsv)
                for name in need_ext:
                    ecmli_base = calib[name]['ECMLI']
                    ecmli_ext = ext_calib[name]['ECMLI']
                    ext_path = tail_ext_dir / f'{_safe_cm_name(name)}_ECMLI.f32'
                    if not ext_path.exists():
                        sys.exit(f'{name}: missing extended ECMLI tail dump ({ext_path.name})')
                    scores_ext = read_tail_f32(ext_path)
                    _, p_plus = aa_fit_from_tail(
                        base_tails[name], dbsize_base=ecmli_base[3], nrandhits_base=ecmli_base[4],
                        scores_ext=scores_ext, dbsize_ext=ecmli_ext[3], nrandhits_ext=ecmli_ext[4],
                        theta=a.adaptive_theta, eps=a.adaptive_eps, k_min=a.adaptive_kmin,
                    )
                    calib[name]['ECMLI'] = ecm_tuple_from_fit(p_plus)
                    updated_fits[name] = p_plus
                    n_extended += 1
            elif need_ext:
                for name in need_ext:
                    p_aa = base_fits[name]
                    calib[name]['ECMLI'] = ecm_tuple_from_fit(p_aa)
                    updated_fits[name] = p_aa
                    floor_models.append((name, p_aa['clean_k_raw']))

            if a.keep_tsv and updated_fits:
                _update_tsv_ecmli(a.keep_tsv, updated_fits)

        wall = time.time() - t0

    try:
        n = write_ecm(a.cm_in, a.cm_out, calib)
    except RuntimeError as e:
        sys.exit(str(e))

    msg = f'{n} model(s) calibrated in {wall:.1f} s -> {a.cm_out}'
    if a.adaptive:
        mode_lbl = 'AA-Fit+' if a.seqs_ext64 else 'AA-Fit'
        msg += f' ({mode_lbl}: {n_triggered}/{n} triggered'
        if a.seqs_ext64:
            msg += f', {n_extended} extended on {a.seqs_ext64}'
        msg += ')'
    print(msg, file=sys.stderr)

    if floor_models:
        preview = ', '.join(f'{nm} (k_clean={kc})' for nm, kc in floor_models[:5])
        if len(floor_models) > 5:
            preview += f', ... (+{len(floor_models) - 5} more)'
        print(f'AA-Fit note: {len(floor_models)} model(s) hit the variance floor '
              f'(k_clean < {a.adaptive_kmin}): {preview}. '
              'Pass --seqs-ext64 <64Mb.fa> to enable AA-Fit+ selective extension.',
              file=sys.stderr)


if __name__ == '__main__':
    main()
