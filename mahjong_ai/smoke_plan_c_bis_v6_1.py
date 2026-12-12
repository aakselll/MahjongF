"""Smoke e2e du plan C-bis (v6.1) : sweep du blend danger en conditions
réelles, puis export plan C :
  1. 2 updates PPO SANS danger canal (policy rl2 279/283 — l'état de repli) ;
  2. --eval-only --cbis-head --danger-blend 1,4 -> EVAL0 baseline + 2 bras
     EVAL0-CBIS sur les MÊMES graines, avec compteurs blend=D/S swaps ;
  3. refus propre du double comptage (--cbis-head + --danger-head) ;
  4. --final-export-c : artefact plan C 284 (danger_channel=True, tête
     enregistrée) depuis le best.pt du run.
Vérifie les lignes attendues et les portes CLI.
"""
import os
import subprocess
import sys
import tempfile

from mahjong_ai.rl2_oracle.test_oracle import _make_sl, _make_danger_head


def main():
    with tempfile.TemporaryDirectory() as tmp:
        sl_dir = os.path.join(tmp, 'sl')
        os.makedirs(sl_dir)
        sl_path, _ = _make_sl(sl_dir)
        head_path = _make_danger_head(tmp)
        out = os.path.join(tmp, 'run_rl2')

        base = [sys.executable, '-m', 'mahjong_ai.rl2_oracle.train',
                '--sl-discard', sl_path,
                '--sl-frozen', sl_dir,
                '--output-dir', out,
                '--reward-mode', 'score',
                '--train-blocks', '1',
                '--n-envs', '2',
                '--games-per-update', '4',
                '--total-updates', '2',
                '--eval-every', '2',
                '--save-every', '1',
                '--eval-games', '8',
                '--lambda-dealin', '0',
                '--device', 'cpu']
        print('=== TRAIN 2 updates (policy 283, sans canal danger) ===',
              flush=True)
        r = subprocess.run(base, capture_output=True, text=True)
        print(r.stdout)
        if r.returncode != 0:
            print(r.stderr[-3000:])
            raise SystemExit(f'train a échoué (rc={r.returncode})')
        assert 'in_channels=283' in r.stdout
        ckpt = os.path.join(out, 'latest.pt')

        print('=== SWEEP C-BIS (eval-only, baseline + bras λ) ===',
              flush=True)
        sweep = [sys.executable, '-m', 'mahjong_ai.rl2_oracle.train',
                 '--sl-discard', sl_path,
                 '--sl-frozen', sl_dir,
                 '--output-dir', out + '_sweep',
                 '--reward-mode', 'score',
                 '--train-blocks', '1',
                 '--eval-games', '8',
                 '--eval-only',
                 '--cbis-head', head_path,
                 '--danger-blend', '1,4',
                 '--device', 'cpu',
                 '--resume', ckpt]
        r2 = subprocess.run(sweep, capture_output=True, text=True)
        print(r2.stdout)
        if r2.returncode != 0:
            print(r2.stderr[-3000:])
            raise SystemExit(f'sweep C-bis a échoué (rc={r2.returncode})')
        for token in ('[plan C-bis] blend décode armé', '[EVAL0',
                      '[EVAL0-CBIS lam=1', '[EVAL0-CBIS lam=4',
                      'gain_vs_EVAL0='):
            assert token in r2.stdout, f'token absent du sweep : {token}'

        print('=== PORTE : --cbis-head + --danger-head refusés ===',
              flush=True)
        bad = [sys.executable, '-m', 'mahjong_ai.rl2_oracle.train',
               '--sl-discard', sl_path, '--sl-frozen', sl_dir,
               '--output-dir', out + '_bad',
               '--cbis-head', head_path, '--danger-head', head_path,
               '--danger-blend', '2', '--eval-only', '--device', 'cpu']
        r3 = subprocess.run(bad, capture_output=True, text=True)
        assert r3.returncode != 0 and 'exclusifs' in (r3.stdout + r3.stderr), \
            'le double comptage blend+canal 284 doit être refusé'
        print('refus propre OK')

        print('=== EXPORT PLAN C (--final-export-c, run jouet sans best) ===',
              flush=True)
        export = [sys.executable, '-m', 'mahjong_ai.rl2_oracle.train',
                  '--sl-discard', sl_path,
                  '--sl-frozen', sl_dir,
                  '--output-dir', out + '_exp',
                  '--reward-mode', 'score',
                  '--train-blocks', '1',
                  '--n-envs', '2',
                  '--games-per-update', '4',
                  '--total-updates', '2',
                  '--eval-every', '2',
                  '--save-every', '1',
                  '--eval-games', '8',
                  '--danger-head', head_path,
                  '--lambda-dealin', '0',
                  '--device', 'cpu',
                  '--final-export-c', os.path.join(out, 'export_c',
                                                   'discard_c.pt')]
        r4 = subprocess.run(export, capture_output=True, text=True)
        print(r4.stdout[-1200:])
        if r4.returncode != 0:
            print(r4.stderr[-3000:])
            raise SystemExit(f'export plan C a échoué (rc={r4.returncode})')
        # run jouet : delta=0 -> pas de best.pt -> saut GRACIEUX attendu
        assert 'pas d’export plan C' in r4.stdout

        # chemin de succès : export direct depuis le latest.pt du run 284
        print('=== EXPORT PLAN C (direct, export_plan_c) ===', flush=True)
        probe = subprocess.run(
            [sys.executable, '-c', '\n'.join([
                "import os, torch",
                "from mahjong_ai.rl2_oracle.policy import OracleRLPolicy",
                f"pol = OracleRLPolicy({sl_path!r}, 'cpu', train_blocks=1,",
                f"    init_from={os.path.join(out + '_exp', 'latest.pt')!r},",
                "    danger_channel=True)",
                f"pol.export_plan_c({os.path.join(out, 'export_c2', 'discard_c.pt')!r},",
                "    step=2, danger_head='danger_head.pt')",
                "ck = torch.load(os.path.join(",
                f"    {os.path.join(out, 'export_c2')!r}, 'discard_c.pt'),",
                "    map_location='cpu', weights_only=False)",
                "assert ck['danger_channel'] is True and ck['export'] == 'plan_c'",
                "assert ck['config']['in_channels'] == 284 and ck['danger_head']",
                "print('export_c OK')",
            ])],
            capture_output=True, text=True)
        print(probe.stdout)
        if probe.returncode != 0:
            print(probe.stderr[-2000:])
            raise SystemExit('export_plan_c direct a échoué')
        assert 'export_c OK' in probe.stdout
        print('SMOKE PLAN C-BIS v6.1 : TOUT OK')


if __name__ == '__main__':
    main()
