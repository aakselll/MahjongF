"""
Entrainement SL MULTI-TACHE : un tronc partage + blocs dedies par tete.

Lit le MEME cache de shards que train_all_sl / train_policy_sl (aucun
re-parse) et entraine les 5 decisions (discard, riichi, chow, pong, kong)
ensemble. Chaque batch est MIXTE (quotas fixes par tete) : un seul passage
dans le tronc partage, puis chaque sous-batch passe dans sa tour dediee.

SORTIES (dans --output-dir) :
    discard.pt riichi.pt chow.pt pong.pt kong.pt
        format identique a train_policy_sl : {'model_state_dict',
        'head_type', 'config', 'val_acc', 'epoch', ...}. Chaque fichier est
        un SuphxModel standard (n_blocks = n_shared + blocs dedies de la
        tete) : utilisable tel quel par rl2, oracle_agent, sniffer, eval.
        Chaque tete est exportee a SON meilleur val_acc (comme avant).
    unified_last.pt
        modele unifie complet + optimiseur (pour --resume / etude).

Usage :
python -m mahjong_ai.sl.train_unified_sl ^
    --cache-dir cache/sl_tonpusen_la ^
    --output-dir checkpoints/sl_unified ^
    --channels 256 --n-shared 12 --dedicated-discard 4 --dedicated-binary 2 ^
    --epochs 8 --batch-size 256 --cap-discard 400000 --cap-other 120000
"""
import argparse
import math
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from mahjong_ai.agents.suphx_unified import (
    SuphxUnified, HEADS, HEAD_N_OUT)
from mahjong_ai.sl.multitask_data import (
    load_multitask_samples, split_by_file, QuotaBatcher, prefetch,
    cache_n_channels)


def class_weights(labels, n_classes, device):
    """Poids sqrt(total / (K * count)) : meme formule que train_policy_sl."""
    cnt = np.bincount(labels, minlength=n_classes).astype(np.float64)
    cnt = np.maximum(cnt, 1.0)
    w = (cnt.sum() / (n_classes * cnt)) ** 0.5
    return torch.tensor(w, dtype=torch.float32, device=device)


@torch.no_grad()
def evaluate(model, data, val_idx, weights, device, chunk=512):
    model.eval()
    res = {}
    for h in HEADS:
        idx = val_idx[h]
        if len(idx) == 0:
            continue
        tot, correct, n = 0.0, 0, 0
        pos_true = pos_hit = pos_pred = 0
        for s in range(0, len(idx), chunk):
            ii = idx[s:s + chunk]
            x = torch.from_numpy(data[h]['obs'][ii]).to(device).float()
            x = x.div_(255.0)
            y = torch.from_numpy(
                data[h]['labels'][ii].astype(np.int64)).to(device)
            logits = model.forward_head(x, h)
            tot += F.cross_entropy(logits, y, weight=weights.get(h),
                                   reduction='sum').item()
            pred = logits.argmax(1)
            correct += (pred == y).sum().item()
            n += len(ii)
            if h != 'discard':
                pos_true += (y > 0).sum().item()
                pos_hit += ((y > 0) & (pred > 0)).sum().item()
                pos_pred += (pred > 0).sum().item()
        r = {'loss': tot / max(n, 1), 'acc': correct / max(n, 1), 'n': n}
        if h != 'discard':
            r['recall'] = pos_hit / max(pos_true, 1)
            r['pred_pos'] = pos_pred / max(n, 1)
            r['true_pos'] = pos_true / max(n, 1)
        res[h] = r
    model.train()
    return res


def export_head(model, head, out_dir, val_acc, epoch, cw):
    sd, cfg = model.export_head(head)
    path = os.path.join(out_dir, f'{head}.pt')
    tmp = path + '.tmp'
    torch.save({'model_state_dict': sd, 'head_type': head, 'config': cfg,
                'val_acc': val_acc, 'epoch': epoch,
                'class_weights': (cw[head].tolist() if head in cw else None),
                'unified': True}, tmp)
    os.replace(tmp, path)


def lr_lambda(step, warmup, total):
    if step < warmup:
        return (step + 1) / max(warmup, 1)
    p = (step - warmup) / max(total - warmup, 1)
    return 0.5 * (1.0 + math.cos(math.pi * min(p, 1.0))) * 0.99 + 0.01


def train(a):
    device = ('cuda' if torch.cuda.is_available() else 'cpu') \
        if a.device == 'auto' else a.device
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    os.makedirs(a.output_dir, exist_ok=True)
    print(f'[unified] device={device}', flush=True)

    # ------------------------------ donnees ------------------------------ #
    caps = {h: (a.cap_discard if h == 'discard' else a.cap_other)
            for h in HEADS}
    data = load_multitask_samples(a.cache_dir, caps, seed=a.seed)
    n_ch = cache_n_channels(a.cache_dir)   # [V2] 397 (cache V2) ou 279
    train_idx, val_idx = split_by_file(data, a.val_fraction, seed=a.seed)
    for h in HEADS:
        print(f'[unified] {h:8s} train={len(train_idx[h]):>8d} '
              f'val={len(val_idx[h]):>7d}', flush=True)

    weighted = [h for h in a.weighted_heads if len(train_idx[h])]
    cw = {h: class_weights(data[h]['labels'][train_idx[h]].astype(np.int64),
                           HEAD_N_OUT[h], device) for h in weighted}
    for h, w in cw.items():
        print(f'[unified] class weights {h} = '
              f'{[round(x, 3) for x in w.tolist()]}', flush=True)

    batcher = QuotaBatcher(data, train_idx, a.batch_size, a.discard_frac,
                           seed=a.seed)
    print(f'[unified] quotas par batch = {batcher.quota} '
          f'(batch effectif {batcher.batch_size})', flush=True)

    if a.steps_per_epoch > 0:
        spe = a.steps_per_epoch
    else:   # 1 epoch = un passage sur le discard d'entrainement
        spe = max(1, math.ceil(len(train_idx['discard'])
                               / batcher.quota.get('discard',
                                                   batcher.batch_size)))
    total = spe * a.epochs
    print(f'[unified] {spe} pas/epoch x {a.epochs} epochs = {total} pas',
          flush=True)

    # ------------------------------ modele ------------------------------- #
    ded = {h: (a.dedicated_discard if h == 'discard' else a.dedicated_binary)
           for h in HEADS}
    model = SuphxUnified(in_channels=n_ch, channels=a.channels,
                         n_shared=a.n_shared,
                         dedicated=ded, binary_hidden=a.binary_hidden
                         ).to(device)
    n_p = model.n_params()
    print(f'[unified] params : {n_p/1e6:.2f}M '
          f'(channels={a.channels}, partages={a.n_shared}, '
          f'dedies={ded}, in_ch={n_ch})', flush=True)
    for h in HEADS:
        print(f'          chemin {h:8s}: {model.path_blocks(h)} blocs',
              flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr,
                            weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: lr_lambda(s, a.warmup_steps, total))

    last_path = os.path.join(a.output_dir, 'unified_last.pt')
    best = {h: 0.0 for h in HEADS}
    start_epoch = 0
    if a.resume and os.path.isfile(last_path):
        ck = torch.load(last_path, map_location=device, weights_only=False)
        model.load_state_dict(ck['model'])
        opt.load_state_dict(ck['optim'])
        sched.load_state_dict(ck['sched'])
        best = ck.get('best', best)
        start_epoch = ck['epoch']
        print(f'[unified] reprise apres epoch {start_epoch}', flush=True)

    # ------------------------------ boucle ------------------------------- #
    model.train()
    hw = {h: 1.0 for h in HEADS}
    hw['discard'] = a.w_discard
    for epoch in range(start_epoch + 1, a.epochs + 1):
        t0 = time.time()
        run = {h: [0.0, 0] for h in HEADS}
        for step, (xb, hid, yb) in enumerate(prefetch(batcher, spe), 1):
            x = torch.from_numpy(xb).to(device, non_blocking=True)
            x = x.float().div_(255.0)
            hid_t = torch.from_numpy(hid).to(device)
            y = torch.from_numpy(yb).to(device)
            out = model.forward_mixed(x, hid_t)
            loss = 0.0
            for h, (idx, logits) in out.items():
                lh = F.cross_entropy(logits, y[idx], weight=cw.get(h))
                loss = loss + hw[h] * lh
                run[h][0] += lh.item()
                run[h][1] += 1
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), a.grad_clip)
            opt.step()
            sched.step()
            if step % a.log_every == 0:
                print(f'  ep{epoch} step {step:5d}/{spe} lr='
                      f'{sched.get_last_lr()[0]:.2e} ' +
                      ' '.join(f'{h[:3]}={run[h][0]/max(run[h][1],1):.3f}'
                               for h in HEADS if run[h][1]), flush=True)
                run = {h: [0.0, 0] for h in HEADS}

        res = evaluate(model, data, val_idx, cw, device)
        print(f'[epoch {epoch}/{a.epochs}] ({time.time()-t0:.0f}s)',
              flush=True)
        for h in HEADS:
            if h not in res:
                continue
            r = res[h]
            extra = ''
            if h != 'discard':
                extra = (f' recall+={r["recall"]:.3f} '
                         f'pred+={r["pred_pos"]:.3f} '
                         f'true+={r["true_pos"]:.3f}')
            tag = ''
            if r['acc'] > best[h]:
                best[h] = r['acc']
                export_head(model, h, a.output_dir, r['acc'], epoch, cw)
                tag = '  -> exporte'
            print(f'   {h:8s} val_loss={r["loss"]:.4f} '
                  f'val_acc={r["acc"]:.4f}{extra}{tag}', flush=True)

        tmp = last_path + '.tmp'
        torch.save({'model': model.state_dict(), 'optim': opt.state_dict(),
                    'sched': sched.state_dict(), 'epoch': epoch,
                    'best': best, 'config': model.config()}, tmp)
        os.replace(tmp, last_path)

    print('\n[unified] termine. Meilleurs val_acc : ' +
          ' '.join(f'{h}={best[h]:.4f}' for h in HEADS), flush=True)
    print(f'[unified] checkpoints par tete dans {a.output_dir}/', flush=True)
    print(f'[unified] RL2 : --sl-discard {a.output_dir}/discard.pt '
          f'--sl-frozen {a.output_dir} --train-blocks {a.dedicated_discard}',
          flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--cache-dir', required=True,
                   help='dossier du cache (contient _shards/ et _meta.pkl)')
    p.add_argument('--output-dir', required=True)
    p.add_argument('--device', default='auto')
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--resume', action='store_true')

    # architecture
    p.add_argument('--channels', type=int, default=256)
    p.add_argument('--n-shared', type=int, default=12,
                   help='blocs residuels du tronc partage')
    p.add_argument('--dedicated-discard', type=int, default=4,
                   help='blocs dedies de la tete discard (= --train-blocks '
                        'conseille pour rl2)')
    p.add_argument('--dedicated-binary', type=int, default=2,
                   help='blocs dedies de chaque tete binaire')
    p.add_argument('--binary-hidden', type=int, default=256)

    # donnees
    p.add_argument('--cap-discard', type=int, default=400_000,
                   help='cap RAM d\'echantillons discard (~9.5 Ko/echantillon)')
    p.add_argument('--cap-other', type=int, default=120_000,
                   help='cap RAM par tete riichi/chow/pong/kong')
    p.add_argument('--val-fraction', type=float, default=0.1)
    p.add_argument('--batch-size', type=int, default=256)
    p.add_argument('--discard-frac', type=float, default=0.5,
                   help='part du batch reservee a discard ; le reste est '
                        'partage a parts egales entre les tetes binaires')

    # optimisation
    p.add_argument('--epochs', type=int, default=8)
    p.add_argument('--steps-per-epoch', type=int, default=0,
                   help='0 = un passage sur le discard d\'entrainement')
    p.add_argument('--lr', type=float, default=1e-3)
    p.add_argument('--weight-decay', type=float, default=1e-4)
    p.add_argument('--warmup-steps', type=int, default=300)
    p.add_argument('--grad-clip', type=float, default=5.0)
    p.add_argument('--w-discard', type=float, default=1.0,
                   help='poids de la loss discard (les autres : 1.0)')
    p.add_argument('--weighted-heads', nargs='*', default=['chow', 'riichi'],
                   choices=HEADS,
                   help='tetes a loss ponderee (comme train_policy_sl)')
    p.add_argument('--log-every', type=int, default=200)
    train(p.parse_args())


if __name__ == '__main__':
    main()
