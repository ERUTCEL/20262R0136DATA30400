"""v7 bi-encoder: custom contrastive training loop (GPU).

Changes over biencoder_finetune.py (3 static epochs, one static hard negative):
- on-the-fly augmentation: review order is shuffled and, for clipped reviews,
  a random word window is used, so many epochs do not repeat the same text;
- category-aware batches (--cat-group): instances of the same fine category
  (500 paths, ~100 products each) are put in the same batch, so in-batch
  negatives are same-category products -- the confusions that decide Recall@10;
- hard negatives re-mined from the *current* model at chosen epochs (--mine-at);
- optional review view (--review-weight > 0): two disjoint review subsets of the
  same product (3 vs 2) are pulled together with a second contrastive loss, so
  the encoder can also match a query against stored reviews of a product
  (about 40% of test products have a train instance);
- symmetric InfoNCE (query->item and item->query), mixed precision;
- gradient cache (--chunk): memory is bounded by the chunk, not the batch, so a
  110M+ encoder trains with batch 64 on a 24 GB GPU (batch 16 ran out of memory
  without it);
- optional multi-task category classification (--cat-weight > 0): cosine
  classifier heads on the query and gold-product embeddings predict the
  taxonomy path at the chosen levels (13 / 38 / 136 / 500 classes), so the
  encoder is also trained to separate category aspects (aspect-infused
  bi-encoder, MtBERT-style). Heads are training-only; the saved model and all
  inference code are unchanged.

The model is saved in sentence-transformers format, so dense_retrieval.py,
candidates.py and rerank_fuse.py keep working with it.
"""
import argparse
import json
import math
import os
import random
import time

import numpy as np
import torch
import torch.nn.functional as F
from sentence_transformers import SentenceTransformer

from config import CKPT_DIR, SEED, set_seed
from data_utils import load_catalog
from dense_retrieval import save_query_format


def review_texts(inst) -> list[str]:
    return [str(r.get("text", "")) if isinstance(r, dict) else str(r) for r in inst["reviews"]]


def clip(review: str, wpr: int, rng: random.Random = None) -> str:
    """First `wpr` words; with rng, a random window for reviews longer than that (30% of the time)."""
    words = review.split()
    if not wpr or len(words) <= wpr:
        return " ".join(words)
    start = rng.randint(0, len(words) - wpr) if rng is not None and rng.random() < 0.3 else 0
    return " ".join(words[start : start + wpr])


def fmt_reviews(reviews: list[str], wpr: int, rng: random.Random = None) -> str:
    return " | ".join(clip(r, wpr, rng) for r in reviews)


def tokenize(model, texts):
    """sentence-transformers renamed tokenize -> preprocess; support both."""
    fn = getattr(model, "tokenize", None) or model.preprocess
    return fn(texts)


def encode(model, texts, batch_size=256, desc=None):
    """Normalised embeddings as a float32 torch tensor on CPU (fp16 autocast on CUDA)."""
    model.eval()
    order = np.argsort([-len(t) for t in texts])
    out = [None] * len(texts)
    dev = model.device
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            idx = order[s : s + batch_size]
            feats = tokenize(model, [texts[i] for i in idx])
            feats = {k: v.to(dev) for k, v in feats.items() if hasattr(v, "to")}
            with torch.autocast("cuda", dtype=torch.float16, enabled=dev.type == "cuda"):
                emb = model(feats)["sentence_embedding"]
            emb = F.normalize(emb.float(), dim=-1).cpu()
            for j, i in enumerate(idx):
                out[i] = emb[j]
    return torch.stack(out)


def topk_items(q, cat, k, batch=1024):
    """Exact top-k over the catalog on the model device if it fits, else CPU."""
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    cat_d = cat.to(dev)
    res = []
    for s in range(0, len(q), batch):
        res.append(torch.topk(q[s : s + batch].to(dev) @ cat_d.T, k, dim=1).indices.cpu())
    return torch.cat(res)


def evaluate(model, val, item_ids, item_texts, wpr, ks=(1, 10, 100), heads=None, vocab=None):
    pos = {iid: i for i, iid in enumerate(item_ids)}
    cat = encode(model, item_texts)
    q = encode(model, [fmt_reviews(review_texts(v), wpr) for v in val])
    top = topk_items(q, cat, max(ks))
    gold = torch.tensor([pos[v["item_id"]] for v in val])[:, None]
    hit = top == gold
    res = {f"R@{k}": round(hit[:, :k].any(1).float().mean().item(), 4) for k in ks}
    if heads is not None:
        # category accuracy of the query head (reviews only), per taxonomy level
        y = cat_labels(val, vocab)
        with torch.no_grad():
            logits = heads(q.to(next(heads.parameters()).device))
        for L, lg, yl in zip(vocab, logits, y):
            ok = yl >= 0
            res[f"catacc_L{L}"] = round((lg.argmax(1).cpu()[ok] == yl[ok]).float().mean().item(), 4)
    # review view (seen-product proxy): 3 reviews vs. the other 2 of the same product, among all val products
    rng = random.Random(SEED)
    a, b = [], []
    for v in val:
        t = review_texts(v)
        idx = list(range(len(t)))
        rng.shuffle(idx)
        a.append(fmt_reviews([t[i] for i in idx[:3]], wpr))
        b.append(fmt_reviews([t[i] for i in idx[3:]], wpr))
    ea, eb = encode(model, a), encode(model, b)
    rank = ((ea @ eb.T) > (ea * eb).sum(1, keepdim=True)).sum(1)
    res["rev3v2_R@10_of_%d" % len(val)] = round((rank < 10).float().mean().item(), 4)
    return res, cat


def mine_hard_negatives(model, train, item_ids, item_texts, wpr, pool, cat=None):
    pos = {iid: i for i, iid in enumerate(item_ids)}
    if cat is None:
        cat = encode(model, item_texts)
    q = encode(model, [fmt_reviews(review_texts(t), wpr) for t in train])
    top = topk_items(q, cat, pool + 1)
    negs = []
    for t, row in zip(train, top.tolist()):
        g = pos[t["item_id"]]
        negs.append([j for j in row if j != g][:pool])
    return negs


def make_batches(train, batch_size, cat_group, rng):
    """Index batches; with cat_group > 1, groups of same-category instances share a batch."""
    idx = list(range(len(train)))
    rng.shuffle(idx)
    if cat_group <= 1:
        return [idx[s : s + batch_size] for s in range(0, len(idx), batch_size)]
    by_cat = {}
    for i in idx:
        by_cat.setdefault(train[i].get("category_path") or f"_none{i % 997}", []).append(i)
    groups = []
    for members in by_cat.values():
        groups.extend(members[s : s + cat_group] for s in range(0, len(members), cat_group))
    rng.shuffle(groups)
    batches, cur = [], []
    for g in groups:
        cur.extend(g)
        if len(cur) >= batch_size:
            batches.append(cur[:batch_size])
            cur = cur[batch_size:]
    if len(cur) > 1:
        batches.append(cur)
    return batches


def cat_prefix(path: str, level: int) -> str:
    return " > ".join(path.split(" > ")[:level]) if path else ""


def cat_vocab(rows, levels):
    """Per level: sorted list of the taxonomy prefixes seen in the labelled rows."""
    return {L: sorted({cat_prefix(r.get("category_path") or "", L) for r in rows} - {""}) for L in levels}


def cat_labels(rows, vocab):
    """LongTensor [n_levels, n_rows]; -1 where a row has no (or an unknown) category."""
    out = []
    for L, names in vocab.items():
        idx = {n: i for i, n in enumerate(names)}
        out.append([idx.get(cat_prefix(r.get("category_path") or "", L), -1) for r in rows])
    return torch.tensor(out, dtype=torch.long)


class CatHeads(torch.nn.Module):
    """One cosine classifier per taxonomy level on L2-normalised embeddings."""

    def __init__(self, dim, sizes, scale):
        super().__init__()
        self.scale = scale
        self.w = torch.nn.ParameterList([torch.nn.Parameter(torch.randn(n, dim) * 0.02) for n in sizes])

    def forward(self, e):
        return [self.scale * e @ F.normalize(w, dim=-1).T for w in self.w]

    def loss(self, e, y):
        """Mean over levels of the cross-entropy; rows labelled -1 are ignored."""
        losses = [F.cross_entropy(lg, yl, ignore_index=-1) for lg, yl in zip(self(e), y) if (yl >= 0).any()]
        return torch.stack(losses).mean() if losses else e.sum() * 0.0


def info_nce(a, b, scale, extra_b=None):
    """Symmetric InfoNCE between row-aligned a and b; extra_b are additional negatives for a->b."""
    labels = torch.arange(len(a), device=a.device)
    cols = b if extra_b is None else torch.cat([b, extra_b])
    return 0.5 * (F.cross_entropy(scale * a @ cols.T, labels) + F.cross_entropy(scale * b @ a.T, labels))


def main():
    set_seed()
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", nargs="+", required=True, help="labelled files (train_split.json, pseudo-labelled test, ...)")
    ap.add_argument("--val", help="labelled file for per-epoch Recall@K (optional)")
    ap.add_argument("--base-model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=8)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--scale", type=float, default=20.0)
    ap.add_argument("--max-seq-length", type=int, default=384)
    ap.add_argument("--words-per-review", type=int, default=50)
    ap.add_argument("--cat-group", type=int, default=8, help="same-category instances per group (1 = random batches)")
    ap.add_argument("--hard-negs", type=int, default=1, help="mined hard negatives per query (0 = none)")
    ap.add_argument("--hard-pool", type=int, default=30)
    ap.add_argument("--mine-at", type=int, nargs="*", default=[0, 3, 6], help="epochs before which negatives are re-mined")
    ap.add_argument("--review-weight", type=float, default=0.0, help="weight of the review<->review loss (0 = off)")
    ap.add_argument("--cat-weight", type=float, default=0.0,
                    help="weight of the multi-task category classification loss on query and product (0 = off)")
    ap.add_argument("--cat-levels", type=int, nargs="+", default=[1, 2, 3, 4],
                    help="taxonomy levels with a classifier head (1 = 13 top categories ... 4 = 500 leaves)")
    ap.add_argument("--cat-head-lr", type=float, default=1e-3, help="learning rate of the (randomly initialised) heads")
    ap.add_argument("--cat-scale", type=float, default=20.0, help="logit scale of the cosine classifier heads")
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--no-fp16", action="store_true")
    ap.add_argument("--chunk", type=int, default=32,
                    help="gradient-cache chunk size: texts are encoded in chunks of this size, so GPU memory "
                         "no longer grows with the batch size (0 = one graph for the whole batch, the old path)")
    ap.add_argument("--resume", action="store_true",
                    help="save <out>_last after every epoch and continue from it if it exists (survives instance stops)")
    ap.add_argument("--max-steps", type=int, default=0, help="smoke test: stop after this many steps")
    ap.add_argument("--catalog-limit", type=int, default=0, help="smoke test: gold items + this many others")
    args = ap.parse_args()

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    wpr = args.words_per_review
    train = [t for p in args.train for t in json.load(open(p, encoding="utf-8"))]
    val = json.load(open(args.val, encoding="utf-8")) if args.val else None
    catalog = load_catalog()
    item_ids = list(catalog.keys())
    if args.catalog_limit:
        keep = {t["item_id"] for t in train} | {v["item_id"] for v in (val or [])}
        item_ids = [i for i in item_ids if i in keep] + [i for i in item_ids if i not in keep][: args.catalog_limit]
    item_texts = [catalog[i].to_text() for i in item_ids]
    pos = {iid: i for i, iid in enumerate(item_ids)}
    print(f"train {len(train)} instances, catalog {len(item_ids)}, device {dev}", flush=True)

    last_dir, state_path = args.out + "_last", args.out + "_last/resume_state.json"
    state = json.load(open(state_path, encoding="utf-8")) if args.resume and os.path.exists(state_path) else None
    if state:
        print(f"resuming after epoch {state['epoch']} from {last_dir}", flush=True)
    model = SentenceTransformer(last_dir if state else args.base_model, device=dev)
    model.max_seq_length = args.max_seq_length
    heads, vocab, y_train = None, None, None
    param_groups = [{"params": list(model.parameters()), "lr": args.lr, "weight_decay": 0.01}]
    if args.cat_weight > 0:
        vocab = cat_vocab(train, args.cat_levels)
        y_train = cat_labels(train, vocab)
        heads = CatHeads(model.get_sentence_embedding_dimension(), [len(v) for v in vocab.values()],
                         args.cat_scale).to(dev)
        heads_path = os.path.join(last_dir, "cat_heads.pt")
        if state and os.path.exists(heads_path):
            heads.load_state_dict(torch.load(heads_path, map_location=dev)["state"])
        param_groups.append({"params": list(heads.parameters()), "lr": args.cat_head_lr, "weight_decay": 0.0})
        print("category heads: " + ", ".join(f"L{L} {len(v)} classes" for L, v in vocab.items())
              + f"; labelled rows {(y_train[0] >= 0).float().mean().item():.3f}", flush=True)
    opt = torch.optim.AdamW(param_groups)

    def save_heads(path):
        if heads is not None:
            os.makedirs(path, exist_ok=True)
            torch.save({"state": heads.state_dict(), "vocab": vocab}, os.path.join(path, "cat_heads.pt"))
    steps_per_epoch = math.ceil(len(train) / args.batch_size)
    total = steps_per_epoch * args.epochs
    warm = int(0.06 * total)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warm if s < warm else max(0.0, (total - s) / max(1, total - warm)))
    use_amp = dev == "cuda" and not args.no_fp16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    def embed(texts):
        feats = tokenize(model, texts)
        feats = {k: v.to(dev) for k, v in feats.items() if hasattr(v, "to")}
        with torch.autocast("cuda", dtype=torch.float16, enabled=use_amp):
            e = model(feats)["sentence_embedding"]
        return F.normalize(e.float(), dim=-1)

    def chunk_forward(texts, state):
        """Forward one chunk with a fixed RNG state, so both gradient-cache passes use the same dropout masks."""
        torch.set_rng_state(state[0])
        if state[1] is not None:
            torch.cuda.set_rng_state(state[1])
        return embed(texts)

    def cached_step(groups, loss_fn):
        """Gradient cache (Gao et al., 2021): embed everything without a graph, take the loss gradient with
        respect to the embeddings, then re-encode chunk by chunk and back-propagate that gradient."""
        texts = [t for g in groups for t in g]
        order = sorted(range(len(texts)), key=lambda i: -len(texts[i]))
        chunks = [order[s : s + args.chunk] for s in range(0, len(order), args.chunk)]
        states, embs = [], [None] * len(texts)
        with torch.no_grad():
            for ch in chunks:
                st = (torch.get_rng_state(), torch.cuda.get_rng_state() if dev == "cuda" else None)
                states.append(st)
                e = chunk_forward([texts[i] for i in ch], st)
                for j, i in enumerate(ch):
                    embs[i] = e[j]
        E = torch.stack(embs).detach().requires_grad_(True)
        parts, off = [], 0
        for g in groups:
            parts.append(E[off : off + len(g)])
            off += len(g)
        loss = loss_fn(parts)
        head_params = list(heads.parameters()) if heads is not None else []
        grads = torch.autograd.grad(loss, [E] + head_params, allow_unused=True)
        grad = grads[0]
        # head gradients are complete here; scale them like the encoder's so scaler.unscale_ treats all alike
        s = scaler.get_scale() if scaler.is_enabled() else 1.0
        for p, g in zip(head_params, grads[1:]):
            if g is not None:
                p.grad = g * s
        for ch, st in zip(chunks, states):
            e = chunk_forward([texts[i] for i in ch], st)
            scaler.scale((e * grad[ch]).sum()).backward()
        return loss.detach()

    def batch_loss(parts):
        q, d, n, a, b = parts
        loss = info_nce(q, d, args.scale, n if len(n) else None)
        if len(a):
            loss = loss + args.review_weight * info_nce(a, b, args.scale)
        if heads is not None:
            y = cur["y"]
            cl = 0.5 * (heads.loss(q, y) + heads.loss(d, y))
            cur["cat"] = cl.item()
            loss = loss + args.cat_weight * cl
        return loss

    cur = {"y": None, "cat": 0.0}

    rng = random.Random(SEED)
    negs, cat_cache, step, t0, best = None, None, 0, time.time(), -1.0
    t_train = None
    history = []
    start_epoch = 0
    if state:
        start_epoch, best, history, step = state["epoch"], state["best"], state["history"], state["step"]
        for _ in range(step):
            sched.step()
    for epoch in range(start_epoch, args.epochs):
        if args.hard_negs and (epoch in args.mine_at or negs is None):
            negs = mine_hard_negatives(model, train, item_ids, item_texts, wpr, args.hard_pool, cat_cache)
            print(f"epoch {epoch}: mined hard negatives ({time.time() - t0:.0f}s)", flush=True)
        cat_cache = None
        model.train()
        run_loss, n_loss, run_cat = 0.0, 0, 0.0
        for batch in make_batches(train, args.batch_size, args.cat_group, rng):
            q_txt, d_txt, n_txt, a_txt, b_txt = [], [], [], [], []
            for i in batch:
                revs = review_texts(train[i])
                order = list(range(len(revs)))
                rng.shuffle(order)
                q_txt.append(fmt_reviews([revs[j] for j in order], wpr, rng))
                d_txt.append(item_texts[pos[train[i]["item_id"]]])
                if negs is not None:
                    n_txt.extend(item_texts[j] for j in rng.sample(negs[i], args.hard_negs))
                if args.review_weight > 0:
                    a_txt.append(fmt_reviews([revs[j] for j in order[:3]], wpr, rng))
                    b_txt.append(fmt_reviews([revs[j] for j in order[3:]], wpr, rng))
            if t_train is None:
                t_train = time.time()
            opt.zero_grad(set_to_none=True)
            if heads is not None:
                cur["y"] = y_train[:, batch].to(dev)
            groups = [q_txt, d_txt, n_txt, a_txt, b_txt]
            if args.chunk:
                loss = cached_step(groups, batch_loss)
            else:
                loss = batch_loss([embed(g) if g else torch.zeros(0, 1, device=dev) for g in groups])
                scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            step += 1
            run_loss += loss.item()
            run_cat += cur["cat"]
            n_loss += 1
            if step == 50:
                per = (time.time() - t_train) / 50
                print(f"~{per:.2f}s/step -> about {per * total / 60:.0f} min of training in total (+ mining/eval)", flush=True)
            if args.max_steps and step >= args.max_steps:
                break
        msg = {"epoch": epoch + 1, "loss": round(run_loss / max(1, n_loss), 4), "min": round((time.time() - t0) / 60, 1)}
        if heads is not None:
            msg["cat_loss"] = round(run_cat / max(1, n_loss), 4)
        last = epoch + 1 == args.epochs or (args.max_steps and step >= args.max_steps)
        if val and ((epoch + 1) % args.eval_every == 0 or last):
            res, cat_cache = evaluate(model, val, item_ids, item_texts, wpr, heads=heads, vocab=vocab)
            msg.update(res)
            if res["R@10"] > best:
                best = res["R@10"]
                model.save(args.out)
                save_query_format(args.out, wpr)
                save_heads(args.out)
                msg["saved"] = True
        print(json.dumps(msg), flush=True)
        history.append(msg)
        if args.resume and not last:
            model.save(last_dir)
            save_heads(last_dir)
            with open(state_path, "w", encoding="utf-8") as f:
                json.dump({"epoch": epoch + 1, "best": best, "history": history, "step": step}, f)
        if last:
            break
    if not val:
        model.save(args.out)
        save_query_format(args.out, wpr)
        save_heads(args.out)
    with open(os.path.join(args.out, "train_log.json"), "w", encoding="utf-8") as f:
        json.dump({"args": vars(args), "history": history}, f, indent=1)
    print(f"saved -> {args.out} (best val R@10 {best})", flush=True)


if __name__ == "__main__":
    main()
