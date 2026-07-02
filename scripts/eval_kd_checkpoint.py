import argparse
import json
from pathlib import Path

import torch

import sys
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'bonus'))
import lab_utils


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--step', type=int, required=True)
    ap.add_argument('--out', default=str(ROOT / 'bonus' / 'checkpoints' / 'eval_kd_partial.json'))
    args = ap.parse_args()

    ctx = lab_utils.setup_lab(load_teacher=False, verbose=True)
    tokenizer = ctx['tokenizer']
    DEVICE = ctx['DEVICE']
    test_loader_ce = ctx['test_loader_ce']
    test_loader_rl = ctx['test_loader_rl']
    make_fresh_student = ctx['make_fresh_student']

    base = make_fresh_student()
    base.eval()
    base_ppl = lab_utils.response_perplexity(base, test_loader_ce, DEVICE)
    del base
    torch.cuda.empty_cache()

    model = make_fresh_student()
    model.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    model.eval()
    ppl = lab_utils.response_perplexity(model, test_loader_ce, DEVICE)
    preds, refs, _, _ = lab_utils.sample_responses(model, test_loader_rl, tokenizer, DEVICE, max_new_tokens=256)
    rouge_l = lab_utils.compute_rouge_l(preds, refs)

    data = {'ppl_curve': [(0, base_ppl), (args.step, ppl)], 'rouge_l': rouge_l, 'checkpoint': args.ckpt}
    Path(args.out).write_text(json.dumps(data, indent=2), encoding='utf-8')
    print(json.dumps(data, indent=2))


if __name__ == '__main__':
    main()
